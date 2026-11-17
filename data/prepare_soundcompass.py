"""重放 Hard 冻结声学场景，为 SoundCompass 生成 Mic 0 直达声和完整混响参考。"""

import csv
import json
import os
import subprocess
import sys
from contextlib import ExitStack
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf


args = {
    "source_root": "/data/ssd1/yifei.yang/Datasets/SimMC/Hard_3D_ArrayA",  # 原始数据集及其冻结合成快照。
    "output_root": "/data/ssd1/yifei.yang/Datasets/SimMC/Hard_3D_ArrayA_SoundCompass",  # 待创建的 SoundCompass 数据根目录。
    "splits": ("train", "valid", "test"),  # 重新生成参考的划分。
    "sample_limit": None,  # 每个划分的样本上限，None 使用该划分全部样本。
    "qa_samples": 3,  # 每个划分对原早期混响参考执行重放核对的样本数。
}

CSV_FIELDS = ("sample_id", "mixture_path", "target_paths", "speaker_doas_deg", "num_speakers", "target_index")


def _source_path(split_root, relative):
    """解析并检查来源索引中的 WAV 路径。"""
    path = Path(relative)
    if path.is_absolute() or path.drive:
        raise ValueError(f"来源音频必须使用相对路径：{relative}")
    resolved = (split_root / path).resolve(strict=True)
    if not resolved.is_relative_to(split_root) or not resolved.is_file():
        raise ValueError(f"来源音频越出划分目录或不为文件：{resolved}")
    return resolved


def _check_wave(path, sample_rate, frames, channels):
    """检查 WAV 头中的采样率、长度和通道数。"""
    info = sf.info(path)
    if (info.samplerate, info.frames, info.channels) != (sample_rate, frames, channels):
        raise ValueError(f"音频头与原始音频计划不一致：{path}")
    return info


def _direct_rir(scene, acoustics, sample_rate, speaker_index):
    """使用镜像源模型的零阶响应，沿用原始响应的空气吸收、分数延时及全局裁剪。"""
    import pyroomacoustics as pra
    from pyroomacoustics.simulation import compute_ism_rir

    sound_speed = acoustics["sound_speed"]
    room = pra.ShoeBox(
        scene["room_dimensions"],
        fs=sample_rate,
        materials=pra.Material(acoustics["energy_absorption"]),
        max_order=acoustics["rir_max_order"],
        ray_tracing=False,
        air_absorption=acoustics["air_absorption_enabled"],
        temperature=(sound_speed - 331.4) / 0.6,
        humidity=0.0,
    )
    room.set_sound_speed(sound_speed)
    microphone = np.asarray(scene["microphone_positions_m"][0], dtype=np.float64)
    room.add_microphone_array(pra.MicrophoneArray(microphone[:, None].copy(), sample_rate))
    room.add_source(scene["speaker_positions_m"][speaker_index])
    room.image_source_model()
    source = copy(room.sources[0])
    visibility = room.visibility[0][0]
    direct = source.orders == 0
    if np.count_nonzero(visibility & direct) != 1:
        raise ValueError("Mic 0 的直达镜像源必须唯一且可见")
    # 保留镜像源的时间范围，避免空气吸收滤波后的零阶尾部被提前截断。
    source.damping = source.damping * direct[None, :]
    response = compute_ism_rir(
        source, microphone, room.mic_array.directivity[0], visibility,
        acoustics["fractional_delay_length"], sound_speed, sample_rate, room.octave_bands,
        min_phase=room.min_phase, air_abs_coeffs=room.air_absorption,
    )
    return np.asarray(response, dtype=np.float32)[acoustics["rir_trim_start_samples"]:]


def _verify_early_reference(detail, split_root, speaker_index, waveform, rir, gain, config):
    """用原早期混响 WAV 核对重放的源片段、RIR 对齐和音量。"""
    from data.mixing.target_signal import make_targets

    paths = detail["target_paths_by_type"].get("early_reb")
    if paths is None:
        raise ValueError("原数据缺少 early_reb，无法执行重放核对")
    path = _source_path(split_root, paths[speaker_index])
    info = _check_wave(path, config["sample_rate"], waveform.size, 1)
    target, _ = make_targets(waveform, rir, {**config, "target_type": "early_reb"})
    original, _ = sf.read(path, dtype="float32")
    quantization_step = {"PCM_16": 2.0 ** -15, "PCM_24": 2.0 ** -23, "PCM_32": 2.0 ** -31}
    tolerance = max(quantization_step.get(info.subtype, 0.0), 4 * np.finfo(np.float32).eps)
    error = float(np.max(np.abs(original - (target["early_reb"] * gain).astype(np.float32))))
    if not np.isfinite(error) or error > tolerance:
        raise ValueError(f"原早期混响重放误差 {error:.6g} 超过容差 {tolerance:.6g}：{path}")


def _write_references(row, detail, config, source_split, staging_split, final_split, *, verify_early):
    """重放选中说话人的两类参考并构建训练 CSV 与对应参考索引。"""
    import pyroomacoustics as pra
    from data.acoustics.rir_rendering import render_rir
    from data.audio.waveform_preparation import read_speech_waveform
    from data.mixing.target_signal import convolve_audio, first_significant_index

    sample_id = row["sample_id"]
    if (sample_id != detail["sample_id"] or not sample_id
            or Path(sample_id).name != sample_id or sample_id in {".", ".."}):
        raise ValueError(f"来源 CSV 与合成详情的样本身份不一致：{sample_id!r}")
    audio_plan = detail["audio_plan"]
    scene, acoustics = detail["scene"], detail["acoustics"]
    directions = json.loads(row["speaker_doas_deg"])
    speaker_index = int(row["target_index"])
    count = int(row["num_speakers"])
    if (count != audio_plan["num_speakers"] or count != len(directions)
            or not 0 <= speaker_index < count or len(scene["microphone_positions_m"]) != 6):
        raise ValueError(f"来源混合通道或目标说话人索引非法：{sample_id}")
    sample_rate, frames = audio_plan["sample_rate"], audio_plan["frames"]
    if sample_rate != config["sample_rate"] or sample_rate != 16000:
        raise ValueError(f"SoundCompass 参考须为 16 kHz：{sample_id}")
    mixture_path = _source_path(source_split, row["mixture_path"])
    _check_wave(mixture_path, sample_rate, frames, 6)

    source = audio_plan["speaker_audio"][speaker_index]
    if not source.get("waveform_sha256"):
        raise ValueError(f"原始语音计划缺少内容校验值：{sample_id}")
    waveform = read_speech_waveform(source, sample_rate, frames)
    gain = float(detail["mixing"]["speaker_total_gains"][speaker_index])
    if not np.isfinite(gain) or gain <= 0:
        raise ValueError(f"原始说话人增益无效：{sample_id}")

    # 沿用原渲染线程数、延时滤波长度与同一声学随机流，保持混合和参考对齐。
    pra.constants.set("num_threads", acoustics["backend_num_threads"])
    pra.constants.set("frac_delay_length", acoustics["fractional_delay_length"])
    rng = np.random.RandomState(detail["random_seeds"]["room_response"])
    rir, replay = render_rir(scene, config, rng)
    for key in (
        "rir_length_samples", "rir_max_order", "rir_trim_start_samples",
        "backend_seed", "direct_arrival_samples_after_trim", "ray_tracing_parameters",
        "air_absorption_coefficients",
    ):
        if replay[key] != acoustics[key]:
            raise ValueError(f"RIR 重放字段 {key} 与原数据不一致：{sample_id}")
    full_rir = rir[0, speaker_index]
    if first_significant_index(full_rir, config["significant_threshold"]) != detail["mixing"]["target_delays_samples"][speaker_index]:
        raise ValueError(f"RIR 重放的目标延时与原数据不一致：{sample_id}")
    if verify_early:
        _verify_early_reference(detail, source_split, speaker_index, waveform, full_rir, gain, config)
    direct_rir = _direct_rir(scene, acoustics, sample_rate, speaker_index)

    target_paths = {}
    for kind, response in (("direct", direct_rir), ("full_reb", full_rir)):
        target = (convolve_audio(waveform, response[None, :])[0] * gain).astype(np.float32)
        if not np.isfinite(target).all() or not np.any(target):
            raise ValueError(f"{kind} 参考包含非有限值或全静音：{sample_id}")
        relative = Path("targets") / kind / f"{sample_id}.wav"
        destination = staging_split / relative
        if destination.exists():
            raise ValueError(f"来源清单重复引用同一样本：{sample_id}")
        sf.write(destination, target, sample_rate, format="WAV", subtype="FLOAT")
        target_paths[kind] = relative.as_posix()

    csv_row = {
        "sample_id": sample_id,
        "mixture_path": Path(os.path.relpath(mixture_path, final_split)).as_posix(),
        "target_paths": json.dumps([target_paths["full_reb"]]),
        "speaker_doas_deg": json.dumps([directions[speaker_index]]),
        "num_speakers": count,
        "target_index": 0,
    }
    return csv_row, {"sample_id": sample_id, "target_paths": target_paths}


def _write_dataset(source_root, output_root, stage, splits, sample_limit, qa_samples, information, config):
    """按原始清单顺序重放所选划分，维持一个样本的内存占用。"""
    from data.runtime.synthesis_args import resolve_split

    counts, jobs = {}, {}
    with ExitStack() as stack:
        for split in splits:
            source_split, staging_split = source_root / split, stage / split
            for kind in ("direct", "full_reb"):
                (staging_split / "targets" / kind).mkdir(parents=True)
            source_csv = stack.enter_context((source_split / f"{split}.csv").open(encoding="utf-8-sig", newline=""))
            output_csv = stack.enter_context((staging_split / f"{split}.csv").open("x", encoding="utf-8", newline=""))
            references = stack.enter_context((staging_split / "references.jsonl").open("x", encoding="utf-8", newline="\n"))
            reader, writer = csv.DictReader(source_csv), csv.DictWriter(output_csv, fieldnames=CSV_FIELDS)
            if not reader.fieldnames or not set(CSV_FIELDS).issubset(reader.fieldnames):
                raise ValueError(f"来源清单缺少标准数据字段：{source_csv.name}")
            writer.writeheader()
            expected = information["completed_counts"][split]
            limit = expected if sample_limit is None else min(sample_limit, expected)
            if limit < 1:
                raise ValueError(f"来源划分为空：{split}")
            counts[split] = 0
            jobs[split] = (limit, reader, writer, references, resolve_split(config, split))

        details = stack.enter_context((source_root / "synthesis_metadata.jsonl").open(encoding="utf-8"))
        for line in details:
            detail = json.loads(line)
            split = detail["split"]
            if split not in jobs:
                continue
            limit, reader, writer, references, effective = jobs[split]
            if counts[split] == limit:
                if sample_limit is None:
                    raise ValueError(f"原合成详情超过已完成样本数：{split}")
                continue
            row = next(reader, None)
            if row is None:
                raise ValueError(f"原合成详情较来源清单更长：{split}")
            try:
                csv_row, reference = _write_references(
                    row, detail, effective, source_root / split, stage / split, output_root / split,
                    verify_early=counts[split] < qa_samples,
                )
            except (KeyError, ValueError, IndexError, TypeError, OSError, RuntimeError) as error:
                raise RuntimeError(f"{split}/{row.get('sample_id')} 生成参考失败：{error}") from error
            writer.writerow(csv_row)
            references.write(json.dumps(reference, ensure_ascii=False) + "\n")
            counts[split] += 1
            if counts[split] % 100 == 0 or counts[split] == limit:
                print(f"[{split}] 已生成 {counts[split]}/{limit}", flush=True)
            if sample_limit is not None and all(counts[key] == job[0] for key, job in jobs.items()):
                break

        for split, (limit, reader, _, _, _) in jobs.items():
            if counts[split] != limit or (sample_limit is None and next(reader, None) is not None):
                raise ValueError(f"{split} 的来源 CSV、合成详情和处理数量不一致")


def _prepare_frozen(source_root, output_root, splits, sample_limit, qa_samples):
    """在原数据快照的命名空间中核验并发布完整参考集。"""
    import pyroomacoustics as pra
    from data.output.synthesis_snapshot import verify_data_imports, verify_snapshot
    from data.runtime.synthesis_args import load_synthesis_config

    source_root, output_root = Path(source_root), Path(output_root)
    code_root = source_root / "codes"
    verify_data_imports(code_root)
    information = verify_snapshot(code_root)
    if information.get("status") != "completed":
        raise ValueError("仅可从已完成的原始数据集准备参考")
    original_version = information["environment"]["packages"]["pyroomacoustics"]
    if pra.__version__ != original_version:
        raise RuntimeError(f"需要原数据使用的 pyroomacoustics {original_version}，当前为 {pra.__version__}")
    config = load_synthesis_config(code_root / "config.yaml", frozen=True)
    if any(split not in information["completed_counts"] for split in splits):
        raise ValueError("指定划分缺少原始合成记录")
    with TemporaryDirectory(prefix=f".{output_root.name}-", dir=output_root.parent) as temporary:
        stage = Path(temporary) / "references"
        stage.mkdir()
        _write_dataset(source_root, output_root, stage, splits, sample_limit, qa_samples, information, config)
        if output_root.exists():
            raise FileExistsError(f"输出目录已存在：{output_root}")
        stage.rename(output_root)


def main(source_root, output_root, splits=("train", "valid", "test"), sample_limit=None, qa_samples=3):
    """用独立进程加载原数据的冻结合成代码，保留现有混合 WAV。"""
    source_root = Path(source_root).expanduser().resolve(strict=True)
    output_root = Path(output_root).expanduser().resolve()
    if output_root.is_relative_to(source_root) or output_root.exists():
        raise ValueError(f"输出必须是原数据之外尚未创建的目录：{output_root}")
    if not output_root.parent.is_dir():
        raise FileNotFoundError(f"输出父目录不存在：{output_root.parent}")
    if not splits or len(set(splits)) != len(splits) or any(split not in ("train", "valid", "test") for split in splits):
        raise ValueError("splits 必须由 train、valid、test 中的互异划分组成")
    if sample_limit is not None and (type(sample_limit) is not int or sample_limit < 1):
        raise ValueError("sample_limit 必须是正整数或 None")
    if type(qa_samples) is not int or qa_samples < 0:
        raise ValueError("qa_samples 必须是非负整数")
    options = json.dumps({
        "source_root": str(source_root), "output_root": str(output_root), "splits": splits,
        "sample_limit": sample_limit, "qa_samples": qa_samples,
    })
    # 冻结代码目录优先于当前项目，避免用变更过的渲染或素材读取实现。
    command = "import json, runpy, sys; runpy.run_path(sys.argv[1])['_prepare_frozen'](**json.load(sys.stdin))"
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    subprocess.run(
        [sys.executable, "-B", "-c", command, str(Path(__file__).resolve())],
        cwd=source_root / "codes", env=environment, input=options, text=True, check=True,
    )
    print(f"SoundCompass 参考目录：{output_root}", flush=True)
    return output_root


if __name__ == "__main__":
    main(**args)
