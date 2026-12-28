"""保存标准 PCM16 FLAC，兼容历史 WAV 清单并校验编号、波形与保留数量。"""

import csv
import json
import os
import shutil
import time
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np
import soundfile as sf

from data.output.audio_paths import estimate_filename, sample_number
from utils.inference.inference_data import waveform_sha256


PREDICTION_FIELDS = ("sample_id", "prediction_index", "prediction_count", "mixture_path",
                     "prediction_path", "sample_rate", "num_samples", "waveform_sha256",
                     "output_peak", "clipped_samples")
PREDICTION_AUDIO_FORMATS = {".wav": "WAV", ".flac": "FLAC"}
PREDICTION_NAMING = "est_zero_based"
SAMPLE_ID_PREDICTION_NAMING = "est_sample_id_zero_based"


def output_directory(output_name):
    """将模型或探针的逻辑输出名映射为对应的落盘目录名。"""
    return f"{output_name}_output"


def audio_sample_stems(samples, *, use_sample_ids=False):
    """按测试清单顺序编号，或为实录保留场景和切片标识。"""
    stems = {
        sample["sample_id"]: sample["sample_id"] if use_sample_ids else sample_number(index, len(samples))
        for index, sample in enumerate(samples, 1)
    }
    if len(stems) != len(samples):
        raise ValueError("音频编号要求测试样本 sample_id 唯一")
    return stems


def prediction_filenames(stem, sample, count):
    """在已有参考或查询时使用原说话人槽位，否则按输出槽位命名。"""
    indices = sample.get("target_indices") or range(count)
    if len(indices) != count or len(set(indices)) != count:
        raise ValueError(f"目标槽位重复或与预测路数不一致：{sample['sample_id']}")
    return [estimate_filename(stem, index) for index in indices]


def _replace(temporary, path):
    """在 Windows 读者短暂持锁时重试原子替换，仍不暴露部分文件。"""
    for attempt in range(51):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 50:
                raise
            time.sleep(0.02)


def write_pcm16_flac(path, waveform, sample_rate):
    """写入 PCM16 FLAC，浮点输出沿用历史 PCM16 WAV 的量化结果。"""
    samples = np.asarray(waveform)
    if samples.ndim != 1 or not samples.size:
        raise ValueError("PCM16 FLAC 输出需要非空的单路波形")
    if samples.dtype != np.int16:
        if not np.issubdtype(samples.dtype, np.floating) or not np.isfinite(samples).all():
            raise ValueError("PCM16 FLAC 输出需要有限的浮点波形或 PCM16 采样")
        # libsndfile 对浮点 WAV 与 FLAC 的量化舍入不同，先按原流程得到整数采样。
        with BytesIO() as buffer:
            sf.write(buffer, samples, sample_rate, subtype="PCM_16", format="WAV")
            buffer.seek(0)
            samples, _ = sf.read(buffer, dtype="int16")
    sf.write(path, samples, sample_rate, subtype="PCM_16", format="FLAC", compression_level=1.0)


def transcode_prediction_to_flac(source, destination):
    """将历史单路 PCM16 WAV 无损写为 FLAC，逐点校验后发布。"""
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("WAV 来源和 FLAC 目标不能使用同一路径")
    info = sf.info(source)
    if info.format != "WAV" or info.subtype != "PCM_16" or info.channels != 1:
        raise ValueError(f"历史预测必须为单路 PCM16 WAV：{source}")
    samples, rate = sf.read(source, dtype="int16")
    temporary = destination.with_name(f".{destination.name}.tmp")
    try:
        write_pcm16_flac(temporary, samples, rate)
        decoded, restored_rate = sf.read(temporary, dtype="int16")
        if rate != restored_rate or not np.array_equal(samples, decoded):
            raise ValueError(f"转码后的 PCM16 采样与原始预测不同：{source}")
        _replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def save_prediction_audio(folder, stem, sample, prediction, targets=None):
    """暂存并回读 PCM16 FLAC，按可用参考的 SI-SDR 配对命名，保留原始槽位记录。"""
    count = len(prediction)
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / name for name in prediction_filenames(stem, sample, count)]
    temporary_paths = [path.with_name(f".{path.name}.tmp") for path in paths]
    rows, pcm = [], []
    for index, (temporary, waveform) in enumerate(zip(temporary_paths, prediction)):
        write_pcm16_flac(temporary, waveform, sample["sample_rate"])
        decoded, rate = sf.read(temporary, dtype="float32", always_2d=True)
        if (decoded.shape != (sample["num_samples"], 1) or rate != sample["sample_rate"]
                or not np.isfinite(decoded).all()):
            raise ValueError("PCM16 输出回读失败")
        if targets is not None:
            pcm.append(decoded[:, 0])
        rows.append({"sample_id": sample["sample_id"], "prediction_index": index,
                     "prediction_count": count, "mixture_path": sample["mixture_path"],
                     "sample_rate": rate, "num_samples": sample["num_samples"],
                     "waveform_sha256": waveform_sha256(decoded[:, 0]), "output_peak": float(np.max(np.abs(waveform))),
                     "clipped_samples": int(np.count_nonzero((waveform > 32767 / 32768) | (waveform < -1.0)))})
    permutation = range(count)
    if targets is not None:
        from utils.evaluation.validation_metrics import match_predictions

        # 评估比较的是落盘后的 PCM16 波形，因此用同样的回读数据确定文件编号。
        _, permutation = match_predictions(np.stack(pcm), targets)
    for path, index in zip(paths, permutation):
        _replace(temporary_paths[index], path)
        rows[index]["prediction_path"] = str(path.resolve())
    return rows


def write_json(path, payload):
    """完成同目录写入和同步后原子发布严格 JSON。"""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    _replace(temporary, path)


def write_csv(path, rows, fields):
    """使用固定列序原子发布 CSV，不暴露半份清单。"""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    _replace(temporary, path)


def validate_predictions(rows, samples=None, base=None):
    """验证槽位完整性、声明一致性和每个落盘波形的内容身份。"""
    if not rows:
        raise ValueError("原始预测清单不能为空")
    grouped = defaultdict(list)
    for raw in rows:
        if set(raw) != set(PREDICTION_FIELDS):
            raise ValueError("原始预测清单字段不符合规范")
        row = dict(raw)
        if not isinstance(row["sample_id"], str) or not row["sample_id"].strip():
            raise ValueError("预测 sample_id 必须非空")
        for field in ("prediction_index", "prediction_count", "sample_rate", "num_samples", "clipped_samples"):
            try:
                value = int(str(row[field]))
            except (ValueError, TypeError) as error:
                raise ValueError(f"预测字段 {field} 必须为整数") from error
            if value < (0 if field in {"prediction_index", "clipped_samples"} else 1):
                raise ValueError(f"预测字段 {field} 超出范围")
            row[field] = value
        row["output_peak"] = float(row["output_peak"])
        if not np.isfinite(row["output_peak"]) or row["output_peak"] < 0 or row["clipped_samples"] > row["num_samples"]:
            raise ValueError("预测峰值或削波计数不合法")
        audio_path = Path(row["prediction_path"])
        audio_path = (audio_path if audio_path.is_absolute() else Path(base or ".") / audio_path).resolve()
        if not audio_path.is_file():
            raise FileNotFoundError(f"原始预测不存在：{audio_path}")
        info = sf.info(audio_path)
        audio, rate = sf.read(audio_path, dtype="float32", always_2d=True)
        if (info.format != PREDICTION_AUDIO_FORMATS.get(audio_path.suffix.lower())
                or info.channels != 1 or info.subtype != "PCM_16" or rate != row["sample_rate"]
                or audio.shape != (row["num_samples"], 1) or not np.isfinite(audio).all()
                or waveform_sha256(audio[:, 0]) != row["waveform_sha256"]):
            raise ValueError(f"原始预测的声明、格式或内容不一致：{audio_path}")
        row["prediction_path"] = str(audio_path)
        grouped[row["sample_id"]].append(row)
    expected = None if samples is None else {sample["sample_id"]: sample for sample in samples}
    if expected is not None and (len(expected) != len(samples) or set(expected) != set(grouped)):
        raise ValueError("预测与测试样本清单不一致或样本编号重复")
    for sample_id, entries in grouped.items():
        entries.sort(key=lambda row: row["prediction_index"])
        count = entries[0]["prediction_count"]
        if [row["prediction_index"] for row in entries] != list(range(count)):
            raise ValueError(f"预测槽位重复或不完整：{sample_id}")
        for row in entries:
            if any(row[field] != entries[0][field] for field in ("prediction_count", "mixture_path", "sample_rate", "num_samples")):
                raise ValueError(f"同一样本的预测声明冲突：{sample_id}")
        if expected is not None:
            sample = expected[sample_id]
            if (sample["sample_rate"] != entries[0]["sample_rate"] or sample["num_samples"] != entries[0]["num_samples"]
                    or sample["target_count"] is not None and sample["target_count"] != count):
                raise ValueError(f"原始输出数量或音频声明与当前数据不一致：{sample_id}")
    return dict(grouped)


def read_predictions(path, samples=None):
    """读取规范原始清单，不接受评估排列或中间版本字段。"""
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or set(fields) != set(PREDICTION_FIELDS):
            raise ValueError(f"原始预测表头不完整或包含重复字段：{path}")
        rows = list(reader)
    return validate_predictions(rows, samples, path.parent)


def require_full_prediction_audio(state, context):
    """拒绝将已裁剪音频当作完整测试集用于补评或后处理。"""
    retention = state.get("audio_retention", {})
    if retention and retention["saved_samples"] < retention["total_samples"]:
        raise ValueError(
            f"{context}需要完整测试集音频，当前仅保留 {retention['saved_samples']}/"
            f"{retention['total_samples']} 条；请重新运行 infer_evaluate，"
            "并设置 save_audio_count: null 保存全部音频"
        )


def retain_prediction_audio(dataset_dir, output_name, samples, limit, *, legacy_layout=False):
    """按完整清单顺序保留前若干样本的全部输出，评估和全量统计由调用方保留。"""
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("save_audio_count 必须为正整数或 null")
    if (not isinstance(output_name, str) or not output_name or Path(output_name).name != output_name
            or output_name in {".", ".."}):
        raise ValueError("音频保留需要合法的单层输出名称")
    dataset = Path(dataset_dir).expanduser().absolute()
    directory = dataset / (output_name if legacy_layout else output_directory(output_name))
    audio = directory / "audio"
    manifest = directory / "outputs.csv"
    if any(path.is_symlink() for path in (dataset, directory, audio, manifest)):
        raise ValueError("音频保留目录和预测清单不允许使用符号链接")
    if not audio.is_dir() or not manifest.is_file():
        raise ValueError("音频保留需要已发布的 audio 目录和 outputs.csv")
    directory, audio = directory.resolve(), audio.resolve()
    sample_ids = [sample["sample_id"] for sample in samples]
    if (not sample_ids or any(not isinstance(name, str) or not name for name in sample_ids)
            or len(set(sample_ids)) != len(sample_ids)):
        raise ValueError("音频保留需要非空且无重复的完整测试清单")
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or set(fields) != set(PREDICTION_FIELDS):
            raise ValueError("音频保留需要完整的原始预测表头")
        rows = list(reader)
    paths = []
    for row in rows:
        path = Path(row["prediction_path"])
        path = path if path.is_absolute() else directory / path
        if path.is_symlink() or path.absolute().parent != audio or path.resolve().parent != audio:
            raise ValueError("预测音频必须是当前 audio 目录直属的真实文件")
        paths.append(path.resolve())
    if len(set(paths)) != len(paths) or set(audio.iterdir()) != set(paths):
        raise ValueError("audio 目录与预测清单不一致，拒绝裁剪未明确登记的文件")
    indexed = validate_predictions(rows, base=directory)
    current_ids = set(indexed)
    prefix = sample_ids[:len(current_ids)]
    if current_ids != set(prefix):
        raise ValueError("已保存预测必须完整覆盖测试清单的连续前缀")
    wanted = len(sample_ids) if limit is None else min(limit, len(sample_ids))
    if wanted > len(prefix):
        raise ValueError("部分推理音频已移除，无法提高保留数量；请重新运行推理恢复音频")
    for sample in samples[:len(prefix)]:
        first = indexed[sample["sample_id"]][0]
        if any(sample.get(key) is not None and sample[key] != first[key]
               for key in ("sample_rate", "num_samples")):
            raise ValueError(f"预测音频与测试清单的声明不一致：{sample['sample_id']}")
        if sample.get("target_count") not in (None, first["prediction_count"]):
            raise ValueError(f"预测音频数量与测试清单不一致：{sample['sample_id']}")
    counts = [sample.get("target_count") for sample in samples]
    if all(type(count) is int and count > 0 for count in counts):
        total_files = sum(counts)
    elif len(prefix) == len(sample_ids):
        total_files = len(rows)
    else:
        state_path = dataset / "run.json"
        if state_path.is_symlink():
            raise ValueError("音频保留的 run.json 不允许使用符号链接")
        state = (json.loads(state_path.read_text(encoding="utf-8"))["outputs"][output_name]
                 if state_path.is_file() else {})
        predictions = state.get("prediction_counts", {})
        prior = state.get("audio_retention", {})
        if set(predictions) == set(sample_ids) and all(type(count) is int and count > 0 for count in predictions.values()):
            total_files = sum(predictions.values())
        elif prior.get("total_samples") == len(sample_ids) and type(prior.get("total_audio_files")) is int:
            total_files = prior["total_audio_files"]
        else:
            raise ValueError("已裁剪清单缺少完整预测数量，无法核对全量音频统计")
    keep_ids = sample_ids[:wanted]
    kept = [row for sample_id in keep_ids for row in indexed[sample_id]]
    removed = [row for sample_id in prefix[wanted:] for row in indexed[sample_id]]
    if total_files < len(rows):
        raise ValueError("全量音频数量小于已保存数量，拒绝修改不一致的记录")
    if removed:
        write_csv(manifest, kept, PREDICTION_FIELDS)
        for row in removed:
            path = Path(row["prediction_path"])
            if path.is_symlink() or path.parent != audio or path.resolve().parent != audio:
                raise ValueError("删除前预测音频路径发生变化，已停止裁剪")
            path.unlink()
    return {"limit": limit, "total_samples": len(sample_ids), "saved_samples": wanted,
            "total_audio_files": total_files, "saved_audio_files": len(kept), "sample_ids": keep_ids}


def publish_output(staged, destination, rows, samples):
    """完整回读临时波形后替换所选输出目录，不触及其他输出或测试集。"""
    staged, destination = Path(staged).resolve(), Path(destination).resolve()
    if staged == destination or not staged.is_dir() or destination.is_symlink():
        raise ValueError("推理暂存或发布目录不合法")
    indexed = validate_predictions(rows, samples)
    ordered = [row for sample_id in sorted(indexed) for row in indexed[sample_id]]
    for row in ordered:
        path = Path(row["prediction_path"])
        if not path.is_relative_to(staged / "audio"):
            raise ValueError("暂存预测越过当前 output/audio 目录")
    write_csv(staged / "outputs.csv", ordered, PREDICTION_FIELDS)
    read_predictions(staged / "outputs.csv", samples)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        shutil.rmtree(destination)
    os.replace(staged, destination)
    for row in ordered:
        row["prediction_path"] = str(destination / Path(row["prediction_path"]).relative_to(staged))
    write_csv(destination / "outputs.csv", ordered, PREDICTION_FIELDS)
    return read_predictions(destination / "outputs.csv", samples)


def inspect_output_states(root, dataset_names=None, output_names=None, *, legacy_layout=False):
    """按冻结目录规则核对清单 SHA，供自动恢复选择推理或纯评估。"""
    import hashlib

    root = Path(root).expanduser().resolve()
    names = list(dataset_names) if dataset_names is not None else (sorted(path.name for path in root.iterdir() if path.is_dir() and (path / "run.json").is_file()) if root.is_dir() else [])
    outputs = ["model"] if output_names is None else list(output_names)
    states, inferred, evaluated = {}, [], []
    for name in names:
        path = root / name / "run.json"
        info = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        states[name] = {}
        for output in outputs:
            state = dict(info.get("outputs", {}).get(output, {}))
            directory = output if legacy_layout else output_directory(output)
            manifest = root / name / directory / "outputs.csv"
            ready = state.get("inference_status") == "completed" and manifest.is_file()
            if ready:
                ready = hashlib.sha256(manifest.read_bytes()).hexdigest() == state.get("manifest_sha256")
            scored = state.get("evaluation_status") == "completed"
            if ready and state.get("prediction_naming") == "localization_npz":
                from utils.inference.localization_output import read_localization_predictions

                try:
                    read_localization_predictions(manifest, state["input_identity"]["samples"])
                except (OSError, KeyError, TypeError, ValueError):
                    ready = False
                # 预测无损但任一报告缺失时，仅需重新评估。
                reports = state.get("metric_metadata", {}).get("report_sha256", {})
                for relative in ("overall.txt", "summary.csv", f"{directory}/metrics.csv", f"{directory}/summary.json"):
                    report = root / name / relative
                    if not report.is_file() or hashlib.sha256(report.read_bytes()).hexdigest() != reports.get(relative):
                        scored = False
                        break
            inferred.append(ready)
            evaluated.append(ready and scored)
            states[name][output] = state
    all_inferred, all_evaluated = bool(inferred) and all(inferred), bool(evaluated) and all(evaluated)
    if not all_evaluated and any(
        state.get("audio_retention")
        and state["audio_retention"]["saved_samples"] < state["audio_retention"]["total_samples"]
        for outputs in states.values() for state in outputs.values()
    ):
        # 评估尚未全部完成时，裁剪分支需要重新推理，不能直接复用整组音频补评。
        all_inferred = False
    return {"all_inferred": all_inferred, "all_evaluated": all_evaluated,
            "inference_status": "completed" if all_inferred else "pending",
            "evaluation_status": "completed" if all_evaluated else "pending", "datasets": states}
