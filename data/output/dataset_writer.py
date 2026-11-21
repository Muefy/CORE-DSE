"""保存并核验混合、目标及注册音频，原子发布各划分清单。"""

import csv
import json
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import soundfile as sf

from data.mixing.target_signal import selected_target_types
from data.output.audio_paths import mixture_relative_path, reference_relative_path, sample_number


CSV_FIELDS = ("sample_id", "mixture_path", "target_paths", "speaker_doas_deg", "num_speakers", "target_index")


class QuantizedSilenceError(ValueError):
    """非静音浮点波形经指定编码后变为静音，可以重选素材后重新混合。"""

    def __init__(self, message, *, speaker_index=None, target_type=None):
        super().__init__(message)
        self.speaker_index = speaker_index
        self.target_type = target_type


def _publish_wave(temporary, path):
    """在同一文件系统独占发布已校验音频，不覆盖并发创建的目标。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    os.link(temporary, path)


def json_value(value):
    """将数值和路径转换为可严格序列化的 JSON 值，拒绝隐藏的非有限数。"""
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("元数据包含 NaN 或 Inf")
    return value


def atomic_json(path, value):
    """在同目录写临时文件后发布完整 JSON，避免中断留下半个状态文件。"""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(json_value(value), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def append_metadata(stream, value):
    """由主进程逐条写入详细记录，各 worker 不竞争同一个 JSONL。"""
    stream.write(json.dumps(json_value(value), ensure_ascii=False, allow_nan=False) + "\n")


@contextmanager
def write_jsonl_manifest(path):
    """流式写入临时清单，完成后原子发布，异常时撤销临时文件。"""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    stream = temporary.open("x", encoding="utf-8", newline="\n")
    try:
        with stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def validate_words(words, transcript, length, label):
    """校验非空逐词记录、转写及半开采样区间。"""
    previous_end, tokens = 0, []
    for record in words:
        token, start, end = (record[key] for key in ("word", "start_sample", "end_sample"))
        if (not isinstance(token, str) or not token.strip() or type(start) is not int or type(end) is not int
                or not previous_end <= start < end <= length):
            raise ValueError(f"{label} 的词或词级采样区间无效：{record}")
        previous_end = end
        tokens.append(token)
    if not tokens or " ".join(tokens) != transcript:
        raise ValueError(f"{label} 的转写与逐词记录不一致")


def format_doas(directions):
    """将角度写为保留三位小数的 JSON 数组，仅舍入输出、不修改原始方向。"""
    pairs = []
    for direction in directions:
        if len(direction) != 2:
            raise ValueError("每个 DOA 必须包含方位角和俯仰角")
        azimuth, elevation = map(float, direction)
        if not np.isfinite([azimuth, elevation]).all() or not -90 <= elevation <= 90:
            raise ValueError("DOA 非有限或俯仰角超出 [-90,90]")
        azimuth = round(azimuth % 360.0, 3) % 360.0
        elevation = round(elevation, 3)
        azimuth = 0.0 if azimuth == 0 else azimuth
        elevation = 0.0 if elevation == 0 else elevation
        pairs.append(f"[{azimuth:.3f},{elevation:.3f}]")
    return "[" + ",".join(pairs) + "]"


def _validate_signal(signal):
    """拒绝空、非有限或全零波形，避免写出后由量化掩盖无效值。"""
    if signal.size == 0 or not np.isfinite(signal).all():
        raise ValueError("音频为空或含非有限数值")
    if not signal.any():
        raise ValueError("有效音频全静音")


def _write_wave(path, audio, config, *, timings=None, quantization_snr=True):
    """先写独占临时 WAV，回读校验后发布，返回量化诊断信息。"""
    path = Path(path)
    audio = np.asarray(audio)
    _validate_signal(audio)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"拒绝覆盖已有音频：{path}")
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        started = time.perf_counter()
        sf.write(str(temporary), audio, int(config["sample_rate"]), subtype=config["wav_subtype"], format="WAV")
        if timings is not None:
            timings["wav_write"] += time.perf_counter() - started
        started = time.perf_counter()
        decoded, sample_rate = sf.read(str(temporary), dtype="float64", always_2d=True)
        shape = (audio.shape[0], 1) if audio.ndim == 1 else audio.shape
        if sample_rate != config["sample_rate"] or decoded.shape != shape:
            raise ValueError(f"写入回读后的采样率或形状不一致：{path}")
        if not np.isfinite(decoded).all():
            raise ValueError(f"写入回读后的音频含非有限数值：{path}")
        # RMS 使用 Mic 0，峰值覆盖全部通道。
        reference = decoded[:, 0]
        power = float(np.mean(reference * reference))
        if power <= 0:
            source_reference = audio if audio.ndim == 1 else audio[:, 0]
            if np.any(source_reference != 0):
                raise QuantizedSilenceError(f"指定编码 {config['wav_subtype']} 后的 Mic 0 全静音：{path}")
            raise ValueError(f"写入前的 Mic 0 已全静音：{path}")
        stats = {"peak": float(np.max(np.abs(decoded))), "rms_dbfs": float(10 * np.log10(power))}
        if quantization_snr:
            expected = np.asarray(audio, dtype=np.float64).reshape(shape)
            error_power = float(np.mean((decoded - expected) ** 2))
            original_power = float(np.mean(expected * expected))
            stats["quantization_snr_db"] = (
                None if error_power == 0 else float(10 * np.log10(original_power / error_power))
            )
        quantization_step = {"PCM_16": 2.0 ** -15, "PCM_24": 2.0 ** -23, "PCM_32": 2.0 ** -31}.get(config["wav_subtype"], 0.0)
        tolerance = max(quantization_step, 4 * np.finfo(np.float32).eps)
        if stats["peak"] > float(config["peak_limit"]) + tolerance:
            raise ValueError(f"写入音频超过共同峰值上限：{path}")
        if timings is not None:
            timings["wav_readback"] += time.perf_counter() - started
        started = time.perf_counter()
        _publish_wave(temporary, path)
        if timings is not None:
            timings["wav_write"] += time.perf_counter() - started
        return stats
    finally:
        temporary.unlink(missing_ok=True)


def write_enrollment_sample(split_root, record, audio, config):
    """将一段注册干声写入唯一位置，返回以注册 WAV 为时间基准的清单记录。"""
    speaker_id, enrollment_id = record["speaker_id"], record["enrollment_id"]
    for value in (speaker_id, enrollment_id):
        if (not isinstance(value, str) or not value or value in (".", "..")
                or any(char in value for char in '/\\:*?"<>|')):
            raise ValueError(f"注册标识不是安全路径名称：{value!r}")
    fields = ("enrollment_id", "speaker_id", "utterance_id", "start_sample", "num_samples", "sample_rate",
              "transcript", "words")
    row = {key: record[key] for key in fields}
    provenance_fields = ("enrollment_retry", "rejected_candidates", "seed", "segments", "waveform_sha256")
    row.update({key: record[key] for key in provenance_fields if key in record})
    frames, rate = row["num_samples"], row["sample_rate"]
    audio = np.asarray(audio)
    if (audio.shape != (frames,) or rate != config["sample_rate"]
            or frames != round(rate * config["enrollment_duration"])):
        raise ValueError(f"注册语音采样率或长度不符：{enrollment_id}")
    _validate_signal(audio)
    validate_words(row["words"], row["transcript"], frames, enrollment_id)
    relative = f"enrollment/{speaker_id}/{enrollment_id}.wav"
    # 注册波形保留原始电平，混合与目标的共同限峰系数与其独立。
    _write_wave(Path(split_root) / relative, audio, {**config, "peak_limit": 1.0}, quantization_snr=False)
    row["enrollment_path"] = relative
    return row


def write_audio_sample(root, split, sample_id, mixture, targets, directions, config, *, timings=None):
    """完整暂存并核验一条样本，再独占发布，失败时撤销本次发布。"""
    sample_id = str(sample_id)
    if not sample_id or Path(sample_id).name != sample_id or any(char in sample_id for char in ("/", "\\", ":")):
        raise ValueError("sample_id 必须为单个安全文件名")
    mixture = np.asarray(mixture)
    kinds = selected_target_types(config["target_type"])
    if mixture.ndim != 2 or set(targets) != set(kinds) or not len(directions):
        raise ValueError("混合形状、参考类型或 DOA 数量不符")
    targets = {kind: np.asarray(targets[kind]) for kind in kinds}
    _validate_signal(mixture)
    for kind, waveforms in targets.items():
        if waveforms.shape != (len(directions), mixture.shape[1]):
            raise ValueError(f"{kind} 参考的数量或长度与混合及 DOA 不符")
        for target in waveforms:
            _validate_signal(target)
    formatted_directions = format_doas(directions)
    split_root = Path(root) / split
    mixture_relative = mixture_relative_path(sample_id).as_posix()
    staging_parent = split_root / ".staging"
    staging_parent.mkdir(parents=True, exist_ok=True)
    target_paths = {
        kind: [reference_relative_path(sample_id, kind, index).as_posix() for index in range(len(waveforms))]
        for kind, waveforms in targets.items()
    }
    relative_paths = [mixture_relative, *(relative for paths in target_paths.values() for relative in paths)]
    for relative in relative_paths:
        if (split_root / relative).exists():
            raise FileExistsError(f"拒绝覆盖已有音频：{split_root / relative}")
    with tempfile.TemporaryDirectory(prefix=f"{sample_id}.", dir=staging_parent) as directory:
        staging_root = Path(directory)
        try:
            mixture_stats = _write_wave(staging_root / mixture_relative, mixture.T, config, timings=timings)
        except QuantizedSilenceError as error:
            error.target_type = "mixture"
            raise
        target_stats = {}
        for kind, waveforms in targets.items():
            target_stats[kind] = []
            for index, target in enumerate(waveforms):
                try:
                    stats = _write_wave(staging_root / target_paths[kind][index], target, config, timings=timings)
                except QuantizedSilenceError as error:
                    error.speaker_index, error.target_type = index, kind
                    raise
                target_stats[kind].append(stats)
        published = []
        started = time.perf_counter()
        try:
            for relative in relative_paths:
                staged, destination = staging_root / relative, split_root / relative
                published.append((staged, destination))
                _publish_wave(staged, destination)
        except BaseException:
            for staged, destination in reversed(published):
                # 只撤销仍指向本次暂存 inode 的文件，保护外部替换的内容。
                try:
                    if os.path.samestat(staged.stat(), destination.lstat()):
                        destination.unlink()
                except FileNotFoundError:
                    pass
            raise
        finally:
            if timings is not None:
                timings["wav_write"] += time.perf_counter() - started
    row = {
        "sample_id": sample_id, "mixture_path": mixture_relative,
        "target_paths": json.dumps(target_paths[kinds[0]], ensure_ascii=False),
        "speaker_doas_deg": formatted_directions, "num_speakers": len(directions), "target_index": 0,
    }
    return row, {"mixture": mixture_stats, "targets": target_stats}, target_paths


@contextmanager
def write_split_manifest(root, split, expected_count):
    """顺序核验并写入每条 CSV，达到预期条数后原子发布。"""
    split_root = Path(root) / split
    path = split_root / f"{split}.csv"
    temporary = path.with_name(path.name + ".tmp")
    written = 0
    try:
        with temporary.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
            writer.writeheader()

            def append_row(row, target_paths_by_type):
                """检查编号及所有目标文件，再写入主清单。"""
                nonlocal written
                if written >= expected_count or row["sample_id"] != sample_number(written + 1, expected_count):
                    raise ValueError(f"{split} 样本编号不连续：{row['sample_id']}")
                for relative in [row["mixture_path"], *(path for paths in target_paths_by_type.values() for path in paths)]:
                    if not (split_root / relative).is_file():
                        raise FileNotFoundError(f"清单中的音频未完成：{split}/{relative}")
                writer.writerow(row)
                written += 1

            yield append_row
            if written != expected_count:
                raise ValueError(f"{split} 完成数量不一致：{written}/{expected_count}")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
