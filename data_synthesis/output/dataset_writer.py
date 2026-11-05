"""保存混合及全说话人目标，回读核验音频，并原子发布训练清单与详细元数据。"""

import csv
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf


CSV_FIELDS = ("sample_id", "mixture_path", "target_paths", "speaker_doas_deg", "num_speakers", "target_index")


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


def signal_statistics(signal):
    """计算真实有效音频的峰值及 RMS，不用稳定项掩盖静音。"""
    signal = np.asarray(signal, dtype=np.float64)
    if signal.size == 0 or not np.isfinite(signal).all():
        raise ValueError("音频为空或含非有限数值")
    power = float(np.mean(signal * signal))
    if power <= 0:
        raise ValueError("有效音频全静音")
    return {"peak": float(np.max(np.abs(signal))), "rms_dbfs": float(10 * np.log10(power))}


def _write_wave(path, audio, config):
    """先写独占临时 WAV，回读校验后发布，返回量化诊断信息。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"拒绝覆盖已有音频：{path}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    sf.write(str(temporary), audio, int(config["sample_rate"]), subtype=config["wav_subtype"], format="WAV")
    decoded, sample_rate = sf.read(str(temporary), dtype="float64", always_2d=True)
    expected = np.asarray(audio, dtype=np.float64)
    expected = expected[:, None] if expected.ndim == 1 else expected
    if sample_rate != config["sample_rate"] or decoded.shape != expected.shape:
        raise ValueError(f"写入回读后的采样率或形状不一致：{path}")
    stats = signal_statistics(decoded)
    # 多通道混合统计与 RMS 电平基准统一使用第0麦克风。
    stats["rms_dbfs"] = signal_statistics(decoded[:, 0])["rms_dbfs"]
    error_power = float(np.mean((decoded - expected) ** 2))
    original_power = float(np.mean(expected * expected))
    stats["quantization_snr_db"] = None if error_power == 0 else float(10 * np.log10(original_power / error_power))
    quantization_step = {"PCM_16": 2.0 ** -15, "PCM_24": 2.0 ** -23, "PCM_32": 2.0 ** -31}.get(config["wav_subtype"], 0.0)
    tolerance = max(quantization_step, 4 * np.finfo(np.float32).eps)
    if stats["peak"] > float(config["peak_limit"]) + tolerance:
        raise ValueError(f"写入音频超过共同峰值上限：{path}")
    os.replace(temporary, path)
    return stats


def write_audio_sample(root, split, sample_id, mixture, targets, directions, config):
    """写出一条混合与全部单通道 targets，返回训练行及回读统计。"""
    sample_id = str(sample_id)
    if not sample_id or Path(sample_id).name != sample_id or any(char in sample_id for char in ("/", "\\", ":")):
        raise ValueError("sample_id 必须为单个安全文件名")
    mixture, targets = np.asarray(mixture), np.asarray(targets)
    if mixture.ndim != 2 or targets.ndim != 2 or mixture.shape[1] != targets.shape[1]:
        raise ValueError("mixture/targets 须为 [C,T]/[S,T] 且长度相同")
    if len(directions) != targets.shape[0] or targets.shape[0] < 1:
        raise ValueError("目标数量与 DOA 数量不一致")
    signal_statistics(mixture)
    for target in targets:
        signal_statistics(target)
    split_root = Path(root) / split
    mixture_relative = f"mixture/{sample_id}.wav"
    mixture_stats = _write_wave(split_root / mixture_relative, mixture.T, config)
    target_paths, target_stats = [], []
    for index, target in enumerate(targets):
        relative = f"targets/speaker_{index:02d}/{sample_id}.wav"
        target_stats.append(_write_wave(split_root / relative, target, config))
        target_paths.append(relative)
    row = {
        "sample_id": sample_id, "mixture_path": mixture_relative,
        "target_paths": json.dumps(target_paths, ensure_ascii=False),
        "speaker_doas_deg": format_doas(directions), "num_speakers": len(target_paths), "target_index": 0,
    }
    return row, {"mixture": mixture_stats, "targets": target_stats}


def publish_manifest(root, split, rows, expected_count):
    """检查编号及配对文件后按编号排序，发布完整 split 的六列 CSV。"""
    if len(rows) != expected_count or len({row["sample_id"] for row in rows}) != expected_count:
        raise ValueError(f"{split} 完成数量或样本编号不一致")
    split_root = Path(root) / split
    for row in rows:
        for relative in [row["mixture_path"], *json.loads(row["target_paths"])]:
            if not (split_root / relative).is_file():
                raise FileNotFoundError(f"清单中的音频未完成：{relative}")
    path = split_root / f"{split}.csv"
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: int(row["sample_id"])))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    return path
