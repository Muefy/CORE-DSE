"""复用统一元数据契约读取完整音频，分别记录预测输入与评估标注身份。"""

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf

from utils.data.data_contract import _relative_audio_path, read_metadata


def file_sha256(path):
    """按块记录文件内容校验值，不把绝对路径作为内容身份。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_sha256(value):
    """按稳定 JSON 编码计算规范输入定义的身份。"""
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def waveform_sha256(value):
    """对小端连续 float32 波形计算跨平台内容校验值。"""
    return hashlib.sha256(np.ascontiguousarray(value, dtype="<f4").tobytes()).hexdigest()


def audio_identity(path, channel=None):
    """检查完整音频并保存头、文件属性及实际解码波形身份。"""
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"音频不存在：{path}")
    info = sf.info(path)
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if audio.shape != (info.frames, info.channels) or rate != info.samplerate or not info.frames:
        raise ValueError(f"音频头与实际读取长度不一致：{path}")
    if not np.isfinite(audio).all():
        raise ValueError(f"完整音频含 NaN 或 Inf：{path}")
    if channel is not None:
        if not 0 <= channel < info.channels:
            raise ValueError(f"目标音频不存在通道 {channel}：{path}")
        audio = audio[:, channel]
        if not np.any(audio != 0):
            raise ValueError(f"有效目标参考全静音：{path}")
    stat = path.stat()
    return {"path": str(path), "sample_rate": int(rate), "num_samples": int(info.frames),
            "channels": int(info.channels), "subtype": info.subtype,
            "size_bytes": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns),
            "waveform_sha256": waveform_sha256(audio)}


def _localization_inputs(csv_path):
    """定位模型的推理输入只读编号和混音，人数、方向及参考均不传给 worker。"""
    samples = []
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"sample_id", "mixture_path"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"定位索引需含 sample_id 与 mixture_path：{csv_path}")
        for row in reader:
            key = (row["sample_id"] or "").strip()
            if not key or None in row:
                raise ValueError(f"定位索引第 {reader.line_num} 行不合法")
            samples.append({"sample_id": key, "mixture_path": _relative_audio_path(
                row["mixture_path"], csv_path, "mixture_path"), "target_paths": []})
    if not samples:
        raise ValueError(f"定位索引为空：{csv_path}")
    return samples


def build_samples(dataset, task, for_evaluation=False, sample_ids=None, *, target_type=None):
    """解析统一元数据并读取混合音频，评估可指定已有标注中的目标类型。"""
    samples = _localization_inputs(dataset["csv_path"]) if task == "localization_3d" else read_metadata(
        dataset["csv_path"], task, require_targets=False, target_count=dataset.get("target_count"),
        target_type=target_type, sample_ids=sample_ids,
    )
    output_names = set()
    for sample in samples:
        sample_id = sample["sample_id"]
        if sample_id in {".", ".."} or any(char in sample_id for char in '/\\:<>"|?*') or any(ord(char) < 32 for char in sample_id):
            raise ValueError(f"sample_id 必须是安全的单级标识：{sample_id!r}")
        output_name = os.path.normcase(sample_id)
        if output_name in output_names:
            raise ValueError(f"sample_id 在当前文件系统中产生重复输出：{sample_id}")
        output_names.add(output_name)
        sample["mixture_path"] = str(sample["mixture_path"])
        sample["target_paths"] = [str(path) for path in sample["target_paths"]]
        identity = audio_identity(sample["mixture_path"])
        if identity["sample_rate"] != dataset["sample_rate"] or identity["channels"] != dataset["num_channels"]:
            raise ValueError(f"混合音频采样率或通道数与配置不一致：{sample_id}")
        sample.update(sample_rate=identity["sample_rate"], num_samples=identity["num_samples"], mixture_identity=identity)
        directions = sample.get("speaker_doas_deg", [])
        sample["query_doas_deg"] = (
            [[pair[0]] if task == "extraction_2d" or dataset["dimension"] == 2 else list(pair) for pair in directions]
            if task in {"extraction_2d", "extraction_3d", "doa_separation"} else []
        )
        sample["target_identities"] = []
        if for_evaluation:
            for target_path in sample["target_paths"]:
                target = audio_identity(target_path, dataset["target_channel"])
                if target["sample_rate"] != identity["sample_rate"] or target["num_samples"] != identity["num_samples"]:
                    raise ValueError(f"目标参考与混合采样率或长度不一致：{sample_id}，{target_path}")
                sample["target_identities"].append(target)
    return samples


def input_identity(dataset, samples, task, count_conditioned=False):
    """绑定实际预测输入，不因参考顺序、补标签或 CSV 排版改变而失效。"""
    definitions = []
    for sample in sorted(samples, key=lambda item: item["sample_id"]):
        audio = sample["mixture_identity"]
        definitions.append({"sample_id": sample["sample_id"],
                            "sample_rate": audio["sample_rate"], "num_samples": audio["num_samples"],
                            "channels": audio["channels"], "waveform_sha256": audio["waveform_sha256"],
                            "query_doas_deg": sample["query_doas_deg"],
                            "query_target_count": sample["target_count"] if count_conditioned else None})
    return {"input_sha256": json_sha256({"task": task, "samples": definitions}),
            "csv_path": dataset["csv_path"], "csv_sha256": file_sha256(dataset["csv_path"]),
            "samples": definitions,
            "audio_files": [sample["mixture_identity"] for sample in samples]}


def annotation_identity(samples):
    """单独记录本轮参考、顺序及方向，评估不复用旧的 PIT 结果。"""
    return [{"sample_id": sample["sample_id"], "target_paths": sample["target_paths"],
             "target_indices": sample["target_indices"], "speaker_doas_deg": sample.get("speaker_doas_deg", []),
             "num_speakers": sample["num_speakers"], "audio_files": sample["target_identities"]}
            for sample in samples]


def read_sample(sample, dataset, load_targets=True):
    """完整读取混合及可选目标，核对内容身份，禁止静默补齐或截断。"""
    mixture, rate = sf.read(sample["mixture_path"], dtype="float32", always_2d=True)
    expected = sample["mixture_identity"]
    if (rate != expected["sample_rate"] or mixture.shape != (sample["num_samples"], dataset["num_channels"])
            or not np.isfinite(mixture).all() or waveform_sha256(mixture) != expected["waveform_sha256"]):
        raise ValueError(f"混合音频在预检后发生变化：{sample['sample_id']}")
    targets = []
    if load_targets:
        for index, target_path in enumerate(sample["target_paths"]):
            audio, target_rate = sf.read(target_path, dtype="float32", always_2d=True)
            if (target_rate != rate or len(audio) != sample["num_samples"]
                    or audio.shape[1] <= dataset["target_channel"]):
                raise ValueError(f"目标参考采样率、长度或通道不一致：{target_path}")
            target = audio[:, dataset["target_channel"]]
            if not np.isfinite(target).all() or not np.any(target != 0):
                raise ValueError(f"目标参考全静音或含非有限值：{target_path}")
            identities = sample.get("target_identities", [])
            if identities and waveform_sha256(target) != identities[index]["waveform_sha256"]:
                raise ValueError(f"目标参考在预检后发生变化：{target_path}")
            targets.append(target)
    return np.ascontiguousarray(mixture.T), np.stack(targets) if targets else None
