"""将规范样本整理为统一批次，校验监督目标、有效长度和可选说话人方向。"""

from numbers import Integral

import torch
from torch.nn.functional import pad

from utils.data.data_contract import get_target_count


def collate_batch(samples):
    """按时间轴补齐混合与目标，保留真实有效长度和未知场景人数。"""
    if not samples:
        raise ValueError("不能整理空 batch")
    normalized = []
    for sample in samples:
        sample_id = sample.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise ValueError("样本必须提供非空 sample_id")
        mixture = torch.as_tensor(sample["mixture"], dtype=torch.float32)
        targets = torch.as_tensor(sample["targets"], dtype=torch.float32)
        if mixture.ndim != 2 or targets.ndim != 2 or mixture.shape[-1] != targets.shape[-1]:
            raise ValueError(f"样本 {sample_id} 必须使用时间轴一致的 mixture[C,T] 和 targets[S,T]")
        length = sample["valid_length"]
        if isinstance(length, bool) or not isinstance(length, Integral) or not 0 < length <= mixture.shape[-1]:
            raise ValueError(f"样本 {sample_id} 的 valid_length 不合法")
        count = get_target_count(sample)
        if targets.shape[0] != count:
            raise ValueError(f"样本 {sample_id} 的 target_count 与 targets 不一致")
        people = sample.get("num_speakers")
        if people is not None and (isinstance(people, bool) or not isinstance(people, Integral) or people < count):
            raise ValueError(f"样本 {sample_id} 的 num_speakers 必须为不小于目标数的整数或 None")
        sample_rate = sample["sample_rate"]
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, Integral) or sample_rate <= 0:
            raise ValueError(f"样本 {sample_id} 的 sample_rate 必须为正整数")
        if mixture.shape[0] <= 0 or not torch.isfinite(mixture).all() or not torch.isfinite(targets).all():
            raise ValueError(f"样本 {sample_id} 的波形通道为空或含非有限值")
        for target, waveform in enumerate(targets[:, :int(length)]):
            if not torch.any(waveform != 0):
                raise ValueError(f"样本 {sample_id} 的目标 {target} 有效片段全静音")
        entry = {
            "sample_id": sample_id.strip(), "mixture": mixture, "targets": targets,
            "valid_length": int(length), "sample_rate": int(sample_rate),
            "target_count": count, "num_speakers": None if people is None else int(people),
        }
        if "speaker_doas_deg" in sample:
            directions = torch.as_tensor(sample["speaker_doas_deg"], dtype=torch.float32)
            if directions.shape != (count, 2) or not torch.isfinite(directions).all():
                raise ValueError(f"样本 {sample_id} 的 speaker_doas_deg 必须为有限的 [S,2]")
            if torch.any((directions[:, 0] < 0) | (directions[:, 0] >= 360) | (directions[:, 1].abs() > 90)):
                raise ValueError(f"样本 {sample_id} 的方向角度超出范围")
            entry["speaker_doas_deg"] = directions
        normalized.append(entry)
    if len({sample["sample_id"] for sample in normalized}) != len(normalized):
        raise ValueError("同一 batch 内 sample_id 不得重复")
    if any(len({sample[field] for sample in normalized}) != 1 for field in ("target_count", "sample_rate")) or len({sample["mixture"].shape[0] for sample in normalized}) != 1:
        raise ValueError("同一 batch 的目标数、通道数和采样率必须一致")
    max_length = max(sample["mixture"].shape[-1] for sample in normalized)
    batch = {
        "sample_id": [sample["sample_id"] for sample in normalized],
        "mixture": torch.stack([pad(sample["mixture"], (0, max_length - sample["mixture"].shape[-1])) for sample in normalized]),
        "targets": torch.stack([pad(sample["targets"], (0, max_length - sample["targets"].shape[-1])) for sample in normalized]),
        "valid_lengths": torch.tensor([sample["valid_length"] for sample in normalized], dtype=torch.long),
        "sample_rate": normalized[0]["sample_rate"], "target_count": normalized[0]["target_count"],
        "num_speakers": [sample["num_speakers"] for sample in normalized],
    }
    directions = ["speaker_doas_deg" in sample for sample in normalized]
    if any(directions):
        if not all(directions):
            raise ValueError("同一 batch 必须具有相同的方向存在性")
        batch["speaker_doas_deg"] = torch.stack([sample["speaker_doas_deg"] for sample in normalized])
    return batch


def to_device(batch, device):
    """递归迁移张量，保留 sample_id 与物理人数等非张量信息。"""
    if torch.is_tensor(batch):
        return batch.to(device, non_blocking=True)
    if isinstance(batch, dict):
        return {key: to_device(value, device) for key, value in batch.items()}
    if isinstance(batch, tuple):
        return tuple(to_device(value, device) for value in batch)
    if isinstance(batch, list):
        return [to_device(value, device) for value in batch]
    return batch
