"""将独立 Dataset 的样本转换为统一波形batch，检查源数并保留有效长度。"""

from numbers import Integral

import torch
from torch.nn.functional import pad

from utils.data.data_contract import get_target_count


def collate_batch(samples):
    """校验配对波形及方向后补齐时间轴，返回统一的batch字典。"""
    if not samples:
        raise ValueError("不能整理空batch")
    normalized = []
    for sample in samples:
        uid = str(sample.get("uid", "")).strip()
        if not uid:
            raise ValueError("Dataset 样本必须提供非空 uid")
        noisy = torch.as_tensor(sample["noisy"], dtype=torch.float32)
        references = torch.as_tensor(sample["references"], dtype=torch.float32)
        if noisy.ndim != 2 or references.ndim != 2:
            raise ValueError(f"样本 {uid} 必须使用 noisy[C,T] 和 references[S,T]")
        if noisy.shape[-1] != references.shape[-1]:
            raise ValueError(f"样本 {uid} 的mixture与参考长度不一致")
        length = int(sample["length"])
        if length != sample["length"] or not 0 < length <= noisy.shape[-1]:
            raise ValueError(f"样本 {uid} 的有效长度不合法：{sample['length']}")
        target_count = get_target_count(sample)
        if target_count != references.shape[0]:
            raise ValueError(f"样本 {uid} 的 target_count 与参考目标数不一致")
        scene_value = sample.get("scene_speaker_count")
        scene_count = None if scene_value is None else int(scene_value)
        if scene_count is not None and (
            isinstance(scene_value, bool) or not isinstance(scene_value, Integral) or scene_count < target_count
        ):
            raise ValueError(f"样本 {uid} 的场景人数必须为不小于监督目标数的整数或 None")
        sample_rate = int(sample["sample_rate"])
        if sample_rate != sample["sample_rate"] or sample_rate <= 0:
            raise ValueError(f"样本 {uid} 的 sample_rate 必须为正整数")
        if noisy.shape[0] <= 0 or not torch.isfinite(noisy).all() or not torch.isfinite(references).all():
            raise ValueError(f"样本 {uid} 的波形通道为空或包含非有限值")
        entry = {
            "uid": uid, "noisy": noisy, "references": references, "length": length,
            "target_count": target_count, "scene_speaker_count": scene_count,
            "sample_rate": sample_rate,
        }
        if "doa" in sample:
            doa = torch.as_tensor(sample["doa"], dtype=torch.float32)
            if doa.ndim != 2 or doa.shape[0] != target_count or doa.shape[1] not in (1, 2):
                raise ValueError(f"样本 {uid} 的 doa 应为 [S,1] 或 [S,2]")
            if not torch.isfinite(doa).all():
                raise ValueError(f"样本 {uid} 的 doa 包含非有限值")
            entry["doa"] = doa
        normalized.append(entry)
    target_counts = {sample["target_count"] for sample in normalized}
    channel_counts = {sample["noisy"].shape[0] for sample in normalized}
    sample_rates = {sample["sample_rate"] for sample in normalized}
    if len(target_counts) != 1 or len(channel_counts) != 1 or len(sample_rates) != 1 or min(sample_rates) <= 0:
        raise ValueError("同一batch的监督目标数、通道数和采样率必须一致")
    max_length = max(sample["noisy"].shape[-1] for sample in normalized)
    batch = {
        "uid": [sample["uid"] for sample in normalized],
        "noisy": torch.stack([pad(sample["noisy"], (0, max_length - sample["noisy"].shape[-1])) for sample in normalized]),
        "references": torch.stack([pad(sample["references"], (0, max_length - sample["references"].shape[-1])) for sample in normalized]),
        "lengths": torch.tensor([sample["length"] for sample in normalized], dtype=torch.long),
        "sample_rate": normalized[0]["sample_rate"],
        "target_count": normalized[0]["target_count"],
        "scene_speaker_count": [sample["scene_speaker_count"] for sample in normalized],
    }
    directions = ["doa" in sample for sample in normalized]
    if any(directions):
        if not all(directions) or len({sample["doa"].shape[-1] for sample in normalized}) != 1:
            raise ValueError("同一batch必须具有相同的 DOA 存在性和方向维数")
        batch["doa"] = torch.stack([sample["doa"] for sample in normalized])
    return batch


def to_device(batch, device):
    """递归迁移batch中的张量，保留样本 ID 与其他非张量元数据。"""
    if torch.is_tensor(batch):
        return batch.to(device, non_blocking=True)
    if isinstance(batch, dict):
        return {key: to_device(value, device) for key, value in batch.items()}
    if isinstance(batch, tuple):
        return tuple(to_device(value, device) for value in batch)
    if isinstance(batch, list):
        return [to_device(value, device) for value in batch]
    return batch
