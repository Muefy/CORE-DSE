"""对齐 SimMC 的 CSV 与逐场合成记录，为 IPDNet2 提供全部说话人的三维位置。"""

import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from torch.utils.data import Dataset


def load_localization_data(data_root, splits, network_config, sound_speed):
    """单次扫描合成记录，按 split 和样本号关联混合语音，保留真实距离与原始通道顺序。"""
    root = Path(data_root)
    slots = network_config["max_sources"]
    rows = {}
    for split in splits:
        with (root / split / f"{split}.csv").open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                key = (split, row["sample_id"])
                if key in rows:
                    raise ValueError(f"{key} 在 CSV 中重复")
                rows[key] = row
    records = {split: [] for split in splits}
    mics = None
    with (root / "synthesis_metadata.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            split = item["split"]
            if split not in records:
                continue
            key = split, item["sample_id"]
            row = rows.pop(key)
            scene = item["scene"]
            center = np.asarray(scene["array_center_m"])
            current = np.asarray(scene["microphone_positions_m"]) - center
            if mics is None:
                mics = current
                if mics.shape != (network_config["n_channels"], 3) or np.any(np.abs(mics[:, 2]) > 1e-7):
                    raise ValueError("此配置要求水平阵列且通道数与数据一致")
            if np.max(np.abs(current - mics)) > 1e-7 or item["acoustics"]["sound_speed"] != sound_speed:
                raise ValueError(f"{key} 阵列或声速不一致")
            xyz = np.asarray(scene["speaker_positions_m"]) - center
            count = int(row["num_speakers"])
            if not 1 <= count <= slots or xyz.shape != (count, 3):
                raise ValueError(f"{key} 声源数与坐标或网络槽位数不符")
            target = int(row["target_index"])
            if not 0 <= target < count or target != item["audio_plan"]["target_index"]:
                raise ValueError(f"{key} 目标编号不一致")
            x, y, z = xyz.T
            azimuth = np.degrees(np.arctan2(y, x))
            elevation = np.degrees(np.arctan2(z, np.hypot(x, y)))
            labels = np.asarray(json.loads(row["speaker_doas_deg"]))
            delta = (90 - azimuth - labels[:, 0] + 180) % 360 - 180
            if np.max(np.abs(delta)) > 0.001 or np.max(np.abs(elevation - labels[:, 1])) > 0.001:
                raise ValueError(f"{key} 说话人坐标与 CSV 角度不一致")
            positions = np.zeros((slots, 3), dtype=np.float32)
            directions = np.zeros((slots, 2), dtype=np.float32)
            positions[:count] = xyz
            # 仅定位评测折叠俯仰，原三维坐标用于近场相位差监督。
            directions[:count] = np.column_stack((azimuth, np.abs(elevation)))
            records[split].append((row["sample_id"], row["mixture_path"], positions, directions, count, target))
    if rows or any(not part for part in records.values()):
        raise ValueError("合成记录与 CSV 样本未完整配对")
    return mics.astype(np.float32), records


class LocalizationDataset(Dataset):
    """从给定 split 的已核验记录读取固定时长的多通道混合语音。"""

    def __init__(self, data_root, split, records, network_config, length_in_seconds):
        self.root = Path(data_root) / split
        self.records = records
        self.sample_rate = network_config["sample_rate"]
        self.shape = (round(length_in_seconds * self.sample_rate), network_config["n_channels"])
        # 所有样本都监督固定槽数，包括空槽，采样时不按说话人数丢弃尾批。
        self.target_counts = [network_config["max_sources"]] * len(records)

    def __len__(self):
        """返回本划分内的样本数。"""
        return len(self.records)

    def __getitem__(self, index):
        """只读取混合音频，定位监督不使用任何参考语音。"""
        key, path, xyz, doa, count, target = self.records[index]
        waveform, rate = sf.read(self.root / path, frames=self.shape[0], dtype="float32", always_2d=True)
        if rate != self.sample_rate or waveform.shape != self.shape:
            raise ValueError(f"{key} 采样率、通道数或时长不符合配置")
        return {"sample_id": key, "waveform": waveform, "xyz": xyz, "doa": doa,
                "count": count, "target_index": target}
