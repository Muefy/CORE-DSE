"""为三维定位校验混音、阵列和所有声源的几何信息，保留 CSV 的样本顺序。"""

import csv
import json
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import default_collate

from utils.data.data_contract import _relative_audio_path
from utils.data.metadata_cache import _sha256, _source_state, load_prepared_metadata
from utils.data.offline_wave_dataset import OfflineWaveDataset


def _array_geometry(scene, channels):
    """以阵列中心为原点，按录音通道顺序返回水平阵列坐标。"""
    center = np.asarray(scene["array_center_m"], dtype=float)
    mics = np.asarray(scene["microphone_positions_m"], dtype=float) - center
    if (center.shape != (3,) or mics.shape != (channels, 3) or not np.isfinite(mics).all()
            or np.any(np.abs(mics[:, 2]) > 1e-7)):
        raise ValueError("定位要求有限的水平阵列坐标，麦克风数量须与模型通道数一致")
    return mics


def bind_array_geometry(config):
    """在冻结前读取阵列坐标，所有选中样本将在准备索引时逐条核验。"""
    path = Path(config["data_root"]) / "synthesis_metadata.jsonl"
    with path.open(encoding="utf-8") as stream:
        first = json.loads(next(stream))
    mics = _array_geometry(first["scene"], config["network_config"]["n_channels"])
    if first["acoustics"]["sound_speed"] != config["loss"]["sound_speed"]:
        raise ValueError("声速与合成记录不一致")
    if "array_geometry" in config and (np.shape(config["array_geometry"]) != mics.shape
            or not np.allclose(config["array_geometry"], mics, rtol=0, atol=1e-7)):
        raise ValueError("冻结阵列的麦克风位置或通道顺序已变化")
    config["array_geometry"] = mics.tolist()


def validate_synthesis_metadata(config, saved):
    """核对几何记录内容，续训时允许相同数据迁移根目录。"""
    path = Path(config["data_root"]) / "synthesis_metadata.jsonl"
    if _sha256(path) != saved["sha256"]:
        raise ValueError(f"合成记录与实验快照不一致：{path}")


def _localization_record(item, row, path, slots):
    """对齐样本编号、目标、三维坐标与 CSV 中的有符号角度。"""
    key = item["sample_id"]
    scene = item["scene"]
    xyz = np.asarray(scene["speaker_positions_m"], dtype=float) - scene["array_center_m"]
    count = int(row["num_speakers"])
    target = int(row["target_index"])
    if not 1 <= count <= slots or xyz.shape != (count, 3) or not np.isfinite(xyz).all():
        raise ValueError(f"{key} 声源数与坐标或网络槽位数不符")
    if not 0 <= target < count or target != item["audio_plan"]["target_index"]:
        raise ValueError(f"{key} 目标编号不一致")
    x, y, z = xyz.T
    azimuth = np.degrees(np.arctan2(y, x))
    elevation = np.degrees(np.arctan2(z, np.hypot(x, y)))
    labels = np.asarray(json.loads(row["speaker_doas_deg"]), dtype=float)
    if labels.shape != (count, 2) or not np.isfinite(labels).all():
        raise ValueError(f"{key} 方向标注须为有限的 [声源数, 2] 数组")
    delta = (90 - azimuth - labels[:, 0] + 180) % 360 - 180
    if np.max(np.abs(delta)) > 0.001 or np.max(np.abs(elevation - labels[:, 1])) > 0.001:
        raise ValueError(f"{key} 说话人坐标与 CSV 角度不一致")
    mixture = _relative_audio_path(row["mixture_path"], path, "mixture_path")
    if not mixture.is_file():
        raise FileNotFoundError(f"{key} 混合音频不存在：{mixture}")
    # 所有槽位都参与监督。相位标签保留原始位置，方向评测折叠俯仰。
    return {"sample_id": key, "mixture_path": mixture, "target_paths": [], "target_count": slots,
            "xyz": xyz.tolist(), "doa": np.column_stack((azimuth, np.abs(elevation))).tolist(),
            "num_speakers": count, "target_index": target}


def load_localization_data(data_root, splits, network_config, sound_speed, *, datasets=None):
    """按划分与样本号一次配对所需合成记录，依 CSV 顺序返回定位索引。"""
    root = Path(data_root)
    slots, channels = network_config["max_sources"], network_config["n_channels"]
    pending, records = {}, {split: [] for split in splits}
    for split in splits:
        options = datasets[split] if datasets is not None else {}
        path = Path(options.get("csv_path", root / split / f"{split}.csv"))
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in islice(csv.DictReader(stream), options.get("num_data_tot")):
                key = (split, row["sample_id"])
                if not key[1].strip() or key in pending:
                    raise ValueError(f"CSV 样本号为空或重复：{key}")
                pending[key] = (len(records[split]), row, path)
                records[split].append(None)
    mics = None
    with (root / "synthesis_metadata.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            split = item["split"]
            key = (split, item["sample_id"])
            if key not in pending:
                continue
            index, row, path = pending[key]
            if records[split][index] is not None:
                raise ValueError(f"合成记录重复：{key}")
            current = _array_geometry(item["scene"], channels)
            if mics is None:
                mics = current
            if np.max(np.abs(current - mics)) > 1e-7 or item["acoustics"]["sound_speed"] != sound_speed:
                raise ValueError(f"{key} 阵列或声速不一致")
            records[split][index] = _localization_record(item, row, path, slots)
    if any(not part or None in part for part in records.values()):
        raise ValueError("合成记录与 CSV 样本未完整配对")
    return mics, records


def prepare_localization_indices(config, indices):
    """核对冻结数据和解码网格，按两个 CSV 路径提供共享索引。"""
    root = Path(config["data_root"])
    datasets = {Path(config[key]["csv_path"]).parent.name: config[key]
                for key in ("train_dataset", "validation_dataset")}
    paths = [root / "synthesis_metadata.jsonl", *(Path(d["csv_path"]) for d in datasets.values())]
    states = [_source_state(path) for path in paths]
    validate_synthesis_metadata(config, indices["synthesis_metadata"])
    mics, records = load_localization_data(
        root, datasets, config["network_config"], config["loss"]["sound_speed"], datasets=datasets,
    )
    if states != [_source_state(path) for path in paths]:
        raise ValueError("定位索引准备期间源文件发生变化")
    if not np.allclose(mics, config["array_geometry"], rtol=0, atol=1e-7):
        raise ValueError("样本阵列与冻结阵列不一致")
    low, high = config["decoder"]["elevation_range_deg"]
    for split, rows in records.items():
        if any(not low <= el <= high for row in rows for _, el in row["doa"]):
            raise ValueError(f"搜索网格未覆盖 {split} 中的折叠俯仰角")
    return {options["csv_path"]: records[key] for key, options in datasets.items()}


class LocalizationDataset(OfflineWaveDataset):
    """沿用项目混音读取与随机裁剪规则，返回每个说话人的位置及方向。"""

    TASK = "localization_3d"

    def __init__(self, csv_path, max_sources, sample_rate=16000, length_in_seconds=4, num_channels=8,
                 num_data_tot=None, random_start_point=False, train=True, seed=10, records=None):
        """读取已核验的定位索引，按模型槽位数补齐几何标签。"""
        self.max_sources = max_sources
        self.records = records
        super().__init__(csv_path, length_in_seconds, sample_rate, random_start_point, train, seed,
                         num_channels, num_data_tot)

    def _load_metadata(self, num_data_tot):
        """各 rank 只加载当前划分的索引，单元测试可直接传入已配对的记录。"""
        if self.records is not None:
            return self.records
        samples = load_prepared_metadata(self.csv_path, self.TASK, num_data_tot=num_data_tot)
        if samples is None:
            raise ValueError("须通过训练入口准备定位索引，或传入已核验的 records")
        return samples

    def __getitem__(self, index):
        """只读取混音，返回有效长度及未折叠位置、折叠方向两种标签。"""
        sample = self.samples[index]
        mixture, _, length = self._read_aligned(sample)
        if length < self.segment_samples:
            raise ValueError(f"{sample['sample_id']} 定位训练和验证要求完整片段，当前只有 {length} 个采样点")
        count = sample["num_speakers"]
        xyz = torch.zeros(self.max_sources, 3)
        doa = torch.zeros(self.max_sources, 2)
        xyz[:count] = torch.as_tensor(sample["xyz"])
        doa[:count] = torch.as_tensor(sample["doa"])
        return {"sample_id": sample["sample_id"], "mixture": mixture, "valid_length": length,
                "sample_rate": self.sample_rate, "xyz": xyz, "doa": doa, "count": count,
                "target_index": sample["target_index"]}


def collate_localization(samples):
    """将固定时长混音和补齐的几何标签堆叠为定位批次。"""
    batch = default_collate(samples)
    batch["valid_lengths"] = batch.pop("valid_length")
    batch["sample_rate"] = samples[0]["sample_rate"]
    return batch
