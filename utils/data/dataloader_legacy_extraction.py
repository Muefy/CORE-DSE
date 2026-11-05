"""仅为真实旧 Normal/Hard/Harder CSV 提供显式解析，复用规范波形读取。"""

import ast
import math
from pathlib import Path, PureWindowsPath

from utils.data.data_contract import get_target_count, parse_integer, read_metadata
from utils.data.dataloader_extraction import OfflineWaveDataset


def parse_legacy_dataset_row(row, csv_path, task, *, format, require_targets=True,
                             target_count=None, data_path=None, clean_path=None):
    """将指定历史格式转成规范元数据，无参考推理不依赖 clean 文件存在。"""
    if format not in {"legacy_normal", "legacy_hard", "legacy_harder"}:
        raise ValueError(f"未知历史格式：{format}")
    if task not in {"enhancement", "extraction_2d", "extraction_3d"}:
        raise ValueError("真实旧格式只保存唯一 clean 目标，不能用于全目标分离")
    if target_count is not None and get_target_count({"target_count": target_count}) != 1:
        raise ValueError("真实旧数据的监督目标数固定为 1")
    filename = row.get("filename")
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("旧 CSV 必须提供 filename")
    filename = filename.strip()
    if Path(filename).name != filename or PureWindowsPath(filename).name != filename or Path(filename).suffix.lower() != ".wav":
        raise ValueError("旧 filename 必须为带 .wav 后缀的单个文件名")
    csv_parent = Path(csv_path).resolve().parent
    mixture_root = Path(data_path).expanduser().resolve() if data_path is not None else csv_parent / "noisy"
    if clean_path is not None:
        target_root = Path(clean_path).expanduser().resolve()
    elif mixture_root.name == "noisy":
        target_root = mixture_root.parent / "clean"
    else:
        raise ValueError("旧 data_path 不以 noisy 结尾，请显式填写 clean_path")
    mixture, target = mixture_root / filename, target_root / filename
    if not mixture.is_file():
        raise FileNotFoundError(f"旧混合音频不存在：{mixture}")
    if require_targets and not target.is_file():
        raise FileNotFoundError(f"旧目标音频不存在：{target}")
    if mixture.resolve() == target.resolve():
        raise ValueError("旧混合音频不能同时作为目标参考")
    if format == "legacy_normal":
        try:
            direction = [float(row["target_doa_deg"]), 0.0]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("旧 Normal 必须提供有限的 target_doa_deg") from error
        physical_count = 2
        value = row.get("num_speakers")
        if value is not None and str(value).strip() and parse_integer(value, "num_speakers", 1) != 2:
            raise ValueError("旧 Normal 固定为两人场景")
    else:
        try:
            values = ast.literal_eval(str(row["target_doa_sph_deg"]).strip())
            if not isinstance(values, (list, tuple)) or len(values) != 2 or any(isinstance(value, bool) for value in values):
                raise ValueError("三维目标方向应为一对角度")
            direction = [float(value) for value in values]
        except (KeyError, SyntaxError, TypeError, ValueError) as error:
            raise ValueError("旧 Hard/Harder 必须提供 target_doa_sph_deg=(方位角,俯仰角)") from error
        physical_count = parse_integer(row.get("num_speakers"), "num_speakers", 1)
    if not all(math.isfinite(value) for value in direction) or not -90 <= direction[1] <= 90:
        raise ValueError("旧目标方向必须有限且俯仰角位于 [-90,90]")
    direction[0] %= 360.0
    return {
        "sample_id": filename, "mixture_path": mixture.resolve(), "target_paths": [target.resolve()],
        "target_count": 1, "num_speakers": physical_count,
        "speaker_doas_deg": [direction], "target_indices": [0],
    }


class LegacyExtractionDataset(OfflineWaveDataset):
    """读取真实旧 noisy/clean 配对，返回规范单目标样本。"""

    DATASET_NAME = "legacy"
    DOA_DIMENSION = 2
    DOA_COLUMN = "target_doa_deg"
    FIXED_SCENE_SPEAKERS = None

    def __init__(self, data_path, csv_path, clean_path=None, dimension=None,
                 reference_channel=0, **kwargs):
        """保留历史目录参数及目标维数检查，其余读取配置使用公共参数。"""
        if dimension is not None and (isinstance(dimension, bool) or dimension != self.DOA_DIMENSION):
            raise ValueError(f"{type(self).__name__} 的 dimension 必须为 {self.DOA_DIMENSION}")
        if "target_channel" in kwargs:
            raise ValueError("专用 Legacy 请使用 reference_channel 选择原参考通道")
        self.data_path = Path(data_path).expanduser().resolve()
        self.clean_path = Path(clean_path).expanduser().resolve() if clean_path is not None else None
        self.TASK = f"extraction_{self.DOA_DIMENSION}d"
        super().__init__(csv_path, target_channel=reference_channel, **kwargs)

    def _load_metadata(self, num_data_tot):
        """显式选择唯一历史格式，不在新 Dataset 中保留猜测或回退。"""
        return read_metadata(
            self.csv_path, self.TASK, format=f"legacy_{self.DATASET_NAME.lower()}",
            data_path=self.data_path, clean_path=self.clean_path, num_data_tot=num_data_tot,
        )


def preview_dataset(dataset_class, options):
    """直接读取旧数据首条样本，显示统一字段及原始场景人数。"""
    dataset = dataset_class(**options)
    sample = dataset[0]
    summary = {
        "dataset": type(dataset).__name__, "samples": len(dataset), "sample_id": sample["sample_id"],
        "mixture_shape": tuple(sample["mixture"].shape), "target_shape": tuple(sample["targets"].shape),
        "valid_length": sample["valid_length"], "sample_rate": sample["sample_rate"],
        "target_count": sample["target_count"], "num_speakers": sample["num_speakers"],
        "speaker_doas_deg": sample["speaker_doas_deg"].tolist(),
    }
    print(summary)
    return summary
