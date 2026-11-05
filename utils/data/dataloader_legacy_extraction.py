"""为旧 Normal/Hard/Harder 提供专用格式校验，复用离线波形读取与同步裁剪。"""

from utils.data.dataloader_extraction import ExtractionDataset


class LegacyExtractionDataset(ExtractionDataset):
    """读取旧 noisy/clean 配对及原始 CSV，监督目标数始终为1。"""

    DATASET_NAME = "legacy"
    DOA_DIMENSION = 2
    DOA_COLUMN = "target_doa_deg"
    FIXED_SCENE_SPEAKERS = None

    def __init__(self, data_path, csv_path, dimension=None, doa_column=None, **kwargs):
        """绑定旧格式的文件名、方向和人数列，其余参数沿用公共 Dataset。"""
        if dimension is not None and dimension != self.DOA_DIMENSION:
            raise ValueError(f"{type(self).__name__} 的 dimension 必须为 {self.DOA_DIMENSION}")
        if doa_column not in (None, self.DOA_COLUMN):
            raise ValueError(f"{type(self).__name__} 固定读取 {self.DOA_COLUMN} 列")
        for key, expected in (("filename_column", "filename"), ("scene_speaker_column", "num_speakers")):
            if key in kwargs and kwargs[key] != expected:
                raise ValueError(f"旧 {self.DATASET_NAME} 的 {key} 必须为 {expected}")
        self._legacy_header_checked = False
        super().__init__(
            data_path=data_path, csv_path=csv_path,
            dimension=self.DOA_DIMENSION, doa_column=self.DOA_COLUMN, **kwargs,
        )

    def _parse_row(self, row, uid):
        """拒绝新六列格式，并校验旧数据所需列后解析单路参考。"""
        if not self._legacy_header_checked:
            if self.is_synthesis_format:
                raise ValueError(f"{type(self).__name__} 仅读取旧 {self.DATASET_NAME} CSV；新六列 CSV 请使用公共 Dataset")
            required = {"filename", self.DOA_COLUMN}
            if self.FIXED_SCENE_SPEAKERS is None:
                required.add("num_speakers")
            missing = required - set(self.csv_columns)
            if missing:
                raise ValueError(f"旧 {self.DATASET_NAME} CSV 缺少必需列：{sorted(missing)}")
            self._legacy_header_checked = True
        return super()._parse_row(row, uid)

    def _scene_count(self, row, target_count):
        """保留真实场景人数，不能把一条 clean 参考误判成单人场景。"""
        value = row.get("num_speakers")
        if self.FIXED_SCENE_SPEAKERS is not None:
            if value is not None and str(value).strip():
                count = super()._scene_count(row, target_count)
                if count != self.FIXED_SCENE_SPEAKERS:
                    raise ValueError(f"旧 {self.DATASET_NAME} 固定为 {self.FIXED_SCENE_SPEAKERS} 人场景")
            return self.FIXED_SCENE_SPEAKERS
        if value is None or not str(value).strip():
            raise ValueError(f"旧 {self.DATASET_NAME} 必须提供有效的 num_speakers")
        return super()._scene_count(row, target_count)


def preview_dataset(dataset_class, options):
    """使用入口顶部 args 读取首条样本，便于直接在 VS Code 检查旧数据。"""
    dataset = dataset_class(**options)
    sample = dataset[0]
    summary = {
        "dataset": type(dataset).__name__, "samples": len(dataset), "uid": sample["uid"],
        "mixture_shape": tuple(sample["noisy"].shape),
        "target_shape": tuple(sample["references"].shape), "length": sample["length"],
        "sample_rate": sample["sample_rate"], "target_count": sample["target_count"],
        "scene_speaker_count": sample["scene_speaker_count"], "doa_deg": sample["doa"].tolist(),
    }
    print(summary)
    return summary
