"""读取统一合成 CSV 的指定目标或旧版离线配对增强样本。"""

from utils.data.dataloader_extraction import OfflineWaveDataset


class EnhancementDataset(OfflineWaveDataset):
    """提供单路增强数据，支持同名 clean 文件或显式参考路径列。"""

    def __init__(self, data_path=None, csv_path=None, reference_column=None, **kwargs):
        """指定可选参考路径列，其余配置与离线配对数据一致。"""
        self.reference_column = reference_column
        super().__init__(data_path, csv_path, **kwargs)

    def _parse_row(self, row, uid):
        """按已配置路径列或同名文件确定单路参考。"""
        if self.is_synthesis_format or self.reference_column is None:
            return super()._parse_row(row, uid)
        if not row.get(self.reference_column):
            raise ValueError(f"CSV 缺少有效的 {self.reference_column} 参考路径")
        return {
            "uid": uid,
            "noisy_path": self.data_path / uid,
            "reference_paths": [self._path_from_csv(row[self.reference_column])],
            "scene_speaker_count": self._scene_count(row, 1),
        }
