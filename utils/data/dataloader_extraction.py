"""读取以方位角或三维方向为条件的单目标提取数据。"""

from utils.data.offline_wave_dataset import OfflineWaveDataset, _integer


class ExtractionDataset(OfflineWaveDataset):
    """读取以方位角或三维方向为条件的单目标统一格式样本。"""

    def __init__(self, csv_path, dimension=2, **kwargs):
        """确定任务维数，元数据和样本中的方向始终保留两维度数。"""
        self.dimension = _integer(dimension, "dimension", 2)
        if self.dimension not in (2, 3):
            raise ValueError("dimension 必须为 2 或 3")
        self.TASK = f"extraction_{self.dimension}d"
        super().__init__(csv_path, **kwargs)
