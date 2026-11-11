"""读取无 DOA 要求的统一配对增强数据，保留未知场景人数。"""

from utils.data.dataloader_extraction import OfflineWaveDataset


class EnhancementDataset(OfflineWaveDataset):
    """使用单个目标或显式 target_index 选定的候选执行增强监督。"""

    TASK = "enhancement"
