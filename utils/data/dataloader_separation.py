"""读取统一多目标数据，盲分离无需方向，逐 DOA 分离保持目标方向固定对应。"""

from utils.data.dataloader_extraction import OfflineWaveDataset


class SeparationDataset(OfflineWaveDataset):
    """使用全部目标候选，不以监督目标数量推断物理场景人数。"""

    def __init__(self, csv_path, require_doa=False, **kwargs):
        """设置是否需要每个目标的说话人方向，其余波形规则保持一致。"""
        if not isinstance(require_doa, bool):
            raise ValueError("require_doa 必须为布尔值")
        self.TASK = "doa_separation" if require_doa else "separation"
        super().__init__(csv_path, **kwargs)
