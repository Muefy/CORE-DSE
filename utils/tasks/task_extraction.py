"""按目标说话人方向执行单路提取，二维查询只使用方位角。"""

from utils.data.data_contract import get_target_count
from .task_base import TaskBase


class ExtractionTask(TaskBase):
    """将规范两维方向适配到现有二维或三维模型接口。"""

    def __init__(self, model, loss=None, dimension=2):
        """指定模型查询方向维数，输入元数据始终保留方位角与俯仰角。"""
        if isinstance(dimension, bool) or dimension not in (2, 3):
            raise ValueError("dimension 必须为 2 或 3")
        super().__init__(model, loss)
        self.dimension = dimension

    def forward(self, batch):
        """查询唯一目标并将输出统一为 [B,1,T]。"""
        mixture = self._validate_batch_audio(batch)
        if get_target_count(batch) != 1:
            raise ValueError("单目标提取的 target_count 必须为 1")
        direction = self._directions(batch)[:, 0]
        if self.dimension == 2:
            direction = direction[:, 0]
        return self._as_waveforms(self.model(mixture, direction))
