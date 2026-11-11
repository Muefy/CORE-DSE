"""共享同一模型参数逐目标查询方向，保持输出与目标清单固定配对。"""

from utils.data.data_contract import get_target_count
from .task_base import TaskBase


class DOASeparationTask(TaskBase):
    """合并每条混合的方向查询，输出统一 [B,S,T]。"""

    def __init__(self, model, loss=None, dimension=3):
        """明确模型接受二维方位角还是三维方向，不改变 Dataset 的方向表示。"""
        if isinstance(dimension, bool) or dimension not in (2, 3):
            raise ValueError("dimension 必须为 2 或 3")
        super().__init__(model, loss)
        self.dimension = dimension

    def forward(self, batch):
        """逐目标查询并恢复混合与目标两个维度。"""
        mixture = self._validate_batch_audio(batch)
        count = get_target_count(batch)
        directions = self._directions(batch).reshape(mixture.shape[0] * count, 2)
        if self.dimension == 2:
            directions = directions[:, 0]
        queries = mixture.repeat_interleave(count, dim=0)
        output = self._as_waveforms(self.model(queries, directions))
        if output.shape[:2] != (mixture.shape[0] * count, 1):
            raise ValueError("逐 DOA 模型每次查询必须只输出一个目标")
        return output[:, 0].reshape(mixture.shape[0], count, output.shape[-1])
