"""适配二维或三维 DOA 引导的单目标 CORE 提取模型。"""

from .task_base import TaskBase
from utils.data.data_contract import get_target_count


class ExtractionTask(TaskBase):
    """用目标 DOA 查询单路输出，保持参考与方向固定对应。"""

    def forward(self, batch):
        """按模型原接口输入波形和度数方向，返回 [B,1,T]。"""
        if get_target_count(batch) != 1:
            raise ValueError("单目标提取任务的监督目标数必须为 1")
        directions = self._directions(batch)[:, 0]
        return self._as_waveforms(self.model(batch["noisy"], directions))
