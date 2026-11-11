"""将只接收混合波形的单路增强模型接入规范训练与推理任务。"""

from utils.data.data_contract import get_target_count
from .task_base import TaskBase


class EnhancementTask(TaskBase):
    """执行无 DOA 的单目标波形增强。"""

    def forward(self, batch):
        """输入规范混合波形并返回 [B,1,T]。"""
        mixture = self._validate_batch_audio(batch)
        if get_target_count(batch) != 1:
            raise ValueError("单路增强的 target_count 必须为 1")
        return self._as_waveforms(self.model(mixture))
