"""适配仅接收混合波形、不接收 DOA 的单路增强模型。"""

from .task_base import TaskBase


class EnhancementTask(TaskBase):
    """将无方向条件的单路增强模型接入公共训练引擎。"""

    def forward(self, batch):
        """输入 [B,C,T] 混合并将单路输出统一为 [B,1,T]。"""
        if int(batch["source_count"]) != 1:
            raise ValueError("单路增强任务的监督源数必须为 1")
        return self._as_waveforms(self.model(batch["noisy"]))
