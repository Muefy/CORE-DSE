"""共享 CORE 参数，按方向清单逐路查询，支持参考缺省的离线推理。"""

from .task_base import TaskBase


class DOASeparationTask(TaskBase):
    """将每条mixture的多次方向查询组合为固定配对的分离输出。"""

    def forward(self, batch):
        """合并mixture和源两个维度执行查询，随后恢复 [B,S,T]。"""
        directions = self._directions(batch)
        noisy = batch["noisy"]
        batch_size, source_count = noisy.shape[0], int(batch["source_count"])
        queries = noisy.repeat_interleave(source_count, dim=0)
        directions = directions.reshape(batch_size * source_count, *directions.shape[2:])
        output = self._as_waveforms(self.model(queries, directions))
        if output.shape[:2] != (batch_size * source_count, 1):
            raise ValueError("逐 DOA 查询的每次模型前向必须只输出一路波形")
        return output[:, 0].reshape(batch_size, source_count, output.shape[-1])
