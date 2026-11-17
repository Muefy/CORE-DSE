"""在单目标方向提取任务中监督 SoundCompass 的两个输出头及其波形之和。"""

import torch

from utils.data.data_contract import get_target_count
from utils.tasks.task_base import TaskBase
from utils.training.mixed_precision import TrainingPrecision


class SoundCompassTask(TaskBase):
    """训练使用直达和反射两个头，质量指标使用估计的完整混响。"""

    def __init__(self, model, loss, *, device):
        """为独立 SoundCompass 入口启用 CUDA BF16 前向。"""
        super().__init__(model, loss)
        self.precision = TrainingPrecision(device, "bf16-mixed")

    def forward(self, batch):
        """查询单一方向并返回两条 FP32 波形，供有效片段损失使用。"""
        mixture = self._validate_batch_audio(batch)
        if get_target_count(batch) != 1:
            raise ValueError("SoundCompass 每条混合仅接受一个目标方向")
        direction = self._directions(batch)[:, 0]
        with self.precision.autocast():
            direct, reflection = self.model(mixture, direction, return_components=True)
        return direct.float(), reflection.float()

    def objective(self, prediction, batch):
        """逐样本累加直达、反射及完整混响损失，返回完整混响波形。"""
        direct, reflection = prediction
        if direct.ndim != 2 or direct.shape != reflection.shape:
            raise ValueError("SoundCompass 两头须返回形状一致的 [B,T] 波形")
        summed = self._as_waveforms(direct + reflection)
        full_target, lengths = self._check_prediction(summed, batch)
        direct_target = batch["direct"]
        if direct_target.shape != full_target.shape or not torch.isfinite(direct_target).all():
            raise ValueError("直达声参考须与完整混响参考形状一致且数值有限")
        reflection_target = full_target - direct_target
        components = (
            (direct.unsqueeze(1), direct_target),
            (reflection.unsqueeze(1), reflection_target),
            (summed, full_target),
        )
        losses = []
        for index, length in enumerate(lengths):
            loss = sum(self.loss_function(estimate[index, :, :length], target[index, :, :length]).mean()
                       for estimate, target in components)
            if not torch.isfinite(loss):
                raise ValueError(f"样本 {batch['sample_id'][index]} 的 SoundCompass 损失非有限")
            losses.append(loss)
        return torch.stack(losses), summed
