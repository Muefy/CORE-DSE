"""统一 IPDNet2 的波形输入、逐样本定位损失和多声源验证统计。"""

import torch

from utils.losses.loss_localization import build_localization_loss
from utils.tasks.task_base import TaskBase
from utils.training.mixed_precision import TrainingPrecision


class LocalizationTask(TaskBase):
    """按输出头选择相位或球谐标签，保留定位帧和空槽参与排列匹配。"""

    # 冻结入口与续训使用同一个工厂标识，具体损失由 network_config.head 决定。
    loss_factory = staticmethod(build_localization_loss)

    def __init__(self, model, loss, *, device, precision):
        """指定定位模型、定位损失、运行设备和前向精度。"""
        super().__init__(model, loss)
        self.precision = TrainingPrecision(device, "bf16-mixed" if precision == "bf16" else precision)
        self.audio_configuration["minimum_valid_samples"] = max(
            model.n_fft // 2 + 1, (model.time_pool - 1) * model.hop_length,
        )

    def forward(self, batch):
        """将项目波形 [B,C,T] 转成模型输入 [B,T,C]，仅主干前向使用混合精度。"""
        mixture = self._validate_batch_audio(batch)
        with self.precision.autocast():
            prediction = self.model(mixture.transpose(1, 2))
        return prediction.float()

    def _valid_frames(self, batch):
        """按居中 STFT 和整组时间池化计算每条混合的有效定位帧数。"""
        return (1 + batch["valid_lengths"] // self.model.hop_length) // self.model.time_pool

    def objective(self, prediction, batch):
        """按有效帧和全部槽位平均，返回逐混合损失和原始定位特征。"""
        losses = self.loss_function(
            prediction, batch[self.loss_function.reference_key], batch["count"],
            valid_frames=self._valid_frames(batch), reduction="none",
        )
        return losses, prediction

    def validation_rows(self, prediction, batch, metrics):
        """先独立解码预测，再用折叠角标签累计各样本的匹配统计量。"""
        located, detected, _, _ = self.loss_function.decoder(prediction)
        totals = metrics.totals(
            located, detected, batch["doa"], batch["count"],
            valid_frames=self._valid_frames(batch), reduction="none",
        )
        return [
            {"sample_id": sample_id, "num_speakers": count, "totals": values}
            for sample_id, count, values in zip(batch["sample_id"], batch["count"].tolist(), totals.tolist())
        ]

    @staticmethod
    def validation_scores(records, metrics):
        """先汇总各卡的声源帧和命中数再计算指标，按场景人数分别报告。"""
        def summarize(rows):
            """定位指标按声源帧统计，验证损失按混合样本等权平均。"""
            totals = torch.tensor([row["totals"] for row in rows], dtype=torch.float64).sum(0)
            return {"loss": sum(row["loss"] for row in rows) / len(rows), **metrics.report(totals)}

        groups = {}
        for count in sorted({row["num_speakers"] for row in records}):
            subset = [row for row in records if row["num_speakers"] == count]
            groups[str(count)] = {"count": len(subset), **summarize(subset)}
        return summarize(records), {"by_num_speakers": groups,
                                    "validation_sources": sum(row["num_speakers"] for row in records)}
