"""定义统一任务接口，并按有效长度计算固定对应的逐mixture损失。"""

import torch
from torch import nn


class TaskBase(nn.Module):
    """管理模型、单路损失及 [B,S,T] 预测的公共校验。"""

    def __init__(self, model, loss):
        """保存由训练入口直接绑定的模型与单路损失。"""
        super().__init__()
        self.model = model
        self.loss_function = loss

    @staticmethod
    def _as_waveforms(output):
        """将模型的单路波形输出统一为 [B,S,T]，不改动模型本身。"""
        if not isinstance(output, torch.Tensor):
            raise TypeError("模型必须返回波形 Tensor；特殊输出应由入口绑定的模型适配器转换")
        if output.ndim == 2:
            return output.unsqueeze(1)
        if output.ndim != 3:
            raise ValueError(f"模型波形必须为 [B,T] 或 [B,S,T]，实际为 {tuple(output.shape)}")
        return output

    def forward(self, batch):
        """由具体任务实现模型前向，返回标准化的波形预测。"""
        raise NotImplementedError

    @staticmethod
    def _directions(batch):
        """校验方向与监督源数量，将单方位角方向降为模型支持的维度。"""
        directions = batch.get("doa")
        expected = batch["references"].shape[:2]
        if not isinstance(directions, torch.Tensor) or directions.ndim != 3:
            raise ValueError(f"定向任务需要 doa[B,S,D]，样本：{batch.get('uid')}")
        if directions.shape[:2] != expected or directions.shape[-1] not in {1, 2}:
            raise ValueError(f"DOA 形状与参考源不对应：{tuple(directions.shape)}，参考 {tuple(expected)}")
        if not torch.isfinite(directions).all():
            raise ValueError(f"DOA 含 NaN 或 Inf，样本：{batch.get('uid')}")
        if directions.shape[-1] == 2 and torch.any(directions[..., 1].abs() > 90):
            raise ValueError(f"俯仰角须在 [-90,90] 度内，样本：{batch.get('uid')}")
        return directions[..., 0] if directions.shape[-1] == 1 else directions

    @staticmethod
    def _check_prediction(prediction, batch):
        """校验波形形状、数值、源数和有效长度并返回参考与长度列表。"""
        reference = batch["references"]
        if prediction.ndim != 3 or prediction.shape != reference.shape:
            raise ValueError(
                f"预测与参考必须均为相同的 [B,S,T]，预测 {tuple(prediction.shape)}，"
                f"参考 {tuple(reference.shape)}，样本：{batch.get('uid')}"
            )
        if prediction.shape[1] != int(batch["source_count"]):
            raise ValueError("预测源数与batch声明的 source_count 不符")
        if not torch.isfinite(prediction).all() or not torch.isfinite(reference).all():
            raise ValueError(f"预测或参考含 NaN 或 Inf，样本：{batch.get('uid')}")
        lengths = batch["lengths"]
        lengths = lengths.detach().cpu().tolist() if isinstance(lengths, torch.Tensor) else list(lengths)
        if len(lengths) != len(prediction) or any(
            int(length) != length or not 0 < int(length) <= prediction.shape[-1]
            for length in lengths
        ):
            raise ValueError(f"有效长度非法，样本：{batch.get('uid')}，lengths={lengths}")
        for index, length in enumerate(lengths):
            for source, waveform in enumerate(reference[index, :, :int(length)]):
                if not torch.any(waveform != 0):
                    raise ValueError(f"有效参考为全静音：{batch['uid'][index]}，源索引 {source}")
        return reference, [int(length) for length in lengths]

    def objective(self, prediction, batch):
        """逐样本截取有效区间，先平均各源损失并返回固定配对预测。"""
        reference, lengths = self._check_prediction(prediction, batch)
        sample_losses = []
        for index, length in enumerate(lengths):
            source_losses = []
            for source in range(reference.shape[1]):
                try:
                    value = self.loss_function(
                        prediction[index:index + 1, source, :length],
                        reference[index:index + 1, source, :length],
                    ).mean()
                except (RuntimeError, ValueError) as error:
                    raise ValueError(
                        f"损失计算失败：{batch['uid'][index]}，源索引 {source}，"
                        f"有效长度 {length}：{error}"
                    ) from error
                if not torch.isfinite(value):
                    raise ValueError(f"损失非有限：{batch['uid'][index]}，源索引 {source}")
                source_losses.append(value)
            sample_losses.append(torch.stack(source_losses).mean())
        return torch.stack(sample_losses), prediction
