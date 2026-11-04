"""计算零均值、尺度不变的负 SI-SDR，并提供逐条波形的评分。"""

import torch
from torch import nn


def si_sdr_score(prediction, reference, eps=1e-8, zero_mean=True):
    """返回最后一维为时间轴的逐条 SI-SDR，单位为 dB。"""
    if prediction.shape != reference.shape or prediction.ndim < 1:
        raise ValueError("SI-SDR 的预测和参考必须具有相同的非空波形形状")
    if prediction.shape[-1] == 0:
        raise ValueError("SI-SDR 不支持空波形")
    if not torch.isfinite(reference).all() or not torch.isfinite(prediction).all():
        raise ValueError("SI-SDR 的波形含 NaN 或 Inf")
    if zero_mean:
        prediction = prediction - prediction.mean(dim=-1, keepdim=True)
        reference = reference - reference.mean(dim=-1, keepdim=True)
    energy = reference.square().sum(dim=-1, keepdim=True)
    if torch.any(energy <= eps):
        raise ValueError("SI-SDR 的有效参考为静音或去均值后能量过低")
    projection = (prediction * reference).sum(dim=-1, keepdim=True) * reference / energy
    residual = prediction - projection
    ratio = projection.square().sum(dim=-1) / (residual.square().sum(dim=-1) + eps)
    return 10.0 * torch.log10(ratio + eps)


class SISDRLoss(nn.Module):
    """用标准负 SI-SDR 作为逐条损失或batch均值。"""

    def __init__(self, eps=1e-8, zero_mean=True, reduction="mean"):
        """配置数值稳定项、去均值方式及输出归约方式。"""
        super().__init__()
        if eps <= 0 or reduction not in {"mean", "none", "sum"}:
            raise ValueError("eps 必须为正，reduction 必须为 mean、none 或 sum")
        self.eps = float(eps)
        self.zero_mean = bool(zero_mean)
        self.reduction = reduction

    def forward(self, prediction, reference):
        """计算预测与参考对应位置的负 SI-SDR。"""
        values = -si_sdr_score(prediction, reference, self.eps, self.zero_mean)
        if self.reduction == "none":
            return values
        return values.mean() if self.reduction == "mean" else values.sum()
