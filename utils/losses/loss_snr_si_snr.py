"""按可配置权重组合单输出波形的负 SNR 和负 SI-SNR。"""

import math

import torch
from torch import nn


class SNRSISNRLoss(nn.Module):
    """接受同形的 [..., T] 预测和参考波形，沿最后一维计算组合损失。"""

    def __init__(self, snr_weight=0.9, si_snr_weight=0.1, zero_mean=False, eps=None, reduction="mean"):
        """设置两个损失项的权重、去均值方式、稳定项与归约方式。"""
        super().__init__()
        weights = (snr_weight, si_snr_weight)
        if any(type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0 for weight in weights):
            raise ValueError("SNR 与 SI-SNR 权重必须为有限非负数")
        if not any(weights):
            raise ValueError("SNR 与 SI-SNR 权重至少有一个大于零")
        if not isinstance(zero_mean, bool):
            raise ValueError("zero_mean 必须为布尔值")
        if eps is not None and (type(eps) not in (int, float) or not math.isfinite(eps) or eps <= 0):
            raise ValueError("eps 必须为正有限数或 None")
        if reduction not in ("mean", "sum", "none"):
            raise ValueError("reduction 必须为 mean、sum 或 none")
        self.snr_weight = float(snr_weight)
        self.si_snr_weight = float(si_snr_weight)
        self.zero_mean = zero_mean
        self.eps = eps
        self.reduction = reduction

    def forward(self, prediction, reference):
        """计算每条波形的分贝损失，并按配置汇总。"""
        if prediction.shape != reference.shape or prediction.ndim == 0 or prediction.numel() == 0:
            raise ValueError("预测和参考必须为同形且非空的波形张量")
        if not prediction.is_floating_point() or not reference.is_floating_point():
            raise ValueError("预测和参考波形必须为浮点张量")

        # 半精度输入先提升至 FP32，避免长片段能量求和溢出或丢失精度。
        dtype = torch.promote_types(torch.float32, torch.promote_types(prediction.dtype, reference.dtype))
        prediction = prediction.to(dtype=dtype)
        reference = reference.to(dtype=dtype)
        eps = torch.finfo(dtype).eps if self.eps is None else self.eps
        if self.zero_mean:
            prediction = prediction - prediction.mean(dim=-1, keepdim=True)
            reference = reference - reference.mean(dim=-1, keepdim=True)

        reference_energy = reference.square().sum(dim=-1, keepdim=True) + eps
        snr_error_energy = (prediction - reference).square().sum(dim=-1, keepdim=True) + eps
        snr = 10.0 * torch.log10(reference_energy / snr_error_energy)
        # 用参考波形上的投影计算 SI-SNR，保留原配方中投影分子的稳定项。
        scale = ((prediction * reference).sum(dim=-1, keepdim=True) + eps) / reference_energy
        projection = scale * reference
        projection_energy = projection.square().sum(dim=-1, keepdim=True) + eps
        si_snr_error_energy = (prediction - projection).square().sum(dim=-1, keepdim=True) + eps
        si_snr = 10.0 * torch.log10(projection_energy / si_snr_error_energy)

        loss = (-self.snr_weight * snr - self.si_snr_weight * si_snr).squeeze(-1)
        if self.reduction == "none":
            return loss
        return loss.mean() if self.reduction == "mean" else loss.sum()
