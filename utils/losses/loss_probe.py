"""构造原压缩 CRM 或直接复频谱 Probe 监督，并按每条 mixture 等权计算 MSE。"""

import math

import torch
from torch import nn


class ProbeLoss(nn.Module):
    """提供两类 Probe 的频谱目标及逐 mixture 损失，不将读出头当作监督源。"""

    def __init__(self, kind="crm", eps=1e-8, limit=0.999):
        """选择压缩 CRM 或原始 RI 监督，并检查其稳定项和目标幅值边界。"""
        super().__init__()
        if kind not in {"crm", "complex_spectrum"}:
            raise ValueError("Probe loss.kind 必须为 crm 或 complex_spectrum")
        if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
            raise ValueError("Probe loss.eps 必须为有限正数")
        if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not math.isfinite(limit) or not 0 < limit < 1:
            raise ValueError("Probe loss.limit 必须位于 (0,1)")
        self.kind, self.eps, self.limit = kind, float(eps), float(limit)

    @torch.no_grad()
    def build_target(self, base_model, mixture, clean):
        """对已经裁到真实长度的配对波形计算原 CRM 或 clean STFT 的 RI 目标。"""
        if not isinstance(mixture, torch.Tensor) or mixture.ndim != 3 or not isinstance(clean, torch.Tensor) or clean.ndim != 2:
            raise ValueError("Probe 目标需要 mixture[B,C,L] 与 clean[B,L]")
        if mixture.shape[0] != clean.shape[0] or mixture.shape[-1] != clean.shape[-1] or clean.shape[-1] < 1:
            raise ValueError("Probe mixture 与 clean 的 batch 和有效长度必须一致")
        if not torch.isfinite(mixture).all() or not torch.isfinite(clean).all():
            raise ValueError("Probe 监督波形包含 NaN 或 Inf")
        target = torch.stft(
            clean, base_model.stft_length, base_model.stft_shift, window=base_model.window,
            center=True, onesided=True, return_complex=True,
        )
        if self.kind == "complex_spectrum":
            return torch.stack((target.real, target.imag), dim=1)
        reference = base_model._get_stft(mixture)[:, 0]
        ideal = target * reference.conj() / (reference.abs().square() + self.eps)
        scale = 0.5 * base_model.cirm_C
        compressed = torch.stack((torch.tanh(scale * ideal.real), torch.tanh(scale * ideal.imag)), dim=1)
        return compressed.clamp(min=-self.limit, max=self.limit)

    def forward(self, prediction, target):
        """返回 [B] MSE，各 mixture 先独立平均其真实 RI 时频元素。"""
        if not isinstance(prediction, torch.Tensor) or not isinstance(target, torch.Tensor) or prediction.ndim != 4 or prediction.shape != target.shape or prediction.shape[1] != 2:
            raise ValueError("Probe 预测与目标必须为相同的 [B,2,F,T] RI 张量")
        if min(prediction.shape) < 1 or not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
            raise ValueError("Probe RI 张量为空或包含 NaN/Inf")
        return (prediction - target).square().flatten(start_dim=1).mean(dim=1)
