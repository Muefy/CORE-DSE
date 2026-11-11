"""组合多个 STFT 分辨率的谱损失，并保持各分辨率权重一致。"""

import torch
from torch import nn

from .loss_stft import STFTLoss


class MultiResolutionSTFTLoss(nn.Module):
    """平均多个分辨率下的谱收敛与对数幅度误差。"""

    def __init__(self, fft_sizes=(2048, 1024, 512), hop_sizes=(240, 120, 50),
                 win_lengths=(1200, 600, 240), window="hann_window", eps=1e-8,
                 reduction="mean"):
        """配置各分辨率的 FFT、帧移、窗长和输出归约。"""
        super().__init__()
        if not fft_sizes or not len(fft_sizes) == len(hop_sizes) == len(win_lengths):
            raise ValueError("各分辨率列表必须等长且非空")
        if reduction not in {"none", "mean", "sum"}:
            raise ValueError("reduction 必须为 none、mean 或 sum")
        self.reduction = reduction
        self.stft_losses = nn.ModuleList([
            STFTLoss(size, hop, win, window, eps, reduction="none")
            for size, hop, win in zip(fft_sizes, hop_sizes, win_lengths)
        ])

    def forward(self, prediction, reference):
        """对各分辨率逐条损失取平均后执行batch归约。"""
        values = torch.stack([loss(prediction, reference) for loss in self.stft_losses]).mean(0)
        if self.reduction == "none":
            return values
        return values.mean() if self.reduction == "mean" else values.sum()
