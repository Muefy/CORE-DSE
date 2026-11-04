"""计算单分辨率 STFT 的谱收敛与对数幅度损失。"""

import torch
from torch import nn


class STFTLoss(nn.Module):
    """按样本计算谱收敛和对数幅度误差，再执行指定归约。"""

    def __init__(self, n_fft=1024, hop_len=120, win_len=600,
                 window="hann_window", eps=1e-8, reduction="mean"):
        """配置 STFT 分辨率、窗函数、稳定项和归约方式。"""
        super().__init__()
        if not 0 < int(win_len) <= int(n_fft) or int(hop_len) <= 0 or eps <= 0:
            raise ValueError("STFT 参数须满足 0 < win_len <= n_fft、hop_len > 0、eps > 0")
        if reduction not in {"none", "mean", "sum"}:
            raise ValueError("reduction 必须为 none、mean 或 sum")
        if window not in {"hann_window", "hamming_window", "blackman_window"}:
            raise ValueError(f"不支持的窗函数：{window}")
        self.n_fft = int(n_fft)
        self.hop_len = int(hop_len)
        self.win_len = int(win_len)
        self.eps = float(eps)
        self.reduction = reduction
        self.register_buffer("window", getattr(torch, window)(self.win_len))

    def _magnitude(self, waveform):
        """按波形所在设备和精度构建幅度谱，允许有效短片段。"""
        spectrum = torch.stft(
            waveform, self.n_fft, self.hop_len, self.win_len,
            self.window.to(waveform), return_complex=True, pad_mode="constant",
        )
        return spectrum.abs().clamp_min(self.eps)

    def forward(self, prediction, reference):
        """返回逐条波形的谱损失或其batch归约结果。"""
        if prediction.shape != reference.shape or prediction.ndim != 2:
            raise ValueError("STFTLoss 输入必须均为 [B,T]，且形状一致")
        predicted = self._magnitude(prediction)
        expected = self._magnitude(reference)
        dimensions = (-2, -1)
        convergence = torch.linalg.vector_norm(expected - predicted, dim=dimensions)
        convergence = convergence / torch.linalg.vector_norm(expected, dim=dimensions).clamp_min(self.eps)
        log_magnitude = (predicted.log() - expected.log()).abs().mean(dim=dimensions)
        values = convergence + log_magnitude
        if self.reduction == "none":
            return values
        return values.mean() if self.reduction == "mean" else values.sum()
