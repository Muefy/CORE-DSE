"""保留原 HybridLoss 的压缩复频谱、幅度谱及时域项数值定义。"""

import torch
import torch.nn as nn


class HybridLoss(nn.Module):
    """组合压缩复频谱、幅度谱和 SI-SNR 损失。"""
    def __init__(
            self,
            n_fft=512,               # STFT 的 FFT 点数
            hop_len=256,             # STFT 的帧移
            win_len=512,             # STFT 的窗长
            compress_factor=0.3,     # 幅度压缩因子 (用于压缩谱幅度动态范围)
            eps=1e-12,               # 防止除零的极小值
            lamda_ri=30,             # 实部和虚部损失的权重
            lamda_mag=70):           # 幅度损失的权重
        """配置原版mixture损失的频谱参数和权重，保持原计算定义。"""
        super().__init__()
        self.n_fft = n_fft
        self.hop_len = hop_len
        self.win_len = win_len
        self.window = torch.hann_window(win_len)
        self.c = compress_factor
        self.eps = eps
        self.lamda_ri = lamda_ri
        self.lamda_mag = lamda_mag

    def forward(self, y_pred, y_true):
        """计算形状均为 [B, L] 的预测波形与参考波形之间的mixture损失。"""
        assert y_pred.shape == y_true.shape

        device = y_true.device

        pred_stft = torch.stft(y_pred, self.n_fft, self.hop_len, self.win_len, self.window.to(device), return_complex=True)
        true_stft = torch.stft(y_true, self.n_fft, self.hop_len, self.win_len, self.window.to(device), return_complex=True)

        pred_mag = torch.abs(pred_stft).clamp(self.eps)
        true_mag = torch.abs(true_stft).clamp(self.eps)

        # 压缩谱幅度动态范围，平衡不同能量的时频分量。
        pred_stft_c = pred_stft / pred_mag ** (1 - self.c)
        true_stft_c = true_stft / true_mag ** (1 - self.c)

        real_loss = torch.mean((pred_stft_c.real - true_stft_c.real) ** 2)
        imag_loss = torch.mean((pred_stft_c.imag - true_stft_c.imag) ** 2)

        mag_loss = torch.mean((pred_mag ** self.c - true_mag ** self.c) ** 2)

        # 将预测波形投影到参考信号方向，计算尺度不变误差。
        y_norm = torch.sum(y_true * y_pred, dim=-1, keepdim=True) * y_true / (torch.sum(torch.square(y_true), dim=-1, keepdim=True) + 1e-8)

        sisnr = - 2 * torch.log10(
            torch.norm(y_norm, dim=-1, keepdim=True) /
            torch.norm(y_pred - y_norm, dim=-1, keepdim=True).clamp(self.eps) +
            self.eps
        ).mean()

        return self.lamda_ri * (real_loss + imag_loss) + self.lamda_mag * mag_loss + sisnr
