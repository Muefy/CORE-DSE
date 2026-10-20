"""提供语音增强使用的混合损失和单尺度、多分辨率 STFT 损失。"""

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
        """计算形状均为 [B, L] 的预测波形与参考波形之间的混合损失。"""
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


class STFTLoss(nn.Module):
    """组合单一 STFT 分辨率下的谱收敛损失与对数幅度损失。"""
    def __init__(self, n_fft=1024, hop_len=120, win_len=600, window="hann_window"):
        super().__init__()
        self.n_fft = n_fft
        self.hop_len = hop_len
        self.win_len = win_len
        # 窗函数随模型状态保存，并随设备迁移。
        self.register_buffer("window", getattr(torch, window)(win_len))

    def loss_spectral_convergence(self, x_mag, y_mag):
        """谱收敛损失：衡量预测谱和真实谱的整体相对误差"""
        return torch.norm(y_mag - x_mag, p="fro") / torch.norm(y_mag, p="fro")

    def loss_log_magnitude(self, x_mag, y_mag):
        """对数幅度损失：计算 log 幅度谱的 L1 误差"""
        return torch.nn.functional.l1_loss(torch.log(y_mag), torch.log(x_mag))

    def forward(self, x, y):
        """计算形状均为 [B, L] 的两组波形之间的单尺度 STFT 损失。"""
        x = torch.stft(x, self.n_fft, self.hop_len, self.win_len, self.window.to(x.device), return_complex=True)
        y = torch.stft(y, self.n_fft, self.hop_len, self.win_len, self.window.to(x.device), return_complex=True)
        x_mag = torch.abs(x).clamp(1e-8)
        y_mag = torch.abs(y).clamp(1e-8)

        sc_loss = self.loss_spectral_convergence(x_mag, y_mag)
        mag_loss = self.loss_log_magnitude(x_mag, y_mag)

        loss = sc_loss + mag_loss

        return loss


class MultiResolutionSTFTLoss(nn.Module):
    """平均多个 STFT 分辨率下的损失。"""
    def __init__(
            self,
            fft_sizes=[2048, 1024, 512],    # 不同尺度的 FFT 点数
            hop_sizes=[240, 120, 50],       # 不同尺度的 hop 长度
            win_lengths=[1200, 600, 240],   # 不同尺度的窗长
            window="hann_window",
    ):
        super().__init__()
        assert len(fft_sizes) == len(hop_sizes) == len(win_lengths)
        self.stft_losses = nn.ModuleList()
        for fs, hs, wl in zip(fft_sizes, hop_sizes, win_lengths):
            self.stft_losses += [STFTLoss(fs, hs, wl, window)]

    def forward(self, x, y):
        """计算并平均各个 STFT 分辨率下的损失。"""
        loss = 0.0
        for f in self.stft_losses:
            loss += f(x, y)
        loss /= len(self.stft_losses)
        return loss


if __name__ == '__main__':
    a = torch.randn(2, 10000)
    b = torch.randn(2, 10000)

    loss_func = HybridLoss()
    loss = loss_func(a, b)
    print(loss)
