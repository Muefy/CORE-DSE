import torch
import torch.nn as nn


class HybridLoss(nn.Module):
    """
    混合损失函数：
    - 结合 STFT 的时频域损失（实部、虚部、幅度）
    - 加入 SISNR（Scale-Invariant Signal-to-Noise Ratio）损失
    """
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
        self.window = torch.hann_window(win_len)  # Hann 窗函数
        self.c = compress_factor
        self.eps = eps
        self.lamda_ri = lamda_ri
        self.lamda_mag = lamda_mag

    def forward(self, y_pred, y_true):
        """
        y_pred: 预测的语音 (B, L)
        y_true: 真实的语音 (B, L)
        """
        assert y_pred.shape == y_true.shape

        device = y_true.device

        # 计算预测信号和真实信号的 STFT
        pred_stft = torch.stft(y_pred, self.n_fft, self.hop_len, self.win_len, self.window.to(device), return_complex=True)
        true_stft = torch.stft(y_true, self.n_fft, self.hop_len, self.win_len, self.window.to(device), return_complex=True)

        # 计算幅度谱 (加上 clamp 防止为 0)
        pred_mag = torch.abs(pred_stft).clamp(self.eps)
        true_mag = torch.abs(true_stft).clamp(self.eps)

        # 压缩 STFT（用于平衡大能量和小能量部分）
        pred_stft_c = pred_stft / pred_mag ** (1 - self.c)
        true_stft_c = true_stft / true_mag ** (1 - self.c)

        # 实部和虚部的 MSE 损失
        real_loss = torch.mean((pred_stft_c.real - true_stft_c.real) ** 2)
        imag_loss = torch.mean((pred_stft_c.imag - true_stft_c.imag) ** 2)

        # 幅度的压缩 MSE 损失
        mag_loss = torch.mean((pred_mag ** self.c - true_mag ** self.c) ** 2)

        # ================= SISNR 损失 =================
        # 将预测信号在真实信号方向上投影 (即提取 target 相关部分)
        y_norm = torch.sum(y_true * y_pred, dim=-1, keepdim=True) * y_true / (torch.sum(torch.square(y_true), dim=-1, keepdim=True) + 1e-8)

        # 计算信噪比 (加上 eps 防止 log0)
        sisnr = - 2 * torch.log10(
            torch.norm(y_norm, dim=-1, keepdim=True) /
            torch.norm(y_pred - y_norm, dim=-1, keepdim=True).clamp(self.eps) +
            self.eps
        ).mean()

        # 返回加权总损失
        return self.lamda_ri * (real_loss + imag_loss) + self.lamda_mag * mag_loss + sisnr


class STFTLoss(nn.Module):
    """
    单尺度 STFT 损失函数
    包括：
    - 谱收敛损失 (Spectral Convergence)
    - 对数幅度损失 (Log-Magnitude Loss)
    """
    def __init__(self, n_fft=1024, hop_len=120, win_len=600, window="hann_window"):
        super().__init__()
        self.n_fft = n_fft
        self.hop_len = hop_len
        self.win_len = win_len
        # 将 window 注册为 buffer，保证在多设备时能随模型保存/加载
        self.register_buffer("window", getattr(torch, window)(win_len))

    def loss_spectral_convergence(self, x_mag, y_mag):
        """谱收敛损失：衡量预测谱和真实谱的整体相对误差"""
        return torch.norm(y_mag - x_mag, p="fro") / torch.norm(y_mag, p="fro")

    def loss_log_magnitude(self, x_mag, y_mag):
        """对数幅度损失：计算 log 幅度谱的 L1 误差"""
        return torch.nn.functional.l1_loss(torch.log(y_mag), torch.log(x_mag))

    def forward(self, x, y):
        """
        x, y: (B, L) 的时域波形
        """
        # 计算 STFT
        x = torch.stft(x, self.n_fft, self.hop_len, self.win_len, self.window.to(x.device), return_complex=True)
        y = torch.stft(y, self.n_fft, self.hop_len, self.win_len, self.window.to(x.device), return_complex=True)
        x_mag = torch.abs(x).clamp(1e-8)
        y_mag = torch.abs(y).clamp(1e-8)

        # 计算两个损失
        sc_loss = self.loss_spectral_convergence(x_mag, y_mag)
        mag_loss = self.loss_log_magnitude(x_mag, y_mag)

        # 总损失 = 谱收敛 + log 幅度
        loss = sc_loss + mag_loss

        return loss


class MultiResolutionSTFTLoss(nn.Module):
    """
    多分辨率 STFT 损失：
    - 在不同的 FFT 尺度下计算 STFTLoss
    - 最后对所有尺度取平均
    """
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
        # 为每个尺度都创建一个 STFTLoss
        for fs, hs, wl in zip(fft_sizes, hop_sizes, win_lengths):
            self.stft_losses += [STFTLoss(fs, hs, wl, window)]

    def forward(self, x, y):
        loss = 0.0
        # 遍历不同分辨率的 STFTLoss
        for f in self.stft_losses:
            loss += f(x, y)
        # 平均化
        loss /= len(self.stft_losses)
        return loss


if __name__ == '__main__':
    # 测试代码
    a = torch.randn(2, 10000)  # 假设 batch=2，长度=10000 的音频
    b = torch.randn(2, 10000)

    loss_func = HybridLoss()
    loss = loss_func(a, b)
    print(loss)
