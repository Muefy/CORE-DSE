"""用官方 FT-JNF 的频率轴和时间轴 BiLSTM 构建盲分离模型，并统计整体复杂度。

主干对照 sp-uhh/deep-non-linear-filter 的固定版本：
https://github.com/sp-uhh/deep-non-linear-filter/blob/ddbd620d8e31f1e20bb93ef09bcf4c3f40063c7a/src/models/models.py#L135
多路复掩码参考 JNF-DS（https://arxiv.org/html/2304.12023#S5）。
复杂度仅统计网络本体，不含 STFT、iSTFT 和输出掩码恢复。
"""

import math
import sys
from pathlib import Path

import torch
from torch import Tensor, nn

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from utils.complexity.bss_complexity import BSSComplexityProfiler


class FTJNF(nn.Module):
    """先沿频率轴再沿时间轴估计每个输出槽的压缩复数掩码。"""

    def __init__(
        self,
        n_channels: int,
        max_sources: int,
        n_lstm_hidden1: int,
        n_lstm_hidden2: int,
        dropout: float,
    ):
        """构建两层双向 LSTM 及多路复掩码的线性读出。"""
        super().__init__()
        self.lstm1 = nn.LSTM(2 * n_channels, n_lstm_hidden1, bidirectional=True)
        self.lstm2 = nn.LSTM(2 * n_lstm_hidden1, n_lstm_hidden2, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.ff = nn.Linear(2 * n_lstm_hidden2, 2 * max_sources)
        self.mask_activation = nn.Tanh()
        self.max_sources = max_sources

    def forward(self, features: Tensor) -> Tensor:
        """将 [B,2C,F,T] 多麦实虚频谱转换为 [B,S,2,F,T] 压缩掩码。"""
        batch, channels, freqs, frames = features.shape
        x = features.permute(2, 0, 3, 1).reshape(freqs, batch * frames, channels)
        x, _ = self.lstm1(x)
        x = self.dropout(x)
        x = x.reshape(freqs, batch, frames, -1).permute(2, 1, 0, 3)
        x, _ = self.lstm2(x.reshape(frames, batch * freqs, -1))
        x = self.mask_activation(self.ff(self.dropout(x)))
        return x.reshape(frames, batch, freqs, self.max_sources, 2).permute(1, 3, 4, 2, 0)


class FTJNFSeparator(nn.Module):
    """把 [B,C,N] 混合波形分离为参考麦克风上的 [B,S,N] 语音。

    参数:
        stft_length, stft_shift: FFT 点数和帧移，单位为采样点。
        sample_rate: 模型使用的采样率，单位为 Hz。
        n_channels: 输入麦克风数量，固定以第 0 通道为参考。
        max_sources: 输出槽数，每次前向由 target_count 指定所需路数。
        n_lstm_hidden1, n_lstm_hidden2: 两层 LSTM 的单向隐藏维度。
        dropout: 两层 LSTM 输出使用的丢弃概率。
        cirm_K, cirm_C: 官方压缩复数比率掩码反解的常数。
    """

    def __init__(
        self,
        stft_length: int = 512,
        stft_shift: int = 256,
        sample_rate: int = 16000,
        n_channels: int = 6,
        max_sources: int = 5,
        n_lstm_hidden1: int = 256,
        n_lstm_hidden2: int = 128,
        dropout: float = 0.0,
        cirm_K: float = 10.0,
        cirm_C: float = 0.1,
    ):
        """配置波形变换、参考通道复掩码和 FT-JNF 主干。"""
        super().__init__()
        integers = (
            stft_length, stft_shift, sample_rate, n_channels, max_sources,
            n_lstm_hidden1, n_lstm_hidden2,
        )
        if any(type(value) is not int or value < 1 for value in integers):
            raise ValueError("STFT 点数、帧移、采样率、通道数、槽数和隐藏维度必须是正整数")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError("dropout 必须位于 [0,1]")
        if any(not math.isfinite(value) or value <= 0 for value in (cirm_K, cirm_C)):
            raise ValueError("cirm_K 和 cirm_C 必须为有限正数")
        if max_sources > 5:
            raise ValueError("max_sources 必须在 1 至 5 之间")
        self.stft_length = stft_length
        self.stft_shift = stft_shift
        self.sample_rate = sample_rate
        self.n_channels = n_channels
        self.max_sources = max_sources
        self.cirm_K = cirm_K
        self.cirm_C = cirm_C
        self.register_buffer("window", torch.sqrt(torch.hann_window(stft_length)))
        self.ft_jnf = FTJNF(n_channels, max_sources, n_lstm_hidden1, n_lstm_hidden2, dropout)

    def _get_stft(self, mixture: torch.Tensor) -> torch.Tensor:
        """将 [B,C,T] 混合波形转换为 [B,C,F,frames] 单边复频谱。"""
        batch, channels, samples = mixture.shape
        spectrum = torch.stft(
            mixture.reshape(batch * channels, samples),
            self.stft_length,
            self.stft_shift,
            window=self.window,
            center=True,
            onesided=True,
            return_complex=True,
        )
        return spectrum.reshape(batch, channels, *spectrum.shape[-2:])

    def _get_istft(self, spectrum: torch.Tensor, original_length: int) -> torch.Tensor:
        """将 [B,S,F,frames] 复频谱还原为指定长度的 [B,S,T] 波形。"""
        batch, sources, frequencies, frames = spectrum.shape
        waveform = torch.istft(
            spectrum.reshape(batch * sources, frequencies, frames),
            self.stft_length,
            self.stft_shift,
            window=self.window,
            center=True,
            onesided=True,
            return_complex=False,
            length=original_length,
        )
        return waveform.reshape(batch, sources, original_length)

    def forward(self, mixture: Tensor, *, target_count: int) -> Tensor:
        """按已知人数读取前 S 个掩码，作用于第 0 通道并恢复原长波形。"""
        if type(target_count) is not int or not 1 <= target_count <= self.max_sources:
            raise ValueError(f"target_count 必须为 1～{self.max_sources} 的整数")
        if not isinstance(mixture, torch.Tensor) or not mixture.is_floating_point():
            raise ValueError("mixture 必须为实数浮点 Tensor")
        if mixture.ndim != 3 or mixture.shape[0] == 0 or mixture.shape[1] != self.n_channels:
            raise ValueError(f"mixture 必须为非空 [B,{self.n_channels},N] 波形")
        if mixture.shape[-1] <= self.stft_length // 2:
            raise ValueError("混合波形长度必须大于 STFT 反射填充长度")
        spectrum = self._get_stft(mixture)
        features = torch.cat((spectrum.real, spectrum.imag), dim=1)
        masks = self.ft_jnf(features)[:, :target_count]
        compressed = torch.complex(masks[:, :, 0], masks[:, :, 1])
        complex_masks = (-1.0 / self.cirm_C) * torch.log(
            (self.cirm_K - self.cirm_K * compressed)
            / (self.cirm_K + self.cirm_K * compressed)
        )
        estimate = spectrum[:, :1] * complex_masks
        return self._get_istft(estimate, mixture.shape[-1])


class FTJNFComplexityProfiler(BSSComplexityProfiler):
    """统计 FT-JNF 整体网络复杂度，双向 LSTM 沿用 ptflops 内建计数。"""


if __name__ == "__main__":
    args = {
        "n_channels": 6,  # 输入麦克风数量。
        "max_sources": 5,  # 网络输出槽数。
        "target_count": 2,  # 本次自检的已知说话人数。
        "self_check_samples": 1027,  # 自检输入的采样点数，用于验证原长恢复。
        "n_samples": 16000,  # 复杂度统计的输入采样点数，默认对应 1 秒语音。
        "batch_size": 1,  # 自检与复杂度统计的批大小，MACs 按该值线性缩放。
    }
    torch.set_num_threads(1)
    model = FTJNFSeparator(n_channels=args["n_channels"], max_sources=args["max_sources"]).eval()
    mixture = torch.randn(args["batch_size"], args["n_channels"], args["self_check_samples"])
    with torch.no_grad():
        separated = model(mixture, target_count=args["target_count"])
    if separated.shape != (args["batch_size"], args["target_count"], args["self_check_samples"]) or not torch.isfinite(separated).all():
        raise RuntimeError("FT-JNF 自检的输出形状或数值无效")
    print(f"FT-JNF 分离输出：{tuple(separated.shape)}")
    FTJNFComplexityProfiler(
        model, n_samples=args["n_samples"], batch_size=args["batch_size"],
        target_count=args["target_count"],
    ).print_report()
