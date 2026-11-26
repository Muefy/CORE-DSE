"""多通道 TF-GridNet V2 盲分离模型，支持可变输出路数和整体复杂度统计。

内置跨麦克风、跨时间的标准差归一化，并在输出恢复原幅度尺度。
"""

# SPDX-License-Identifier: Apache-2.0
# Copyright 2017 Johns Hopkins University (Shinji Watanabe)
# 源码参考 ESPnet TFGridNetV2（1b4a1130c77e934cc9954102a2f9742976c9bfc2）。
# https://github.com/espnet/espnet/blob/1b4a1130c77e934cc9954102a2f9742976c9bfc2/espnet2/enh/separator/tfgridnetv2_separator.py
# 本文件将前向适配为本项目的多麦波形接口和可变输出路数。

import math
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import torch
from torch import nn
from torch.nn import functional as F

from utils.complexity.bss_complexity import BSSComplexityProfiler


def normalize_tfgridnet_waveform(
    mixture: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """用每条混合的跨麦、跨采样点标准差缩放波形，保留输出恢复尺度。"""
    if mixture.ndim != 3:
        raise ValueError("混合波形必须为 [B, C, samples]")
    amplitude = mixture.std(dim=(1, 2), keepdim=True)
    if not torch.isfinite(amplitude).all():
        raise ValueError("混合波形的标准差包含非有限值")
    # 零方差输入保持有限，恢复时仍使用原始尺度。
    divisor = torch.where(amplitude > 0, amplitude, torch.ones_like(amplitude))
    return mixture / divisor, amplitude


class LayerNormalization4DCF(nn.Module):
    """按帧在通道和频率维归一化，并保留每个频点的仿射参数。"""

    def __init__(self, channels, frequencies, eps):
        """初始化逐通道、逐频点的归一化参数。"""
        super().__init__()
        shape = (1, channels, 1, frequencies)
        self.gamma = nn.Parameter(torch.ones(shape))
        self.beta = nn.Parameter(torch.zeros(shape))
        self.eps = eps

    def forward(self, features):
        """对 [B,C,帧,F] 特征沿通道和频率维计算均值与方差。"""
        axes = (1, 3)
        mean = features.mean(dim=axes, keepdim=True)
        std = torch.sqrt(features.var(dim=axes, unbiased=False, keepdim=True) + self.eps)
        return (features - mean) / std * self.gamma + self.beta


class AllHeadPReLULayerNormalization4DCF(nn.Module):
    """对注意力头分别应用 PReLU，并在各头的通道和频率维归一化。"""

    def __init__(self, heads, channels_per_head, frequencies, eps):
        """初始化逐头激活函数与逐频点归一化参数。"""
        super().__init__()
        shape = (1, heads, channels_per_head, 1, frequencies)
        self.gamma = nn.Parameter(torch.ones(shape))
        self.beta = nn.Parameter(torch.zeros(shape))
        self.act = nn.PReLU(num_parameters=heads, init=0.25)
        self.heads = heads
        self.channels_per_head = channels_per_head
        self.frequencies = frequencies
        self.eps = eps

    def forward(self, features):
        """拆出注意力头，并独立归一化各头在每一帧的特征。"""
        batch_size, _, frames, _ = features.shape
        features = features.reshape(
            batch_size, self.heads, self.channels_per_head, frames, self.frequencies
        )
        features = self.act(features)
        axes = (2, 4)
        mean = features.mean(dim=axes, keepdim=True)
        std = torch.sqrt(features.var(dim=axes, unbiased=False, keepdim=True) + self.eps)
        return (features - mean) / std * self.gamma + self.beta


class GridNetV2Block(nn.Module):
    """依次建模帧内全频带、子带时序和跨帧自注意力。"""

    def __init__(self, emb_dim, emb_ks, emb_hs, n_freqs, hidden_channels, n_head, approx_qk_dim, eps):
        """初始化两轴双向 LSTM 和按固定频点数配置的多头自注意力。"""
        super().__init__()
        self.emb_ks = emb_ks
        self.emb_hs = emb_hs
        self.n_head = n_head

        in_channels = emb_dim * emb_ks
        self.intra_norm = nn.LayerNorm(emb_dim, eps=eps)
        self.intra_rnn = nn.LSTM(in_channels, hidden_channels, batch_first=True, bidirectional=True)
        self.intra_linear = self._make_projection(hidden_channels, emb_dim)
        self.inter_norm = nn.LayerNorm(emb_dim, eps=eps)
        self.inter_rnn = nn.LSTM(in_channels, hidden_channels, batch_first=True, bidirectional=True)
        self.inter_linear = self._make_projection(hidden_channels, emb_dim)

        qk_channels = math.ceil(approx_qk_dim / n_freqs)
        self.attn_conv_Q = nn.Conv2d(emb_dim, n_head * qk_channels, 1)
        self.attn_norm_Q = AllHeadPReLULayerNormalization4DCF(n_head, qk_channels, n_freqs, eps)
        self.attn_conv_K = nn.Conv2d(emb_dim, n_head * qk_channels, 1)
        self.attn_norm_K = AllHeadPReLULayerNormalization4DCF(n_head, qk_channels, n_freqs, eps)
        self.attn_conv_V = nn.Conv2d(emb_dim, emb_dim, 1)
        self.attn_norm_V = AllHeadPReLULayerNormalization4DCF(n_head, emb_dim // n_head, n_freqs, eps)
        self.attn_concat_proj = nn.Sequential(
            nn.Conv2d(emb_dim, emb_dim, 1),
            nn.PReLU(),
            LayerNormalization4DCF(emb_dim, n_freqs, eps),
        )

    def _make_projection(self, hidden_channels, emb_dim):
        """按分块是否重叠选择线性投影或转置卷积。"""
        if self.emb_ks == self.emb_hs:
            return nn.Linear(2 * hidden_channels, emb_dim * self.emb_ks)
        return nn.ConvTranspose1d(2 * hidden_channels, emb_dim, self.emb_ks, stride=self.emb_hs)

    def _recurrent_axis(self, features, norm, rnn, projection):
        """沿 [B,分组,序列,C] 的序列轴建模，再恢复原有形状。"""
        batch_size, groups, length, channels = features.shape
        normalized = norm(features)
        if self.emb_ks == self.emb_hs:
            chunks = normalized.reshape(batch_size * groups, -1, self.emb_ks * channels)
            recurrent, _ = rnn(chunks)
            restored = projection(recurrent).reshape(batch_size, groups, length, channels)
        else:
            normalized = normalized.reshape(batch_size * groups, length, channels).transpose(1, 2)
            chunks = F.unfold(
                normalized.unsqueeze(-1), (self.emb_ks, 1), stride=(self.emb_hs, 1)
            ).transpose(1, 2)
            recurrent, _ = rnn(chunks)
            restored = projection(recurrent.transpose(1, 2))
            restored = restored.reshape(batch_size, groups, channels, length).transpose(-2, -1)
        return features + restored

    def forward(self, features):
        """处理 [B,C,帧,F] 特征并保持时频尺寸。"""
        batch_size, channels, frames, frequencies = features.shape
        overlap = self.emb_ks - self.emb_hs
        padded_frames = (
            math.ceil((frames + 2 * overlap - self.emb_ks) / self.emb_hs) * self.emb_hs
            + self.emb_ks
        )
        padded_frequencies = (
            math.ceil((frequencies + 2 * overlap - self.emb_ks) / self.emb_hs) * self.emb_hs
            + self.emb_ks
        )

        features = F.pad(
            features.permute(0, 2, 3, 1),
            (0, 0, overlap, padded_frequencies - frequencies - overlap,
             overlap, padded_frames - frames - overlap),
        )
        intra = self._recurrent_axis(features, self.intra_norm, self.intra_rnn, self.intra_linear)
        inter = self._recurrent_axis(
            intra.transpose(1, 2), self.inter_norm, self.inter_rnn, self.inter_linear
        ).permute(0, 3, 2, 1)
        inter = inter[..., overlap : overlap + frames, overlap : overlap + frequencies]

        query = self.attn_norm_Q(self.attn_conv_Q(inter)).flatten(0, 1)
        key = self.attn_norm_K(self.attn_conv_K(inter)).flatten(0, 1)
        value = self.attn_norm_V(self.attn_conv_V(inter)).flatten(0, 1)
        query = query.transpose(1, 2).flatten(2)
        key = key.transpose(2, 3).reshape(batch_size * self.n_head, -1, frames)
        value = value.transpose(1, 2)
        value_shape = value.shape
        attention = F.softmax(torch.matmul(query, key) / (query.shape[-1] ** 0.5), dim=2)
        value = torch.matmul(attention, value.flatten(2))
        merged = value.reshape(value_shape).transpose(1, 2).reshape(
            batch_size, channels, frames, frequencies
        )
        return inter + self.attn_concat_proj(merged)


class TFGridNetV2Separator(nn.Module):
    """从多麦混合波形分离指定路数的单通道语音。

    参数:
        stft_length: STFT 窗长及 FFT 点数。
        stft_shift: STFT 帧移采样点数。
        sample_rate: 输入和输出音频采样率。
        n_channels: 多麦混合波形的通道数。
        max_sources: 单个复谱输出头支持的最大语音路数。
        n_layers: GridNet V2 块数。
        lstm_hidden_units: 块内双向 LSTM 的单向隐藏单元数。
        attn_n_head: 跨帧自注意力头数。
        attn_approx_qk_dim: 每头 Q/K 的近似展平维度。
        emb_dim: 时频特征嵌入通道数。
        emb_ks: 双向 LSTM 分块的窗长。
        emb_hs: 双向 LSTM 分块的步长。
        activation: V2 注意力使用的激活函数，当前支持 prelu。
        eps: 归一化的数值稳定项。

    输入为 [B,C,T] 波形及目标路数，输出为 [B,K,T] 波形。
    """

    def __init__(
        self,
        stft_length: int = 512,
        stft_shift: int = 256,
        sample_rate: int = 16000,
        n_channels: int = 6,
        max_sources: int = 5,
        n_layers: int = 6,
        lstm_hidden_units: int = 192,
        attn_n_head: int = 4,
        attn_approx_qk_dim: int = 512,
        emb_dim: int = 48,
        emb_ks: int = 4,
        emb_hs: int = 1,
        activation: str = "prelu",
        eps: float = 1e-5,
    ):
        """构建多麦复谱输入、V2 时频主干和多路复谱输出头。"""
        super().__init__()
        integer_options = {
            "stft_length": stft_length, "stft_shift": stft_shift, "sample_rate": sample_rate,
            "n_channels": n_channels, "max_sources": max_sources, "n_layers": n_layers,
            "lstm_hidden_units": lstm_hidden_units, "attn_n_head": attn_n_head,
            "attn_approx_qk_dim": attn_approx_qk_dim, "emb_dim": emb_dim,
            "emb_ks": emb_ks, "emb_hs": emb_hs,
        }
        for name, value in integer_options.items():
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} 必须为正整数")
        if stft_length % 2 or stft_shift >= stft_length:
            raise ValueError("stft_length 必须为偶数，且 stft_shift 小于 stft_length")
        if max_sources > 5:
            raise ValueError("max_sources 必须在 1 至 5 之间")
        if emb_hs > emb_ks or emb_dim % attn_n_head:
            raise ValueError("emb_hs 不能大于 emb_ks，emb_dim 必须能被 attn_n_head 整除")
        if activation != "prelu":
            raise ValueError("TF-GridNet V2 的 activation 必须为 prelu")
        if type(eps) not in (int, float) or not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps 必须为有限正数")

        self.stft_length = stft_length
        self.stft_shift = stft_shift
        self.sample_rate = sample_rate
        self.n_channels = n_channels
        self.max_sources = max_sources
        self.register_buffer("window", torch.hann_window(stft_length))
        n_freqs = stft_length // 2 + 1
        self.conv = nn.Sequential(
            nn.Conv2d(2 * n_channels, emb_dim, 3, padding=1),
            nn.GroupNorm(1, emb_dim, eps=eps),
        )
        self.blocks = nn.ModuleList(
            GridNetV2Block(
                emb_dim, emb_ks, emb_hs, n_freqs, lstm_hidden_units,
                attn_n_head, attn_approx_qk_dim, eps,
            )
            for _ in range(n_layers)
        )
        self.deconv = nn.ConvTranspose2d(emb_dim, 2 * max_sources, 3, padding=1)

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

    def forward(self, mixture: torch.Tensor, *, target_count: int) -> torch.Tensor:
        """归一化混合音量，映射各路复谱，再重建指定路数的波形。"""
        if not isinstance(mixture, torch.Tensor) or not mixture.is_floating_point():
            raise ValueError("mixture 必须为实数浮点 Tensor")
        if mixture.ndim != 3 or mixture.shape[0] == 0 or mixture.shape[1] != self.n_channels:
            raise ValueError(f"mixture 必须为非空 [B,{self.n_channels},T] 波形")
        if mixture.shape[-1] <= self.stft_length // 2:
            raise ValueError("mixture 的采样点数必须大于 STFT 窗长的一半")
        if type(target_count) is not int or not 1 <= target_count <= self.max_sources:
            raise ValueError(f"target_count 必须为 1 至 {self.max_sources} 的整数")

        mixture, amplitude = normalize_tfgridnet_waveform(mixture)
        spectrum = self._get_stft(mixture)
        spectrum = spectrum.transpose(2, 3)
        features = torch.cat((spectrum.real, spectrum.imag), dim=1)
        features = self.conv(features)
        for block in self.blocks:
            features = block(features)
        mapped = self.deconv(features)
        batch_size, _, frames, frequencies = mapped.shape
        mapped = mapped.reshape(batch_size, self.max_sources, 2, frames, frequencies)
        selected = mapped[:, :target_count]
        estimates = torch.complex(selected[:, :, 0], selected[:, :, 1]).transpose(2, 3)
        waveform = self._get_istft(estimates, mixture.shape[-1])
        return waveform * amplitude


class TFGridNetV2ComplexityProfiler(BSSComplexityProfiler):
    """补充 TF-GridNet V2 自定义归一化和注意力矩阵运算的统计。"""

    @staticmethod
    def _normalization_macs_hook(module, inputs, output):
        """按 ptflops 仿射归一化口径统计独立的归一化层。"""
        del output
        module.__flops__ += int(2 * inputs[0].numel())

    @staticmethod
    def _all_head_normalization_macs(module, inputs, output):
        """仅补充逐头归一化，子 PReLU 仍由 ptflops 独立统计。"""
        del module, output
        return int(2 * inputs[0].numel())

    @staticmethod
    def _attention_macs(module, inputs, output):
        """补充两次注意力矩阵乘法、缩放及 softmax 的计算量。"""
        del output
        batch_size, channels, frames, frequencies = inputs[0].shape
        qk_channels = module.attn_norm_Q.channels_per_head
        matrix_macs = batch_size * frames * frames * frequencies * (
            module.n_head * qk_channels + channels
        )
        scaling_and_softmax_macs = 2 * batch_size * module.n_head * frames * frames
        return int(matrix_macs + scaling_and_softmax_macs)

    def _custom_modules_hooks(self):
        """仅为叶子归一化层注册 ptflops hook，保留子模块统计。"""
        return {LayerNormalization4DCF: self._normalization_macs_hook}

    def _additional_macs_hooks(self):
        """补充含子模块的归一化与注意力，避免覆盖其子模块计数。"""
        return {
            AllHeadPReLULayerNormalization4DCF: self._all_head_normalization_macs,
            GridNetV2Block: self._attention_macs,
        }


if __name__ == "__main__":
    args = {
        "n_channels": 6,  # 输入麦克风数量。
        "target_count": 2,  # 本次自检指定的分离路数。
        "self_check_samples": 1024,  # 短波形自检的采样点数。
        "n_samples": 16000,  # 整体统计的输入采样点数，默认对应 1 秒。
        "batch_size": 1,  # 自检及整体 MACs 统计的批大小。
        "n_layers": 6,  # 与主类默认一致的 GridNet 块数。
        "emb_dim": 48,  # 与主类默认一致的嵌入通道数。
        "lstm_hidden_units": 192,  # 与主类默认一致的 LSTM 单向隐藏维度。
    }
    torch.set_num_threads(1)
    torch.manual_seed(16)
    model = TFGridNetV2Separator(
        n_channels=args["n_channels"], n_layers=args["n_layers"],
        emb_dim=args["emb_dim"], lstm_hidden_units=args["lstm_hidden_units"],
    ).eval()
    mixture = torch.randn(args["batch_size"], args["n_channels"], args["self_check_samples"])
    with torch.inference_mode():
        output = model(mixture, target_count=args["target_count"])
    if output.shape != (args["batch_size"], args["target_count"], args["self_check_samples"]) or not torch.isfinite(output).all():
        raise RuntimeError("TF-GridNet V2 波形自检失败")
    print(f"TF-GridNet V2 波形输出：{tuple(output.shape)}")
    TFGridNetV2ComplexityProfiler(
        model, n_samples=args["n_samples"], batch_size=args["batch_size"],
        target_count=args["target_count"],
    ).print_report()
