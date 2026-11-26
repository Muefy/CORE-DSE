"""用官方 SpatialNet 构建多通道盲分离模型，并统计整体 MACs 和参数量。

脚本内置 Mic0 逐时频幅度归一化，重建前恢复原幅度尺度。

主干和波形处理依据 Audio-WestlakeU/NBSS 的固定版本：
https://github.com/Audio-WestlakeU/NBSS/tree/cc42fc8ad2e6642c09b8f4169a85b4766dc22b7e/models
Copyright (c) 2024 Changsheng Quan。
"""

import math
import sys
from pathlib import Path
from typing import Optional, Tuple

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import torch
from torch import Tensor, nn
from torch.nn import MultiheadAttention, Parameter, init

from utils.complexity.bss_complexity import BSSComplexityProfiler


def normalize_spatialnet_spectrum(
    spectrum: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按 Mic0 的逐时频幅度缩放各麦复谱，返回归一化谱与恢复尺度。"""
    scale = spectrum[:, :1].abs() + 1.0e-6
    return spectrum / scale, scale


class LinearGroup(nn.Module):
    """为每个压缩通道独立执行全频带线性映射。"""

    def __init__(
        self, in_features: int, out_features: int, num_groups: int, bias: bool = True
    ) -> None:
        """按官方初始化规则创建各组独立的线性权重。"""
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_groups = num_groups
        self.weight = Parameter(torch.empty((num_groups, out_features, in_features)))
        if bias:
            self.bias = Parameter(torch.empty(num_groups, out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """使用与标准线性层一致的方式初始化权重和偏置。"""
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            init.uniform_(self.bias, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        """对 [..., group, feature] 的每组特征应用独立线性映射。"""
        x = torch.einsum("...gh,gkh->...gk", x, self.weight)
        if self.bias is not None:
            x = x + self.bias
        return x

    def extra_repr(self) -> str:
        """返回分组线性层的主要维度配置。"""
        return (
            f"{self.in_features}, {self.out_features}, "
            f"num_groups={self.num_groups}, "
            f"bias={self.bias is not None}"
        )

class LayerNorm(nn.LayerNorm):
    """兼容通道前置或通道后置布局的 LayerNorm。"""

    def __init__(self, seq_last: bool, **kwargs) -> None:
        """记录输入张量的序列维布局。"""
        super().__init__(**kwargs)
        self.seq_last = seq_last

    def forward(self, input: Tensor) -> Tensor:
        """在配置的隐藏维上执行层归一化。"""
        if self.seq_last:
            input = input.transpose(-1, 1)
        o = super().forward(input)
        if self.seq_last:
            o = o.transpose(-1, 1)
        return o


class GroupNorm(nn.GroupNorm):
    """兼容两种序列布局的 GroupNorm。"""

    def __init__(self, seq_last: bool, **kwargs) -> None:
        """记录输入张量的序列维布局。"""
        super().__init__(**kwargs)
        self.seq_last = seq_last

    def forward(self, input: Tensor) -> Tensor:
        """按 seq_last 配置调整布局后执行 GroupNorm。"""
        if not self.seq_last:
            input = input.transpose(-1, 1)
        o = super().forward(input)
        if not self.seq_last:
            o = o.transpose(-1, 1)
        return o


# ============================================================
# SpatialNet 使用官方默认的 LN/GN 组合。
# ============================================================

class SpatialNetLayer(nn.Module):
    """依次执行跨带频率建模和窄带时间建模。"""

    def __init__(
        self,
        dim_hidden: int,
        dim_ffn: int,
        dim_squeeze: int,
        num_freqs: int,
        num_heads: int,
        dropout: Tuple[float, float, float] = (0, 0, 0),
        kernel_size: Tuple[int, int] = (5, 3),
        conv_groups: Tuple[int, int] = (8, 8),
        padding: str = "zeros",
        full: nn.Module = None,
    ) -> None:
        """组装频率卷积、全带映射、注意力和时间卷积前馈网络。"""
        super().__init__()
        f_conv_groups = conv_groups[0]
        t_conv_groups = conv_groups[1]
        f_kernel_size = kernel_size[0]
        t_kernel_size = kernel_size[1]

        # 跨带模块的局部频率卷积。
        self.fconv1 = nn.ModuleList([
            LayerNorm(normalized_shape=dim_hidden, seq_last=True),
            nn.Conv1d(
                in_channels=dim_hidden,
                out_channels=dim_hidden,
                kernel_size=f_kernel_size,
                groups=f_conv_groups,
                padding="same",
                padding_mode=padding,
            ),
            nn.PReLU(dim_hidden),
        ])

        # 在压缩通道上进行全带线性映射。
        self.norm_full = LayerNorm(normalized_shape=dim_hidden, seq_last=False)
        self.full_share = full is not None
        self.squeeze = nn.Sequential(
            nn.Conv1d(in_channels=dim_hidden, out_channels=dim_squeeze, kernel_size=1),
            nn.SiLU(),
        )
        self.dropout_full = nn.Dropout2d(dropout[2]) if dropout[2] > 0 else None
        self.full = (
            LinearGroup(num_freqs, num_freqs, num_groups=dim_squeeze)
            if full is None
            else full
        )
        self.unsqueeze = nn.Sequential(
            nn.Conv1d(in_channels=dim_squeeze, out_channels=dim_hidden, kernel_size=1),
            nn.SiLU(),
        )

        self.fconv2 = nn.ModuleList([
            LayerNorm(normalized_shape=dim_hidden, seq_last=True),
            nn.Conv1d(
                in_channels=dim_hidden,
                out_channels=dim_hidden,
                kernel_size=f_kernel_size,
                groups=f_conv_groups,
                padding="same",
                padding_mode=padding,
            ),
            nn.PReLU(dim_hidden),
        ])

        # 窄带模块的自注意力和时间卷积前馈网络。
        self.norm_mhsa = LayerNorm(normalized_shape=dim_hidden, seq_last=False)
        self.mhsa = MultiheadAttention(
            embed_dim=dim_hidden, num_heads=num_heads, batch_first=True
        )
        self.dropout_mhsa = nn.Dropout(dropout[0])

        self.tconvffn = nn.ModuleList([
            LayerNorm(normalized_shape=dim_hidden, seq_last=True),
            nn.Conv1d(in_channels=dim_hidden, out_channels=dim_ffn, kernel_size=1),
            nn.SiLU(),
            nn.Conv1d(
                in_channels=dim_ffn,
                out_channels=dim_ffn,
                kernel_size=t_kernel_size,
                padding="same",
                groups=t_conv_groups,
            ),
            nn.SiLU(),
            nn.Conv1d(
                in_channels=dim_ffn,
                out_channels=dim_ffn,
                kernel_size=t_kernel_size,
                padding="same",
                groups=t_conv_groups,
            ),
            GroupNorm(
                num_groups=t_conv_groups,
                num_channels=dim_ffn,
                seq_last=True,
            ),
            nn.SiLU(),
            nn.Conv1d(
                in_channels=dim_ffn,
                out_channels=dim_ffn,
                kernel_size=t_kernel_size,
                padding="same",
                groups=t_conv_groups,
            ),
            nn.SiLU(),
            nn.Conv1d(in_channels=dim_ffn, out_channels=dim_hidden, kernel_size=1),
        ])
        self.dropout_tconvffn = nn.Dropout(dropout[1])

    def forward(self, x: Tensor, att_mask: Optional[Tensor] = None) -> Tensor:
        """按原结构叠加频率卷积、全带映射和时间建模残差。"""
        x = x + self._fconv(self.fconv1, x)
        x = x + self._full(x)
        x = x + self._fconv(self.fconv2, x)
        x = x + self._tsa(x, att_mask)
        x = x + self._tconvffn(x)
        return x

    def _tsa(self, x: Tensor, attn_mask: Optional[Tensor]) -> Tensor:
        """沿时间轴执行窄带多头自注意力。"""
        B, F, T, H = x.shape
        x = self.norm_mhsa(x)
        x = x.reshape(B * F, T, H)
        x, _ = self.mhsa(
            x, x, x,
            need_weights=False,
            average_attn_weights=False,
            attn_mask=attn_mask,
        )
        x = x.reshape(B, F, T, H)
        return self.dropout_mhsa(x)

    def _tconvffn(self, x: Tensor) -> Tensor:
        """对每个频点独立执行时间卷积前馈网络。"""
        B, F, T, H0 = x.shape
        x = x.transpose(-1, -2)  # [B, F, H, T]
        x = x.reshape(B * F, H0, T)
        for m in self.tconvffn:
            x = m(x)
        x = x.reshape(B, F, H0, T)
        x = x.transpose(-1, -2)  # [B, F, T, H]
        return self.dropout_tconvffn(x)

    def _fconv(self, ml: nn.ModuleList, x: Tensor) -> Tensor:
        """对每一帧独立执行局部频率卷积。"""
        B, F, T, H = x.shape
        x = x.permute(0, 2, 3, 1)  # [B, T, H, F]
        x = x.reshape(B * T, H, F)
        for m in ml:
            x = m(x)
        x = x.reshape(B, T, H, F)
        x = x.permute(0, 3, 1, 2)  # [B, F, T, H]
        return x

    def _full(self, x: Tensor) -> Tensor:
        """在压缩通道空间中执行全频带线性映射。"""
        B, F, T, H = x.shape
        x = self.norm_full(x)
        x = x.permute(0, 2, 3, 1)  # [B, T, H, F]
        x = x.reshape(B * T, H, F)
        x = self.squeeze(x)  # [B*T, H', F]
        if self.dropout_full is not None:
            x = x.reshape(B, T, -1, F)
            x = x.transpose(1, 3)  # [B, F, H', T]
            x = self.dropout_full(x)
            x = x.transpose(1, 3)  # [B, T, H', F]
            x = x.reshape(B * T, -1, F)
        x = self.full(x)  # [B*T, H', F]
        x = self.unsqueeze(x)  # [B*T, H, F]
        x = x.reshape(B, T, H, F)
        x = x.permute(0, 3, 1, 2)  # [B, F, T, H]
        return x

    def extra_repr(self) -> str:
        """指示当前层是否共享全频带线性参数。"""
        return f"full_share={self.full_share}"


class SpatialNet(nn.Module):
    """以官方频率和时间模块堆叠后，线性预测每路目标的复频谱。"""

    def __init__(
        self,
        dim_input: int,
        dim_output: int,
        num_freqs: int,
        num_layers: int,
        dim_hidden: int,
        dim_ffn: int,
        dim_squeeze: int,
        num_heads: int,
        dropout: tuple[float, float, float],
        kernel_size: tuple[int, int],
        conv_groups: tuple[int, int],
        padding: str,
        full_share: int,
        encoder_kernel_size: int,
    ):
        """组装逐频点卷积编码、交替跨带和窄带模块及线性读出。"""
        super().__init__()
        self.encoder = nn.Conv1d(dim_input, dim_hidden, encoder_kernel_size, padding="same")
        full = None
        self.layers = nn.ModuleList()
        for index in range(num_layers):
            layer = SpatialNetLayer(
                dim_hidden=dim_hidden,
                dim_ffn=dim_ffn,
                dim_squeeze=dim_squeeze,
                num_freqs=num_freqs,
                num_heads=num_heads,
                dropout=dropout,
                kernel_size=kernel_size,
                conv_groups=conv_groups,
                padding=padding,
                full=full if index > full_share else None,
            )
            full = layer.full
            self.layers.append(layer)
        self.decoder = nn.Linear(dim_hidden, dim_output)

    def forward(self, features: Tensor) -> Tensor:
        """把 [B,F,T,2C] 输入编码为 [B,F,T,2S] 目标实虚频谱。"""
        batch, freqs, frames, channels = features.shape
        x = features.reshape(batch * freqs, frames, channels).transpose(1, 2)
        x = self.encoder(x).transpose(1, 2).reshape(batch, freqs, frames, -1)
        for layer in self.layers:
            x = layer(x)
        return self.decoder(x)


class SpatialNetSeparator(nn.Module):
    """把 [B,C,N] 混合波形映射为参考麦克风上的 [B,S,N] 语音。

    参数:
        stft_length, stft_shift: FFT 点数和帧移，单位为采样点。
        sample_rate: 模型使用的采样率，单位为 Hz。
        n_channels: 输入麦克风数量，固定以第 0 通道为参考。
        max_sources: 输出槽数，每次前向由 target_count 指定所需路数。
        num_layers, dim_hidden, dim_ffn: 模块层数、隐藏维度和前馈维度。
        dim_squeeze: 全带线性映射的压缩通道数。
        num_heads: 窄带自注意力头数。
        dropout: 自注意力、时间卷积前馈和全带频率丢弃概率。
        kernel_size, conv_groups: 频率和时间卷积各自的核长及组数。
        padding: 频率卷积的填充模式。
        full_share: 全带线性层开始共享前的末层索引。
        encoder_kernel_size: 输入时间卷积的核长。
    """

    def __init__(
        self,
        stft_length: int = 512,
        stft_shift: int = 256,
        sample_rate: int = 16000,
        n_channels: int = 6,
        max_sources: int = 5,
        num_layers: int = 6,
        dim_hidden: int = 128,
        dim_ffn: int = 256,
        dim_squeeze: int = 4,
        num_heads: int = 4,
        dropout: tuple[float, float, float] = (0.0, 0.0, 0.0),
        kernel_size: tuple[int, int] = (5, 3),
        conv_groups: tuple[int, int] = (8, 8),
        padding: str = "zeros",
        full_share: int = 0,
        encoder_kernel_size: int = 5,
    ):
        """配置波形变换和采用官方小模型规模的 SpatialNet 主干。"""
        super().__init__()
        integers = (
            stft_length, stft_shift, sample_rate, n_channels, max_sources,
            num_layers, dim_hidden, dim_ffn, dim_squeeze, num_heads, encoder_kernel_size,
        )
        if any(type(value) is not int or value < 1 for value in integers):
            raise ValueError("STFT 点数、帧移、采样率、通道数、槽数和网络维度必须是正整数")
        if max_sources > 5:
            raise ValueError("max_sources 必须在 1 至 5 之间")
        self.stft_length = stft_length
        self.stft_shift = stft_shift
        self.sample_rate = sample_rate
        self.n_channels = n_channels
        self.max_sources = max_sources
        self.register_buffer("window", torch.hann_window(stft_length))
        self.spatial_net = SpatialNet(
            dim_input=2 * n_channels,
            dim_output=2 * max_sources,
            num_freqs=stft_length // 2 + 1,
            num_layers=num_layers,
            dim_hidden=dim_hidden,
            dim_ffn=dim_ffn,
            dim_squeeze=dim_squeeze,
            num_heads=num_heads,
            dropout=dropout,
            kernel_size=kernel_size,
            conv_groups=conv_groups,
            padding=padding,
            full_share=full_share,
            encoder_kernel_size=encoder_kernel_size,
        )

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
        """按已知人数读取前 S 路复谱，反归一化并恢复原长波形。"""
        if type(target_count) is not int or not 1 <= target_count <= self.max_sources:
            raise ValueError(f"target_count 必须为 1～{self.max_sources} 的整数")
        if not isinstance(mixture, torch.Tensor) or not mixture.is_floating_point():
            raise ValueError("mixture 必须为实数浮点 Tensor")
        if mixture.ndim != 3 or mixture.shape[0] == 0 or mixture.shape[1] != self.n_channels:
            raise ValueError(f"mixture 必须为非空 [B,{self.n_channels},N] 波形")
        if mixture.shape[-1] <= self.stft_length // 2:
            raise ValueError("混合波形长度必须大于 STFT 反射填充长度")
        spectrum = self._get_stft(mixture)
        spectrum, scale = normalize_spatialnet_spectrum(spectrum)
        features = torch.view_as_real(spectrum.permute(0, 2, 3, 1)).flatten(-2)
        batch, freqs, frames, _ = features.shape
        prediction = self.spatial_net(features).reshape(batch, freqs, frames, self.max_sources, 2)
        prediction = prediction[:, :, :, :target_count]
        estimate = torch.complex(prediction[..., 0], prediction[..., 1]).permute(0, 3, 1, 2)
        return self._get_istft(estimate * scale, mixture.shape[-1])


class SpatialNetComplexityProfiler(BSSComplexityProfiler):
    """补充分组线性层、归一化和 SiLU 的整体复杂度统计。"""

    @staticmethod
    def _linear_group_macs(module, inputs, output):
        """按每组输出元素统计频率线性映射及其偏置。"""
        del inputs
        return int(
            output.numel() * (module.in_features + int(module.bias is not None))
        )

    @staticmethod
    def _normalization_macs_hook(module, inputs, output):
        """按 ptflops 的归一化口径补充自定义 LN 和 GN 子类。"""
        del output
        affine = getattr(module, "affine", getattr(module, "elementwise_affine", False))
        module.__flops__ += int(inputs[0].numel() * (2 if affine else 1))

    @staticmethod
    def _activation_macs_hook(module, inputs, output):
        """沿用 ptflops 激活层的逐元素计数约定统计 SiLU。"""
        del inputs
        module.__flops__ += int(output.numel())

    def _custom_modules_hooks(self):
        """补充默认映射未覆盖的叶子模块，注意力使用内置计数。"""
        return {
            LayerNorm: self._normalization_macs_hook,
            GroupNorm: self._normalization_macs_hook,
            nn.SiLU: self._activation_macs_hook,
        }

    def _additional_macs_hooks(self):
        """按实际调用累计共享线性层，避免 ptflops 沿多条父路径重复求和。"""
        return {LinearGroup: self._linear_group_macs}


if __name__ == "__main__":
    args = {
        "n_channels": 6,  # 输入麦克风数量。
        "max_sources": 5,  # 网络输出槽数。
        "target_count": 2,  # 本次自检的已知说话人数。
        "self_check_samples": 1027,  # 短波形自检的采样点数，用于验证原长恢复。
        "n_samples": 16000,  # 整体统计的输入采样点数，默认对应 1 秒。
        "batch_size": 1,  # 自检及整体 MACs 统计的批大小。
    }
    torch.set_num_threads(1)
    model = SpatialNetSeparator(n_channels=args["n_channels"], max_sources=args["max_sources"]).eval()
    mixture = torch.randn(args["batch_size"], args["n_channels"], args["self_check_samples"])
    with torch.no_grad():
        separated = model(mixture, target_count=args["target_count"])
    if separated.shape != (args["batch_size"], args["target_count"], args["self_check_samples"]) or not torch.isfinite(separated).all():
        raise RuntimeError("SpatialNet 自检的输出形状或数值无效")
    print(f"SpatialNet 分离输出：{tuple(separated.shape)}")
    SpatialNetComplexityProfiler(
        model, n_samples=args["n_samples"], batch_size=args["batch_size"],
        target_count=args["target_count"],
    ).print_report()
