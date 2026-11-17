# SPDX-License-Identifier: GPL-2.0-only
"""SoundCompass DoA before FA 的六麦单通道适配及整体模型复杂度统计。

依据 Dayun Choi 与 Jung-Woo Choi 的 SoundCompass 实现，保留 Gabor 分析、
参考麦归一化、方向条件和 DeepASA，并分别预测 mic0 的直达声和反射声。
官方 Mamba 和 FlashAttention 在支持 BF16 的 CUDA 设备上运行。
上游代码版本为 dc11183e621b00a253b6ef3541edcdb22995f95c。
https://github.com/ChoiShio/SoundCompass
许可证见 models/licenses/SoundCompass.txt。
"""

import copy
import math
from functools import partial

import numpy as np
import torch
from librosa import hz_to_midi, midi_to_hz
from torch import Tensor, nn
from torch.nn import Parameter
from torch.nn import functional as F


# 导入错误延迟到本模型构造时报告，不影响其他模型运行。
try:
    from flash_attn import flash_attn_func as _flash_attn_func

    _FLASH_ATTN_AVAILABLE = True
except Exception as error:
    _flash_attn_func = None
    _FLASH_ATTN_AVAILABLE = False
    _FLASH_IMPORT_ERROR = str(error)

try:
    from mamba_ssm.models.mixer_seq_simple import _init_weights as _mamba_init_weights
    from mamba_ssm.modules.block import Block as _MambaBlock
    from mamba_ssm.modules.mamba2_simple import Mamba2Simple as _Mamba2Simple
    from mamba_ssm.ops.triton import ssd_combined as _mamba_ssd_combined
    from mamba_ssm.ops.triton.layer_norm import RMSNorm as _RMSNorm

    _MAMBA_FUSED_PATH_AVAILABLE = (
        getattr(_mamba_ssd_combined, "causal_conv1d_fwd_function", None) is not None
    )

    _MAMBA_AVAILABLE = True
except Exception as error:
    _mamba_init_weights = None
    _MambaBlock = None
    _Mamba2Simple = None
    _mamba_ssd_combined = None
    _RMSNorm = None
    _MAMBA_FUSED_PATH_AVAILABLE = False
    _MAMBA_AVAILABLE = False
    _MAMBA_IMPORT_ERROR = str(error)


def validate_official_dependencies():
    """检查官方扩展和 BF16 CUDA 设备，禁止替换为其他网络或后端。"""
    missing = []
    if not _MAMBA_AVAILABLE:
        missing.append("mamba_ssm: " + _MAMBA_IMPORT_ERROR)
    if not _FLASH_ATTN_AVAILABLE:
        missing.append("flash_attn: " + _FLASH_IMPORT_ERROR)
    if missing:
        raise ImportError("SoundCompass 需要官方 Mamba/FlashAttention：" + "; ".join(missing))
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("SoundCompass 官方后端需要支持 BF16 的 CUDA 设备")


if _MAMBA_AVAILABLE:

    class _BlockCompatibleMamba2Simple(_Mamba2Simple):
        """适配官方 Block 与 Mamba2Simple 的前向接口。"""

        def __init__(self, *args, **kwargs):
            """构造与官方 Block 接口兼容的 Mamba 扫描器。"""
            kwargs.setdefault("use_mem_eff_path", _MAMBA_FUSED_PATH_AVAILABLE)
            super().__init__(*args, **kwargs)

        def forward(
            self,
            input_tensor: Tensor,
            inference_params=None,
            **kwargs,
        ) -> Tensor:
            """将 Block 的序列输入传入 Mamba 扫描器。"""
            if inference_params is not None:
                raise ValueError("SoundCompass 不支持 Mamba 缓存推理")
            return super().forward(input_tensor, **kwargs)

else:
    _BlockCompatibleMamba2Simple = None


# 以下球谐、子带条件与 DeepASA 组件沿用项目的 SoundCompass 适配实现。
class SphericalHarmonicEncoder(nn.Module):
    """将目标方向编码为实部/虚部球谐特征。"""

    def __init__(self, spherical_order: int = 5):
        """配置球谐展开阶数和实值输出维度。"""
        super().__init__()
        if not isinstance(spherical_order, int) or spherical_order < 0:
            raise ValueError("spherical_order 必须为非负整数")
        self.spherical_order = spherical_order
        self.output_dim = 2 * (spherical_order + 1) ** 2

    @staticmethod
    def _associated_legendre(degree: int, order: int, x: Tensor) -> Tensor:
        """递推计算缔合勒让德多项式。"""
        p_mm = torch.ones_like(x)
        if order > 0:
            somx2 = torch.sqrt(torch.clamp(1.0 - x * x, min=0.0))
            factor = 1.0
            for _ in range(order):
                p_mm = p_mm * (-factor) * somx2
                factor += 2.0
        if degree == order:
            return p_mm
        p_mmp1 = x * (2 * order + 1) * p_mm
        if degree == order + 1:
            return p_mmp1
        p_lm2, p_lm1 = p_mm, p_mmp1
        for current_degree in range(order + 2, degree + 1):
            p_lm = (
                (2 * current_degree - 1) * x * p_lm1
                - (current_degree + order - 1) * p_lm2
            ) / (current_degree - order)
            p_lm2, p_lm1 = p_lm1, p_lm
        return p_lm1

    def _positive_harmonic(
        self,
        degree: int,
        order: int,
        cos_colatitude: Tensor,
        azimuth_rad: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """计算非负阶复球谐函数的实部和虚部。"""
        legendre = self._associated_legendre(degree, order, cos_colatitude)
        log_norm = (
            math.log(2 * degree + 1)
            - math.log(4 * math.pi)
            + math.lgamma(degree - order + 1)
            - math.lgamma(degree + order + 1)
        )
        norm = math.exp(0.5 * log_norm)
        phase = order * azimuth_rad
        return norm * legendre * torch.cos(phase), norm * legendre * torch.sin(phase)

    def forward(self, target_dirs: Tensor) -> Tensor:
        """输出 [B, 2*(order+1)^2] 的实值球谐条件。"""
        if target_dirs.ndim == 1:
            target_dirs = target_dirs[:, None]
        azimuth_deg = torch.remainder(target_dirs[:, 0].float(), 360.0)
        elevation_deg = (
            target_dirs[:, 1].float()
            if target_dirs.shape[1] == 2
            else torch.zeros_like(azimuth_deg)
        )
        azimuth_rad = azimuth_deg * (math.pi / 180.0)
        cos_colatitude = torch.sin(elevation_deg * (math.pi / 180.0)).clamp(-1.0, 1.0)

        real_parts = []
        imag_parts = []
        for degree in range(self.spherical_order + 1):
            for order in range(-degree, degree + 1):
                real, imag = self._positive_harmonic(
                    degree,
                    abs(order),
                    cos_colatitude,
                    azimuth_rad,
                )
                if order < 0:
                    sign = -1.0 if abs(order) % 2 else 1.0
                    real, imag = sign * real, -sign * imag
                real_parts.append(real)
                imag_parts.append(imag)
        return torch.cat(
            (torch.stack(real_parts, dim=-1), torch.stack(imag_parts, dim=-1)),
            dim=-1,
        )


class AdaNorm(nn.Module):
    """SoundCompass 使用的自适应归一化。"""

    def __init__(
        self,
        normalized_shape: int | tuple[int, ...],
        k: float = 0.1,
        eps: float = 1.0e-5,
        bias: bool = True,
    ):
        """配置自适应归一化的通道形状、缩放和偏置。"""
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.k = k
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(self.normalized_shape))
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.normalized_shape))
        else:
            self.register_parameter("bias", None)

    def forward(self, input_tensor: Tensor) -> Tensor:
        """沿最后一维执行自适应归一化。"""
        mean = input_tensor.mean(dim=-1, keepdim=True)
        variance = (input_tensor - mean).pow(2).mean(dim=-1, keepdim=True) + self.eps
        normalized = (input_tensor - mean) * torch.rsqrt(variance)
        output = self.weight * (1.0 - self.k * normalized) * normalized
        if self.bias is not None:
            output = output + self.bias
        return output


class RefinedFiLM(nn.Module):
    """根据 DOA 条件生成 SoundCompass 子带级 FiLM 调制。"""

    def __init__(self, feature_dim: int, condition_dim: int, mode: str = "refine"):
        """按所选模式构造方向条件的缩放和偏移投影。"""
        super().__init__()
        if mode == "plain":
            self.gamma = nn.Linear(condition_dim, feature_dim)
            self.beta = nn.Linear(condition_dim, feature_dim)
        elif mode == "refine":
            self.gamma = nn.Sequential(
                nn.Linear(condition_dim, feature_dim),
                AdaNorm(feature_dim),
                nn.PReLU(),
            )
            self.beta = nn.Sequential(
                nn.Linear(condition_dim, feature_dim),
                AdaNorm(feature_dim),
                nn.PReLU(),
            )
        else:
            raise ValueError("RefinedFiLM mode 必须为 plain 或 refine")

    def forward(self, feature: Tensor, condition: Tensor) -> Tensor:
        """返回与 feature 同形状的条件调制特征。"""
        gamma, beta = self.gamma(condition), self.beta(condition)
        if condition.ndim == 2:
            while gamma.ndim < feature.ndim:
                gamma = gamma.unsqueeze(-1)
                beta = beta.unsqueeze(-1)
        elif condition.ndim == 3:
            gamma = gamma.permute(0, 2, 1).unsqueeze(-1)
            beta = beta.permute(0, 2, 1).unsqueeze(-1)
        else:
            raise ValueError("condition 必须为 [B,C] 或 [B,T,C]")
        return gamma * feature + beta


def _musical_filterbank(
    n_bands: int,
    sample_rate: int,
    n_freqs: int,
) -> Tensor:
    """生成官方 Musical BandSplit 使用的重叠频带掩码。"""
    n_fft = 2 * (n_freqs - 1)
    delta_f = sample_rate / n_fft
    f_min = sample_rate / n_fft
    f_max = sample_rate / 2.0
    bandwidth_mult = 2.0 ** (np.log2(f_max / f_min) / n_bands)
    low_midi = max(0.0, hz_to_midi(f_min))
    high_midi = hz_to_midi(f_max)
    hz_points = midi_to_hz(np.linspace(low_midi, high_midi, n_bands))
    low_bins = np.floor((hz_points / bandwidth_mult) / delta_f).astype(int)
    high_bins = np.ceil((hz_points * bandwidth_mult) / delta_f).astype(int)

    filterbank = np.zeros((n_bands, n_freqs), dtype=np.float32)
    for index in range(n_bands):
        start = max(0, int(low_bins[index]))
        end = min(n_freqs, int(high_bins[index]) + 1)
        if end <= start:
            end = min(n_freqs, start + 1)
        filterbank[index, start:end] = 1.0
    filterbank[0, : max(1, int(low_bins[0]))] = 1.0
    filterbank[-1, min(n_freqs, int(high_bins[-1]) + 1) :] = 1.0
    return torch.as_tensor(filterbank)


def _build_band_specs(
    n_fft: int,
    sample_rate: int,
    n_bands: int,
) -> tuple[list[tuple[int, int]], list[Tensor]]:
    """生成频带边界及重叠频带的归一化权重。"""
    filterbank = _musical_filterbank(n_bands, sample_rate, n_fft // 2 + 1)
    weight_per_bin = filterbank.sum(dim=0, keepdim=True).clamp_min(1.0e-8)
    normalized_filterbank = filterbank / weight_per_bin
    band_specs: list[tuple[int, int]] = []
    freq_weights: list[Tensor] = []
    for index in range(n_bands):
        active = torch.nonzero(filterbank[index] > 0.0).flatten()
        if active.numel() == 0:
            continue
        start = int(active[0])
        end = int(active[-1]) + 1
        band_specs.append((start, end))
        freq_weights.append(normalized_filterbank[index, start:end])
    return band_specs, freq_weights


class BandSplitEnc(nn.Module):
    """官方 Musical BandSplit 与 DOA RefinedFiLM 编码器。"""

    def __init__(
        self,
        bandsplits: list[tuple[int, int]],
        freq_weights: list[Tensor],
        feature_dim: int,
        clue_dim: int,
        emb_dim: int = 64,
        target_dim: int = 64,
    ):
        """按各子带的频点数创建特征、方向和重叠加权映射。"""
        super().__init__()
        self.bandsplits = bandsplits
        self.freq_weights = freq_weights
        self.target_dim = target_dim
        self.feature_encoder = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(feature_dim, emb_dim),
                    AdaNorm(emb_dim),
                    nn.PReLU(),
                )
                for _ in bandsplits
            ]
        )
        self.clue_encoder = nn.ModuleList(
            [RefinedFiLM(emb_dim, clue_dim, mode="refine") for _ in bandsplits]
        )
        self.target_decoder = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(emb_dim, target_dim),
                    AdaNorm(target_dim),
                    nn.PReLU(),
                )
                for _ in bandsplits
            ]
        )

    def forward(self, feature: Tensor, clue_vec: Tensor) -> Tensor:
        """将 [B,C,T,F] 的 SPIN 与 DOA 融合为 [B,target_dim,T,F]。"""
        if feature.ndim != 4:
            raise ValueError("feature 必须为 [B,C,T,F]")
        batch, _, n_times, n_freq = feature.shape
        outputs = torch.zeros(
            batch,
            self.target_dim,
            n_times,
            n_freq,
            device=feature.device,
            dtype=feature.dtype,
        )
        for index, (start, end) in enumerate(self.bandsplits):
            band = feature[..., start:end].permute(0, 2, 3, 1).contiguous()
            band = self.feature_encoder[index](band).permute(0, 3, 1, 2).contiguous()
            band = band + self.clue_encoder[index](band, clue_vec)
            band = (
                self.target_decoder[index](band.permute(0, 2, 3, 1).contiguous())
                .permute(0, 3, 1, 2)
                .contiguous()
            )
            weight = self.freq_weights[index].to(device=band.device, dtype=band.dtype)
            outputs[..., start:end] += band * weight[None, None, None, :]
        return outputs


class SPINFeature(nn.Module):
    """计算六麦相位 cos/sin 通道的两两外积特征。"""

    def __init__(self, n_mics: int = 6):
        """校验麦克风数量并记录空间特征的通道数。"""
        super().__init__()
        if n_mics != 6:
            raise ValueError("SoundCompass 当前固定支持 6 个麦克风")
        self.n_mics = n_mics
        self.output_channels = (2 * n_mics) ** 2

    def forward(self, noisy_stft: Tensor) -> Tensor:
        """输入 [B,M,F,T] 复谱，输出 [B,(2M)^2,T,F]。"""
        if noisy_stft.ndim != 4 or not torch.is_complex(noisy_stft):
            raise ValueError("noisy_stft 必须为复数 [B,M,F,T]")
        if noisy_stft.shape[1] != self.n_mics:
            raise ValueError("输入麦克风数与 SPIN 配置不一致")
        phase = noisy_stft.permute(0, 1, 3, 2).contiguous()
        phase_angle = torch.angle(phase)
        phase = torch.cat((torch.cos(phase_angle), torch.sin(phase_angle)), dim=1)
        spin = torch.einsum("bcij,bdij->bcdij", phase, phase)
        return spin.reshape(
            spin.shape[0], self.output_channels, spin.shape[-2], spin.shape[-1]
        )


class Attention(nn.Module):
    """采用官方 FlashAttention，内部 Q/K/V 使用 BF16。"""

    def __init__(self, dim: int, heads: int, dropout: float):
        """构造投影，多头保留输出映射，单头按官方使用恒等映射。"""
        super().__init__()
        validate_official_dependencies()
        inner_dim = dim * heads
        self.heads = heads
        self.head_dim = dim
        self.scale = self.head_dim**-0.5
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)
        self.dropout = dropout
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim), nn.Dropout(dropout),
        ) if heads != 1 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        """对 CUDA 序列执行注意力，评估阶段关闭随机丢弃。"""
        if not x.is_cuda:
            raise RuntimeError("SoundCompass FlashAttention 仅支持 CUDA 输入")
        batch, length, _ = x.shape
        q = self.to_q(x).reshape(batch, length, self.heads, self.head_dim)
        k = self.to_k(x).reshape(batch, length, self.heads, self.head_dim)
        v = self.to_v(x).reshape(batch, length, self.heads, self.head_dim)
        output = _flash_attn_func(
            q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16),
            dropout_p=self.dropout if self.training else 0.0,
        ).to(x.dtype)
        return self.to_out(output.reshape(batch, length, self.heads * self.head_dim))


class BiMamba(nn.Module):
    """执行官方双向 Mamba 状态扫描及末端线性融合。"""

    def __init__(self, in_channels: int, n_layer: int = 1, bidirectional: bool = True):
        """配置官方扫描模块，不提供替代网络。"""
        super().__init__()
        validate_official_dependencies()
        self.bidirectional = bidirectional
        self.forward_blocks = nn.ModuleList([
            _MambaBlock(
                in_channels,
                mixer_cls=partial(_BlockCompatibleMamba2Simple, layer_idx=index,
                                  d_state=16, d_conv=4, expand=4, headdim=16),
                norm_cls=partial(_RMSNorm, eps=1.0e-5),
                mlp_cls=nn.Identity, fused_add_norm=False,
            ) for index in range(n_layer)
        ])
        if bidirectional:
            self.backward_blocks = nn.ModuleList([
                _MambaBlock(
                    in_channels,
                    mixer_cls=partial(_BlockCompatibleMamba2Simple, layer_idx=index,
                                      d_state=16, d_conv=4, expand=4, headdim=16),
                    norm_cls=partial(_RMSNorm, eps=1.0e-5),
                    mlp_cls=nn.Identity, fused_add_norm=False,
                ) for index in range(n_layer)
            ])
        self.apply(partial(_mamba_init_weights, n_layer=n_layer))
        self.FC = nn.Linear(2 * in_channels, 2 * in_channels)

    def forward(self, input_tensor: Tensor) -> Tensor:
        """将 [B,L,C] 经双向状态扫描转换为 [B,L,2C]。"""
        if not input_tensor.is_cuda:
            raise RuntimeError("SoundCompass Mamba 需要 CUDA 输入")
        for_residual = None
        forward_feature = input_tensor.clone()
        for block in self.forward_blocks:
            forward_feature, for_residual = block(forward_feature, for_residual)
        residual = forward_feature + for_residual if for_residual is not None else forward_feature
        if self.bidirectional:
            back_residual = None
            backward_feature = torch.flip(input_tensor, [1])
            for block in self.backward_blocks:
                backward_feature, back_residual = block(backward_feature, back_residual)
            backward_feature = backward_feature + back_residual if back_residual is not None else backward_feature
            residual = torch.cat((residual, torch.flip(backward_feature, [1])), dim=-1)
        else:
            residual = torch.cat((residual, residual), dim=-1)
        return self.FC(residual)


class MambaFFN(nn.Module):
    """DeepASA 时间模块使用的 Mamba 前馈网络。"""

    def __init__(self, dim: int, hidden_dim: int, dropout: float):
        """构造双向 Mamba 扫描和时间前馈投影。"""
        super().__init__()
        self.net = nn.Sequential(
            BiMamba(dim, 1, bidirectional=True),
            nn.Mish(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        """对 [B,L,C] 序列执行时间前馈变换。"""
        return self.net(x)


class FeedForward(nn.Module):
    """DeepASA 频率模块使用的前馈网络。"""

    def __init__(self, dim: int, hidden_dim: int, dropout: float):
        """构造频率轴的非线性前馈投影。"""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.Mish(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        """对 [B,L,C] 序列执行频率前馈变换。"""
        return self.net(x)


class GatedConv(nn.Module):
    """DeepASA 使用的门控一维卷积。"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        padding: int = 1,
    ):
        """构造分组卷积及其并行门控。"""
        super().__init__()
        self.conv_feature = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding,
        )
        self.conv_gate = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding,
        )
        self.activation = nn.Mish()

    def forward(self, x: Tensor) -> Tensor:
        """计算 feature * Mish(gate)。"""
        return self.conv_feature(x) * self.activation(self.conv_gate(x))


class PreNorm(nn.Module):
    """对序列特征先执行 LayerNorm 再调用子模块。"""

    def __init__(self, dim: int, module: nn.Module):
        """创建与内部序列模块同维度的前置归一化。"""
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.module = module

    def forward(self, x: Tensor) -> Tensor:
        """执行归一化后的子模块计算。"""
        return self.module(self.norm(x))


class LayerNormalization4D(nn.Module):
    """沿通道维执行 DeepASA 四维层归一化。"""

    def __init__(self, input_dimension: int, eps: float = 1.0e-5):
        """初始化通道维归一化所用的缩放和偏置。"""
        super().__init__()
        self.gamma = Parameter(torch.ones(1, input_dimension, 1, 1))
        self.beta = Parameter(torch.zeros(1, input_dimension, 1, 1))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        """输入 [B,C,T,F]，仅沿 C 维归一化。"""
        if x.ndim != 4:
            raise ValueError("LayerNormalization4D 需要四维输入")
        mean = x.mean(dim=1, keepdim=True)
        std = torch.sqrt(x.var(dim=1, unbiased=False, keepdim=True) + self.eps)
        return ((x - mean) / std) * self.gamma + self.beta


class DeFTANblock(nn.Module):
    """官方 DeFTANblock，交替执行频率和时间轴建模。"""

    def __init__(
        self,
        emb_dim: int,
        emb_ks: int,
        emb_hs: int,
        hidden_dim: int,
        n_head: int,
        dropout: float,
        eps: float,
    ):
        """创建分别沿频率轴和时间轴计算的子模块。"""
        super().__init__()
        self.intra_norm = LayerNormalization4D(emb_dim, eps)
        self.intra_inv = GatedConv(emb_dim, emb_dim)
        self.intra_att = PreNorm(emb_dim, Attention(emb_dim, n_head, dropout))
        self.intra_ffw = PreNorm(emb_dim, FeedForward(emb_dim, hidden_dim, dropout))
        self.inter_norm = LayerNormalization4D(emb_dim, eps)
        self.inter_inv = GatedConv(emb_dim, emb_dim)
        self.inter_att = PreNorm(emb_dim, Attention(emb_dim, n_head, dropout))
        self.inter_ffw = PreNorm(emb_dim, MambaFFN(emb_dim, hidden_dim, dropout))
        self.emb_ks = emb_ks
        self.emb_hs = emb_hs

    def forward(self, x: Tensor) -> Tensor:
        """输入输出均为 [B,C,T,F]。"""
        if x.ndim != 4:
            raise ValueError("DeFTANblock 需要 [B,C,T,F] 输入")
        batch, channels, old_times, old_freq = x.shape
        if self.emb_hs <= 0:
            raise ValueError("emb_hs 必须为正数")
        new_times = (
            math.ceil((old_times - self.emb_ks) / self.emb_hs) * self.emb_hs
            + self.emb_ks
        )
        new_freq = (
            math.ceil((old_freq - self.emb_ks) / self.emb_hs) * self.emb_hs
            + self.emb_ks
        )
        new_times = max(new_times, old_times)
        new_freq = max(new_freq, old_freq)
        x = F.pad(x, (0, new_freq - old_freq, 0, new_times - old_times))

        input_feature = x
        intra = self.intra_norm(input_feature)
        intra = (
            intra.transpose(1, 2)
            .contiguous()
            .view(batch * new_times, channels, new_freq)
        )
        intra = self.intra_inv(intra) + intra
        intra = intra.transpose(1, 2)
        intra = self.intra_att(intra) + intra
        intra = self.intra_ffw(intra) + intra
        intra = intra.transpose(1, 2)
        intra = (
            intra.view(batch, new_times, channels, new_freq)
            .transpose(1, 2)
            .contiguous()
        )
        intra = intra + input_feature

        inter = self.inter_norm(intra)
        inter = (
            inter.permute(0, 3, 1, 2)
            .contiguous()
            .view(batch * new_freq, channels, new_times)
        )
        inter = self.inter_inv(inter) + inter
        inter = inter.transpose(1, 2)
        inter = self.inter_att(inter) + inter
        inter = self.inter_ffw(inter) + inter
        inter = inter.transpose(1, 2)
        inter = inter.view(batch, new_freq, channels, new_times)
        inter = inter.permute(0, 2, 3, 1).contiguous()
        return inter + intra


class DeepASA(nn.Module):
    """SoundCompass 原论文 DeepASA/DeFTAN 特征主干。"""

    def __init__(
        self,
        emb_dim: int = 64,
        n_layers: int = 6,
        hidden_dim: int = 256,
        n_head: int = 4,
        emb_ks: int = 4,
        emb_hs: int = 1,
        dropout: float = 0.1,
        eps: float = 1.0e-5,
    ):
        """按配置堆叠 DeFTANblock 特征处理层。"""
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                DeFTANblock(
                    emb_dim,
                    emb_ks,
                    emb_hs,
                    hidden_dim,
                    n_head,
                    dropout,
                    eps,
                )
                for _ in range(n_layers)
            ]
        )

    def forward(self, feature: Tensor) -> Tensor:
        """逐层执行 DeFTANblock，输入输出均为 [B,C,T,F]。"""
        for block in self.blocks:
            feature = block(feature)
        return feature


class GaborSTFT(nn.Module):
    """逐帧估计高斯分析窗并用固定 Hann 合成窗重建解码频谱。"""

    def __init__(self, n_fft: int, n_hop: int):
        """配置分析窗口网络、采样位置和合成窗。"""
        super().__init__()
        self.n_fft = n_fft
        self.n_hop = n_hop
        self.window_conv = nn.Conv1d(1, 64, kernel_size=n_fft, stride=n_hop, padding=n_fft // 2)
        self.mu_linear = nn.Linear(64, 1)
        self.sigma_linear = nn.Linear(64, 1)
        positions = torch.arange(-(n_fft // 2), n_fft // 2, dtype=torch.float32)
        self.register_buffer("positions", positions, persistent=False)
        self.register_buffer("window", torch.hann_window(n_fft))
        nn.init.constant_(self.window_conv.weight, 1e-4)
        nn.init.constant_(self.window_conv.bias, 1e-4)
        nn.init.constant_(self.mu_linear.weight, 1e-4)
        nn.init.constant_(self.mu_linear.bias, 1e-4)
        nn.init.constant_(self.sigma_linear.weight, 1e-4)
        nn.init.constant_(self.sigma_linear.bias, n_fft / 6)

    def forward(self, mixture: Tensor) -> Tensor:
        """将 [B,M,T] 波形转换为 [B,M,F,K] 的单边复频谱。"""
        batch, channels, samples = mixture.shape
        # Gabor 窗的窄峰计算和 FFT 使用 FP32。
        with torch.autocast(device_type=mixture.device.type, enabled=False):
            signal = mixture.reshape(batch * channels, samples).float()
            features = self.window_conv(signal.unsqueeze(1)).transpose(1, 2)
            mu = torch.sigmoid(self.mu_linear(features)) * self.n_fft - self.n_fft // 2
            sigma = F.softplus(self.sigma_linear(features)).clamp_min(torch.finfo(signal.dtype).eps)
            log_window = -0.5 * ((self.positions - mu) / sigma).square()
            window = F.normalize((log_window - log_window.amax(dim=-1, keepdim=True)).exp(), dim=-1)
            frames = F.pad(signal, (self.n_fft // 2, self.n_fft // 2)).unfold(-1, self.n_fft, self.n_hop)
            spectrum = torch.fft.rfft(frames * window).transpose(-1, -2)
        return spectrum.reshape(batch, channels, *spectrum.shape[-2:])

    def inverse(self, spectrum: Tensor, samples: int) -> Tensor:
        """对 [B,2,F,K] 的两个解码复频谱执行固定 Hann iSTFT。"""
        with torch.autocast(device_type=spectrum.device.type, enabled=False):
            waveform = torch.istft(
                spectrum.flatten(0, 1), self.n_fft, self.n_hop,
                window=self.window, center=True, length=samples,
            )
        return waveform.reshape(*spectrum.shape[:2], samples)


class SoundCompass(nn.Module):
    """以单个目标方向为条件提取 mic0 的直达声及完整反射声。

    输入为六通道混合波形 noisy_td[B,6,T] 和方向 target_dirs[B,2]。
    方向依次为方位角 [0,360) 和俯仰角 [-90,90]，单位为度，
    按项目约定以正 Y 轴为方位零度并朝正 X 轴增加。
    默认输出 [B,T] 的完整混响波形。return_components=True 时返回
    分别为 [B,T] 的 (直达声, 反射声)。

    参数:
        stft_length, stft_shift: Gabor 分析的 FFT 点数与帧移。
        n_channels, sample_rate: 麦克风数量与音频采样率。
        emb_dim, n_layers, hidden_dim: DeepASA 特征维度、层数与前馈维度。
        n_head, emb_ks, emb_hs: 注意力头数及主干分块核与步长。
        sh_order, n_bands: 球谐方向编码阶数与重叠子带数量。
        dropout, eps: 主干丢弃概率与归一化数值稳定项。
    """

    required_device = "cuda"

    def __init__(
        self,
        stft_length: int = 640,
        stft_shift: int = 320,
        n_channels: int = 6,
        sample_rate: int = 16000,
        emb_dim: int = 64,
        sh_order: int = 5,
        n_bands: int = 31,
        n_layers: int = 6,
        hidden_dim: int = 256,
        n_head: int = 4,
        emb_ks: int = 4,
        emb_hs: int = 1,
        dropout: float = 0.1,
        eps: float = 1e-5,
    ):
        """构造 Gabor 前端、方向条件、六层主干和双波形解码头。"""
        super().__init__()
        if n_channels != 6:
            raise ValueError("SoundCompass 适配六通道麦克风输入")
        if type(stft_length) is not int or stft_length < 2 or stft_length % 2:
            raise ValueError("Gabor STFT 窗长必须是至少为 2 的偶数")
        if type(stft_shift) is not int or not 0 < stft_shift < stft_length:
            raise ValueError("STFT 帧移必须大于 0，且小于窗长")
        dimensions = (sample_rate, emb_dim, n_bands, n_layers, hidden_dim, n_head, emb_ks, emb_hs)
        if any(type(value) is not int or value <= 0 for value in dimensions):
            raise ValueError("采样率、模型维度、层数和卷积参数必须为正整数")
        if hidden_dim != 4 * emb_dim:
            raise ValueError("MambaFFN 的 hidden_dim 必须等于 4 倍 emb_dim")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError("dropout 必须位于 [0,1]")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps 必须为正有限数")
        validate_official_dependencies()
        self.runtime_backend = {
            "mamba": "mamba2_simple",
            "attention": "flash_attention",
            "attention_dtype": "bfloat16",
            "mamba_use_mem_eff_path": _MAMBA_FUSED_PATH_AVAILABLE,
        }
        self.n_channels = n_channels
        self.sample_rate = sample_rate
        self.stft_length = stft_length
        self.stft_shift = stft_shift
        self.pad_mode = "constant"
        self.stft = GaborSTFT(stft_length, stft_shift)
        self.direction_encoder = SphericalHarmonicEncoder(sh_order)
        self.up_conv = nn.Sequential(
            nn.Conv2d(2 * n_channels, emb_dim, kernel_size=3, padding=1),
            nn.GroupNorm(1, emb_dim, eps=eps),
        )
        self.spin = SPINFeature(n_channels)
        bands, weights = _build_band_specs(stft_length, sample_rate, n_bands)
        self.doa_bandsplit_embedding = BandSplitEnc(
            bands, weights, feature_dim=self.spin.output_channels,
            clue_dim=self.direction_encoder.output_dim, emb_dim=emb_dim, target_dim=emb_dim,
        )
        self.deepasa = DeepASA(emb_dim, n_layers, hidden_dim, n_head, emb_ks, emb_hs, dropout, eps)
        self.ane_conv = nn.Conv2d(emb_dim, 2, kernel_size=3, padding=1)
        self.rev_conv = nn.Conv2d(emb_dim, 2, kernel_size=3, padding=1)

    @property
    def window(self) -> Tensor:
        """向音频配置预检提供 iSTFT 使用的 Hann 窗。"""
        return self.stft.window

    def encode_direction(self, target_dirs: Tensor) -> Tensor:
        """将项目方位角转换到官方坐标并输出单位范数的球谐条件。"""
        azimuth, elevation = target_dirs.float().unbind(-1)
        # 方位轴转换为 90°-a，再加上官方球谐编码的 180° 平移。
        angles = torch.stack(((270.0 - azimuth).remainder(360.0), elevation), dim=-1)
        return F.normalize(self.direction_encoder(angles), dim=-1)

    def forward(
        self,
        noisy_td: Tensor,
        target_dirs: Tensor,
        return_components: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """生成 mic0 直达声与反射声，按需返回两个分量。"""
        if noisy_td.ndim != 3 or noisy_td.shape[1] != self.n_channels or min(noisy_td.shape) == 0:
            raise ValueError("noisy_td 必须为非空的 [B,6,T] 波形")
        if not torch.is_floating_point(noisy_td):
            raise ValueError("noisy_td 必须为实数浮点波形")
        if target_dirs.shape != (noisy_td.shape[0], 2):
            raise ValueError("target_dirs 必须为与波形同 batch 的 [B,2] 方向角")
        azimuth, elevation = target_dirs.unbind(-1)
        valid = (0 <= azimuth) & (azimuth < 360) & (elevation.abs() <= 90)
        if not valid.all():
            raise ValueError("target_dirs 方位角须在 [0,360)，俯仰角须在 [-90,90]")
        spectra = self.stft(noisy_td)
        # 对每一帧，使用 mic0 在频率维的平均幅度归一化全部通道。
        level = spectra[:, :1].abs().mean(dim=2, keepdim=True) + 1e-8
        spectra = spectra / level
        features = torch.view_as_real(spectra.permute(0, 3, 2, 1)).flatten(-2)
        features = self.up_conv(features.permute(0, 3, 1, 2).contiguous())
        clue = self.encode_direction(target_dirs.to(device=noisy_td.device))
        condition = self.doa_bandsplit_embedding(self.spin(spectra), clue)
        features = self.deepasa(features * condition)

        # BF16 卷积输出升至 FP32，再转为复数频谱并恢复参考麦尺度。
        real_pairs = torch.stack((self.ane_conv(features), self.rev_conv(features)), dim=1)
        estimates = torch.view_as_complex(real_pairs.permute(0, 1, 4, 3, 2).float().contiguous())
        direct, reflection = self.stft.inverse(estimates * level, noisy_td.shape[-1]).unbind(1)
        return (direct, reflection) if return_components else direct + reflection


class SoundCompassComplexityProfiler:
    """使用真实 CUDA 后端统计 SoundCompass 整体 MACs 和参数量。

    参数:
        model: 待统计的 SoundCompass 实例，统计时使用独立副本。
        n_samples: 输入采样点数，默认对应 16 kHz 下的一秒音频。
        batch_size: 报告对应的批大小，MACs 随其线性缩放。
        device: 统计设备，缺省沿用模型 CUDA 设备或使用 cuda:0。

    统计边界:
        包含 Gabor 窗参数预测网络、子带条件、DeepASA 和两个解码头；
        不计 FFT/iSTFT、高斯窗逐点生成、SPIN、球谐编码及复频谱恢复。
        FlashAttention 补计 QK/AV 乘加；Mamba-2 按真实序列长度和
        chunk_size 估算稠密 SSD 分块计算，不计内核填充及因果剪枝细节。
    """

    class _WaveformWrapper(nn.Module):
        """固定合法目标方向，将双输入模型适配为单波形输入。"""

        def __init__(self, model):
            """保存模型和不参与训练的方向条件。"""
            super().__init__()
            self.model = model
            self.register_buffer("target_dirs", torch.zeros(1, 2))

        def forward(self, waveform):
            """执行包含直达声与反射声两路解码的完整前向。"""
            return self.model(waveform, self.target_dirs.expand(waveform.shape[0], -1))

    def __init__(self, model, n_samples=16000, batch_size=1, device=None):
        """校验统计规模，保持原模型的参数、设备、模式和梯度不变。"""
        if not isinstance(model, SoundCompass):
            raise TypeError("model 必须是 SoundCompass 实例")
        for name, value in (("n_samples", n_samples), ("batch_size", batch_size)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} 必须为正整数")
        model_device = next(model.parameters()).device
        self.device = torch.device(device) if device is not None else (
            model_device if model_device.type == "cuda" else torch.device("cuda:0")
        )
        if self.device.type != "cuda":
            raise ValueError("SoundCompass 整体统计需要官方 CUDA 后端")
        self.model, self.n_samples, self.batch_size = model, n_samples, batch_size

    @staticmethod
    def _norm_macs_hook(module, inputs, output):
        """沿用原生仿射归一化计数，并补充 AdaNorm 的逐点门控。"""
        del output
        factor = 4 if isinstance(module, AdaNorm) else 2
        module.__flops__ += factor * inputs[0].numel()

    @staticmethod
    def _mamba_macs_hook(module, inputs, output):
        """完整替代融合 Mamba 计数，避免遗漏或重复其内部卷积和投影。"""
        del output
        batch, length, _ = inputs[0].shape
        tokens = batch * length
        linear = tokens * (
            module.in_proj.in_features * module.in_proj.out_features
            + module.out_proj.in_features * module.out_proj.out_features
        )
        for projection in (module.in_proj, module.out_proj):
            if projection.bias is not None:
                linear += tokens * projection.out_features
        convolution = tokens * module.conv1d.out_channels * (
            module.d_conv + int(module.conv1d.bias is not None)
        )
        full_chunks, remainder = divmod(length, module.chunk_size)
        chunks = full_chunks + int(remainder > 0)
        squared_lengths = full_chunks * module.chunk_size ** 2 + remainder ** 2
        # SSD 的 CB/局部扫描矩阵、块状态写入和读出、跨块递推。
        scan = batch * (
            (module.ngroups * module.d_state + module.d_inner) * squared_lengths
            + 2 * length * module.d_inner * module.d_state
            + chunks * module.d_inner * module.d_state
        )
        # dt 缩放、D 跳连和带门控的 RMSNorm，卷积 SiLU 按逐点激活计。
        elementwise = 6 * tokens * module.d_inner + tokens * module.conv1d.out_channels
        module.__flops__ += int(linear + convolution + scan + elementwise)

    def profile(self):
        """在 CUDA 副本上统计整体网络，返回未经单位换算的总计。"""
        try:
            from ptflops import get_model_complexity_info
        except ImportError as error:
            raise ImportError("复杂度统计需要安装 ptflops") from error

        with torch.cuda.device(self.device):
            validate_official_dependencies()
            device_index = torch.cuda.current_device()
            model = copy.deepcopy(self.model).to(self.device).float().eval()
            wrapper = self._WaveformWrapper(model).to(self.device)
            extra_macs = [0]
            handles = []

            def count_functional(module, inputs, output):
                """补充融合注意力及网络内未封装成层的条件门控乘加。"""
                if isinstance(module, Attention):
                    batch, length, _ = inputs[0].shape
                    extra_macs[0] += 2 * batch * module.heads * length ** 2 * module.head_dim
                elif isinstance(module, BandSplitEnc):
                    batch, _, times, _ = inputs[0].shape
                    bins = sum(end - start for start, end in module.bandsplits)
                    extra_macs[0] += batch * module.target_dim * times * bins
                elif isinstance(module, (GatedConv, RefinedFiLM)):
                    extra_macs[0] += output.numel()
                elif isinstance(module, DeepASA):
                    extra_macs[0] += inputs[0].numel()

            def create_input(input_res):
                """使用有限的零波形，保持统计前向和原始随机流独立。"""
                return torch.zeros((1, *input_res), device=self.device)

            hooks = {
                AdaNorm: self._norm_macs_hook,
                LayerNormalization4D: self._norm_macs_hook,
                _RMSNorm: self._norm_macs_hook,
                _BlockCompatibleMamba2Simple: self._mamba_macs_hook,
            }
            try:
                for module in model.modules():
                    if isinstance(module, (Attention, BandSplitEnc, GatedConv, RefinedFiLM, DeepASA)):
                        handles.append(module.register_forward_hook(count_functional))
                with torch.no_grad(), torch.random.fork_rng(devices=[device_index]), torch.autocast(
                    device_type="cuda", dtype=torch.bfloat16,
                ):
                    macs, _ = get_model_complexity_info(
                        wrapper, (model.n_channels, self.n_samples),
                        input_constructor=create_input, custom_modules_hooks=hooks,
                        as_strings=False, print_per_layer_stat=False, verbose=False,
                        backend="pytorch", backend_specific_config={"count_functional": False},
                    )
                if macs is None or not math.isfinite(macs) or macs <= 0:
                    raise RuntimeError("ptflops 未返回有效的 SoundCompass 整体 MACs")
                return {
                    "total_macs": int(round((macs + extra_macs[0]) * self.batch_size)),
                    "total_params": sum(parameter.numel() for parameter in self.model.parameters()),
                }
            finally:
                for handle in handles:
                    handle.remove()

    def print_report(self):
        """仅打印整体 MACs/参数量表，不展开前端或主干分项。"""
        stats = self.profile()
        print("Total Complexity (ptflops + fused-op estimates) · SoundCompass")
        print(f"Input: [{self.batch_size}, {self.model.n_channels}, {self.n_samples}] "
              f"| duration={self.n_samples / self.model.sample_rate:.3f} s | device={self.device}")
        print(f"{'Module':24s} | {'MACs (G)':>10s} | {'Params (M)':>10s}")
        print(f"{'-' * 24}-+-{'-' * 10}-+-{'-' * 10}")
        print(f"{'Total':24s} | {stats['total_macs'] / 1e9:10.3f} | "
              f"{stats['total_params'] / 1e6:10.3f}\n")
        return stats


if __name__ == "__main__":
    args = {
        "seed": 10,  # 复杂度自检的随机种子。
        "device": "cuda:0",  # 官方 Mamba/FlashAttention 所需的 CUDA 设备。
        "n_samples": 16000,  # 输入音频采样点数，默认对应一秒语音。
        "batch_size": 1,  # 报告对应的输入批大小。
        "network_config": {},  # 覆盖 SoundCompass 主类的默认网络参数。
    }
    torch.manual_seed(args["seed"])
    model = SoundCompass(**args["network_config"]).to(args["device"]).eval()
    SoundCompassComplexityProfiler(
        model, n_samples=args["n_samples"], batch_size=args["batch_size"], device=args["device"],
    ).print_report()
