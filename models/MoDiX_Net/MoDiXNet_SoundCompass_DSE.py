"""SoundCompass-DSE：基于官方 DeepASA 的单目标语音增强模型。

本脚本保留 SoundCompass 的 SPIN 相位外积、球谐 DOA 条件、Musical
BandSplit 和 DeepASA/DeFTAN 主干，仅实现 DSE 任务。为兼容当前项目，
输入固定为六麦克风，STFT 使用现有的平方根 Hann 窗，解码头直接映射
mic0 目标的复频谱实部/虚部，再通过 iSTFT 输出单通道时域波形。
官方的 GaborSTFT、频率归一化、anechoic/reverb 多通道双输出头和
迭代细化不在本实现中使用。

DeepASA 相关模块依据 SoundCompass GPL-2.0 开源实现整理。若当前环境
没有 mamba_ssm 或 flash_attn，脚本会自动使用 PyTorch 回退实现，并在
导入时给出提示。
"""

import copy
import io
import math
import warnings
from contextlib import redirect_stdout
from functools import partial
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from librosa import hz_to_midi, midi_to_hz
from torch import Tensor
from torch.nn import Parameter, init

# 官方 CUDA 扩展是可选的；缺失时由下方的 Attention/BiMamba 提供回退。
try:
    from flash_attn import flash_attn_func as _flash_attn_func

    _FLASH_ATTN_AVAILABLE = True
except Exception:
    _flash_attn_func = None
    _FLASH_ATTN_AVAILABLE = False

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
except Exception:
    _mamba_init_weights = None
    _MambaBlock = None
    _Mamba2Simple = None
    _mamba_ssd_combined = None
    _RMSNorm = None
    _MAMBA_FUSED_PATH_AVAILABLE = False
    _MAMBA_AVAILABLE = False


if not (_FLASH_ATTN_AVAILABLE and _MAMBA_AVAILABLE):
    warnings.warn(
        "SoundCompass-DSE: 未检测到完整官方 flash_attn/mamba_ssm，"
        "将使用 PyTorch Attention/双向 GRU 回退实现。",
        RuntimeWarning,
        stacklevel=2,
    )


if _MAMBA_AVAILABLE:

    class _BlockCompatibleMamba2Simple(_Mamba2Simple):
        """Bridge the upstream Block and Mamba2Simple forward interfaces."""

        def __init__(self, *args, **kwargs):
            kwargs.setdefault("use_mem_eff_path", _MAMBA_FUSED_PATH_AVAILABLE)
            super().__init__(*args, **kwargs)

        def forward(
            self,
            input_tensor: Tensor,
            inference_params=None,
            **kwargs,
        ) -> Tensor:
            if inference_params is not None:
                raise ValueError("SoundCompass-DSE 不支持 Mamba 缓存推理")
            return super().forward(input_tensor, **kwargs)

else:
    _BlockCompatibleMamba2Simple = None


def _validate_target_dirs(
    target_dirs: Tensor,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """校验 [B] 或 [B, 2] 的方位角/俯仰角并对齐设备。"""
    if not isinstance(target_dirs, Tensor):
        raise TypeError("target_dirs 必须是 torch.Tensor")
    if target_dirs.ndim == 1:
        if target_dirs.shape[0] != batch_size:
            raise ValueError("target_dirs 的 batch 维与输入不一致")
        target_dirs = torch.stack((target_dirs, torch.zeros_like(target_dirs)), dim=1)
    elif target_dirs.ndim == 2 and target_dirs.shape[1] == 2:
        if target_dirs.shape[0] != batch_size:
            raise ValueError("target_dirs 的 batch 维与输入不一致")
    else:
        raise ValueError("target_dirs 必须为 [B] 或 [B, 2]")

    target_dirs = target_dirs.to(device=device, dtype=dtype)
    if not torch.isfinite(target_dirs).all():
        raise ValueError("target_dirs 不能包含 NaN 或 Inf")
    if torch.any((target_dirs[:, 1] < -90.0) | (target_dirs[:, 1] > 90.0)):
        raise ValueError("俯仰角必须位于 [-90, 90] 度")
    target_dirs = target_dirs.clone()
    target_dirs[:, 0] = torch.remainder(target_dirs[:, 0], 360.0)
    return target_dirs


class SphericalHarmonicEncoder(nn.Module):
    """将目标方向编码为实部/虚部球谐特征。"""

    def __init__(self, spherical_order: int = 5):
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
        super().__init__()
        if n_mics != 6:
            raise ValueError("SoundCompass-DSE 当前固定支持 6 个麦克风")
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


class SoundCompassFrontend(nn.Module):
    """SoundCompass 主特征、SPIN 与 DOA 子带融合前端。"""

    def __init__(
        self,
        n_mics: int = 6,
        stft_length: int = 512,
        sample_rate: int = 16000,
        emb_dim: int = 64,
        sh_order: int = 5,
        n_bands: int = 31,
        eps: float = 1.0e-5,
    ):
        super().__init__()
        if n_mics != 6:
            raise ValueError("SoundCompassFrontend 当前固定支持 6 个麦克风")
        self.n_mics = n_mics
        self.emb_dim = emb_dim
        self.spin = SPINFeature(n_mics)
        self.up_conv = nn.Sequential(
            nn.Conv2d(2 * n_mics, emb_dim, kernel_size=(3, 3), padding=(1, 1)),
            nn.GroupNorm(1, emb_dim, eps=eps),
        )
        bandsplits, freq_weights = _build_band_specs(
            stft_length,
            sample_rate,
            n_bands,
        )
        self.band_split = BandSplitEnc(
            bandsplits=bandsplits,
            freq_weights=freq_weights,
            feature_dim=(2 * n_mics) ** 2,
            clue_dim=2 * (sh_order + 1) ** 2,
            emb_dim=emb_dim,
            target_dim=emb_dim,
        )

    def forward(
        self,
        noisy_stft: Tensor,
        doa_clue: Tensor,
        return_intermediates: bool = False,
    ) -> Tensor | dict[str, Tensor]:
        """完成主特征与 SPIN-DOA 子带特征的乘性融合。"""
        main_input = torch.cat((noisy_stft.real, noisy_stft.imag), dim=1)
        main_input = main_input.permute(0, 1, 3, 2).contiguous()
        main_feature = self.up_conv(main_input)
        spin_feature = self.spin(noisy_stft)
        doa_fusion_feature = self.band_split(spin_feature, doa_clue)
        fused_feature = main_feature * doa_fusion_feature
        if return_intermediates:
            return {
                "main_feature": main_feature,
                "spin_feature": spin_feature,
                "doa_fusion_feature": doa_fusion_feature,
                "fused_feature": fused_feature,
            }
        return fused_feature


class Attention(nn.Module):
    """官方 Attention；优先 FlashAttention，缺失时使用 PyTorch SDPA。"""

    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        inner_dim = dim * heads
        self.heads = heads
        self.head_dim = dim
        self.scale = self.head_dim**-0.5
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)
        self.dropout = dropout
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        """输入 [B,L,C]，输出同形状注意力特征。"""
        batch, length, _ = x.shape
        q = self.to_q(x).reshape(batch, length, self.heads, self.head_dim)
        k = self.to_k(x).reshape(batch, length, self.heads, self.head_dim)
        v = self.to_v(x).reshape(batch, length, self.heads, self.head_dim)
        if _FLASH_ATTN_AVAILABLE and x.is_cuda:
            try:
                q_bf16 = q.to(torch.bfloat16)
                k_bf16 = k.to(torch.bfloat16)
                v_bf16 = v.to(torch.bfloat16)
                output = _flash_attn_func(
                    q_bf16,
                    k_bf16,
                    v_bf16,
                    dropout_p=self.dropout if self.training else 0.0,
                ).to(x.dtype)
            except Exception:
                output = self._sdpa(q, k, v)
        else:
            output = self._sdpa(q, k, v)
        output = output.reshape(batch, length, self.heads * self.head_dim)
        return self.to_out(output)

    def _sdpa(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        """使用 PyTorch scaled dot-product attention 完成回退计算。"""
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)
        output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            scale=self.scale,
        )
        return output.permute(0, 2, 1, 3)


class BiMamba(nn.Module):
    """官方双向 Mamba；缺少扩展时回退为双向 GRU。"""

    def __init__(self, in_channels: int, n_layer: int = 1, bidirectional: bool = True):
        super().__init__()
        self.using_official_mamba = _MAMBA_AVAILABLE
        self.bidirectional = bidirectional
        if self.using_official_mamba:
            self.forward_blocks = nn.ModuleList(
                [
                    _MambaBlock(
                        in_channels,
                        mixer_cls=partial(
                            _BlockCompatibleMamba2Simple,
                            layer_idx=index,
                            d_state=16,
                            d_conv=4,
                            expand=4,
                            headdim=16,
                        ),
                        norm_cls=partial(_RMSNorm, eps=1.0e-5),
                        mlp_cls=nn.Identity,
                        fused_add_norm=False,
                    )
                    for index in range(n_layer)
                ]
            )
            if bidirectional:
                self.backward_blocks = nn.ModuleList(
                    [
                        _MambaBlock(
                            in_channels,
                            mixer_cls=partial(
                                _BlockCompatibleMamba2Simple,
                                layer_idx=index,
                                d_state=16,
                                d_conv=4,
                                expand=4,
                                headdim=16,
                            ),
                            norm_cls=partial(_RMSNorm, eps=1.0e-5),
                            mlp_cls=nn.Identity,
                            fused_add_norm=False,
                        )
                        for index in range(n_layer)
                    ]
                )
            if _mamba_init_weights is not None:
                self.apply(partial(_mamba_init_weights, n_layer=n_layer))
        else:
            self.forward_gru = nn.GRU(
                in_channels,
                in_channels,
                num_layers=n_layer,
                batch_first=True,
                bidirectional=False,
            )
            if bidirectional:
                self.backward_gru = nn.GRU(
                    in_channels,
                    in_channels,
                    num_layers=n_layer,
                    batch_first=True,
                    bidirectional=False,
                )
        self.FC = nn.Linear(2 * in_channels, 2 * in_channels)

    def forward(self, input_tensor: Tensor) -> Tensor:
        """输入 [B,L,C]，输出 [B,L,2C]。"""
        if self.using_official_mamba:
            for_residual = None
            forward_feature = input_tensor.clone()
            for block in self.forward_blocks:
                forward_feature, for_residual = block(forward_feature, for_residual)
            residual = (
                forward_feature + for_residual
                if for_residual is not None
                else forward_feature
            )
            if self.bidirectional:
                back_residual = None
                backward_feature = torch.flip(input_tensor, [1])
                for block in self.backward_blocks:
                    backward_feature, back_residual = block(
                        backward_feature,
                        back_residual,
                    )
                back_residual = (
                    backward_feature + back_residual
                    if back_residual is not None
                    else backward_feature
                )
                residual = torch.cat((residual, torch.flip(back_residual, [1])), dim=-1)
            else:
                residual = torch.cat((residual, residual), dim=-1)
            return self.FC(residual)

        forward_feature, _ = self.forward_gru(input_tensor)
        if self.bidirectional:
            backward_feature, _ = self.backward_gru(torch.flip(input_tensor, [1]))
            backward_feature = torch.flip(backward_feature, [1])
            residual = torch.cat((forward_feature, backward_feature), dim=-1)
        else:
            residual = torch.cat((forward_feature, forward_feature), dim=-1)
        return self.FC(residual)


class MambaFFN(nn.Module):
    """DeepASA 时间模块使用的 Mamba 前馈网络。"""

    def __init__(self, dim: int, hidden_dim: int, dropout: float):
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
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.module = module

    def forward(self, x: Tensor) -> Tensor:
        """执行归一化后的子模块计算。"""
        return self.module(self.norm(x))


class LayerNormalization4D(nn.Module):
    """沿通道维执行 DeepASA 四维层归一化。"""

    def __init__(self, input_dimension: int, eps: float = 1.0e-5):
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


class SoundCompassDSEComplexityProfiler:
    """解析统计 SoundCompass-DSE 的推理 MACs 和参数量。

    MAC 口径包括卷积/线性层、Attention 的 QK/AV 矩阵乘法、Mamba2
    状态扫描，以及 SPIN、FiLM 和主特征门控中的逐点乘法。归一化、
    激活、softmax、STFT/iSTFT 和实/虚部复数组装不计入 MACs。
    """

    def __init__(self, model: "MoDiXNet", n_samples: int = 16000, batch_size: int = 1):
        if not isinstance(model, MoDiXNet):
            raise TypeError("model 必须是 MoDiXNet 实例")
        if n_samples <= 0 or batch_size <= 0:
            raise ValueError("n_samples 和 batch_size 必须为正数")
        self.model = model
        self.batch_size = batch_size
        self.n_freq = model.stft_length // 2 + 1
        self.n_times = n_samples // model.stft_shift + 1
        self.n_samples = n_samples

    @staticmethod
    def _trainable_params(module: nn.Module) -> int:
        """返回模块的唯一可训练参数量。"""
        return sum(
            parameter.numel()
            for parameter in module.parameters()
            if parameter.requires_grad
        )

    @staticmethod
    def _linear_macs(layer: nn.Linear, n_vectors: int) -> int:
        """统计 n_vectors 个向量通过线性层的乘加和偏置操作。"""
        per_vector = layer.in_features * layer.out_features
        if layer.bias is not None:
            per_vector += layer.out_features
        return int(n_vectors * per_vector)

    @staticmethod
    def _conv1d_macs(layer: nn.Conv1d, batch: int, length: int) -> int:
        """统计一维卷积；输出长度根据模块参数解析计算。"""
        kernel = layer.kernel_size[0]
        stride = layer.stride[0]
        padding = layer.padding[0]
        dilation = layer.dilation[0]
        output_length = (
            length + 2 * padding - dilation * (kernel - 1) - 1
        ) // stride + 1
        per_output = (layer.in_channels // layer.groups) * kernel
        if layer.bias is not None:
            per_output += 1
        return int(batch * output_length * layer.out_channels * per_output)

    @staticmethod
    def _causal_conv1d_macs(
        layer: nn.Conv1d,
        batch: int,
        length: int,
    ) -> int:
        """统计只产生 length 个有效输出的因果 depthwise Conv1d。"""
        per_output = (layer.in_channels // layer.groups) * layer.kernel_size[0]
        if layer.bias is not None:
            per_output += 1
        return int(batch * length * layer.out_channels * per_output)

    @staticmethod
    def _conv2d_macs(
        layer: nn.Conv2d,
        batch: int,
        height: int,
        width: int,
    ) -> int:
        """统计二维卷积；输出空间尺寸根据模块参数解析计算。"""
        out_height = (
            height
            + 2 * layer.padding[0]
            - layer.dilation[0] * (layer.kernel_size[0] - 1)
            - 1
        ) // layer.stride[0] + 1
        out_width = (
            width
            + 2 * layer.padding[1]
            - layer.dilation[1] * (layer.kernel_size[1] - 1)
            - 1
        ) // layer.stride[1] + 1
        kernel_area = layer.kernel_size[0] * layer.kernel_size[1]
        per_output = (layer.in_channels // layer.groups) * kernel_area
        if layer.bias is not None:
            per_output += 1
        return int(batch * out_height * out_width * layer.out_channels * per_output)

    @classmethod
    def _attention_macs(
        cls,
        attention: Attention,
        batch: int,
        length: int,
    ) -> int:
        """统计 Q/K/V/输出投影和 QK、AV 两次批量矩阵乘法。"""
        n_vectors = batch * length
        projection_macs = (
            cls._linear_macs(attention.to_q, n_vectors)
            + cls._linear_macs(attention.to_k, n_vectors)
            + cls._linear_macs(attention.to_v, n_vectors)
        )
        output_layer = attention.to_out[0]
        projection_macs += cls._linear_macs(output_layer, n_vectors)
        matrix_macs = 2 * batch * attention.heads * length * length * attention.head_dim
        return int(projection_macs + matrix_macs)

    @classmethod
    def _mamba2_mixer_macs(
        cls,
        mixer: nn.Module,
        batch: int,
        length: int,
    ) -> int:
        """统计 Mamba2Simple 的投影、因果卷积和线性状态扫描。

        每个 token/head 的选择性状态扫描包含状态衰减、输入注入和输出
        收缩，共约 3 * headdim * d_state 次乘加；D skip 和输出门控各再计
        一次逐点乘法。
        """
        n_vectors = batch * length
        projection_macs = cls._linear_macs(mixer.in_proj, n_vectors)
        projection_macs += cls._linear_macs(mixer.out_proj, n_vectors)
        convolution_macs = cls._causal_conv1d_macs(
            mixer.conv1d,
            batch,
            length,
        )
        scan_macs = batch * length * mixer.d_inner * (3 * mixer.d_state + 2)
        return int(projection_macs + convolution_macs + scan_macs)

    @staticmethod
    def _gru_macs(gru: nn.GRU, batch: int, length: int) -> int:
        """统计 PyTorch GRU 回退路径的矩阵乘法和门控逐点操作。"""
        total = 0
        input_size = gru.input_size
        hidden_size = gru.hidden_size
        for _ in range(gru.num_layers):
            per_token = 3 * hidden_size * (input_size + hidden_size)
            if gru.bias:
                per_token += 6 * hidden_size
            per_token += 7 * hidden_size
            total += batch * length * per_token
            input_size = hidden_size
        return int(total)

    @classmethod
    def _bimamba_macs(
        cls,
        module: BiMamba,
        batch: int,
        length: int,
    ) -> int:
        """统计双向 Mamba 或双向 GRU 回退，以及末端融合线性层。"""
        total = 0
        if module.using_official_mamba:
            for block in module.forward_blocks:
                total += cls._mamba2_mixer_macs(block.mixer, batch, length)
            if module.bidirectional:
                for block in module.backward_blocks:
                    total += cls._mamba2_mixer_macs(block.mixer, batch, length)
        else:
            total += cls._gru_macs(module.forward_gru, batch, length)
            if module.bidirectional:
                total += cls._gru_macs(module.backward_gru, batch, length)
        total += cls._linear_macs(module.FC, batch * length)
        return int(total)

    @classmethod
    def _profile_deepasa(
        cls,
        module: DeepASA,
        batch: int,
        n_times: int,
        n_freq: int,
    ) -> tuple[dict[str, int], int, int]:
        """逐个 DeFTANblock 解析统计，并返回最终时频尺寸。"""
        gated_conv_macs = 0
        attention_macs = 0
        frequency_ffn_macs = 0
        mamba_ffn_macs = 0
        pointwise_macs = 0
        current_times, current_freq = n_times, n_freq
        for block in module.blocks:
            current_times = max(
                math.ceil((current_times - block.emb_ks) / block.emb_hs) * block.emb_hs
                + block.emb_ks,
                current_times,
            )
            current_freq = max(
                math.ceil((current_freq - block.emb_ks) / block.emb_hs) * block.emb_hs
                + block.emb_ks,
                current_freq,
            )
            n_points = batch * current_times * current_freq

            gated_conv_macs += cls._conv1d_macs(
                block.intra_inv.conv_feature,
                batch * current_times,
                current_freq,
            )
            gated_conv_macs += cls._conv1d_macs(
                block.intra_inv.conv_gate,
                batch * current_times,
                current_freq,
            )
            gated_conv_macs += cls._conv1d_macs(
                block.inter_inv.conv_feature,
                batch * current_freq,
                current_times,
            )
            gated_conv_macs += cls._conv1d_macs(
                block.inter_inv.conv_gate,
                batch * current_freq,
                current_times,
            )
            pointwise_macs += 2 * n_points * block.intra_inv.conv_feature.out_channels

            attention_macs += cls._attention_macs(
                block.intra_att.module,
                batch * current_times,
                current_freq,
            )
            attention_macs += cls._attention_macs(
                block.inter_att.module,
                batch * current_freq,
                current_times,
            )

            frequency_ffn = block.intra_ffw.module
            frequency_ffn_macs += sum(
                cls._linear_macs(layer, n_points)
                for layer in frequency_ffn.net
                if isinstance(layer, nn.Linear)
            )

            mamba_ffn = block.inter_ffw.module
            mamba_ffn_macs += cls._bimamba_macs(
                mamba_ffn.net[0],
                batch * current_freq,
                current_times,
            )
            mamba_ffn_macs += sum(
                cls._linear_macs(layer, n_points)
                for layer in mamba_ffn.net[1:]
                if isinstance(layer, nn.Linear)
            )

        breakdown = {
            "deepasa_gated_conv_macs": int(gated_conv_macs),
            "deepasa_attention_macs": int(attention_macs),
            "deepasa_frequency_ffn_macs": int(frequency_ffn_macs),
            "deepasa_mamba_ffn_macs": int(mamba_ffn_macs),
            "deepasa_pointwise_macs": int(pointwise_macs),
        }
        breakdown["deepasa_macs"] = sum(breakdown.values())
        return breakdown, current_times, current_freq

    @classmethod
    def _band_split_macs(
        cls,
        module: BandSplitEnc,
        batch: int,
        n_times: int,
    ) -> int:
        """解析统计重叠子带编码、DOA FiLM 和加权合并。"""
        total = 0
        for index, (start, end) in enumerate(module.bandsplits):
            width = end - start
            n_vectors = batch * n_times * width
            feature_layer = module.feature_encoder[index][0]
            gamma_layer = module.clue_encoder[index].gamma[0]
            beta_layer = module.clue_encoder[index].beta[0]
            target_layer = module.target_decoder[index][0]
            total += cls._linear_macs(feature_layer, n_vectors)
            total += cls._linear_macs(gamma_layer, batch)
            total += cls._linear_macs(beta_layer, batch)
            total += n_vectors * feature_layer.out_features
            total += cls._linear_macs(target_layer, n_vectors)
            total += n_vectors * target_layer.out_features
        return int(total)

    def profile(self) -> dict[str, int | float]:
        """统计前端、DeepASA 主干、复频谱映射头和总复杂度。"""
        model = self.model
        frontend = model.frontend
        main_macs = self._conv2d_macs(
            frontend.up_conv[0],
            self.batch_size,
            self.n_times,
            self.n_freq,
        )
        main_params = self._trainable_params(frontend.up_conv)
        spin_macs = (
            self.batch_size * self.n_times * self.n_freq * frontend.spin.output_channels
        )
        band_macs = self._band_split_macs(
            frontend.band_split,
            self.batch_size,
            self.n_times,
        )
        band_params = self._trainable_params(frontend.band_split)
        main_fusion_macs = self.batch_size * self.n_times * self.n_freq * model.emb_dim
        deepasa_stats, output_times, output_freq = self._profile_deepasa(
            model.deepasa,
            self.batch_size,
            self.n_times,
            self.n_freq,
        )
        deepasa_macs = deepasa_stats["deepasa_macs"]
        deepasa_params = self._trainable_params(model.deepasa)
        spectral_head_macs = self._conv2d_macs(
            model.spectral_head,
            self.batch_size,
            output_times,
            output_freq,
        )
        spectral_head_params = self._trainable_params(model.spectral_head)
        frontend_macs = main_macs + spin_macs + band_macs + main_fusion_macs
        frontend_params = main_params + band_params
        backbone_macs = deepasa_macs + spectral_head_macs
        backbone_params = deepasa_params + spectral_head_params
        total_macs = frontend_macs + backbone_macs
        total_params = frontend_params + backbone_params
        unique_params = sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )
        if total_params != unique_params:
            raise RuntimeError(
                "分模块参数量之和与模型唯一可训练参数量不一致，请检查参数共享"
            )
        frontend_macs_ratio = frontend_macs / total_macs if total_macs else 0.0
        frontend_params_ratio = frontend_params / total_params if total_params else 0.0
        return {
            "profile_batch_size": self.batch_size,
            "profile_n_samples": self.n_samples,
            "profile_n_times": self.n_times,
            "profile_n_freq": self.n_freq,
            "main_up_conv_macs": main_macs,
            "spin_outer_product_macs": spin_macs,
            "band_split_macs": band_macs,
            "main_fusion_macs": main_fusion_macs,
            "frontend_macs": frontend_macs,
            "deepasa_macs": deepasa_macs,
            **deepasa_stats,
            "spectral_head_macs": spectral_head_macs,
            "backbone_macs": backbone_macs,
            "total_macs": total_macs,
            "main_up_conv_params": main_params,
            "band_split_params": band_params,
            "frontend_params": frontend_params,
            "deepasa_params": deepasa_params,
            "spectral_head_params": spectral_head_params,
            "backbone_params": backbone_params,
            "total_params": total_params,
            "main_up_conv_macs_ratio": (
                main_macs / frontend_macs if frontend_macs else 0.0
            ),
            "spin_outer_product_macs_ratio": (
                spin_macs / frontend_macs if frontend_macs else 0.0
            ),
            "band_split_macs_ratio": (
                band_macs / frontend_macs if frontend_macs else 0.0
            ),
            "main_fusion_macs_ratio": (
                main_fusion_macs / frontend_macs if frontend_macs else 0.0
            ),
            "frontend_macs_ratio": frontend_macs_ratio,
            "frontend_params_ratio": frontend_params_ratio,
        }

    def _external_profile_model(self) -> tuple[nn.Module, bool]:
        """为需要实际前向的统计工具选择可执行 Mamba2 的设备。"""
        parameter = next(self.model.parameters())
        if parameter.device.type == "cuda" or not _MAMBA_AVAILABLE:
            return self.model, False
        if torch.cuda.is_available():
            return copy.deepcopy(self.model).to(torch.device("cuda")), True
        return self.model, False

    def _profile_inputs(self, model: nn.Module) -> tuple[Tensor, Tensor]:
        """生成供 ptflops 和 torchinfo 共用的模型输入。"""
        parameter = next(model.parameters())
        noisy = torch.zeros(
            self.batch_size,
            self.model.n_channels,
            self.n_samples,
            device=parameter.device,
            dtype=parameter.dtype,
        )
        target_dirs = torch.zeros(
            self.batch_size,
            2,
            device=parameter.device,
            dtype=parameter.dtype,
        )
        return noisy, target_dirs

    def _profile_ptflops(
        self,
        model: nn.Module,
        noisy: Tensor,
        target_dirs: Tensor,
    ) -> tuple[int | None, int | None, str | None]:
        """返回 ptflops 原生 PyTorch backend 的 MACs 和参数量。"""
        try:
            from ptflops import get_model_complexity_info

            sink = io.StringIO()
            with redirect_stdout(sink):
                macs, params = get_model_complexity_info(
                    model,
                    (self.model.n_channels, self.n_samples),
                    input_constructor=lambda _: {
                        "noisy_td": noisy,
                        "target_dirs": target_dirs,
                    },
                    print_per_layer_stat=False,
                    as_strings=False,
                    ost=sink,
                    verbose=False,
                )
            if macs is None or params is None:
                raise RuntimeError("ptflops 未返回统计结果")
            return int(macs), int(params), None
        except Exception as error:
            return None, None, str(error)

    @staticmethod
    def _profile_torchinfo(
        model: nn.Module,
        noisy: Tensor,
        target_dirs: Tensor,
    ) -> tuple[int | None, int | None, str | None]:
        """返回 torchinfo 的 Mult-Adds（作为 MACs）和可训练参数量。"""
        try:
            from torchinfo import summary

            result = summary(
                model,
                input_data=(noisy, target_dirs),
                col_names=("num_params", "mult_adds"),
                device=noisy.device,
                mode="eval",
                verbose=0,
            )
            return int(result.total_mult_adds), int(result.trainable_params), None
        except Exception as error:
            return None, None, str(error)

    @staticmethod
    def _format_complexity(value: int | None, scale: float) -> str:
        return "N/A" if value is None else f"{value / scale:.3f}"

    def print_report(self) -> dict[str, int | float | None]:
        """并列打印 ptflops、torchinfo 和解析式总复杂度。"""
        stats: dict[str, int | float | None] = self.profile()
        tool_model, owns_tool_model = self._external_profile_model()
        was_training = tool_model.training
        tool_model.eval()
        noisy, target_dirs = self._profile_inputs(tool_model)
        try:
            pt_macs, pt_params, pt_error = self._profile_ptflops(
                tool_model,
                noisy,
                target_dirs,
            )
            ti_macs, ti_params, ti_error = self._profile_torchinfo(
                tool_model,
                noisy,
                target_dirs,
            )
        finally:
            tool_model.train(was_training)
            if owns_tool_model:
                del tool_model

        stats.update(
            {
                "ptflops_macs": pt_macs,
                "ptflops_params": pt_params,
                "torchinfo_macs": ti_macs,
                "torchinfo_params": ti_params,
            }
        )
        headers = ("ptflops", "torchinfo", "Analytical")
        print("================ Model Complexity ================")
        print(f"{'Metric':<14}{headers[0]:>13}{headers[1]:>13}{headers[2]:>13}")
        print(
            f"{'MACs (G)':<14}"
            f"{self._format_complexity(pt_macs, 1e9):>13}"
            f"{self._format_complexity(ti_macs, 1e9):>13}"
            f"{self._format_complexity(int(stats['total_macs']), 1e9):>13}"
        )
        print(
            f"{'Params (M)':<14}"
            f"{self._format_complexity(pt_params, 1e6):>13}"
            f"{self._format_complexity(ti_params, 1e6):>13}"
            f"{self._format_complexity(int(stats['total_params']), 1e6):>13}"
        )
        print("==================================================")
        errors = []
        if pt_error is not None:
            errors.append(f"ptflops: {pt_error}")
        if ti_error is not None:
            errors.append(f"torchinfo: {ti_error}")
        if errors:
            print("Unavailable profiler(s): " + " | ".join(errors))
        return stats


class MoDiXNet(nn.Module):
    """可直接接入当前 DSE 训练脚本的 SoundCompass-DeepASA 模型。

    参数:
        noisy_td: [B, 6, N] 的六通道时域混合语音。
        target_dirs: [B] 方位角，或 [B, 2] 的方位角/俯仰角，单位为度。
        stft_length: STFT 窗长和 FFT 点数，默认 512。
        stft_shift: STFT 帧移，默认 256。
        n_layers: DeepASA 的 DeFTANblock 层数，默认 6。
    """

    def __init__(
        self,
        stft_length: int = 512,
        stft_shift: int = 256,
        sample_rate: int = 16000,
        n_channels: int = 6,
        emb_dim: int = 64,
        sh_order: int = 5,
        n_bands: int = 31,
        n_layers: int = 3,
        hidden_dim: int = 256,
        n_head: int = 4,
        emb_ks: int = 4,
        emb_hs: int = 1,
        dropout: float = 0.1,
        eps: float = 1.0e-5,
    ):
        super().__init__()
        if stft_length <= 0 or stft_shift <= 0:
            raise ValueError("STFT 参数必须为正数")
        if sample_rate <= 0 or emb_dim <= 0 or n_layers <= 0:
            raise ValueError("sample_rate、emb_dim 和 n_layers 必须为正数")
        if n_channels != 6:
            raise ValueError("SoundCompass-DSE 当前固定支持 6 个麦克风")
        if n_bands <= 0:
            raise ValueError("n_bands 必须为正数")
        if n_head <= 0 or hidden_dim <= 0 or emb_ks <= 0 or emb_hs <= 0:
            raise ValueError("DeepASA 的层数、隐藏维度和卷积参数必须为正数")
        if hidden_dim % 2 != 0:
            raise ValueError("hidden_dim 必须为偶数，以匹配官方 MambaFFN")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError("dropout 必须位于 [0, 1]")

        self.stft_length = stft_length
        self.stft_shift = stft_shift
        self.sample_rate = sample_rate
        self.n_channels = n_channels
        self.emb_dim = emb_dim
        self.sh_order = sh_order
        self.register_buffer("window", torch.sqrt(torch.hann_window(stft_length)))

        self.doa_encoder = SphericalHarmonicEncoder(sh_order)
        self.frontend = SoundCompassFrontend(
            n_mics=n_channels,
            stft_length=stft_length,
            sample_rate=sample_rate,
            emb_dim=emb_dim,
            sh_order=sh_order,
            n_bands=n_bands,
            eps=eps,
        )
        self.deepasa = DeepASA(
            emb_dim=emb_dim,
            n_layers=n_layers,
            hidden_dim=hidden_dim,
            n_head=n_head,
            emb_ks=emb_ks,
            emb_hs=emb_hs,
            dropout=dropout,
            eps=eps,
        )
        # 与官方 SoundCompass 一致采用无界线性复频谱映射；当前数据集
        # 只提供单通道 clean 目标，因此这里仅输出 mic0 的实部和虚部。
        self.spectral_head = nn.Conv2d(
            emb_dim,
            2,
            kernel_size=(3, 3),
            padding=(1, 1),
        )

    def _get_stft(self, noisy_td: Tensor) -> Tensor:
        """将 [B,6,N] 时域输入转换为 [B,6,F,T] 复数 STFT。"""
        if noisy_td.ndim != 3 or noisy_td.shape[1] != self.n_channels:
            raise ValueError("noisy_td 必须为 [B, 6, samples]")
        batch, channels, samples = noisy_td.shape
        stft = torch.stft(
            noisy_td.reshape(batch * channels, samples),
            n_fft=self.stft_length,
            hop_length=self.stft_shift,
            window=self.window,
            center=True,
            onesided=True,
            return_complex=True,
        )
        return stft.reshape(batch, channels, stft.shape[-2], stft.shape[-1])

    def _get_istft(self, stft: Tensor, original_length: int) -> Tensor:
        """将 mic0 复谱恢复为原始长度的时域波形。"""
        return torch.istft(
            stft,
            n_fft=self.stft_length,
            hop_length=self.stft_shift,
            window=self.window,
            center=True,
            onesided=True,
            length=original_length,
        )

    def forward(
        self,
        noisy_td: Tensor,
        target_dirs: Optional[Tensor] = None,
        return_intermediates: bool = False,
    ) -> Tensor | dict[str, Tensor]:
        """执行 SPIN/DOA 融合、DeepASA 复频谱映射和 mic0 波形重建。"""
        if target_dirs is None:
            raise ValueError("SoundCompass-DSE 必须提供 target_dirs")
        original_length = noisy_td.shape[-1]
        noisy_stft = self._get_stft(noisy_td)
        target_dirs = _validate_target_dirs(
            target_dirs,
            batch_size=noisy_td.shape[0],
            device=noisy_td.device,
            dtype=noisy_td.dtype,
        )
        doa_clue = self.doa_encoder(target_dirs).to(
            device=noisy_stft.device,
            dtype=noisy_stft.real.dtype,
        )
        frontend_features = self.frontend(
            noisy_stft,
            doa_clue,
            return_intermediates=return_intermediates,
        )
        if return_intermediates:
            fused_feature = frontend_features["fused_feature"]
        else:
            fused_feature = frontend_features
        deepasa_feature = self.deepasa(fused_feature)
        # [B,2,T,F] -> [B,F,T,2] -> [B,F,T] complex。这里是直接复频谱
        # 映射，不使用 tanh/clamp，也不与混合频谱相乘。
        estimated_stft_stacked = self.spectral_head(deepasa_feature)
        estimated_stft_stacked = (
            estimated_stft_stacked.permute(0, 3, 2, 1).contiguous().float()
        )
        estimated_stft = torch.view_as_complex(estimated_stft_stacked)
        enhanced_td = self._get_istft(estimated_stft, original_length)
        if return_intermediates:
            return {
                **frontend_features,
                "deepasa_feature": deepasa_feature,
                "estimated_stft_stacked": estimated_stft_stacked,
                "estimated_stft": estimated_stft,
                "enhanced_td": enhanced_td,
            }
        return enhanced_td


# 便于在实验脚本中用语义化名称导入，同时保留项目既有 Model=MoDiXNet 用法。
SoundCompassSpectralMapper = MoDiXNet
SoundCompassDSE = MoDiXNet


if __name__ == "__main__":
    # 直接运行本脚本时只输出三种口径的总计算量和参数量。
    torch.manual_seed(16)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MoDiXNet().to(device).eval()
    try:
        SoundCompassDSEComplexityProfiler(model).print_report()
    except Exception as error:
        print(f"complexity check failed: {error}")
