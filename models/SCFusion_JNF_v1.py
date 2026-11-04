"""SC-Fusion-JNF v1：可切换空间特征和 BandSplit 消融的增强模型。

本脚本在 SoundCompass 风格单主特征前端上提供 SPIN、环形相邻麦克风
IPD 和无空间特征三种模式，并支持移除 31 个重叠频带的消融配置。
前端随后通过 DOA 条件融合、主特征乘性融合、FT-JNF 主干和 mic0
复数掩码完成时域重建。

SoundCompass 的 BandSplitEnc/AdaNorm/RefinedFiLM 设计基于其 GPL-2.0
开源实现；保留该来源时应同时遵守原项目许可证。
"""

import copy
import math

import numpy as np
import torch
from librosa import hz_to_midi, midi_to_hz
from torch import nn


def _validate_target_dirs(
    target_dirs: torch.Tensor,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """校验 [B] 或 [B, 2] 形式的方位角/俯仰角，并对齐设备和类型。"""
    if not isinstance(target_dirs, torch.Tensor):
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
    """将 [B] 或 [B, 2] 的 DOA 编码为实部/虚部球谐特征。"""

    def __init__(self, spherical_order: int = 5):
        """初始化球谐方向编码阶数。"""
        super().__init__()
        if not isinstance(spherical_order, int) or spherical_order < 0:
            raise ValueError("spherical_order 必须为非负整数")
        self.spherical_order = spherical_order
        self.output_dim = 2 * (spherical_order + 1) ** 2

    @staticmethod
    def _associated_legendre(
        degree: int,
        order: int,
        x: torch.Tensor,
    ) -> torch.Tensor:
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
        cos_colatitude: torch.Tensor,
        azimuth_rad: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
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

    def forward(self, target_dirs: torch.Tensor) -> torch.Tensor:
        """输出 [B, 2*(order+1)^2] 的实值球谐条件。"""
        if target_dirs.ndim == 1:
            target_dirs = target_dirs[:, None]
        azimuth_deg = torch.remainder(target_dirs[:, 0].float(), 360.0)
        elevation_deg = (
            target_dirs[:, 1].float() if target_dirs.shape[1] == 2 else torch.zeros_like(azimuth_deg)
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
    """SoundCompass 子带编码使用的自适应归一化。"""

    def __init__(self, normalized_shape: int, k: float = 0.1, eps: float = 1.0e-5):
        """初始化由条件向量控制的自适应归一化模块。"""
        super().__init__()
        self.k = k
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """沿最后一维执行自适应归一化。"""
        mean = input_tensor.mean(dim=-1, keepdim=True)
        variance = (input_tensor - mean).pow(2).mean(dim=-1, keepdim=True) + self.eps
        normalized = (input_tensor - mean) * torch.rsqrt(variance)
        return self.weight * (1.0 - self.k * normalized) * normalized + self.bias


class RefinedFiLM(nn.Module):
    """使用 DOA 条件生成子带级 FiLM 调制。"""

    def __init__(self, feature_dim: int, condition_dim: int):
        """初始化按条件调制特征的缩放与偏移模块。"""
        super().__init__()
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

    def forward(self, feature: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """返回与 feature 同形状的条件调制特征。"""
        gamma = self.gamma(condition)[:, :, None, None]
        beta = self.beta(condition)[:, :, None, None]
        return gamma * feature + beta


def _musical_filterbank(
    n_bands: int,
    sample_rate: int,
    n_freqs: int,
) -> torch.Tensor:
    """构造 SoundCompass 使用的重叠音乐频带掩码。"""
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
) -> tuple[list[tuple[int, int]], list[torch.Tensor]]:
    """生成频带边界及每个重叠频带的归一化权重。"""
    filterbank = _musical_filterbank(n_bands, sample_rate, n_fft // 2 + 1)
    weight_per_bin = filterbank.sum(dim=0, keepdim=True).clamp_min(1.0e-8)
    normalized_filterbank = filterbank / weight_per_bin
    band_specs: list[tuple[int, int]] = []
    freq_weights: list[torch.Tensor] = []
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
    """SoundCompass 的 SPIN-DOA 重叠子带融合编码器。"""

    def __init__(
        self,
        bandsplits: list[tuple[int, int]],
        freq_weights: list[torch.Tensor],
        feature_dim: int,
        clue_dim: int,
        emb_dim: int,
        target_dim: int,
    ):
        """初始化重叠子带划分及其特征编码模块。"""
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
            [RefinedFiLM(emb_dim, clue_dim) for _ in bandsplits]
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

    def forward(self, spin_feature: torch.Tensor, clue_vec: torch.Tensor) -> torch.Tensor:
        """将 [B, (2M)^2, T, F] 的 SPIN 与 DOA 融合为主特征门控。"""
        if spin_feature.ndim != 4:
            raise ValueError("spin_feature 必须为 [B, C, T, F]")
        outputs = torch.zeros(
            spin_feature.shape[0],
            self.target_dim,
            spin_feature.shape[2],
            spin_feature.shape[3],
            device=spin_feature.device,
            dtype=spin_feature.dtype,
        )
        for index, (start, end) in enumerate(self.bandsplits):
            band = spin_feature[..., start:end].permute(0, 2, 3, 1).contiguous()
            band = self.feature_encoder[index](band)
            band = band.permute(0, 3, 1, 2).contiguous()
            band = band + self.clue_encoder[index](band, clue_vec)
            band = self.target_decoder[index](band.permute(0, 2, 3, 1).contiguous())
            band = band.permute(0, 3, 1, 2).contiguous()
            weight = self.freq_weights[index].to(device=band.device, dtype=band.dtype)
            outputs[..., start:end] += band * weight[None, None, None, :]
        return outputs


class SPINFeature(nn.Module):
    """计算 SoundCompass 的多通道相位两两外积特征。"""

    def __init__(self, n_mics: int):
        """初始化麦克风相位外积特征的索引与通道布局。"""
        super().__init__()
        if n_mics < 1:
            raise ValueError("n_mics 必须为正数")
        self.n_mics = n_mics
        self.output_channels = (2 * n_mics) ** 2

    def forward(self, noisy_stft: torch.Tensor) -> torch.Tensor:
        """输入 [B, M, F, T] 复谱，输出 [B, (2M)^2, T, F]。"""
        if noisy_stft.ndim != 4 or not torch.is_complex(noisy_stft):
            raise ValueError("noisy_stft 必须为复数 [B, M, F, T]")
        if noisy_stft.shape[1] != self.n_mics:
            raise ValueError("输入麦克风通道数与 SPIN 配置不一致")
        phase = noisy_stft.permute(0, 1, 3, 2).contiguous()
        phase = torch.cat((torch.cos(torch.angle(phase)), torch.sin(torch.angle(phase))), dim=1)
        spin = torch.einsum("bcij,bdij->bcdij", phase, phase)
        return spin.reshape(spin.shape[0], self.output_channels, spin.shape[-2], spin.shape[-1])


class IPDFeature(nn.Module):
    """计算 v1 使用的环形相邻麦克风归一化 IPD 特征。"""

    def __init__(self, n_mics: int):
        """初始化环形相邻麦克风的相位差特征。"""
        super().__init__()
        if n_mics < 2:
            raise ValueError("n_mics 必须至少为 2")
        self.n_mics = n_mics
        self.output_channels = 2 * n_mics
        pair_first = torch.arange(n_mics, dtype=torch.long)
        pair_second = torch.remainder(pair_first + 1, n_mics)
        self.register_buffer("pair_first", pair_first, persistent=False)
        self.register_buffer("pair_second", pair_second, persistent=False)

    def forward(self, noisy_stft: torch.Tensor) -> torch.Tensor:
        """输入 [B, M, F, T] 复谱，输出 [B, 2M, T, F] 的 sin/cos IPD。"""
        if noisy_stft.ndim != 4 or not torch.is_complex(noisy_stft):
            raise ValueError("noisy_stft 必须为复数 [B, M, F, T]")
        if noisy_stft.shape[1] != self.n_mics:
            raise ValueError("输入麦克风通道数与 IPD 配置不一致")
        first = noisy_stft[:, self.pair_first, ...]
        second = noisy_stft[:, self.pair_second, ...]
        cross = first * second.conj()
        cross = cross / cross.abs().clamp_min(1.0e-8)
        ipd = torch.cat((cross.imag, cross.real), dim=1)
        return ipd.permute(0, 1, 3, 2).contiguous()


class GlobalSpatialDOAFusion(nn.Module):
    """在不使用 BandSplit 时对整段频率轴执行一次 SPIN/IPD-DOA 融合。"""

    def __init__(
        self,
        feature_dim: int,
        clue_dim: int,
        emb_dim: int,
        target_dim: int,
    ):
        """初始化全频带空间与方向条件融合模块。"""
        super().__init__()
        self.feature_encoder = nn.Sequential(
            nn.Linear(feature_dim, emb_dim),
            AdaNorm(emb_dim),
            nn.PReLU(),
        )
        self.clue_encoder = RefinedFiLM(emb_dim, clue_dim)
        self.target_decoder = nn.Sequential(
            nn.Linear(emb_dim, target_dim),
            AdaNorm(target_dim),
            nn.PReLU(),
        )

    def forward(
        self,
        spatial_feature: torch.Tensor,
        clue_vec: torch.Tensor,
    ) -> torch.Tensor:
        """将整频带空间特征与 DOA 融合为 [B, target_dim, T, F]。"""
        if spatial_feature.ndim != 4:
            raise ValueError("spatial_feature 必须为 [B, C, T, F]")
        encoded = self.feature_encoder(
            spatial_feature.permute(0, 2, 3, 1).contiguous()
        )
        encoded = encoded.permute(0, 3, 1, 2).contiguous()
        encoded = encoded + self.clue_encoder(encoded, clue_vec)
        decoded = self.target_decoder(
            encoded.permute(0, 2, 3, 1).contiguous()
        )
        return decoded.permute(0, 3, 1, 2).contiguous()


class DOAOnlyFusion(nn.Module):
    """在移除 SPIN/IPD 时将 DOA 条件映射为全时频融合特征。"""

    def __init__(self, clue_dim: int, target_dim: int):
        """初始化无空间特征时的方向条件融合模块。"""
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(clue_dim, target_dim),
            AdaNorm(target_dim),
            nn.PReLU(),
        )

    def forward(
        self,
        clue_vec: torch.Tensor,
        n_times: int,
        n_freqs: int,
    ) -> torch.Tensor:
        """将 [B, clue_dim] DOA 条件广播为 [B, target_dim, T, F]。"""
        encoded = self.encoder(clue_vec)
        return encoded[:, :, None, None].expand(-1, -1, n_times, n_freqs)


class SoundCompassFusion(nn.Module):
    """执行主特征、可选空间特征和 DOA 条件融合。"""

    def __init__(
        self,
        n_mics: int,
        stft_length: int,
        sample_rate: int,
        emb_dim: int = 64,
        sh_order: int = 5,
        n_bands: int = 31,
        spatial_feature_mode: str = "spin",
        use_band_split: bool = True,
    ):
        """初始化空间特征、方向编码及融合投影。"""
        super().__init__()
        if spatial_feature_mode not in {"spin", "ipd", "none"}:
            raise ValueError(
                "spatial_feature_mode 必须为 'spin'、'ipd' 或 'none'"
            )
        if not isinstance(use_band_split, bool):
            raise TypeError("use_band_split 必须是 bool")
        self.n_mics = n_mics
        self.emb_dim = emb_dim
        self.spatial_feature_mode = spatial_feature_mode
        self.use_band_split = use_band_split
        self.spin = SPINFeature(n_mics) if spatial_feature_mode == "spin" else None
        self.ipd = IPDFeature(n_mics) if spatial_feature_mode == "ipd" else None
        self.main_encoder = nn.Sequential(
            nn.Conv2d(2 * n_mics, emb_dim, kernel_size=(3, 3), padding=(1, 1)),
            nn.GroupNorm(1, emb_dim, eps=1.0e-5),
        )
        self.spatial_feature_channels = {
            "spin": (2 * n_mics) ** 2,
            "ipd": 2 * n_mics,
            "none": 0,
        }[spatial_feature_mode]
        clue_dim = 2 * (sh_order + 1) ** 2
        self.band_split = None
        self.global_fusion = None
        self.doa_only_fusion = None
        if self.spatial_feature_channels > 0:
            if use_band_split:
                bandsplits, freq_weights = _build_band_specs(
                    stft_length,
                    sample_rate,
                    n_bands,
                )
                self.band_split = BandSplitEnc(
                    bandsplits=bandsplits,
                    freq_weights=freq_weights,
                    feature_dim=self.spatial_feature_channels,
                    clue_dim=clue_dim,
                    emb_dim=emb_dim,
                    target_dim=emb_dim,
                )
            else:
                self.global_fusion = GlobalSpatialDOAFusion(
                    feature_dim=self.spatial_feature_channels,
                    clue_dim=clue_dim,
                    emb_dim=emb_dim,
                    target_dim=emb_dim,
                )
        else:
            self.doa_only_fusion = DOAOnlyFusion(clue_dim, emb_dim)

    def forward(
        self,
        noisy_stft: torch.Tensor,
        doa_clue: torch.Tensor,
        return_intermediates: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """完成空间特征-DOA 融合，并与主特征逐点相乘。"""
        main_input = torch.cat((noisy_stft.real, noisy_stft.imag), dim=1)
        main_input = main_input.permute(0, 1, 3, 2).contiguous()
        main_feature = self.main_encoder(main_input)
        if self.spin is not None:
            spatial_feature = self.spin(noisy_stft)
        elif self.ipd is not None:
            spatial_feature = self.ipd(noisy_stft)
        else:
            spatial_feature = None
        if spatial_feature is None:
            doa_feature = self.doa_only_fusion(
                doa_clue,
                noisy_stft.shape[-1],
                noisy_stft.shape[-2],
            )
        elif self.band_split is not None:
            doa_feature = self.band_split(spatial_feature, doa_clue)
        else:
            doa_feature = self.global_fusion(spatial_feature, doa_clue)
        fused_feature = main_feature * doa_feature
        if return_intermediates:
            return {
                "main_feature": main_feature,
                "spatial_feature": spatial_feature,
                "doa_fusion_feature": doa_feature,
                "fused_feature": fused_feature,
            }
        return fused_feature


class FTJNF(nn.Module):
    """沿频率轴和时间轴建模并输出压缩复数掩码的 FT-JNF 主干。"""

    def __init__(
        self,
        input_dim: int,
        n_lstm_hidden1: int = 256,
        n_lstm_hidden2: int = 128,
        dropout: float = 0.0,
    ):
        """初始化频率与时间维度的 JNF 增强网络。"""
        super().__init__()
        self.input_dim = input_dim
        self.lstm1 = nn.LSTM(input_dim, n_lstm_hidden1, bidirectional=True)
        self.lstm1_out = 2 * n_lstm_hidden1
        self.lstm2 = nn.LSTM(self.lstm1_out, n_lstm_hidden2, bidirectional=True)
        self.lstm2_out = 2 * n_lstm_hidden2
        self.dropout_layer = nn.Dropout(dropout)
        self.ff = nn.Linear(self.lstm2_out, 2)
        self.mask_activation = nn.Tanh()

    def forward(self, fused_feature: torch.Tensor) -> torch.Tensor:
        """将 [B, C, F, T] 特征映射为 [B, 2, F, T] 压缩 CRM。"""
        if fused_feature.ndim != 4 or fused_feature.shape[1] != self.input_dim:
            raise ValueError("fused_feature 的形状与 FT-JNF 输入维度不匹配")
        batch, channels, n_freq, n_times = fused_feature.shape
        feature = fused_feature.permute(2, 0, 3, 1).reshape(
            n_freq,
            batch * n_times,
            channels,
        )
        feature, _ = self.lstm1(feature)
        feature = self.dropout_layer(feature)
        feature = (
            feature.reshape(n_freq, batch, n_times, self.lstm1_out)
            .permute(2, 1, 0, 3)
            .reshape(n_times, batch * n_freq, self.lstm1_out)
        )
        feature, _ = self.lstm2(feature)
        feature = self.dropout_layer(feature)
        feature = self.ff(feature)
        return self.mask_activation(
            feature.reshape(n_times, batch, n_freq, 2).permute(1, 3, 2, 0)
        )


class SCFusionJNF(nn.Module):
    """可切换空间特征与 BandSplit 消融的 SoundCompass-JNF 增强模型。

    参数:
        noisy_td: [B, n_channels, samples] 多通道时域输入。
        target_dirs: [B] 方位角，或 [B, 2] 的方位角/俯仰角，单位为度。
        spatial_feature_mode: 空间特征模式，可选 spin、ipd、none。
        use_band_split: 是否启用 31 个重叠音乐子带结构。
        fe_projection_dim: 主干输入投影维度；为 None 时直接使用融合特征。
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
        n_lstm_hidden1: int = 256,
        n_lstm_hidden2: int = 128,
        dropout: float = 0.0,
        fe_projection_dim: int | None = 128,
        spatial_feature_mode: str = "none",
        use_band_split: bool = False,
    ):
        """初始化空间特征、方向融合与 JNF 增强网络。"""
        super().__init__()
        if stft_length <= 0 or stft_shift <= 0:
            raise ValueError("STFT 参数必须为正数")
        if sample_rate <= 0 or n_channels <= 0 or emb_dim <= 0:
            raise ValueError("sample_rate、n_channels 和 emb_dim 必须为正数")
        if fe_projection_dim is not None:
            if (
                not isinstance(fe_projection_dim, int)
                or isinstance(fe_projection_dim, bool)
                or fe_projection_dim <= 0
            ):
                raise ValueError(
                    "fe_projection_dim 必须为正整数或 None，"
                    f"当前为 {fe_projection_dim}"
                )
        if not 0.0 <= dropout <= 1.0:
            raise ValueError("dropout 必须位于 [0, 1]")

        self.stft_length = stft_length
        self.stft_shift = stft_shift
        self.sample_rate = sample_rate
        self.n_channels = n_channels
        self.emb_dim = emb_dim
        self.spatial_feature_mode = spatial_feature_mode
        self.use_band_split = use_band_split
        self.fe_projection_dim = fe_projection_dim
        self.fe_input_dim = (
            fe_projection_dim
            if fe_projection_dim is not None
            else emb_dim
        )
        self.sh_order = sh_order
        self.cirm_K = 10.0
        self.cirm_C = 0.1
        self.register_buffer("window", torch.sqrt(torch.hann_window(stft_length)))

        self.doa_encoder = SphericalHarmonicEncoder(sh_order)
        self.fusion = SoundCompassFusion(
            n_mics=n_channels,
            stft_length=stft_length,
            sample_rate=sample_rate,
            emb_dim=emb_dim,
            sh_order=sh_order,
            n_bands=n_bands,
            spatial_feature_mode=spatial_feature_mode,
            use_band_split=use_band_split,
        )
        self.fe_input_projection = None
        if fe_projection_dim is not None:
            self.fe_input_projection = nn.Conv2d(
                emb_dim,
                fe_projection_dim,
                kernel_size=1,
            )
        self.ft_jnf = FTJNF(
            input_dim=self.fe_input_dim,
            n_lstm_hidden1=n_lstm_hidden1,
            n_lstm_hidden2=n_lstm_hidden2,
            dropout=dropout,
        )

    def _get_stft(self, noisy_td: torch.Tensor) -> torch.Tensor:
        """将 [B, M, N] 波形转换为 [B, M, F, T] 复数 STFT。"""
        if noisy_td.ndim != 3 or noisy_td.shape[1] != self.n_channels:
            raise ValueError("noisy_td 必须为 [B, n_channels, samples]")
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

    def _get_istft(self, stft: torch.Tensor, original_length: int) -> torch.Tensor:
        """将 mic0 复谱恢复为指定长度的时域波形。"""
        return torch.istft(
            stft,
            n_fft=self.stft_length,
            hop_length=self.stft_shift,
            window=self.window,
            center=True,
            onesided=True,
            length=original_length,
        )

    def _get_complex_masks_from_stacked(self, compressed_mask: torch.Tensor) -> torch.Tensor:
        """将两通道压缩 CRM 恢复为复数掩码。"""
        compressed = compressed_mask[:, 0] + 1j * compressed_mask[:, 1]
        return (-1.0 / self.cirm_C) * torch.log(
            (self.cirm_K - self.cirm_K * compressed)
            / (self.cirm_K + self.cirm_K * compressed)
        )

    def forward(
        self,
        noisy_td: torch.Tensor,
        target_dirs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """执行空间特征/DOA 融合、FT-JNF 掩码估计和 mic0 波形重建。"""
        if target_dirs is None:
            raise ValueError("SC-Fusion-JNF 必须提供 target_dirs")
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
        fused_t_f = self.fusion(noisy_stft, doa_clue)
        fused_f_t = fused_t_f.permute(0, 1, 3, 2).contiguous()
        if self.fe_input_projection is not None:
            fused_f_t = self.fe_input_projection(fused_f_t)
        compressed_mask = self.ft_jnf(fused_f_t)
        speech_mask = self._get_complex_masks_from_stacked(compressed_mask)
        estimated_stft = noisy_stft[:, 0] * speech_mask
        return self._get_istft(estimated_stft, original_length)


class SCFusionJNFComplexityProfiler:
    """按 v1 风格统计可选前端、空间特征和 FT-JNF 的 MACs。"""

    class _BandSplitProfileWrapper(nn.Module):
        """将 BandSplitEnc 的双输入接口适配为 ptflops 单输入接口。"""

        def __init__(self, module: BandSplitEnc):
            """初始化子带编码复杂度统计的模块包装。"""
            super().__init__()
            self.module = module
            clue_dim = module.clue_encoder[0].gamma[0].in_features
            self.register_buffer("condition", torch.zeros(1, clue_dim))

        def forward(self, spin_feature: torch.Tensor) -> torch.Tensor:
            """使用固定零 DOA 条件统计子带编码器。"""
            return self.module(
                spin_feature,
                self.condition.expand(spin_feature.shape[0], -1),
            )

    class _GlobalFusionProfileWrapper(nn.Module):
        """将无 BandSplit 的双输入融合器适配为单输入统计模块。"""

        def __init__(self, module: GlobalSpatialDOAFusion):
            """初始化全频带融合复杂度统计的模块包装。"""
            super().__init__()
            self.module = module
            clue_dim = module.clue_encoder.gamma[0].in_features
            self.register_buffer("condition", torch.zeros(1, clue_dim))

        def forward(self, spatial_feature: torch.Tensor) -> torch.Tensor:
            """使用固定零 DOA 条件统计整频率融合器。"""
            return self.module(
                spatial_feature,
                self.condition.expand(spatial_feature.shape[0], -1),
            )

    def __init__(self, model: SCFusionJNF, n_samples: int = 16000, batch_size: int = 1):
        """配置融合前端及 JNF 网络的复杂度统计。"""
        if not isinstance(model, SCFusionJNF):
            raise TypeError("model 必须是 SCFusionJNF 实例")
        if n_samples <= 0 or batch_size <= 0:
            raise ValueError("n_samples 和 batch_size 必须为正数")
        self.model = model
        self.batch_size = batch_size
        self.n_freq = model.stft_length // 2 + 1
        self.n_times = n_samples // model.stft_shift + 1

    def _profile_module(
        self,
        module: nn.Module,
        input_res: tuple[int, ...],
    ) -> tuple[int, int]:
        """使用 ptflops 统计单个模块，并按 batch 缩放 MACs。"""
        try:
            from ptflops import get_model_complexity_info
        except ImportError as error:
            raise ImportError("复杂度统计需要安装 ptflops") from error
        profiled = copy.deepcopy(module).cpu().eval()
        with torch.no_grad():
            macs, params = get_model_complexity_info(
                profiled,
                input_res,
                as_strings=False,
                print_per_layer_stat=False,
                verbose=False,
                backend_specific_config={"count_functional": False},
            )
        return int(macs * self.batch_size), int(params)

    def profile(self) -> dict[str, int | float]:
        """统计前端子模块、可选主干投影、主干和总复杂度。"""
        fusion = self.model.fusion
        main_macs, main_params = self._profile_module(
            fusion.main_encoder,
            (2 * self.model.n_channels, self.n_times, self.n_freq),
        )
        spin_macs = 0
        ipd_macs = 0
        if fusion.spatial_feature_mode == "spin":
            spin_macs = (
                self.batch_size
                * self.n_times
                * self.n_freq
                * fusion.spatial_feature_channels
            )
        elif fusion.spatial_feature_mode == "ipd":
            # 与 v1 的统计边界一致，IPD 的复数算术不折算为 MACs。
            ipd_macs = 0

        band_macs = 0
        band_params = 0
        global_macs = 0
        global_params = 0
        doa_only_macs = 0
        doa_only_params = 0
        if fusion.band_split is not None:
            band_wrapper = self._BandSplitProfileWrapper(fusion.band_split)
            band_macs, band_params = self._profile_module(
                band_wrapper,
                (fusion.spatial_feature_channels, self.n_times, self.n_freq),
            )
        elif fusion.global_fusion is not None:
            global_wrapper = self._GlobalFusionProfileWrapper(fusion.global_fusion)
            global_macs, global_params = self._profile_module(
                global_wrapper,
                (fusion.spatial_feature_channels, self.n_times, self.n_freq),
            )
        elif fusion.doa_only_fusion is not None:
            clue_dim = fusion.doa_only_fusion.encoder[0].in_features
            doa_only_macs, doa_only_params = self._profile_module(
                fusion.doa_only_fusion.encoder,
                (clue_dim,),
            )
        main_fusion_macs = self.batch_size * self.n_times * self.n_freq * self.model.emb_dim
        fe_projection_macs = 0
        fe_projection_params = 0
        if self.model.fe_input_projection is not None:
            projection = self.model.fe_input_projection
            fe_projection_macs, fe_projection_params = self._profile_module(
                projection,
                (projection.in_channels, self.n_freq, self.n_times),
            )
        fe_macs, fe_params = self._profile_module(
            self.model.ft_jnf,
            (self.model.fe_input_dim, self.n_freq, self.n_times),
        )
        spatial_fusion_macs = band_macs + global_macs + doa_only_macs
        spatial_fusion_params = band_params + global_params + doa_only_params
        frontend_macs = (
            main_macs
            + spin_macs
            + ipd_macs
            + spatial_fusion_macs
            + main_fusion_macs
            + fe_projection_macs
        )
        frontend_params = (
            main_params
            + spatial_fusion_params
            + fe_projection_params
        )
        total_params = frontend_params + fe_params
        unique_model_params = sum(
            parameter.numel()
            for parameter in self.model.parameters()
            if parameter.requires_grad
        )
        if total_params != unique_model_params:
            raise RuntimeError(
                "分模块参数量之和与模型唯一可训练参数量不一致，请检查参数共享"
            )
        total_macs = frontend_macs + fe_macs
        frontend_macs_ratio = frontend_macs / total_macs if total_macs > 0 else 0.0
        frontend_params_ratio = frontend_params / total_params if total_params > 0 else 0.0
        return {
            "main_up_conv_macs": main_macs,
            "spin_outer_product_macs": spin_macs,
            "ipd_macs": ipd_macs,
            "band_split_macs": band_macs,
            "global_fusion_macs": global_macs,
            "doa_only_macs": doa_only_macs,
            "spatial_fusion_macs": spatial_fusion_macs,
            "main_fusion_macs": main_fusion_macs,
            "fe_projection_macs": fe_projection_macs,
            "frontend_macs": frontend_macs,
            "fe_macs": fe_macs,
            "total_macs": total_macs,
            "main_up_conv_params": main_params,
            "band_split_params": band_params,
            "global_fusion_params": global_params,
            "doa_only_params": doa_only_params,
            "spatial_fusion_params": spatial_fusion_params,
            "fe_projection_params": fe_projection_params,
            "frontend_params": frontend_params,
            "fe_params": fe_params,
            "total_params": total_params,
            "main_up_conv_macs_ratio": main_macs / frontend_macs if frontend_macs > 0 else 0.0,
            "spin_outer_product_macs_ratio": spin_macs / frontend_macs if frontend_macs > 0 else 0.0,
            "ipd_macs_ratio": ipd_macs / frontend_macs if frontend_macs > 0 else 0.0,
            "band_split_macs_ratio": band_macs / frontend_macs if frontend_macs > 0 else 0.0,
            "global_fusion_macs_ratio": global_macs / frontend_macs if frontend_macs > 0 else 0.0,
            "doa_only_macs_ratio": doa_only_macs / frontend_macs if frontend_macs > 0 else 0.0,
            "spatial_fusion_macs_ratio": spatial_fusion_macs / frontend_macs if frontend_macs > 0 else 0.0,
            "main_fusion_macs_ratio": main_fusion_macs / frontend_macs if frontend_macs > 0 else 0.0,
            "fe_projection_macs_ratio": (
                fe_projection_macs / frontend_macs
                if frontend_macs > 0
                else 0.0
            ),
            "main_up_conv_params_ratio": main_params / frontend_params if frontend_params > 0 else 0.0,
            "band_split_params_ratio": band_params / frontend_params if frontend_params > 0 else 0.0,
            "global_fusion_params_ratio": global_params / frontend_params if frontend_params > 0 else 0.0,
            "doa_only_params_ratio": doa_only_params / frontend_params if frontend_params > 0 else 0.0,
            "spatial_fusion_params_ratio": spatial_fusion_params / frontend_params if frontend_params > 0 else 0.0,
            "fe_projection_params_ratio": (
                fe_projection_params / frontend_params
                if frontend_params > 0
                else 0.0
            ),
            "frontend_macs_ratio": frontend_macs_ratio,
            "frontend_params_ratio": frontend_params_ratio,
        }

    def print_report(self) -> dict[str, int | float]:
        """按照 v1 的三段式格式打印复杂度报告。"""
        stats = self.profile()
        print("================ SoundCompass Frontend MACs ==================")
        print(
            "Main Up Conv.:       "
            f"{stats['main_up_conv_macs'] / 1e9:.3f} GMACs "
            f"({stats['main_up_conv_macs_ratio'] * 100:.1f}%)"
        )
        if self.model.spatial_feature_mode == "spin":
            print(
                "SPIN Outer Product:  "
                f"{stats['spin_outer_product_macs'] / 1e9:.3f} GMACs "
                f"({stats['spin_outer_product_macs_ratio'] * 100:.1f}%)"
            )
        elif self.model.spatial_feature_mode == "ipd":
            print("IPD Feature:         0.000 GMACs (v1 统计边界)")
        else:
            print("Spatial Feature:      0.000 GMACs (removed)")
        print(
            "BandSplit + DOA:    "
            f"{stats['band_split_macs'] / 1e9:.3f} GMACs "
            f"({stats['band_split_macs_ratio'] * 100:.1f}%)"
        )
        print(
            "Global Fusion + DOA:"
            f" {stats['global_fusion_macs'] / 1e9:.3f} GMACs "
            f"({stats['global_fusion_macs_ratio'] * 100:.1f}%)"
        )
        print(
            "DOA Only:            "
            f"{stats['doa_only_macs'] / 1e9:.3f} GMACs "
            f"({stats['doa_only_macs_ratio'] * 100:.1f}%)"
        )
        print(
            "Main Fusion:        "
            f"{stats['main_fusion_macs'] / 1e9:.3f} GMACs "
            f"({stats['main_fusion_macs_ratio'] * 100:.1f}%)"
        )
        print(
            "FE Input Proj.:      "
            f"{stats['fe_projection_macs'] / 1e9:.3f} GMACs "
            f"({stats['fe_projection_macs_ratio'] * 100:.1f}%)"
        )
        print(f"Frontend:            {stats['frontend_macs'] / 1e9:.3f} GMACs")
        print("===============================================================\n")

        print("=============== SoundCompass Frontend Params =================")
        print(
            "Main Up Conv.:       "
            f"{stats['main_up_conv_params'] / 1e6:.3f} M "
            f"({stats['main_up_conv_params_ratio'] * 100:.1f}%)"
        )
        print(
            "BandSplit + DOA:    "
            f"{stats['band_split_params'] / 1e6:.3f} M "
            f"({stats['band_split_params_ratio'] * 100:.1f}%)"
        )
        print(
            "Global Fusion + DOA:"
            f" {stats['global_fusion_params'] / 1e6:.3f} M "
            f"({stats['global_fusion_params_ratio'] * 100:.1f}%)"
        )
        print(
            "DOA Only:            "
            f"{stats['doa_only_params'] / 1e6:.3f} M "
            f"({stats['doa_only_params_ratio'] * 100:.1f}%)"
        )
        print(
            "FE Input Proj.:     "
            f"{stats['fe_projection_params'] / 1e6:.3f} M "
            f"({stats['fe_projection_params_ratio'] * 100:.1f}%)"
        )
        print(f"Frontend:            {stats['frontend_params'] / 1e6:.3f} M")
        print("===============================================================\n")

        print("================ Total Complexity (ptflops) ==================")
        print(
            "Frontend MACs:      "
            f"{stats['frontend_macs'] / 1e9:.3f} GMACs "
            f"({stats['frontend_macs_ratio'] * 100:.1f}%)"
        )
        print(f"FE MACs:      {stats['fe_macs'] / 1e9:.3f} GMACs")
        print(f"Total MACs:         {stats['total_macs'] / 1e9:.3f} GMACs")
        print(
            "Frontend Params:    "
            f"{stats['frontend_params'] / 1e6:.3f} M "
            f"({stats['frontend_params_ratio'] * 100:.1f}%)"
        )
        print(f"FE Params:    {stats['fe_params'] / 1e6:.3f} M")
        print(f"Total Params:       {stats['total_params'] / 1e6:.3f} M")
        print("===============================================================\n")
        return stats


if __name__ == "__main__":
    # 直接使用模型与统一统计类的默认参数。
    torch.manual_seed(16)
    model = SCFusionJNF().cpu().eval()
    try:
        SCFusionJNFComplexityProfiler(model).print_report()
    except Exception as error:
        print(f"ptflops complexity check failed (optional): {error}")
