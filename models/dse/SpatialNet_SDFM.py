"""用四麦双分支 SDFM 前端和标准 SpatialNet 主干提取三维目标语音。"""

import math
import sys
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data.scene.array_presets import ARRAY_GEOMETRIES_MM
from models.dse.SpatialNet_CORE import SpatialNet
from models.input_scaling import normalize_spatialnet_spectrum


class _ChannelLayerNorm(nn.LayerNorm):
    """在每个时频点沿通道维执行归一化。"""

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        """接收并返回 [B, C, F, T] 特征。"""
        return super().forward(feature.movedim(1, -1)).movedim(-1, 1)


class _ResidualFeatureBlock(nn.Module):
    """通过可选的时频深度卷积与通道前馈网络提取残差特征。"""

    def __init__(self, channels: int, local_tf: bool):
        """初始化局部卷积与两倍隐藏宽度的通道前馈网络。"""
        super().__init__()
        self.local_mix = (
            nn.Sequential(
                _ChannelLayerNorm(channels),
                nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            )
            if local_tf else None
        )
        self.channel_mix = nn.Sequential(
            _ChannelLayerNorm(channels),
            nn.Conv2d(channels, 2 * channels, 1),
            nn.GELU(),
            nn.Conv2d(2 * channels, channels, 1),
        )

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        """依次叠加局部时频残差与通道残差。"""
        if self.local_mix is not None:
            feature = feature + self.local_mix(feature)
        return feature + self.channel_mix(feature)


class _SpatialProjection(nn.Linear):
    """合并 IPD、候选相位匹配和有符号方向条件的逐时频线性投影。"""

    def __init__(self, num_pairs: int, num_candidates: int, channels: int):
        """为每对麦克风、候选方向及三个方向分量分配独立投影权重。"""
        super().__init__((2 + num_candidates) * num_pairs + 3, channels)
        self.num_pairs = num_pairs
        self.num_candidates = num_candidates

    def forward(
        self,
        cross: torch.Tensor,
        phase: torch.Tensor,
        query_unit: torch.Tensor,
    ) -> torch.Tensor:
        """在首层投影中折叠匹配分数，避免显式展开候选时频图。"""
        num_pairs = self.num_pairs
        ipd_imag, ipd_real, matching, direction = self.weight.split(
            (num_pairs, num_pairs, self.num_candidates * num_pairs, 3), dim=1,
        )
        matching = matching.reshape(self.out_features, self.num_candidates, num_pairs)
        # 理论相位不随帧号变化，先沿候选方向求和，再与观测互谱相乘。
        real_weights = torch.einsum("hkp,bkpf->bhpf", matching, phase.cos())
        imag_weights = torch.einsum("hkp,bkpf->bhpf", matching, phase.sin())
        real_weights = real_weights + ipd_real[None, :, :, None]
        imag_weights = imag_weights + ipd_imag[None, :, :, None]
        real_feature = torch.einsum("bhpf,bpft->bhft", real_weights, cross.real)
        imag_feature = torch.einsum("bhpf,bpft->bhft", imag_weights, cross.imag)
        direction_feature = F.linear(query_unit, direction, self.bias)
        return real_feature + imag_feature + direction_feature[:, :, None, None]


class _SDFMFrontEnd(nn.Module):
    """提取归一化谱、原始对数幅度和带阵列几何先验的空间特征。"""

    output_dim = 128

    def __init__(self, stft_length: int, sample_rate: int, mic_positions_m: torch.Tensor):
        """构造固定候选网格、四麦全配对和各 64 通道的时频及空间分支。"""
        super().__init__()
        pairs = torch.triu_indices(4, 4, offset=1)
        self.register_buffer("mic_positions_m", mic_positions_m)
        self.register_buffer("pair_first", pairs[0], persistent=False)
        self.register_buffer("pair_second", pairs[1], persistent=False)
        self.register_buffer(
            "azimuth_offsets", torch.tensor([-15., -10., -5., 0., 5., 10., 15.]), persistent=False,
        )
        self.register_buffer("elevation_offsets", torch.tensor([-15., 0., 15.]), persistent=False)
        self.register_buffer(
            "frequencies_hz", torch.fft.rfftfreq(stft_length, d=1.0 / sample_rate), persistent=False,
        )
        channels = self.output_dim // 2
        self.tf_branch = nn.Sequential(
            nn.Conv2d(12, channels, 1),
            nn.GELU(),
            _ResidualFeatureBlock(channels, local_tf=True),
            _ResidualFeatureBlock(channels, local_tf=True),
            _ChannelLayerNorm(channels),
        )
        num_candidates = self.azimuth_offsets.numel() * self.elevation_offsets.numel()
        self.spatial_projection = _SpatialProjection(pairs.shape[1], num_candidates, channels)
        self.spatial_branch = nn.Sequential(
            nn.GELU(),
            _ResidualFeatureBlock(channels, local_tf=False),
            _ResidualFeatureBlock(channels, local_tf=False),
            _ChannelLayerNorm(channels),
        )

    @staticmethod
    def _direction_unit(azimuth_deg: torch.Tensor, elevation_deg: torch.Tensor) -> torch.Tensor:
        """以正 Y 轴为方位零度，朝正 X 轴增大，构造声源方向单位向量。"""
        azimuth, elevation = torch.broadcast_tensors(azimuth_deg.deg2rad(), elevation_deg.deg2rad())
        horizontal = elevation.cos()
        return torch.stack(
            (horizontal * azimuth.sin(), horizontal * azimuth.cos(), elevation.sin()), dim=-1,
        )

    def _direction_features(self, target_dirs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """返回 [B,21,6,F] 的候选理论相位与 [B,3] 的准确查询方向。"""
        azimuth = target_dirs[:, 0].remainder(360)
        elevation = target_dirs[:, 1]
        query_unit = self._direction_unit(azimuth, elevation)
        candidate_units = self._direction_unit(
            (azimuth[:, None, None] + self.azimuth_offsets[None, :, None]).remainder(360),
            (elevation[:, None, None] + self.elevation_offsets[None, None, :]).clamp(-90, 90),
        ).flatten(1, 2)
        baselines = self.mic_positions_m[self.pair_first] - self.mic_positions_m[self.pair_second]
        # 对 X_i X_j*，声源方向上的麦间位移对应正相位差。
        distance = torch.einsum("bkd,pd->bkp", candidate_units, baselines)
        phase = (2 * math.pi / 343.0) * distance[..., None] * self.frequencies_hz
        return phase, query_unit

    def forward(
        self,
        normalized_stft: torch.Tensor,
        raw_stft: torch.Tensor,
        target_dirs: torch.Tensor,
    ) -> torch.Tensor:
        """从对齐的原始与归一化频谱输出 [B,128,F,T] 特征。"""
        phase, query_unit = self._direction_features(target_dirs)
        first = normalized_stft[:, self.pair_first]
        second = normalized_stft[:, self.pair_second]
        cross = first * second.conj()
        cross = cross / cross.abs().clamp_min(1.0e-8)
        log_magnitude = raw_stft.abs().clamp_min(1.0e-6).log()
        tf_features = torch.cat((normalized_stft.real, normalized_stft.imag, log_magnitude), dim=1)
        spatial_features = self.spatial_projection(cross, phase, query_unit)
        return torch.cat((self.tf_branch(tf_features), self.spatial_branch(spatial_features)), dim=1)


class SpatialNetSDFM(nn.Module):
    """使用 SDFM V4 的双分支结构与标准 SpatialNet 完成四麦三维目标提取。

    输入:
        noisy_td: [B, 4, samples] 多通道时域信号，通道顺序与麦克风坐标一致。
        target_dirs: [B, 2] 方位角与俯仰角，单位为度，采用仓库的方位约定。

    输出:
        [B, samples] 参考麦克风 Mic0 尺度下的增强波形。
    """

    def __init__(
        self,
        stft_length: int = 512,
        stft_shift: int = 256,
        n_channels: int = 4,
        *,
        sample_rate: int = 16000,
        mic_positions_m: Sequence[Sequence[float]] | None = None,
        spatialnet_num_layers: int = 6,
        spatialnet_dim_hidden: int = 128,
        spatialnet_dim_ffn: int = 256,
        spatialnet_dim_squeeze: int = 4,
        spatialnet_num_heads: int = 4,
        spatialnet_encoder_kernel_size: int = 5,
        spatialnet_kernel_size: tuple[int, int] = (5, 3),
        spatialnet_conv_groups: tuple[int, int] = (8, 8),
        spatialnet_full_share: int = 0,
        spatialnet_padding: str = "zeros",
        spatialnet_dropout: tuple[float, float, float] = (0, 0, 0),
    ):
        """初始化固定的四麦 SDFM 前端与可配置的 SpatialNet 主干。

        参数:
            stft_length: STFT 窗长和 FFT 点数。
            stft_shift: STFT 帧移，单位为采样点。
            n_channels: 输入麦克风数量，固定为 4。
            sample_rate: 波形采样率，单位为 Hz。
            mic_positions_m: 按输入通道排列的四个三维坐标，单位为米，默认使用 Array C。
            spatialnet_num_layers: 主干层数。
            spatialnet_dim_hidden: 主干隐藏通道数。
            spatialnet_dim_ffn: 主干时间卷积前馈网络的中间通道数。
            spatialnet_dim_squeeze: 全频线性模块的压缩通道数。
            spatialnet_num_heads: 主干自注意力头数。
            spatialnet_encoder_kernel_size: 主干输入时间卷积的核大小。
            spatialnet_kernel_size: 主干频率和时间卷积的核大小。
            spatialnet_conv_groups: 主干频率和时间卷积的分组数。
            spatialnet_full_share: 编号大于该值的层共享前层的全频线性参数。
            spatialnet_padding: 主干频率卷积的边界填充模式。
            spatialnet_dropout: 主干自注意力、时间前馈及全频模块的丢弃概率。
        """
        super().__init__()
        if type(n_channels) is not int or n_channels != 4:
            raise ValueError("SpatialNetSDFM 需要四个输入麦克风")
        if type(stft_length) is not int or stft_length < 2:
            raise ValueError("stft_length 必须是不小于 2 的整数")
        if type(stft_shift) is not int or not 0 < stft_shift < stft_length:
            raise ValueError("stft_shift 必须是小于 stft_length 的正整数")
        if type(sample_rate) is not int or sample_rate <= 0:
            raise ValueError("sample_rate 必须是正整数")

        if mic_positions_m is None:
            positions = torch.tensor(ARRAY_GEOMETRIES_MM["C"], dtype=torch.float32) / 1000.0
        else:
            positions = torch.as_tensor(mic_positions_m, dtype=torch.float32).detach().clone()
        if positions.shape != (4, 3) or not torch.isfinite(positions).all():
            raise ValueError("mic_positions_m 必须包含四个有限的三维麦克风坐标")
        if torch.unique(positions, dim=0).shape[0] != 4:
            raise ValueError("麦克风坐标不能重合")

        self.stft_length = stft_length
        self.stft_shift = stft_shift
        self.n_channels = n_channels
        self.sample_rate = sample_rate
        self.register_buffer("window", torch.hann_window(stft_length).sqrt())
        self.front_end = _SDFMFrontEnd(stft_length, sample_rate, positions)
        self.spatial_net = SpatialNet(
            input_dim=self.front_end.output_dim,
            num_freqs=stft_length // 2 + 1,
            num_layers=spatialnet_num_layers,
            dim_hidden=spatialnet_dim_hidden,
            dim_ffn=spatialnet_dim_ffn,
            dim_squeeze=spatialnet_dim_squeeze,
            num_heads=spatialnet_num_heads,
            dropout=spatialnet_dropout,
            kernel_size=spatialnet_kernel_size,
            conv_groups=spatialnet_conv_groups,
            padding=spatialnet_padding,
            full_share=spatialnet_full_share,
            encoder_kernel_size=spatialnet_encoder_kernel_size,
        )

    def _get_stft(self, noisy_td: torch.Tensor) -> torch.Tensor:
        """使用与 SpatialNet CORE 相同的平方根 Hann 窗计算原始复谱。"""
        batch, channels, samples = noisy_td.shape
        spectrum = torch.stft(
            noisy_td.reshape(batch * channels, samples),
            self.stft_length,
            self.stft_shift,
            window=self.window,
            center=True,
            onesided=True,
            return_complex=True,
        )
        return spectrum.reshape(batch, channels, *spectrum.shape[-2:])

    def _get_istft(self, spectrum: torch.Tensor, original_length: int) -> torch.Tensor:
        """把恢复 Mic0 尺度后的单通道复谱重建为原采样点数的波形。"""
        return torch.istft(
            spectrum,
            self.stft_length,
            self.stft_shift,
            window=self.window,
            center=True,
            onesided=True,
            length=original_length,
        )

    def forward(self, noisy_td: torch.Tensor, target_dirs: torch.Tensor) -> torch.Tensor:
        """提取方向融合特征，预测目标复谱并重建波形。"""
        if noisy_td.ndim != 3 or noisy_td.shape[1] != 4 or not torch.is_floating_point(noisy_td):
            raise ValueError("noisy_td 必须为 [B, 4, samples] 的浮点张量")
        batch, _, samples = noisy_td.shape
        if not batch or samples <= self.stft_length // 2:
            raise ValueError("批量不能为空，波形长度必须大于 STFT 窗长的一半")
        if target_dirs.shape != (batch, 2):
            raise ValueError("target_dirs 必须为与波形对齐的 [B, 2] 方位角和俯仰角")
        target_dirs = target_dirs.to(device=noisy_td.device, dtype=torch.float32)
        if not torch.isfinite(target_dirs).all() or (target_dirs[:, 1].abs() > 90).any():
            raise ValueError("目标方向必须为有限角度，俯仰角必须位于 [-90, 90] 度")

        # 参考麦幅度很小的频点可能产生较大的实虚部，前端保留 FP32。
        with torch.autocast(device_type=noisy_td.device.type, enabled=False):
            raw_stft = self._get_stft(noisy_td.float())
            normalized_stft, scale = normalize_spatialnet_spectrum(raw_stft)
            features = self.front_end(normalized_stft, raw_stft, target_dirs)
        estimated_stft = self.spatial_net(features)
        return self._get_istft(estimated_stft * scale[:, 0], samples)
