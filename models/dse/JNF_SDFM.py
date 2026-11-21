"""独立实现 Array A 六麦二维 SDFM 与原版 FT-JNF 的端到端目标提取及分模块复杂度统计。

前端以原始复谱构造实虚部、对数幅度和相位匹配特征，俯仰固定为零；
支持调节前端分支宽度、深度、局部卷积核和候选方位等参数。
主干输出 CRM 并直接作用于原始 Mic0 复谱。仅复杂度统计需要可选依赖 ptflops。
"""

import copy
import math
from numbers import Real
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F


# Array A 的原始毫米坐标按 Mic0 至 Mic5 排列，构造模型时转为米。
_ARRAY_A_POSITIONS_MM = (
    (31.177, 18.0, 0.0),
    (31.177, -18.0, 0.0),
    (0.0, -36.0, 0.0),
    (-31.177, -18.0, 0.0),
    (-31.177, 18.0, 0.0),
    (0.0, 36.0, 0.0),
)


class _ChannelLayerNorm(nn.LayerNorm):
    """在每个时频点沿通道维执行归一化。"""

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        """接收并返回 [B, C, F, T] 特征。"""
        return super().forward(feature.movedim(1, -1)).movedim(-1, 1)


class _ResidualFeatureBlock(nn.Module):
    """通过可选的时频深度卷积与通道前馈网络提取残差特征。"""

    def __init__(self, channels: int, local_tf: bool, ffn_multiplier: int = 2, local_kernel_size: int = 3):
        """初始化指定卷积核及隐藏宽度倍率的局部和通道前馈网络。"""
        super().__init__()
        self.local_mix = (
            nn.Sequential(
                _ChannelLayerNorm(channels),
                nn.Conv2d(channels, channels, local_kernel_size, padding=local_kernel_size // 2, groups=channels),
            )
            if local_tf else None
        )
        self.channel_mix = nn.Sequential(
            _ChannelLayerNorm(channels),
            nn.Conv2d(channels, ffn_multiplier * channels, 1),
            nn.GELU(),
            nn.Conv2d(ffn_multiplier * channels, channels, 1),
        )

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        """依次叠加局部时频残差与通道残差。"""
        if self.local_mix is not None:
            feature = feature + self.local_mix(feature)
        return feature + self.channel_mix(feature)


class _SpatialProjection(nn.Linear):
    """合并 IPD、候选相位匹配和有符号方向条件的逐时频线性投影。"""

    def __init__(self, num_pairs: int, num_candidates: int, channels: int, direction_dim: int = 3):
        """为每对麦克风、候选方向及查询方向分量分配独立投影权重。"""
        super().__init__((2 + num_candidates) * num_pairs + direction_dim, channels)
        self.num_pairs = num_pairs
        self.num_candidates = num_candidates
        self.direction_dim = direction_dim

    def forward(
        self,
        cross: torch.Tensor,
        phase: torch.Tensor,
        query_unit: torch.Tensor,
    ) -> torch.Tensor:
        """在首层投影中折叠匹配分数，避免显式展开候选时频图。"""
        num_pairs = self.num_pairs
        ipd_imag, ipd_real, matching, direction = self.weight.split(
            (num_pairs, num_pairs, self.num_candidates * num_pairs, self.direction_dim), dim=1,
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
    """提取原始复谱、对数幅度和带 Array A 几何先验的二维空间特征。"""

    def __init__(
        self,
        stft_length: int,
        sample_rate: int,
        mic_positions_m: torch.Tensor,
        *,
        branch_channels: int = 64,
        num_tf_blocks: int = 2,
        num_spatial_blocks: int = 2,
        ffn_multiplier: int = 2,
        local_kernel_size: int = 3,
        azimuth_offsets_deg: Sequence[float] = (-15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0),
        sound_speed: float = 343.0,
        elevation_offsets_deg: Sequence[float] = (0.0,),
        direction_dim: int = 2,
    ):
        """按实际麦数和前端配置构造全配对、候选网格及两个学习分支。"""
        super().__init__()
        for name, value in (("branch_channels", branch_channels), ("ffn_multiplier", ffn_multiplier)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} 必须是正整数")
        for name, value in (("num_tf_blocks", num_tf_blocks), ("num_spatial_blocks", num_spatial_blocks)):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} 必须是非负整数")
        if type(local_kernel_size) is not int or local_kernel_size < 1 or local_kernel_size % 2 == 0:
            raise ValueError("local_kernel_size 必须是正奇数")
        if (not isinstance(azimuth_offsets_deg, Sequence) or not azimuth_offsets_deg
                or any(isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
                       for value in azimuth_offsets_deg)
                or len(set(azimuth_offsets_deg)) != len(azimuth_offsets_deg)):
            raise ValueError("azimuth_offsets_deg 必须是非空、有限且无重复的实数序列")
        azimuth_offsets = torch.tensor(azimuth_offsets_deg, dtype=torch.float32)
        if (not torch.isfinite(azimuth_offsets).all()
                or azimuth_offsets.unique().numel() != len(azimuth_offsets_deg)):
            raise ValueError("azimuth_offsets_deg 转换为 FP32 后必须有限且无重复")
        if isinstance(sound_speed, bool) or not isinstance(sound_speed, Real) or not math.isfinite(sound_speed) or sound_speed <= 0:
            raise ValueError("sound_speed 必须是有限正数")
        self.output_dim = 2 * branch_channels
        self.sound_speed = float(sound_speed)
        n_channels = mic_positions_m.shape[0]
        pairs = torch.triu_indices(n_channels, n_channels, offset=1)
        self.register_buffer("mic_positions_m", mic_positions_m)
        self.register_buffer("pair_first", pairs[0], persistent=False)
        self.register_buffer("pair_second", pairs[1], persistent=False)
        self.register_buffer(
            "azimuth_offsets", azimuth_offsets, persistent=False,
        )
        self.register_buffer("elevation_offsets", torch.tensor(elevation_offsets_deg), persistent=False)
        self.register_buffer(
            "frequencies_hz", torch.fft.rfftfreq(stft_length, d=1.0 / sample_rate), persistent=False,
        )
        channels = branch_channels
        self.tf_branch = nn.Sequential(
            nn.Conv2d(3 * n_channels, channels, 1),
            nn.GELU(),
            *(_ResidualFeatureBlock(channels, local_tf=True, ffn_multiplier=ffn_multiplier,
                                    local_kernel_size=local_kernel_size) for _ in range(num_tf_blocks)),
            _ChannelLayerNorm(channels),
        )
        num_candidates = self.azimuth_offsets.numel() * self.elevation_offsets.numel()
        self.spatial_projection = _SpatialProjection(
            pairs.shape[1], num_candidates, channels, direction_dim=direction_dim,
        )
        self.spatial_branch = nn.Sequential(
            nn.GELU(),
            *(_ResidualFeatureBlock(channels, local_tf=False, ffn_multiplier=ffn_multiplier,
                                    local_kernel_size=local_kernel_size) for _ in range(num_spatial_blocks)),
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
        """返回 [B,候选数,麦对数,F] 的理论相位与查询方向分量。"""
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
        phase = (2 * math.pi / self.sound_speed) * distance[..., None] * self.frequencies_hz
        return phase, query_unit[:, :self.spatial_projection.direction_dim]

    def forward(
        self,
        raw_stft: torch.Tensor,
        target_dirs: torch.Tensor,
    ) -> torch.Tensor:
        """从原始六麦复谱和目标方向输出 [B,output_dim,F,T] 特征。"""
        phase, query_unit = self._direction_features(target_dirs)
        first = raw_stft[:, self.pair_first]
        second = raw_stft[:, self.pair_second]
        cross = first * second.conj()
        cross = cross / cross.abs().clamp_min(1.0e-8)
        log_magnitude = raw_stft.abs().clamp_min(1.0e-6).log()
        tf_features = torch.cat((raw_stft.real, raw_stft.imag, log_magnitude), dim=1)
        spatial_features = self.spatial_projection(cross, phase, query_unit)
        return torch.cat((self.tf_branch(tf_features), self.spatial_branch(spatial_features)), dim=1)


class FTJNF(nn.Module):
    """沿频率轴和时间轴依次建模的独立 FT-JNF 主干。

    参数:
        input_dim: 输入融合特征的通道数。
        n_lstm_hidden1: 频率轴双向 LSTM 的单向隐藏维度。
        n_lstm_hidden2: 时间轴双向 LSTM 的单向隐藏维度。
        dropout: 两层 LSTM 输出后的丢弃概率。

    输入:
        fused_feature: [B, input_dim, F, T] 融合特征。

    输出:
        [B, 2, F, T] 压缩复数掩码。
    """

    def __init__(
        self,
        input_dim: int,
        n_lstm_hidden1: int = 256,
        n_lstm_hidden2: int = 128,
        dropout: float = 0.0,
    ):
        """初始化频率与时间维度的 JNF 增强网络。"""
        super().__init__()
        if input_dim <= 0:
            raise ValueError(f"input_dim 必须为正数，当前为 {input_dim}")
        if n_lstm_hidden1 <= 0:
            raise ValueError(
                f"n_lstm_hidden1 必须为正数，当前为 {n_lstm_hidden1}"
            )
        if n_lstm_hidden2 <= 0:
            raise ValueError(
                f"n_lstm_hidden2 必须为正数，当前为 {n_lstm_hidden2}"
            )
        if not 0.0 <= dropout <= 1.0:
            raise ValueError(f"dropout 必须位于 [0, 1]，当前为 {dropout}")

        self.input_dim = input_dim
        self.lstm1 = nn.LSTM(
            input_size=input_dim,
            hidden_size=n_lstm_hidden1,
            bidirectional=True,
            batch_first=False,
        )
        self.lstm1_out = 2 * n_lstm_hidden1
        self.lstm2 = nn.LSTM(
            input_size=self.lstm1_out,
            hidden_size=n_lstm_hidden2,
            bidirectional=True,
            batch_first=False,
        )
        self.lstm2_out = 2 * n_lstm_hidden2
        self.dropout_layer = nn.Dropout(dropout)
        self.ff = nn.Linear(self.lstm2_out, 2)
        self.mask_activation = nn.Tanh()

    def forward(self, fused_feature: torch.Tensor) -> torch.Tensor:
        """将 [B, C, F, T] 融合特征映射为两通道 CRM。"""
        if fused_feature.ndim != 4 or fused_feature.shape[1] != self.input_dim:
            raise ValueError(
                "fused_feature 必须为 [B, input_dim, F, T]，且 "
                f"input_dim={self.input_dim}，当前为 {tuple(fused_feature.shape)}"
            )

        n_batch, n_channel, n_freq, n_times = fused_feature.shape
        x = fused_feature.permute(2, 0, 3, 1).reshape(
            n_freq,
            n_batch * n_times,
            n_channel,
        )
        x, _ = self.lstm1(x)
        x = self.dropout_layer(x)

        x = (
            x.reshape(n_freq, n_batch, n_times, self.lstm1_out)
            .permute(2, 1, 0, 3)
            .reshape(n_times, n_batch * n_freq, self.lstm1_out)
        )
        x, _ = self.lstm2(x)
        x = self.dropout_layer(x)

        x = self.ff(x)
        x = x.reshape(n_times, n_batch, n_freq, 2).permute(1, 3, 2, 0)
        return self.mask_activation(x)


class JNFSDFM(nn.Module):
    """使用 Array A 二维方向匹配前端与标准 FT-JNF 执行单目标提取。

    输入:
        noisy_td: [B,6,samples] 六麦混合波形，通道顺序采用 Array A 预设。
        target_dirs: [B] 方位角，或俯仰严格为零的 [B,2] 方向，单位为度。
            方位零度指向正 Y 轴，朝正 X 轴增加。

    输出:
        [B,samples] Mic0 原始幅度尺度下的目标波形。
    """

    def __init__(
        self,
        # 音频输入与 STFT
        stft_length: int = 512,
        stft_shift: int = 256,
        n_channels: int = 6,
        *,
        sample_rate: int = 16000,

        # SDFM 分支宽度与深度
        sdfm_branch_channels: int = 64,
        sdfm_num_tf_blocks: int = 2,
        sdfm_num_spatial_blocks: int = 2,

        # SDFM 局部特征建模
        sdfm_ffn_multiplier: int = 2,
        sdfm_local_kernel_size: int = 3,

        # SDFM 方向候选与相位模板
        sdfm_azimuth_offsets_deg: Sequence[float] = (-15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0),
        sdfm_sound_speed: float = 343.0,

        # 精细增强器（FE）
        ftjnf_n_lstm_hidden1: int = 256,
        ftjnf_n_lstm_hidden2: int = 128,
        ftjnf_dropout: float = 0.0,
    ):
        """初始化可配置的 Array A 二维 SDFM 与原版 FT-JNF 主干。

        音频输入与 STFT:
            stft_length: STFT 窗长及 FFT 点数。
            stft_shift: STFT 帧移，单位为采样点。
            n_channels: 麦克风通道数，Array A 固定为 6。
            sample_rate: 音频采样率，单位为 Hz。

        SDFM 分支宽度与深度:
            sdfm_branch_channels: 时频分支和空间分支各自的通道数。
            sdfm_num_tf_blocks: 时频分支残差块数，零表示仅保留输入投影和归一化。
            sdfm_num_spatial_blocks: 空间分支残差块数。

        SDFM 局部特征建模:
            sdfm_ffn_multiplier: 前端残差块通道前馈层的隐藏宽度倍率。
            sdfm_local_kernel_size: 前端时频深度卷积的正奇数核大小。

        SDFM 方向候选与相位模板:
            sdfm_azimuth_offsets_deg: 相对查询方位的候选角度偏移，单位为度。
            sdfm_sound_speed: 相位匹配模板使用的声速，单位为米每秒。

        精细增强器（FE）:
            ftjnf_n_lstm_hidden1: 频率轴双向 LSTM 的单向隐藏维度。
            ftjnf_n_lstm_hidden2: 时间轴双向 LSTM 的单向隐藏维度。
            ftjnf_dropout: 两层 LSTM 输出后的丢弃概率。
        """
        super().__init__()
        if type(n_channels) is not int or n_channels != 6:
            raise ValueError("JNFSDFM 固定使用 Array A 六麦阵列")
        if type(stft_length) is not int or stft_length < 2:
            raise ValueError("stft_length 必须是不小于 2 的整数")
        if type(stft_shift) is not int or not 0 < stft_shift < stft_length:
            raise ValueError("stft_shift 必须是小于 stft_length 的正整数")
        if type(sample_rate) is not int or sample_rate <= 0:
            raise ValueError("sample_rate 必须是正整数")
        self.stft_length = stft_length
        self.stft_shift = stft_shift
        self.n_channels = n_channels
        self.sample_rate = sample_rate
        self.cirm_K = 10.0
        self.cirm_C = 0.1
        self.ftjnf_n_lstm_hidden1 = ftjnf_n_lstm_hidden1
        self.ftjnf_n_lstm_hidden2 = ftjnf_n_lstm_hidden2
        self.ftjnf_dropout = ftjnf_dropout
        self.register_buffer("window", torch.hann_window(stft_length).sqrt())
        positions = torch.tensor(_ARRAY_A_POSITIONS_MM, dtype=torch.float32) / 1000.0
        self.front_end = _SDFMFrontEnd(
            stft_length, sample_rate, positions, elevation_offsets_deg=(0.0,), direction_dim=2,
            branch_channels=sdfm_branch_channels,
            num_tf_blocks=sdfm_num_tf_blocks,
            num_spatial_blocks=sdfm_num_spatial_blocks,
            ffn_multiplier=sdfm_ffn_multiplier,
            local_kernel_size=sdfm_local_kernel_size,
            azimuth_offsets_deg=sdfm_azimuth_offsets_deg,
            sound_speed=sdfm_sound_speed,
        )
        self.ce_output_dim = self.front_end.output_dim
        self.ft_jnf = FTJNF(
            input_dim=self.ce_output_dim,
            n_lstm_hidden1=ftjnf_n_lstm_hidden1,
            n_lstm_hidden2=ftjnf_n_lstm_hidden2,
            dropout=ftjnf_dropout,
        )

    def _get_stft(self, td_signal: torch.Tensor) -> torch.Tensor:
        """将 [B, C, samples] 时域信号转换为复数 STFT。"""
        if td_signal.ndim != 3:
            raise ValueError("noisy_td 必须为 [B, C, samples]")
        batch, n_channels, samples = td_signal.shape
        if n_channels != self.n_channels:
            raise ValueError(
                f"期望 {self.n_channels} 个通道，当前为 {n_channels}"
            )
        spectrum = torch.stft(
            td_signal.reshape(batch * n_channels, samples),
            self.stft_length,
            self.stft_shift,
            window=self.window,
            center=True,
            onesided=True,
            return_complex=True,
        )
        return spectrum.reshape(batch, n_channels, *spectrum.shape[-2:])

    def _get_istft(
        self,
        stft: torch.Tensor,
        original_length: int,
    ) -> torch.Tensor:
        """将增强后的参考通道 STFT 恢复为指定长度的波形。"""
        leading_shape = stft.shape[:-2]
        if stft.ndim > 3:
            stft = stft.reshape(math.prod(leading_shape), *stft.shape[-2:])
        waveform = torch.istft(
            stft,
            self.stft_length,
            self.stft_shift,
            window=self.window,
            center=True,
            onesided=True,
            return_complex=False,
            length=original_length,
        )
        if len(leading_shape) > 1:
            waveform = waveform.reshape(*leading_shape, original_length)
        return waveform

    def _get_complex_masks_from_stacked(
        self,
        real_mask: torch.Tensor,
    ) -> torch.Tensor:
        """将压缩的两通道实值掩码恢复为复数掩码。"""
        compressed_mask = real_mask[:, 0, ...] + 1j * real_mask[:, 1, ...]
        return (-1 / self.cirm_C) * torch.log(
            (self.cirm_K - self.cirm_K * compressed_mask)
            / (self.cirm_K + self.cirm_K * compressed_mask)
        )

    @staticmethod
    def _planar_directions(target_dirs: torch.Tensor, batch_size: int, device: torch.device) -> torch.Tensor:
        """将一维方位查询转为俯仰固定为零的 [B,2] 方向。"""
        if not isinstance(target_dirs, torch.Tensor):
            raise TypeError("target_dirs 必须为 torch.Tensor")
        if target_dirs.shape == (batch_size,):
            target_dirs = torch.stack((target_dirs, torch.zeros_like(target_dirs)), dim=-1)
        elif target_dirs.shape != (batch_size, 2):
            raise ValueError("target_dirs 必须为 [B] 方位角或 [B,2] 平面方向")
        directions = target_dirs.to(device=device, dtype=torch.float32)
        if not torch.isfinite(directions).all() or torch.any(directions[:, 1] != 0):
            raise ValueError("二维方向必须为有限角度，俯仰角固定为 0 度")
        return directions

    def forward(self, noisy_td: torch.Tensor, target_dirs: torch.Tensor) -> torch.Tensor:
        """提取二维 SDFM 特征，估计 CRM 并在原始 Mic0 复谱上重建目标。"""
        if noisy_td.ndim != 3 or not torch.is_floating_point(noisy_td):
            raise ValueError("noisy_td 必须为 [B,6,samples] 的浮点波形")
        batch, _, samples = noisy_td.shape
        if batch < 1 or samples <= self.stft_length // 2:
            raise ValueError("批量不能为空，波形长度必须大于 STFT 窗长的一半")
        directions = self._planar_directions(target_dirs, batch, noisy_td.device)
        with torch.autocast(device_type=noisy_td.device.type, enabled=False):
            raw_stft = self._get_stft(noisy_td.float())
            features = self.front_end(raw_stft, directions)
        compressed_mask = self.ft_jnf(features)
        speech_mask = self._get_complex_masks_from_stacked(compressed_mask.float())
        estimated_stft = raw_stft[:, 0] * speech_mask
        return self._get_istft(estimated_stft, samples)


class _ComplexityReport:
    """设置复杂度报告的列宽、数值单位和显示格式。"""

    _COUNT_COLUMNS = (("MACs (G)", 10), ("Params (M)", 10))

    @staticmethod
    def _print_table(title, columns, rows):
        """统一左对齐行名、右对齐统计值。"""
        widths = [
            max(minimum, len(heading), *(len(row[index]) for row in rows))
            for index, (heading, minimum) in enumerate(columns)
        ]

        def format_row(row):
            """按列宽补齐一行。"""
            label, *values = row
            return " | ".join([
                label.ljust(widths[0]),
                *(value.rjust(width) for value, width in zip(values, widths[1:])),
            ])

        header = format_row([heading for heading, _ in columns])
        rule = "-+-".join("-" * width for width in widths)
        print("\n".join([title, header, rule, *(format_row(row) for row in rows), ""]))

    @staticmethod
    def _format_count(value, scale):
        """按指定单位保留三位小数，缺失统计显示为 N/A。"""
        return "N/A" if value is None else f"{value / scale:.3f}"

    @staticmethod
    def _format_share(value, total):
        """按未舍入的统计值计算占比。"""
        return "N/A" if value is None or not total else f"{value / total:.1%}"

    @classmethod
    def print_breakdown(cls, title, stats, rows, *, total_key):
        """打印各模块的 MACs、参数量及其相对于指定小计或总计的占比。"""
        total_macs = stats[f"{total_key}_macs"]
        total_params = stats[f"{total_key}_params"]
        formatted = []
        for label, key in rows:
            macs = stats.get(f"{key}_macs")
            params = stats.get(f"{key}_params")
            if macs is None and params is None:
                raise KeyError(f"缺少模块 {key} 的复杂度统计")
            formatted.append((
                label,
                cls._format_count(macs, 1e9),
                cls._format_count(params, 1e6),
                cls._format_share(macs, total_macs),
                cls._format_share(params, total_params),
            ))
        columns = (
            ("Module", 24),
            *cls._COUNT_COLUMNS,
            ("MACs (%)", 10),
            ("Params (%)", 10),
        )
        cls._print_table(title, columns, formatted)


class JNFSDFMComplexityProfiler:
    """按项目 ptflops 口径统计 二维 SDFM 前端、FT-JNF 主干及整体复杂度。

    参数:
        model: 待统计的 JNFSDFM 实例。
        n_samples: 输入波形的采样点数，默认对应 16 kHz 下的一秒。
        batch_size: 输入批量，MACs 随批量线性缩放，参数量保持唯一计数。

    统计边界:
        前端包含两路学习分支及空间投影，后端沿用标准 CORE 的网络层计数。
        空间投影按实际折叠后的四次张量收缩和方向线性映射统计；
        不计 STFT/iSTFT、IPD、对数幅度、几何及三角函数、
        CRM 反解与复乘，函数式逐元素加法沿用项目关闭计数的设置。
    """

    _model_type = JNFSDFM
    _backbone_name = "ft_jnf"

    class _SpatialProjectionProfileWrapper(nn.Module):
        """用单个实数特征张量适配空间投影的三个输入。"""

        def __init__(self, projection: _SpatialProjection, n_freq: int):
            """保存投影及不随帧号变化的零相位和方向条件。"""
            super().__init__()
            self.projection = projection
            self.register_buffer("phase", torch.zeros(1, projection.num_candidates, projection.num_pairs, n_freq))
            self.register_buffer("query_unit", torch.zeros(1, projection.direction_dim))

        def forward(self, features: torch.Tensor) -> torch.Tensor:
            """将互谱实虚部组合后执行实际的折叠投影。"""
            real, imag = features.chunk(2, dim=1)
            batch = features.shape[0]
            return self.projection(
                torch.complex(real, imag),
                self.phase.expand(batch, -1, -1, -1),
                self.query_unit.expand(batch, -1),
            )

    def __init__(self, model: JNFSDFM, n_samples: int = 16000, batch_size: int = 1):
        """校验统计规模，并根据中心填充 STFT 计算频点和帧数。"""
        if not isinstance(model, self._model_type):
            raise TypeError(f"model 必须为 {self._model_type.__name__} 实例")
        if type(n_samples) is not int or n_samples <= model.stft_length // 2:
            raise ValueError("n_samples 必须为大于 STFT 窗长一半的整数")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size 必须为正整数")
        self.model = model
        self.n_samples = n_samples
        self.batch_size = batch_size
        self.n_freq = model.stft_length // 2 + 1
        padded_samples = n_samples + 2 * (model.stft_length // 2)
        self.n_times = (padded_samples - model.stft_length) // model.stft_shift + 1

    @staticmethod
    def _spatial_projection_macs_hook(module, inputs, output):
        """统计候选折叠、互谱投影及仅执行一次的方向线性映射。"""
        cross, phase, query_unit = inputs
        batch, channels, n_freq, n_times = output.shape
        pairs, candidates = cross.shape[1], phase.shape[1]
        folding_macs = 2 * batch * channels * candidates * pairs * n_freq
        cross_macs = 2 * batch * channels * pairs * n_freq * n_times
        direction_macs = batch * channels * (query_unit.shape[1] + int(module.bias is not None))
        module.__flops__ += int(folding_macs + cross_macs + direction_macs)

    @staticmethod
    def _channel_norm_macs_hook(module, inputs, output):
        """沿用 ptflops 原生 LayerNorm 的逐元素计数处理其自定义子类。"""
        del output
        # ptflops 对 LayerNorm 的原生口径是每个输入元素计一次。
        module.__flops__ += inputs[0].numel()

    def _profile_module(self, module: nn.Module, input_res: tuple[int, ...]) -> tuple[int, int]:
        """在 CPU 副本上按项目 ptflops 口径统计网络层。"""
        try:
            from ptflops import get_model_complexity_info
        except ImportError as error:
            raise ImportError("复杂度统计需要安装 ptflops") from error

        profiled = copy.deepcopy(module).cpu().float().eval()

        def create_input(input_res):
            """构造有限零输入，保持统计过程的可重复性。"""
            return torch.zeros(1, *input_res)

        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            macs, _ = get_model_complexity_info(
                profiled, input_res, input_constructor=create_input,
                custom_modules_hooks={
                    _SpatialProjection: self._spatial_projection_macs_hook,
                    _ChannelLayerNorm: self._channel_norm_macs_hook,
                },
                backend="pytorch", backend_specific_config={"count_functional": False},
                as_strings=False, print_per_layer_stat=False, verbose=False,
            )
        if macs is None or not math.isfinite(macs):
            raise RuntimeError("ptflops 未返回有效的模块 MACs")
        params = sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)
        return int(macs * self.batch_size), params

    def profile(self) -> dict[str, int]:
        """分别统计时频分支、空间投影、空间残差分支和 FT-JNF 主干。"""
        front_end = self.model.front_end
        projection = front_end.spatial_projection
        modules = (
            ("tf_branch", front_end.tf_branch, (3 * self.model.n_channels, self.n_freq, self.n_times)),
            ("spatial_projection", self._SpatialProjectionProfileWrapper(projection, self.n_freq),
             (2 * projection.num_pairs, self.n_freq, self.n_times)),
            ("spatial_branch", front_end.spatial_branch, (projection.out_features, self.n_freq, self.n_times)),
            ("fe", getattr(self.model, self._backbone_name), (front_end.output_dim, self.n_freq, self.n_times)),
        )
        stats = {}
        for name, module, input_res in modules:
            stats[f"{name}_macs"], stats[f"{name}_params"] = self._profile_module(module, input_res)
        for unit in ("macs", "params"):
            stats[f"frontend_{unit}"] = sum(
                stats[f"{name}_{unit}"] for name in ("tf_branch", "spatial_projection", "spatial_branch")
            )
            stats[f"total_{unit}"] = stats[f"frontend_{unit}"] + stats[f"fe_{unit}"]
        unique_params = sum(parameter.numel() for parameter in self.model.parameters() if parameter.requires_grad)
        if stats["total_params"] != unique_params:
            raise RuntimeError("分模块参数之和与模型唯一可训练参数量不一致")
        return stats

    def print_report(self) -> dict[str, int]:
        """打印输入规模、前端分解及总复杂度，并返回原始计数。"""
        stats = self.profile()
        print(
            f"Input: [{self.batch_size}, {self.model.n_channels}, {self.n_samples}] "
            f"| duration={self.n_samples / self.model.sample_rate:.3f} s "
            f"| feature=[{self.batch_size}, {self.model.front_end.output_dim}, {self.n_freq}, {self.n_times}]"
        )
        _ComplexityReport.print_breakdown(
            "Frontend Breakdown", stats,
            (("TF Branch", "tf_branch"), ("Spatial Projection", "spatial_projection"),
             ("Spatial Blocks", "spatial_branch"), ("Frontend", "frontend")),
            total_key="frontend",
        )
        _ComplexityReport.print_breakdown(
            "Total Complexity (ptflops)", stats,
            (("Frontend", "frontend"), ("FE", "fe"), ("Total", "total")),
            total_key="total",
        )
        return stats


if __name__ == "__main__":
    args = {
        "seed": 16,  # 模型初始化与前向自检的随机种子。
        "n_samples": 16000,  # 复杂度统计的采样点数。
        "batch_size": 1,  # 自检与统计的批大小。
        "self_check_samples": 1027,  # 前向自检的短波形长度。
        "network_config": {},  # JNFSDFM 构造参数。
    }
    torch.manual_seed(args["seed"])
    torch.set_num_threads(1)
    model = JNFSDFM(**args["network_config"]).cpu().eval()
    mixture = torch.randn(args["batch_size"], model.n_channels, args["self_check_samples"])
    with torch.no_grad():
        output = model(mixture, torch.zeros(args["batch_size"]))
    if output.shape != (args["batch_size"], args["self_check_samples"]) or not torch.isfinite(output).all():
        raise RuntimeError("JNF SDFM 前向自检的输出形状或数值无效")
    print(f"JNF SDFM 输出形状：{tuple(output.shape)}")
    JNFSDFMComplexityProfiler(
        model, n_samples=args["n_samples"], batch_size=args["batch_size"],
    ).print_report()
