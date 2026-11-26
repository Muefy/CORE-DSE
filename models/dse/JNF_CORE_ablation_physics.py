"""CoRE-DSE JNF 物理特征消融模型，使用原始频谱与几何 DOA 特征。

本脚本仅保留原始多通道复数频谱分支、beam/phase_distance 二选一的
DOA 特征分支、主干输入投影和可配置 FT-JNF，用于对比不同 DOA 融合方式。
"""

import copy
import math
import sys
from pathlib import Path

import torch
from torch import nn

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


DOA_FEATURE_TYPES = ("beam", "phase_distance")


def _six_mic_positions() -> torch.Tensor:
    """返回固定六麦水平圆阵的三维坐标，单位为米。"""
    return torch.tensor(
        [
            [0.031177, 0.018000, 0.0],
            [0.031177, -0.018000, 0.0],
            [0.000000, -0.036000, 0.0],
            [-0.031177, -0.018000, 0.0],
            [-0.031177, 0.018000, 0.0],
            [0.000000, 0.036000, 0.0],
        ],
        dtype=torch.float32,
    )


def _validate_target_dirs(
    target_dirs: torch.Tensor,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """校验并规范化水平面 DOA，返回设备和类型对齐的 [B] 张量。"""
    if not isinstance(target_dirs, torch.Tensor):
        raise TypeError("target_dirs 必须是 torch.Tensor")
    if target_dirs.ndim != 1:
        raise ValueError(
            "target_dirs 必须为 [B] 形状的水平面方位角，"
            f"当前形状为 {tuple(target_dirs.shape)}"
        )
    if target_dirs.shape[0] != batch_size:
        raise ValueError(
            f"target_dirs batch size {target_dirs.shape[0]} 与输入 {batch_size} 不一致"
        )
    target_dirs = target_dirs.to(device=device, dtype=dtype)
    if not torch.isfinite(target_dirs).all():
        raise ValueError("target_dirs 不能包含 NaN 或 Inf")
    return torch.remainder(target_dirs, 360.0)


class DASBeamFeature(nn.Module):
    """使用固定六麦水平圆阵生成目标方向 DAS 波束的实部和虚部。"""

    def __init__(
        self,
        stft_length: int,
        sample_rate: int = 16000,
        sound_speed: float = 343.0,
        reference_channel: int = 0,
    ):
        """初始化延迟求和波束特征的阵列与传播参数。"""
        super().__init__()
        if stft_length <= 0:
            raise ValueError(f"stft_length 必须为正数，当前为 {stft_length}")
        if sample_rate <= 0:
            raise ValueError(f"sample_rate 必须为正数，当前为 {sample_rate}")
        if sound_speed <= 0:
            raise ValueError(f"sound_speed 必须为正数，当前为 {sound_speed}")
        if reference_channel != 0:
            raise ValueError("DASBeamFeature 当前固定使用 0 号参考麦克风")

        self.sample_rate = sample_rate
        self.sound_speed = sound_speed
        self.reference_channel = reference_channel

        mic_positions = _six_mic_positions()
        rel_positions = mic_positions - mic_positions[reference_channel]
        self.register_buffer("rel_positions", rel_positions, persistent=False)
        self.register_buffer(
            "frequency_hz",
            torch.fft.rfftfreq(stft_length, d=1.0 / sample_rate),
            persistent=False,
        )

    @property
    def output_channels(self) -> int:
        """返回 beam 特征的通道数。"""
        return 2

    def forward(
        self,
        noisy_stft: torch.Tensor,
        target_dirs: torch.Tensor,
    ) -> torch.Tensor:
        """根据目标 DOA 对六通道复谱进行延迟求和并返回 [B, 2, F, T]。"""
        if noisy_stft.ndim != 4 or not torch.is_complex(noisy_stft):
            raise ValueError("noisy_stft 必须为复数 [B, 6, F, T]")
        n_batch, n_channels, n_freq, _ = noisy_stft.shape
        if n_channels != 6:
            raise ValueError(f"DASBeamFeature 需要 6 个通道，当前为 {n_channels}")
        if n_freq != self.frequency_hz.shape[0]:
            raise ValueError(
                f"STFT 频率维不匹配，期望 {self.frequency_hz.shape[0]}，当前为 {n_freq}"
            )

        target_dirs = _validate_target_dirs(
            target_dirs,
            batch_size=n_batch,
            device=noisy_stft.device,
            dtype=noisy_stft.real.dtype,
        )
        azimuth = target_dirs * (math.pi / 180.0)
        direction = torch.stack(
            (
                torch.sin(azimuth),
                torch.cos(azimuth),
                torch.zeros_like(azimuth),
            ),
            dim=-1,
        )

        rel_positions = self.rel_positions.to(
            device=noisy_stft.device,
            dtype=direction.dtype,
        )
        delays = -torch.matmul(direction, rel_positions.transpose(0, 1))
        delays = delays / self.sound_speed
        frequency_hz = self.frequency_hz.to(
            device=noisy_stft.device,
            dtype=delays.dtype,
        )
        phase = 2.0 * math.pi * delays.unsqueeze(-1) * frequency_hz
        steering = torch.complex(torch.cos(phase), torch.sin(phase))
        beam = (noisy_stft * steering.unsqueeze(-1)).mean(dim=1)
        return torch.stack((beam.real, beam.imag), dim=1)


class PhaseDistanceFeature(nn.Module):
    """计算六个相邻麦克风对的目标 DOA 相位一致性特征。"""

    def __init__(
        self,
        stft_length: int,
        sample_rate: int = 16000,
        sound_speed: float = 343.0,
        eps: float = 1.0e-8,
    ):
        """初始化相位距离特征的阵列与传播参数。"""
        super().__init__()
        if stft_length <= 0:
            raise ValueError(f"stft_length 必须为正数，当前为 {stft_length}")
        if sample_rate <= 0:
            raise ValueError(f"sample_rate 必须为正数，当前为 {sample_rate}")
        if sound_speed <= 0:
            raise ValueError(f"sound_speed 必须为正数，当前为 {sound_speed}")
        if eps <= 0:
            raise ValueError(f"eps 必须为正数，当前为 {eps}")

        self.sample_rate = sample_rate
        self.sound_speed = sound_speed
        self.eps = eps

        self.register_buffer(
            "mic_positions",
            _six_mic_positions(),
            persistent=False,
        )
        pair_first = torch.arange(6, dtype=torch.long)
        pair_second = torch.remainder(pair_first + 1, 6)
        self.register_buffer("pair_first", pair_first, persistent=False)
        self.register_buffer("pair_second", pair_second, persistent=False)
        self.register_buffer(
            "frequency_hz",
            torch.fft.rfftfreq(stft_length, d=1.0 / sample_rate),
            persistent=False,
        )

    @property
    def output_channels(self) -> int:
        """返回相邻麦克风对的数量。"""
        return 6

    def forward(
        self,
        noisy_stft: torch.Tensor,
        target_dirs: torch.Tensor,
    ) -> torch.Tensor:
        """返回观测 IPD 与目标理论 IPD 的余弦一致性 [B, 6, F, T]。"""
        if noisy_stft.ndim != 4 or not torch.is_complex(noisy_stft):
            raise ValueError("noisy_stft 必须为复数 [B, 6, F, T]")
        n_batch, n_channels, n_freq, _ = noisy_stft.shape
        if n_channels != 6:
            raise ValueError(
                f"PhaseDistanceFeature 需要 6 个通道，当前为 {n_channels}"
            )
        if n_freq != self.frequency_hz.shape[0]:
            raise ValueError(
                f"STFT 频率维不匹配，期望 {self.frequency_hz.shape[0]}，当前为 {n_freq}"
            )

        target_dirs = _validate_target_dirs(
            target_dirs,
            batch_size=n_batch,
            device=noisy_stft.device,
            dtype=noisy_stft.real.dtype,
        )
        azimuth = target_dirs * (math.pi / 180.0)
        direction = torch.stack(
            (
                torch.sin(azimuth),
                torch.cos(azimuth),
                torch.zeros_like(azimuth),
            ),
            dim=-1,
        )

        mic_positions = self.mic_positions.to(
            device=noisy_stft.device,
            dtype=direction.dtype,
        )
        pair_first = self.pair_first.to(device=noisy_stft.device)
        pair_second = self.pair_second.to(device=noisy_stft.device)
        delays = -torch.matmul(direction, mic_positions.transpose(0, 1))
        delays = delays / self.sound_speed
        delta_tau = delays.index_select(1, pair_first) - delays.index_select(
            1, pair_second
        )

        first = noisy_stft.index_select(1, pair_first)
        second = noisy_stft.index_select(1, pair_second)
        cross_spectrum = first * torch.conj(second)
        phat = cross_spectrum / (torch.abs(cross_spectrum) + self.eps)

        frequency_hz = self.frequency_hz.to(
            device=noisy_stft.device,
            dtype=delta_tau.dtype,
        )
        phase = 2.0 * math.pi * delta_tau.unsqueeze(-1) * frequency_hz
        steering = torch.complex(torch.cos(phase), torch.sin(phase))
        return torch.real(phat * steering.unsqueeze(-1))


class FTJNF(nn.Module):
    """沿频率轴和时间轴依次建模的双向 LSTM JNF 主干。"""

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
        if n_lstm_hidden1 <= 0 or n_lstm_hidden2 <= 0:
            raise ValueError("LSTM 隐藏维度必须为正数")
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
        """将 [B, C, F, T] 融合特征映射为两通道压缩 CRM。"""
        if fused_feature.ndim != 4 or fused_feature.shape[1] != self.input_dim:
            raise ValueError(
                "fused_feature 必须为 [B, input_dim, F, T]，且 "
                f"input_dim={self.input_dim}，当前为 {tuple(fused_feature.shape)}"
            )

        n_batch, _, n_freq, n_times = fused_feature.shape
        x = fused_feature.permute(2, 0, 3, 1).reshape(
            n_freq,
            n_batch * n_times,
            self.input_dim,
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


class CORE(nn.Module):
    """组装原始频谱与 DOA 特征双分支的 FT-JNF 增强模型。

    音频配置可按位置传入，其余配置按功能分组并使用关键字参数。

    输入参数:
        noisy_td: [B, 6, samples] 的六通道时域波形。
        target_dirs: [B] 的水平面目标方位角，单位为度；DOA 分支关闭时可为 None。
    输出:
        [B, samples] 的参考通道增强波形。
    """

    def __init__(
        self,
        # 音频输入与 STFT
        stft_length: int = 512,
        stft_shift: int = 256,
        sample_rate: int = 16000,
        n_channels: int = 6,
        *,

        # 粗提取器（CE）分支
        use_spectral_branch: bool = True,
        use_doa_branch: bool = True,
        doa_feature_type: str = "beam",

        # 精细增强器（FE）
        fe_projection_dim: int | None = 128,
        ftjnf_n_lstm_hidden1: int = 256,
        ftjnf_n_lstm_hidden2: int = 128,
        ftjnf_dropout: float = 0.0,
    ):
        """按功能分组初始化 CORE-DSE，网络配置使用关键字参数。

        音频输入与 STFT:
            stft_length: STFT 窗长和 FFT 点数。
            stft_shift: STFT 帧移。
            sample_rate: 输入波形采样率，用于方向特征计算。
            n_channels: 输入麦克风通道数。

        粗提取器（CE）分支:
            use_spectral_branch: 是否启用频谱分支。
            use_doa_branch: 是否启用几何 DOA 特征分支。
            doa_feature_type: 几何特征类型，可选 beam 或 phase_distance。

        精细增强器（FE）:
            fe_projection_dim: FE 输入投影维度，None 表示不使用投影。
            ftjnf_n_lstm_hidden1: FE 频率轴双向 LSTM 的单向隐藏维度。
            ftjnf_n_lstm_hidden2: FE 时间轴双向 LSTM 的单向隐藏维度。
            ftjnf_dropout: FE 两层 LSTM 输出后的丢弃概率。
        """
        super().__init__()
        if stft_length <= 0:
            raise ValueError(f"stft_length 必须为正数，当前为 {stft_length}")
        if stft_shift <= 0:
            raise ValueError(f"stft_shift 必须为正数，当前为 {stft_shift}")
        if sample_rate <= 0:
            raise ValueError(f"sample_rate 必须为正数，当前为 {sample_rate}")
        if n_channels != 6:
            raise ValueError(
                "物理特征消融固定使用六麦水平圆阵，n_channels 必须为 6"
            )
        if not isinstance(use_spectral_branch, bool):
            raise TypeError("use_spectral_branch 必须是 bool")
        if not isinstance(use_doa_branch, bool):
            raise TypeError("use_doa_branch 必须是 bool")
        if not use_spectral_branch and not use_doa_branch:
            raise ValueError("频谱分支和 DOA 分支不能同时关闭")
        if doa_feature_type not in DOA_FEATURE_TYPES:
            raise ValueError(
                f"doa_feature_type 必须是 {DOA_FEATURE_TYPES} 之一，"
                f"当前为 {doa_feature_type!r}"
            )
        if fe_projection_dim is not None and (
            not isinstance(fe_projection_dim, int)
            or isinstance(fe_projection_dim, bool)
            or fe_projection_dim <= 0
        ):
            raise ValueError(
                "fe_projection_dim 必须为正整数或 None，"
                f"当前为 {fe_projection_dim}"
            )

        self.stft_length = stft_length
        self.stft_shift = stft_shift
        self.sample_rate = sample_rate
        self.n_channels = n_channels
        self.use_spectral_branch = use_spectral_branch
        self.use_doa_branch = use_doa_branch
        self.doa_feature_type = doa_feature_type
        self.fe_projection_dim = fe_projection_dim
        self.reference_channel = 0
        self.cirm_K = 10.0
        self.cirm_C = 0.1
        self.register_buffer(
            "window",
            torch.sqrt(torch.hann_window(stft_length)),
        )

        if doa_feature_type == "beam":
            self.doa_feature_encoder = DASBeamFeature(
                stft_length=stft_length,
                sample_rate=sample_rate,
                sound_speed=343.0,
                reference_channel=self.reference_channel,
            )
        else:
            self.doa_feature_encoder = PhaseDistanceFeature(
                stft_length=stft_length,
                sample_rate=sample_rate,
                sound_speed=343.0,
            )

        spectral_feature_channels = 2 * n_channels
        doa_feature_channels = self.doa_feature_encoder.output_channels
        self.feature_fusion_output_dim = 0
        if use_spectral_branch:
            self.feature_fusion_output_dim += spectral_feature_channels
        if use_doa_branch:
            self.feature_fusion_output_dim += doa_feature_channels

        self.fe_input_dim = (
            fe_projection_dim
            if fe_projection_dim is not None
            else self.feature_fusion_output_dim
        )
        self.fe_input_projection = None
        if fe_projection_dim is not None:
            self.fe_input_projection = nn.Conv2d(
                self.feature_fusion_output_dim,
                fe_projection_dim,
                kernel_size=1,
            )
        self.ftjnf_n_lstm_hidden1 = ftjnf_n_lstm_hidden1
        self.ftjnf_n_lstm_hidden2 = ftjnf_n_lstm_hidden2
        self.ftjnf_dropout = ftjnf_dropout
        self.ft_jnf = FTJNF(
            input_dim=self.fe_input_dim,
            n_lstm_hidden1=ftjnf_n_lstm_hidden1,
            n_lstm_hidden2=ftjnf_n_lstm_hidden2,
            dropout=ftjnf_dropout,
        )

    def _get_stft(self, td_signal: torch.Tensor) -> torch.Tensor:
        """将 [B, 6, samples] 时域信号转换为 [B, 6, F, T] 复数 STFT。"""
        if td_signal.ndim != 3:
            raise ValueError("noisy_td 必须为 [B, 6, samples]")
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
        """将参考通道复数 STFT 恢复为指定长度的时域波形。"""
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
        """将两通道压缩 CRM 恢复为复数掩码。"""
        compressed_mask = real_mask[:, 0, ...] + 1j * real_mask[:, 1, ...]
        return (-1 / self.cirm_C) * torch.log(
            (self.cirm_K - self.cirm_K * compressed_mask)
            / (self.cirm_K + self.cirm_K * compressed_mask)
        )

    def _build_fused_feature_from_stft(
        self,
        noisy_stft: torch.Tensor,
        target_dirs: torch.Tensor | None,
    ) -> torch.Tensor:
        """按开关生成并拼接原始频谱和 DOA 时频特征。"""
        branch_outputs = []
        if self.use_spectral_branch:
            branch_outputs.append(
                torch.cat((noisy_stft.real, noisy_stft.imag), dim=1)
            )
        if self.use_doa_branch:
            if target_dirs is None:
                raise ValueError("启用 DOA 分支时必须提供 target_dirs")
            branch_outputs.append(self.doa_feature_encoder(noisy_stft, target_dirs))
        if not branch_outputs:
            raise RuntimeError("前端至少需要一个启用的特征分支")
        return torch.cat(branch_outputs, dim=1)

    def forward(
        self,
        noisy_td: torch.Tensor,
        target_dirs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """执行双分支特征融合、CRM 估计和参考通道波形重建。"""
        original_length = noisy_td.shape[-1]
        noisy_stft = self._get_stft(noisy_td)
        fused_feature = self._build_fused_feature_from_stft(noisy_stft, target_dirs)
        if self.fe_input_projection is not None:
            fused_feature = self.fe_input_projection(fused_feature)
        compressed_mask = self.ft_jnf(fused_feature)
        speech_mask = self._get_complex_masks_from_stacked(compressed_mask)
        estimated_stft = noisy_stft[:, self.reference_channel, ...] * speech_mask
        return self._get_istft(estimated_stft, original_length)

    def extra_repr(self) -> str:
        """返回模型的分支和通道配置。"""
        return (
            f"n_channels={self.n_channels}, "
            f"use_spectral_branch={self.use_spectral_branch}, "
            f"use_doa_branch={self.use_doa_branch}, "
            f"doa_feature_type={self.doa_feature_type!r}, "
            f"feature_fusion_output_dim={self.feature_fusion_output_dim}, "
            f"fe_input_dim={self.fe_input_dim}, "
            f"ftjnf_n_lstm_hidden1={self.ftjnf_n_lstm_hidden1}, "
            f"ftjnf_n_lstm_hidden2={self.ftjnf_n_lstm_hidden2}, "
            f"ftjnf_dropout={self.ftjnf_dropout}"
        )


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


class COREComplexityProfiler:
    """统计 v4 的主干输入投影、FT-JNF 主干和总复杂度。"""

    def __init__(
        self,
        model: CORE,
        n_samples: int = 16000,
        batch_size: int = 1,
    ):
        """配置待统计模型、输入长度及批量大小。"""
        if not isinstance(model, CORE):
            raise TypeError("model 必须是 CORE 实例")
        if n_samples <= 0 or batch_size <= 0:
            raise ValueError("n_samples 和 batch_size 必须为正数")
        self.model = model
        self.batch_size = batch_size
        self.n_freq = model.stft_length // 2 + 1
        self.n_times = n_samples // model.stft_shift + 1

    @staticmethod
    def _profile_module(
        module: nn.Module,
        input_res: tuple[int, ...],
        batch_size: int,
    ) -> tuple[int, int]:
        """使用 ptflops 统计模块，并按 batch 大小缩放 MACs。"""
        from utils.complexity.model_complexity import profile_module_macs

        profiled_module = copy.deepcopy(module).cpu().eval()
        with torch.no_grad():
            macs, params = profile_module_macs(
                profiled_module,
                input_res,
                custom_modules_hooks={},
                as_strings=False,
                print_per_layer_stat=False,
                verbose=False,
                backend_specific_config={"count_functional": False},
            )
        return int(macs * batch_size), int(params)

    def profile(self) -> dict[str, float | int]:
        """统计主干输入投影、FT-JNF 主干及总量。"""
        projection_macs = 0
        projection_params = 0
        if self.model.fe_input_projection is not None:
            projection_macs, projection_params = self._profile_module(
                self.model.fe_input_projection,
                (
                    self.model.fe_input_projection.in_channels,
                    self.n_freq,
                    self.n_times,
                ),
                self.batch_size,
            )

        fe_macs, fe_params = self._profile_module(
            self.model.ft_jnf,
            (self.model.fe_input_dim, self.n_freq, self.n_times),
            self.batch_size,
        )
        feature_fusion_macs = projection_macs
        feature_fusion_params = projection_params
        total_macs = feature_fusion_macs + fe_macs
        total_params = feature_fusion_params + fe_params
        unique_model_params = sum(parameter.numel() for parameter in self.model.parameters() if parameter.requires_grad)
        if total_params != unique_model_params:
            raise RuntimeError("分模块参数量之和与模型唯一可训练参数量不一致")

        return {
            "fe_projection_macs": projection_macs,
            "feature_fusion_macs": feature_fusion_macs,
            "fe_macs": fe_macs,
            "total_macs": total_macs,
            "fe_projection_params": projection_params,
            "feature_fusion_params": feature_fusion_params,
            "fe_params": fe_params,
            "total_params": total_params,
            "feature_fusion_macs_ratio": feature_fusion_macs / total_macs
            if total_macs > 0
            else 0.0,
            "feature_fusion_params_ratio": feature_fusion_params / total_params
            if total_params > 0
            else 0.0,
        }

    def print_report(self) -> dict[str, float | int]:
        """打印各模块的复杂度表并返回原始统计。"""
        stats = self.profile()
        _ComplexityReport.print_breakdown(
            "Feature Fusion Breakdown",
            stats,
            (
                ("FE Input Projection", "fe_projection"),
                ("Feature Fusion", "feature_fusion"),
            ),
            total_key="feature_fusion",
        )
        _ComplexityReport.print_breakdown(
            "Total Complexity (ptflops)",
            stats,
            (("Feature Fusion", "feature_fusion"), ("FE", "fe"), ("Total", "total")),
            total_key="total",
        )
        return stats


if __name__ == "__main__":
    # 修改字典即可控制自检输入与复杂度统计规模。
    args = {
        "seed": 16,  # 自检随机种子。
        "n_samples": 16000,  # 自检音频长度，单位为采样点。
        "batch_size": 1,  # 自检样本数。
        "network_config": {"doa_feature_type": "beam"},  # 模型参数，可切换为 phase_distance。
    }
    torch.manual_seed(args["seed"])
    model = CORE(**args["network_config"]).cpu().eval()
    noisy = torch.randn(args["batch_size"], model.n_channels, args["n_samples"])
    directions = torch.zeros(args["batch_size"])
    with torch.inference_mode():
        output = model(noisy, directions)
    if output.shape != (args["batch_size"], args["n_samples"]) or not torch.isfinite(output).all():
        raise RuntimeError("前向自检失败")
    print(f"输出形状：{tuple(output.shape)}")
    try:
        COREComplexityProfiler(
            model,
            n_samples=args["n_samples"],
            batch_size=args["batch_size"],
        ).print_report()
    except ImportError as error:
        print(error)
