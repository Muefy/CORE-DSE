"""实现共享的 DOA 向量编码和六麦圆阵定向时频特征。"""

import math

import torch
from torch import nn


CONDITION_ENCODING_TYPES = ("one_hot", "complex_exp", "fourier", "spherical_harmonic")
DOA_FEATURE_TYPES = ("beam", "phase_distance")


def _validate_planar_target_dirs(target_dirs: torch.Tensor) -> torch.Tensor:
    """校验水平面 [B] DOA，并返回规范化到一周内的方位角。"""
    if not isinstance(target_dirs, torch.Tensor):
        raise TypeError("target_dirs 必须是 torch.Tensor")
    if target_dirs.ndim != 1:
        raise ValueError(
            "one_hot、complex_exp 和 fourier 仅支持 [B] 水平面 DOA，"
            f"当前形状为 {tuple(target_dirs.shape)}"
        )
    azimuth_deg = target_dirs.float()
    if azimuth_deg.numel() == 0:
        raise ValueError("target_dirs 的 batch 维不能为空")
    if not torch.isfinite(azimuth_deg).all():
        raise ValueError("target_dirs 的方位角不能包含 NaN 或 Inf")
    return torch.remainder(azimuth_deg, 360.0)


class _OneHotEncoder(nn.Module):
    """将水平面 DOA 量化为等间隔方向类别的 one-hot 向量。

    参数:
        num_classes: 一周内划分的方向类别数。
    """

    def __init__(self, num_classes: int = 360):
        """初始化水平方位角类别数量。"""
        super().__init__()
        if (
            not isinstance(num_classes, int)
            or isinstance(num_classes, bool)
            or num_classes <= 0
        ):
            raise ValueError(f"num_classes 必须为正整数，当前为 {num_classes}")
        self.num_classes = num_classes
        self.output_dim = num_classes

    def forward(self, target_dirs: torch.Tensor) -> torch.Tensor:
        """将 [B] 方位角编码为 [B, num_classes] one-hot 特征。"""
        azimuth_deg = _validate_planar_target_dirs(target_dirs)
        direction_indices = torch.round(azimuth_deg * self.num_classes / 360.0).long()
        direction_indices = torch.remainder(
            direction_indices,
            self.num_classes,
        )
        return torch.nn.functional.one_hot(
            direction_indices,
            self.num_classes,
        ).float()


class _ComplexExponentialEncoder(nn.Module):
    """使用 STFT 数字频率生成水平面 DOA 的复指数编码。

    参数:
        stft_length: 编码频率网格对应的 STFT 点数。
        sample_rate: 编码频率网格对应的采样率。
    """

    def __init__(self, stft_length: int = 512, sample_rate: int = 16000):
        """初始化复指数方向编码的频率和阵列参数。"""
        super().__init__()
        if stft_length <= 0:
            raise ValueError(f"stft_length 必须为正数，当前为 {stft_length}")
        if sample_rate <= 0:
            raise ValueError(f"sample_rate 必须为正数，当前为 {sample_rate}")
        self.output_dim = 2 * (stft_length // 2 + 1)
        frequency_hz = torch.fft.rfftfreq(
            stft_length,
            d=1.0 / float(sample_rate),
        )
        self.register_buffer(
            "digital_frequency_cycles",
            frequency_hz / float(sample_rate),
            persistent=False,
        )

    def forward(self, target_dirs: torch.Tensor) -> torch.Tensor:
        """将 [B] 方位角编码为复指数的实部和虚部拼接。"""
        azimuth_deg = _validate_planar_target_dirs(target_dirs)
        theta_cycles = azimuth_deg / 360.0
        phase = (
            2.0 * math.pi * theta_cycles.unsqueeze(-1) * self.digital_frequency_cycles
        )
        return torch.cat((torch.cos(phase), torch.sin(phase)), dim=-1)


class _FourierEncoder(nn.Module):
    """使用前 K 阶正余弦函数生成水平面 DOA 的 Fourier 编码。

    参数:
        fourier_order: Fourier 编码采用的最高展开阶数。
    """

    def __init__(self, fourier_order: int = 16):
        """初始化傅里叶方向编码阶数。"""
        super().__init__()
        if (
            not isinstance(fourier_order, int)
            or isinstance(fourier_order, bool)
            or fourier_order <= 0
        ):
            raise ValueError(f"fourier_order 必须为正整数，当前为 {fourier_order}")
        self.fourier_order = fourier_order
        self.output_dim = 2 * fourier_order
        self.register_buffer(
            "fourier_orders",
            torch.arange(1, fourier_order + 1, dtype=torch.float32),
            persistent=False,
        )

    def forward(self, target_dirs: torch.Tensor) -> torch.Tensor:
        """将 [B] 方位角编码为 [B, 2K] Fourier 周期特征。"""
        azimuth_deg = _validate_planar_target_dirs(target_dirs)
        theta_cycles = azimuth_deg / 360.0
        phase = 2.0 * math.pi * theta_cycles.unsqueeze(-1) * self.fourier_orders
        return torch.cat((torch.cos(phase), torch.sin(phase)), dim=-1)


class SphericalHarmonicEncoder(nn.Module):
    """将一维或二维 DOA 编码为复球谐系数的实值堆叠。"""

    def __init__(self, spherical_order: int = 5):
        """初始化球谐方向编码阶数和输出维度。"""
        super().__init__()
        if spherical_order < 0:
            raise ValueError(
                f"spherical_order 必须为非负整数，当前为 {spherical_order}"
            )

        self.spherical_order = spherical_order
        self.output_dim = 2 * (spherical_order + 1) ** 2

    def _associated_legendre(
        self,
        degree: int,
        order: int,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """递推计算给定阶数的缔合勒让德多项式。"""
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

        p_lm2 = p_mm
        p_lm1 = p_mmp1
        for current_degree in range(order + 2, degree + 1):
            p_lm = (
                (2 * current_degree - 1) * x * p_lm1
                - (current_degree + order - 1) * p_lm2
            ) / (current_degree - order)
            p_lm2 = p_lm1
            p_lm1 = p_lm
        return p_lm1

    def _positive_spherical_harmonic(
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
            - math.log(4.0 * math.pi)
            + math.lgamma(degree - order + 1)
            - math.lgamma(degree + order + 1)
        )
        norm = math.exp(0.5 * log_norm)
        phase = order * azimuth_rad
        return (
            norm * legendre * torch.cos(phase),
            norm * legendre * torch.sin(phase),
        )

    def _split_target_dirs(
        self,
        target_dirs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """解析 [B] 或 [B, 2] 形式的方位角和俯仰角。"""
        if not isinstance(target_dirs, torch.Tensor):
            raise TypeError("target_dirs 必须是 torch.Tensor")
        if target_dirs.ndim == 1:
            azimuth_deg = target_dirs.float()
            elevation_deg = torch.zeros_like(azimuth_deg)
        elif target_dirs.ndim == 2 and target_dirs.shape[1] == 2:
            azimuth_deg = target_dirs[:, 0].float()
            elevation_deg = target_dirs[:, 1].float()
        else:
            raise ValueError(
                "target_dirs 必须为 [B] 或 [B, 2]，"
                f"当前形状为 {tuple(target_dirs.shape)}"
            )

        if azimuth_deg.numel() == 0:
            raise ValueError("target_dirs 的 batch 维不能为空")
        if (
            not torch.isfinite(azimuth_deg).all()
            or not torch.isfinite(elevation_deg).all()
        ):
            raise ValueError("target_dirs 不能包含 NaN 或 Inf")
        if torch.any((elevation_deg < -90.0) | (elevation_deg > 90.0)):
            raise ValueError("目标俯仰角必须位于 [-90, 90] 度")

        return torch.remainder(azimuth_deg, 360.0), elevation_deg

    def forward(self, target_dirs: torch.Tensor) -> torch.Tensor:
        """输出 [B, 2 * (spherical_order + 1)^2] 球谐条件特征。"""
        azimuth_deg, elevation_deg = self._split_target_dirs(target_dirs)
        azimuth_rad = azimuth_deg * (math.pi / 180.0)
        elevation_rad = elevation_deg * (math.pi / 180.0)
        cos_colatitude = torch.sin(elevation_rad).clamp(-1.0, 1.0)

        real_parts = []
        imag_parts = []
        for degree in range(self.spherical_order + 1):
            for order in range(-degree, degree + 1):
                abs_order = abs(order)
                real, imag = self._positive_spherical_harmonic(
                    degree,
                    abs_order,
                    cos_colatitude,
                    azimuth_rad,
                )
                if order < 0:
                    sign = -1.0 if abs_order % 2 else 1.0
                    real = sign * real
                    imag = -sign * imag
                real_parts.append(real)
                imag_parts.append(imag)

        return torch.cat(
            (torch.stack(real_parts, dim=-1), torch.stack(imag_parts, dim=-1)),
            dim=-1,
        )


class ConditionEncoder(nn.Module):
    """将原始 DOA 转换为供 CE 分支使用的多类型条件特征。

    参数:
        encoding_type: 条件编码类型，支持 one-hot、复指数、Fourier 和球谐。
        one_hot_num_classes: one-hot 编码的方向类别数。
        fourier_order: Fourier 编码采用的最高展开阶数。
        spherical_order: 球谐编码阶数，默认 5 阶，对应 72 维输出。
        stft_length: 复指数编码使用的 STFT 点数。
        sample_rate: 复指数编码使用的采样率。
    """

    def __init__(
        self,
        encoding_type: str = "spherical_harmonic",
        one_hot_num_classes: int = 360,
        fourier_order: int = 16,
        spherical_order: int = 5,
        stft_length: int = 512,
        sample_rate: int = 16000,
    ):
        """按所选方式创建方向条件编码器。"""
        super().__init__()
        if encoding_type not in CONDITION_ENCODING_TYPES:
            raise ValueError(
                f"encoding_type 必须是 {CONDITION_ENCODING_TYPES} 之一，"
                f"当前为 {encoding_type!r}"
            )

        if encoding_type == "one_hot":
            self.encoder = _OneHotEncoder(
                num_classes=one_hot_num_classes,
            )
        elif encoding_type == "complex_exp":
            self.encoder = _ComplexExponentialEncoder(
                stft_length=stft_length,
                sample_rate=sample_rate,
            )
        elif encoding_type == "fourier":
            self.encoder = _FourierEncoder(
                fourier_order=fourier_order,
            )
        else:
            self.encoder = SphericalHarmonicEncoder(
                spherical_order=spherical_order,
            )
        self.output_dim = self.encoder.output_dim

    def forward(self, target_dirs: torch.Tensor) -> torch.Tensor:
        """按所选编码类型处理 DOA，并返回 [B, output_dim] 条件特征。"""
        return self.encoder(target_dirs)


class SphericalHarmonicConditionEncoder(nn.Module):
    """将原始 DOA 转换为供 CE 分支使用的全局条件特征。

    参数:
        spherical_order: 球谐编码阶数，默认 5 阶，对应 72 维输出。
        encoding_type: 条件编码类型，当前仅支持 ``spherical_harmonic``。
    """

    def __init__(
        self,
        spherical_order: int = 5,
        encoding_type: str = "spherical_harmonic",
    ):
        """按所选方式创建方向条件编码器。"""
        super().__init__()
        if encoding_type != "spherical_harmonic":
            raise ValueError(
                "encoding_type 必须是 spherical_harmonic，"
                f"当前为 {encoding_type!r}"
            )

        self.encoder = SphericalHarmonicEncoder(spherical_order=spherical_order)
        self.output_dim = self.encoder.output_dim

    def forward(self, target_dirs: torch.Tensor) -> torch.Tensor:
        """编码 [B] 或 [B, 2] DOA，返回 [B, output_dim] 条件特征。"""
        return self.encoder(target_dirs)


class PrevalidatedSphericalHarmonicEncoder(SphericalHarmonicEncoder):
    """接收已由 SCFusion 或 SoundCompass 入口校验的方向张量。"""

    def __init__(self, spherical_order: int = 5):
        """初始化球谐阶数并保持整型约束。"""
        if not isinstance(spherical_order, int) or spherical_order < 0:
            raise ValueError("spherical_order 必须为非负整数")
        super().__init__(spherical_order)

    def _split_target_dirs(self, target_dirs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """沿用模型入口校验后的方位角和俯仰角表示。"""
        if target_dirs.ndim == 1:
            target_dirs = target_dirs[:, None]
        azimuth_deg = torch.remainder(target_dirs[:, 0].float(), 360.0)
        elevation_deg = (
            target_dirs[:, 1].float()
            if target_dirs.shape[1] == 2
            else torch.zeros_like(azimuth_deg)
        )
        return azimuth_deg, elevation_deg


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
