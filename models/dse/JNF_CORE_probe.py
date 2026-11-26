"""JNF Probe 模型，支持 FT-JNF 配置、LGM 卷积与分组重排及 CE 特征、TF-GCA 门控和 CRM 观测。
频谱输入支持 multi_ri、ref_ri 和 ref_mag，分别对应多麦实虚部、参考麦实虚部和参考麦幅度。
条件融合支持 tf_gca、film、concat、multiply（逐通道相乘）及 scale（全局标量缩放与偏移）。
"""

import copy
import math
import sys
from pathlib import Path

import torch
from torch import nn

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


SPECTRAL_INPUT_TYPES = ("multi_ri", "ref_ri", "ref_mag")
CONDITION_ENCODING_TYPES = ("one_hot", "complex_exp", "fourier", "spherical_harmonic")
CONDITION_FUSION_TYPES = ("concat", "multiply", "scale", "film", "tf_gca")
TF_GCA_MODES = (
    "standard_folded",
    "standard_explicit",
    "swapped_explicit",
    "swapped_folded",
)
LGM_CONV_MODES = (
    "SwiGLU",
    "T-GConv",
    "F-GConv",
    "TF-DPGConv",
    "FT-DPGConv",
    "2D-GConv",
)


def _validate_ffn_multiplier(ffn_multiplier: float) -> float:
    """校验并规范化 LGM 的隐藏通道扩张比例。"""
    if (
        not isinstance(ffn_multiplier, (int, float))
        or isinstance(ffn_multiplier, bool)
        or not math.isfinite(float(ffn_multiplier))
        or ffn_multiplier <= 0
    ):
        raise ValueError(
            "ffn_multiplier 必须为有限正数，"
            f"当前为 {ffn_multiplier}"
        )
    return float(ffn_multiplier)


def _channel_layer_norm(x: torch.Tensor, norm: nn.LayerNorm) -> torch.Tensor:
    """对 [B, C, F, T] 张量的通道维应用 LayerNorm。"""
    return norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()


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


class FiLM(nn.Module):
    """使用方向条件逐通道调制 [B, C, F, T] 主特征。

    参数:
        hidden_dim: 主特征通道数，对应输入 [B, C, F, T] 中的 C。
        condition_dim: 已编码方向条件的特征维度。
        dropout: 调制输出的丢弃概率。

    说明:
        缩放和偏移投影均采用零初始化，因此 dropout 为 0 时初始输出与
        输入完全一致，便于稳定替换 TF-GCA。
    """

    def __init__(
        self,
        hidden_dim: int,
        condition_dim: int,
        dropout: float = 0.0,
    ):
        """初始化方向条件控制的特征缩放与偏移模块。"""
        super().__init__()
        if hidden_dim <= 0 or condition_dim <= 0:
            raise ValueError("hidden_dim 和 condition_dim 必须为正数")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError(f"dropout 必须位于 [0, 1]，当前为 {dropout}")

        self.hidden_dim = hidden_dim
        self.condition_dim = condition_dim
        self.condition_norm = nn.LayerNorm(condition_dim)
        self.scale_projection = nn.Linear(condition_dim, hidden_dim)
        self.shift_projection = nn.Linear(condition_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

        # 恒等初始化避免新条件层在训练开始时破坏主特征。
        nn.init.zeros_(self.scale_projection.weight)
        nn.init.zeros_(self.scale_projection.bias)
        nn.init.zeros_(self.shift_projection.weight)
        nn.init.zeros_(self.shift_projection.bias)

    def forward(
        self,
        main_feature: torch.Tensor,
        condition_feature: torch.Tensor,
    ) -> torch.Tensor:
        """根据 [B, condition_dim] 条件生成逐通道缩放与偏移。"""
        condition = self.condition_norm(condition_feature)
        scale = 1.0 + self.scale_projection(condition)
        shift = self.shift_projection(condition)
        output = scale[:, :, None, None] * main_feature + shift[:, :, None, None]
        return self.dropout(output)

    def extra_repr(self) -> str:
        """返回 FiLM 的主要维度配置。"""
        return f"hidden_dim={self.hidden_dim}, " f"condition_dim={self.condition_dim}"


class Multiply(nn.Module):
    """根据方向条件对 [B, C, F, T] 主特征进行逐通道乘法调制。

    参数:
        hidden_dim: 主特征通道数 C。
        condition_dim: 输入 [B, condition_dim] 方向条件的维度。
        dropout: 调制输出的丢弃概率。

    说明:
        条件经 LayerNorm 和线性投影生成 C 个系数，沿 F、T 广播。
        投影采用零初始化，系数为 1 加投影输出，不包含偏移项。
    """

    def __init__(
        self,
        hidden_dim: int,
        condition_dim: int,
        dropout: float = 0.0,
    ):
        """初始化方向条件的逐通道乘法投影。"""
        super().__init__()
        if hidden_dim <= 0 or condition_dim <= 0:
            raise ValueError("hidden_dim 和 condition_dim 必须为正数")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError(f"dropout 必须位于 [0, 1]，当前为 {dropout}")

        self.hidden_dim = hidden_dim
        self.condition_dim = condition_dim
        self.condition_norm = nn.LayerNorm(condition_dim)
        self.scale_projection = nn.Linear(condition_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

        # 恒等初始化与 FiLM 保持一致，稳定初始主特征尺度。
        nn.init.zeros_(self.scale_projection.weight)
        nn.init.zeros_(self.scale_projection.bias)

    def forward(
        self,
        main_feature: torch.Tensor,
        condition_feature: torch.Tensor,
    ) -> torch.Tensor:
        """生成 [B, C] 乘法系数，并在全部时频点共享。"""
        condition = self.condition_norm(condition_feature)
        scale = 1.0 + self.scale_projection(condition)
        return self.dropout(scale[:, :, None, None] * main_feature)

    def extra_repr(self) -> str:
        """返回逐通道乘法调制的维度配置。"""
        return f"hidden_dim={self.hidden_dim}, condition_dim={self.condition_dim}"


class Scale(nn.Module):
    """根据方向条件对 [B, C, F, T] 主特征进行全局标量仿射调制。

    参数:
        hidden_dim: 主特征通道数 C。
        condition_dim: 输入 [B, condition_dim] 方向条件的维度。
        dropout: 调制输出的丢弃概率。

    说明:
        条件经 LayerNorm 和共享线性投影生成两个标量，分别控制缩放与偏移，
        同一样本的全部通道和时频点共享；零初始化投影使初始变换为恒等映射。
    """

    def __init__(
        self,
        hidden_dim: int,
        condition_dim: int,
        dropout: float = 0.0,
    ):
        """初始化每个样本共享的方向缩放与偏移投影。"""
        super().__init__()
        if hidden_dim <= 0 or condition_dim <= 0:
            raise ValueError("hidden_dim 和 condition_dim 必须为正数")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError(f"dropout 必须位于 [0, 1]，当前为 {dropout}")

        self.hidden_dim = hidden_dim
        self.condition_dim = condition_dim
        self.condition_norm = nn.LayerNorm(condition_dim)
        self.affine_projection = nn.Linear(condition_dim, 2)
        self.dropout = nn.Dropout(dropout)

        # 两个投影输出依次为缩放增量和偏移量。
        nn.init.zeros_(self.affine_projection.weight)
        nn.init.zeros_(self.affine_projection.bias)

    def forward(
        self,
        main_feature: torch.Tensor,
        condition_feature: torch.Tensor,
    ) -> torch.Tensor:
        """将每样本两个标量广播到 C、F、T 维后执行仿射调制。"""
        condition = self.condition_norm(condition_feature)
        affine = self.affine_projection(condition)
        scale = 1.0 + affine[:, 0, None, None, None]
        shift = affine[:, 1, None, None, None]
        return self.dropout(scale * main_feature + shift)

    def extra_repr(self) -> str:
        """返回全局标量调制的维度配置。"""
        return f"hidden_dim={self.hidden_dim}, condition_dim={self.condition_dim}"


class TFGCA(nn.Module):
    """支持三种 Q/K/V 计算方式的时频点级门控交叉注意力（TF-GCA）。

    TF-GCA 的全称为 Time-Frequency Bin-Wise Gated Cross-Attention。

    ``standard_folded`` 和 ``standard_explicit`` 均使用主特征作为 Query、
    方向条件作为 Key/Value；``swapped_explicit`` 和 ``swapped_folded``
    使用方向条件作为 Query、主特征作为 Key/Value。名称后缀表示投影采用
    显式计算还是可等价合并的折叠计算。

    参数:
        hidden_dim: 主特征通道数 C，也是注意力的总投影维数。
        condition_dim: 已编码 DOA 条件特征维度 C_cond。
        mode: TF-GCA 计算模式。
        num_heads: 门控注意力头数，hidden_dim 必须能被其整除。
        dropout: 注意力输出投影后的丢弃概率。
        norm_eps: 子模块 LayerNorm 的数值稳定项。
        bias: Linear 和 Conv2d 投影是否使用偏置。
    """

    def __init__(
        self,
        hidden_dim: int,
        condition_dim: int,
        mode: str = "standard_folded",
        num_heads: int = 4,
        dropout: float = 0.0,
        norm_eps: float = 1.0e-5,
        bias: bool = True,
    ):
        """初始化条件交叉注意力的投影与门控参数。"""
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim 必须为正数，当前为 {hidden_dim}")
        if condition_dim <= 0:
            raise ValueError(f"condition_dim 必须为正数，当前为 {condition_dim}")
        if mode not in TF_GCA_MODES:
            raise ValueError(f"mode 必须是 {TF_GCA_MODES} 之一，当前为 {mode!r}")
        if num_heads <= 0:
            raise ValueError(f"num_heads 必须为正数，当前为 {num_heads}")
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) 必须能被 num_heads ({num_heads}) 整除"
            )
        if not 0.0 <= dropout <= 1.0:
            raise ValueError(f"dropout 必须位于 [0, 1]，当前为 {dropout}")
        if norm_eps <= 0:
            raise ValueError(f"norm_eps 必须为正数，当前为 {norm_eps}")

        self.hidden_dim = hidden_dim
        self.condition_dim = condition_dim
        self.mode = mode
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim**-0.5

        self.feature_norm = nn.LayerNorm(hidden_dim, eps=norm_eps)
        self.condition_norm = nn.LayerNorm(condition_dim, eps=norm_eps)
        if mode.startswith("swapped_"):
            self.query_projection = nn.Linear(
                condition_dim,
                hidden_dim,
                bias=bias,
            )
            self.key_projection = nn.Conv2d(
                hidden_dim,
                hidden_dim,
                kernel_size=1,
                bias=bias,
            )
            self.value_projection = nn.Conv2d(
                hidden_dim,
                hidden_dim,
                kernel_size=1,
                bias=bias,
            )
        else:
            self.query_projection = nn.Conv2d(
                hidden_dim,
                hidden_dim,
                kernel_size=1,
                bias=bias,
            )
            self.key_projection = nn.Linear(
                condition_dim,
                hidden_dim,
                bias=bias,
            )
            self.value_projection = nn.Linear(
                condition_dim,
                hidden_dim,
                bias=bias,
            )
        self.gate_activation = nn.Sigmoid()
        self.output_projection = nn.Conv2d(
            hidden_dim,
            hidden_dim,
            kernel_size=1,
            bias=bias,
        )
        self.output_dropout = nn.Dropout(dropout)
        # 观测缓存不属于参数或持久 buffer，不进入 state_dict。
        self.capture_gate = False
        self.last_gates = None

    def _record_gate(
        self,
        gates: torch.Tensor,
    ) -> None:
        """在推理观测开启时仅缓存 [B, H, F, T] 的激活后 gate。"""
        if not self.capture_gate:
            return
        if gates.ndim != 4:
            raise RuntimeError(
                "TF-GCA gate 在记录前必须整理为 [B, H, F, T]，"
                f"当前为 gates={tuple(gates.shape)}"
            )
        self.last_gates = gates.detach().float().cpu()


    def _build_standard_dynamic_gate(
        self,
        key_heads: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """将 Query 投影参数与全局 Key 折叠为动态门控权重和偏置。"""
        query_weight = self.query_projection.weight[:, :, 0, 0].reshape(
            self.num_heads,
            self.head_dim,
            self.hidden_dim,
        )
        dynamic_weight = torch.einsum(
            "bhr,hrd->bhd",
            key_heads,
            query_weight,
        )
        if self.query_projection.bias is None:
            dynamic_bias = key_heads.new_zeros(
                key_heads.shape[0],
                self.num_heads,
            )
        else:
            query_bias = self.query_projection.bias.reshape(
                self.num_heads,
                self.head_dim,
            )
            dynamic_bias = torch.einsum(
                "bhr,hr->bh",
                key_heads,
                query_bias,
            )
        return dynamic_weight, dynamic_bias

    def _build_swapped_dynamic_gate(
        self,
        query_heads: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """将全局 Query 与 Key 投影折叠为动态门控权重和偏置。"""
        key_weight = self.key_projection.weight[:, :, 0, 0].reshape(
            self.num_heads,
            self.head_dim,
            self.hidden_dim,
        )
        dynamic_weight = torch.einsum(
            "bhr,hrd->bhd",
            query_heads,
            key_weight,
        )
        if self.key_projection.bias is None:
            dynamic_bias = query_heads.new_zeros(
                query_heads.shape[0],
                self.num_heads,
            )
        else:
            key_bias = self.key_projection.bias.reshape(
                self.num_heads,
                self.head_dim,
            )
            dynamic_bias = torch.einsum(
                "bhr,hr->bh",
                query_heads,
                key_bias,
            )
        return dynamic_weight, dynamic_bias

    def _build_dynamic_output_basis(
        self,
        value_heads: torch.Tensor,
    ) -> torch.Tensor:
        """将全局 Value 与输出投影折叠为每个注意力头的输出基。"""
        output_weight = self.output_projection.weight[:, :, 0, 0].reshape(
            self.hidden_dim,
            self.num_heads,
            self.head_dim,
        )
        return torch.einsum(
            "dhr,bhr->bdh",
            output_weight,
            value_heads,
        )

    def _forward_standard_folded(
        self,
        feature_norm: torch.Tensor,
        condition_norm: torch.Tensor,
    ) -> torch.Tensor:
        """以折叠方式计算特征 Q 与方向 K/V 的门控输出。"""
        n_batch, _, n_freq, n_times = feature_norm.shape
        query_flat = feature_norm.flatten(start_dim=2)
        key_heads = self.key_projection(condition_norm).reshape(
            n_batch,
            self.num_heads,
            self.head_dim,
        )
        value_heads = self.value_projection(condition_norm).reshape(
            n_batch,
            self.num_heads,
            self.head_dim,
        )

        dynamic_gate_weight, dynamic_gate_bias = self._build_standard_dynamic_gate(
            key_heads
        )
        gate_logits = (
            torch.bmm(dynamic_gate_weight, query_flat) + dynamic_gate_bias.unsqueeze(-1)
        ) * self.scale
        gates = self.gate_activation(gate_logits)
        self._record_gate(
            gates.reshape(n_batch, self.num_heads, n_freq, n_times),
        )

        dynamic_output_basis = self._build_dynamic_output_basis(value_heads)
        attention_output = torch.bmm(dynamic_output_basis, gates)
        if self.output_projection.bias is not None:
            attention_output = (
                attention_output + self.output_projection.bias[None, :, None]
            )
        return attention_output.reshape(
            n_batch,
            self.hidden_dim,
            n_freq,
            n_times,
        )

    def _forward_standard_explicit(
        self,
        feature_norm: torch.Tensor,
        condition_norm: torch.Tensor,
    ) -> torch.Tensor:
        """显式构造特征 Q 与方向 K/V，并执行逐时频门控。"""
        n_batch, _, n_freq, n_times = feature_norm.shape
        query_heads = self.query_projection(feature_norm).reshape(
            n_batch,
            self.num_heads,
            self.head_dim,
            n_freq,
            n_times,
        )
        key_heads = self.key_projection(condition_norm).reshape(
            n_batch,
            self.num_heads,
            self.head_dim,
            1,
            1,
        )
        value_heads = self.value_projection(condition_norm).reshape(
            n_batch,
            self.num_heads,
            self.head_dim,
            1,
            1,
        )
        gate_logits = (query_heads * key_heads).sum(dim=2) * self.scale
        gates = self.gate_activation(gate_logits).unsqueeze(2)
        self._record_gate(gates.squeeze(2))
        gated_value = (gates * value_heads).reshape(
            n_batch,
            self.hidden_dim,
            n_freq,
            n_times,
        )
        return self.output_projection(gated_value)

    def _forward_swapped_explicit(
        self,
        feature_norm: torch.Tensor,
        condition_norm: torch.Tensor,
    ) -> torch.Tensor:
        """使用方向 Q 与逐时频特征 K/V 执行门控。"""
        n_batch, _, n_freq, n_times = feature_norm.shape
        query_heads = self.query_projection(condition_norm).reshape(
            n_batch,
            self.num_heads,
            self.head_dim,
            1,
            1,
        )
        key_heads = self.key_projection(feature_norm).reshape(
            n_batch,
            self.num_heads,
            self.head_dim,
            n_freq,
            n_times,
        )
        value_heads = self.value_projection(feature_norm).reshape(
            n_batch,
            self.num_heads,
            self.head_dim,
            n_freq,
            n_times,
        )
        gate_logits = (query_heads * key_heads).sum(dim=2) * self.scale
        gates = self.gate_activation(gate_logits).unsqueeze(2)
        self._record_gate(gates.squeeze(2))
        gated_value = (gates * value_heads).reshape(
            n_batch,
            self.hidden_dim,
            n_freq,
            n_times,
        )
        return self.output_projection(gated_value)

    def _forward_swapped_folded(
        self,
        feature_norm: torch.Tensor,
        condition_norm: torch.Tensor,
    ) -> torch.Tensor:
        """折叠方向 Q 与特征 K，并保留逐时频特征 V 路径。"""
        n_batch, _, n_freq, n_times = feature_norm.shape
        feature_flat = feature_norm.flatten(start_dim=2)
        query_heads = self.query_projection(condition_norm).reshape(
            n_batch,
            self.num_heads,
            self.head_dim,
        )
        dynamic_gate_weight, dynamic_gate_bias = self._build_swapped_dynamic_gate(
            query_heads
        )
        gate_logits = (
            torch.bmm(dynamic_gate_weight, feature_flat)
            + dynamic_gate_bias.unsqueeze(-1)
        ) * self.scale
        gates = self.gate_activation(gate_logits).reshape(
            n_batch,
            self.num_heads,
            1,
            n_freq,
            n_times,
        )
        self._record_gate(
            gates.squeeze(2),
        )

        value_heads = self.value_projection(feature_norm).reshape(
            n_batch,
            self.num_heads,
            self.head_dim,
            n_freq,
            n_times,
        )
        gated_value = (gates * value_heads).reshape(
            n_batch,
            self.hidden_dim,
            n_freq,
            n_times,
        )
        return self.output_projection(gated_value)

    def forward(
        self,
        main_feature: torch.Tensor,
        condition_feature: torch.Tensor,
    ) -> torch.Tensor:
        """使用 [B, C_cond] 条件调制 [B, C, F, T] 主特征。"""
        if main_feature.ndim != 4 or main_feature.shape[1] != self.hidden_dim:
            raise ValueError(
                "main_feature 必须为 [B, C, F, T]，且 "
                f"C={self.hidden_dim}，当前为 {tuple(main_feature.shape)}"
            )
        if (
            condition_feature.ndim != 2
            or condition_feature.shape[1] != self.condition_dim
        ):
            raise ValueError(
                "condition_feature 必须为 [B, C_cond]，且 "
                f"C_cond={self.condition_dim}，当前为 {tuple(condition_feature.shape)}"
            )
        if main_feature.shape[0] != condition_feature.shape[0]:
            raise ValueError("main_feature 与 condition_feature 的 batch 大小不一致")

        feature_norm = _channel_layer_norm(main_feature, self.feature_norm)
        condition_norm = self.condition_norm(condition_feature)
        if self.mode == "standard_folded":
            attention_output = self._forward_standard_folded(
                feature_norm,
                condition_norm,
            )
        elif self.mode == "standard_explicit":
            attention_output = self._forward_standard_explicit(
                feature_norm,
                condition_norm,
            )
        elif self.mode == "swapped_explicit":
            attention_output = self._forward_swapped_explicit(
                feature_norm,
                condition_norm,
            )
        else:
            attention_output = self._forward_swapped_folded(
                feature_norm,
                condition_norm,
            )
        return main_feature + self.output_dropout(attention_output)

    def extra_repr(self) -> str:
        """返回 TF-GCA 的模式和主要维度配置。"""
        return (
            f"hidden_dim={self.hidden_dim}, condition_dim={self.condition_dim}, "
            f"num_heads={self.num_heads}, mode={self.mode!r}"
        )


class LGM(nn.Module):
    """卷积增强的 Swish 门控线性单元（Convolution-Enhanced SwiGLU）。

    参数:
        hidden_dim: 输入和输出特征通道数 C。
        ffn_multiplier: FFN 内部通道相对 hidden_dim 的扩张倍数，可取正小数。
        temporal_kernel_size: 时间轴卷积核大小。
        frequency_kernel_size: 频率轴卷积核大小。
        conv_mode: 局部建模卷积类型。
        conv_groups: 分组数；为 None 时采用 ffn_hidden_dim，实现深度卷积。
        projection_groups: 输入与输出 1x1 投影共用的分组数，1 表示密集投影。
        use_channel_shuffle: 是否在输入投影前执行无参数 Channel Shuffle。
        dropout: 门控乘积后的丢弃概率。
        norm_eps: 子模块 LayerNorm 的数值稳定项。
        bias: Conv2d 投影和分组卷积是否使用偏置。
    """

    def __init__(
        self,
        hidden_dim: int,
        ffn_multiplier: float = 1.0,
        temporal_kernel_size: int = 5,
        frequency_kernel_size: int = 3,
        conv_mode: str = "T-GConv",
        conv_groups: int | None = None,
        projection_groups: int = 1,
        use_channel_shuffle: bool = False,
        dropout: float = 0.0,
        norm_eps: float = 1.0e-5,
        bias: bool = True,
    ):
        """初始化局部门控模块的投影、卷积与残差路径。"""
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim 必须为正数，当前为 {hidden_dim}")
        ffn_multiplier = _validate_ffn_multiplier(ffn_multiplier)
        if conv_mode not in LGM_CONV_MODES:
            raise ValueError(
                f"conv_mode 必须是 {LGM_CONV_MODES} 之一，"
                f"当前为 {conv_mode!r}"
            )
        if not 0.0 <= dropout <= 1.0:
            raise ValueError(f"dropout 必须位于 [0, 1]，当前为 {dropout}")
        if norm_eps <= 0:
            raise ValueError(f"norm_eps 必须为正数，当前为 {norm_eps}")
        if (
            not isinstance(projection_groups, int)
            or isinstance(projection_groups, bool)
            or projection_groups <= 0
        ):
            raise ValueError(
                "projection_groups 必须为正整数，" f"当前为 {projection_groups}"
            )
        if not isinstance(use_channel_shuffle, bool):
            raise TypeError("use_channel_shuffle 必须是 bool")

        self.hidden_dim = hidden_dim
        self.ffn_multiplier = ffn_multiplier
        self.ffn_hidden_dim = max(
            1, int(round(hidden_dim * self.ffn_multiplier))
        )
        self.temporal_kernel_size = temporal_kernel_size
        self.frequency_kernel_size = frequency_kernel_size
        self.conv_mode = conv_mode
        self.projection_groups = projection_groups
        self.use_channel_shuffle = use_channel_shuffle

        if hidden_dim % projection_groups != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) 必须能被 projection_groups "
                f"({projection_groups}) 整除"
            )
        if self.ffn_hidden_dim % projection_groups != 0:
            raise ValueError(
                f"ffn_hidden_dim ({self.ffn_hidden_dim}) 必须能被 "
                f"projection_groups ({projection_groups}) 整除"
            )
        self.group_hidden_dim = self.ffn_hidden_dim // projection_groups
        self.conv_groups = self.ffn_hidden_dim if conv_groups is None else conv_groups
        if self.conv_groups <= 0:
            raise ValueError(f"conv_groups 必须为正数，当前为 {self.conv_groups}")
        if conv_mode != "SwiGLU" and self.ffn_hidden_dim % self.conv_groups != 0:
            raise ValueError(
                f"ffn_hidden_dim ({self.ffn_hidden_dim}) 必须能被 conv_groups "
                f"({self.conv_groups}) 整除"
            )

        temporal_modes = {"T-GConv", "TF-DPGConv", "FT-DPGConv", "2D-GConv"}
        frequency_modes = {"F-GConv", "TF-DPGConv", "FT-DPGConv", "2D-GConv"}
        if conv_mode in temporal_modes and (
            temporal_kernel_size <= 0 or temporal_kernel_size % 2 == 0
        ):
            raise ValueError(
                "temporal_kernel_size 必须为正奇数，" f"当前为 {temporal_kernel_size}"
            )
        if conv_mode in frequency_modes and (
            frequency_kernel_size <= 0 or frequency_kernel_size % 2 == 0
        ):
            raise ValueError(
                "frequency_kernel_size 必须为正奇数，" f"当前为 {frequency_kernel_size}"
            )

        self.norm = nn.LayerNorm(hidden_dim, eps=norm_eps)
        self.input_projection = nn.Conv2d(
            hidden_dim,
            2 * self.ffn_hidden_dim,
            kernel_size=1,
            groups=projection_groups,
            bias=bias,
        )
        self.temporal_group_conv = None
        self.frequency_group_conv = None
        self.group_conv_2d = None

        if conv_mode in {"T-GConv", "TF-DPGConv", "FT-DPGConv"}:
            self.temporal_group_conv = nn.Conv2d(
                self.ffn_hidden_dim,
                self.ffn_hidden_dim,
                kernel_size=(1, temporal_kernel_size),
                padding=(0, temporal_kernel_size // 2),
                groups=self.conv_groups,
                bias=bias,
            )
        if conv_mode in {"F-GConv", "TF-DPGConv", "FT-DPGConv"}:
            self.frequency_group_conv = nn.Conv2d(
                self.ffn_hidden_dim,
                self.ffn_hidden_dim,
                kernel_size=(frequency_kernel_size, 1),
                padding=(frequency_kernel_size // 2, 0),
                groups=self.conv_groups,
                bias=bias,
            )
        if conv_mode == "2D-GConv":
            self.group_conv_2d = nn.Conv2d(
                self.ffn_hidden_dim,
                self.ffn_hidden_dim,
                kernel_size=(frequency_kernel_size, temporal_kernel_size),
                padding=(frequency_kernel_size // 2, temporal_kernel_size // 2),
                groups=self.conv_groups,
                bias=bias,
            )

        self.gate_activation = nn.SiLU()
        self.inner_dropout = nn.Dropout(dropout)
        self.output_projection = nn.Conv2d(
            self.ffn_hidden_dim,
            hidden_dim,
            kernel_size=1,
            groups=projection_groups,
            bias=bias,
        )

    def _apply_content_convolution(self, content: torch.Tensor) -> torch.Tensor:
        """按配置的卷积模式处理 Content 分支。"""
        if self.conv_mode == "T-GConv":
            return self.temporal_group_conv(content)
        if self.conv_mode == "F-GConv":
            return self.frequency_group_conv(content)
        if self.conv_mode == "TF-DPGConv":
            return self.frequency_group_conv(self.temporal_group_conv(content))
        if self.conv_mode == "FT-DPGConv":
            return self.temporal_group_conv(self.frequency_group_conv(content))
        if self.conv_mode == "2D-GConv":
            return self.group_conv_2d(content)
        return content

    @staticmethod
    def _channel_shuffle(x: torch.Tensor, groups: int) -> torch.Tensor:
        """按通道分组重排特征，促进后续分组投影的组间交换。"""
        if groups == 1:
            return x
        n_batch, n_channel, n_freq, n_times = x.shape
        channels_per_group = n_channel // groups
        return (
            x.reshape(n_batch, groups, channels_per_group, n_freq, n_times)
            .transpose(1, 2)
            .contiguous()
            .reshape(n_batch, n_channel, n_freq, n_times)
        )

    def _split_projection(
        self, projected: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """按分组维度拆分输入投影得到 content 与 gate。"""
        if self.projection_groups == 1:
            return projected.chunk(2, dim=1)
        n_batch, _, n_freq, n_times = projected.shape
        grouped = projected.reshape(
            n_batch,
            self.projection_groups,
            2 * self.group_hidden_dim,
            n_freq,
            n_times,
        )
        content = grouped[:, :, : self.group_hidden_dim]
        gate = grouped[:, :, self.group_hidden_dim :]
        return (
            content.reshape(n_batch, self.ffn_hidden_dim, n_freq, n_times),
            gate.reshape(n_batch, self.ffn_hidden_dim, n_freq, n_times),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """处理 [B, C, F, T] 特征并返回同形状的残差输出。"""
        if x.ndim != 4 or x.shape[1] != self.hidden_dim:
            raise ValueError(
                "x 必须为 [B, C, F, T]，且 "
                f"C={self.hidden_dim}，当前为 {tuple(x.shape)}"
            )

        residual = x
        normalized = _channel_layer_norm(x, self.norm)
        if self.use_channel_shuffle:
            normalized = self._channel_shuffle(normalized, self.projection_groups)
        content, gate = self._split_projection(self.input_projection(normalized))
        content = self._apply_content_convolution(content)
        gated_feature = content * self.gate_activation(gate)
        output = self.output_projection(self.inner_dropout(gated_feature))
        return residual + output

    def extra_repr(self) -> str:
        """返回主要卷积配置，便于打印网络结构。"""
        return (
            f"hidden_dim={self.hidden_dim}, ffn_hidden_dim={self.ffn_hidden_dim}, "
            f"conv_mode={self.conv_mode!r}, conv_groups={self.conv_groups}, "
            f"projection_groups={self.projection_groups}, "
            f"channel_shuffle={self.use_channel_shuffle}, "
            f"frequency_kernel_size={self.frequency_kernel_size}, "
            f"temporal_kernel_size={self.temporal_kernel_size}"
        )


class ConditionFusionBlock(nn.Module):
    """由可选条件融合和 LGM 组成的即插即用 条件融合块。

    参数:
        hidden_dim: 主特征通道数，对应输入 [B, C, F, T] 中的 C。
        condition_dim: ConditionEncoder 输出或其他已编码 DOA 的特征维度。
        condition_fusion_type: 条件融合类型，可选 tf_gca、film、concat、multiply 或 scale。
        tf_gca_mode: TF-GCA 的 Q/K/V 计算模式。
        num_heads: TF-GCA 的注意力头数。
        use_lgm: 是否在条件融合后启用 LGM。
        ffn_multiplier: LGM 的内部通道扩张倍数，可取正小数。
        temporal_kernel_size: 时间轴卷积核大小。
        frequency_kernel_size: 频率轴卷积核大小。
        conv_mode: LGM 卷积模式，默认使用 T-GConv。
        conv_groups: 分组卷积组数；为 None 时自动采用深度卷积。
        projection_groups: 输入与输出投影共用的分组数。
        use_channel_shuffle: 是否在投影前执行 Channel Shuffle。
        dropout: 条件融合层与 LGM 共享的丢弃概率。

    输入:
        main_feature: [B, hidden_dim, F, T] 主特征。
        condition_feature: [B, condition_dim] 已编码 DOA 条件特征。
    """

    def __init__(
        self,
        hidden_dim: int,
        condition_dim: int,
        condition_fusion_type: str = "tf_gca",
        tf_gca_mode: str = "standard_folded",
        num_heads: int = 4,
        use_lgm: bool = True,
        ffn_multiplier: float = 1.0,
        temporal_kernel_size: int = 5,
        frequency_kernel_size: int = 3,
        conv_mode: str = "T-GConv",
        conv_groups: int | None = None,
        projection_groups: int = 1,
        use_channel_shuffle: bool = False,
        dropout: float = 0.0,
    ):
        """初始化方向条件融合与局部门控处理模块。"""
        super().__init__()
        if condition_fusion_type not in CONDITION_FUSION_TYPES:
            raise ValueError(
                f"condition_fusion_type 必须是 {CONDITION_FUSION_TYPES} 之一，"
                f"当前为 {condition_fusion_type!r}"
            )
        if not isinstance(use_lgm, bool):
            raise TypeError("use_lgm 必须是 bool")
        ffn_multiplier = _validate_ffn_multiplier(ffn_multiplier)

        self.hidden_dim = hidden_dim
        self.condition_dim = condition_dim
        self.condition_fusion_type = condition_fusion_type
        self.use_lgm = use_lgm
        self.tf_gca = (
            TFGCA(
                hidden_dim=hidden_dim,
                condition_dim=condition_dim,
                mode=tf_gca_mode,
                num_heads=num_heads,
                dropout=dropout,
            )
            if condition_fusion_type == "tf_gca"
            else None
        )
        self.film = (
            FiLM(
                hidden_dim=hidden_dim,
                condition_dim=condition_dim,
                dropout=dropout,
            )
            if condition_fusion_type == "film"
            else None
        )
        self.multiply = (
            Multiply(
                hidden_dim=hidden_dim,
                condition_dim=condition_dim,
                dropout=dropout,
            )
            if condition_fusion_type == "multiply"
            else None
        )
        self.scale = (
            Scale(
                hidden_dim=hidden_dim,
                condition_dim=condition_dim,
                dropout=dropout,
            )
            if condition_fusion_type == "scale"
            else None
        )
        self.concat_projection = (
            nn.Conv2d(
                hidden_dim + condition_dim,
                hidden_dim,
                kernel_size=1,
            )
            if condition_fusion_type == "concat"
            else None
        )
        self.lgm = (
            LGM(
                hidden_dim=hidden_dim,
                ffn_multiplier=ffn_multiplier,
                temporal_kernel_size=temporal_kernel_size,
                frequency_kernel_size=frequency_kernel_size,
                conv_mode=conv_mode,
                conv_groups=conv_groups,
                projection_groups=projection_groups,
                use_channel_shuffle=use_channel_shuffle,
                dropout=dropout,
            )
            if use_lgm
            else None
        )

    def _concat_condition(
        self,
        main_feature: torch.Tensor,
        condition_feature: torch.Tensor,
    ) -> torch.Tensor:
        """将方向条件扩展到全部时频点，并沿通道维直接拼接。"""
        if main_feature.ndim != 4 or main_feature.shape[1] != self.hidden_dim:
            raise ValueError(
                "main_feature 必须为 [B, C, F, T]，且 "
                f"C={self.hidden_dim}，当前为 {tuple(main_feature.shape)}"
            )
        if (
            condition_feature.ndim != 2
            or condition_feature.shape[1] != self.condition_dim
        ):
            raise ValueError(
                "condition_feature 必须为 [B, C_cond]，且 "
                f"C_cond={self.condition_dim}，当前为 {tuple(condition_feature.shape)}"
            )
        if main_feature.shape[0] != condition_feature.shape[0]:
            raise ValueError("main_feature 与 condition_feature 的 batch 大小不一致")

        condition_map = condition_feature[:, :, None, None].expand(
            -1,
            -1,
            main_feature.shape[-2],
            main_feature.shape[-1],
        )
        return torch.cat((main_feature, condition_map), dim=1)

    def forward(
        self,
        main_feature: torch.Tensor,
        condition_feature: torch.Tensor,
    ) -> torch.Tensor:
        """依次执行所选条件融合和可选的卷积增强 SwiGLU。"""
        if self.tf_gca is not None:
            x = self.tf_gca(main_feature, condition_feature)
        elif self.film is not None:
            x = self.film(main_feature, condition_feature)
        elif self.multiply is not None:
            x = self.multiply(main_feature, condition_feature)
        elif self.scale is not None:
            x = self.scale(main_feature, condition_feature)
        else:
            x = self._concat_condition(main_feature, condition_feature)
            x = self.concat_projection(x)
        return self.lgm(x) if self.lgm is not None else x





class CoarseExtractorBranch(nn.Module):
    """将已编码方向条件注入多个独立 条件融合块。

    参数:
        hidden_dim: 主特征通道数，对应输入 [B, C, F, T] 中的 C。
        condition_dim: 已编码方向条件的特征维度。
        num_blocks: 顺序堆叠的 条件融合块 数量。
        condition_fusion_type: 每个 条件融合块 使用的条件融合类型。
        tf_gca_mode: 每个 条件融合块 使用的 TF-GCA 计算模式。
        num_heads: 每个 条件融合块 中 TF-GCA 的注意力头数。
        use_lgm: 是否在每个 条件融合块 中启用 LGM。
        ffn_multiplier: 每个 LGM 的隐藏通道扩张倍数，可取正小数。
        temporal_kernel_size: 时间轴卷积核大小。
        frequency_kernel_size: 频率轴卷积核大小。
        conv_mode: LGM 的卷积模式。
        conv_groups: 分组卷积组数；为 None 时采用深度卷积。
        projection_groups: 所有 条件融合块 的投影分组数。
        use_channel_shuffle: 是否在所有 条件融合块 中启用 Channel Shuffle。
        dropout: 所有 条件融合块 共享的丢弃概率配置。

    输入:
        main_feature: [B, hidden_dim, F, T] 主特征。
        condition_feature: [B, condition_dim] 已编码方向条件。
    """

    def __init__(
        self,
        hidden_dim: int,
        condition_dim: int,
        num_blocks: int = 2,
        condition_fusion_type: str = "tf_gca",
        tf_gca_mode: str = "standard_folded",
        num_heads: int = 4,
        use_lgm: bool = True,
        ffn_multiplier: float = 1.0,
        temporal_kernel_size: int = 5,
        frequency_kernel_size: int = 3,
        conv_mode: str = "T-GConv",
        conv_groups: int | None = None,
        projection_groups: int = 1,
        use_channel_shuffle: bool = False,
        dropout: float = 0.0,
    ):
        """按配置堆叠粗提取分支的条件融合块。"""
        super().__init__()
        if not isinstance(num_blocks, int) or isinstance(num_blocks, bool):
            raise ValueError(f"num_blocks 必须为正整数，当前为 {num_blocks}")
        if num_blocks <= 0:
            raise ValueError(f"num_blocks 必须为正整数，当前为 {num_blocks}")

        self.hidden_dim = hidden_dim
        self.condition_dim = condition_dim
        self.num_blocks = num_blocks
        self.condition_fusion_type = condition_fusion_type
        self.tf_gca_mode = tf_gca_mode
        self.use_lgm = use_lgm
        self.projection_groups = projection_groups
        self.use_channel_shuffle = use_channel_shuffle
        self.output_dim = hidden_dim
        self.blocks = nn.ModuleList(
            [
                ConditionFusionBlock(
                    hidden_dim=hidden_dim,
                    condition_dim=condition_dim,
                    condition_fusion_type=condition_fusion_type,
                    tf_gca_mode=tf_gca_mode,
                    num_heads=num_heads,
                    use_lgm=use_lgm,
                    ffn_multiplier=ffn_multiplier,
                    temporal_kernel_size=temporal_kernel_size,
                    frequency_kernel_size=frequency_kernel_size,
                    conv_mode=conv_mode,
                    conv_groups=conv_groups,
                    projection_groups=projection_groups,
                    use_channel_shuffle=use_channel_shuffle,
                    dropout=dropout,
                )
                for _ in range(num_blocks)
            ]
        )

    def forward(
        self,
        main_feature: torch.Tensor,
        condition_feature: torch.Tensor,
    ) -> torch.Tensor:
        """将同一条件特征依次注入全部 条件融合块。"""
        x = main_feature
        for block in self.blocks:
            x = block(x, condition_feature)
        return x

    def extra_repr(self) -> str:
        """返回 CE 分支 的主要堆叠配置。"""
        return (
            f"hidden_dim={self.hidden_dim}, num_blocks={self.num_blocks}, "
            f"condition_dim={self.condition_dim}, "
            f"condition_fusion_type={self.condition_fusion_type!r}, "
            f"tf_gca_mode={self.tf_gca_mode!r}, "
            f"use_lgm={self.use_lgm}, "
            f"projection_groups={self.projection_groups}, "
            f"use_channel_shuffle={self.use_channel_shuffle}"
        )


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
            raise ValueError(f"n_lstm_hidden1 必须为正数，当前为 {n_lstm_hidden1}")
        if n_lstm_hidden2 <= 0:
            raise ValueError(f"n_lstm_hidden2 必须为正数，当前为 {n_lstm_hidden2}")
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


class CORE(nn.Module):
    """组装可选频谱/IPD分支、CE 分支 与 FT-JNF 的 CORE-DSE。

    音频配置可按位置传入，其余配置按功能分组并使用关键字参数。

    输入:
        noisy_td: [B, n_channels, samples] 多通道时域信号。
        target_dirs: 单位为度；球谐编码支持 [B] 方位角或 [B, 2] 方位角与
            俯仰角，其他编码仅支持 [B] 水平面方位角。启用任一 CE 或同时
            旁路频谱/IPD分支时必须提供；仅使用单个旁路分支时可为 None。

    输出:
        [B, samples] 参考通道上的增强波形。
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
        spectral_input_type: str = "multi_ri",
        spectral_num_blocks: int = 1,
        spectral_ce_hidden_dim: int = 64,
        use_ipd_branch: bool = True,
        ipd_num_blocks: int = 1,
        ipd_ce_hidden_dim: int = 64,

        # 方向编码与条件融合
        encoding_type: str = "spherical_harmonic",
        spherical_order: int = 5,
        one_hot_num_classes: int = 360,
        fourier_order: int = 16,
        condition_fusion_type: str = "tf_gca",
        tf_gca_mode: str = "standard_folded",
        num_heads: int = 4,

        # 局部门控模块（LGM）
        use_lgm: bool = True,
        ffn_multiplier: float = 1.0,
        conv_mode: str = "T-GConv",
        temporal_kernel_size: int = 5,
        frequency_kernel_size: int = 3,
        conv_groups: int | None = 16,
        projection_groups: int = 1,
        use_channel_shuffle: bool = False,
        dropout: float = 0.0,

        # 精细增强器（FE）
        fe_projection_dim: int | None = None,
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
            spectral_input_type: multi_ri 使用所有麦克风的实部和虚部。
                ref_ri 和 ref_mag 分别使用参考麦克风 Mic_0 的实虚部和幅度。
            spectral_num_blocks: 频谱 CE 分支的条件融合块数量，0 表示旁路 CE。
            spectral_ce_hidden_dim: 频谱 CE 分支的特征通道数。
            use_ipd_branch: 是否启用 IPD 分支。
            ipd_num_blocks: IPD CE 分支的条件融合块数量，0 表示旁路 CE。
            ipd_ce_hidden_dim: IPD CE 分支的特征通道数。

        方向编码与条件融合:
            encoding_type: 方向编码类型，可选 one_hot、complex_exp、fourier 或 spherical_harmonic。
            spherical_order: 球谐编码阶数。
            one_hot_num_classes: one-hot 编码的方向类别数。
            fourier_order: Fourier 编码的最高展开阶数。
            condition_fusion_type: 条件融合方式，可选 tf_gca、film、concat、multiply 或 scale。
            tf_gca_mode: TF-GCA 计算模式，可选 standard_folded、standard_explicit、
                swapped_folded 或 swapped_explicit。
            num_heads: TF-GCA 的注意力头数。

        局部门控模块（LGM）:
            use_lgm: 是否在条件融合后启用 LGM。
            ffn_multiplier: LGM 的内部通道扩张倍数。
            conv_mode: 两个 CE 分支共享的 LGM 卷积模式。
            temporal_kernel_size: LGM 时间轴卷积核大小。
            frequency_kernel_size: LGM 频率轴卷积核大小。
            conv_groups: LGM 分组卷积组数，None 表示深度卷积。
            projection_groups: LGM 两个 1x1 投影的分组数，1 表示密集投影。
            use_channel_shuffle: 是否在 LGM 分组投影前启用 Channel Shuffle。
            dropout: CE 条件融合层与 LGM 的丢弃概率。

        精细增强器（FE）:
            fe_projection_dim: FE 输入投影维度，None 表示不使用投影。
            ftjnf_n_lstm_hidden1: FE 频率轴双向 LSTM 的单向隐藏维度。
            ftjnf_n_lstm_hidden2: FE 时间轴双向 LSTM 的单向隐藏维度。
            ftjnf_dropout: FE 两层 LSTM 输出后的丢弃概率，与 CE 的 dropout 独立。
        """
        super().__init__()
        if stft_length <= 0:
            raise ValueError(f"stft_length 必须为正数，当前为 {stft_length}")
        if stft_shift <= 0:
            raise ValueError(f"stft_shift 必须为正数，当前为 {stft_shift}")
        if n_channels < 2:
            raise ValueError(f"n_channels 必须至少为 2，当前为 {n_channels}")
        if sample_rate <= 0:
            raise ValueError(f"sample_rate 必须为正数，当前为 {sample_rate}")
        if spectral_input_type not in SPECTRAL_INPUT_TYPES:
            raise ValueError(
                f"spectral_input_type 必须是 {SPECTRAL_INPUT_TYPES} 之一，"
                f"当前为 {spectral_input_type!r}"
            )
        if encoding_type not in CONDITION_ENCODING_TYPES:
            raise ValueError(
                f"encoding_type 必须是 {CONDITION_ENCODING_TYPES} 之一，"
                f"当前为 {encoding_type!r}"
            )
        if condition_fusion_type not in CONDITION_FUSION_TYPES:
            raise ValueError(
                f"condition_fusion_type 必须是 {CONDITION_FUSION_TYPES} 之一，"
                f"当前为 {condition_fusion_type!r}"
            )
        if condition_fusion_type == "tf_gca" and tf_gca_mode not in TF_GCA_MODES:
            raise ValueError(
                f"tf_gca_mode 必须是 {TF_GCA_MODES} 之一，" f"当前为 {tf_gca_mode!r}"
            )
        hidden_dims = {
            "spectral_ce_hidden_dim": spectral_ce_hidden_dim,
            "ipd_ce_hidden_dim": ipd_ce_hidden_dim,
        }
        for name, hidden_dim in hidden_dims.items():
            if (
                not isinstance(hidden_dim, int)
                or isinstance(hidden_dim, bool)
                or hidden_dim <= 0
            ):
                raise ValueError(f"{name} 必须为正整数，当前为 {hidden_dim}")
        branch_block_counts = {
            "spectral_num_blocks": spectral_num_blocks,
            "ipd_num_blocks": ipd_num_blocks,
        }
        for name, block_count in branch_block_counts.items():
            if (
                not isinstance(block_count, int)
                or isinstance(block_count, bool)
                or block_count < 0
            ):
                raise ValueError(f"{name} 必须为非负整数，当前为 {block_count}")
        if not isinstance(use_spectral_branch, bool):
            raise TypeError("use_spectral_branch 必须是 bool")
        if not isinstance(use_ipd_branch, bool):
            raise TypeError("use_ipd_branch 必须是 bool")
        if not isinstance(use_lgm, bool):
            raise TypeError("use_lgm 必须是 bool")
        ffn_multiplier = _validate_ffn_multiplier(ffn_multiplier)
        if not use_spectral_branch and not use_ipd_branch:
            raise ValueError("频谱分支和 IPD 分支不能同时关闭")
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

        self.stft_length = stft_length
        self.stft_shift = stft_shift
        self.n_channels = n_channels
        self.sample_rate = sample_rate
        self.spectral_input_type = spectral_input_type
        self.ipd_input_dim = 2 * n_channels
        self.spectral_input_dim = {
            "multi_ri": self.ipd_input_dim,
            "ref_ri": 2,
            "ref_mag": 1,
        }[spectral_input_type]
        self.spectral_ce_hidden_dim = spectral_ce_hidden_dim
        self.ipd_ce_hidden_dim = ipd_ce_hidden_dim
        self.spectral_num_blocks = spectral_num_blocks
        self.ipd_num_blocks = ipd_num_blocks
        self.use_spectral_branch = use_spectral_branch
        self.use_ipd_branch = use_ipd_branch
        self.concat_direct_doa_feature = (
            use_spectral_branch
            and spectral_num_blocks == 0
            and use_ipd_branch
            and ipd_num_blocks == 0
        )
        self.fe_projection_dim = fe_projection_dim
        self.encoding_type = encoding_type
        self.condition_fusion_type = condition_fusion_type
        self.tf_gca_mode = tf_gca_mode
        self.use_lgm = use_lgm
        self.conv_mode = conv_mode
        self.projection_groups = projection_groups
        self.use_channel_shuffle = use_channel_shuffle
        self.cirm_K = 10.0
        self.cirm_C = 0.1

        self.register_buffer(
            "window",
            torch.sqrt(torch.hann_window(stft_length)),
        )
        spatial_pair_first = torch.arange(n_channels, dtype=torch.long)
        spatial_pair_second = torch.remainder(spatial_pair_first + 1, n_channels)
        self.register_buffer(
            "spatial_pair_first",
            spatial_pair_first,
            persistent=False,
        )
        self.register_buffer(
            "spatial_pair_second",
            spatial_pair_second,
            persistent=False,
        )

        self.condition_encoder = None
        self.condition_dim = 0
        uses_ce = (use_spectral_branch and spectral_num_blocks > 0) or (
            use_ipd_branch and ipd_num_blocks > 0
        )
        if uses_ce or self.concat_direct_doa_feature:
            self.condition_encoder = ConditionEncoder(
                encoding_type=encoding_type,
                one_hot_num_classes=one_hot_num_classes,
                fourier_order=fourier_order,
                spherical_order=spherical_order,
                stft_length=stft_length,
                sample_rate=sample_rate,
            )
            self.condition_dim = self.condition_encoder.output_dim

        shared_stack_kwargs = {
            "condition_dim": self.condition_dim,
            "condition_fusion_type": condition_fusion_type,
            "tf_gca_mode": tf_gca_mode,
            "num_heads": num_heads,
            "use_lgm": use_lgm,
            "ffn_multiplier": ffn_multiplier,
            "temporal_kernel_size": temporal_kernel_size,
            "frequency_kernel_size": frequency_kernel_size,
            "conv_mode": conv_mode,
            "conv_groups": conv_groups,
            "projection_groups": projection_groups,
            "use_channel_shuffle": use_channel_shuffle,
            "dropout": dropout,
        }

        # CE 消融时不创建无效投影和分支参数，原始特征直接参与拼接。
        self.spectral_feature_projection = None
        self.spectral_ce_branch = None
        if use_spectral_branch and spectral_num_blocks > 0:
            self.spectral_feature_projection = nn.Conv2d(
                self.spectral_input_dim,
                spectral_ce_hidden_dim,
                kernel_size=1,
            )
            self.spectral_ce_branch = CoarseExtractorBranch(
                hidden_dim=spectral_ce_hidden_dim,
                num_blocks=spectral_num_blocks,
                **shared_stack_kwargs,
            )

        self.spatial_feature_projection = None
        self.spatial_ce_branch = None
        if use_ipd_branch and ipd_num_blocks > 0:
            self.spatial_feature_projection = nn.Conv2d(
                self.ipd_input_dim,
                ipd_ce_hidden_dim,
                kernel_size=1,
            )
            self.spatial_ce_branch = CoarseExtractorBranch(
                hidden_dim=ipd_ce_hidden_dim,
                num_blocks=ipd_num_blocks,
                **shared_stack_kwargs,
            )

        self.ce_output_dim = 0
        if use_spectral_branch:
            self.ce_output_dim += (
                spectral_ce_hidden_dim
                if spectral_num_blocks > 0
                else self.spectral_input_dim
            )
        if use_ipd_branch:
            self.ce_output_dim += (
                ipd_ce_hidden_dim if ipd_num_blocks > 0 else self.ipd_input_dim
            )
        if self.concat_direct_doa_feature:
            self.ce_output_dim += self.condition_dim
        self.fe_input_dim = (
            fe_projection_dim
            if fe_projection_dim is not None
            else self.ce_output_dim
        )
        self.fe_input_projection = None
        if fe_projection_dim is not None:
            self.fe_input_projection = nn.Conv2d(
                self.ce_output_dim,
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
        # 捕获结果只用于分析，默认不产生额外的 CPU 缓存。
        self.capture_gates = False
        self.capture_masks = False
        self.gate_captures = {}
        self.mask_captures = {}

    def set_capture(
        self,
        capture_gates: bool = True,
        capture_masks: bool = True,
    ) -> None:
        """配置推理阶段的 gate 与模型输出掩码捕获。"""
        if not isinstance(capture_gates, bool):
            raise TypeError("capture_gates 必须是 bool")
        if not isinstance(capture_masks, bool):
            raise TypeError("capture_masks 必须是 bool")
        self.capture_gates = capture_gates
        self.capture_masks = capture_masks
        self.gate_captures = {}
        self.mask_captures = {}
        for module in self.modules():
            if isinstance(module, TFGCA):
                module.capture_gate = capture_gates
                module.last_gates = None


    def _collect_gate_captures(self) -> None:
        """收集各个分支和 条件融合块 的 TF-GCA gate。"""
        captures = {}
        for name, module in self.named_modules():
            if not isinstance(module, TFGCA) or not module.capture_gate:
                continue
            if module.last_gates is None:
                continue
            captures[name] = {
                "gates": module.last_gates,
            }
        self.gate_captures = captures


    def get_captures(self) -> dict:
        """返回最近一次推理缓存的 gate 与输出掩码。"""
        return {
            "gates": self.gate_captures,
            "masks": self.mask_captures,
        }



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

    def _build_spectral_features(self, noisy_stft: torch.Tensor) -> torch.Tensor:
        """构建各麦克风的复谱特征或 Mic_0 的原始幅度与实虚部特征。"""
        if self.spectral_input_type == "multi_ri":
            return torch.cat((noisy_stft.real, noisy_stft.imag), dim=1)
        reference_stft = noisy_stft[:, 0:1, ...]
        if self.spectral_input_type == "ref_mag":
            return reference_stft.abs()
        return torch.cat((reference_stft.real, reference_stft.imag), dim=1)

    def _build_ipd_features(self, noisy_stft: torch.Tensor) -> torch.Tensor:
        """构建环形相邻麦克风对的归一化 sin/cos IPD 特征。"""
        first = noisy_stft[:, self.spatial_pair_first, ...]
        second = noisy_stft[:, self.spatial_pair_second, ...]
        cross = first * second.conj()
        cross = cross / cross.abs().clamp_min(1.0e-8)
        return torch.cat((cross.imag, cross.real), dim=1)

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

    def _extract_ce_feature_from_stft(
        self,
        noisy_stft: torch.Tensor,
        target_dirs: torch.Tensor | None,
    ) -> torch.Tensor:
        """生成分支特征，并在双分支旁路时直接拼接 DOA 编码。"""
        condition_feature = None
        uses_ce = (self.use_spectral_branch and self.spectral_num_blocks > 0) or (
            self.use_ipd_branch and self.ipd_num_blocks > 0
        )
        if uses_ce or self.concat_direct_doa_feature:
            if target_dirs is None:
                raise ValueError(
                    "启用 CE 或同时旁路频谱/IPD分支时必须提供 target_dirs"
                )
            condition_feature = self.condition_encoder(target_dirs).to(
                device=noisy_stft.device,
                dtype=noisy_stft.real.dtype,
            )

        branch_outputs = []
        if self.use_spectral_branch:
            spectral_feature = self._build_spectral_features(noisy_stft)
            if self.spectral_num_blocks > 0:
                spectral_feature = self.spectral_feature_projection(spectral_feature)
                spectral_feature = self.spectral_ce_branch(
                    spectral_feature,
                    condition_feature,
                )
            branch_outputs.append(spectral_feature)

        if self.use_ipd_branch:
            spatial_feature = self._build_ipd_features(noisy_stft)
            if self.ipd_num_blocks > 0:
                spatial_feature = self.spatial_feature_projection(spatial_feature)
                spatial_feature = self.spatial_ce_branch(
                    spatial_feature,
                    condition_feature,
                )
            branch_outputs.append(spatial_feature)

        if self.concat_direct_doa_feature:
            n_freq, n_times = noisy_stft.shape[-2:]
            doa_feature = condition_feature[:, :, None, None].expand(
                -1,
                -1,
                n_freq,
                n_times,
            )
            branch_outputs.append(doa_feature)

        return torch.cat(branch_outputs, dim=1)

    def extract_ce_feature(
        self,
        noisy_td: torch.Tensor,
        target_dirs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """提取主干输入投影之前的 Coarse Extractor 融合特征。

        参数:
            noisy_td: [B, n_channels, samples] 多通道时域信号。
            target_dirs: 目标 DOA，格式与 forward 保持一致。

        返回:
            [B, ce_output_dim, F, T] 的 CE 输出；不执行主干、CRM
            解码或 iSTFT，可用于冻结 CE 的轻量 Probe 训练。
        """
        if self.capture_gates:
            self.gate_captures = {}
        noisy_stft = self._get_stft(noisy_td)
        ce_feature = self._extract_ce_feature_from_stft(noisy_stft, target_dirs)
        if self.capture_gates:
            self._collect_gate_captures()
        return ce_feature


    def forward(
        self,
        noisy_td: torch.Tensor,
        target_dirs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """执行可选分支融合、CRM 估计和参考通道波形重建。"""
        if self.capture_gates:
            self.gate_captures = {}
        if self.capture_masks:
            self.mask_captures = {}
        original_length = noisy_td.shape[-1]
        noisy_stft = self._get_stft(noisy_td)
        fused_feature = self._extract_ce_feature_from_stft(noisy_stft, target_dirs)
        if self.capture_gates:
            self._collect_gate_captures()
        if self.fe_input_projection is not None:
            fused_feature = self.fe_input_projection(fused_feature)
        compressed_mask = self.ft_jnf(fused_feature)
        speech_mask = self._get_complex_masks_from_stacked(compressed_mask)
        if self.capture_masks:
            self.mask_captures = {
                "compressed_mask": compressed_mask.detach().float().cpu(),
                "complex_mask": speech_mask.detach().cpu(),
            }
        estimated_stft = noisy_stft[:, 0, ...] * speech_mask
        return self._get_istft(estimated_stft, original_length)


    def extra_repr(self) -> str:
        """返回可选分支、CE 分支 与 FT-JNF 的主要配置。"""
        return (
            f"n_channels={self.n_channels}, "
            f"spectral_input_type={self.spectral_input_type!r}, "
            f"spectral_ce_hidden_dim={self.spectral_ce_hidden_dim}, "
            f"ipd_ce_hidden_dim={self.ipd_ce_hidden_dim}, "
            f"spectral_num_blocks={self.spectral_num_blocks}, "
            f"ipd_num_blocks={self.ipd_num_blocks}, conv_mode={self.conv_mode!r}, "
            f"projection_groups={self.projection_groups}, "
            f"use_channel_shuffle={self.use_channel_shuffle}, "
            f"use_spectral_branch={self.use_spectral_branch}, "
            f"use_ipd_branch={self.use_ipd_branch}, "
            f"concat_direct_doa_feature={self.concat_direct_doa_feature}, "
            f"encoding_type={self.encoding_type!r}, "
            f"condition_fusion_type={self.condition_fusion_type!r}, "
            f"tf_gca_mode={self.tf_gca_mode!r}, "
            f"use_lgm={self.use_lgm}, "
            f"ce_output_dim={self.ce_output_dim}, "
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
    """统一统计 CORE-DSE 各模块的 MACs、参数量及占比。

    参数:
        model: 待统计的 CORE 模型。
        n_samples: 输入波形采样点数，用于确定 STFT 时频尺寸。
        batch_size: 统计所对应的 batch 大小；MACs 随其线性缩放。

    统计边界:
        CE 包含已启用的分支输入投影、CoarseExtractorBranch 和可选主干输入投影，
        不包含 STFT、IPD、ConditionEncoder、CRM 恢复或 ISTFT；Total 为
        CE 与 FE 之和。TF-GCA、FiLM、Multiply 与 Scale 的条件投影和逐点运算
        按所选类型由自定义 ptflops Hook 统一统计。
    """

    class _ConditionFusionProfileWrapper(nn.Module):
        """将双输入条件融合层适配为 ptflops 所需的单输入模块。"""

        def __init__(self, module: nn.Module):
            """初始化条件融合复杂度统计的模块包装。"""
            super().__init__()
            self.module = module
            self.register_buffer(
                "condition_feature",
                torch.zeros(1, module.condition_dim),
            )

        def forward(self, main_feature: torch.Tensor) -> torch.Tensor:
            """扩展固定条件特征并调用条件融合层。"""
            condition_feature = self.condition_feature.expand(
                main_feature.shape[0],
                -1,
            )
            return self.module(main_feature, condition_feature)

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
    def _tf_gca_macs_hook(
        module: nn.Module,
        inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        """按 TF-GCA 模式统计投影、门控及折叠运算的 MACs。"""
        del output
        main_feature = inputs[0]
        n_batch, _, n_freq, n_times = main_feature.shape
        n_tf = n_freq * n_times
        hidden_dim = module.hidden_dim

        if module.mode == "standard_folded":
            condition_projection_macs = 2 * n_batch * module.condition_dim * hidden_dim
            weight_folding_macs = 2 * n_batch * hidden_dim**2
            bmm_macs = 2 * n_batch * n_tf * module.num_heads * hidden_dim
            total_macs = condition_projection_macs + weight_folding_macs + bmm_macs
        elif module.mode == "standard_explicit":
            feature_projection_macs = 2 * n_batch * n_tf * hidden_dim**2
            condition_projection_macs = 2 * n_batch * module.condition_dim * hidden_dim
            gate_macs = 2 * n_batch * n_tf * hidden_dim
            total_macs = feature_projection_macs + condition_projection_macs + gate_macs
        elif module.mode == "swapped_explicit":
            condition_projection_macs = n_batch * module.condition_dim * hidden_dim
            feature_projection_macs = 3 * n_batch * n_tf * hidden_dim**2
            gate_macs = 2 * n_batch * n_tf * hidden_dim
            total_macs = condition_projection_macs + feature_projection_macs + gate_macs
        else:
            condition_projection_macs = n_batch * module.condition_dim * hidden_dim
            weight_folding_macs = n_batch * hidden_dim**2
            dynamic_gate_macs = n_batch * n_tf * module.num_heads * hidden_dim
            feature_projection_macs = 2 * n_batch * n_tf * hidden_dim**2
            value_gate_macs = n_batch * n_tf * hidden_dim
            total_macs = (
                condition_projection_macs
                + weight_folding_macs
                + dynamic_gate_macs
                + feature_projection_macs
                + value_gate_macs
            )
        # 折叠投影仍需计入实际偏置的点积与广播加法。
        hidden_dim = module.hidden_dim
        query_bias = int(module.query_projection.bias is not None)
        key_bias = int(module.key_projection.bias is not None)
        value_bias = int(module.value_projection.bias is not None)
        output_bias = int(module.output_projection.bias is not None)
        mode = module.mode
        if mode == "standard_folded":
            bias_macs = n_batch * hidden_dim * (key_bias + value_bias + query_bias)
            bias_macs += n_batch * n_tf * (
                module.num_heads * query_bias + hidden_dim * output_bias
            )
        elif mode == "standard_explicit":
            bias_macs = n_batch * hidden_dim * (
                key_bias + value_bias + n_tf * (query_bias + output_bias)
            )
        elif mode == "swapped_explicit":
            bias_macs = n_batch * hidden_dim * (
                query_bias + n_tf * (key_bias + value_bias + output_bias)
            )
        else:
            bias_macs = n_batch * hidden_dim * (
                query_bias + key_bias + n_tf * (value_bias + output_bias)
            )
            bias_macs += n_batch * n_tf * module.num_heads * key_bias
        module.__flops__ += int(total_macs + bias_macs)

    @staticmethod
    def _film_macs_hook(
        module: nn.Module,
        inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        """统计 FiLM 的双投影、逐通道缩放和偏移 MACs。"""
        del output
        main_feature = inputs[0]
        n_batch, _, n_freq, n_times = main_feature.shape
        projection_macs = 2 * n_batch * module.condition_dim * module.hidden_dim
        modulation_macs = 2 * n_batch * module.hidden_dim * n_freq * n_times
        projection_macs += n_batch * module.hidden_dim * (
            int(module.scale_projection.bias is not None)
            + int(module.shift_projection.bias is not None)
        )
        module.__flops__ += int(projection_macs + modulation_macs)

    @staticmethod
    def _multiply_macs_hook(
        module: nn.Module,
        inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        """统计条件单投影与逐通道乘法调制的 MACs。"""
        del output
        n_batch, _, n_freq, n_times = inputs[0].shape
        projection_macs = n_batch * module.condition_dim * module.hidden_dim
        modulation_macs = n_batch * module.hidden_dim * n_freq * n_times
        projection_macs += n_batch * module.hidden_dim * int(
            module.scale_projection.bias is not None
        )
        module.__flops__ += int(projection_macs + modulation_macs)

    @staticmethod
    def _scale_macs_hook(
        module: nn.Module,
        inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        """统计两个全局标量投影及其广播缩放、偏移的 MACs。"""
        del output
        n_batch, _, n_freq, n_times = inputs[0].shape
        projection_macs = 2 * n_batch * module.condition_dim
        modulation_macs = 2 * n_batch * module.hidden_dim * n_freq * n_times
        projection_macs += 2 * n_batch * int(
            module.affine_projection.bias is not None
        )
        module.__flops__ += int(projection_macs + modulation_macs)

    def _profile_module(
        self,
        module: nn.Module,
        input_res: tuple[int, ...],
        custom_modules_hooks: dict | None = None,
    ) -> tuple[int, int]:
        """使用 ptflops 统计单个模块，并返回 batch 缩放后的结果。"""
        from utils.complexity.model_complexity import profile_module_macs

        profiled_module = copy.deepcopy(module).cpu().eval()
        hooks = {} if custom_modules_hooks is None else custom_modules_hooks
        with torch.no_grad():
            macs, params = profile_module_macs(
                profiled_module,
                input_res,
                custom_modules_hooks=hooks,
                as_strings=False,
                print_per_layer_stat=False,
                verbose=False,
                backend_specific_config={"count_functional": False},
            )
        return int(macs * self.batch_size), int(params)

    def _profile_condition_fusion(self, module: nn.Module) -> tuple[int, int]:
        """通过单输入适配器统计条件融合层。"""
        wrapper = self._ConditionFusionProfileWrapper(module)
        hooks = {
            TFGCA: self._tf_gca_macs_hook,
            FiLM: self._film_macs_hook,
            Multiply: self._multiply_macs_hook,
            Scale: self._scale_macs_hook,
        }
        hook = hooks[type(module)]
        return self._profile_module(
            wrapper,
            (module.hidden_dim, self.n_freq, self.n_times),
            custom_modules_hooks={
                type(module): hook,
            },
        )

    def profile(self) -> dict[str, float | int]:
        """统计分支投影、CE、主干输入投影和 FE。"""
        input_projection_macs = 0
        input_projection_params = 0
        projections = (
            self.model.spectral_feature_projection,
            self.model.spatial_feature_projection,
        )
        for projection in projections:
            if projection is None:
                continue
            macs, params = self._profile_module(
                projection,
                (projection.in_channels, self.n_freq, self.n_times),
            )
            input_projection_macs += macs
            input_projection_params += params

        tf_gca_macs = 0
        tf_gca_params = 0
        film_macs = 0
        film_params = 0
        multiply_macs = 0
        multiply_params = 0
        scale_macs = 0
        scale_params = 0
        concat_projection_macs = 0
        concat_projection_params = 0
        lgm_macs = 0
        lgm_params = 0
        ce_branches = (
            self.model.spectral_ce_branch,
            self.model.spatial_ce_branch,
        )
        for ce_branch in ce_branches:
            if ce_branch is None:
                continue
            for block in ce_branch.blocks:
                if block.tf_gca is not None:
                    macs, params = self._profile_condition_fusion(block.tf_gca)
                    tf_gca_macs += macs
                    tf_gca_params += params
                elif block.film is not None:
                    macs, params = self._profile_condition_fusion(block.film)
                    film_macs += macs
                    film_params += params
                elif block.multiply is not None:
                    macs, params = self._profile_condition_fusion(block.multiply)
                    multiply_macs += macs
                    multiply_params += params
                elif block.scale is not None:
                    macs, params = self._profile_condition_fusion(block.scale)
                    scale_macs += macs
                    scale_params += params

                concat_projection = block.concat_projection
                if concat_projection is not None:
                    macs, params = self._profile_module(
                        concat_projection,
                        (
                            concat_projection.in_channels,
                            self.n_freq,
                            self.n_times,
                        ),
                    )
                    concat_projection_macs += macs
                    concat_projection_params += params

                lgm = block.lgm
                if lgm is not None:
                    macs, params = self._profile_module(
                        lgm,
                        (lgm.hidden_dim, self.n_freq, self.n_times),
                    )
                    lgm_macs += macs
                    lgm_params += params

        fe_projection_macs = 0
        fe_projection_params = 0
        if self.model.fe_input_projection is not None:
            projection = self.model.fe_input_projection
            fe_projection_macs, fe_projection_params = self._profile_module(
                projection,
                (projection.in_channels, self.n_freq, self.n_times),
            )

        ce_macs = (
            input_projection_macs
            + tf_gca_macs
            + film_macs
            + multiply_macs
            + scale_macs
            + concat_projection_macs
            + lgm_macs
            + fe_projection_macs
        )
        ce_params = (
            input_projection_params
            + tf_gca_params
            + film_params
            + multiply_params
            + scale_params
            + concat_projection_params
            + lgm_params
            + fe_projection_params
        )
        fe_macs, fe_params = self._profile_module(
            self.model.ft_jnf,
            (self.model.fe_input_dim, self.n_freq, self.n_times),
        )
        total_macs = ce_macs + fe_macs
        total_params = ce_params + fe_params
        unique_model_params = sum(parameter.numel() for parameter in self.model.parameters() if parameter.requires_grad)
        if total_params != unique_model_params:
            raise RuntimeError(
                "分模块参数量之和与模型唯一可训练参数量不一致，请检查参数共享"
            )

        return {
            "input_projection_macs": input_projection_macs,
            "tf_gca_macs": tf_gca_macs,
            "film_macs": film_macs,
            "multiply_macs": multiply_macs,
            "scale_macs": scale_macs,
            "concat_projection_macs": concat_projection_macs,
            "lgm_macs": lgm_macs,
            "fe_projection_macs": fe_projection_macs,
            "ce_macs": ce_macs,
            "fe_macs": fe_macs,
            "total_macs": total_macs,
            "input_projection_params": input_projection_params,
            "tf_gca_params": tf_gca_params,
            "film_params": film_params,
            "multiply_params": multiply_params,
            "scale_params": scale_params,
            "concat_projection_params": concat_projection_params,
            "lgm_params": lgm_params,
            "fe_projection_params": fe_projection_params,
            "ce_params": ce_params,
            "fe_params": fe_params,
            "total_params": total_params,
            "input_projection_macs_ratio": (
                input_projection_macs / ce_macs if ce_macs > 0 else 0.0
            ),
            "tf_gca_macs_ratio": (
                tf_gca_macs / ce_macs if ce_macs > 0 else 0.0
            ),
            "film_macs_ratio": (
                film_macs / ce_macs if ce_macs > 0 else 0.0
            ),
            "multiply_macs_ratio": (
                multiply_macs / ce_macs if ce_macs > 0 else 0.0
            ),
            "scale_macs_ratio": (
                scale_macs / ce_macs if ce_macs > 0 else 0.0
            ),
            "concat_projection_macs_ratio": (
                concat_projection_macs / ce_macs if ce_macs > 0 else 0.0
            ),
            "lgm_macs_ratio": (
                lgm_macs / ce_macs if ce_macs > 0 else 0.0
            ),
            "fe_projection_macs_ratio": (
                fe_projection_macs / ce_macs if ce_macs > 0 else 0.0
            ),
            "input_projection_params_ratio": (
                input_projection_params / ce_params
                if ce_params > 0
                else 0.0
            ),
            "tf_gca_params_ratio": (
                tf_gca_params / ce_params if ce_params > 0 else 0.0
            ),
            "film_params_ratio": (
                film_params / ce_params if ce_params > 0 else 0.0
            ),
            "multiply_params_ratio": (
                multiply_params / ce_params if ce_params > 0 else 0.0
            ),
            "scale_params_ratio": (
                scale_params / ce_params if ce_params > 0 else 0.0
            ),
            "concat_projection_params_ratio": (
                concat_projection_params / ce_params if ce_params > 0 else 0.0
            ),
            "lgm_params_ratio": (
                lgm_params / ce_params if ce_params > 0 else 0.0
            ),
            "fe_projection_params_ratio": (
                fe_projection_params / ce_params
                if ce_params > 0
                else 0.0
            ),
            "ce_macs_ratio": ce_macs / total_macs,
            "ce_params_ratio": ce_params / total_params,
        }

    def print_report(self) -> dict[str, float | int]:
        """打印各模块的复杂度表并返回原始统计。"""
        stats = self.profile()
        fusion_rows = {
            "tf_gca": ("TF-GCA", "tf_gca"),
            "film": ("FiLM", "film"),
            "concat": ("Concat Projection", "concat_projection"),
            "multiply": ("Multiply", "multiply"),
            "scale": ("Scale", "scale"),
        }
        fusion_row = fusion_rows[self.model.condition_fusion_type]
        # 仅展示实际实例化的条件融合模块；旁路 CE 时不显示融合行。
        active_fusion_rows = (
            (fusion_row,) if stats[f"{fusion_row[1]}_params"] > 0 else ()
        )
        _ComplexityReport.print_breakdown(
            "CE Breakdown",
            stats,
            (
                ("Input Projection", "input_projection"),
                *active_fusion_rows,
                ("LGM", "lgm"),
                ("FE Input Projection", "fe_projection"),
                ("CE", "ce"),
            ),
            total_key="ce",
        )
        _ComplexityReport.print_breakdown(
            "Total Complexity (ptflops)",
            stats,
            (("CE", "ce"), ("FE", "fe"), ("Total", "total")),
            total_key="total",
        )
        return stats


if __name__ == "__main__":
    # 修改字典即可控制自检输入与复杂度统计规模。
    args = {
        "seed": 16,  # 自检随机种子。
        "n_samples": 16000,  # 自检音频长度，单位为采样点。
        "batch_size": 1,  # 自检样本数。
        "network_config": {},  # 覆盖模型构造参数。
    }
    torch.manual_seed(args["seed"])
    core_net = CORE(**args["network_config"]).cpu().eval()
    noisy = torch.randn(args["batch_size"], core_net.n_channels, args["n_samples"])
    directions = torch.zeros(args["batch_size"])
    core_net.set_capture()
    with torch.inference_mode():
        output = core_net(noisy, directions)
        feature = core_net.extract_ce_feature(noisy, directions)
    print(f"CE 特征形状：{tuple(feature.shape)}")
    core_net.set_capture(capture_gates=False, capture_masks=False)
    if output.shape != (args["batch_size"], args["n_samples"]) or not torch.isfinite(output).all():
        raise RuntimeError("前向自检失败")
    print(f"输出形状：{tuple(output.shape)}")
    try:
        COREComplexityProfiler(
            core_net,
            n_samples=args["n_samples"],
            batch_size=args["batch_size"],
        ).print_report()
    except ImportError as error:
        print(error)
