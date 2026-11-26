"""实现支持 CE 分支消融和可配置 TF-GridNet 主干的 CORE-DSE 模型。

内置跨麦克风、跨时间的标准差归一化，默认缩放输入并在输出恢复原幅度尺度。
"""

import copy
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import init
from torch.nn.parameter import Parameter

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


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


HALF_PRECISION_DTYPES = (torch.float16, torch.bfloat16)


def get_layer(name: str):
    """返回 TF-GridNet 所需的激活层构造器。"""
    if name.lower() == "prelu":
        return nn.PReLU
    raise ValueError(f"不支持的激活函数：{name}")


CONDITION_ENCODING_TYPES = ("one_hot", "complex_exp", "fourier", "spherical_harmonic")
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
    """局部门控混合器（Local Gated Mixer，LGM）。

    参数:
        hidden_dim: 输入和输出特征通道数 C。
        ffn_multiplier: FFN 内部通道相对 hidden_dim 的扩张倍数。
        temporal_kernel_size: 时间轴卷积核大小。
        frequency_kernel_size: 频率轴卷积核大小。
        conv_mode: 局部建模卷积类型。
        conv_groups: 分组数；为 None 时采用 ffn_hidden_dim，实现深度卷积。
        dropout: 门控乘积后的丢弃概率。
        norm_eps: 子模块 LayerNorm 的数值稳定项。
        bias: Conv2d 投影和分组卷积是否使用偏置。
    """

    def __init__(
        self,
        hidden_dim: int,
        ffn_multiplier: int = 1,
        temporal_kernel_size: int = 5,
        frequency_kernel_size: int = 3,
        conv_mode: str = "T-GConv",
        conv_groups: int | None = None,
        dropout: float = 0.0,
        norm_eps: float = 1.0e-5,
        bias: bool = True,
    ):
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim 必须为正数，当前为 {hidden_dim}")
        if ffn_multiplier <= 0:
            raise ValueError(f"ffn_multiplier 必须为正数，当前为 {ffn_multiplier}")
        if conv_mode not in LGM_CONV_MODES:
            raise ValueError(
                f"conv_mode 必须是 {LGM_CONV_MODES} 之一，"
                f"当前为 {conv_mode!r}"
            )
        if not 0.0 <= dropout <= 1.0:
            raise ValueError(f"dropout 必须位于 [0, 1]，当前为 {dropout}")
        if norm_eps <= 0:
            raise ValueError(f"norm_eps 必须为正数，当前为 {norm_eps}")

        self.hidden_dim = hidden_dim
        self.ffn_hidden_dim = hidden_dim * ffn_multiplier
        self.temporal_kernel_size = temporal_kernel_size
        self.frequency_kernel_size = frequency_kernel_size
        self.conv_mode = conv_mode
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """处理 [B, C, F, T] 特征并返回同形状的残差输出。"""
        if x.ndim != 4 or x.shape[1] != self.hidden_dim:
            raise ValueError(
                "x 必须为 [B, C, F, T]，且 "
                f"C={self.hidden_dim}，当前为 {tuple(x.shape)}"
            )

        residual = x
        normalized = _channel_layer_norm(x, self.norm)
        content, gate = self.input_projection(normalized).chunk(2, dim=1)
        content = self._apply_content_convolution(content)
        gated_feature = content * self.gate_activation(gate)
        output = self.output_projection(self.inner_dropout(gated_feature))
        return residual + output

    def extra_repr(self) -> str:
        """返回主要卷积配置，便于打印网络结构。"""
        return (
            f"hidden_dim={self.hidden_dim}, ffn_hidden_dim={self.ffn_hidden_dim}, "
            f"conv_mode={self.conv_mode!r}, conv_groups={self.conv_groups}, "
            f"frequency_kernel_size={self.frequency_kernel_size}, "
            f"temporal_kernel_size={self.temporal_kernel_size}"
        )


class ConditionFusionBlock(nn.Module):
    """由 TF-GCA 和局部门控混合器 LGM 顺序组成的条件融合块。

    参数:
        hidden_dim: 主特征通道数，对应输入 [B, C, F, T] 中的 C。
        condition_dim: ConditionEncoder 输出或其他已编码 DOA 的特征维度。
        tf_gca_mode: TF-GCA 的 Q/K/V 计算模式。
        num_heads: TF-GCA 的注意力头数。
        ffn_multiplier: LGM 的内部通道扩张倍数。
        temporal_kernel_size: 时间轴卷积核大小。
        frequency_kernel_size: 频率轴卷积核大小。
        conv_mode: LGM 卷积模式，默认使用 T-GConv。
        conv_groups: 分组卷积组数；为 None 时自动采用深度卷积。
        dropout: TF-GCA 与 LGM 共享的丢弃概率。

    输入:
        main_feature: [B, hidden_dim, F, T] 主特征。
        condition_feature: [B, condition_dim] 已编码 DOA 条件特征。
    """

    def __init__(
        self,
        hidden_dim: int,
        condition_dim: int,
        tf_gca_mode: str = "standard_folded",
        num_heads: int = 4,
        ffn_multiplier: int = 1,
        temporal_kernel_size: int = 5,
        frequency_kernel_size: int = 3,
        conv_mode: str = "T-GConv",
        conv_groups: int | None = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.tf_gca = TFGCA(
            hidden_dim=hidden_dim,
            condition_dim=condition_dim,
            mode=tf_gca_mode,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.lgm = LGM(
            hidden_dim=hidden_dim,
            ffn_multiplier=ffn_multiplier,
            temporal_kernel_size=temporal_kernel_size,
            frequency_kernel_size=frequency_kernel_size,
            conv_mode=conv_mode,
            conv_groups=conv_groups,
            dropout=dropout,
        )

    def forward(
        self,
        main_feature: torch.Tensor,
        condition_feature: torch.Tensor,
    ) -> torch.Tensor:
        """先执行方向门控交叉注意力，再执行卷积增强 SwiGLU。"""
        x = self.tf_gca(main_feature, condition_feature)
        return self.lgm(x)


class CoarseExtractorBranch(nn.Module):
    """将已编码方向条件注入多个独立 条件融合块。

    参数:
        hidden_dim: 主特征通道数，对应输入 [B, C, F, T] 中的 C。
        condition_dim: 已编码方向条件的特征维度。
        num_blocks: 顺序堆叠的 条件融合块 数量。
        tf_gca_mode: 每个 条件融合块 使用的 TF-GCA 计算模式。
        num_heads: 每个条件融合块中 TF-GCA 的注意力头数。
        ffn_multiplier: 每个 LGM 的隐藏通道扩张倍数。
        temporal_kernel_size: 时间轴卷积核大小。
        frequency_kernel_size: 频率轴卷积核大小。
        conv_mode: LGM 的卷积模式。
        conv_groups: 分组卷积组数；为 None 时采用深度卷积。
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
        tf_gca_mode: str = "standard_folded",
        num_heads: int = 4,
        ffn_multiplier: int = 1,
        temporal_kernel_size: int = 5,
        frequency_kernel_size: int = 3,
        conv_mode: str = "T-GConv",
        conv_groups: int | None = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        if not isinstance(num_blocks, int) or isinstance(num_blocks, bool):
            raise ValueError(f"num_blocks 必须为正整数，当前为 {num_blocks}")
        if num_blocks <= 0:
            raise ValueError(f"num_blocks 必须为正整数，当前为 {num_blocks}")

        self.hidden_dim = hidden_dim
        self.condition_dim = condition_dim
        self.num_blocks = num_blocks
        self.tf_gca_mode = tf_gca_mode
        self.output_dim = hidden_dim
        self.blocks = nn.ModuleList(
            [
                ConditionFusionBlock(
                    hidden_dim=hidden_dim,
                    condition_dim=condition_dim,
                    tf_gca_mode=tf_gca_mode,
                    num_heads=num_heads,
                    ffn_multiplier=ffn_multiplier,
                    temporal_kernel_size=temporal_kernel_size,
                    frequency_kernel_size=frequency_kernel_size,
                    conv_mode=conv_mode,
                    conv_groups=conv_groups,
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
        """返回 CE 分支的主要堆叠配置。"""
        return (
            f"hidden_dim={self.hidden_dim}, num_blocks={self.num_blocks}, "
            f"condition_dim={self.condition_dim}, "
            f"tf_gca_mode={self.tf_gca_mode!r}"
        )


class GridNetV3Block(nn.Module):
    """
    TF-GridNet 的核心构建块，包含三个主要分支：
    1. Intra-frame Full-band Module (帧内全频带建模): 利用 BLSTM 在频率轴上滑动，捕捉一帧内所有频带和通道的空间信息。
    2. Sub-band Temporal Module (子带时序建模): 利用 BLSTM 在时间轴上滑动，独立对每个频率子带的时序动态进行建模。
    3. Cross-frame Self-Attention (跨帧自注意力): 全局自注意力，捕捉跨越长时序列的上下文信息。
    """

    def __getitem__(self, key):
        return getattr(self, key)

    def __init__(
        self,
        emb_dim,  # 特征维度 D
        emb_ks,  # Unfold 内核大小 I
        emb_hs,  # Unfold 步长 J
        hidden_channels,  # BLSTM 隐藏层单元数 H
        n_head=8,  # 注意力头数
        qk_output_channel=4,  # 注意力 Q,K 映射后的通道数
        activation="prelu",
        eps=1e-5,
    ):
        super().__init__()
        assert activation == "prelu"

        in_channels = emb_dim * emb_ks

        # ---------------- Intra-frame (帧内/频率轴) 分支组件 ----------------
        self.intra_norm = nn.LayerNorm(emb_dim, eps=eps)
        # 在频率维度扫描的 BLSTM
        self.intra_rnn = nn.LSTM(
            in_channels, hidden_channels, 1, batch_first=True, bidirectional=True
        )
        # 将 BLSTM 输出映射回原维度
        if emb_ks == emb_hs:
            self.intra_linear = nn.Linear(hidden_channels * 2, in_channels)
        else:
            self.intra_linear = nn.ConvTranspose1d(
                hidden_channels * 2, emb_dim, emb_ks, stride=emb_hs
            )

        # ---------------- Inter-frame (子带/时间轴) 分支组件 ----------------
        self.inter_norm = nn.LayerNorm(emb_dim, eps=eps)
        # 在时间维度扫描的 BLSTM
        self.inter_rnn = nn.LSTM(
            in_channels, hidden_channels, 1, batch_first=True, bidirectional=True
        )
        if emb_ks == emb_hs:
            self.inter_linear = nn.Linear(hidden_channels * 2, in_channels)
        else:
            self.inter_linear = nn.ConvTranspose1d(
                hidden_channels * 2, emb_dim, emb_ks, stride=emb_hs
            )

        # ---------------- Cross-frame Self-Attention 分支组件 ----------------
        E = qk_output_channel
        assert emb_dim % n_head == 0

        # 计算 Q, K, V 的 2D 卷积 (Point-wise Conv)
        self.add_module("attn_conv_Q", nn.Conv2d(emb_dim, n_head * E, 1))
        self.add_module(
            "attn_norm_Q", AllHeadPReLULayerNormalization4DC((n_head, E), eps=eps)
        )

        self.add_module("attn_conv_K", nn.Conv2d(emb_dim, n_head * E, 1))
        self.add_module(
            "attn_norm_K", AllHeadPReLULayerNormalization4DC((n_head, E), eps=eps)
        )

        self.add_module(
            "attn_conv_V", nn.Conv2d(emb_dim, n_head * emb_dim // n_head, 1)
        )
        self.add_module(
            "attn_norm_V",
            AllHeadPReLULayerNormalization4DC((n_head, emb_dim // n_head), eps=eps),
        )

        # 注意力头融合后的映射
        self.add_module(
            "attn_concat_proj",
            nn.Sequential(
                nn.Conv2d(emb_dim, emb_dim, 1),
                get_layer(activation)(),
                LayerNormalization(emb_dim, dim=-3, total_dim=4, eps=eps),
            ),
        )

        self.emb_dim = emb_dim
        self.emb_ks = emb_ks
        self.emb_hs = emb_hs
        self.n_head = n_head

    def forward(self, x):
        """
        x: [B, C, T, F]  (注：在源码中 Q 代表 Freq_bins，即频率维度)
        """
        B, C, old_T, old_Q = x.shape

        # 为了防止 Unfold 操作导致维度损失，先在时间(T)和频率(Q)维度进行 Padding
        olp = self.emb_ks - self.emb_hs
        T = (
            math.ceil((old_T + 2 * olp - self.emb_ks) / self.emb_hs) * self.emb_hs
            + self.emb_ks
        )
        Q = (
            math.ceil((old_Q + 2 * olp - self.emb_ks) / self.emb_hs) * self.emb_hs
            + self.emb_ks
        )

        x = x.permute(0, 2, 3, 1)  # [B, old_T, old_Q, C]
        x = F.pad(x, (0, 0, olp, Q - old_Q - olp, olp, T - old_T - olp))  # [B, T, Q, C]

        # ==================== 1. Intra-frame (帧内全频带建模) ====================
        # 目标：以每个时间帧为单位，沿频率轴扫过，捕捉谐波结构和空间信息
        input_ = x
        intra_rnn = self.intra_norm(input_)  # [B, T, Q, C]

        if self.emb_ks == self.emb_hs:  # 步长 = 核大小 (无重叠)
            # 将 Batch 和 Time 合并，把频率(Q)作为序列长度
            intra_rnn = intra_rnn.view([B * T, -1, self.emb_ks * C])  # [BT, Q//I, I*C]
            intra_rnn, _ = self.intra_rnn(intra_rnn)  # [BT, Q//I, H]
            intra_rnn = self.intra_linear(intra_rnn)  # [BT, Q//I, I*C]
            intra_rnn = intra_rnn.view([B, T, Q, C])
        else:  # 有重叠 (使用 unfold)
            intra_rnn = intra_rnn.view([B * T, Q, C])  # [BT, Q, C]
            intra_rnn = intra_rnn.transpose(1, 2)  # [BT, C, Q]
            # Unfold: 在频率轴上滑动窗口抓取局部特征
            intra_rnn = F.unfold(
                intra_rnn[..., None], (self.emb_ks, 1), stride=(self.emb_hs, 1)
            )  # [BT, C*I, Seq]
            intra_rnn = intra_rnn.transpose(1, 2)  # [BT, Seq, C*I]

            intra_rnn, _ = self.intra_rnn(intra_rnn)  # BLSTM 沿频率滑动: [BT, Seq, H]

            intra_rnn = intra_rnn.transpose(1, 2)  # [BT, H, Seq]
            intra_rnn = self.intra_linear(intra_rnn)  # Deconv1D 恢复维度: [BT, C, Q]
            intra_rnn = intra_rnn.view([B, T, C, Q])
            intra_rnn = intra_rnn.transpose(-2, -1)  # [B, T, Q, C]

        intra_rnn = intra_rnn + input_  # 残差连接: [B, T, Q, C]

        # 为进入下一阶段准备：调换 T 和 Q，使得在下一步中，T(时间) 成为序列长度
        intra_rnn = intra_rnn.transpose(1, 2)  # [B, Q, T, C]

        # ==================== 2. Inter-frame (子带时序建模) ====================
        # 目标：以每个频带为单位，沿时间轴扫过，模拟子带滤波/消除混响拖尾
        input_ = intra_rnn
        inter_rnn = self.inter_norm(input_)  # [B, Q, T, C]

        if self.emb_ks == self.emb_hs:
            # 将 Batch 和 频率(Q) 合并，把时间(T)作为序列长度
            inter_rnn = inter_rnn.view([B * Q, -1, self.emb_ks * C])  # [BQ, T//I, I*C]
            inter_rnn, _ = self.inter_rnn(inter_rnn)  # [BQ, T//I, H]
            inter_rnn = self.inter_linear(inter_rnn)  # [BQ, T//I, I*C]
            inter_rnn = inter_rnn.view([B, Q, T, C])
        else:
            inter_rnn = inter_rnn.view(B * Q, T, C)  # [BQ, T, C]
            inter_rnn = inter_rnn.transpose(1, 2)  # [BQ, C, T]
            # Unfold: 在时间轴上滑动窗口
            inter_rnn = F.unfold(
                inter_rnn[..., None], (self.emb_ks, 1), stride=(self.emb_hs, 1)
            )  # [BQ, C*I, Seq]
            inter_rnn = inter_rnn.transpose(1, 2)  # [BQ, Seq, C*I]

            inter_rnn, _ = self.inter_rnn(inter_rnn)  # BLSTM 沿时间滑动: [BQ, Seq, H]

            inter_rnn = inter_rnn.transpose(1, 2)  # [BQ, H, Seq]
            inter_rnn = self.inter_linear(inter_rnn)  # [BQ, C, T]
            inter_rnn = inter_rnn.view([B, Q, C, T])
            inter_rnn = inter_rnn.transpose(-2, -1)  # [B, Q, T, C]

        inter_rnn = inter_rnn + input_  # 残差连接: [B, Q, T, C]

        # 调回原始维度顺序 [B, C, T, Q]，去除 padding
        inter_rnn = inter_rnn.permute(0, 3, 2, 1)  # [B, C, T, Q]
        inter_rnn = inter_rnn[..., olp : olp + old_T, olp : olp + old_Q]
        batch = inter_rnn

        # ==================== 3. Cross-frame Self-Attention (跨帧自注意力) ====================
        # 目标：对整个话语级别进行注意力计算，弥补 BLSTM 感受野信息流动慢的问题
        Q_ten = self["attn_norm_Q"](self["attn_conv_Q"](batch))  # [B, n_head, C, T, Q]
        K_ten = self["attn_norm_K"](self["attn_conv_K"](batch))  # [B, n_head, C, T, Q]
        V_ten = self["attn_norm_V"](self["attn_conv_V"](batch))  # [B, n_head, C, T, Q]

        Q_ten = Q_ten.view(-1, *Q_ten.shape[2:])  # [B*n_head, C, T, Q]
        K_ten = K_ten.view(-1, *K_ten.shape[2:])  # [B*n_head, C, T, Q]
        V_ten = V_ten.view(-1, *V_ten.shape[2:])  # [B*n_head, C, T, Q]

        # 将 C(通道) 和 Q(频率) 维度合并，把 T 作为主要序列单元进行 Attention
        Q_ten = Q_ten.transpose(1, 2).flatten(start_dim=2)  # [B*n_head, T, C*Q]

        K_ten = (
            K_ten.transpose(2, 3).contiguous().view([B * self.n_head, -1, old_T])
        )  # [B*n_head, C*Q, T]

        V_ten = V_ten.transpose(1, 2)  # [B*n_head, T, C, Q]
        old_shape = V_ten.shape
        V_ten = V_ten.flatten(start_dim=2)  # [B*n_head, T, C*Q]

        emb_dim_attn = Q_ten.shape[-1]

        # Attention Matrix = Softmax(Q * K^T / sqrt(d))
        attn_mat = torch.matmul(Q_ten, K_ten) / (emb_dim_attn**0.5)  # [B*n_head, T, T]
        attn_mat = F.softmax(attn_mat, dim=2)  # [B*n_head, T, T]

        # 融合 Value
        V_ten = torch.matmul(attn_mat, V_ten)  # [B*n_head, T, C*Q]

        # 还原形状
        V_ten = V_ten.reshape(old_shape)  # [B*n_head, T, C, Q]
        V_ten = V_ten.transpose(1, 2)  # [B*n_head, C, T, Q]
        emb_dim_attn = V_ten.shape[1]

        # 多头拼接合并
        batch = V_ten.contiguous().view(
            [B, self.n_head * emb_dim_attn, old_T, old_Q]
        )  # [B, C, T, Q])
        batch = self["attn_concat_proj"](batch)  # 经过线性层融合: [B, C, T, Q])

        out = batch + inter_rnn  # 最终残差连接
        return out


# ---------- (以下为归一化组件和测试脚本，逻辑较直观) ----------
class LayerNormalization(nn.Module):
    # 标准的沿指定维度的 LayerNorm
    def __init__(self, input_dim, dim=1, total_dim=4, eps=1e-5):
        super().__init__()
        self.dim = dim if dim >= 0 else total_dim + dim
        param_size = [1 if ii != self.dim else input_dim for ii in range(total_dim)]
        self.gamma = nn.Parameter(torch.Tensor(*param_size).to(torch.float32))
        self.beta = nn.Parameter(torch.Tensor(*param_size).to(torch.float32))
        nn.init.ones_(self.gamma)
        nn.init.zeros_(self.beta)
        self.eps = eps

    @torch.amp.autocast("cuda", enabled=False)
    def forward(self, x):
        if x.ndim - 1 < self.dim:
            raise ValueError(
                f"Expect x to have {self.dim + 1} dimensions, but got {x.ndim}"
            )
        if x.dtype in HALF_PRECISION_DTYPES:
            dtype = x.dtype
            x = x.float()
        else:
            dtype = None
        mu_ = x.mean(dim=self.dim, keepdim=True)
        std_ = torch.sqrt(x.var(dim=self.dim, unbiased=False, keepdim=True) + self.eps)
        x_hat = ((x - mu_) / std_) * self.gamma + self.beta
        return x_hat.to(dtype=dtype) if dtype else x_hat


class AllHeadPReLULayerNormalization4DC(nn.Module):
    # 针对自注意力多头设计的专属归一化模块
    def __init__(self, input_dimension, eps=1e-5):
        super().__init__()
        assert len(input_dimension) == 2, input_dimension
        H, E = input_dimension
        param_size = [1, H, E, 1, 1]
        self.gamma = Parameter(torch.Tensor(*param_size).to(torch.float32))
        self.beta = Parameter(torch.Tensor(*param_size).to(torch.float32))
        init.ones_(self.gamma)
        init.zeros_(self.beta)
        self.act = nn.PReLU(num_parameters=H, init=0.25)
        self.eps = eps
        self.H = H
        self.E = E

    def forward(self, x):
        assert x.ndim == 4
        B, _, T, F = x.shape
        x = x.view([B, self.H, self.E, T, F])
        x = self.act(x)  # [B,H,E,T,F]
        stat_dim = (2,)
        mu_ = x.mean(dim=stat_dim, keepdim=True)  # [B,H,1,T,1]
        std_ = torch.sqrt(
            x.var(dim=stat_dim, unbiased=False, keepdim=True) + self.eps
        )  # [B,H,1,T,1]
        x = ((x - mu_) / std_) * self.gamma + self.beta  # [B,H,E,T,F]
        return x


class TFGridNet(nn.Module):
    """特征域 TF-GridNet 主干，输出单通道复数频谱。"""

    def __init__(
        self,
        input_dim: int,
        n_layers: int = 6,
        lstm_hidden_units: int = 192,
        attn_n_head: int = 4,
        attn_qk_output_channel: int = 4,
        emb_dim: int = 48,
        emb_ks: int = 4,
        emb_hs: int = 1,
        activation: str = "prelu",
        eps: float = 1.0e-5,
    ):
        """初始化 TF-GridNet 的卷积、时频块和复频谱输出层。"""
        super().__init__()
        if input_dim <= 0:
            raise ValueError(f"input_dim 必须为正数，当前为 {input_dim}")
        if n_layers <= 0:
            raise ValueError(f"n_layers 必须为正数，当前为 {n_layers}")
        if lstm_hidden_units <= 0:
            raise ValueError(
                f"lstm_hidden_units 必须为正数，当前为 {lstm_hidden_units}"
            )
        if attn_n_head <= 0:
            raise ValueError(f"attn_n_head 必须为正数，当前为 {attn_n_head}")
        if emb_dim <= 0 or emb_dim % attn_n_head != 0:
            raise ValueError(
                f"emb_dim 必须为正数且能被 attn_n_head 整除，当前为 "
                f"emb_dim={emb_dim}, attn_n_head={attn_n_head}"
            )
        if emb_ks <= 0 or emb_hs <= 0 or emb_hs > emb_ks:
            raise ValueError(
                f"必须满足 emb_ks>=emb_hs>0，当前为 emb_ks={emb_ks}, emb_hs={emb_hs}"
            )
        if eps <= 0:
            raise ValueError(f"eps 必须为正数，当前为 {eps}")

        t_ksize = 3
        ks, padding = (t_ksize, 3), (t_ksize // 2, 1)
        self.input_dim = input_dim
        self.emb_dim = emb_dim
        self.n_layers = n_layers
        self.conv = nn.Sequential(
            nn.Conv2d(input_dim, emb_dim, ks, padding=padding),
            nn.GroupNorm(1, emb_dim, eps=eps),
        )
        self.blocks = nn.ModuleList(
            [
                GridNetV3Block(
                    emb_dim,
                    emb_ks,
                    emb_hs,
                    lstm_hidden_units,
                    n_head=attn_n_head,
                    qk_output_channel=attn_qk_output_channel,
                    activation=activation,
                    eps=eps,
                )
                for _ in range(n_layers)
            ]
        )
        self.deconv = nn.ConvTranspose2d(emb_dim, 2, ks, padding=padding)

    def forward(self, fused_feature: torch.Tensor) -> torch.Tensor:
        """将 [B,C,F,T] 融合特征映射为 [B,F,T] 复数频谱。"""
        if fused_feature.ndim != 4 or fused_feature.shape[1] != self.input_dim:
            raise ValueError(
                "fused_feature 必须为 [B,input_dim,F,T]，且 "
                f"input_dim={self.input_dim}，当前为 {tuple(fused_feature.shape)}"
            )
        batch = fused_feature.transpose(2, 3).contiguous()
        batch = self.conv(batch)
        for block in self.blocks:
            batch = block(batch)
        batch = self.deconv(batch)
        batch = batch.transpose(2, 3).contiguous()
        return torch.complex(batch[:, 0], batch[:, 1])


class CORE(nn.Module):
    """组装可选 CE 分支与 TF-GridNet 精细增强器 FE 的 CORE。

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
        use_input_normalization: bool = True,

        # 粗提取器（CE）分支
        use_spectral_branch: bool = True,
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
        tf_gca_mode: str = "swapped_explicit",
        num_heads: int = 4,

        # 局部门控模块（LGM）
        ffn_multiplier: int = 1,
        conv_mode: str = "T-GConv",
        temporal_kernel_size: int = 5,
        frequency_kernel_size: int = 3,
        conv_groups: int | None = 16,
        dropout: float = 0.0,

        # 精细增强器（FE）
        fe_projection_dim: int | None = None,
        tfgridnet_n_layers: int = 2,
        tfgridnet_emb_dim: int = 64,
        tfgridnet_lstm_hidden_units: int = 128,
        tfgridnet_attn_n_head: int = 4,
        tfgridnet_attn_qk_output_channel: int = 4,
        tfgridnet_emb_ks: int = 2,
        tfgridnet_emb_hs: int = 1,
        tfgridnet_activation: str = "prelu",
        tfgridnet_eps: float = 1.0e-5,
    ):
        """初始化可配置的 CORE-DSE。

        音频输入与 STFT:
            stft_length: STFT 窗长和 FFT 点数。
            stft_shift: STFT 帧移。
            sample_rate: 输入波形采样率，用于复指数 DOA 编码。
            n_channels: 输入麦克风通道数。
            use_input_normalization: 是否按混合波形标准差缩放，并在输出时恢复尺度。

        粗提取器（CE）分支:
            use_spectral_branch: 是否启用频谱分支。
            spectral_num_blocks: 频谱分支的 条件融合块 数量；为 0 时输出
                原始特征。
            spectral_ce_hidden_dim: 频谱 CE 分支的特征通道数。
            use_ipd_branch: 是否启用 IPD 分支。
            ipd_num_blocks: IPD 分支的 条件融合块 数量；为 0 时输出原始特征。
            ipd_ce_hidden_dim: IPD CE 分支的特征通道数。

        方向编码与条件融合:
            encoding_type: DOA 条件编码类型，可选 one_hot、complex_exp、
                fourier、spherical_harmonic。
            spherical_order: 球谐编码阶数。
            one_hot_num_classes: one-hot 编码的方向类别数。
            fourier_order: Fourier 编码采用的最高展开阶数。
            tf_gca_mode: TF-GCA 计算模式，可选 standard_folded、
                standard_explicit、swapped_explicit、swapped_folded。
            num_heads: 每个条件融合块中 TF-GCA 的注意力头数。

        局部门控模块（LGM）:
            ffn_multiplier: LGM 的内部通道扩张倍数。
            conv_mode: 两个分支共享的 LGM 卷积模式。
            temporal_kernel_size: 时间轴卷积核大小。
            frequency_kernel_size: 频率轴卷积核大小。
            conv_groups: 分组卷积组数；为 None 时采用深度卷积。
            dropout: 两个 CE 分支中 TF-GCA 与 LGM 的丢弃概率。

        精细增强器（FE）:
            fe_projection_dim: 主干输入投影维度；为 None 时不使用投影。
            tfgridnet_n_layers, tfgridnet_emb_dim: 主干块数和嵌入维度。
            tfgridnet_lstm_hidden_units: 双向 LSTM 的单向隐藏维度。
            tfgridnet_attn_n_head, tfgridnet_attn_qk_output_channel: 注意力头数与查询/键投影通道数。
            tfgridnet_emb_ks, tfgridnet_emb_hs: 时频分块核大小和步长。
            tfgridnet_activation: 激活函数，当前仅支持 prelu。
            tfgridnet_eps: FE 各归一化层使用的稳定项。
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
        if not isinstance(use_input_normalization, bool):
            raise TypeError("use_input_normalization 必须是 bool")
        if encoding_type not in CONDITION_ENCODING_TYPES:
            raise ValueError(
                f"encoding_type 必须是 {CONDITION_ENCODING_TYPES} 之一，"
                f"当前为 {encoding_type!r}"
            )
        if tf_gca_mode not in TF_GCA_MODES:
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
        self.use_input_normalization = use_input_normalization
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
        self.tf_gca_mode = tf_gca_mode
        self.conv_mode = conv_mode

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

        input_feature_dim = 2 * n_channels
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
            "tf_gca_mode": tf_gca_mode,
            "num_heads": num_heads,
            "ffn_multiplier": ffn_multiplier,
            "temporal_kernel_size": temporal_kernel_size,
            "frequency_kernel_size": frequency_kernel_size,
            "conv_mode": conv_mode,
            "conv_groups": conv_groups,
            "dropout": dropout,
        }

        # CE 消融时不创建无效投影和分支参数，原始特征直接参与拼接。
        self.spectral_feature_projection = None
        self.spectral_ce_branch = None
        if use_spectral_branch and spectral_num_blocks > 0:
            self.spectral_feature_projection = nn.Conv2d(
                input_feature_dim,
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
                input_feature_dim,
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
                else input_feature_dim
            )
        if use_ipd_branch:
            self.ce_output_dim += (
                ipd_ce_hidden_dim if ipd_num_blocks > 0 else input_feature_dim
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
        self.tfgridnet_activation = tfgridnet_activation
        self.tfgridnet_eps = tfgridnet_eps
        self.tf_gridnet = TFGridNet(
            input_dim=self.fe_input_dim,
            n_layers=tfgridnet_n_layers,
            lstm_hidden_units=tfgridnet_lstm_hidden_units,
            attn_n_head=tfgridnet_attn_n_head,
            attn_qk_output_channel=tfgridnet_attn_qk_output_channel,
            emb_dim=tfgridnet_emb_dim,
            emb_ks=tfgridnet_emb_ks,
            emb_hs=tfgridnet_emb_hs,
            activation=tfgridnet_activation,
            eps=tfgridnet_eps,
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
            spectral_feature = torch.cat(
                (noisy_stft.real, noisy_stft.imag),
                dim=1,
            )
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

    def forward(
        self,
        noisy_td: torch.Tensor,
        target_dirs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """按开关缩放混合波形，融合可选分支并恢复增强波形的原始尺度。"""
        original_length = noisy_td.shape[-1]
        amplitude = None
        if self.use_input_normalization:
            noisy_td, amplitude = normalize_tfgridnet_waveform(noisy_td)
        noisy_stft = self._get_stft(noisy_td)
        fused_feature = self._extract_ce_feature_from_stft(noisy_stft, target_dirs)
        if self.fe_input_projection is not None:
            fused_feature = self.fe_input_projection(fused_feature)
        estimated_stft = self.tf_gridnet(fused_feature)
        waveform = self._get_istft(estimated_stft, original_length)
        return waveform if amplitude is None else waveform * amplitude.squeeze(1)

    def extra_repr(self) -> str:
        """返回可选 CE 分支与 TF-GridNet 精细增强器的主要配置。"""
        return (
            f"n_channels={self.n_channels}, "
            f"spectral_ce_hidden_dim={self.spectral_ce_hidden_dim}, "
            f"ipd_ce_hidden_dim={self.ipd_ce_hidden_dim}, "
            f"spectral_num_blocks={self.spectral_num_blocks}, "
            f"ipd_num_blocks={self.ipd_num_blocks}, conv_mode={self.conv_mode!r}, "
            f"use_spectral_branch={self.use_spectral_branch}, "
            f"use_ipd_branch={self.use_ipd_branch}, "
            f"concat_direct_doa_feature={self.concat_direct_doa_feature}, "
            f"encoding_type={self.encoding_type!r}, "
            f"tf_gca_mode={self.tf_gca_mode!r}, "
            f"use_input_normalization={self.use_input_normalization}, "
            f"ce_output_dim={self.ce_output_dim}, "
            f"fe_input_dim={self.fe_input_dim}, "
            f"tfgridnet_activation={self.tfgridnet_activation!r}, "
            f"tfgridnet_eps={self.tfgridnet_eps}"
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
        Frontend 包含已启用的分支输入投影、CoarseExtractorBranch 和可选主干输入投影，
        不包含 STFT、IPD、ConditionEncoder 或 ISTFT；Total 为
        Frontend 与 Backbone 之和。TF-GCA 的投影、门控、权重折叠和 BMM
        按所选模式由自定义 ptflops Hook 统一统计。
    """

    class _TFGCAProfileWrapper(nn.Module):
        """将双输入 TF-GCA 适配为 ptflops 所需的单输入模块。"""

        def __init__(self, module: nn.Module):
            super().__init__()
            self.module = module
            self.register_buffer(
                "condition_feature",
                torch.zeros(1, module.condition_dim),
            )

        def forward(self, main_feature: torch.Tensor) -> torch.Tensor:
            """扩展固定条件特征并调用 TF-GCA。"""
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
    def _normalization_macs(module, inputs, output):
        """补充功能式仿射归一化，保留子 PReLU 的原生计数。"""
        del module, output
        return int(2 * inputs[0].numel())

    @staticmethod
    def _attention_macs(module, inputs, output):
        """补充跨帧注意力的两次矩阵乘法、缩放和 softmax。"""
        del output
        n_batch, channels, n_times, n_freq = inputs[0].shape
        matrix_macs = n_batch * n_times**2 * n_freq * (
            module.n_head * module.attn_norm_Q.E + channels
        )
        scaling_and_softmax_macs = 2 * n_batch * module.n_head * n_times**2
        return int(matrix_macs + scaling_and_softmax_macs)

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
                additional_macs_hooks={
                    LayerNormalization: self._normalization_macs,
                    AllHeadPReLULayerNormalization4DC: self._normalization_macs,
                    GridNetV3Block: self._attention_macs,
                },
                as_strings=False,
                print_per_layer_stat=False,
                verbose=False,
                backend_specific_config={"count_functional": False},
            )
        return int(macs * self.batch_size), int(params)

    def _profile_tf_gca(self, module: nn.Module) -> tuple[int, int]:
        """通过单输入适配器统计一个 TF-GCA。"""
        wrapper = self._TFGCAProfileWrapper(module)
        return self._profile_module(
            wrapper,
            (module.hidden_dim, self.n_freq, self.n_times),
            custom_modules_hooks={
                type(module): self._tf_gca_macs_hook,
            },
        )

    def profile(self) -> dict[str, float | int]:
        """统计分支投影、CE、主干输入投影和 Backbone。"""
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
                macs, params = self._profile_tf_gca(block.tf_gca)
                tf_gca_macs += macs
                tf_gca_params += params

                lgm = block.lgm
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
            + lgm_macs
            + fe_projection_macs
        )
        ce_params = (
            input_projection_params
            + tf_gca_params
            + lgm_params
            + fe_projection_params
        )
        fe_macs, fe_params = self._profile_module(
            self.model.tf_gridnet,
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
            "lgm_macs": lgm_macs,
            "fe_projection_macs": fe_projection_macs,
            "ce_macs": ce_macs,
            "fe_macs": fe_macs,
            "total_macs": total_macs,
            "input_projection_params": input_projection_params,
            "tf_gca_params": tf_gca_params,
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
        _ComplexityReport.print_breakdown(
            "CE Breakdown",
            stats,
            (
                ("Input Projection", "input_projection"),
                ("TF-GCA", "tf_gca"),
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
    # 直接使用模型与统一统计类的默认参数。
    torch.manual_seed(16)
    core_net = CORE().cpu().eval()
    try:
        COREComplexityProfiler(core_net).print_report()
    except Exception as error:
        print(f"ptflops complexity check failed (optional): {error}")
