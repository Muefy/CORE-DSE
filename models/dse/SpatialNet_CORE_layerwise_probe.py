"""SpatialNet-CORE 逐层 Probe 底座，按需导出 CE、各完整主干层特征和原生 TF-GCA gate。

模型默认使用完整方向注入，且支持消融模式用于可视化和对照。

CORE 的音频参数保留位置接口，其余配置按 CE、方向条件、LGM 和 FE 分组并使用关键字传入。
波形入口按参考麦的时频幅度归一化，重建前恢复原幅度尺度。
"""

import copy
import math
import sys
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn.init as init
from torch import Tensor, nn
from torch.nn import MultiheadAttention
from torch.nn.parameter import Parameter

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from models.input_scaling import normalize_spatialnet_spectrum


CONDITION_ENCODING_TYPES = ("one_hot", "complex_exp", "fourier", "spherical_harmonic")
TF_GCA_MODES = (
    "standard_folded",
    "standard_explicit",
    "swapped_explicit",
    "swapped_folded",
)
CONDITION_FUSION_TYPES = (
    "tf_gca",
    "film",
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
        """初始化由方向条件生成的缩放与偏移投影。"""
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
        output = (
            scale[:, :, None, None] * main_feature
            + shift[:, :, None, None]
        )
        return self.dropout(output)

    def extra_repr(self) -> str:
        """返回 FiLM 的主要维度配置。"""
        return (
            f"hidden_dim={self.hidden_dim}, "
            f"condition_dim={self.condition_dim}"
        )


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
        """初始化逐时频方向门控所需的注意力投影。"""
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim 必须为正数，当前为 {hidden_dim}")
        if condition_dim <= 0:
            raise ValueError(f"condition_dim 必须为正数，当前为 {condition_dim}")
        if mode not in TF_GCA_MODES:
            raise ValueError(
                f"mode 必须是 {TF_GCA_MODES} 之一，当前为 {mode!r}"
            )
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
        # 观测状态无需随模型权重保存。
        self.capture_gate = False
        self.last_gates = None

    def _record_gate(self, gates: torch.Tensor) -> None:
        """按需缓存激活后的 [B, H, F, T] gate，避免保留计算图。"""
        if self.capture_gate:
            if gates.ndim != 4:
                raise ValueError("gate 观测张量必须为 [B, H, F, T]")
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

        dynamic_gate_weight, dynamic_gate_bias = (
            self._build_standard_dynamic_gate(key_heads)
        )
        gate_logits = (
            torch.bmm(dynamic_gate_weight, query_flat)
            + dynamic_gate_bias.unsqueeze(-1)
        ) * self.scale
        gates = self.gate_activation(gate_logits)
        self._record_gate(gates.reshape(n_batch, self.num_heads, n_freq, n_times))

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
        dynamic_gate_weight, dynamic_gate_bias = (
            self._build_swapped_dynamic_gate(query_heads)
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
        self._record_gate(gates.squeeze(2))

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
        ffn_multiplier: FFN 内部通道相对 hidden_dim 的扩张倍数，可取正小数。
        temporal_kernel_size: 时间轴卷积核大小。
        frequency_kernel_size: 频率轴卷积核大小。
        conv_mode: 局部建模卷积类型。
        conv_groups: 分组数；为 None 时采用 ffn_hidden_dim，实现深度卷积。
        projection_groups: 输入与输出 1x1 投影共用的分组数，1 表示密集投影。
        use_channel_shuffle: 是否在输入投影前执行无参数 Channel Shuffle。
        bypass_ratio: 旁路隐藏通道比例；0 表示不启用局部/旁路双路径。
        use_low_rank_fusion: 是否在输出投影前启用低秩跨组残差融合。
        low_rank_dim: 低秩融合的中间通道数。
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
        bypass_ratio: float = 0.0,
        use_low_rank_fusion: bool = False,
        low_rank_dim: int | None = 16,
        dropout: float = 0.0,
        norm_eps: float = 1.0e-5,
        bias: bool = True,
    ):
        """初始化局部卷积、门控投影和残差连接。"""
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
        if not 0.0 <= bypass_ratio < 1.0:
            raise ValueError("bypass_ratio 必须位于 [0, 1)，当前为 " f"{bypass_ratio}")
        if not isinstance(use_low_rank_fusion, bool):
            raise TypeError("use_low_rank_fusion 必须是 bool")
        if low_rank_dim is not None and (
            not isinstance(low_rank_dim, int)
            or isinstance(low_rank_dim, bool)
            or low_rank_dim <= 0
        ):
            raise ValueError(
                "low_rank_dim 必须为正整数或 None，" f"当前为 {low_rank_dim}"
            )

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
        self.bypass_ratio = bypass_ratio
        self.use_low_rank_fusion = use_low_rank_fusion
        self.low_rank_dim = low_rank_dim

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
        self.bypass_hidden_dim = 0
        self.local_hidden_dim = self.ffn_hidden_dim
        if bypass_ratio > 0.0:
            self.bypass_hidden_dim = round(self.group_hidden_dim * bypass_ratio)
            if not 0 < self.bypass_hidden_dim < self.group_hidden_dim:
                raise ValueError(
                    "bypass_ratio 在当前 ffn_hidden_dim/projection_groups 下 "
                    "必须产生至少 1 个旁路和 1 个局部通道"
                )
            self.local_hidden_dim = self.ffn_hidden_dim - (
                self.bypass_hidden_dim * projection_groups
            )
        self.conv_groups = self.local_hidden_dim if conv_groups is None else conv_groups
        if use_low_rank_fusion and (
            low_rank_dim is None or low_rank_dim > self.ffn_hidden_dim
        ):
            raise ValueError(
                "启用低秩融合时，low_rank_dim 必须位于 " f"[1, {self.ffn_hidden_dim}]"
            )

        if self.conv_groups <= 0:
            raise ValueError(f"conv_groups 必须为正数，当前为 {self.conv_groups}")
        if conv_mode != "SwiGLU" and self.local_hidden_dim % self.conv_groups != 0:
            raise ValueError(
                f"local_hidden_dim ({self.local_hidden_dim}) 必须能被 conv_groups "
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
                self.local_hidden_dim,
                self.local_hidden_dim,
                kernel_size=(1, temporal_kernel_size),
                padding=(0, temporal_kernel_size // 2),
                groups=self.conv_groups,
                bias=bias,
            )
        if conv_mode in {"F-GConv", "TF-DPGConv", "FT-DPGConv"}:
            self.frequency_group_conv = nn.Conv2d(
                self.local_hidden_dim,
                self.local_hidden_dim,
                kernel_size=(frequency_kernel_size, 1),
                padding=(frequency_kernel_size // 2, 0),
                groups=self.conv_groups,
                bias=bias,
            )
        if conv_mode == "2D-GConv":
            self.group_conv_2d = nn.Conv2d(
                self.local_hidden_dim,
                self.local_hidden_dim,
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
        self.low_rank_down = None
        self.low_rank_up = None
        if use_low_rank_fusion:
            self.low_rank_down = nn.Conv2d(
                self.ffn_hidden_dim,
                low_rank_dim,
                kernel_size=1,
                bias=False,
            )
            self.low_rank_up = nn.Conv2d(
                low_rank_dim,
                self.ffn_hidden_dim,
                kernel_size=1,
                bias=False,
            )
            nn.init.zeros_(self.low_rank_up.weight)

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

    def _apply_dual_path(
        self, content: torch.Tensor, gate: torch.Tensor
    ) -> torch.Tensor:
        """执行局部卷积子组与旁路子组的门控融合。"""
        if self.bypass_hidden_dim == 0:
            content = self._apply_content_convolution(content)
            return content * self.gate_activation(gate)

        n_batch, _, n_freq, n_times = content.shape
        content = content.reshape(
            n_batch,
            self.projection_groups,
            self.group_hidden_dim,
            n_freq,
            n_times,
        )
        gate = gate.reshape_as(content)
        local_width = self.group_hidden_dim - self.bypass_hidden_dim
        local_content = content[:, :, :local_width]
        bypass_content = content[:, :, local_width:]
        local_gate = gate[:, :, :local_width]
        bypass_gate = gate[:, :, local_width:]
        local_content = self._apply_content_convolution(
            local_content.reshape(n_batch, self.local_hidden_dim, n_freq, n_times)
        )
        local_gate = local_gate.reshape(n_batch, self.local_hidden_dim, n_freq, n_times)
        bypass_content = bypass_content.reshape(
            n_batch,
            self.bypass_hidden_dim * self.projection_groups,
            n_freq,
            n_times,
        )
        bypass_gate = bypass_gate.reshape_as(bypass_content)
        local_feature = local_content * self.gate_activation(local_gate)
        bypass_feature = bypass_content * self.gate_activation(bypass_gate)
        local_feature = local_feature.reshape(
            n_batch, self.projection_groups, local_width, n_freq, n_times
        )
        bypass_feature = bypass_feature.reshape(
            n_batch,
            self.projection_groups,
            self.bypass_hidden_dim,
            n_freq,
            n_times,
        )
        return torch.cat((local_feature, bypass_feature), dim=2).reshape(
            n_batch, self.ffn_hidden_dim, n_freq, n_times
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
        gated_feature = self._apply_dual_path(content, gate)
        if self.low_rank_down is not None:
            gated_feature = gated_feature + self.low_rank_up(
                self.low_rank_down(gated_feature)
            )
        output = self.output_projection(self.inner_dropout(gated_feature))
        return residual + output

    def extra_repr(self) -> str:
        """返回主要卷积配置，便于打印网络结构。"""
        return (
            f"hidden_dim={self.hidden_dim}, ffn_hidden_dim={self.ffn_hidden_dim}, "
            f"conv_mode={self.conv_mode!r}, conv_groups={self.conv_groups}, "
            f"projection_groups={self.projection_groups}, "
            f"channel_shuffle={self.use_channel_shuffle}, "
            f"bypass_ratio={self.bypass_ratio}, "
            f"low_rank_dim={self.low_rank_dim if self.use_low_rank_fusion else None}, "
            f"frequency_kernel_size={self.frequency_kernel_size}, "
            f"temporal_kernel_size={self.temporal_kernel_size}"
        )


class ConditionFusionBlock(nn.Module):
    """由可选条件融合和 LGM 组成的即插即用 条件融合块。

    参数:
        hidden_dim: 主特征通道数，对应输入 [B, C, F, T] 中的 C。
        condition_dim: ConditionEncoder 输出或其他已编码 DOA 的特征维度。
        condition_fusion_type: 条件融合类型，可选 tf_gca 或 film。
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
        bypass_ratio: 旁路隐藏通道比例，0 表示关闭双路径。
        use_low_rank_fusion: 是否启用低秩跨组残差融合。
        low_rank_dim: 低秩融合中间通道数。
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
        bypass_ratio: float = 0.0,
        use_low_rank_fusion: bool = False,
        low_rank_dim: int | None = 16,
        dropout: float = 0.0,
    ):
        """初始化由条件融合和局部门控组成的时频处理块。"""
        super().__init__()
        if condition_fusion_type not in CONDITION_FUSION_TYPES:
            raise ValueError(
                f"condition_fusion_type 必须是 {CONDITION_FUSION_TYPES} 之一，"
                f"当前为 {condition_fusion_type!r}"
            )
        if not isinstance(use_lgm, bool):
            raise TypeError("use_lgm 必须是 bool")
        ffn_multiplier = _validate_ffn_multiplier(ffn_multiplier)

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
                bypass_ratio=bypass_ratio,
                use_low_rank_fusion=use_low_rank_fusion,
                low_rank_dim=low_rank_dim,
                dropout=dropout,
            )
            if use_lgm
            else None
        )

    def forward(
        self,
        main_feature: torch.Tensor,
        condition_feature: torch.Tensor,
    ) -> torch.Tensor:
        """依次执行所选条件融合和可选的局部门控混合器 LGM。"""
        if self.tf_gca is not None:
            x = self.tf_gca(main_feature, condition_feature)
        else:
            x = self.film(main_feature, condition_feature)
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
        bypass_ratio: 所有 条件融合块 的旁路隐藏通道比例。
        use_low_rank_fusion: 是否在所有 条件融合块 中启用低秩融合。
        low_rank_dim: 所有 条件融合块 的低秩融合中间通道数。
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
        bypass_ratio: float = 0.0,
        use_low_rank_fusion: bool = False,
        low_rank_dim: int | None = 16,
        dropout: float = 0.0,
    ):
        """初始化按顺序处理粗提取特征的条件融合块。"""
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
        self.bypass_ratio = bypass_ratio
        self.use_low_rank_fusion = use_low_rank_fusion
        self.low_rank_dim = low_rank_dim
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
                    bypass_ratio=bypass_ratio,
                    use_low_rank_fusion=use_low_rank_fusion,
                    low_rank_dim=low_rank_dim,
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
            f"use_channel_shuffle={self.use_channel_shuffle}, "
            f"bypass_ratio={self.bypass_ratio}, "
            f"low_rank_dim={self.low_rank_dim if self.use_low_rank_fusion else None}"
        )


class LinearGroup(nn.Module):
    """为每个压缩通道独立执行全频带线性映射。"""

    def __init__(
        self, in_features: int, out_features: int, num_groups: int, bias: bool = True
    ) -> None:
        """初始化每组独立的全频带线性映射。"""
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
        """shape [..., group, feature]"""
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
        """初始化指定输入布局的层归一化。"""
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
        """初始化指定输入布局的分组归一化。"""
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
# SpatialNet core layer
# 当前版本固定使用默认 LN/GN 组合，不保留归一化消融实现。
# ============================================================

class SpatialNetLayer(nn.Module):
    """Cross-band (frequency) + narrow-band (time) dual-path block."""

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
        condition_fusion_block: nn.Module | None = None,
    ) -> None:
        """初始化跨频带和窄带时序模块。"""
        super().__init__()
        self.condition_fusion_block = condition_fusion_block
        f_conv_groups = conv_groups[0]
        t_conv_groups = conv_groups[1]
        f_kernel_size = kernel_size[0]
        t_kernel_size = kernel_size[1]

        # cross-band block: frequency-convolutional module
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

        # full-band linear module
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

        # narrow-band block: MHSA + T-ConvFFN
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

    def forward(
        self,
        x: Tensor,
        att_mask: Optional[Tensor] = None,
        condition_feature: Optional[Tensor] = None,
    ) -> Tensor:
        """执行前置条件融合 条件注入及原有 [B, F, T, H] 双路径运算。"""
        if self.condition_fusion_block is not None:
            if condition_feature is None:
                raise ValueError("启用 SpatialNetLayer ConditionFusionBlock 时必须提供 condition_feature")
            x = x.permute(0, 3, 1, 2).contiguous()
            x = self.condition_fusion_block(x, condition_feature)
            x = x.permute(0, 2, 3, 1).contiguous()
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
        return (
            f"full_share={self.full_share}, "
            f"condition_fusion_block={self.condition_fusion_block is not None}"
        )


# ============================================================
# SpatialNet 复频谱映射主干
# ============================================================

def _resolve_doa_injection_depth(depth: int | None, num_layers: int, mode: str) -> int:
    """校验方向注入深度与后续层处理方式。"""
    if not isinstance(num_layers, int) or isinstance(num_layers, bool) or num_layers <= 0:
        raise ValueError("主干层数必须为正整数")
    if depth is None:
        depth = num_layers
    if not isinstance(depth, int) or isinstance(depth, bool) or not 0 <= depth <= num_layers:
        raise ValueError("doa_injection_depth 必须为 [0, num_layers] 内的整数或 None")
    if mode not in ("zero_condition", "remove"):
        raise ValueError("layer_condition_fusion_mode 必须为 zero_condition 或 remove")
    return depth


class SpatialNet(nn.Module):
    """
    SpatialNet frequency-domain FE.

    Dual-path architecture: cross-band (frequency-axis conv + full-band linear)
    and narrow-band (time-axis MHSA + T-ConvFFN) blocks stacked repeatedly.

    Parameters:
        input_dim: CE 双分支融合特征的输入通道数，默认 128。
        num_freqs: Number of frequency bins (controls Full-band LinearGroup weight
            shape). Defaults to 257, matching a 512-point STFT.
        num_layers: Number of SpatialNetLayer blocks.
        dim_hidden: Hidden embedding dimension.
        dim_ffn: T-ConvFFN intermediate dimension.
        dim_squeeze: Full-band compression dimension.
        num_heads: MHSA attention heads.
        dropout: (mhsa, tconvffn, full_freq) dropout rates.
        kernel_size: (freq_conv_kernel, time_conv_kernel).
        conv_groups: (freq_conv_groups, time_conv_groups).
        padding: Conv padding mode.
        full_share: Layer index from which Full-band LinearGroup is shared.
        encoder_kernel_size: Kernel size of the input Conv1d encoder.
        condition_dim: DOA 条件特征维度；为 None 时不启用逐层 ConditionFusionBlock。
        condition_fusion_type: 逐层 ConditionFusionBlock 的条件融合类型。
        tf_gca_mode: 逐层 ConditionFusionBlock 使用的 TF-GCA 模式。
        use_lgm: 是否在逐层 ConditionFusionBlock 中启用 LGM。
        fusion_projection_groups: LGM 输入和输出投影的分组数。
        fusion_use_channel_shuffle: 是否在分组投影前执行通道重排。
        fusion_bypass_ratio: 局部卷积旁路的隐藏通道比例。
        fusion_use_low_rank_fusion: 是否启用低秩跨组残差融合。
        fusion_low_rank_dim: 低秩融合的中间通道数。
        doa_injection_depth: 使用目标方向的前缀层数，None 表示全部层。
        layer_condition_fusion_mode: 前缀之后以零条件保留或直接移除融合块。
    """

    def __init__(
        self,
        input_dim: int = 128,
        num_freqs: int = 257,
        num_layers: int = 6,
        dim_hidden: int = 128,
        dim_ffn: int = 256,
        dim_squeeze: int = 4,
        num_heads: int = 4,
        dropout: Tuple[float, float, float] = (0, 0, 0),
        kernel_size: Tuple[int, int] = (5, 3),
        conv_groups: Tuple[int, int] = (8, 8),
        padding: str = "zeros",
        full_share: int = 0,
        encoder_kernel_size: int = 5,
        condition_dim: int | None = None,
        condition_fusion_type: str = "tf_gca",
        tf_gca_mode: str = "standard_folded",
        fusion_num_heads: int = 4,
        use_lgm: bool = True,
        fusion_ffn_multiplier: float = 1.0,
        fusion_temporal_kernel_size: int = 5,
        fusion_frequency_kernel_size: int = 3,
        fusion_conv_mode: str = "T-GConv",
        fusion_conv_groups: int | None = 16,
        fusion_dropout: float = 0.0,
        fusion_projection_groups: int = 1,
        fusion_use_channel_shuffle: bool = False,
        fusion_bypass_ratio: float = 0.0,
        fusion_use_low_rank_fusion: bool = False,
        fusion_low_rank_dim: int | None = 16,
        doa_injection_depth: int | None = None,
        layer_condition_fusion_mode: str = "zero_condition",
    ):
        """校验主干维度、注意力和卷积配置，创建逐层独立的条件融合块。"""
        super().__init__()

        positive_dimensions = {
            "input_dim": input_dim,
            "num_freqs": num_freqs,
            "num_layers": num_layers,
            "dim_hidden": dim_hidden,
            "dim_ffn": dim_ffn,
            "dim_squeeze": dim_squeeze,
            "num_heads": num_heads,
            "encoder_kernel_size": encoder_kernel_size,
        }
        for name, value in positive_dimensions.items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"SpatialNet {name} 必须为正整数，当前为 {value}")
        if dim_hidden % num_heads != 0:
            raise ValueError("SpatialNet dim_hidden 必须能被 num_heads 整除")
        if not isinstance(full_share, int) or isinstance(full_share, bool):
            raise ValueError(f"SpatialNet full_share 必须为整数，当前为 {full_share}")
        sequence_values = {}
        for name, values, length in (
            ("dropout", dropout, 3),
            ("kernel_size", kernel_size, 2),
            ("conv_groups", conv_groups, 2),
        ):
            try:
                values = tuple(values)
            except TypeError as error:
                raise ValueError(f"SpatialNet {name} 必须包含 {length} 个值") from error
            if len(values) != length:
                raise ValueError(f"SpatialNet {name} 必须包含 {length} 个值")
            sequence_values[name] = values
        dropout = sequence_values["dropout"]
        kernel_size = sequence_values["kernel_size"]
        conv_groups = sequence_values["conv_groups"]
        if any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or not 0.0 <= value <= 1.0
            for value in dropout
        ):
            raise ValueError("SpatialNet dropout 的三个值必须位于 [0, 1]")
        for name, values in (("kernel_size", kernel_size), ("conv_groups", conv_groups)):
            if any(not isinstance(value, int) or isinstance(value, bool) or value <= 0 for value in values):
                raise ValueError(f"SpatialNet {name} 的两个值必须为正整数")
        if dim_hidden % conv_groups[0] != 0 or dim_ffn % conv_groups[1] != 0:
            raise ValueError("SpatialNet dim_hidden 和 dim_ffn 必须分别能被频率、时间卷积分组数整除")
        if padding not in ("zeros", "reflect", "replicate", "circular"):
            raise ValueError(f"SpatialNet padding 不支持 {padding!r}")
        if condition_dim is not None and condition_dim <= 0:
            raise ValueError(f"condition_dim 必须为正数或 None，当前为 {condition_dim}")

        self.input_dim = input_dim
        self.num_freqs = num_freqs
        self.num_layers = num_layers
        self.dim_hidden = dim_hidden
        self.dim_ffn = dim_ffn
        self.dim_squeeze = dim_squeeze
        self.num_heads = num_heads
        self.dropout = dropout
        self.kernel_size = kernel_size
        self.conv_groups = conv_groups
        self.padding = padding
        self.full_share = full_share
        self.encoder_kernel_size = encoder_kernel_size
        self.condition_dim = condition_dim
        self.doa_injection_depth = _resolve_doa_injection_depth(
            doa_injection_depth, num_layers, layer_condition_fusion_mode,
        )
        self.layer_condition_fusion_mode = layer_condition_fusion_mode

        # Encoder: 1D conv along time axis, each freq bin independently.
        self.encoder = nn.Conv1d(
            in_channels=input_dim,
            out_channels=dim_hidden,
            kernel_size=encoder_kernel_size,
            stride=1,
            padding="same",
        )

        # Stack SpatialNetLayer blocks.
        full = None
        layers = []
        for l in range(num_layers):
            condition_fusion_block = None
            if condition_dim is not None and (
                layer_condition_fusion_mode == "zero_condition" or l < self.doa_injection_depth
            ):
                condition_fusion_block = ConditionFusionBlock(
                    hidden_dim=dim_hidden,
                    condition_dim=condition_dim,
                    condition_fusion_type=condition_fusion_type,
                    tf_gca_mode=tf_gca_mode,
                    num_heads=fusion_num_heads,
                    use_lgm=use_lgm,
                    ffn_multiplier=fusion_ffn_multiplier,
                    temporal_kernel_size=fusion_temporal_kernel_size,
                    frequency_kernel_size=fusion_frequency_kernel_size,
                    conv_mode=fusion_conv_mode,
                    conv_groups=fusion_conv_groups,
                    projection_groups=fusion_projection_groups,
                    use_channel_shuffle=fusion_use_channel_shuffle,
                    bypass_ratio=fusion_bypass_ratio,
                    use_low_rank_fusion=fusion_use_low_rank_fusion,
                    low_rank_dim=fusion_low_rank_dim,
                    dropout=fusion_dropout,
                )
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
                full=full if l > full_share else None,
                condition_fusion_block=condition_fusion_block,
            )
            full = layer.full
            layers.append(layer)
        self.layers = nn.ModuleList(layers)

        # Decoder: hidden → 2 (real, imag).
        self.decoder = nn.Linear(in_features=dim_hidden, out_features=2)

    def _validate_feature_input(
        self,
        features: torch.Tensor,
    ) -> tuple[int, int, int]:
        """校验融合特征并返回 batch、频点和帧数。"""
        if features.ndim != 4:
            raise ValueError(
                "主干输入 features 必须是 [B, C, F, T]，"
                f"当前为 {tuple(features.shape)}"
            )
        n_batch, n_channels, n_freq, n_times = features.shape
        if n_channels != self.input_dim:
            raise ValueError(
                f"期望 input_dim={self.input_dim}，实际为 {n_channels}"
            )
        return n_batch, n_freq, n_times

    def _predict_real_output(
        self,
        features: torch.Tensor,
        condition_feature: Optional[Tensor] = None,
        feature_outputs: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """映射 [B, C, F, T] 特征，按需保留各完整层的输出。"""
        n_batch, n_freq, n_times = self._validate_feature_input(features)
        if self.condition_dim is not None and self.doa_injection_depth > 0 and condition_feature is None:
            raise ValueError("启用逐层 DOA 注入时必须提供 condition_feature")
        if self.condition_dim is not None and condition_feature is not None and (
            condition_feature.ndim != 2
            or condition_feature.shape[0] != n_batch
            or condition_feature.shape[1] != self.condition_dim
        ):
            raise ValueError(
                "condition_feature 必须为 [B, condition_dim]，且与输入 batch 匹配，"
                f"当前形状为 {tuple(condition_feature.shape)}"
            )
        n_channel = features.shape[1]

        # [B, C, F, T] → [B, F, T, C] → [B*F, T, C] → [B*F, C, T]
        x = features.permute(0, 2, 3, 1).reshape(n_batch * n_freq, n_times, n_channel)
        x = x.permute(0, 2, 1)  # [B*F, C, T]
        x = self.encoder(x)  # [B*F, H, T]
        x = x.permute(0, 2, 1)  # [B*F, T, H]
        x = x.reshape(n_batch, n_freq, n_times, self.dim_hidden)  # [B, F, T, H]

        subsequent_condition = None
        if (
            self.condition_dim is not None
            and self.doa_injection_depth < self.num_layers
            and self.layer_condition_fusion_mode == "zero_condition"
        ):
            subsequent_condition = features.new_zeros((n_batch, self.condition_dim))
        for layer_index, layer in enumerate(self.layers):
            layer_condition = (
                condition_feature if layer_index < self.doa_injection_depth else subsequent_condition
            )
            x = layer(x, condition_feature=layer_condition)
            if feature_outputs is not None:
                feature_outputs[f"layer_{layer_index + 1}"] = x.permute(0, 3, 1, 2)

        # [B, F, T, H] → Linear → [B, F, T, 2] → [B, 2, F, T]
        x = self.decoder(x)
        x = x.permute(0, 3, 1, 2)  # [B, 2, F, T]
        return x

    def forward(
        self,
        features: torch.Tensor,
        condition_feature: Optional[Tensor] = None,
    ) -> torch.Tensor:
        """注入逐层 DOA 条件并将融合特征映射为单通道复数 STFT。"""
        self._validate_feature_input(features)
        real_output = self._predict_real_output(features, condition_feature)
        return torch.complex(real_output[:, 0, ...], real_output[:, 1, ...])

    def forward_with_features(
        self,
        features: torch.Tensor,
        condition_feature: Optional[Tensor] = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """返回最终复频谱及各个完整层的 [B, H, F, T] 输出。"""
        layer_features = {}
        real_output = self._predict_real_output(
            features,
            condition_feature,
            feature_outputs=layer_features,
        )
        spectrum = torch.complex(real_output[:, 0, ...], real_output[:, 1, ...])
        return spectrum, layer_features


class CORE(nn.Module):
    """组装共享 LGM 配置的双分支前端与逐层条件融合 SpatialNet。

    参数:
        音频输入与 STFT 保留位置传参，其余 CE、方向条件、LGM 和 FE 参数仅接受关键字。
        各组参数的完整含义见 __init__。

    输入:
        noisy_td: [B, n_channels, samples] 多通道时域信号。
        target_dirs: 单位为度；球谐编码支持 [B] 方位角或 [B, 2] 方位角与
            俯仰角，其他编码仅支持 [B] 水平面方位角。任一 CE 分支启用、双分支均旁路，
            或主干有层使用目标方向时必须提供。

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
        spherical_order: int = 7,
        one_hot_num_classes: int = 360,
        fourier_order: int = 16,
        condition_fusion_type: str = "tf_gca",
        tf_gca_mode: str = "standard_folded",
        num_heads: int = 4,
        doa_injection_depth: int | None = None,
        layer_condition_fusion_mode: str = "zero_condition",

        # 局部门控模块（LGM）
        use_lgm: bool = True,
        ffn_multiplier: float = 1.0,
        conv_mode: str = "T-GConv",
        temporal_kernel_size: int = 5,
        frequency_kernel_size: int = 3,
        conv_groups: int | None = 16,
        projection_groups: int = 2,
        use_channel_shuffle: bool = False,
        bypass_ratio: float = 0.0,
        use_low_rank_fusion: bool = False,
        low_rank_dim: int | None = 16,
        dropout: float = 0.0,

        # 精细增强器（FE）
        fe_projection_dim: int | None = None,
        spatialnet_num_layers: int = 6,
        spatialnet_dim_hidden: int = 128,
        spatialnet_dim_ffn: int = 256,
        spatialnet_dim_squeeze: int = 4,
        spatialnet_num_heads: int = 4,
        spatialnet_encoder_kernel_size: int = 5,
        spatialnet_kernel_size: Tuple[int, int] = (5, 3),
        spatialnet_conv_groups: Tuple[int, int] = (8, 8),
        spatialnet_full_share: int = 0,
        spatialnet_padding: str = "zeros",
        spatialnet_dropout: Tuple[float, float, float] = (0, 0, 0),
    ):
        """初始化按 CE、方向条件、LGM 和 FE 分组的模型配置。

        音频输入与 STFT:
            stft_length: STFT 窗长及 FFT 点数，单位为采样点。
            stft_shift: STFT 帧移，单位为采样点。
            sample_rate: 输入波形采样率，单位为 Hz。
            n_channels: 输入麦克风通道数。
            use_input_normalization: 是否按参考麦时频幅度归一化并在输出恢复尺度。

        粗提取器（CE）分支:
            use_spectral_branch: 是否启用频谱分支。
            spectral_num_blocks: 频谱分支中的条件融合块数；为 0 时旁路 CE 并输出原始频谱特征。
            spectral_ce_hidden_dim: 频谱分支的隐藏特征通道数。
            use_ipd_branch: 是否启用麦克风间相位差（IPD）分支。
            ipd_num_blocks: IPD 分支中的条件融合块数；为 0 时旁路 CE 并输出原始 IPD 特征。
            ipd_ce_hidden_dim: IPD 分支的隐藏特征通道数。

        方向编码与条件融合:
            encoding_type: 目标方向编码，可选 one_hot、complex_exp、fourier、spherical_harmonic。
            spherical_order: 球谐方向编码的最高阶数。
            one_hot_num_classes: one-hot 方向编码的类别数。
            fourier_order: Fourier 方向编码的最高展开阶数。
            condition_fusion_type: 方向条件融合类型，可选 tf_gca 或 film。
            tf_gca_mode: TF-GCA 模式，可选 standard_folded、standard_explicit、
                swapped_explicit、swapped_folded。
            num_heads: 条件融合块的注意力头数，独立于 FE 主干的自注意力头数。
            doa_injection_depth: 主干前缀使用目标方向的层数，None 表示全部层。
            layer_condition_fusion_mode: 前缀之后以 zero_condition 保留融合块，或以 remove 移除融合块。

        局部门控模块（LGM）:
            use_lgm: 是否在条件融合后启用 LGM。
            ffn_multiplier: LGM 中间特征相对输入通道的扩张倍数。
            conv_mode: LGM 的局部卷积模式。
            temporal_kernel_size: LGM 时间轴卷积核大小。
            frequency_kernel_size: LGM 频率轴卷积核大小。
            conv_groups: LGM 局部卷积的分组数；None 表示使用深度卷积。
            projection_groups: LGM 输入和输出投影的分组数。
            use_channel_shuffle: 是否在 LGM 分组投影前重排通道。
            bypass_ratio: LGM 中间通道中旁路局部卷积的比例。
            use_low_rank_fusion: 是否启用低秩跨组残差融合。
            low_rank_dim: 低秩跨组融合的中间通道数。
            dropout: 条件融合层与 LGM 的丢弃概率。

        精细增强器（FE）:
            fe_projection_dim: FE 输入投影通道数；None 表示保持 CE 输出通道数。
            spatialnet_num_layers: SpatialNet 主干层数。
            spatialnet_dim_hidden: 主干隐藏特征维度。
            spatialnet_dim_ffn: 主干时间卷积前馈网络的中间维度。
            spatialnet_dim_squeeze: 全频线性模块的压缩通道数。
            spatialnet_num_heads: 主干自注意力头数，独立于条件融合块的 num_heads。
            spatialnet_encoder_kernel_size: 主干输入时间卷积编码器的核大小。
            spatialnet_kernel_size: 主干频率卷积和时间卷积各自的核大小。
            spatialnet_conv_groups: 主干频率卷积和时间卷积各自的分组数。
            spatialnet_full_share: 编号大于该值的层共享前层全频线性参数，层编号从 0 开始。
                设为层数减 1 或更大时各层独立。
            spatialnet_padding: 主干频率卷积的边界填充模式。
            spatialnet_dropout: 主干自注意力、时间前馈和全频模块的三个丢弃概率。

        启用的 CE 条件融合块与各 FE 条件融合块共享 LGM 配置，
        各条件融合块的模型权重相互独立。
        """
        super().__init__()
        if not isinstance(use_input_normalization, bool):
            raise ValueError("use_input_normalization 必须为布尔值")
        if stft_length <= 0:
            raise ValueError(f"stft_length 必须为正数，当前为 {stft_length}")
        if stft_shift <= 0:
            raise ValueError(f"stft_shift 必须为正数，当前为 {stft_shift}")
        if n_channels < 2:
            raise ValueError(f"n_channels 必须至少为 2，当前为 {n_channels}")
        if sample_rate <= 0:
            raise ValueError(f"sample_rate 必须为正数，当前为 {sample_rate}")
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
                f"tf_gca_mode 必须是 {TF_GCA_MODES} 之一，"
                f"当前为 {tf_gca_mode!r}"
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

        self.doa_injection_depth = _resolve_doa_injection_depth(
            doa_injection_depth, spatialnet_num_layers, layer_condition_fusion_mode,
        )
        self.layer_condition_fusion_mode = layer_condition_fusion_mode
        self.stft_length = stft_length
        self.stft_shift = stft_shift
        self.n_channels = n_channels
        self.use_input_normalization = use_input_normalization
        self.sample_rate = sample_rate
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
        self.bypass_ratio = bypass_ratio
        self.use_low_rank_fusion = use_low_rank_fusion
        self.low_rank_dim = low_rank_dim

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
        uses_ce = (
            use_spectral_branch and spectral_num_blocks > 0
        ) or (use_ipd_branch and ipd_num_blocks > 0)
        has_fe_fusion = (
            layer_condition_fusion_mode == "zero_condition" or self.doa_injection_depth > 0
        )
        self.requires_target_dirs = uses_ce or self.concat_direct_doa_feature or self.doa_injection_depth > 0
        self.condition_encoder = None
        self.condition_dim = 0
        if self.requires_target_dirs or has_fe_fusion:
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
            "bypass_ratio": bypass_ratio,
            "use_low_rank_fusion": use_low_rank_fusion,
            "low_rank_dim": low_rank_dim,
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
                ipd_ce_hidden_dim
                if ipd_num_blocks > 0
                else input_feature_dim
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
        self.spatial_net = SpatialNet(
            input_dim=self.fe_input_dim,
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
            condition_dim=self.condition_dim if has_fe_fusion else None,
            condition_fusion_type=condition_fusion_type,
            tf_gca_mode=tf_gca_mode,
            fusion_num_heads=num_heads,
            use_lgm=use_lgm,
            fusion_ffn_multiplier=ffn_multiplier,
            fusion_temporal_kernel_size=temporal_kernel_size,
            fusion_frequency_kernel_size=frequency_kernel_size,
            fusion_conv_mode=conv_mode,
            fusion_conv_groups=conv_groups,
            fusion_dropout=dropout,
            fusion_projection_groups=projection_groups,
            fusion_use_channel_shuffle=use_channel_shuffle,
            fusion_bypass_ratio=bypass_ratio,
            fusion_use_low_rank_fusion=use_low_rank_fusion,
            fusion_low_rank_dim=low_rank_dim,
            doa_injection_depth=self.doa_injection_depth,
            layer_condition_fusion_mode=layer_condition_fusion_mode,
        )
        self.spatialnet_num_layers = self.spatial_net.num_layers
        self.spatialnet_dim_hidden = self.spatial_net.dim_hidden
        self.spatialnet_dim_ffn = self.spatial_net.dim_ffn
        self.spatialnet_dim_squeeze = self.spatial_net.dim_squeeze
        self.spatialnet_num_heads = self.spatial_net.num_heads
        self.spatialnet_dropout = self.spatial_net.dropout
        self.spatialnet_kernel_size = self.spatial_net.kernel_size
        self.spatialnet_conv_groups = self.spatial_net.conv_groups
        self.spatialnet_padding = self.spatial_net.padding
        self.spatialnet_full_share = self.spatial_net.full_share
        self.spatialnet_encoder_kernel_size = self.spatial_net.encoder_kernel_size
        self.capture_gates = False
        self.gate_captures = {}
        self.probe_feature_channels = {
            "ce": self.ce_output_dim,
            **{
                f"layer_{layer_index + 1}": self.spatial_net.dim_hidden
                for layer_index in range(self.spatial_net.num_layers)
            },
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
        condition_feature: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """生成分支特征，并在双分支旁路时直接拼接 DOA 编码。"""
        uses_ce = (
            self.use_spectral_branch and self.spectral_num_blocks > 0
        ) or (self.use_ipd_branch and self.ipd_num_blocks > 0)
        if (uses_ce or self.concat_direct_doa_feature) and condition_feature is None:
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
                spectral_feature = self.spectral_feature_projection(
                    spectral_feature
                )
                spectral_feature = self.spectral_ce_branch(
                    spectral_feature,
                    condition_feature,
                )
            branch_outputs.append(spectral_feature)

        if self.use_ipd_branch:
            spatial_feature = self._build_ipd_features(noisy_stft)
            if self.ipd_num_blocks > 0:
                spatial_feature = self.spatial_feature_projection(
                    spatial_feature
                )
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

    def set_capture(self, capture_gates: bool = False) -> None:
        """开启或关闭 gate 观测，并释放前一次前向留下的缓存。"""
        if not isinstance(capture_gates, bool):
            raise TypeError("capture_gates 必须是 bool")
        self.capture_gates = capture_gates
        self.gate_captures = {}
        for module in self.modules():
            if isinstance(module, TFGCA):
                module.capture_gate = capture_gates
                module.last_gates = None

    def get_captures(self) -> dict:
        """返回最近一次成功前向的原生 gate，张量为 CPU 上的 [B, H, F, T]。"""
        return {"gates": self.gate_captures}

    def _forward_impl(
        self,
        noisy_td: torch.Tensor,
        target_dirs: torch.Tensor | None,
        return_features: bool,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor | None]:
        """共享完整前向，并返回特征和可选的输入幅度尺度。"""
        if self.capture_gates:
            self.gate_captures = {}
            for module in self.modules():
                if isinstance(module, TFGCA):
                    module.last_gates = None
        original_length = noisy_td.shape[-1]
        noisy_stft = self._get_stft(noisy_td)
        input_scale = None
        if self.use_input_normalization:
            noisy_stft, input_scale = normalize_spatialnet_spectrum(noisy_stft)
        condition_feature = None
        if self.requires_target_dirs:
            if target_dirs is None:
                raise ValueError("启用目标方向条件时必须提供 target_dirs")
            condition_feature = self.condition_encoder(target_dirs).to(
                device=noisy_stft.device,
                dtype=noisy_stft.real.dtype,
            )
        fused_feature = self._extract_ce_feature_from_stft(
            noisy_stft,
            target_dirs,
            condition_feature,
        )
        features = {"ce": fused_feature} if return_features else {}
        if self.fe_input_projection is not None:
            fused_feature = self.fe_input_projection(fused_feature)
        if return_features:
            estimated_stft, layer_features = self.spatial_net.forward_with_features(
                fused_feature, condition_feature,
            )
            features.update(layer_features)
        else:
            estimated_stft = self.spatial_net(fused_feature, condition_feature)
        if input_scale is not None:
            estimated_stft = estimated_stft * input_scale[:, 0]
        enhanced = self._get_istft(estimated_stft, original_length)
        if self.capture_gates:
            self.gate_captures = {
                name: {"gates": module.last_gates}
                for name, module in self.named_modules()
                if isinstance(module, TFGCA) and module.last_gates is not None
            }
        return enhanced, features, input_scale

    def forward(
        self,
        noisy_td: torch.Tensor,
        target_dirs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """执行直接复频谱映射，常规前向不保存中间特征。"""
        enhanced, _, _ = self._forward_impl(noisy_td, target_dirs, return_features=False)
        return enhanced

    def forward_with_features(
        self,
        noisy_td: torch.Tensor,
        target_dirs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """一次前向返回完整波形及 CE 和各主干层的 [B, C, F, T] 特征。"""
        enhanced, features, _ = self._forward_impl(noisy_td, target_dirs, return_features=True)
        return enhanced, features

    def forward_with_probe_features(
        self,
        noisy_td: torch.Tensor,
        target_dirs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor | None]:
        """返回增强波形、特征和用于恢复 Probe 复谱的 [B,1,F,T] 尺度。"""
        return self._forward_impl(noisy_td, target_dirs, return_features=True)

    def extra_repr(self) -> str:
        """返回可选分支、CE 分支 与 SpatialNet 的主要配置。"""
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
            f"condition_fusion_type={self.condition_fusion_type!r}, "
            f"tf_gca_mode={self.tf_gca_mode!r}, "
            f"use_lgm={self.use_lgm}, "
            f"projection_groups={self.projection_groups}, "
            f"use_channel_shuffle={self.use_channel_shuffle}, "
            f"bypass_ratio={self.bypass_ratio}, "
            f"use_low_rank_fusion={self.use_low_rank_fusion}, "
            f"low_rank_dim={self.low_rank_dim}, "
            f"ce_output_dim={self.ce_output_dim}, "
            f"fe_input_dim={self.fe_input_dim}, "
            f"doa_injection_depth={self.doa_injection_depth}, "
            f"layer_condition_fusion_mode={self.layer_condition_fusion_mode!r}, "
            f"spatialnet_num_layers={self.spatialnet_num_layers}, "
            f"spatialnet_dim_hidden={self.spatialnet_dim_hidden}, "
            f"spatialnet_dim_ffn={self.spatialnet_dim_ffn}, "
            f"spatialnet_dim_squeeze={self.spatialnet_dim_squeeze}, "
            f"spatialnet_num_heads={self.spatialnet_num_heads}, "
            f"spatialnet_dropout={self.spatialnet_dropout}, "
            f"spatialnet_kernel_size={self.spatialnet_kernel_size}, "
            f"spatialnet_conv_groups={self.spatialnet_conv_groups}, "
            f"spatialnet_padding={self.spatialnet_padding!r}, "
            f"spatialnet_full_share={self.spatialnet_full_share}, "
            f"spatialnet_encoder_kernel_size={self.spatialnet_encoder_kernel_size}"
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
        不包含 STFT、IPD、ConditionEncoder、复频谱组合或 ISTFT；Total 为
        CE 与 FE 之和。TF-GCA 与 FiLM 的条件投影和逐点运算
        按所选类型由自定义 ptflops Hook 统一统计。
    """

    class _ConditionFusionProfileWrapper(nn.Module):
        """将双输入条件融合层适配为 ptflops 所需的单输入模块。"""

        def __init__(self, module: nn.Module):
            """建立带固定方向特征的条件融合统计接口。"""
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

    class _SpatialNetProfileWrapper(nn.Module):
        """为含逐层条件融合 条件输入的 SpatialNet 提供单输入统计接口。"""

        def __init__(self, module: nn.Module):
            """建立带固定方向特征的 SpatialNet 统计接口。"""
            super().__init__()
            self.module = module
            condition_dim = module.condition_dim or 1
            self.register_buffer(
                "condition_feature",
                torch.zeros(1, condition_dim),
            )

        def forward(self, main_feature: torch.Tensor) -> torch.Tensor:
            """扩展固定条件并调用 SpatialNet。"""
            condition_feature = self.condition_feature.expand(
                main_feature.shape[0],
                -1,
            )
            if self.module.condition_dim is None:
                return self.module(main_feature)
            return self.module(main_feature, condition_feature)

    def __init__(
        self,
        model: CORE,
        n_samples: int = 16000,
        batch_size: int = 1,
    ):
        """初始化模型复杂度统计的输入形状。"""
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
            condition_projection_macs = (
                2 * n_batch * module.condition_dim * hidden_dim
            )
            weight_folding_macs = 2 * n_batch * hidden_dim**2
            bmm_macs = (
                2
                * n_batch
                * n_tf
                * module.num_heads
                * hidden_dim
            )
            total_macs = (
                condition_projection_macs
                + weight_folding_macs
                + bmm_macs
            )
        elif module.mode == "standard_explicit":
            feature_projection_macs = 2 * n_batch * n_tf * hidden_dim**2
            condition_projection_macs = (
                2 * n_batch * module.condition_dim * hidden_dim
            )
            gate_macs = 2 * n_batch * n_tf * hidden_dim
            total_macs = (
                feature_projection_macs
                + condition_projection_macs
                + gate_macs
            )
        elif module.mode == "swapped_explicit":
            condition_projection_macs = (
                n_batch * module.condition_dim * hidden_dim
            )
            feature_projection_macs = 3 * n_batch * n_tf * hidden_dim**2
            gate_macs = 2 * n_batch * n_tf * hidden_dim
            total_macs = (
                condition_projection_macs
                + feature_projection_macs
                + gate_macs
            )
        else:
            condition_projection_macs = (
                n_batch * module.condition_dim * hidden_dim
            )
            weight_folding_macs = n_batch * hidden_dim**2
            dynamic_gate_macs = (
                n_batch * n_tf * module.num_heads * hidden_dim
            )
            feature_projection_macs = 2 * n_batch * n_tf * hidden_dim**2
            value_gate_macs = n_batch * n_tf * hidden_dim
            total_macs = (
                condition_projection_macs
                + weight_folding_macs
                + dynamic_gate_macs
                + feature_projection_macs
                + value_gate_macs
            )
        module.__flops__ += int(total_macs)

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
        projection_macs = (
            2 * n_batch * module.condition_dim * module.hidden_dim
        )
        modulation_macs = 2 * n_batch * module.hidden_dim * n_freq * n_times
        module.__flops__ += int(projection_macs + modulation_macs)

    def _profile_module(
        self,
        module: nn.Module,
        input_res: tuple[int, ...],
        custom_modules_hooks: dict | None = None,
    ) -> tuple[int, int]:
        """使用 ptflops 统计单个模块，并返回 batch 缩放后的结果。"""
        try:
            from ptflops import get_model_complexity_info
        except ImportError as error:
            raise ImportError("复杂度统计需要安装 ptflops") from error

        profiled_module = copy.deepcopy(module).cpu().eval()
        hooks = {} if custom_modules_hooks is None else custom_modules_hooks
        with torch.no_grad():
            macs, params = get_model_complexity_info(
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
        """通过单输入适配器统计一个 TF-GCA 或 FiLM。"""
        wrapper = self._ConditionFusionProfileWrapper(module)
        hook = (
            self._tf_gca_macs_hook
            if isinstance(module, TFGCA)
            else self._film_macs_hook
        )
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
                else:
                    macs, params = self._profile_condition_fusion(block.film)
                    film_macs += macs
                    film_params += params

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
            fe_projection_macs, fe_projection_params = (
                self._profile_module(
                    projection,
                    (projection.in_channels, self.n_freq, self.n_times),
                )
            )

        ce_macs = (
            input_projection_macs
            + tf_gca_macs
            + film_macs
            + lgm_macs
            + fe_projection_macs
        )
        ce_params = (
            input_projection_params
            + tf_gca_params
            + film_params
            + lgm_params
            + fe_projection_params
        )
        spatial_wrapper = self._SpatialNetProfileWrapper(self.model.spatial_net)
        fe_macs, fe_params = self._profile_module(
            spatial_wrapper,
            (self.model.fe_input_dim, self.n_freq, self.n_times),
            custom_modules_hooks={
                TFGCA: self._tf_gca_macs_hook,
                FiLM: self._film_macs_hook,
            },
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
            "lgm_macs": lgm_macs,
            "fe_projection_macs": fe_projection_macs,
            "ce_macs": ce_macs,
            "fe_macs": fe_macs,
            "total_macs": total_macs,
            "input_projection_params": input_projection_params,
            "tf_gca_params": tf_gca_params,
            "film_params": film_params,
            "lgm_params": lgm_params,
            "fe_projection_params": fe_projection_params,
            "ce_params": ce_params,
            "fe_params": fe_params,
            "total_params": total_params,
            "input_projection_macs_ratio": (
                input_projection_macs / ce_macs
                if ce_macs > 0
                else 0.0
            ),
            "tf_gca_macs_ratio": (
                tf_gca_macs / ce_macs if ce_macs > 0 else 0.0
            ),
            "film_macs_ratio": (
                film_macs / ce_macs if ce_macs > 0 else 0.0
            ),
            "lgm_macs_ratio": (
                lgm_macs / ce_macs if ce_macs > 0 else 0.0
            ),
            "fe_projection_macs_ratio": (
                fe_projection_macs / ce_macs
                if ce_macs > 0
                else 0.0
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
            "lgm_params_ratio": (
                lgm_params / ce_params
                if ce_params > 0
                else 0.0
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
        """执行统计、打印统一格式报告并返回原始结果。"""
        stats = self.profile()
        _ComplexityReport.print_breakdown(
            "CE Breakdown",
            stats,
            (
                ("Input Projection", "input_projection"),
                ("TF-GCA", "tf_gca"),
                ("FiLM", "film"),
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
