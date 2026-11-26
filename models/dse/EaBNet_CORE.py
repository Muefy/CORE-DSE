"""实现球谐条件双分支粗提取与 EaBNet 精细增强的标准 CORE-DSE 模型。

CE 使用折叠 TF-GCA 和因果时间组卷积，EaBNet 支持主干配置及 MIMO/MISO 波束形成。
脚本内置幅度压缩与恢复，默认在平方根幅度压缩域提取特征并滤波，重建前还原复谱幅度。
保留独立的复杂度统计与固定 DOA 下的频域逐帧因果性自检。
"""

import copy
import math
import sys
from pathlib import Path

import torch
from torch import nn

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def compress_eabnet_spectrum(spectrum: torch.Tensor) -> torch.Tensor:
    """对每个复数系数的幅度开平方，保持相位和零值。"""
    magnitude = spectrum.abs()
    divisor = torch.where(magnitude > 0, magnitude, torch.ones_like(magnitude)).sqrt()
    return spectrum / divisor


def restore_eabnet_spectrum(spectrum: torch.Tensor) -> torch.Tensor:
    """对估计复谱的幅度平方，恢复 iSTFT 所用的未压缩尺度。"""
    return spectrum * spectrum.abs()


CONDITION_ENCODING_TYPES = ("spherical_harmonic",)
LGM_CONV_MODES = (
    "SwiGLU",
    "T-GConv",
    "F-GConv",
    "TF-DPGConv",
    "FT-DPGConv",
    "2D-GConv",
)
EABNET_OUTPUT_MODES = ("mimo", "miso")
EABNET_BF_TYPES = ("lstm", "cnn")


def _channel_layer_norm(x: torch.Tensor, norm: nn.LayerNorm) -> torch.Tensor:
    """对 [B, C, F, T] 张量的通道维应用 LayerNorm。"""
    return norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()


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


class TFGCA(nn.Module):
    """采用折叠计算的时频点级门控交叉注意力（TF-GCA）。

    TF-GCA 的全称为 Time-Frequency Bin-Wise Gated Cross-Attention。

    主特征生成逐时频 Query，条件特征生成全局 Key 和 Value。计算时将
    Query 投影与 Key 折叠为动态门控权重，并将 Value 与输出投影折叠为
    动态输出基，避免显式构造完整 Query 和逐时频门控 Value。

    参数:
        hidden_dim: 主特征通道数 C，也是注意力的总投影维数。
        condition_dim: 已编码 DOA 条件特征维度 C_cond。
        num_heads: 门控注意力头数，hidden_dim 必须能被其整除。
        dropout: 注意力输出投影后的丢弃概率。
        norm_eps: 子模块 LayerNorm 的数值稳定项。
        bias: Linear 和 Conv2d 投影是否使用偏置。
    """

    def __init__(
        self,
        hidden_dim: int,
        condition_dim: int,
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
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim**-0.5

        self.feature_norm = nn.LayerNorm(hidden_dim, eps=norm_eps)
        self.condition_norm = nn.LayerNorm(condition_dim, eps=norm_eps)
        self.query_projection = nn.Conv2d(
            hidden_dim,
            hidden_dim,
            kernel_size=1,
            bias=bias,
        )
        self.key_projection = nn.Linear(condition_dim, hidden_dim, bias=bias)
        self.value_projection = nn.Linear(condition_dim, hidden_dim, bias=bias)
        self.gate_activation = nn.Sigmoid()
        self.output_projection = nn.Conv2d(
            hidden_dim,
            hidden_dim,
            kernel_size=1,
            bias=bias,
        )
        self.output_dropout = nn.Dropout(dropout)

    def _build_dynamic_gate(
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

        n_batch, _, n_freq, n_times = main_feature.shape
        query_norm = _channel_layer_norm(main_feature, self.feature_norm)
        query_flat = query_norm.flatten(start_dim=2)
        condition_norm = self.condition_norm(condition_feature)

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

        dynamic_gate_weight, dynamic_gate_bias = self._build_dynamic_gate(
            key_heads,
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
        attention_output = attention_output.reshape(
            n_batch,
            self.hidden_dim,
            n_freq,
            n_times,
        )
        return main_feature + self.output_dropout(attention_output)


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
        causal: 是否对时间卷积使用左侧因果填充。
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
        causal: bool = True,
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
        if not isinstance(causal, bool):
            raise TypeError(f"causal 必须是布尔值，当前为 {causal!r}")

        self.hidden_dim = hidden_dim
        self.ffn_hidden_dim = hidden_dim * ffn_multiplier
        self.temporal_kernel_size = temporal_kernel_size
        self.frequency_kernel_size = frequency_kernel_size
        self.conv_mode = conv_mode
        self.conv_groups = self.ffn_hidden_dim if conv_groups is None else conv_groups
        self.causal = causal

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
                padding=(0, 0 if causal else temporal_kernel_size // 2),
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
                padding=(
                    frequency_kernel_size // 2,
                    0 if causal else temporal_kernel_size // 2,
                ),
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

    def _pad_temporal(self, feature: torch.Tensor) -> torch.Tensor:
        """在因果模式下仅填充时间轴左侧。"""
        if not self.causal:
            return feature
        return torch.nn.functional.pad(
            feature,
            (self.temporal_kernel_size - 1, 0, 0, 0),
        )

    def _apply_content_convolution(self, content: torch.Tensor) -> torch.Tensor:
        """按配置的卷积模式处理 Content 分支。"""
        if self.conv_mode == "T-GConv":
            return self.temporal_group_conv(self._pad_temporal(content))
        if self.conv_mode == "F-GConv":
            return self.frequency_group_conv(content)
        if self.conv_mode == "TF-DPGConv":
            return self.frequency_group_conv(
                self.temporal_group_conv(self._pad_temporal(content))
            )
        if self.conv_mode == "FT-DPGConv":
            frequency_feature = self.frequency_group_conv(content)
            return self.temporal_group_conv(self._pad_temporal(frequency_feature))
        if self.conv_mode == "2D-GConv":
            return self.group_conv_2d(self._pad_temporal(content))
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
            f"temporal_kernel_size={self.temporal_kernel_size}, "
            f"causal={self.causal}"
        )


class ConditionFusionBlock(nn.Module):
    """由 TF-GCA 和局部门控混合器 LGM 顺序组成的条件融合块。

    参数:
        hidden_dim: 主特征通道数，对应输入 [B, C, F, T] 中的 C。
        condition_dim: ConditionEncoder 输出或其他已编码 DOA 的特征维度。
        num_heads: TF-GCA 的注意力头数。
        ffn_multiplier: LGM 的内部通道扩张倍数。
        temporal_kernel_size: 时间轴卷积核大小。
        frequency_kernel_size: 频率轴卷积核大小。
        conv_mode: LGM 卷积模式，默认使用 T-GConv。
        conv_groups: 分组卷积组数；为 None 时自动采用深度卷积。
        dropout: TF-GCA 与 LGM 共享的丢弃概率。
        causal: 是否对 LGM 时间卷积使用左侧因果填充。

    输入:
        main_feature: [B, hidden_dim, F, T] 主特征。
        condition_feature: [B, condition_dim] 已编码 DOA 条件特征。
    """

    def __init__(
        self,
        hidden_dim: int,
        condition_dim: int,
        num_heads: int = 4,
        ffn_multiplier: int = 1,
        temporal_kernel_size: int = 5,
        frequency_kernel_size: int = 3,
        conv_mode: str = "T-GConv",
        conv_groups: int | None = None,
        dropout: float = 0.0,
        causal: bool = True,
    ):
        super().__init__()
        self.tf_gca = TFGCA(
            hidden_dim=hidden_dim,
            condition_dim=condition_dim,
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
            causal=causal,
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
        num_heads: 每个条件融合块中 TF-GCA 的注意力头数。
        ffn_multiplier: 每个 LGM 的隐藏通道扩张倍数。
        temporal_kernel_size: 时间轴卷积核大小。
        frequency_kernel_size: 频率轴卷积核大小。
        conv_mode: LGM 的卷积模式。
        conv_groups: 分组卷积组数；为 None 时采用深度卷积。
        dropout: 所有 条件融合块 共享的丢弃概率配置。
        causal: 是否对各 条件融合块 的时间卷积使用左侧因果填充。

    输入:
        main_feature: [B, hidden_dim, F, T] 主特征。
        condition_feature: [B, condition_dim] 已编码方向条件。
    """

    def __init__(
        self,
        hidden_dim: int,
        condition_dim: int,
        num_blocks: int = 2,
        num_heads: int = 4,
        ffn_multiplier: int = 1,
        temporal_kernel_size: int = 5,
        frequency_kernel_size: int = 3,
        conv_mode: str = "T-GConv",
        conv_groups: int | None = None,
        dropout: float = 0.0,
        causal: bool = True,
    ):
        super().__init__()
        if not isinstance(num_blocks, int) or isinstance(num_blocks, bool):
            raise ValueError(f"num_blocks 必须为正整数，当前为 {num_blocks}")
        if num_blocks <= 0:
            raise ValueError(f"num_blocks 必须为正整数，当前为 {num_blocks}")

        self.hidden_dim = hidden_dim
        self.condition_dim = condition_dim
        self.num_blocks = num_blocks
        self.output_dim = hidden_dim
        self.blocks = nn.ModuleList(
            [
                ConditionFusionBlock(
                    hidden_dim=hidden_dim,
                    condition_dim=condition_dim,
                    num_heads=num_heads,
                    ffn_multiplier=ffn_multiplier,
                    temporal_kernel_size=temporal_kernel_size,
                    frequency_kernel_size=frequency_kernel_size,
                    conv_mode=conv_mode,
                    conv_groups=conv_groups,
                    causal=causal,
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
            f"condition_dim={self.condition_dim}, causal={self.blocks[0].lgm.causal}"
        )


class U2NetEncoder(nn.Module):
    """使用嵌套 U-Net 模块提取多尺度时频嵌入。"""

    def __init__(self, in_channels: int, base_channels: int = 64):
        super().__init__()
        k_beg, k1, k2, c_end = (2, 5), (2, 3), (1, 3), base_channels
        self.meta_unet_list = nn.ModuleList(
            [
                EnUnetModule(in_channels, base_channels, k_beg, k2, 4, False),
                EnUnetModule(base_channels, base_channels, k1, k2, 3, False),
                EnUnetModule(base_channels, base_channels, k1, k2, 2, False),
                EnUnetModule(base_channels, base_channels, k1, k2, 1, False),
            ]
        )
        self.last_conv = nn.Sequential(
            GateConv2d(base_channels, c_end, k1, (1, 2)),
            nn.BatchNorm2d(c_end),
            nn.PReLU(c_end),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """返回瓶颈特征和解码器所需的多尺度特征。"""
        encoder_features = []
        for module in self.meta_unet_list:
            x = module(x)
            encoder_features.append(x)
        x = self.last_conv(x)
        encoder_features.append(x)
        return x, encoder_features


class U2NetDecoder(nn.Module):
    """通过嵌套 U-Net 与跳跃连接恢复时频分辨率。"""

    def __init__(self, embed_dim: int = 64, base_channels: int = 64):
        super().__init__()
        k1, k2, c_beg, k_end = (2, 3), (1, 3), base_channels, (2, 5)
        self.meta_unet_list = nn.ModuleList(
            [
                EnUnetModule(c_beg * 2, base_channels, k1, k2, 1, True),
                EnUnetModule(base_channels * 2, base_channels, k1, k2, 2, True),
                EnUnetModule(base_channels * 2, base_channels, k1, k2, 3, True),
                EnUnetModule(base_channels * 2, base_channels, k1, k2, 4, True),
            ]
        )
        self.last_conv = nn.Sequential(
            GateConvTranspose2d(base_channels * 2, embed_dim, k_end, (1, 2)),
            nn.BatchNorm2d(embed_dim),
            nn.PReLU(embed_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        encoder_features: list[torch.Tensor],
    ) -> torch.Tensor:
        """融合编码器跳跃特征并输出 EaBNet 嵌入张量。"""
        for index, module in enumerate(self.meta_unet_list):
            skip = encoder_features[-(index + 1)]
            x = module(torch.cat((x, skip), dim=1))
        x = torch.cat((x, encoder_features[0]), dim=1)
        return self.last_conv(x)


class EnUnetModule(nn.Module):
    """执行一个带残差连接的轻量子 U-Net。"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        outer_kernel: tuple[int, int],
        inner_kernel: tuple[int, int],
        scale: int,
        is_deconv: bool,
    ):
        super().__init__()
        in_conv = (
            GateConvTranspose2d(in_channels, out_channels, outer_kernel, (1, 2))
            if is_deconv
            else GateConv2d(in_channels, out_channels, outer_kernel, (1, 2))
        )
        self.in_conv = nn.Sequential(
            in_conv,
            nn.BatchNorm2d(out_channels),
            nn.PReLU(out_channels),
        )
        self.encoder = nn.ModuleList(
            [Conv2dUnit(inner_kernel, out_channels) for _ in range(scale)]
        )
        self.decoder = nn.ModuleList(
            [
                Deconv2dUnit(
                    inner_kernel,
                    out_channels,
                    use_concat=index != 0,
                )
                for index in range(scale)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """重标定局部多尺度特征并添加残差。"""
        residual = self.in_conv(x)
        x = residual
        encoder_features = []
        for module in self.encoder:
            x = module(x)
            encoder_features.append(x)
        for index, module in enumerate(self.decoder):
            if index > 0:
                x = torch.cat(
                    (x, encoder_features[-(index + 1)]),
                    dim=1,
                )
            x = module(x)
        return residual + x


class Conv2dUnit(nn.Module):
    """执行子 U-Net 的频率下采样卷积。"""

    def __init__(self, kernel_size: tuple[int, int], channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size, (1, 2)),
            nn.BatchNorm2d(channels),
            nn.PReLU(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """返回频率下采样特征。"""
        return self.conv(x)


class Deconv2dUnit(nn.Module):
    """执行子 U-Net 的频率上采样卷积。"""

    def __init__(
        self,
        kernel_size: tuple[int, int],
        channels: int,
        use_concat: bool,
    ):
        super().__init__()
        in_channels = 2 * channels if use_concat else channels
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(in_channels, channels, kernel_size, (1, 2)),
            nn.BatchNorm2d(channels),
            nn.PReLU(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """返回频率上采样特征。"""
        return self.deconv(x)


class GateConv2d(nn.Module):
    """执行时间因果的门控二维卷积。"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int],
        stride: tuple[int, int],
    ):
        super().__init__()
        time_kernel = kernel_size[0]
        conv = nn.Conv2d(
            in_channels,
            out_channels * 2,
            kernel_size,
            stride,
        )
        self.conv = (
            nn.Sequential(
                nn.ConstantPad2d(
                    (0, 0, time_kernel - 1, 0),
                    0.0,
                ),
                conv,
            )
            if time_kernel > 1
            else conv
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """使用 Sigmoid 门控调制卷积输出。"""
        x = self.conv(x)
        output, gate = x.chunk(2, dim=1)
        return output * gate.sigmoid()


class GateConvTranspose2d(nn.Module):
    """执行带时间裁剪的门控二维转置卷积。"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int],
        stride: tuple[int, int],
    ):
        super().__init__()
        self.chomp = kernel_size[0] - 1
        self.conv = nn.ConvTranspose2d(
            in_channels,
            out_channels * 2,
            kernel_size,
            stride,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """裁除新增的未来时间帧并应用门控。"""
        x = self.conv(x)
        if self.chomp > 0:
            x = x[:, :, : -self.chomp, :]
        output, gate = x.chunk(2, dim=1)
        return output * gate.sigmoid()


class SqueezedTCNGroup(nn.Module):
    """顺序堆叠一组不同膨胀率的 Squeezed-TCM。"""

    def __init__(
        self,
        kernel_size: int,
        channels: int,
        d_feat: int,
        depth: int,
    ):
        super().__init__()
        self.tcm_list = nn.ModuleList(
            [
                SqueezedTCM(
                    kernel_size,
                    channels,
                    2**index,
                    d_feat,
                )
                for index in range(depth)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """沿时间轴执行一组因果膨胀卷积。"""
        for module in self.tcm_list:
            x = module(x)
        return x


class SqueezedTCM(nn.Module):
    """执行带门控和残差连接的压缩时序卷积。"""

    def __init__(
        self,
        kernel_size: int,
        channels: int,
        dilation: int,
        d_feat: int,
    ):
        super().__init__()
        padding = ((kernel_size - 1) * dilation, 0)
        self.in_conv = nn.Conv1d(d_feat, channels, 1, bias=False)
        self.left_conv = nn.Sequential(
            nn.PReLU(channels),
            nn.BatchNorm1d(channels),
            nn.ConstantPad1d(padding, 0.0),
            nn.Conv1d(
                channels,
                channels,
                kernel_size,
                dilation=dilation,
                bias=False,
            ),
        )
        self.right_conv = nn.Sequential(
            nn.PReLU(channels),
            nn.BatchNorm1d(channels),
            nn.ConstantPad1d(padding, 0.0),
            nn.Conv1d(
                channels,
                channels,
                kernel_size,
                dilation=dilation,
                bias=False,
            ),
            nn.Sigmoid(),
        )
        self.out_conv = nn.Sequential(
            nn.PReLU(channels),
            nn.BatchNorm1d(channels),
            nn.Conv1d(channels, d_feat, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """提取时间上下文并返回残差增强特征。"""
        residual = x
        x = self.in_conv(x)
        x = self.left_conv(x) * self.right_conv(x)
        x = self.out_conv(x)
        return x + residual


class LSTMBF(nn.Module):
    """使用共享子带 LSTM 预测逐帧复数滤波系数。"""

    def __init__(
        self,
        embed_dim: int,
        num_filters: int,
        hidden_size: int = 64,
    ):
        super().__init__()
        self.num_filters = num_filters
        self.norm = nn.LayerNorm(embed_dim)
        self.rnn1 = nn.LSTM(
            embed_dim,
            hidden_size,
            batch_first=True,
        )
        self.rnn2 = nn.LSTM(
            hidden_size,
            hidden_size,
            batch_first=True,
        )
        self.w_dnn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(True),
            nn.Linear(hidden_size, 2 * num_filters),
        )

    def forward(self, embed_x: torch.Tensor) -> torch.Tensor:
        """返回 [B,T,F,num_filters,2] 复数系数。"""
        n_batch, _, n_times, n_freq = embed_x.shape
        x = embed_x.permute(0, 3, 2, 1).contiguous()
        x = self.norm(x)
        x = x.view(n_batch * n_freq, n_times, -1)
        x, _ = self.rnn1(x)
        x, _ = self.rnn2(x)
        x = x.view(n_batch, n_freq, n_times, -1).transpose(1, 2).contiguous()
        x = self.w_dnn(x)
        return x.view(
            n_batch,
            n_times,
            n_freq,
            self.num_filters,
            2,
        )


class EaBNet(nn.Module):
    """将 CE 融合特征映射为 MIMO/MISO 复数增强频谱。

    参数:
        input_dim: CE 双分支融合特征的通道数。
        num_freqs: STFT 单边频点数。
        n_channels: 输入麦克风通道数。
        output_mode: "mimo" 多通道滤波求和，"miso" 使用参考通道。
        bf_type: "lstm" 使用 R-BF，"cnn" 使用 C-BF。
        base_channels, embed_dim: U²-Net 内部通道数和输出嵌入维度。
        tcn_channels, tcn_kernel_size: S-TCM 内部通道数和时间卷积核大小。
        tcn_depth, tcn_groups: 每组 S-TCM 层数和组数。
        bf_hidden_size: R-BF 两层 LSTM 的隐藏维度。

    输入:
        fused_feature: [B, input_dim, F, T] 融合特征。
        noisy_stft: [B, n_channels, F, T] 复数混合频谱。

    输出:
        [B, F, T] 单通道复数增强频谱。
    """

    def __init__(
        self,
        input_dim: int,
        num_freqs: int,
        n_channels: int,
        output_mode: str = "mimo",
        bf_type: str = "lstm",
        base_channels: int = 64,
        embed_dim: int = 64,
        tcn_channels: int = 64,
        tcn_kernel_size: int = 5,
        tcn_depth: int = 6,
        tcn_groups: int = 3,
        bf_hidden_size: int = 64,
    ):
        super().__init__()
        if input_dim <= 0:
            raise ValueError(f"input_dim 必须为正数，当前为 {input_dim}")
        if n_channels < 2:
            raise ValueError(f"n_channels 必须至少为 2，当前为 {n_channels}")
        if output_mode not in EABNET_OUTPUT_MODES:
            raise ValueError(
                f"output_mode 必须是 {EABNET_OUTPUT_MODES}，" f"当前为 {output_mode!r}"
            )
        if bf_type not in EABNET_BF_TYPES:
            raise ValueError(
                f"bf_type 必须是 {EABNET_BF_TYPES}，" f"当前为 {bf_type!r}"
            )

        self.input_dim = input_dim
        self.num_freqs = num_freqs
        self.n_channels = n_channels
        self.output_mode = output_mode
        self.bf_type = bf_type
        sizes = {
            "base_channels": base_channels,
            "embed_dim": embed_dim,
            "tcn_channels": tcn_channels,
            "tcn_kernel_size": tcn_kernel_size,
            "tcn_depth": tcn_depth,
            "tcn_groups": tcn_groups,
            "bf_hidden_size": bf_hidden_size,
        }
        for name, size in sizes.items():
            if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
                raise ValueError(f"{name} 必须为正整数，当前为 {size}")
        self.base_channels = base_channels
        self.embed_dim = embed_dim
        self.tcn_channels = tcn_channels
        self.tcn_kernel_size = tcn_kernel_size
        self.tcn_depth = tcn_depth
        self.tcn_groups = tcn_groups
        self.bf_hidden_size = bf_hidden_size
        self.bottleneck_freqs = self._infer_bottleneck_freqs(num_freqs)
        self.d_feat = self.base_channels * self.bottleneck_freqs
        self.num_filters = n_channels if output_mode == "mimo" else 1

        self.encoder = U2NetEncoder(input_dim, self.base_channels)
        self.decoder = U2NetDecoder(
            self.embed_dim,
            self.base_channels,
        )
        self.stcns = nn.ModuleList(
            [
                SqueezedTCNGroup(
                    self.tcn_kernel_size,
                    self.tcn_channels,
                    self.d_feat,
                    self.tcn_depth,
                )
                for _ in range(self.tcn_groups)
            ]
        )
        if bf_type == "lstm":
            self.bf_map = LSTMBF(
                self.embed_dim,
                self.num_filters,
                hidden_size=bf_hidden_size,
            )
        else:
            self.bf_map = nn.Conv2d(
                self.embed_dim,
                2 * self.num_filters,
                kernel_size=1,
            )

    @staticmethod
    def _downsample_freq(size: int, kernel_size: int) -> int:
        """计算无频率填充、步长为2的卷积输出长度。"""
        if size < kernel_size:
            raise ValueError(f"频率尺寸 {size} 小于卷积核 {kernel_size}")
        return (size - kernel_size) // 2 + 1

    @classmethod
    def _validate_inner_unet(cls, size: int, scale: int) -> None:
        """验证子 U-Net 每层可由转置卷积精确恢复。"""
        current = size
        for _ in range(scale):
            encoded = cls._downsample_freq(current, 3)
            restored = (encoded - 1) * 2 + 3
            if restored != current:
                raise ValueError(
                    "当前 STFT 频点数无法由子 U-Net 精确恢复，"
                    f"中间频率尺寸为 {current}"
                )
            current = encoded

    @classmethod
    def _infer_bottleneck_freqs(cls, num_freqs: int) -> int:
        """验证 U²-Net 频率尺寸并返回瓶颈频点数。"""
        if num_freqs <= 0:
            raise ValueError(f"num_freqs 必须为正数，当前为 {num_freqs}")
        current = num_freqs
        kernels = (5, 3, 3, 3, 3)
        scales = (4, 3, 2, 1, 0)
        for kernel_size, scale in zip(kernels, scales):
            encoded = cls._downsample_freq(current, kernel_size)
            restored = (encoded - 1) * 2 + kernel_size
            if restored != current:
                raise ValueError(
                    "当前 STFT 频点数无法由 U²-Net 精确恢复，"
                    f"中间频率尺寸为 {current}"
                )
            if scale > 0:
                cls._validate_inner_unet(encoded, scale)
            current = encoded
        return current

    def _validate_inputs(
        self,
        fused_feature: torch.Tensor,
        noisy_stft: torch.Tensor,
    ) -> tuple[int, int]:
        """校验融合特征与多通道复频谱的形状和类型。"""
        if fused_feature.ndim != 4:
            raise ValueError("fused_feature 必须为 [B, C, F, T]")
        if fused_feature.shape[1] != self.input_dim:
            raise ValueError(
                f"期望融合通道数 {self.input_dim}，" f"当前为 {fused_feature.shape[1]}"
            )
        if noisy_stft.ndim != 4 or not torch.is_complex(noisy_stft):
            raise ValueError("noisy_stft 必须是 [B,n_channels,F,T] 复数张量")
        n_batch, _, n_freq, n_times = fused_feature.shape
        expected_shape = (
            n_batch,
            self.n_channels,
            n_freq,
            n_times,
        )
        if tuple(noisy_stft.shape) != expected_shape:
            raise ValueError(
                "noisy_stft 与融合特征尺寸不匹配，"
                f"期望 {expected_shape}，"
                f"当前为 {tuple(noisy_stft.shape)}"
            )
        if n_freq != self.num_freqs:
            raise ValueError(f"期望 {self.num_freqs} 个频点，当前为 {n_freq}")
        return n_batch, n_times

    def _predict_filters(
        self,
        embed_x: torch.Tensor,
    ) -> torch.Tensor:
        """使用所选 C-BF 或 R-BF 预测复数滤波系数。"""
        if self.bf_type == "lstm":
            return self.bf_map(embed_x)

        n_batch, _, n_times, n_freq = embed_x.shape
        filters = self.bf_map(embed_x)
        return (
            filters.view(
                n_batch,
                self.num_filters,
                2,
                n_times,
                n_freq,
            )
            .permute(0, 3, 4, 1, 2)
            .contiguous()
        )

    def forward(
        self,
        fused_feature: torch.Tensor,
        noisy_stft: torch.Tensor,
    ) -> torch.Tensor:
        """执行嵌入、滤波系数预测和复数空间滤波。"""
        n_batch, n_times = self._validate_inputs(
            fused_feature,
            noisy_stft,
        )

        # CE 为 [B,C,F,T]，EaBNet 卷积主干为 [B,C,T,F]。
        x = fused_feature.transpose(-2, -1).contiguous()
        x, encoder_features = self.encoder(x)
        channels = x.shape[1]
        x = x.transpose(-2, -1).contiguous().view(n_batch, -1, n_times)
        accumulated = torch.zeros_like(x)
        for stcn in self.stcns:
            x = stcn(x)
            accumulated = accumulated + x

        x = (
            accumulated.view(n_batch, channels, -1, n_times)
            .transpose(-2, -1)
            .contiguous()
        )
        embed_x = self.decoder(x, encoder_features)
        filters = self._predict_filters(embed_x)
        complex_filters = torch.complex(
            filters[..., 0],
            filters[..., 1],
        )
        noisy_tf = noisy_stft.permute(0, 3, 2, 1)

        if self.output_mode == "mimo":
            estimated_tf = (complex_filters * noisy_tf).sum(dim=-1)
        else:
            estimated_tf = complex_filters[..., 0] * noisy_tf[..., 0]
        return estimated_tf.permute(0, 2, 1).contiguous()

    def extra_repr(self) -> str:
        """返回 EaBNet 主干的关键结构配置。"""
        return (
            f"input_dim={self.input_dim}, num_freqs={self.num_freqs}, "
            f"n_channels={self.n_channels}, "
            f"output_mode={self.output_mode!r}, "
            f"bf_type={self.bf_type!r}, d_feat={self.d_feat}"
        )


class CORE(nn.Module):
    """组装双分支粗提取器 CE 与 EaBNet 精细增强器 FE 的 CORE。

    音频输入与 STFT:
        stft_length: STFT 窗长和 FFT 点数。
        stft_shift: STFT 帧移。
        n_channels: 输入麦克风通道数。
        use_magnitude_compression: 是否使用原版的平方根幅度压缩，默认开启。

    粗提取器（CE）分支:
        num_blocks: 每个分支顺序堆叠的条件融合块数量。
        ce_hidden_dim: 每个 CE 分支的特征通道数。

    方向编码与条件融合:
        spherical_order: ConditionEncoder 的球谐编码阶数。
        num_heads: 每个条件融合块中 TF-GCA 的注意力头数。

    局部门控模块（LGM）:
        ffn_multiplier: LGM 的内部通道扩张倍数。
        temporal_kernel_size: 时间轴卷积核大小。
        frequency_kernel_size: 频率轴卷积核大小。
        conv_groups: 分组卷积组数；为 None 时采用深度卷积。
        dropout: 两个 CE 分支中 TF-GCA 与 LGM 的丢弃概率。

    精细增强器（FE）:
        output_mode, bf_type: FE 输出模式和波束形成头，默认 mimo 和 lstm。
        eabnet_bf_hidden_size: 选择 lstm 时两层 LSTM 的隐藏维度。
        eabnet_base_channels, eabnet_embed_dim: FE 的 U²-Net 通道数和嵌入维度。
        eabnet_tcn_groups, eabnet_tcn_depth: S-TCM 组数和每组层数。
        eabnet_tcn_channels, eabnet_tcn_kernel_size: S-TCM 通道数和时间卷积核大小。

    输入:
        noisy_td: [B, n_channels, samples] 多通道时域信号。
        target_dirs: [B] 方位角或 [B, 2] 方位角与俯仰角，单位为度。

    输出:
        [B, samples] 参考通道上的增强波形。
    """

    def __init__(
        self,
        # 音频输入与 STFT
        stft_length: int = 512,
        stft_shift: int = 256,
        n_channels: int = 6,
        *,
        use_magnitude_compression: bool = True,

        # 粗提取器（CE）分支
        num_blocks: int = 1,
        ce_hidden_dim: int = 32,

        # 方向编码与条件融合
        spherical_order: int = 5,
        num_heads: int = 4,

        # 局部门控模块（LGM）
        ffn_multiplier: int = 1,
        temporal_kernel_size: int = 5,
        frequency_kernel_size: int = 3,
        conv_groups: int | None = 16,
        dropout: float = 0.0,

        # 精细增强器（FE）
        output_mode: str = "mimo",
        bf_type: str = "lstm",
        eabnet_bf_hidden_size: int = 64,
        eabnet_base_channels: int = 64,
        eabnet_embed_dim: int = 64,
        eabnet_tcn_groups: int = 3,
        eabnet_tcn_depth: int = 6,
        eabnet_tcn_channels: int = 64,
        eabnet_tcn_kernel_size: int = 5,
    ):
        """构造固定双分支及因果 EaBNet 的标准模型。"""
        super().__init__()
        if stft_length <= 0:
            raise ValueError(f"stft_length 必须为正数，当前为 {stft_length}")
        if stft_shift <= 0:
            raise ValueError(f"stft_shift 必须为正数，当前为 {stft_shift}")
        if n_channels < 2:
            raise ValueError(f"n_channels 必须至少为 2，当前为 {n_channels}")
        if ce_hidden_dim <= 0:
            raise ValueError(f"ce_hidden_dim 必须为正数，当前为 {ce_hidden_dim}")
        if not isinstance(use_magnitude_compression, bool):
            raise TypeError("use_magnitude_compression 必须为布尔值")

        self.stft_length = stft_length
        self.stft_shift = stft_shift
        self.n_channels = n_channels
        self.use_magnitude_compression = use_magnitude_compression
        self.ce_hidden_dim = ce_hidden_dim
        self.num_blocks = num_blocks
        self.conv_mode = "T-GConv"
        self.causal = True
        self.output_mode = output_mode
        self.bf_type = bf_type
        self.eabnet_base_channels = eabnet_base_channels
        self.eabnet_embed_dim = eabnet_embed_dim
        self.eabnet_tcn_channels = eabnet_tcn_channels
        self.eabnet_tcn_kernel_size = eabnet_tcn_kernel_size
        self.eabnet_tcn_depth = eabnet_tcn_depth
        self.eabnet_tcn_groups = eabnet_tcn_groups
        self.eabnet_bf_hidden_size = eabnet_bf_hidden_size
        self.ce_output_dim = 2 * ce_hidden_dim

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

        self.condition_encoder = ConditionEncoder(
            spherical_order=spherical_order,
        )
        self.condition_dim = self.condition_encoder.output_dim
        input_feature_dim = 2 * n_channels
        self.spectral_feature_projection = nn.Conv2d(
            input_feature_dim,
            ce_hidden_dim,
            kernel_size=1,
        )
        self.spatial_feature_projection = nn.Conv2d(
            input_feature_dim,
            ce_hidden_dim,
            kernel_size=1,
        )
        stack_kwargs = {
            "hidden_dim": ce_hidden_dim,
            "condition_dim": self.condition_dim,
            "num_blocks": num_blocks,
            "num_heads": num_heads,
            "ffn_multiplier": ffn_multiplier,
            "temporal_kernel_size": temporal_kernel_size,
            "frequency_kernel_size": frequency_kernel_size,
            "conv_mode": self.conv_mode,
            "conv_groups": conv_groups,
            "causal": self.causal,
            "dropout": dropout,
        }
        self.spectral_ce_branch = CoarseExtractorBranch(**stack_kwargs)
        self.spatial_ce_branch = CoarseExtractorBranch(**stack_kwargs)
        self.eabnet_backbone = EaBNet(
            input_dim=self.ce_output_dim,
            num_freqs=stft_length // 2 + 1,
            n_channels=n_channels,
            output_mode=self.output_mode,
            bf_type=self.bf_type,
            base_channels=eabnet_base_channels,
            embed_dim=eabnet_embed_dim,
            tcn_channels=eabnet_tcn_channels,
            tcn_kernel_size=eabnet_tcn_kernel_size,
            tcn_depth=eabnet_tcn_depth,
            tcn_groups=eabnet_tcn_groups,
            bf_hidden_size=eabnet_bf_hidden_size,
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
        target_dirs: torch.Tensor,
    ) -> torch.Tensor:
        """编码一次方向条件并生成双分支拼接特征。"""
        spectral_feature = torch.cat(
            (noisy_stft.real, noisy_stft.imag),
            dim=1,
        )
        spatial_feature = self._build_ipd_features(noisy_stft)
        spectral_feature = self.spectral_feature_projection(spectral_feature)
        spatial_feature = self.spatial_feature_projection(spatial_feature)

        condition_feature = self.condition_encoder(target_dirs).to(
            device=spectral_feature.device,
            dtype=spectral_feature.dtype,
        )
        signal_output = self.spectral_ce_branch(
            spectral_feature,
            condition_feature,
        )
        spatial_output = self.spatial_ce_branch(
            spatial_feature,
            condition_feature,
        )
        return torch.cat((signal_output, spatial_output), dim=1)

    def forward(
        self,
        noisy_td: torch.Tensor,
        target_dirs: torch.Tensor,
    ) -> torch.Tensor:
        """在配置的幅度域中执行方向融合和空间滤波，并重建波形。"""
        original_length = noisy_td.shape[-1]
        noisy_stft = self._get_stft(noisy_td)
        if self.use_magnitude_compression:
            noisy_stft = compress_eabnet_spectrum(noisy_stft)
        fused_feature = self._extract_ce_feature_from_stft(noisy_stft, target_dirs)
        estimated_stft = self.eabnet_backbone(fused_feature, noisy_stft)
        if self.use_magnitude_compression:
            estimated_stft = restore_eabnet_spectrum(estimated_stft)
        return self._get_istft(estimated_stft, original_length)

    def extra_repr(self) -> str:
        """返回粗提取器 CE 与 EaBNet 精细增强器的主要配置。"""
        return (
            f"n_channels={self.n_channels}, ce_hidden_dim={self.ce_hidden_dim}, "
            f"num_blocks={self.num_blocks}, conv_mode={self.conv_mode!r}, "
            f"causal={self.causal}, "
            f"ce_output_dim={self.ce_output_dim}, "
            f"output_mode={self.output_mode!r}, bf_type={self.bf_type!r}, "
            f"use_magnitude_compression={self.use_magnitude_compression}, "
            f"eabnet_base_channels={self.eabnet_base_channels}, "
            f"eabnet_embed_dim={self.eabnet_embed_dim}, "
            f"eabnet_tcn_channels={self.eabnet_tcn_channels}, "
            f"eabnet_tcn_kernel_size={self.eabnet_tcn_kernel_size}, "
            f"eabnet_tcn_depth={self.eabnet_tcn_depth}, "
            f"eabnet_tcn_groups={self.eabnet_tcn_groups}, "
            f"eabnet_bf_hidden_size={self.eabnet_bf_hidden_size}"
        )


class _ComplexityReport:
    """集中格式化并打印模型的复杂度报告。"""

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

    @staticmethod
    def print_causality(stats, causal):
        """按固定格式打印频域逐帧因果性验证结果。"""
        print("======================= 因果性验证 ============================")
        print(f"CE 因果模式：     {'开启' if causal else '关闭'}")
        print(f"未来扰动起始帧：   {stats['causality_t_cut']}")
        print(f"历史输出最大差异： {stats['causality_difference']:.8e}")
        print(f"判定阈值：         {stats['causality_tolerance']:.1e}")
        if stats["is_causal"]:
            print("验证结果：固定 DOA 条件下，模型满足频域逐帧因果性。")
        else:
            print("验证结果：模型存在未来信息依赖，不满足频域逐帧因果性。")
        print("===============================================================\n")


class COREComplexityProfiler:
    """统一统计 CORE-DSE 各模块的 MACs、参数量及占比。

    参数:
        model: 待统计的 CORE 模型。
        n_samples: 输入波形采样点数，用于确定 STFT 时频尺寸。
        batch_size: 统计所对应的 batch 大小；MACs 随其线性缩放。

    统计边界:
        Frontend 仅包含双路输入投影和两个 CoarseExtractorBranch，不包含 STFT、IPD、
        ConditionEncoder、复数空间滤波或 ISTFT；Total 为 Frontend 与 Backbone
        之和。TF-GCA 的投影、权重折叠和 BMM 由自定义 ptflops Hook 统一统计。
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

    class _EaBNetProfileWrapper(nn.Module):
        """为双输入 EaBNet 主干提供固定多通道频谱。"""

        def __init__(
            self,
            module: EaBNet,
            n_freq: int,
            n_times: int,
        ):
            super().__init__()
            self.module = module
            self.register_buffer(
                "noisy_stft",
                torch.zeros(
                    1,
                    module.n_channels,
                    n_freq,
                    n_times,
                    dtype=torch.complex64,
                ),
            )

        def forward(self, fused_feature: torch.Tensor) -> torch.Tensor:
            """扩展固定复频谱并执行 EaBNet 主干。"""
            noisy_stft = self.noisy_stft.expand(
                fused_feature.shape[0],
                -1,
                -1,
                -1,
            )
            return self.module(fused_feature, noisy_stft)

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
        """统计 TF-GCA 投影、权重折叠与两次 BMM 的完整 MACs。"""
        del output
        main_feature = inputs[0]
        n_batch, _, n_freq, n_times = main_feature.shape
        n_tf = n_freq * n_times

        projection_macs = 2 * n_batch * module.condition_dim * module.hidden_dim
        weight_folding_macs = 2 * n_batch * module.hidden_dim**2
        bmm_macs = 2 * n_batch * n_tf * module.num_heads * module.hidden_dim
        # 折叠投影仍需计入实际偏置的点积与广播加法。
        hidden_dim = module.hidden_dim
        query_bias = int(module.query_projection.bias is not None)
        key_bias = int(module.key_projection.bias is not None)
        value_bias = int(module.value_projection.bias is not None)
        output_bias = int(module.output_projection.bias is not None)
        bias_macs = n_batch * hidden_dim * (key_bias + value_bias + query_bias)
        bias_macs += n_batch * n_tf * (
            module.num_heads * query_bias + hidden_dim * output_bias
        )
        module.__flops__ += int(
            projection_macs + weight_folding_macs + bmm_macs + bias_macs
        )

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

    def _profile_eabnet(self) -> tuple[int, int]:
        """使用单输入适配器统计 EaBNet 主干。"""
        wrapper = self._EaBNetProfileWrapper(
            self.model.eabnet_backbone,
            self.n_freq,
            self.n_times,
        )
        return self._profile_module(
            wrapper,
            (
                self.model.ce_output_dim,
                self.n_freq,
                self.n_times,
            ),
        )

    def check_causality(
        self,
        t_cut: int | None = None,
        tolerance: float = 1.0e-6,
    ) -> dict[str, float | int | bool]:
        """扰动未来频谱并验证固定 DOA 下的历史输出是否保持不变。"""
        if self.n_times < 3:
            raise ValueError("因果性验证至少需要 3 个时频帧")
        if tolerance <= 0:
            raise ValueError(f"tolerance 必须为正数，当前为 {tolerance}")

        t_cut = self.n_times // 2 if t_cut is None else t_cut
        if not isinstance(t_cut, int) or isinstance(t_cut, bool):
            raise TypeError(f"t_cut 必须是整数，当前为 {t_cut!r}")
        if not 0 < t_cut < self.n_times:
            raise ValueError(f"t_cut 必须位于 (0, {self.n_times})，当前为 {t_cut}")

        checked_model = copy.deepcopy(self.model).cpu().float().eval()
        generator = torch.Generator(device="cpu").manual_seed(16)
        spectrum_shape = (
            1,
            checked_model.n_channels,
            self.n_freq,
            self.n_times,
        )
        real_part = torch.randn(spectrum_shape, generator=generator)
        imag_part = torch.randn(spectrum_shape, generator=generator)
        noisy_stft_1 = torch.complex(real_part, imag_part)
        noisy_stft_2 = noisy_stft_1.clone()
        future_shape = (
            1,
            checked_model.n_channels,
            self.n_freq,
            self.n_times - t_cut,
        )
        future_real = torch.randn(future_shape, generator=generator)
        future_imag = torch.randn(future_shape, generator=generator)
        noisy_stft_2[..., t_cut:] = torch.complex(future_real, future_imag)
        target_dirs = torch.tensor([30.0], dtype=torch.float32)

        with torch.no_grad():
            fused_feature_1 = checked_model._extract_ce_feature_from_stft(
                noisy_stft_1,
                target_dirs,
            )
            fused_feature_2 = checked_model._extract_ce_feature_from_stft(
                noisy_stft_2,
                target_dirs,
            )
            estimated_stft_1 = checked_model.eabnet_backbone(
                fused_feature_1,
                noisy_stft_1,
            )
            estimated_stft_2 = checked_model.eabnet_backbone(
                fused_feature_2,
                noisy_stft_2,
            )
            difference = (
                (estimated_stft_1[..., :t_cut] - estimated_stft_2[..., :t_cut])
                .abs()
                .max()
                .item()
            )

        return {
            "causality_difference": difference,
            "causality_tolerance": tolerance,
            "causality_t_cut": t_cut,
            "is_causal": difference < tolerance,
        }

    def profile(self) -> dict[str, float | int]:
        """统计 Input Proj.、TF-GCA、LGM、Frontend 和 Backbone。"""
        input_projection_macs = 0
        input_projection_params = 0
        projections = (
            self.model.spectral_feature_projection,
            self.model.spatial_feature_projection,
        )
        for projection in projections:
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

        ce_macs = input_projection_macs + tf_gca_macs + lgm_macs
        ce_params = input_projection_params + tf_gca_params + lgm_params
        fe_macs, fe_params = self._profile_eabnet()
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
            "ce_macs": ce_macs,
            "fe_macs": fe_macs,
            "total_macs": total_macs,
            "input_projection_params": input_projection_params,
            "tf_gca_params": tf_gca_params,
            "lgm_params": lgm_params,
            "ce_params": ce_params,
            "fe_params": fe_params,
            "total_params": total_params,
            "input_projection_macs_ratio": (input_projection_macs / ce_macs),
            "tf_gca_macs_ratio": tf_gca_macs / ce_macs,
            "lgm_macs_ratio": lgm_macs / ce_macs,
            "input_projection_params_ratio": (
                input_projection_params / ce_params
            ),
            "tf_gca_params_ratio": tf_gca_params / ce_params,
            "lgm_params_ratio": lgm_params / ce_params,
            "ce_macs_ratio": ce_macs / total_macs,
            "ce_params_ratio": ce_params / total_params,
        }

    def print_report(self) -> dict[str, float | int | bool]:
        """打印各模块的复杂度表并返回原始统计。"""
        stats = self.profile()
        stats.update(self.check_causality())
        _ComplexityReport.print_breakdown(
            "CE Breakdown",
            stats,
            (
                ("Input Projection", "input_projection"),
                ("TF-GCA", "tf_gca"),
                ("LGM", "lgm"),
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
        _ComplexityReport.print_causality(stats, self.model.causal)
        return stats


if __name__ == "__main__":
    # 直接使用模型与统一统计类的默认参数。
    torch.manual_seed(16)
    core_net = CORE().cpu().eval()
    try:
        COREComplexityProfiler(core_net).print_report()
    except Exception as error:
        print(f"复杂度或因果性验证失败（可选检查）：{error}")
