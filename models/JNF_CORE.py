"""CORE-DSE：以粗提取器 CE 和 FT-JNF 精细增强器 FE 实现方向性语音提取。"""
# 本次修改：统一 CORE、CE、LGM 命名与模型导入路径，保留历史配置和权重读取兼容。

import copy
import math

import torch
from torch import nn


CONDITION_ENCODING_TYPES = ("spherical_harmonic",)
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


class _SphericalHarmonicEncoder(nn.Module):
    """将一维或二维 DOA 编码为复球谐系数的实值堆叠。"""

    def __init__(self, spherical_order: int = 7):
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
        if not torch.isfinite(azimuth_deg).all() or not torch.isfinite(
            elevation_deg
        ).all():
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
        spherical_order: 球谐编码阶数，默认 7 阶，对应 128 维输出。
        encoding_type: 条件编码类型，当前仅支持 ``spherical_harmonic``。
    """

    def __init__(
        self,
        spherical_order: int = 7,
        encoding_type: str = "spherical_harmonic",
    ):
        super().__init__()
        if encoding_type not in CONDITION_ENCODING_TYPES:
            raise ValueError(
                f"encoding_type 必须是 {CONDITION_ENCODING_TYPES} 之一，"
                f"当前为 {encoding_type!r}"
            )

        self.encoder = _SphericalHarmonicEncoder(spherical_order=spherical_order)
        self.output_dim = self.encoder.output_dim

    def forward(self, target_dirs: torch.Tensor) -> torch.Tensor:
        """编码 [B] 或 [B, 2] DOA，返回 [B, output_dim] 条件特征。"""
        return self.encoder(target_dirs)


class TFGCA(nn.Module):
    """采用折叠计算的时频点级门控交叉注意力（TF-GCA）。

    TF-GCA 的全称为 Time-Frequency Gated Cross-Attention（时频门控交叉注意力）。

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
            torch.bmm(dynamic_gate_weight, query_flat)
            + dynamic_gate_bias.unsqueeze(-1)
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


class LocalGatedMixer(nn.Module):
    """局部门控混合器（Local Gated Mixer，LGM）。

    默认以时间分组卷积建模局部上下文，再执行门控混合；保留其他卷积模式用于消融。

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
        self.conv_groups = (
            self.ffn_hidden_dim if conv_groups is None else conv_groups
        )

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
                "temporal_kernel_size 必须为正奇数，"
                f"当前为 {temporal_kernel_size}"
            )
        if conv_mode in frequency_modes and (
            frequency_kernel_size <= 0 or frequency_kernel_size % 2 == 0
        ):
            raise ValueError(
                "frequency_kernel_size 必须为正奇数，"
                f"当前为 {frequency_kernel_size}"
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


class CoarseExtractionBlock(nn.Module):
    """由 TF-GCA 和局部门控混合器 LGM 顺序组成的 CE 处理块。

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
    ):
        super().__init__()
        self.tf_gca = TFGCA(
            hidden_dim=hidden_dim,
            condition_dim=condition_dim,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.lgm = LocalGatedMixer(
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
        """先执行方向门控交叉注意力，再执行局部门控混合器（Local Gated Mixer，LGM）。"""
        x = self.tf_gca(main_feature, condition_feature)
        return self.lgm(x)


class CoarseExtractorBranch(nn.Module):
    """粗提取器（Coarse Extractor，CE）的单条频谱或空间分支。

    参数:
        hidden_dim: 主特征通道数，对应输入 [B, C, F, T] 中的 C。
        condition_dim: 已编码方向条件的特征维度。
        num_blocks: 顺序堆叠的 CE 处理块数量。
        num_heads: 每个 CE 处理块中 TF-GCA 的注意力头数。
        ffn_multiplier: 每个 LGM 的隐藏通道扩张倍数。
        temporal_kernel_size: 时间轴卷积核大小。
        frequency_kernel_size: 频率轴卷积核大小。
        conv_mode: LGM 的卷积模式。
        conv_groups: 分组卷积组数；为 None 时采用深度卷积。
        dropout: 所有 CE 处理块共享的丢弃概率配置。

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
                CoarseExtractionBlock(
                    hidden_dim=hidden_dim,
                    condition_dim=condition_dim,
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
        """将同一条件特征依次注入全部 CE 处理块。"""
        x = main_feature
        for block in self.blocks:
            x = block(x, condition_feature)
        return x

    def extra_repr(self) -> str:
        """返回 CE 分支的主要堆叠配置。"""
        return (
            f"hidden_dim={self.hidden_dim}, num_blocks={self.num_blocks}, "
            f"condition_dim={self.condition_dim}"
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


class CORE(nn.Module):
    """组装粗提取器 CE 与 FT-JNF 精细增强器 FE 的 CORE。

    参数:
        stft_length: STFT 窗长和 FFT 点数。
        stft_shift: STFT 帧移。
        n_channels: 输入麦克风通道数。
        ce_hidden_dim: 每个 CE 分支的特征通道数。
        num_blocks: 每个分支顺序堆叠的 CE 处理块数量。
        spherical_order: ConditionEncoder 的球谐编码阶数。
        encoding_type: ConditionEncoder 的编码类型。
        num_heads: 每个 CE 处理块中 TF-GCA 的注意力头数。
        ffn_multiplier: LGM 的内部通道扩张倍数。
        temporal_kernel_size: 时间轴卷积核大小。
        frequency_kernel_size: 频率轴卷积核大小。
        conv_mode: 两个分支共享的 LGM 卷积模式。
        conv_groups: 分组卷积组数；为 None 时采用深度卷积。
        dropout: 两个 CE 分支中 TF-GCA 与 LGM 的丢弃概率。

        legacy_config: 仅用于兼容历史配置中的分支通道参数。

    输入:
        noisy_td: [B, n_channels, samples] 多通道时域信号。
        target_dirs: [B] 方位角或 [B, 2] 方位角与俯仰角，单位为度。

    输出:
        [B, samples] 参考通道上的增强波形。
    """

    def __init__(
        self,
        stft_length: int = 512,
        stft_shift: int = 256,
        n_channels: int = 6,
        ce_hidden_dim: int = 64,
        num_blocks: int = 1,
        spherical_order: int = 5,
        encoding_type: str = "spherical_harmonic",
        num_heads: int = 4,
        ffn_multiplier: int = 1,
        temporal_kernel_size: int = 5,
        frequency_kernel_size: int = 3,
        conv_mode: str = "T-GConv",
        conv_groups: int | None = 16,
        dropout: float = 0.0,
        **legacy_config,
    ):
        super().__init__()
        if legacy_config:
            if set(legacy_config) != {"dix_hidden_dim"}:
                raise TypeError(f"不支持的历史模型参数：{sorted(legacy_config)}")
            legacy_hidden_dim = legacy_config["dix_hidden_dim"]
            if ce_hidden_dim != 64 and ce_hidden_dim != legacy_hidden_dim:
                raise TypeError("ce_hidden_dim 与历史通道参数不一致")
            ce_hidden_dim = legacy_hidden_dim
        if stft_length <= 0:
            raise ValueError(f"stft_length 必须为正数，当前为 {stft_length}")
        if stft_shift <= 0:
            raise ValueError(f"stft_shift 必须为正数，当前为 {stft_shift}")
        if n_channels < 2:
            raise ValueError(f"n_channels 必须至少为 2，当前为 {n_channels}")
        if ce_hidden_dim <= 0:
            raise ValueError(
                f"ce_hidden_dim 必须为正数，当前为 {ce_hidden_dim}"
            )

        self.stft_length = stft_length
        self.stft_shift = stft_shift
        self.n_channels = n_channels
        self.ce_hidden_dim = ce_hidden_dim
        self.num_blocks = num_blocks
        self.conv_mode = conv_mode
        self.ce_output_dim = 2 * ce_hidden_dim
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

        self.condition_encoder = ConditionEncoder(
            spherical_order=spherical_order,
            encoding_type=encoding_type,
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
            "conv_mode": conv_mode,
            "conv_groups": conv_groups,
            "dropout": dropout,
        }
        self.spectral_ce_branch = CoarseExtractorBranch(**stack_kwargs)
        self.spatial_ce_branch = CoarseExtractorBranch(**stack_kwargs)
        self.ft_jnf = FTJNF(input_dim=self.ce_output_dim)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict,
        missing_keys, unexpected_keys, error_msgs,
    ):
        """将历史检查点中的分支与 LGM 参数键迁移到论文命名。"""
        legacy_names = {
            "signal_dix_module": "spectral_ce_branch",
            "spatial_dix_module": "spatial_ce_branch",
            "ce_swiglu": "lgm",
        }
        for key in list(state_dict):
            if not key.startswith(prefix):
                continue
            relative_key = key[len(prefix):]
            renamed_key = prefix + ".".join(
                legacy_names.get(part, part) for part in relative_key.split(".")
            )
            if renamed_key != key:
                if renamed_key in state_dict:
                    error_msgs.append(f"检查点同时包含旧键 {key} 与新键 {renamed_key}")
                else:
                    state_dict[renamed_key] = state_dict[key]
                del state_dict[key]
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )

    def _get_stft(self, td_signal: torch.Tensor) -> torch.Tensor:
        """将 [B, C, samples] 时域信号转换为复数 STFT。"""
        if td_signal.ndim != 3:
            raise ValueError("noisy_td 必须为 [B, C, samples]")
        n_batch, n_channels, n_samples = td_signal.shape
        if n_channels != self.n_channels:
            raise ValueError(
                f"期望 {self.n_channels} 个通道，当前为 {n_channels}"
            )
        stft = torch.stft(
            td_signal.reshape(n_batch * n_channels, n_samples),
            self.stft_length,
            self.stft_shift,
            window=self.window,
            center=True,
            onesided=True,
            return_complex=True,
        )
        return stft.reshape(
            n_batch,
            n_channels,
            stft.shape[-2],
            stft.shape[-1],
        )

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
        return torch.istft(
            stft,
            self.stft_length,
            self.stft_shift,
            window=self.window,
            center=True,
            onesided=True,
            return_complex=False,
            length=original_length,
        )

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

    def extract_ce_feature(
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
        """执行双分支方向融合、CRM 估计和参考通道波形重建。"""
        original_length = noisy_td.shape[-1]
        noisy_stft = self._get_stft(noisy_td)
        fused_feature = self.extract_ce_feature(noisy_stft, target_dirs)
        compressed_mask = self.ft_jnf(fused_feature)
        speech_mask = self._get_complex_masks_from_stacked(compressed_mask)
        estimated_stft = noisy_stft[:, 0, ...] * speech_mask
        return self._get_istft(estimated_stft, original_length)

    def extra_repr(self) -> str:
        """返回粗提取器 CE 与 FT-JNF 的主要配置。"""
        return (
            f"n_channels={self.n_channels}, ce_hidden_dim={self.ce_hidden_dim}, "
            f"num_blocks={self.num_blocks}, conv_mode={self.conv_mode!r}, "
            f"ce_output_dim={self.ce_output_dim}"
        )


class COREComplexityProfiler:
    """统一统计 CORE 各模块的 MACs、参数量及占比。

    参数:
        model: 待统计的 CORE 模型。
        n_samples: 输入波形采样点数，用于确定 STFT 时频尺寸。
        batch_size: 统计所对应的 batch 大小；MACs 随其线性缩放。

    统计边界:
        Coarse Extractor (CE) 仅包含双路输入投影和两条 CoarseExtractorBranch 分支，不包含 STFT、IPD、
        ConditionEncoder、CRM 恢复或 ISTFT；Total 为 Coarse Extractor (CE) 与 Fine Enhancer (FE)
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

        projection_macs = (
            2
            * n_batch
            * module.condition_dim
            * module.hidden_dim
        )
        weight_folding_macs = 2 * n_batch * module.hidden_dim**2
        bmm_macs = (
            2
            * n_batch
            * n_tf
            * module.num_heads
            * module.hidden_dim
        )
        module.__flops__ += int(
            projection_macs + weight_folding_macs + bmm_macs
        )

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
        """统计 Input Proj.、TF-GCA、LGM、Coarse Extractor (CE) 和 Fine Enhancer (FE)。"""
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

        ce_macs = (
            input_projection_macs + tf_gca_macs + lgm_macs
        )
        ce_params = (
            input_projection_params + tf_gca_params + lgm_params
        )
        fe_macs, fe_params = self._profile_module(
            self.model.ft_jnf,
            (self.model.ce_output_dim, self.n_freq, self.n_times),
        )
        total_macs = ce_macs + fe_macs
        total_params = ce_params + fe_params
        unique_model_params = sum(
            parameter.numel()
            for parameter in self.model.parameters()
            if parameter.requires_grad
        )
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
            "input_projection_macs_ratio": (
                input_projection_macs / ce_macs
            ),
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

    def print_report(self) -> dict[str, float | int]:
        """执行统计、打印统一格式报告并返回原始结果。"""
        stats = self.profile()
        print("==================== Coarse Extractor (CE) MACs ========================")
        print(
            "Input Proj.:        "
            f"{stats['input_projection_macs'] / 1e9:.3f} GMACs "
            f"({stats['input_projection_macs_ratio'] * 100:.1f}%)"
        )
        print(
            "TF-GCA:             "
            f"{stats['tf_gca_macs'] / 1e9:.3f} GMACs "
            f"({stats['tf_gca_macs_ratio'] * 100:.1f}%)"
        )
        print(
            "LGM:                "
            f"{stats['lgm_macs'] / 1e9:.3f} GMACs "
            f"({stats['lgm_macs_ratio'] * 100:.1f}%)"
        )
        print(f"Coarse Extractor (CE):           {stats['ce_macs'] / 1e9:.3f} GMACs")
        print("===============================================================\n")

        print("=============== Coarse Extractor (CE) Params ===========================")
        print(
            "Input Proj.:        "
            f"{stats['input_projection_params'] / 1e6:.3f} M "
            f"({stats['input_projection_params_ratio'] * 100:.1f}%)"
        )
        print(
            "TF-GCA:             "
            f"{stats['tf_gca_params'] / 1e6:.3f} M "
            f"({stats['tf_gca_params_ratio'] * 100:.1f}%)"
        )
        print(
            "LGM:                "
            f"{stats['lgm_params'] / 1e6:.3f} M "
            f"({stats['lgm_params_ratio'] * 100:.1f}%)"
        )
        print(f"Coarse Extractor (CE):           {stats['ce_params'] / 1e6:.3f} M")
        print("===============================================================\n")

        print("================ Total Complexity (ptflops) ==================")
        print(
            "Coarse Extractor (CE) MACs:   "
            f"{stats['ce_macs'] / 1e9:.3f} GMACs "
            f"({stats['ce_macs_ratio'] * 100:.1f}%)"
        )
        print(f"Fine Enhancer (FE) MACs:   {stats['fe_macs'] / 1e9:.3f} GMACs")
        print(f"Total MACs:      {stats['total_macs'] / 1e9:.3f} GMACs")
        print(
            "Coarse Extractor (CE) Params: "
            f"{stats['ce_params'] / 1e6:.3f} M "
            f"({stats['ce_params_ratio'] * 100:.1f}%)"
        )
        print(f"Fine Enhancer (FE) Params: {stats['fe_params'] / 1e6:.3f} M")
        print(f"Total Params:    {stats['total_params'] / 1e6:.3f} M")
        print("===============================================================\n")
        return stats


if __name__ == "__main__":
    # 直接使用模型与统一统计类的默认参数。
    torch.manual_seed(16)
    core_net = CORE().cpu().eval()
    try:
        COREComplexityProfiler(core_net).print_report()
    except Exception as error:
        print(f"ptflops complexity check failed (optional): {error}")
