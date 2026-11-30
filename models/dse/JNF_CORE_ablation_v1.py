"""端到端双分支 JNF：多麦复谱与可组合空间特征分别融合 DOA，再估计 Mic0 的复掩码。
直接运行本文件可验证波形前向并统计所选配置的参数与 MACs。
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


SPATIAL_FEATURES = ("mag", "phase", "ild", "ipd", "stft_diff")
LGM_CONV_MODES = (
    "SwiGLU",
    "T-GConv",
    "F-GConv",
    "TF-DPGConv",
    "FT-DPGConv",
    "2D-GConv",
)


def _positive_int(value: int, name: str) -> int:
    """检查通道数、头数和块数等正整数配置。"""
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} 必须为正整数，当前为 {value!r}")
    return value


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


class TFGCA(nn.Module):
    """将全局方向作为 K/V，以标准折叠运算调制逐时频点的声学特征。"""

    def __init__(self, hidden_dim: int, condition_dim: int, num_heads: int, dropout: float):
        """初始化与原标准 TF-GCA 相同的归一化及 Q/K/V 投影。"""
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("CE 隐藏通道数必须能被 num_heads 整除")
        self.hidden_dim = hidden_dim
        self.condition_dim = condition_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim**-0.5
        self.feature_norm = nn.LayerNorm(hidden_dim)
        self.condition_norm = nn.LayerNorm(condition_dim)
        self.query_projection = nn.Conv2d(hidden_dim, hidden_dim, 1)
        self.key_projection = nn.Linear(condition_dim, hidden_dim)
        self.value_projection = nn.Linear(condition_dim, hidden_dim)
        self.gate_activation = nn.Sigmoid()
        self.output_projection = nn.Conv2d(hidden_dim, hidden_dim, 1)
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

    def forward(self, main_feature: torch.Tensor, condition_feature: torch.Tensor) -> torch.Tensor:
        """把方向相关的更新加回当前声学特征。"""
        update = self._forward_standard_folded(
            _channel_layer_norm(main_feature, self.feature_norm),
            self.condition_norm(condition_feature),
        )
        return main_feature + self.output_dropout(update)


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
    """先进行 TF-GCA 方向调制，再由 LGM 建模局部上下文。"""

    def __init__(self, hidden_dim, condition_dim, num_heads, dropout, lgm_options):
        """为一个 CE 块创建独立的方向融合层和局部门控层。"""
        super().__init__()
        self.tf_gca = TFGCA(hidden_dim, condition_dim, num_heads, dropout)
        self.lgm = LGM(hidden_dim=hidden_dim, dropout=dropout, **lgm_options)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """对当前声学图注入方向并进行局部增强。"""
        return self.lgm(self.tf_gca(x, condition))


class CoarseExtractorBranch(nn.Module):
    """在独立的粗提取分支中反复使用同一个方向编码。"""

    def __init__(self, num_blocks, hidden_dim, condition_dim, num_heads, dropout, lgm_options):
        """按给定深度堆叠不共享权重的 CE 块。"""
        super().__init__()
        self.blocks = nn.ModuleList([
            ConditionFusionBlock(hidden_dim, condition_dim, num_heads, dropout, lgm_options)
            for _ in range(num_blocks)
        ])

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """返回保留频率轴与时间轴的分支特征图。"""
        for block in self.blocks:
            x = block(x, condition)
        return x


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


class BranchFusion(nn.Module):
    """融合对齐的 [B, C, F, T] 频谱与空间特征。

    参数:
        hidden_dim: 两个分支的通道数 C。
        fusion_type: 两分支的融合方式。
        num_heads: TF-GCA 的门控头数。
        cross_attention_mode: 全带或逐频点的跨帧注意力。
        cross_attention_dim: 跨帧注意力在每个时频点的总投影维数。
        cross_attention_num_heads: 跨帧注意力的头数。
        cross_attention_spatial_residual: 跨帧注意力是否也保留空间特征残差。
    """

    def __init__(
        self,
        hidden_dim: int,
        fusion_type: str,
        num_heads: int,
        cross_attention_mode: str,
        cross_attention_dim: int,
        cross_attention_num_heads: int,
        cross_attention_spatial_residual: bool,
    ):
        """按所选融合方式初始化必要的参数。"""
        super().__init__()
        if fusion_type not in (
            "concat", "add", "multiply", "film", "gated", "tf_gca", "cross_attention",
        ):
            raise ValueError(f"不支持的分支融合方式：{fusion_type!r}")
        self.hidden_dim = _positive_int(hidden_dim, "hidden_dim")
        self.fusion_type = fusion_type
        self.num_heads = _positive_int(num_heads, "num_heads")
        if cross_attention_mode not in ("fullband", "narrowband"):
            raise ValueError("cross_attention_mode 必须是 fullband 或 narrowband")
        if not isinstance(cross_attention_spatial_residual, bool):
            raise TypeError("cross_attention_spatial_residual 必须是布尔值")
        self.cross_attention_mode = cross_attention_mode
        self.cross_attention_dim = _positive_int(cross_attention_dim, "cross_attention_dim")
        self.cross_attention_num_heads = _positive_int(cross_attention_num_heads, "cross_attention_num_heads")
        if cross_attention_dim % cross_attention_num_heads:
            raise ValueError("cross_attention_dim 必须能被 cross_attention_num_heads 整除")
        self.cross_attention_spatial_residual = cross_attention_spatial_residual
        self.output_dim = 2 * hidden_dim if fusion_type == "concat" else hidden_dim

        if fusion_type == "film":
            self.film_proj = nn.Conv2d(hidden_dim, 2 * hidden_dim, kernel_size=1)
            nn.init.zeros_(self.film_proj.weight)
            nn.init.zeros_(self.film_proj.bias)
        elif fusion_type == "gated":
            self.gate_proj = nn.Conv2d(2 * hidden_dim, hidden_dim, kernel_size=1)
        elif fusion_type in ("tf_gca", "cross_attention"):
            if fusion_type == "tf_gca":
                projection_dim = hidden_dim
                if hidden_dim % num_heads:
                    raise ValueError("hidden_dim 必须能被 num_heads 整除")
                self.spectral_norm = nn.LayerNorm(hidden_dim)
                self.spatial_norm = nn.LayerNorm(hidden_dim)
            else:
                projection_dim = cross_attention_dim

            self.q_proj = nn.Conv2d(hidden_dim, projection_dim, kernel_size=1)
            self.k_proj = nn.Conv2d(hidden_dim, projection_dim, kernel_size=1)
            self.v_proj = nn.Conv2d(hidden_dim, projection_dim, kernel_size=1)
            self.out_proj = nn.Conv2d(projection_dim, hidden_dim, kernel_size=1)

    def _tf_gca(self, spectral: torch.Tensor, spatial: torch.Tensor) -> torch.Tensor:
        """在同一时频点按头门控空间特征，然后更新频谱特征。"""
        _, _, n_freq, n_frames = spectral.shape
        head_dim = self.hidden_dim // self.num_heads
        spectral_norm = _channel_layer_norm(spectral, self.spectral_norm)
        spatial_norm = _channel_layer_norm(spatial, self.spatial_norm)
        shape = (-1, self.num_heads, head_dim, n_freq, n_frames)
        query = self.q_proj(spectral_norm).reshape(shape)
        key = self.k_proj(spatial_norm).reshape(shape)
        value = self.v_proj(spatial_norm).reshape(shape)
        gate = torch.sigmoid((query * key).sum(dim=2, keepdim=True) * head_dim**-0.5)
        return spectral + self.out_proj((gate * value).flatten(1, 2))

    def _cross_attention(self, spectral: torch.Tensor, spatial: torch.Tensor) -> torch.Tensor:
        """沿整个时间轴读取空间特征，并按配置保留两路残差。"""
        batch, _, n_freq, n_frames = spectral.shape
        n_heads = self.cross_attention_num_heads
        head_dim = self.cross_attention_dim // n_heads
        shape = (batch, n_heads, head_dim, n_freq, n_frames)
        projected = (
            self.q_proj(spectral).reshape(shape),
            self.k_proj(spatial).reshape(shape),
            self.v_proj(spatial).reshape(shape),
        )
        if self.cross_attention_mode == "fullband":
            # 每个头使用所有频点共同计算一张跨帧权重图。
            query, key, value = (
                tensor.permute(0, 1, 4, 3, 2).flatten(-2).contiguous()
                for tensor in projected
            )
            attended = F.scaled_dot_product_attention(query, key, value)
            attended = attended.reshape(batch, n_heads, n_frames, n_freq, head_dim)
            attended = attended.permute(0, 1, 4, 3, 2)
        else:
            # 将频率并入批维，每个频点独立计算跨帧权重。
            query, key, value = (
                tensor.permute(0, 3, 1, 4, 2).contiguous().reshape(
                    batch * n_freq, n_heads, n_frames, head_dim,
                )
                for tensor in projected
            )
            attended = F.scaled_dot_product_attention(query, key, value)
            attended = attended.reshape(batch, n_freq, n_heads, n_frames, head_dim)
            attended = attended.permute(0, 2, 4, 1, 3)
        output = spectral + self.out_proj(attended.flatten(1, 2))
        if self.cross_attention_spatial_residual:
            output = output + spatial
        return output

    def forward(self, spectral: torch.Tensor, spatial: torch.Tensor) -> torch.Tensor:
        """在相同的频率与时间网格上融合两个分支。"""
        if (
            spectral.ndim != 4
            or spectral.shape != spatial.shape
            or spectral.shape[1] != self.hidden_dim
        ):
            raise ValueError(
                f"两个分支必须具有相同的 [B, {self.hidden_dim}, F, T] 形状，"
                f"当前为 {tuple(spectral.shape)} 和 {tuple(spatial.shape)}"
            )
        if self.fusion_type == "concat":
            return torch.cat((spectral, spatial), dim=1)
        if self.fusion_type == "add":
            return spectral + spatial
        if self.fusion_type == "multiply":
            return spectral * spatial
        if self.fusion_type == "film":
            gamma, beta = self.film_proj(spatial).chunk(2, dim=1)
            return (1.0 + gamma) * spectral + beta
        if self.fusion_type == "gated":
            gate = torch.sigmoid(self.gate_proj(torch.cat((spectral, spatial), dim=1)))
            return gate * spatial + (1.0 - gate) * spectral
        if self.fusion_type == "tf_gca":
            return self._tf_gca(spectral, spatial)
        return self._cross_attention(spectral, spatial)

    def extra_repr(self) -> str:
        """显示当前的融合方式和跨帧注意力配置。"""
        if self.fusion_type == "cross_attention":
            return (
                f"{self.fusion_type}, mode={self.cross_attention_mode!r}, "
                f"dim={self.cross_attention_dim}, heads={self.cross_attention_num_heads}, "
                f"spatial_residual={self.cross_attention_spatial_residual}"
            )
        return self.fusion_type


class CORE(nn.Module):
    """多麦 RI 和空间双支的方向性目标提取网络。

    noisy_td 为 [B, M, L] 多麦波形；target_dirs 为以度为单位的 [B] 方位角
    或 [B, 2] 方位角与俯仰角。输出为参考麦 Mic0 上的 [B, L] 波形。
    spatial_features 可按任意次序组合 mag、phase、ild、ipd、stft_diff。
    phase_encoding 可取 sincos 或 raw，只控制每麦绝对相位。
    两支共用 ce_hidden_dim 和球谐编码，块数可分别指定。branch_fusion_type
    可取 concat、add、multiply、film、gated、tf_gca 或 cross_attention。
    跨帧注意力支持 fullband 和 narrowband，cross_attention_dim 是所有头
    在每个时频点上的总投影宽度，cross_attention_spatial_residual 控制空间残差。
    fe_projection_dim 为 None 时按融合后的自然宽度接入 FT-JNF。
    """

    def __init__(
        self,
        # 音频输入与 STFT
        stft_length: int = 512,
        stft_shift: int = 256,
        sample_rate: int = 16000,
        n_channels: int = 6,
        *,
        # 粗提取双支
        spatial_features: list[str] | tuple[str, ...] = ("mag", "phase"),
        phase_encoding: str = "sincos",
        ce_hidden_dim: int = 64,
        spectral_num_blocks: int = 1,
        spatial_num_blocks: int = 1,
        spherical_order: int = 7,
        num_heads: int = 4,
        # 局部门控模块
        ffn_multiplier: float = 1.0,
        conv_mode: str = "T-GConv",
        temporal_kernel_size: int = 5,
        frequency_kernel_size: int = 3,
        conv_groups: int | None = 16,
        projection_groups: int = 2,
        use_channel_shuffle: bool = False,
        dropout: float = 0.0,
        # 两支末端融合
        branch_fusion_type: str = "concat",
        cross_attention_mode: str = "fullband",
        cross_attention_dim: int = 8,
        cross_attention_num_heads: int = 4,
        cross_attention_spatial_residual: bool = False,
        # 精细增强器
        fe_projection_dim: int | None = 128,
        ftjnf_n_lstm_hidden1: int = 256,
        ftjnf_n_lstm_hidden2: int = 128,
        ftjnf_dropout: float = 0.0,
    ):
        """配置固定双 CE 分支、可选谱空融合及参考通道波形重建。"""
        super().__init__()
        self.stft_length = _positive_int(stft_length, "stft_length")
        self.stft_shift = _positive_int(stft_shift, "stft_shift")
        self.sample_rate = _positive_int(sample_rate, "sample_rate")
        self.n_channels = _positive_int(n_channels, "n_channels")
        if n_channels < 2:
            raise ValueError("n_channels 至少为 2")
        if not isinstance(spatial_features, (tuple, list)) or not spatial_features:
            raise ValueError("spatial_features 必须是非空的特征列表或元组")
        for feature in spatial_features:
            if not isinstance(feature, str) or feature not in SPATIAL_FEATURES:
                raise ValueError(f"未知空间特征 {feature!r}，可选值为 {SPATIAL_FEATURES}")
        if len(set(spatial_features)) != len(spatial_features):
            raise ValueError("spatial_features 含重复项")
        if phase_encoding not in ("sincos", "raw"):
            raise ValueError("phase_encoding 必须为 sincos 或 raw")
        if not isinstance(spherical_order, int) or isinstance(spherical_order, bool) or spherical_order < 0:
            raise ValueError("spherical_order 必须为非负整数")
        self.spatial_features = tuple(spatial_features)
        self.phase_encoding = phase_encoding
        self.ce_hidden_dim = _positive_int(ce_hidden_dim, "ce_hidden_dim")
        self.spectral_num_blocks = _positive_int(spectral_num_blocks, "spectral_num_blocks")
        self.spatial_num_blocks = _positive_int(spatial_num_blocks, "spatial_num_blocks")
        _positive_int(num_heads, "num_heads")
        if fe_projection_dim is not None:
            _positive_int(fe_projection_dim, "fe_projection_dim")

        self.cirm_K, self.cirm_C = 10.0, 0.1
        self.register_buffer("window", torch.sqrt(torch.hann_window(stft_length)))
        self.condition_encoder = SphericalHarmonicEncoder(spherical_order)
        self.spectral_input_dim = 2 * n_channels
        channels_per_mic = {
            "mag": 1, "phase": 2 if phase_encoding == "sincos" else 1,
            "ild": 1, "ipd": 2, "stft_diff": 2,
        }
        self.spatial_input_dim = n_channels * sum(
            channels_per_mic[name] for name in self.spatial_features
        )
        lgm_options = dict(
            ffn_multiplier=ffn_multiplier, conv_mode=conv_mode, conv_groups=conv_groups,
            temporal_kernel_size=temporal_kernel_size, frequency_kernel_size=frequency_kernel_size,
            projection_groups=projection_groups, use_channel_shuffle=use_channel_shuffle,
        )
        branch_options = dict(
            hidden_dim=ce_hidden_dim, condition_dim=self.condition_encoder.output_dim,
            num_heads=num_heads, dropout=dropout, lgm_options=lgm_options,
        )
        self.spectral_feature_projection = nn.Conv2d(self.spectral_input_dim, ce_hidden_dim, 1)
        self.spectral_ce_branch = CoarseExtractorBranch(spectral_num_blocks, **branch_options)
        self.spatial_feature_projection = nn.Conv2d(self.spatial_input_dim, ce_hidden_dim, 1)
        self.spatial_ce_branch = CoarseExtractorBranch(spatial_num_blocks, **branch_options)
        self.branch_fusion = BranchFusion(
            ce_hidden_dim, branch_fusion_type, num_heads, cross_attention_mode,
            cross_attention_dim, cross_attention_num_heads, cross_attention_spatial_residual,
        )
        self.ce_output_dim = self.branch_fusion.output_dim
        self.fe_projection_dim = fe_projection_dim
        self.fe_input_dim = self.ce_output_dim if fe_projection_dim is None else fe_projection_dim
        self.fe_input_projection = None
        if self.ce_output_dim != self.fe_input_dim:
            self.fe_input_projection = nn.Conv2d(self.ce_output_dim, self.fe_input_dim, 1)
        self.ft_jnf = FTJNF(
            self.fe_input_dim, ftjnf_n_lstm_hidden1, ftjnf_n_lstm_hidden2, ftjnf_dropout,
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

    @staticmethod
    def _build_spectral_features(noisy_stft: torch.Tensor) -> torch.Tensor:
        """按先所有实部、再所有虚部堆叠多麦复谱。"""
        return torch.cat((noisy_stft.real, noisy_stft.imag), dim=1)

    def _build_spatial_features(self, noisy_stft: torch.Tensor) -> torch.Tensor:
        """按配置顺序堆叠每麦和环形相邻麦对的空间观测。"""
        features = self.spatial_features
        if "mag" in features or "ild" in features:
            magnitude = noisy_stft.abs()
        if "ipd" in features or "stft_diff" in features:
            neighbor = noisy_stft.roll(-1, dims=1)
        parts = []
        for feature in features:
            if feature == "mag":
                parts.append(magnitude)
            elif feature == "phase":
                phase = noisy_stft.angle()
                if self.phase_encoding == "sincos":
                    # 相位在静音处无定义；正余弦两部分均置零。
                    active = noisy_stft != 0
                    parts.extend((phase.sin() * active, phase.cos() * active))
                else:
                    parts.append(torch.where(noisy_stft != 0, phase, 0.0))
            elif feature == "ild":
                level = 20 * magnitude.clamp_min(1e-8).log10()
                parts.append(level - level.roll(-1, dims=1))
            elif feature == "ipd":
                cross = noisy_stft * neighbor.conj()
                unit = cross / cross.abs().clamp_min(1e-8)
                parts.extend((unit.imag, unit.real))
            else:  # stft_diff
                difference = noisy_stft - neighbor
                parts.extend((difference.real, difference.imag))
        return torch.cat(parts, dim=1)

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
        self, noisy_stft: torch.Tensor, target_dirs: torch.Tensor,
    ) -> torch.Tensor:
        """计算一次方向编码，分别调制两支，再融合两张特征图。"""
        if target_dirs is None or target_dirs.ndim == 0 or target_dirs.shape[0] != noisy_stft.shape[0]:
            raise ValueError("target_dirs 必须为与波形 batch 匹配的 [B] 或 [B, 2]")
        condition = self.condition_encoder(target_dirs).to(noisy_stft.real)
        spectral = self.spectral_feature_projection(self._build_spectral_features(noisy_stft))
        spatial = self.spatial_feature_projection(self._build_spatial_features(noisy_stft))
        return self.branch_fusion(
            self.spectral_ce_branch(spectral, condition),
            self.spatial_ce_branch(spatial, condition),
        )

    def forward(self, noisy_td: torch.Tensor, target_dirs: torch.Tensor) -> torch.Tensor:
        """由多麦波形和目标 DOA 估计参考通道目标波形。"""
        noisy_stft = self._get_stft(noisy_td)
        fused = self._extract_ce_feature_from_stft(noisy_stft, target_dirs)
        if self.fe_input_projection is not None:
            fused = self.fe_input_projection(fused)
        mask = self._get_complex_masks_from_stacked(self.ft_jnf(fused))
        return self._get_istft(noisy_stft[:, 0] * mask, noisy_td.shape[-1])

    def extra_repr(self) -> str:
        """在模型日志中显示输入表示及 FE 通道配置。"""
        return (
            f"spatial_features={self.spatial_features}, phase_encoding={self.phase_encoding!r}, "
            f"ce_hidden_dim={self.ce_hidden_dim}, fe_input_dim={self.fe_input_dim}, "
            f"fusion={self.branch_fusion.extra_repr()}"
        )


class COREComplexityProfiler:
    """统计指定输入尺寸下各模块的 MACs 和可训练参数量。

    MACs 计卷积、线性映射、LSTM 门的矩阵乘法、注意力点积和特征汇聚。
    不计偏置相关运算、逐元素运算、归一化、激活、STFT/iSTFT、
    原始频谱与空间特征构造、DOA 编码和 CRM 解码。
    卷积按输出位置的完整卷积核计数，含补零位置。
    """

    def __init__(self, model: CORE, n_samples: int = 16000, batch_size: int = 1):
        """从波形长度及实际 STFT 配置确定统计尺寸。"""
        self.model = model
        self.n_samples = _positive_int(n_samples, "n_samples")
        self.batch_size = _positive_int(batch_size, "batch_size")
        self.n_freq = model.stft_length // 2 + 1
        padded_length = n_samples + 2 * (model.stft_length // 2)
        self.n_times = (padded_length - model.stft_length) // model.stft_shift + 1
        self.n_positions = batch_size * self.n_freq * self.n_times

    @staticmethod
    def _parameters(module: nn.Module | None) -> int:
        """统计模块的可训练参数量。"""
        if module is None:
            return 0
        return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)

    def _conv_macs(self, module: nn.Module | None) -> int:
        """统计保持时频尺寸的卷积，卷积权重的形状已包含分组。"""
        if module is None:
            return 0
        return self.n_positions * sum(
            layer.weight.numel()
            for layer in module.modules()
            if isinstance(layer, nn.Conv2d)
        )

    def _tf_gca_macs(self, block: nn.Module) -> int:
        """统计基于全局方向条件的折叠版 TF-GCA。"""
        channels = block.hidden_dim
        condition_macs = 2 * self.batch_size * block.condition_dim * channels
        fold_macs = 2 * self.batch_size * channels**2
        attention_macs = 2 * self.n_positions * block.num_heads * channels
        return condition_macs + fold_macs + attention_macs

    def _profile_ce(
        self, projection: nn.Conv2d, branch: CoarseExtractorBranch,
    ) -> tuple[int, int]:
        """统计单支 CE 输入投影、TF-GCA 和 LGM。"""
        macs = self._conv_macs(projection)
        for block in branch.blocks:
            macs += self._tf_gca_macs(block.tf_gca)
            macs += self._conv_macs(block.lgm)
        return macs, self._parameters(projection) + self._parameters(branch)

    def _branch_attention_macs(self, fusion: BranchFusion) -> int:
        """统计谱空融合中投影之外的注意力矩阵乘法。"""
        if fusion.fusion_type == "tf_gca":
            return self.n_positions * fusion.hidden_dim
        if fusion.fusion_type == "cross_attention":
            # 全带将 F 个频点放进特征维，窄带对 F 个频点各算一次注意力。
            return 2 * self.n_positions * self.n_times * fusion.cross_attention_dim
        return 0

    def _ft_jnf_macs(self, backbone: nn.Module) -> int:
        """统计两个双向 LSTM 和频谱掩码输出层的矩阵乘法。"""
        recurrent_weights = sum(
            weight.numel()
            for lstm in (backbone.lstm1, backbone.lstm2)
            for name, weight in lstm.named_parameters(recurse=False)
            if name.startswith(("weight_ih_", "weight_hh_"))
        )
        return self.n_positions * (recurrent_weights + backbone.ff.weight.numel())

    def profile(self) -> dict[str, int]:
        """返回分模块统计，核对参数合计是否覆盖整个模型。"""
        model = self.model
        fusion_projection_macs = self._conv_macs(model.branch_fusion)
        fusion_attention_macs = self._branch_attention_macs(model.branch_fusion)
        parts = {
            "spectral_ce": self._profile_ce(model.spectral_feature_projection, model.spectral_ce_branch),
            "spatial_ce": self._profile_ce(model.spatial_feature_projection, model.spatial_ce_branch),
            "branch_fusion": (
                fusion_projection_macs + fusion_attention_macs, self._parameters(model.branch_fusion),
            ),
            "fe_projection": (self._conv_macs(model.fe_input_projection), self._parameters(model.fe_input_projection)),
            "fe": (self._ft_jnf_macs(model.ft_jnf), self._parameters(model.ft_jnf)),
        }
        stats = {
            "n_samples": self.n_samples,
            "batch_size": self.batch_size,
            "n_freq": self.n_freq,
            "n_times": self.n_times,
            "branch_fusion_projection_macs": fusion_projection_macs,
            "branch_fusion_attention_macs": fusion_attention_macs,
        }
        for part, (macs, params) in parts.items():
            stats[f"{part}_macs"] = macs
            stats[f"{part}_params"] = params
        stats["total_macs"] = sum(macs for macs, _ in parts.values())
        stats["total_params"] = sum(params for _, params in parts.values())
        if stats["total_params"] != self._parameters(model):
            raise RuntimeError("分模块参数量与模型的可训练参数量不一致")
        return stats

    def print_report(self) -> dict[str, int]:
        """打印各模块的复杂度并返回统计值。"""
        stats = self.profile()
        rows = (
            ("频谱分支 CE", "spectral_ce"),
            ("空间分支 CE", "spatial_ce"),
            ("谱空融合", "branch_fusion"),
            ("FE 输入投影", "fe_projection"),
            ("FT-JNF", "fe"),
            ("模型合计", "total"),
        )
        print(f"复杂度 · B={self.batch_size} · N={self.n_samples} · F={self.n_freq} · T={self.n_times}")
        print("模块\tMACs (G)\tParams (M)")
        for label, key in rows:
            macs = stats[f"{key}_macs"] / 1e9
            params = stats[f"{key}_params"] / 1e6
            print(f"{label}\t{macs:.6f}\t{params:.6f}")
        return stats


if __name__ == "__main__":
    args = {
        "seed": 16,  # 自检随机种子。
        "n_samples": 16000,  # 输入波形长度，单位为采样点。
        "batch_size": 1,  # 自检和复杂度统计的批大小。
        "network_config": {},  # 在此覆盖空间特征、融合方式及其他构造参数。
    }
    torch.manual_seed(args["seed"])
    model = CORE(**args["network_config"]).eval()
    noisy = torch.randn(args["batch_size"], model.n_channels, args["n_samples"])
    with torch.inference_mode():
        output = model(noisy, torch.zeros(args["batch_size"]))
    if output.shape != noisy[:, 0].shape or not torch.isfinite(output).all():
        raise RuntimeError("前向自检失败")
    print(model.extra_repr())
    print(f"输出形状：{tuple(output.shape)}")
    COREComplexityProfiler(model, args["n_samples"], args["batch_size"]).print_report()
