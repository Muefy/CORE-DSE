"""独立实现 Array C 四麦三维 SDFM、标准 SpatialNet、波形重建及分模块复杂度统计。
模型按 Mic0 逐时频幅度归一化，在预测目标复谱后恢复尺度，前端宽度、深度和候选方向可调。
直接运行使用 args 配置进行前向自检，复杂度统计额外需要可选的 ptflops。
"""

import copy
import math
from collections.abc import Sequence
from numbers import Real
from typing import Optional, Tuple

import torch
import torch.nn.init as init
from torch import Tensor, nn
from torch.nn import MultiheadAttention
from torch.nn import functional as F
from torch.nn.parameter import Parameter


# Array C 按 Mic0 至 Mic3 排列，先用 FP32 表示毫米，再转换为米。
_ARRAY_C_GEOMETRY_MM = (
    (23.0, 23.0, 0.0), (-23.0, 23.0, 0.0),
    (-23.0, -23.0, 0.0), (23.0, -23.0, 0.0),
)


def normalize_spatialnet_spectrum(
    spectrum: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按 Mic0 逐时频幅度缩放各麦复谱，返回归一化谱及恢复尺度。"""
    scale = spectrum[:, :1].abs() + 1.0e-6
    return spectrum / scale, scale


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
        """将 [...,组数,输入维度] 映射为 [...,组数,输出维度]。"""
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


class SpatialNetLayer(nn.Module):
    """组合跨频带模块与窄带时序模块的双路径残差层。"""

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
    ) -> None:
        """初始化跨频带和窄带时序模块。"""
        super().__init__()
        f_conv_groups = conv_groups[0]
        t_conv_groups = conv_groups[1]
        f_kernel_size = kernel_size[0]
        t_kernel_size = kernel_size[1]

        # 跨频带路径先执行局部频率卷积。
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

        # 压缩通道后执行全频带线性映射。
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

        # 窄带路径依次执行时间自注意力和时间卷积前馈网络。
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

    def forward(self, x: Tensor, att_mask: Optional[Tensor] = None) -> Tensor:
        """保持 [B,F,T,H] 布局，依次执行跨频带与窄带残差更新。"""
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
        return f"full_share={self.full_share}"


class SpatialNet(nn.Module):
    """频域 SpatialNet 复谱映射主干，交替建模跨频带与窄带时序信息。

    输入:
        features: [B,input_dim,F,T] 融合特征，F 与 num_freqs 一致。

    输出:
        [B,F,T] 单通道目标复谱。

    参数:
        input_dim: 融合特征通道数，默认 128。
        num_freqs: 频点数，决定全频带线性权重尺寸，默认 257。
        num_layers: 双路径层数。
        dim_hidden: 隐藏特征维度。
        dim_ffn: 时间卷积前馈网络的中间维度。
        dim_squeeze: 全频带模块的压缩通道数。
        num_heads: 时间自注意力的头数。
        dropout: 自注意力、时间前馈及全频带模块的丢弃概率。
        kernel_size: 频率卷积和时间卷积的核大小。
        conv_groups: 频率卷积和时间卷积的分组数。
        padding: 频率卷积的填充模式。
        full_share: 编号大于该值的层共享前层全频带线性参数。
        encoder_kernel_size: 输入时间卷积的核大小。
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
    ):
        """校验主干的维度、注意力与卷积配置，并初始化频域精增强器。"""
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

        # 对每个频点独立执行时间卷积编码。
        self.encoder = nn.Conv1d(
            in_channels=input_dim,
            out_channels=dim_hidden,
            kernel_size=encoder_kernel_size,
            stride=1,
            padding="same",
        )

        # 堆叠双路径层，并保持全频带参数的共享顺序。
        full = None
        layers = []
        for l in range(num_layers):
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
            )
            full = layer.full
            layers.append(layer)
        self.layers = nn.ModuleList(layers)

        # 将隐藏特征解码为目标谱实部与虚部。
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

    def _predict_real_output(self, features: torch.Tensor) -> torch.Tensor:
        """将 [B,C,F,T] 特征映射为 [B,2,F,T] 目标谱实虚部。"""
        n_batch, n_freq, n_times = self._validate_feature_input(features)
        n_channel = features.shape[1]

        # [B, C, F, T] → [B, F, T, C] → [B*F, T, C] → [B*F, C, T]
        x = features.permute(0, 2, 3, 1).reshape(n_batch * n_freq, n_times, n_channel)
        x = x.permute(0, 2, 1)  # [B*F, C, T]
        x = self.encoder(x)  # [B*F, H, T]
        x = x.permute(0, 2, 1)  # [B*F, T, H]
        x = x.reshape(n_batch, n_freq, n_times, self.dim_hidden)  # [B, F, T, H]

        for m in self.layers:
            x = m(x)

        # [B, F, T, H] → Linear → [B, F, T, 2] → [B, 2, F, T]
        x = self.decoder(x)
        x = x.permute(0, 3, 1, 2)  # [B, 2, F, T]
        return x

    def forward(
        self,
        features: torch.Tensor,
    ) -> torch.Tensor:
        """将融合特征直接映射为单通道复数 STFT。"""
        self._validate_feature_input(features)
        real_output = self._predict_real_output(features)
        return torch.complex(real_output[:, 0, ...], real_output[:, 1, ...])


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


class _ChannelLayerNorm(nn.LayerNorm):
    """在每个时频点沿通道维执行归一化。"""

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        """接收并返回 [B, C, F, T] 特征。"""
        return super().forward(feature.movedim(1, -1)).movedim(-1, 1)


class _ResidualFeatureBlock(nn.Module):
    """通过可选的时频深度卷积与通道前馈网络提取残差特征。"""

    def __init__(self, channels: int, local_tf: bool, ffn_multiplier: int = 2, local_kernel_size: int = 3):
        """初始化局部卷积与指定隐藏宽度的通道前馈网络。"""
        super().__init__()
        self.local_mix = (
            nn.Sequential(
                _ChannelLayerNorm(channels),
                nn.Conv2d(channels, channels, local_kernel_size,
                          padding=local_kernel_size // 2, groups=channels),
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


def _validate_direction_offsets(offsets: Sequence[float], name: str) -> tuple[float, ...]:
    """校验候选偏移是非空、有限且无重复的实数序列。"""
    if (not isinstance(offsets, Sequence) or isinstance(offsets, (str, bytes)) or not offsets
            or any(isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
                   for value in offsets)):
        raise ValueError(f"{name} 必须是非空的有限实数序列")
    values = tuple(float(value) for value in offsets)
    if len(set(values)) != len(values):
        raise ValueError(f"{name} 不得包含重复偏移")
    encoded = torch.tensor(values, dtype=torch.float32)
    if not torch.isfinite(encoded).all() or encoded.unique().numel() != len(values):
        raise ValueError(f"{name} 转换为 FP32 后必须有限且无重复")
    return values


class _SDFMFrontEnd(nn.Module):
    """提取归一化谱、原始对数幅度和带阵列几何先验的空间特征。"""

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
        elevation_offsets_deg: Sequence[float] = (-15.0, 0.0, 15.0),
        sound_speed: float = 343.0,
        direction_dim: int = 3,
    ):
        """按实际麦数构造全配对、候选网格及可配置的双分支。"""
        super().__init__()
        for name, value in (("branch_channels", branch_channels), ("ffn_multiplier", ffn_multiplier)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} 必须是正整数")
        for name, value in (("num_tf_blocks", num_tf_blocks), ("num_spatial_blocks", num_spatial_blocks)):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} 必须是非负整数")
        if type(local_kernel_size) is not int or local_kernel_size <= 0 or local_kernel_size % 2 != 1:
            raise ValueError("local_kernel_size 必须是正奇数")
        azimuth_offsets_deg = _validate_direction_offsets(azimuth_offsets_deg, "azimuth_offsets_deg")
        elevation_offsets_deg = _validate_direction_offsets(elevation_offsets_deg, "elevation_offsets_deg")
        if (isinstance(sound_speed, bool) or not isinstance(sound_speed, Real)
                or not math.isfinite(sound_speed) or sound_speed <= 0):
            raise ValueError("sound_speed 必须是有限正实数")
        self.sound_speed = float(sound_speed)
        self.output_dim = 2 * branch_channels
        n_channels = mic_positions_m.shape[0]
        pairs = torch.triu_indices(n_channels, n_channels, offset=1)
        self.register_buffer("mic_positions_m", mic_positions_m)
        self.register_buffer("pair_first", pairs[0], persistent=False)
        self.register_buffer("pair_second", pairs[1], persistent=False)
        self.register_buffer(
            "azimuth_offsets", torch.tensor(azimuth_offsets_deg), persistent=False,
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
        normalized_stft: torch.Tensor,
        raw_stft: torch.Tensor,
        target_dirs: torch.Tensor,
    ) -> torch.Tensor:
        """从对齐频谱输出 [B,2×branch_channels,F,T] 特征。"""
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
        target_dirs: [B, 2] 方位角与俯仰角，单位为度；方位 0° 指向正 Y 轴，
            90° 指向正 X 轴，正俯仰朝正 Z 轴。

    输出:
        [B, samples] 参考麦克风 Mic0 尺度下的增强波形。
    """

    def __init__(
        self,
        # 音频输入与 STFT
        stft_length: int = 512,
        stft_shift: int = 256,
        n_channels: int = 4,
        *,
        sample_rate: int = 16000,
        mic_positions_m: Sequence[Sequence[float]] | None = None,

        # SDFM 分支宽度与深度
        sdfm_branch_channels: int = 64,
        sdfm_num_tf_blocks: int = 2,
        sdfm_num_spatial_blocks: int = 2,

        # SDFM 局部特征建模
        sdfm_ffn_multiplier: int = 2,
        sdfm_local_kernel_size: int = 3,

        # SDFM 方向候选与相位模板
        sdfm_azimuth_offsets_deg: Sequence[float] = (-15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0),
        sdfm_elevation_offsets_deg: Sequence[float] = (-15.0, 0.0, 15.0),
        sdfm_sound_speed: float = 343.0,

        # 精细增强器（FE）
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
        """初始化可配置的四麦 SDFM 前端与 SpatialNet 主干。

        音频输入与 STFT:
            stft_length: STFT 窗长和 FFT 点数。
            stft_shift: STFT 帧移，单位为采样点。
            n_channels: 输入麦克风数量，固定为 4。
            sample_rate: 波形采样率，单位为 Hz。
            mic_positions_m: 按输入通道排列的四个三维坐标，单位为米，默认使用 Array C。

        SDFM 分支宽度与深度:
            sdfm_branch_channels: SDFM 每个分支的输出通道数，两分支拼接后送入主干。
            sdfm_num_tf_blocks: 时频分支的残差块数，允许为 0。
            sdfm_num_spatial_blocks: 空间分支的残差块数，允许为 0。

        SDFM 局部特征建模:
            sdfm_ffn_multiplier: 前端残差块内通道前馈网络的隐藏维度倍率。
            sdfm_local_kernel_size: 时频分支深度卷积的正奇数核大小。

        SDFM 方向候选与相位模板:
            sdfm_azimuth_offsets_deg: 围绕查询方位角展开的候选偏移，单位为度。
            sdfm_elevation_offsets_deg: 围绕查询俯仰角展开的候选偏移，单位为度。
            sdfm_sound_speed: 构造理论麦间相位差时使用的声速，单位为米每秒。

        精细增强器（FE）:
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
            positions = torch.tensor(_ARRAY_C_GEOMETRY_MM, dtype=torch.float32) / 1000.0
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
        self.front_end = _SDFMFrontEnd(
            stft_length, sample_rate, positions,
            branch_channels=sdfm_branch_channels,
            num_tf_blocks=sdfm_num_tf_blocks,
            num_spatial_blocks=sdfm_num_spatial_blocks,
            ffn_multiplier=sdfm_ffn_multiplier,
            local_kernel_size=sdfm_local_kernel_size,
            azimuth_offsets_deg=sdfm_azimuth_offsets_deg,
            elevation_offsets_deg=sdfm_elevation_offsets_deg,
            sound_speed=sdfm_sound_speed,
        )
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


class SpatialNetSDFMComplexityProfiler:
    """按项目 ptflops 口径统计 SDFM 前端、SpatialNet 主干及整体复杂度。

    参数:
        model: 待统计的 SpatialNetSDFM 实例。
        n_samples: 输入波形的采样点数，默认对应 16 kHz 下的一秒。
        batch_size: 输入批量，MACs 随批量线性缩放，参数量保持唯一计数。

    统计边界:
        前端包含两路学习分支及空间投影，后端沿用标准 CORE 的网络层计数。
        空间投影按实际折叠后的四次张量收缩和方向线性映射统计；
        共享 LinearGroup 按实际前向调用次数补计，沿用 CORE 的无偏置乘加口径。
        不计 STFT/iSTFT、幅度归一化、IPD、对数幅度、几何及三角函数、
        复谱构造与幅度恢复，函数式逐元素加法沿用项目关闭计数的设置。
    """

    _model_type = SpatialNetSDFM
    _backbone_name = "spatial_net"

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

    def __init__(self, model: SpatialNetSDFM, n_samples: int = 16000, batch_size: int = 1):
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
        """在 CPU 副本上统计网络层，另按实际调用补计共享全频线性层。"""
        try:
            from ptflops import get_model_complexity_info
        except ImportError as error:
            raise ImportError("复杂度统计需要安装 ptflops") from error

        profiled = copy.deepcopy(module).cpu().float().eval()
        linear_group_macs = [0]
        handles = []

        def count_linear_group(layer, inputs, output):
            """按实际调用次数累计 LinearGroup 的全频线性乘加。"""
            del inputs
            linear_group_macs[0] += output.numel() * layer.in_features

        def create_input(input_res):
            """构造有限零输入，保持统计过程的可重复性。"""
            return torch.zeros(1, *input_res)

        try:
            for layer in profiled.modules():
                if isinstance(layer, LinearGroup):
                    handles.append(layer.register_forward_hook(count_linear_group))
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
            return int((macs + linear_group_macs[0]) * self.batch_size), params
        finally:
            for handle in handles:
                handle.remove()

    def profile(self) -> dict[str, int]:
        """分别统计时频分支、空间投影、空间残差分支和精增强主干。"""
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
        "seed": 16,  # 模型初始化及短波形自检的随机种子。
        "n_samples": 16000,  # 复杂度统计的输入采样点数。
        "batch_size": 1,  # 自检与 MACs 统计的批大小。
        "self_check_samples": 1027,  # 前向自检的短波形采样点数。
        "network_config": {},  # SpatialNetSDFM 的模型配置。
    }
    torch.manual_seed(args["seed"])
    torch.set_num_threads(1)
    model = SpatialNetSDFM(**args["network_config"]).cpu().eval()
    mixture = torch.randn(args["batch_size"], model.n_channels, args["self_check_samples"])
    directions = torch.zeros(args["batch_size"], 2)
    with torch.no_grad():
        output = model(mixture, directions)
    if output.shape != (args["batch_size"], args["self_check_samples"]) or not torch.isfinite(output).all():
        raise RuntimeError("SpatialNet SDFM 前向自检的输出形状或数值无效")
    print(f"SpatialNet SDFM 输出形状：{tuple(output.shape)}")
    SpatialNetSDFMComplexityProfiler(
        model, n_samples=args["n_samples"], batch_size=args["batch_size"],
    ).print_report()
