"""三维方向引导的 DSENet，含波形与频谱接口及 ptflops 复杂度统计。

参考 SoundCompass 对双角度循环位置编码基线的描述实现。分别编码连续的
方位角和仰角，再按此顺序拼接。每个角度默认编码为 40 维，不输入波束宽度。
"""

import copy
import io
import math
from contextlib import redirect_stdout
from typing import Any, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.init as init
from torch import Tensor
from torch.nn import MultiheadAttention, Parameter


class LayerNorm(nn.LayerNorm):
    """对隐藏特征进行层归一化，并适配特征维度的位置。"""

    def __init__(self, seq_last: bool, **kwargs) -> None:
        """初始化模块参数与子模块。"""
        super().__init__(**kwargs)
        self.seq_last = seq_last

    def forward(self, input: Tensor) -> Tensor:
        """执行模块的前向计算。"""
        if self.seq_last:
            input = input.transpose(-1, 1)
        o = super().forward(input)
        if self.seq_last:
            o = o.transpose(-1, 1)
        return o


class GroupNorm(nn.GroupNorm):
    """对隐藏特征进行组归一化，并适配特征维度的位置。"""

    def __init__(self, seq_last: bool, **kwargs) -> None:
        """初始化模块参数与子模块。"""
        super().__init__(**kwargs)
        self.seq_last = seq_last

    def forward(self, input: Tensor) -> Tensor:
        """执行模块的前向计算。"""
        if not self.seq_last:
            input = input.transpose(-1, 1)
        o = super().forward(input)
        if not self.seq_last:
            o = o.transpose(-1, 1)
        return o


def new_norm(
    norm_type: str,
    dim_hidden: int,
    seq_last: bool,
    group_size: int | None = None,
    num_groups: int | None = None,
) -> nn.Module:
    """创建当前网络实际使用的层归一化或组归一化模块。"""
    if norm_type.upper() == "LN":
        return LayerNorm(normalized_shape=dim_hidden, seq_last=seq_last)
    if norm_type.upper() == "GN":
        return GroupNorm(
            num_groups=num_groups, num_channels=dim_hidden, seq_last=seq_last
        )
    raise ValueError(f"独立模型的隐藏特征归一化仅支持 LN 和 GN，收到 {norm_type}")


class LinearGroup(nn.Module):
    """为各特征组提供独立的全频带线性映射。"""

    def __init__(
        self, in_features: int, out_features: int, num_groups: int, bias: bool = True
    ) -> None:
        """初始化模块参数与子模块。"""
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
        """初始化可学习的权重和偏置。"""
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            (fan_in, _) = init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            init.uniform_(self.bias, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        """执行模块的前向计算。"""
        x = torch.einsum("...gh,gkh->...gk", x, self.weight)
        if self.bias is not None:
            x = x + self.bias
        return x

    def extra_repr(self) -> str:
        """返回模块的配置说明。"""
        return f"{self.in_features}, {self.out_features}, num_groups={self.num_groups}, bias={self.bias is not None}"


class STFT(nn.Module):
    """封装多通道波形的短时傅里叶变换与逆变换。"""

    def __init__(
        self,
        n_fft: int,
        n_hop: int,
        win_len: int | None = None,
        win: str = "hann_window",
        persistent: bool = True,
    ) -> None:
        """初始化模块参数与子模块。"""
        super().__init__()
        (self.n_fft, self.n_hop, self.win_len) = (
            n_fft,
            n_hop,
            win_len if win_len is not None else n_fft,
        )
        self.repr = str((n_fft, n_hop, win, win_len))
        if not 0 < self.win_len <= n_fft or n_hop <= 0:
            raise ValueError("分析窗长度应位于 [1, n_fft]，帧移应为正整数")
        if win not in ["hann_window", "sqrt_hann_window"]:
            raise ValueError(f"不支持的分析窗：{win}")
        if win == "hann_window":
            window = torch.hann_window(self.win_len)
        else:
            window = torch.sqrt(torch.hann_window(self.win_len))
        self.register_buffer("window", window, persistent=persistent)

    @property
    def hop_len(self) -> int:
        """向训练任务暴露实际帧移，用于短时傅里叶变换预检。"""
        return self.n_hop

    def forward(
        self, x: Tensor, original_len: int | None = None, inverse: bool = False
    ) -> Any:
        """执行模块的前向计算。"""
        if not inverse:
            return self.stft(x)
        else:
            return self.istft(x, original_len=original_len)

    def stft(self, x: Tensor) -> tuple[Tensor, int]:
        """将波形转换为复数频谱，并返回原始采样点数。"""
        shape = list(x.shape)
        if not torch.is_floating_point(x):
            raise ValueError("输入波形必须是浮点张量")
        if x.dtype in (torch.float16, torch.bfloat16):
            x = x.float()
        if shape[-1] <= self.n_fft // 2:
            raise ValueError("波形长度必须大于 n_fft // 2，以满足反射填充要求")
        x = x.reshape(-1, shape[-1])
        window = self.window.to(device=x.device, dtype=x.dtype)
        with torch.autocast(device_type=x.device.type, enabled=False):
            X = torch.stft(
                x,
                n_fft=self.n_fft,
                hop_length=self.n_hop,
                win_length=self.win_len,
                window=window,
                return_complex=True,
            )
        (F, T) = X.shape[-2:]
        X = X.reshape(shape=shape[:-1] + [F, T])
        return (X, shape[-1])

    def istft(self, X: Tensor, original_len: int | None = None) -> Tensor:
        """将复数频谱还原为指定长度的波形。"""
        shape = list(X.shape)
        X = X.reshape(-1, *shape[-2:])
        window = self.window.to(device=X.device, dtype=X.real.dtype)
        with torch.autocast(device_type=X.device.type, enabled=False):
            xs = []
            for b in range(X.shape[0]):
                xb = torch.istft(
                    X[b],
                    n_fft=self.n_fft,
                    hop_length=self.n_hop,
                    win_length=self.win_len,
                    window=window,
                    length=original_len,
                )
                xs.append(xb)
            x = torch.stack(xs, dim=0)
        x = x.reshape(shape=shape[:-2] + [x.shape[-1]])
        return x

    def extra_repr(self) -> str:
        """返回模块的配置说明。"""
        return self.repr

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """保持分析窗由当前配置生成，不从检查点覆盖。"""
        return


def forgetting_normalization(XrMag: Tensor, sliding_window_len: int = 192) -> Tensor:
    """使用带遗忘因子的逐帧统计计算幅度归一化系数。"""
    alpha = (sliding_window_len - 1) / (sliding_window_len + 1)
    mu = 0
    mu_list = []
    (B, _, F, T) = XrMag.shape
    XrMM = XrMag.mean(dim=2, keepdim=True).detach().cpu()
    for t in range(T):
        if t < sliding_window_len:
            alpha_this = min((t - 1) / (t + 1), alpha)
        else:
            alpha_this = alpha
        mu = alpha_this * mu + (1 - alpha_this) * XrMM[..., t]
        mu_list.append(mu)
    XrMM = torch.stack(mu_list, dim=-1).to(XrMag.device)
    return XrMM


class Norm(nn.Module):
    """以参考通道幅度归一化复数频谱，并恢复输出幅度。"""

    def __init__(
        self,
        mode: Literal["utterance", "frequency", "forgetting", "none"] | None,
        online: bool = True,
    ) -> None:
        """初始化模块参数与子模块。"""
        super().__init__()
        self.mode = mode
        self.online = online
        assert mode != "forgetting" or online, "forgetting is one online normalization"

    def forward(self, X: Tensor, norm_paras: Any = None, inverse: bool = False) -> Any:
        """执行模块的前向计算。"""
        if not inverse:
            return self.norm(X, norm_paras=norm_paras)
        else:
            return self.inorm(X, norm_paras=norm_paras)

    def norm(
        self,
        X: Tensor,
        norm_paras: Any = None,
        ref_channel: int | None = None,
        eps: float = 1e-06,
    ) -> tuple[Tensor, Any]:
        """根据参考通道幅度归一化输入复数频谱。"""
        if self.mode == "none" or self.mode is None:
            Xr = X[:, [ref_channel], :, :].clone()
            return (X, (Xr, None))
        (B, C, F, T) = X.shape
        if norm_paras is None:
            Xr = X[:, [ref_channel], :, :].clone()
            if self.mode == "frequency":
                if self.online:
                    XrMM = torch.abs(Xr) + eps
                else:
                    XrMM = torch.abs(Xr).mean(dim=3, keepdim=True) + eps
            elif self.mode == "forgetting":
                XrMM = forgetting_normalization(XrMag=torch.abs(Xr)) + eps
            else:
                assert self.mode == "utterance", self.mode
                if self.online:
                    XrMM = torch.abs(Xr).mean(dim=(2,), keepdim=True) + eps
                else:
                    XrMM = torch.abs(Xr).mean(dim=(2, 3), keepdim=True) + eps
        else:
            (Xr, XrMM) = norm_paras
        X[:, :, :, :] /= XrMM
        return (X, (Xr, XrMM))

    def inorm(self, X: Tensor, norm_paras: Any) -> Tensor:
        """使用保存的幅度系数恢复输出复数频谱。"""
        (Xr, XrMM) = norm_paras
        return X if XrMM is None else X * XrMM

    def extra_repr(self) -> str:
        """返回模块的配置说明。"""
        return f"{self.mode}, online={self.online}"


class ClueEncoder(nn.Module):
    """将周期性方向编码映射为网络的条件特征。"""

    def __init__(self, input_dim: int, output_dim: int) -> None:
        """初始化模块参数与子模块。"""
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.LN = nn.LayerNorm(output_dim)
        self.PReLU = nn.PReLU()

    def forward(self, pe: Tensor) -> Tensor:
        """执行模块的前向计算。"""
        (B, T, D) = pe.size()
        pe = pe.view(-1, D)
        pe = self.linear(pe)
        pe = self.LN(pe)
        pe = self.PReLU(pe)
        pe = pe.view(B, T, -1)
        pe = pe.unsqueeze(-1)
        pe = pe.permute(0, 3, 1, 2)
        return pe


class SpatialNetLayer(nn.Module):
    """通过跨频带映射和窄带时间建模处理时频特征。"""

    def __init__(
        self,
        dim_hidden: int,
        dim_ffn: int,
        dim_squeeze: int,
        num_freqs: int,
        num_heads: int,
        dropout: tuple[float, float, float] = (0, 0, 0),
        kernel_size: tuple[int, int] = (5, 3),
        conv_groups: tuple[int, int] = (8, 8),
        norms: Sequence[str] = ("LN", "LN", "GN", "LN", "LN", "LN"),
        padding: str = "zeros",
        full: nn.Module | None = None,
    ) -> None:
        """初始化模块参数与子模块。"""
        super().__init__()
        f_conv_groups = conv_groups[0]
        t_conv_groups = conv_groups[1]
        f_kernel_size = kernel_size[0]
        t_kernel_size = kernel_size[1]
        # 跨频带模块先进行频率卷积，再执行压缩后的全频带映射。
        self.fconv1 = nn.ModuleList(
            [
                new_norm(norms[3], dim_hidden, seq_last=True, num_groups=f_conv_groups),
                nn.Conv1d(
                    dim_hidden,
                    dim_hidden,
                    kernel_size=f_kernel_size,
                    groups=f_conv_groups,
                    padding="same",
                    padding_mode=padding,
                ),
                nn.PReLU(dim_hidden),
            ]
        )
        self.norm_full = new_norm(
            norms[5],
            dim_hidden,
            seq_last=False,
            group_size=None,
            num_groups=f_conv_groups,
        )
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
        self.fconv2 = nn.ModuleList(
            [
                new_norm(norms[4], dim_hidden, seq_last=True, num_groups=f_conv_groups),
                nn.Conv1d(
                    dim_hidden,
                    dim_hidden,
                    kernel_size=f_kernel_size,
                    groups=f_conv_groups,
                    padding="same",
                    padding_mode=padding,
                ),
                nn.PReLU(dim_hidden),
            ]
        )
        # 窄带模块在各频点内部进行时间自注意力与卷积前馈计算。
        self.norm_mhsa = new_norm(
            norms[0],
            dim_hidden,
            seq_last=False,
            group_size=None,
            num_groups=t_conv_groups,
        )
        self.mhsa = MultiheadAttention(
            embed_dim=dim_hidden, num_heads=num_heads, batch_first=True
        )
        self.dropout_mhsa = nn.Dropout(dropout[0])
        self.tconvffn = nn.ModuleList(
            [
                new_norm(norms[1], dim_hidden, seq_last=True, num_groups=t_conv_groups),
                nn.Conv1d(dim_hidden, dim_ffn, kernel_size=1),
                nn.SiLU(),
                nn.Conv1d(
                    dim_ffn,
                    dim_ffn,
                    kernel_size=t_kernel_size,
                    padding="same",
                    groups=t_conv_groups,
                ),
                nn.SiLU(),
                nn.Conv1d(
                    dim_ffn,
                    dim_ffn,
                    kernel_size=t_kernel_size,
                    padding="same",
                    groups=t_conv_groups,
                ),
                new_norm(norms[2], dim_ffn, seq_last=True, num_groups=t_conv_groups),
                nn.SiLU(),
                nn.Conv1d(
                    dim_ffn,
                    dim_ffn,
                    kernel_size=t_kernel_size,
                    padding="same",
                    groups=t_conv_groups,
                ),
                nn.SiLU(),
                nn.Conv1d(dim_ffn, dim_hidden, kernel_size=1),
            ]
        )
        self.dropout_tconvffn = nn.Dropout(dropout[1])

    def forward(
        self, x: Tensor, att_mask: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None]:
        """执行模块的前向计算。"""
        x = x + self._fconv(self.fconv1, x)
        x = x + self._full(x)
        x = x + self._fconv(self.fconv2, x)
        (x_, attn) = self._tsa(x, att_mask)
        x = x + x_
        x = x + self._tconvffn(x)
        return (x, attn)

    def _tsa(self, x: Tensor, attn_mask: Tensor | None) -> tuple[Tensor, Tensor | None]:
        """在各频点内部沿时间维执行多头自注意力。"""
        (B, F, T, H) = x.shape
        x = self.norm_mhsa(x)
        x = x.reshape(B * F, T, H)
        need_weights = getattr(self, "need_weights", False)
        # 使用 Module 调用，使复杂度统计的 forward hook 能覆盖注意力。
        (x, attn) = self.mhsa(
            x,
            x,
            x,
            need_weights=need_weights,
            average_attn_weights=False,
            attn_mask=attn_mask,
        )
        x = x.reshape(B, F, T, H)
        return (self.dropout_mhsa(x), attn)

    def _tconvffn(self, x: Tensor) -> Tensor:
        """沿时间维执行卷积前馈网络。"""
        (B, F, T, H0) = x.shape
        x = x.transpose(-1, -2)
        x = x.reshape(B * F, H0, T)
        for m in self.tconvffn:
            x = m(x)
        x = x.reshape(B, F, H0, T)
        x = x.transpose(-1, -2)
        return self.dropout_tconvffn(x)

    def _fconv(self, ml: nn.ModuleList, x: Tensor) -> Tensor:
        """沿频率维执行分组卷积与归一化。"""
        (B, F, T, H) = x.shape
        x = x.permute(0, 2, 3, 1)
        x = x.reshape(B * T, H, F)
        for m in ml:
            x = m(x)
        x = x.reshape(B, T, H, F)
        x = x.permute(0, 3, 1, 2)
        return x

    def _full(self, x: Tensor) -> Tensor:
        """在压缩特征组内执行全频带线性映射。"""
        (B, F, T, H) = x.shape
        x = self.norm_full(x)
        x = x.permute(0, 2, 3, 1)
        x = x.reshape(B * T, H, F)
        x = self.squeeze(x)
        if self.dropout_full:
            x = x.reshape(B, T, -1, F)
            x = x.transpose(1, 3)
            x = self.dropout_full(x)
            x = x.transpose(1, 3)
            x = x.reshape(B * T, -1, F)
        x = self.full(x)
        x = self.unsqueeze(x)
        x = x.reshape(B, T, H, F)
        x = x.permute(0, 3, 1, 2)
        return x

    def extra_repr(self) -> str:
        """返回模块的配置说明。"""
        return f"full_share={self.full_share}"


def cyclic_encoding_3d(doa_deg: Tensor, D: int = 40, alpha: float = 20) -> Tensor:
    """将 [B,2] 度数编码为 [B,2D]，每个角度沿用原 DSENet 公式。"""
    if doa_deg.ndim != 2 or doa_deg.shape[-1] != 2:
        raise ValueError("三维方向应为 [B,2] 的 [方位角, 仰角]")
    if D <= 0 or D % 2:
        raise ValueError("每个角度的编码维度必须是正偶数")
    if not torch.isfinite(doa_deg).all():
        raise ValueError("方向角必须是有限数值")
    angles = torch.deg2rad(doa_deg.float())
    scale = alpha * 10000.0 ** (
        -torch.arange(0, D, 2, device=angles.device, dtype=torch.float32) / D
    )
    sin_part = torch.sin(angles.sin()[..., None] * scale)
    cos_part = torch.sin(angles.cos()[..., None] * scale)
    per_angle = torch.stack((sin_part, cos_part), dim=-1).flatten(-2)
    return per_angle.flatten(1)


class DSENet(nn.Module):
    """根据三维方向从多麦克风混合语音中提取目标语音。

    前向参数:
        x: [B, C, N] 的波形，或 [B, F, T, 2C] 的实虚部交错频谱。
        DOA: [B, 2] 的 [方位角, 仰角]，单位为度，仰角以水平面为零。
            单样本也可传入 [2]。
        return_attn_score: 同时返回各 SpatialNet 层的注意力权重。
        istft: 波形输入时进行逆变换。设为 False 时返回反归一化的实虚部。
        stft, norm, ref_channel: 可选的波形变换、归一化及参考麦克风覆盖项。

    模型配置:
        dim_input, dim_output: 输入和输出的频谱特征数，分别为 2C 和 2S。
        n_channels: 可选的输入麦克风通道数，需与 dim_input 一致。
        d_embedding, d_alpha: 单个角度的编码维度和编码尺度。
        num_freqs, n_fft, n_hop, win_len: 频点数、FFT 点数、帧移和窗长。

    波形输出为 [B, S, N]，频谱输入对应的输出为 [B, F, T, 2S]。
    波形输入且 istft=False 时，输出为 [B, S, F, T, 2]。
    """

    def __init__(
        self,
        dim_input: int = 12,
        dim_output: int = 2,
        dim_squeeze: int = 4,
        num_layers: int = 6,
        num_freqs: int = 257,
        encoder_kernel_size: int = 5,
        dim_hidden: int = 128,
        dim_ffn: int = 256,
        num_heads: int = 4,
        dropout: tuple[float, float, float] = (0, 0, 0),
        kernel_size: tuple[int, int] = (5, 3),
        conv_groups: tuple[int, int] = (8, 8),
        norms: Sequence[str] = ("LN", "LN", "GN", "LN", "LN", "LN"),
        padding: str = "zeros",
        full_share: int = 0,
        d_embedding: int = 40,
        d_alpha: int = 20,
        n_fft: int | None = None,
        n_hop: int | None = None,
        win_len: int | None = None,
        win: str = "hann_window",
        norm_mode: str | None = "frequency",
        norm_online: bool = True,
        ref_channel: int = 0,
        *,
        n_channels: int | None = None,
    ) -> None:
        """组装方向线索编码器、SpatialNet 主干及波形处理模块。"""
        super().__init__()
        if dim_input <= 0 or dim_input % 2 or dim_output <= 0 or dim_output % 2:
            raise ValueError("输入与输出特征数必须是正偶数")
        if n_channels is not None and (type(n_channels) is not int or n_channels != dim_input // 2):
            raise ValueError("n_channels 必须为与 dim_input // 2 一致的正整数")
        if num_layers <= 0 or num_freqs <= 1:
            raise ValueError("层数必须为正数，频点数必须大于 1")
        if d_embedding <= 0 or d_embedding % 2:
            raise ValueError("每个角度的编码维度必须是正偶数")
        if not 0 <= ref_channel < dim_input // 2:
            raise ValueError("参考麦克风编号超出输入通道范围")
        n_fft = 2 * (num_freqs - 1) if n_fft is None else n_fft
        if n_fft // 2 + 1 != num_freqs:
            raise ValueError("num_freqs 必须等于 n_fft // 2 + 1")

        self.dim_input = dim_input
        self.dim_output = dim_output
        self.n_channels = dim_input // 2
        self.num_freqs = num_freqs
        self.ref_channel = ref_channel
        self.d_embedding = d_embedding
        self.d_alpha = d_alpha
        self.encoder = nn.Conv1d(
            dim_input,
            dim_hidden,
            kernel_size=encoder_kernel_size,
            stride=1,
            padding="same",
        )
        full = None
        layers = []
        for layer_idx in range(num_layers):
            clue_layer = ClueEncoder(2 * d_embedding, dim_hidden)
            layer = SpatialNetLayer(
                dim_hidden=dim_hidden,
                dim_ffn=dim_ffn,
                dim_squeeze=dim_squeeze,
                num_freqs=num_freqs,
                num_heads=num_heads,
                dropout=dropout,
                kernel_size=kernel_size,
                conv_groups=conv_groups,
                norms=norms,
                padding=padding,
                full=full if layer_idx > full_share else None,
            )
            full = layer.full
            layers.extend((clue_layer, layer))
        self.layers = nn.ModuleList(layers)
        self.decoder = nn.Linear(dim_hidden, dim_output)
        self.stft = STFT(
            n_fft,
            n_fft // 2 if n_hop is None else n_hop,
            win_len=win_len,
            win=win,
            persistent=False,
        )
        self.norm = Norm(mode=norm_mode, online=norm_online)

    def forward(
        self,
        x: Tensor,
        DOA: Tensor,
        *,
        return_attn_score: bool = False,
        istft: bool = True,
        stft: STFT | None = None,
        norm: Norm | None = None,
        ref_channel: int | None = None,
    ) -> Tensor | tuple[Tensor, list[Tensor]]:
        """调用 model(noisy, target_dir)，自动识别波形或频谱输入。"""
        if x.ndim == 3:
            return self.forward_waveform(
                x,
                DOA,
                return_attn_score=return_attn_score,
                istft=istft,
                stft=stft,
                norm=norm,
                ref_channel=ref_channel,
            )
        if x.ndim == 4:
            return self.forward_spectrum(x, DOA, return_attn_score=return_attn_score)
        raise ValueError("输入应为 [B,C,N] 波形或 [B,F,T,2C] 实数频谱")

    def _prepare_direction(
        self, DOA: Tensor, batch_size: int, device: torch.device
    ) -> Tensor:
        """将方向转换为模型设备上的 [B, 2] 张量，并校验角度数值。"""
        direction = torch.as_tensor(DOA, device=device, dtype=torch.float32)
        if batch_size == 1 and direction.shape == (2,):
            direction = direction.unsqueeze(0)
        if direction.shape != (batch_size, 2):
            raise ValueError(
                f"DOA 应为 [B,2] 的 [方位角, 仰角]，收到 {tuple(direction.shape)}"
            )
        if not torch.isfinite(direction).all():
            raise ValueError("方向角必须是有限数值")
        return direction

    def forward_spectrum(
        self,
        x: Tensor,
        DOA: Tensor,
        *,
        return_attn_score: bool = False,
    ) -> Tensor | tuple[Tensor, list[Tensor]]:
        """编码两个角度，并在每个 SpatialNetLayer 前调制隐藏特征。"""
        if x.ndim != 4 or x.shape[1] != self.num_freqs or x.shape[-1] != self.dim_input:
            raise ValueError("频谱输入的频点数或实数特征数与模型配置不一致")
        B, F, T, H0 = x.shape
        direction = self._prepare_direction(DOA, B, x.device)
        pe = cyclic_encoding_3d(direction, self.d_embedding, self.d_alpha)
        pe = pe[:, None, :].expand(-1, T, -1).contiguous()
        x = self.encoder(x.reshape(B * F, T, H0).permute(0, 2, 1))
        x = x.permute(0, 2, 1).reshape(B, F, T, -1)
        attns = []
        for clue_encoder, layer in zip(self.layers[::2], self.layers[1::2]):
            layer.need_weights = return_attn_score
            x = x * clue_encoder(pe)
            x, attn = layer(x)
            if return_attn_score:
                attns.append(attn)
        out = self.decoder(x).contiguous()
        return (out, attns) if return_attn_score else out

    def forward_waveform(
        self,
        x: Tensor,
        DOA: Tensor,
        *,
        return_attn_score: bool = False,
        istft: bool = True,
        stft: STFT | None = None,
        norm: Norm | None = None,
        ref_channel: int | None = None,
    ) -> Tensor | tuple[Tensor, list[Tensor]]:
        """保留原 DSENet 的 STFT、归一化、反归一化和 iSTFT 流程。"""
        if x.ndim != 3 or x.shape[1] * 2 != self.dim_input:
            raise ValueError("波形应为 [B,C,N]，且 dim_input 应等于 2C")
        direction = self._prepare_direction(DOA, x.shape[0], x.device)
        stft = self.stft if stft is None else stft
        norm = self.norm if norm is None else norm
        ref_channel = self.ref_channel if ref_channel is None else ref_channel
        if not 0 <= ref_channel < x.shape[1]:
            raise ValueError("参考麦克风编号超出输入通道范围")
        if stft.n_fft // 2 + 1 != self.num_freqs:
            raise ValueError("STFT 频点数与网络的 num_freqs 不一致")
        X, original_len = stft.stft(x)
        B, C, F, T = X.shape
        X, norm_paras = norm.norm(X, ref_channel=ref_channel)
        features = torch.view_as_real(X.permute(0, 2, 3, 1)).reshape(B, F, T, 2 * C)
        out = self.forward_spectrum(
            features, direction, return_attn_score=return_attn_score
        )
        if return_attn_score:
            out, attns = out
        out = torch.view_as_complex(out.float().reshape(B, F, T, -1, 2))
        out = norm.inorm(out.permute(0, 3, 1, 2), norm_paras)
        waveform = stft.istft(out, original_len) if istft else torch.view_as_real(out)
        return (waveform, attns) if return_attn_score else waveform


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
            return " | ".join(
                [
                    label.ljust(widths[0]),
                    *(value.rjust(width) for value, width in zip(values, widths[1:])),
                ]
            )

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
            formatted.append(
                (
                    label,
                    cls._format_count(macs, 1e9),
                    cls._format_count(params, 1e6),
                    cls._format_share(macs, total_macs),
                    cls._format_share(params, total_params),
                )
            )
        columns = (
            ("Module", 24),
            *cls._COUNT_COLUMNS,
            ("MACs (%)", 10),
            ("Params (%)", 10),
        )
        cls._print_table(title, columns, formatted)


class DSENetComplexityProfiler:
    """以 ptflops 统计频谱网络的推理 MACs 和唯一可训练参数量。

    默认统计 16 kHz 下 1 秒的输入，包含输入编码器、方向编码器、SpatialNet
    层及频谱解码器。STFT/iSTFT、频谱归一化、方向编码的三角函数和功能式
    逐元素运算不计入。共享全频带映射按每次调用统计，参数只计一次。
    """

    _COMPONENTS = (
        ("Input Encoder", "encoder"),
        ("Direction Clue Encoders", "clue"),
        ("SpatialNet Layers", "spatialnet"),
        ("Spectrum Decoder", "decoder"),
    )

    def __init__(
        self, model: DSENet, n_samples: int = 16000, batch_size: int = 1
    ) -> None:
        """设置统计模型、波形采样点数和批大小。"""
        if n_samples <= 0 or batch_size <= 0:
            raise ValueError("n_samples 和 batch_size 必须为正数")

        self.model = model
        self.n_samples = n_samples
        self.batch_size = batch_size
        self.n_freq = model.num_freqs
        # 中心填充在两端各补 n_fft // 2，奇数 FFT 也须使用实际帧数。
        n_fft = model.stft.n_fft
        n_hop = model.stft.n_hop
        self.n_times = 1 + (n_samples + 2 * (n_fft // 2) - n_fft) // n_hop

    @staticmethod
    def _trainable_params(module: nn.Module) -> int:
        """返回模块中去重后的可训练参数量。"""
        return sum(
            parameter.numel()
            for parameter in module.parameters()
            if parameter.requires_grad
        )

    @staticmethod
    def _profile_module(module: nn.Module, input_res: tuple[int, ...]) -> int:
        """使用 ptflops 统计单个模块在 batch 为 1 时的 MACs。"""
        try:
            from ptflops import get_model_complexity_info
            from ptflops.pytorch_ops import MODULES_MAPPING
        except ImportError as error:
            raise ImportError("复杂度统计需要安装 ptflops") from error

        linear_group_macs = 0

        def count_linear_group(
            module: LinearGroup, _inputs: tuple[Tensor, ...], output: Tensor
        ) -> None:
            """累加每次全频带 einsum 的计算量。"""
            nonlocal linear_group_macs
            # 在模块汇总之外计数，避免共享层经不同父层重复汇总。
            linear_group_macs += output.numel() * module.in_features

        diagnostics = io.StringIO()
        with torch.no_grad(), redirect_stdout(diagnostics):
            macs, _ = get_model_complexity_info(
                module,
                input_res,
                backend="pytorch",
                custom_modules_hooks={
                    LinearGroup: count_linear_group,
                    LayerNorm: MODULES_MAPPING[nn.LayerNorm],
                    GroupNorm: MODULES_MAPPING[nn.GroupNorm],
                },
                as_strings=False,
                print_per_layer_stat=False,
                verbose=False,
                ost=diagnostics,
                backend_specific_config={"count_functional": False},
            )
        if macs is None:
            detail = diagnostics.getvalue().strip()
            raise RuntimeError(
                f"DSENet 的 {type(module).__name__} 模块复杂度统计失败：{detail}"
            )
        return int(macs) + linear_group_macs

    def profile(self) -> dict[str, int]:
        """分别统计四个模块，并返回分项和总计。"""
        model = copy.deepcopy(self.model).cpu().float().eval()
        clue_encoders = model.layers[::2]
        spatial_layers = model.layers[1::2]
        spectrum_shape = (self.n_freq, self.n_times, model.encoder.out_channels)

        # 输入卷积独立处理各频点，方向编码器每帧只处理一份线索。
        encoder_macs = self.n_freq * self._profile_module(
            model.encoder, (model.dim_input, self.n_times)
        )
        clue_macs = sum(
            self._profile_module(clue, (self.n_times, clue.linear.in_features))
            for clue in clue_encoders
        )
        spatialnet_macs = 0
        for layer in spatial_layers:
            layer.need_weights = False
            spatialnet_macs += self._profile_module(layer, spectrum_shape)
        decoder_macs = self._profile_module(model.decoder, spectrum_shape)

        stats = {
            "encoder_macs": encoder_macs * self.batch_size,
            "encoder_params": self._trainable_params(model.encoder),
            "clue_macs": clue_macs * self.batch_size,
            "clue_params": self._trainable_params(clue_encoders),
            "spatialnet_macs": spatialnet_macs * self.batch_size,
            "spatialnet_params": self._trainable_params(spatial_layers),
            "decoder_macs": decoder_macs * self.batch_size,
            "decoder_params": self._trainable_params(model.decoder),
        }
        stats["total_macs"] = sum(stats[f"{key}_macs"] for _, key in self._COMPONENTS)
        stats["total_params"] = sum(
            stats[f"{key}_params"] for _, key in self._COMPONENTS
        )
        return stats

    def print_report(self) -> dict[str, int]:
        """打印各模块的统计与占比，并返回原始计数。"""
        stats = self.profile()
        _ComplexityReport.print_breakdown(
            "DSENet-3D Complexity",
            stats,
            (*self._COMPONENTS, ("Total", "total")),
            total_key="total",
        )
        return stats


if __name__ == "__main__":
    args = {
        "n_samples": 16000,  # 统计输入的采样点数，16 kHz 下对应 1 秒。
        "batch_size": 1,  # 统计输入批大小。
    }
    torch.set_num_threads(min(8, torch.get_num_threads()))
    DSENetComplexityProfiler(DSENet(), **args).print_report()
