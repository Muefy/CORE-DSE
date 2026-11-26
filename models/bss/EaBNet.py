"""实现多麦克风多说话人盲分离的 EaBNet，并统计整体网络复杂度。

嵌入模块与波束形成参考官方 EaBNet 实现
基于本项目既有 EaBNet 主干，按以下固定上游版本核对：
https://github.com/Andong-Li-speech/EaBNet/blob/719f764bbc5128df8cf5eaf59d91e7a2a577939d/EaBNet.py
采用 U²-Net、S-TCN 与复系数跨麦求和，每个输出源使用独立的一组滤波系数。
脚本内置幅度压缩与恢复，默认在平方根幅度压缩域执行滤波，并在波形重建前还原复谱幅度。
复杂度仅统计网络本体，不含 STFT、iSTFT 和末端复数波束形成的信号恢复。
"""

import sys
from pathlib import Path

import torch
from torch import nn

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from utils.complexity.bss_complexity import BSSComplexityProfiler


def compress_eabnet_spectrum(spectrum: torch.Tensor) -> torch.Tensor:
    """对每个复数系数的幅度开平方，保持相位和零值。"""
    magnitude = spectrum.abs()
    divisor = torch.where(magnitude > 0, magnitude, torch.ones_like(magnitude)).sqrt()
    return spectrum / divisor


def restore_eabnet_spectrum(spectrum: torch.Tensor) -> torch.Tensor:
    """对估计复谱的幅度平方，恢复 iSTFT 所用的未压缩尺度。"""
    return spectrum * spectrum.abs()


class U2NetEncoder(nn.Module):
    """使用嵌套 U-Net 模块提取多尺度时频嵌入。"""

    def __init__(self, in_channels: int, base_channels: int = 64):
        """初始化五级频率降采样的 U²-Net 编码器。"""
        super().__init__()
        k_beg, k1, k2, c_end = (2, 5), (2, 3), (1, 3), 64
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
            nn.InstanceNorm2d(c_end, affine=True),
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
        """初始化使用拼接跳跃连接的 U²-Net 解码器。"""
        super().__init__()
        k1, k2, c_beg, k_end = (2, 3), (1, 3), 64, (2, 5)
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
            nn.InstanceNorm2d(embed_dim, affine=True),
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
        """组装外层门控卷积和内层残差 U-Net。"""
        super().__init__()
        in_conv = (
            GateConvTranspose2d(in_channels, out_channels, outer_kernel, (1, 2))
            if is_deconv
            else GateConv2d(in_channels, out_channels, outer_kernel, (1, 2))
        )
        self.in_conv = nn.Sequential(
            in_conv,
            nn.InstanceNorm2d(out_channels, affine=True),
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
        """组装频率降采样卷积和实例归一化。"""
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size, (1, 2)),
            nn.InstanceNorm2d(channels, affine=True),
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
        """组装频率上采样卷积和实例归一化。"""
        super().__init__()
        in_channels = 2 * channels if use_concat else channels
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(in_channels, channels, kernel_size, (1, 2)),
            nn.InstanceNorm2d(channels, affine=True),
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
        """初始化具有左侧填充的门控卷积。"""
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
        """初始化具有右侧裁剪的门控转置卷积。"""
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
        """按倍增的膨胀率组装时序卷积。"""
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
        """初始化两个因果卷积分支及残差投影。"""
        super().__init__()
        padding = ((kernel_size - 1) * dilation, 0)
        self.in_conv = nn.Conv1d(d_feat, channels, 1, bias=False)
        self.left_conv = nn.Sequential(
            nn.PReLU(channels),
            nn.InstanceNorm1d(channels, affine=True),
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
            nn.InstanceNorm1d(channels, affine=True),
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
            nn.InstanceNorm1d(channels, affine=True),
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
        """初始化两层共享子带 LSTM 和复权重投影。"""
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


class EaBNetSeparator(nn.Module):
    """使用多路神经波束形成从多通道混合波形估计说话人波形。

    参数:
        stft_length: STFT 窗长和 FFT 点数，默认 512。
        stft_shift: STFT 帧移，单位为采样点，默认 256。
        sample_rate: 输入音频的采样率，默认 16000 Hz。
        n_channels: 混合音频的麦克风通道数，默认 6。
        max_sources: 分离头支持的最大目标数，默认 5。
        bf_type: 波束形成头，"lstm" 为 R-BF，"cnn" 为 C-BF。
        use_magnitude_compression: 是否使用原版的平方根幅度压缩，默认开启。

    输入:
        mixture: [B, M, T] 实值混合波形。
        target_count: 本批已知的目标说话人数，取值为 1 至 max_sources。

    输出:
        [B, target_count, T] 分离波形。
    """

    def __init__(
        self,
        stft_length: int = 512,
        stft_shift: int = 256,
        sample_rate: int = 16000,
        n_channels: int = 6,
        max_sources: int = 5,
        bf_type: str = "lstm",
        use_magnitude_compression: bool = True,
    ):
        """初始化 U²-Net、时序嵌入和固定容量的多源滤波头。"""
        super().__init__()
        for name, value, minimum in (
            ("stft_length", stft_length, 1),
            ("stft_shift", stft_shift, 1),
            ("sample_rate", sample_rate, 1),
            ("n_channels", n_channels, 2),
            ("max_sources", max_sources, 1),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} 必须为不小于 {minimum} 的整数")
        if max_sources > 5:
            raise ValueError("max_sources 必须在 1 至 5 之间")
        if stft_shift > stft_length:
            raise ValueError("stft_shift 不能大于 stft_length")
        if bf_type not in ("lstm", "cnn"):
            raise ValueError("bf_type 必须是 'lstm' 或 'cnn'")
        if not isinstance(use_magnitude_compression, bool):
            raise TypeError("use_magnitude_compression 必须为布尔值")

        self.stft_length = stft_length
        self.stft_shift = stft_shift
        self.sample_rate = sample_rate
        self.n_channels = n_channels
        self.max_sources = max_sources
        self.bf_type = bf_type
        self.use_magnitude_compression = use_magnitude_compression
        self.register_buffer("window", torch.sqrt(torch.hann_window(stft_length)))

        base_channels = 64
        embed_dim = 64
        num_filters = max_sources * n_channels
        self.num_freqs = stft_length // 2 + 1
        d_feat = base_channels * self._infer_bottleneck_freqs(self.num_freqs)
        self.encoder = U2NetEncoder(2 * n_channels, base_channels)
        self.decoder = U2NetDecoder(embed_dim, base_channels)
        self.stcns = nn.ModuleList(
            SqueezedTCNGroup(5, 64, d_feat, 6) for _ in range(3)
        )
        self.bf_map = (
            LSTMBF(embed_dim, num_filters, hidden_size=64)
            if bf_type == "lstm"
            else nn.Conv2d(embed_dim, 2 * num_filters, kernel_size=1)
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

    def _predict_filters(self, embedding: torch.Tensor) -> torch.Tensor:
        """返回 [B, T, F, max_sources, M, 2] 的复数滤波系数。"""
        batch, _, frames, frequencies = embedding.shape
        weights = self.bf_map(embedding)
        if self.bf_type == "cnn":
            weights = weights.permute(0, 2, 3, 1)
        return weights.reshape(batch, frames, frequencies, self.max_sources, self.n_channels, 2)

    def _separate_spectrum(self, spectrum: torch.Tensor, target_count: int) -> torch.Tensor:
        """保留官方的实虚通道布局，沿麦克风维度执行滤波求和。"""
        batch, _, _, frames = spectrum.shape
        if frames < 2:
            raise ValueError("EaBNet 的时序实例归一化至少需要两个 STFT 帧")
        mixture_tf = spectrum.permute(0, 3, 2, 1)
        feature = torch.cat((mixture_tf.real, mixture_tf.imag), dim=-1)
        encoded, skips = self.encoder(feature.permute(0, 3, 1, 2))
        channels = encoded.shape[1]
        sequence = encoded.transpose(-2, -1).contiguous().view(batch, -1, frames)
        accumulated = torch.zeros_like(sequence)
        for group in self.stcns:
            sequence = group(sequence)
            accumulated = accumulated + sequence
        bottleneck = accumulated.view(batch, channels, -1, frames).transpose(-2, -1).contiguous()
        embedding = self.decoder(bottleneck, skips)
        weights = self._predict_filters(embedding)[..., :target_count, :, :]
        weight_real, weight_imag = weights.unbind(dim=-1)
        mixture_real = mixture_tf.real.unsqueeze(-2)
        mixture_imag = mixture_tf.imag.unsqueeze(-2)
        estimated_real = (weight_real * mixture_real - weight_imag * mixture_imag).sum(dim=-1)
        estimated_imag = (weight_real * mixture_imag + weight_imag * mixture_real).sum(dim=-1)
        return torch.complex(estimated_real, estimated_imag).permute(0, 3, 2, 1).contiguous()

    def _get_stft(self, mixture: torch.Tensor) -> torch.Tensor:
        """将 [B,C,T] 混合波形转换为 [B,C,F,frames] 单边复频谱。"""
        batch, channels, samples = mixture.shape
        spectrum = torch.stft(
            mixture.reshape(batch * channels, samples),
            self.stft_length,
            self.stft_shift,
            window=self.window,
            center=True,
            onesided=True,
            return_complex=True,
        )
        return spectrum.reshape(batch, channels, *spectrum.shape[-2:])

    def _get_istft(self, spectrum: torch.Tensor, original_length: int) -> torch.Tensor:
        """将 [B,S,F,frames] 复频谱还原为指定长度的 [B,S,T] 波形。"""
        batch, sources, frequencies, frames = spectrum.shape
        waveform = torch.istft(
            spectrum.reshape(batch * sources, frequencies, frames),
            self.stft_length,
            self.stft_shift,
            window=self.window,
            center=True,
            onesided=True,
            return_complex=False,
            length=original_length,
        )
        return waveform.reshape(batch, sources, original_length)

    def forward(self, mixture: torch.Tensor, *, target_count: int) -> torch.Tensor:
        """对混合波形执行 STFT、幅度压缩、复数波束形成与逐源重建。"""
        if (
            isinstance(target_count, bool)
            or not isinstance(target_count, int)
            or not 1 <= target_count <= self.max_sources
        ):
            raise ValueError(f"target_count 必须为 [1, {self.max_sources}] 内的整数")
        if not isinstance(mixture, torch.Tensor) or mixture.ndim != 3 or mixture.shape[1] != self.n_channels:
            raise ValueError(f"mixture 必须为 [B, {self.n_channels}, T]")
        if not mixture.is_floating_point() or mixture.shape[0] == 0:
            raise ValueError("mixture 必须是非空批次的实值浮点张量")
        samples = mixture.shape[-1]
        if samples <= self.stft_length // 2:
            raise ValueError("混合波形长度必须大于 STFT 反射填充长度")
        spectrum = self._get_stft(mixture)
        if self.use_magnitude_compression:
            spectrum = compress_eabnet_spectrum(spectrum)
        estimated = self._separate_spectrum(spectrum, target_count)
        if self.use_magnitude_compression:
            estimated = restore_eabnet_spectrum(estimated)
        return self._get_istft(estimated, samples)


class EaBNetComplexityProfiler(BSSComplexityProfiler):
    """统计 EaBNet 整体网络复杂度，LSTM 使用内建计数且不计末端复数信号恢复。"""


if __name__ == "__main__":
    args = {
        "model": {
            "stft_length": 512,  # FFT 点数和窗长。
            "stft_shift": 256,  # 相邻时频帧的采样点间隔。
            "sample_rate": 16000,  # 输入波形采样率。
            "n_channels": 6,  # 麦克风通道数。
            "max_sources": 5,  # 分离头支持的最大说话人数。
            "bf_type": "lstm",  # "lstm" 使用 R-BF，"cnn" 使用 C-BF。
            "use_magnitude_compression": True,  # 是否在平方根幅度压缩域滤波。
        },
        "target_count": 2,  # 本次自检的已知说话人数。
        "self_check_samples": 1027,  # 自检输入的采样点数，用于验证原长恢复。
        "n_samples": 16000,  # 复杂度统计的输入采样点数，默认对应 1 秒语音。
        "batch_size": 1,  # 自检与复杂度统计的批大小，MACs 按该值线性缩放。
    }
    torch.set_num_threads(1)
    torch.manual_seed(16)
    model = EaBNetSeparator(**args["model"]).eval()
    mixture = torch.randn(args["batch_size"], model.n_channels, args["self_check_samples"])
    with torch.inference_mode():
        separated = model(mixture, target_count=args["target_count"])
    expected_shape = (args["batch_size"], args["target_count"], args["self_check_samples"])
    if separated.shape != expected_shape or not torch.isfinite(separated).all():
        raise RuntimeError("EaBNet 自检的输出形状或数值无效")
    print(f"EaBNet 分离输出形状 {tuple(separated.shape)}")
    EaBNetComplexityProfiler(
        model, n_samples=args["n_samples"], batch_size=args["batch_size"],
        target_count=args["target_count"],
    ).print_report()
