"""IPDNet2 多声源定位模型，支持直达声相位差和七阶球谐两类输出，含分模块复杂度统计。

沿用 Joint_Task 的主干和输出头。先融合局部与全带频率特征，再对各频带
独立执行因果时序建模。模型直接接收多通道波形，通道维位于最后一维。

Backbone adapted from Audio-WestlakeU/FN-SSL, IPDnet2/IPDnet2.py (MIT).
https://github.com/Audio-WestlakeU/FN-SSL
Paper: https://arxiv.org/abs/2509.21900
"""

import copy
import sys
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


# 每个版本依次指定隐藏维度、执行时间池化的模块索引（从 0 开始）。
VARIANTS = {"small": (96, 0), "large": (256, 7)}
NUM_BLOCKS = 8
STATE_DIM = 16
MAMBA_KERNEL = 4
ENCODER_KERNEL = 5
FREQ_GROUPS = 8
FREQ_KERNEL = 5
SQUEEZE = 8
FREQ_REDUCTION = 16
OUTPUT_HEADS = ("dpipd", "sh_bottleneck", "sh_direct")


def forgetting_mean(magnitude: Tensor, memory: int) -> Tensor:
    """对 [B, C, F, T] 幅度谱求跨通道、跨频率的因果滑动均值，返回 [B, T]。"""
    levels = magnitude.mean(dim=(1, 2))
    num_frames = levels.size(-1)

    # 原实现首帧的遗忘系数为 -1，第二帧的系数为 0。
    first = 2 * levels[:, :1]
    if num_frames == 1:
        return first

    # 记忆窗口填满前，按帧索引加权累加。
    end = min(num_frames, memory)
    index = torch.arange(1, end, device=levels.device, dtype=levels.dtype)
    head = (levels[:, 1:end] * index).cumsum(-1) * (2 / (index * (index + 1)))
    pieces = [first, head]

    # 之后使用固定遗忘系数，分段递推以避免长序列的衰减因子下溢。
    alpha = (memory - 1) / (memory + 1)
    previous = head[:, -1:]
    for start in range(end, num_frames, memory):
        block = levels[:, start : start + memory]
        steps = torch.arange(
            1, block.size(-1) + 1, device=levels.device, dtype=levels.dtype
        )
        decay = alpha ** steps
        smoothed = (previous + ((1 - alpha) * block / decay).cumsum(-1)) * decay
        pieces.append(smoothed)
        previous = smoothed[:, -1:]
    return torch.cat(pieces, dim=-1)


class FrequencyConv(nn.Module):
    """用分组卷积提取各帧的局部频率特征。"""

    def __init__(self, hidden: int) -> None:
        """初始化通道归一化、频率卷积和逐通道激活层。"""
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.conv = nn.Conv1d(
            hidden, hidden, FREQ_KERNEL, groups=FREQ_GROUPS, padding=FREQ_KERNEL // 2
        )
        self.activation = nn.PReLU(hidden)

    def forward(self, x: Tensor) -> Tensor:
        """合并批次与帧维做频率卷积，输出保留 [B, F, T, H] 布局。"""
        batch, frequencies, frames, hidden = x.shape
        y = self.norm(x).permute(0, 2, 3, 1)
        y = y.reshape(batch * frames, hidden, frequencies)
        y = self.activation(self.conv(y))
        return y.reshape(batch, frames, hidden, frequencies).permute(0, 3, 1, 2)


class FullBand(nn.Module):
    """在压缩后的特征通道上混合整帧的频率信息。"""

    def __init__(self, hidden: int, frequencies: int) -> None:
        """初始化通道压缩、全频线性映射与通道恢复层。"""
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.squeeze = nn.Linear(hidden, SQUEEZE)
        self.full = nn.Linear(frequencies, frequencies)
        self.expand = nn.Linear(SQUEEZE, hidden)

    def forward(self, x: Tensor) -> Tensor:
        """将频率维移到末轴做全频映射，再恢复原始布局。"""
        squeezed = F.silu(self.squeeze(self.norm(x)))
        mixed = self.full(squeezed.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return F.silu(self.expand(mixed))


class SpatialBlock(nn.Module):
    """先做局部和全带频率建模，再用两层 Mamba 处理各频带的时间序列。"""

    def __init__(
        self,
        hidden: int,
        frequencies: int,
        first: bool = False,
        use_fast_path: bool = False,
    ) -> None:
        """按输入频点数构造频率分支，只有首个模块压缩频率维。"""
        super().__init__()
        # 仅在构造模型时加载 CUDA 扩展，独立使用数据和损失模块时无需导入。
        from mamba_ssm import Mamba

        self.first = first
        self.freq_conv1 = FrequencyConv(hidden)
        self.full_band = FullBand(hidden, frequencies // 2 if first else frequencies)
        self.freq_conv2 = FrequencyConv(hidden)
        self.narrow_norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(2))
        self.narrow = nn.ModuleList(
            Mamba(
                d_model=hidden,
                d_state=STATE_DIM,
                d_conv=MAMBA_KERNEL,
                layer_idx=index,
                use_fast_path=use_fast_path,
            )
            for index in range(2)
        )

    def forward(self, x: Tensor) -> Tensor:
        """输入与输出均为 [B, F, T, H]，首个模块将频点数压缩为原来的 1/16。"""
        # 首层在全带映射前合并相邻两个频点，在第二次卷积后再合并八个频点。
        x = x + self.freq_conv1(x)
        if self.first:
            x = x.unflatten(1, (-1, 2)).mean(2)
        x = x + self.full_band(x)
        x = x + self.freq_conv2(x)
        if self.first:
            x = x.unflatten(1, (-1, 8)).mean(2)

        batch, frequencies, frames, hidden = x.shape
        for norm, mamba in zip(self.narrow_norms, self.narrow):
            sequence = norm(x).reshape(batch * frequencies, frames, hidden)
            x = x + mamba(sequence).reshape_as(x)
        return x


class IPDNet2(nn.Module):
    """从多通道混合波形估计各声源的直达声相位差或球谐方向特征。

    参数:
        variant: small 在第 1 层后做时间池化，large 在第 8 层后做时间池化。
        n_channels: 麦克风通道数，DP-IPD 以第 0 通道为参考。
        max_sources: 每帧输出的声源槽位数，包含空槽。
        sample_rate: 输入音频采样率，单位为 Hz。
        n_fft, win_length, hop_length: FFT 点数、窗长和帧移，单位为采样点。
        time_pool: 相邻多少帧合并为一个输出帧，末尾不足一组的帧丢弃。
        normalization_frames: 幅度归一化的记忆长度，单位为 STFT 帧。
        checkpoint_blocks: 训练时从主干末尾起启用梯度检查点的模块数。
        head: dpipd 输出复数相位差特征。large 还支持两种七阶球谐输出头。
            sh_bottleneck 先将各频带的特征投影到 128 维并做 SiLU 激活，再跨频带预测。
            sh_direct 拼接各频带的主干特征，直接用一个线性层预测。
        head_init_scale: 球谐输出层的初始权重缩放系数。
        use_fast_path: 是否使用 Mamba 融合内核，默认使用分步 CUDA 路径。

    输入波形为 [B, N, C]，依次为批量、采样点数和麦克风数。
    DP-IPD 输出为 [B, T, K, C-1, F, 2]，末维为实部和虚部。
    七阶球谐输出为 [B, T, K, 128]。T 为池化后的帧数，K 为槽位数，
    F 为去除直流后保留的频点数。
    """

    def __init__(
        self,
        variant: str = "large",
        n_channels: int = 8,
        max_sources: int = 4,
        sample_rate: int = 16000,
        n_fft: int = 512,
        win_length: int = 512,
        hop_length: int = 256,
        time_pool: int = 5,
        normalization_frames: int = 249,
        checkpoint_blocks: int = 0,
        *,
        head: str = "dpipd",
        head_init_scale: float = 0.1,
        use_fast_path: bool = False,
    ) -> None:
        """初始化波形前端、时频主干和选定的定位输出头。"""
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"variant 必须是 {tuple(VARIANTS)} 之一，当前为 {variant!r}")
        if not 0 <= checkpoint_blocks <= NUM_BLOCKS:
            raise ValueError(f"checkpoint_blocks 必须在 0 到 {NUM_BLOCKS} 之间")
        if n_channels < 2 or max_sources < 1 or sample_rate <= 0:
            raise ValueError("至少需要两个麦克风和一个声源槽位，采样率必须为正")
        if not 0 < hop_length <= win_length <= n_fft:
            raise ValueError("STFT 参数须满足 0 < hop_length <= win_length <= n_fft")
        if time_pool < 1 or normalization_frames < 2:
            raise ValueError("time_pool 至少为 1，normalization_frames 至少为 2")
        if n_fft % (2 * FREQ_REDUCTION):
            raise ValueError(f"n_fft 必须是 {2 * FREQ_REDUCTION} 的整数倍")
        if head not in OUTPUT_HEADS:
            raise ValueError(f"head 必须是 {OUTPUT_HEADS} 之一，当前为 {head!r}")
        if head != "dpipd" and variant != "large":
            raise ValueError("球谐输出头仅支持 large 模型")

        self.head = head
        self.variant = variant
        self.hidden, self.time_pool_block = VARIANTS[variant]
        self.n_channels = n_channels
        self.max_sources = max_sources
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.time_pool = time_pool
        self.normalization_frames = normalization_frames
        self.checkpoint_blocks = checkpoint_blocks
        self.n_freqs = n_fft // 2  # 去掉直流，保留奈奎斯特频点。
        self.n_pairs = n_channels - 1
        self.output_size = max_sources * self.n_pairs * 2
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)

        # 逐频点编码各通道的实部和虚部，首个模块完成频率降采样。
        reduced_freqs = self.n_freqs // FREQ_REDUCTION
        self.encoder = nn.Conv1d(2 * n_channels, self.hidden, ENCODER_KERNEL)
        self.blocks = nn.ModuleList(
            SpatialBlock(
                self.hidden,
                self.n_freqs if index == 0 else reduced_freqs,
                first=index == 0,
                use_fast_path=use_fast_path,
            )
            for index in range(NUM_BLOCKS)
        )

        if head == "dpipd":
            self.frequency_inverse = nn.Linear(
                self.hidden, FREQ_REDUCTION * self.output_size
            )
            self.decoder = nn.Linear(self.output_size, self.output_size)
        else:
            self.condition_dim = 128
            if head == "sh_bottleneck":
                width = 128
                self.projection = nn.Sequential(nn.Linear(self.hidden, width), nn.SiLU())
            else:
                width = self.hidden
                self.projection = nn.Identity()
            self.decoder = nn.Linear(reduced_freqs * width, max_sources * self.condition_dim)
            with torch.no_grad():
                self.decoder.weight.mul_(head_init_scale)
                self.decoder.bias.zero_()

    def features(self, waveform: Tensor) -> Tensor:
        """对所有通道共享幅度归一化，返回 [B, 2C, F, T] 的实部与虚部特征。"""
        if waveform.ndim != 3:
            raise ValueError(f"输入波形应为 [B, N, C]，当前形状为 {tuple(waveform.shape)}")
        batch, samples, channels = waveform.shape
        if channels != self.n_channels or samples <= self.n_fft // 2:
            raise ValueError(
                f"输入需要 {self.n_channels} 个通道且采样点数须大于 {self.n_fft // 2}，"
                f"当前形状为 {tuple(waveform.shape)}"
            )

        # 混合精度训练时仍以 FP32 计算 STFT 和跨通道归一化尺度。
        with torch.autocast(waveform.device.type, enabled=False):
            signals = waveform.float().transpose(1, 2).reshape(batch * channels, samples)
            spectrum = torch.stft(
                signals,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window.float(),
                center=True,
                return_complex=True,
            )
            spectrum = spectrum.reshape(batch, channels, spectrum.size(-2), -1)
            # 先用含直流的完整幅度谱估计尺度，再移除直流频点。
            scale = forgetting_mean(spectrum.abs(), self.normalization_frames)
            spectrum = spectrum[:, :, 1:] / scale[:, None, None, :].clamp_min(1e-6)
            return torch.cat((spectrum.real, spectrum.imag), dim=1)

    def _encode(self, features: Tensor) -> Tensor:
        """逐频点做因果卷积，经过时频主干后按设定层号合并相邻帧。"""
        batch, channels, frequencies, frames = features.shape
        if frames < self.time_pool:
            raise ValueError(f"时间池化至少需要 {self.time_pool} 个 STFT 帧，当前为 {frames}")

        x = features.permute(0, 2, 1, 3).reshape(batch * frequencies, channels, frames)
        x = self.encoder(F.pad(x, (ENCODER_KERNEL - 1, 0)))
        x = x.transpose(1, 2).reshape(batch, frequencies, frames, self.hidden)

        checkpoint_start = len(self.blocks) - self.checkpoint_blocks
        for index, block in enumerate(self.blocks):
            if self.training and index >= checkpoint_start:
                x = checkpoint(block, x, use_reentrant=False, preserve_rng_state=False)
            else:
                x = block(x)
            if index == self.time_pool_block:
                length = x.size(2) // self.time_pool * self.time_pool
                x = x[:, :, :length].unflatten(2, (-1, self.time_pool)).mean(3)
        return x

    def _decode_dpipd(self, x: Tensor) -> Tensor:
        """恢复原始频率分辨率，按声源槽位和麦克风对拆分复数相位差特征。"""
        # 每个压缩频带的输出先按特征通道排列，再展开带内的连续频点。
        expanded = self.frequency_inverse(x).unflatten(
            -1, (self.output_size, FREQ_REDUCTION)
        )
        full = expanded.permute(0, 2, 1, 4, 3).flatten(2, 3).tanh()
        decoded = self.decoder(full).unflatten(-1, (self.max_sources, self.n_pairs, 2))
        return decoded.permute(0, 1, 3, 4, 2, 5)

    def forward(self, waveform: Tensor) -> Tensor:
        """从 [B, N, C] 的多通道波形预测各帧的 DP-IPD 或七阶球谐系数。"""
        x = self._encode(self.features(waveform))
        if self.head == "dpipd":
            return self._decode_dpipd(x)

        # 球谐头合并同一帧的全部频带，一次预测所有声源的方向特征。
        projected = self.projection(x).transpose(1, 2).flatten(2)
        return self.decoder(projected).unflatten(-1, (self.max_sources, self.condition_dim))


class IPDNet2ComplexityProfiler:
    """按 DSE 的统计口径计算 IPDNet2 各模块的推理 MACs 和可训练参数量。

    参数:
        model: 待统计的 IPDNet2，保留其模型规模、输出头和声源槽位数。
        n_samples: 单条波形的采样点数，默认对应 16 kHz 下的 1 秒。
        batch_size: 统计的批量大小，只对 MACs 做线性缩放。

    普通层在 CPU 副本上使用项目的 ptflops 工具统计。Mamba 依据实际序列
    长度和层尺寸估算投影、因果卷积与选择性扫描，无需执行 CUDA 内核。
    不计 STFT、输入幅度归一化、均值池化、残差相加、输出 tanh 和方向搜索。
    """

    _COMPONENTS = (
        ("Input Encoder", "encoder"),
        ("Cross-band", "cross_band"),
        ("Narrow-band", "narrow_band"),
        ("Output Head", "head"),
    )

    def __init__(
        self, model: IPDNet2, n_samples: int = 16000, batch_size: int = 1
    ) -> None:
        """根据中心填充的 STFT 和时间池化确定有效帧数。"""
        if not isinstance(model, IPDNet2):
            raise TypeError("model 必须是 IPDNet2 实例")
        for name, value in (("n_samples", n_samples), ("batch_size", batch_size)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} 必须为正整数")
        self.model = model
        self.n_samples = n_samples
        self.batch_size = batch_size
        self.n_times = 1 + n_samples // model.hop_length
        if n_samples <= model.n_fft // 2 or self.n_times < model.time_pool:
            raise ValueError("输入长度不足以完成 STFT 反射填充和时间池化")

    @staticmethod
    def _full_band_silu(module: FullBand, inputs: tuple[Tensor, ...], output: Tensor) -> int:
        """补计 FullBand 中通道压缩和恢复后的两次函数式 SiLU。"""
        del inputs
        positions = output.numel() // module.expand.out_features
        return positions * module.squeeze.out_features + output.numel()

    @staticmethod
    def _mamba_macs(module: nn.Module, tokens: int) -> int:
        """按 Mamba 的实数状态递推计数，每个频带的每一帧对应一个 token。"""
        projections = (module.in_proj, module.x_proj, module.dt_proj, module.out_proj)
        linear = sum(
            layer.out_features * (layer.in_features + int(layer.bias is not None))
            for layer in projections
        )
        inner = module.d_inner
        convolution = inner * (module.d_conv + int(module.conv1d.bias is not None))

        # ΔA、(Δu)B、状态乘加和 C 读出各计一次，不展开 exp 和并行扫描的内部运算。
        scan = 4 * inner * module.d_state
        # Δu、D 跳连、门控乘法、两次 SiLU 和一次 softplus。
        elementwise = 6 * inner
        return tokens * (linear + convolution + scan + elementwise)

    def profile(self) -> dict[str, int]:
        """按池化前后的实际尺寸统计四个部分，返回未换算单位的计数。"""
        from utils.complexity.model_complexity import profile_module_macs

        model = copy.deepcopy(self.model).cpu().float().eval()
        stats = {f"{key}_{unit}": 0 for _, key in self._COMPONENTS for unit in ("macs", "params")}

        def count(key: str, layer: nn.Module, shape: tuple[int, ...], repeats: int) -> None:
            """统计一次独立映射，按实际复用次数放大 MACs，参数只计一次。"""
            macs, params = profile_module_macs(
                layer,
                shape,
                input_constructor=lambda size: torch.zeros(1, *size),
                additional_macs_hooks={FullBand: self._full_band_silu},
            )
            stats[f"{key}_macs"] += macs * repeats
            stats[f"{key}_params"] += params

        frames, bins = self.n_times, model.n_freqs
        padded_frames = frames + model.encoder.kernel_size[0] - 1
        count("encoder", model.encoder, (model.encoder.in_channels, padded_frames), bins)

        for index, block in enumerate(model.blocks):
            # 跨频带模块逐帧独立，首层在两次频率卷积之间和之后分别做池化。
            count("cross_band", block.freq_conv1, (bins, 1, model.hidden), frames)
            bins = block.full_band.full.in_features
            count("cross_band", block.full_band, (bins, 1, model.hidden), frames)
            count("cross_band", block.freq_conv2, (bins, 1, model.hidden), frames)
            if block.first:
                bins = model.n_freqs // FREQ_REDUCTION

            tokens = bins * frames
            for norm, mixer in zip(block.narrow_norms, block.narrow):
                count("narrow_band", norm, (model.hidden,), tokens)
                stats["narrow_band_macs"] += self._mamba_macs(mixer, tokens)
                stats["narrow_band_params"] += sum(
                    p.numel() for p in mixer.parameters() if p.requires_grad
                )
            if index == model.time_pool_block:
                frames //= model.time_pool

        # DP-IPD 在恢复后的每个频点解码，球谐头每帧只做一次跨频带映射。
        if model.head == "dpipd":
            count("head", model.frequency_inverse, (model.hidden,), bins * frames)
            count("head", model.decoder, (model.output_size,), model.n_freqs * frames)
        else:
            if model.head == "sh_bottleneck":
                count("head", model.projection, (model.hidden,), bins * frames)
            count("head", model.decoder, (model.decoder.in_features,), frames)

        for _, key in self._COMPONENTS:
            stats[f"{key}_macs"] *= self.batch_size
        stats["total_macs"] = sum(stats[f"{key}_macs"] for _, key in self._COMPONENTS)
        stats["total_params"] = sum(stats[f"{key}_params"] for _, key in self._COMPONENTS)
        if stats["total_params"] != sum(p.numel() for p in model.parameters() if p.requires_grad):
            raise RuntimeError("IPDNet2 分项参数之和与模型可训练参数量不一致")
        return stats

    def print_report(self) -> dict[str, int]:
        """打印各模块的 MACs、参数量和占比，并返回原始计数。"""
        stats = self.profile()
        model = self.model
        print(f"IPDNet2 Complexity (ptflops + Mamba estimates) · {model.variant} / {model.head}")
        print(
            f"Input: [{self.batch_size}, {self.n_samples}, {model.n_channels}] "
            f"| duration={self.n_samples / model.sample_rate:.3f} s "
            f"| max_sources={model.max_sources} "
            f"| frames={self.n_times} -> {self.n_times // model.time_pool}"
        )
        columns = ("MACs (G)", "Params (M)", "MACs (%)", "Params (%)")
        print(" | ".join(["Module".ljust(24), *(name.rjust(10) for name in columns)]))
        print("-+-".join(["-" * 24, *(["-" * 10] * len(columns))]))
        for label, key in (*self._COMPONENTS, ("Total", "total")):
            macs, params = stats[f"{key}_macs"], stats[f"{key}_params"]
            share = f"{params / stats['total_params']:.1%}" if stats["total_params"] else "N/A"
            print(
                f"{label:24s} | {macs / 1e9:10.3f} | {params / 1e6:10.3f} | "
                f"{macs / stats['total_macs']:10.1%} | {share:>10s}"
            )
        return stats


if __name__ == "__main__":
    args = {
        "n_samples": 16000,  # 16 kHz 下统计 1 秒波形。
        "batch_size": 1,  # 报告对应的批量大小。
        "network_config": {
            "variant": "large",  # 主干规模，可选 small、large。
            "n_channels": 8,  # Array B 的麦克风数。
            "max_sources": 5,  # 与 Array B 独立定位训练的五个槽位一致。
            "head": "dpipd",  # 可选 dpipd、sh_bottleneck、sh_direct。
        },
    }
    torch.set_num_threads(min(8, torch.get_num_threads()))
    IPDNet2ComplexityProfiler(
        IPDNet2(**args["network_config"]),
        n_samples=args["n_samples"],
        batch_size=args["batch_size"],
    ).print_report()
