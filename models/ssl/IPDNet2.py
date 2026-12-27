"""Joint_Task 的 IPDNet2，支持直达声相位差和七阶球谐两种定位输出。

Backbone adapted from Audio-WestlakeU/FN-SSL, IPDnet2/IPDnet2.py (MIT).
https://github.com/Audio-WestlakeU/FN-SSL
Paper: https://arxiv.org/abs/2509.21900
"""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


VARIANTS = {"small": (96, 0), "large": (256, 7)}
NUM_BLOCKS = 8
STATE_DIM = 16
MAMBA_KERNEL = 4
ENCODER_KERNEL = 5
FREQ_GROUPS = 8
FREQ_KERNEL = 5
SQUEEZE = 8
FREQ_REDUCTION = 16


def forgetting_mean(magnitude, memory):
    """分段计算原网络的因果幅度均值。"""
    levels = magnitude.mean(dim=(1, 2))
    first = 2 * levels[:, :1]  # 首帧沿用原实现的负遗忘系数。
    length = levels.size(-1)
    if length == 1:
        return first
    end = min(length, memory)
    index = torch.arange(1, end, device=levels.device, dtype=levels.dtype)
    head = (levels[:, 1:end] * index).cumsum(-1) * (2 / (index * (index + 1)))
    pieces = [first, head]
    previous = head[:, -1:]
    alpha = (memory - 1) / (memory + 1)
    for start in range(end, length, memory):
        block = levels[:, start:start + memory]
        steps = torch.arange(1, block.size(-1) + 1, device=levels.device, dtype=levels.dtype)
        decay = alpha ** steps
        previous = (previous + ((1 - alpha) * block / decay).cumsum(-1)) * decay
        pieces.append(previous)
        previous = previous[:, -1:]
    return torch.cat(pieces, dim=-1)


class FrequencyConv(nn.Module):
    """沿频率轴做分组卷积。"""

    def __init__(self, hidden):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.conv = nn.Conv1d(hidden, hidden, FREQ_KERNEL, groups=FREQ_GROUPS, padding=2)
        self.activation = nn.PReLU(hidden)

    def forward(self, x):
        """计算局部频率特征并还原轴顺序。"""
        batch, frequencies, frames, hidden = x.shape
        channels_first = self.norm(x).permute(0, 2, 3, 1).reshape(batch * frames, hidden, frequencies)
        y = self.activation(self.conv(channels_first))
        return y.reshape(batch, frames, hidden, frequencies).permute(0, 3, 1, 2)


class FullBand(nn.Module):
    """在压缩通道中混合全带信息。"""

    def __init__(self, hidden, frequencies):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.squeeze = nn.Linear(hidden, SQUEEZE)
        self.full = nn.Linear(frequencies, frequencies)
        self.expand = nn.Linear(SQUEEZE, hidden)

    def forward(self, x):
        """在同一帧内进行跨频率投影。"""
        squeezed = F.silu(self.squeeze(self.norm(x)))
        mixed = self.full(squeezed.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return F.silu(self.expand(mixed))


class SpatialBlock(nn.Module):
    """交替提取跨频率特征和窄带时序特征。"""

    def __init__(self, hidden, frequencies, first=False, use_fast_path=False):
        super().__init__()
        from mamba_ssm import Mamba
        self.first = first
        self.freq_conv1 = FrequencyConv(hidden)
        self.full_band = FullBand(hidden, frequencies // 2 if first else frequencies)
        self.freq_conv2 = FrequencyConv(hidden)
        self.narrow_norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(2))
        self.narrow = nn.ModuleList(
            Mamba(d_model=hidden, d_state=STATE_DIM, d_conv=MAMBA_KERNEL, layer_idx=index,
                  use_fast_path=use_fast_path)
            for index in range(2)
        )

    def forward(self, x):
        """首层压缩频率维，每层运行两次窄带扫描。"""
        x = x + self.freq_conv1(x)
        if self.first:
            # 将 16 倍频率池化拆为全带混合前的 2 倍与之后的 8 倍。
            x = x.unflatten(1, (-1, 2)).mean(2)
        x = x + self.full_band(x)
        x = x + self.freq_conv2(x)
        if self.first:
            x = x.unflatten(1, (-1, 8)).mean(2)
        batch, frequencies, frames, hidden = x.shape
        for norm, mamba in zip(self.narrow_norms, self.narrow):
            y = norm(x).reshape(batch * frequencies, frames, hidden)
            x = x + mamba(y).reshape_as(x)
        return x


class IPDNet2(nn.Module):
    """从 [B, 采样点, 麦克风] 波形估计多声源空间特征。

    variant 控制宽度与时间池化所在层，n_channels 和 max_sources 指定阵元和槽位数。
    sample_rate、n_fft、win_length、hop_length 定义采样率与短时傅里叶变换。
    time_pool 为每组帧数，normalization_frames 为均值记忆长度，checkpoint_blocks
    为反向重算的尾部层数。head 选 dpipd、v2_1 或 v2_2，head_init_scale 仅作用于
    球谐头。use_fast_path 控制 Mamba 是否使用融合内核，默认使用分步 CUDA 路径。
    """

    def __init__(self, variant="small", n_channels=8, max_sources=4, sample_rate=16000,
                 n_fft=512, win_length=512, hop_length=256, time_pool=5,
                 normalization_frames=249, checkpoint_blocks=0, *, head="dpipd",
                 head_init_scale=0.1, use_fast_path=False):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {tuple(VARIANTS)}")
        if not 0 <= checkpoint_blocks <= NUM_BLOCKS:
            raise ValueError(f"checkpoint_blocks must be between 0 and {NUM_BLOCKS}")
        if n_channels < 2 or max_sources < 1 or sample_rate <= 0:
            raise ValueError("Need at least two microphones and one output track")
        if not (0 < hop_length <= win_length <= n_fft) or time_pool < 1 or normalization_frames < 2:
            raise ValueError("Invalid STFT, temporal pooling or normalization settings")
        if n_fft % (2 * FREQ_REDUCTION):
            raise ValueError("Non-DC frequency bins must divide evenly into 16-bin groups")

        if head not in ("dpipd", "v2_1", "v2_2") or (head != "dpipd" and variant != "large"):
            raise ValueError("球谐头 v2_1 和 v2_2 需要 large，其他情况请选择 dpipd")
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
        self.n_freqs = n_fft // 2   # 去掉直流，保留奈奎斯特频点。
        self.n_pairs = n_channels - 1
        self.output_size = max_sources * self.n_pairs * 2
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)

        self.encoder = nn.Conv1d(2 * n_channels, self.hidden, ENCODER_KERNEL)
        self.blocks = nn.ModuleList(
            SpatialBlock(self.hidden, self.n_freqs if index == 0 else self.n_freqs // FREQ_REDUCTION,
                         first=index == 0, use_fast_path=use_fast_path)
            for index in range(NUM_BLOCKS)
        )
        if head == "dpipd":
            self.frequency_inverse = nn.Linear(self.hidden, FREQ_REDUCTION * self.output_size)
            self.decoder = nn.Linear(self.output_size, self.output_size)
        else:
            self.condition_dim = 128
            width = 128 if head == "v2_1" else self.hidden
            self.projection = (nn.Sequential(nn.Linear(self.hidden, width), nn.SiLU())
                               if head == "v2_1" else nn.Identity())
            self.decoder = nn.Linear((self.n_freqs // FREQ_REDUCTION) * width,
                                     self.max_sources * self.condition_dim)
            with torch.no_grad():
                self.decoder.weight.mul_(head_init_scale)
                self.decoder.bias.zero_()

    def features(self, waveform):
        """对所有通道共享幅度归一化并拼接实部和虚部。"""
        batch, samples, channels = waveform.shape
        if channels != self.n_channels or samples <= self.n_fft // 2:
            raise ValueError(f"Expected [B, samples>{self.n_fft // 2}, {self.n_channels}]")
        with torch.autocast(waveform.device.type, enabled=False):
            signals = waveform.float().transpose(1, 2).reshape(batch * channels, samples)
            spectrum = torch.stft(signals, self.n_fft, self.hop_length, self.win_length,
                                  self.window.float(), center=True, return_complex=True)
            spectrum = spectrum.reshape(batch, channels, spectrum.size(-2), -1)
            scale = forgetting_mean(spectrum.abs(), self.normalization_frames)
            spectrum = spectrum[:, :, 1:] / scale[:, None, None, :].clamp_min(1e-6)
            return torch.cat((spectrum.real, spectrum.imag), dim=1)

    def forward(self, waveform):
        """返回 [B,T,K,C-1,F,2] 的 DP-IPD 或 [B,T,K,128] 的球谐向量。"""
        features = self.features(waveform)
        batch, channels, frequencies, frames = features.shape
        if frames < self.time_pool:
            raise ValueError(f"Input gives fewer than {self.time_pool} STFT frames")
        x = features.permute(0, 2, 1, 3).reshape(batch * frequencies, channels, frames)
        x = self.encoder(F.pad(x, (ENCODER_KERNEL - 1, 0)))
        x = x.transpose(1, 2).reshape(batch, frequencies, frames, self.hidden)
        for index, block in enumerate(self.blocks):
            if self.training and index >= len(self.blocks) - self.checkpoint_blocks:
                x = checkpoint(block, x, use_reentrant=False, preserve_rng_state=False)
            else:
                x = block(x)
            if index == self.time_pool_block:
                length = x.size(2) // self.time_pool * self.time_pool
                x = x[:, :, :length].unflatten(2, (-1, self.time_pool)).mean(3)
        if self.head != "dpipd":
            y = self.projection(x).transpose(1, 2).flatten(2)
            return self.decoder(y).unflatten(-1, (self.max_sources, self.condition_dim))

        # 先按通道还原每组频率，再显式拆为 K 个复数轨迹。
        expanded = self.frequency_inverse(x).unflatten(-1, (self.output_size, FREQ_REDUCTION))
        full = expanded.permute(0, 2, 1, 4, 3).flatten(2, 3).tanh()
        decoded = self.decoder(full)
        return decoded.unflatten(-1, (self.max_sources, self.n_pairs, 2)).permute(0, 1, 3, 4, 2, 5)
