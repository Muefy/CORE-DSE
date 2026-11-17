# SPDX-License-Identifier: GPL-2.0-only
"""SoundCompass DoA before FA 的六麦单通道适配。

依据 Dayun Choi 与 Jung-Woo Choi 的 SoundCompass 实现，保留 Gabor 分析、
参考麦归一化、方向条件和 DeepASA，并分别预测 mic0 的直达声和反射声。
上游代码版本为 dc11183e621b00a253b6ef3541edcdb22995f95c。
https://github.com/ChoiShio/SoundCompass
许可证见 models/licenses/SoundCompass.txt。
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from models.dse.SoundCompass_DSE import (
    BandSplitEnc,
    DeepASA,
    SPINFeature,
    SphericalHarmonicEncoder,
    _MAMBA_FUSED_PATH_AVAILABLE,
    _build_band_specs,
    validate_official_dependencies,
)


class GaborSTFT(nn.Module):
    """逐帧估计高斯分析窗并用固定 Hann 合成窗重建解码频谱。"""

    def __init__(self, n_fft: int, n_hop: int):
        """配置分析窗口网络、采样位置和合成窗。"""
        super().__init__()
        self.n_fft = n_fft
        self.n_hop = n_hop
        self.window_conv = nn.Conv1d(1, 64, kernel_size=n_fft, stride=n_hop, padding=n_fft // 2)
        self.mu_linear = nn.Linear(64, 1)
        self.sigma_linear = nn.Linear(64, 1)
        positions = torch.arange(-(n_fft // 2), n_fft // 2, dtype=torch.float32)
        self.register_buffer("positions", positions, persistent=False)
        self.register_buffer("window", torch.hann_window(n_fft))
        nn.init.constant_(self.window_conv.weight, 1e-4)
        nn.init.constant_(self.window_conv.bias, 1e-4)
        nn.init.constant_(self.mu_linear.weight, 1e-4)
        nn.init.constant_(self.mu_linear.bias, 1e-4)
        nn.init.constant_(self.sigma_linear.weight, 1e-4)
        nn.init.constant_(self.sigma_linear.bias, n_fft / 6)

    def forward(self, mixture: Tensor) -> Tensor:
        """将 [B,M,T] 波形转换为 [B,M,F,K] 的单边复频谱。"""
        batch, channels, samples = mixture.shape
        # Gabor 窗的窄峰计算和 FFT 使用 FP32。
        with torch.autocast(device_type=mixture.device.type, enabled=False):
            signal = mixture.reshape(batch * channels, samples).float()
            features = self.window_conv(signal.unsqueeze(1)).transpose(1, 2)
            mu = torch.sigmoid(self.mu_linear(features)) * self.n_fft - self.n_fft // 2
            sigma = F.softplus(self.sigma_linear(features)).clamp_min(torch.finfo(signal.dtype).eps)
            log_window = -0.5 * ((self.positions - mu) / sigma).square()
            window = F.normalize((log_window - log_window.amax(dim=-1, keepdim=True)).exp(), dim=-1)
            frames = F.pad(signal, (self.n_fft // 2, self.n_fft // 2)).unfold(-1, self.n_fft, self.n_hop)
            spectrum = torch.fft.rfft(frames * window).transpose(-1, -2)
        return spectrum.reshape(batch, channels, *spectrum.shape[-2:])

    def inverse(self, spectrum: Tensor, samples: int) -> Tensor:
        """对 [B,2,F,K] 的两个解码复频谱执行固定 Hann iSTFT。"""
        with torch.autocast(device_type=spectrum.device.type, enabled=False):
            waveform = torch.istft(
                spectrum.flatten(0, 1), self.n_fft, self.n_hop,
                window=self.window, center=True, length=samples,
            )
        return waveform.reshape(*spectrum.shape[:2], samples)


class SoundCompass(nn.Module):
    """以单个目标方向为条件提取 mic0 的直达声及完整反射声。

    输入为六通道混合波形 noisy_td[B,6,T] 和方向 target_dirs[B,2]。
    方向依次为方位角 [0,360) 和俯仰角 [-90,90]，单位为度，
    按项目约定以正 Y 轴为方位零度并朝正 X 轴增加。
    默认输出 [B,T] 的完整混响波形。return_components=True 时返回
    分别为 [B,T] 的 (直达声, 反射声)。
    """

    required_device = "cuda"

    def __init__(
        self,
        stft_length: int = 640,
        stft_shift: int = 320,
        n_channels: int = 6,
        sample_rate: int = 16000,
        emb_dim: int = 64,
        sh_order: int = 5,
        n_bands: int = 31,
        n_layers: int = 6,
        hidden_dim: int = 256,
        n_head: int = 4,
        emb_ks: int = 4,
        emb_hs: int = 1,
        dropout: float = 0.1,
        eps: float = 1e-5,
    ):
        """构造 Gabor 前端、方向条件、六层主干和双波形解码头。"""
        super().__init__()
        if n_channels != 6:
            raise ValueError("SoundCompass 适配六通道麦克风输入")
        if type(stft_length) is not int or stft_length < 2 or stft_length % 2:
            raise ValueError("Gabor STFT 窗长必须是至少为 2 的偶数")
        if type(stft_shift) is not int or not 0 < stft_shift < stft_length:
            raise ValueError("STFT 帧移必须大于 0，且小于窗长")
        dimensions = (sample_rate, emb_dim, n_bands, n_layers, hidden_dim, n_head, emb_ks, emb_hs)
        if any(type(value) is not int or value <= 0 for value in dimensions):
            raise ValueError("采样率、模型维度、层数和卷积参数必须为正整数")
        if hidden_dim != 4 * emb_dim:
            raise ValueError("MambaFFN 的 hidden_dim 必须等于 4 倍 emb_dim")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError("dropout 必须位于 [0,1]")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps 必须为正有限数")
        validate_official_dependencies()
        self.runtime_backend = {
            "mamba": "mamba2_simple",
            "attention": "flash_attention",
            "attention_dtype": "bfloat16",
            "mamba_use_mem_eff_path": _MAMBA_FUSED_PATH_AVAILABLE,
        }
        self.n_channels = n_channels
        self.sample_rate = sample_rate
        self.stft_length = stft_length
        self.stft_shift = stft_shift
        self.pad_mode = "constant"
        self.stft = GaborSTFT(stft_length, stft_shift)
        self.direction_encoder = SphericalHarmonicEncoder(sh_order)
        self.up_conv = nn.Sequential(
            nn.Conv2d(2 * n_channels, emb_dim, kernel_size=3, padding=1),
            nn.GroupNorm(1, emb_dim, eps=eps),
        )
        self.spin = SPINFeature(n_channels)
        bands, weights = _build_band_specs(stft_length, sample_rate, n_bands)
        self.doa_bandsplit_embedding = BandSplitEnc(
            bands, weights, feature_dim=self.spin.output_channels,
            clue_dim=self.direction_encoder.output_dim, emb_dim=emb_dim, target_dim=emb_dim,
        )
        self.deepasa = DeepASA(emb_dim, n_layers, hidden_dim, n_head, emb_ks, emb_hs, dropout, eps)
        self.ane_conv = nn.Conv2d(emb_dim, 2, kernel_size=3, padding=1)
        self.rev_conv = nn.Conv2d(emb_dim, 2, kernel_size=3, padding=1)

    @property
    def window(self) -> Tensor:
        """向音频配置预检提供 iSTFT 使用的 Hann 窗。"""
        return self.stft.window

    def encode_direction(self, target_dirs: Tensor) -> Tensor:
        """将项目方位角转换到官方坐标并输出单位范数的球谐条件。"""
        azimuth, elevation = target_dirs.float().unbind(-1)
        # 方位轴转换为 90°-a，再加上官方球谐编码的 180° 平移。
        angles = torch.stack(((270.0 - azimuth).remainder(360.0), elevation), dim=-1)
        return F.normalize(self.direction_encoder(angles), dim=-1)

    def forward(
        self,
        noisy_td: Tensor,
        target_dirs: Tensor,
        return_components: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """生成 mic0 直达声与反射声，按需返回两个分量。"""
        if noisy_td.ndim != 3 or noisy_td.shape[1] != self.n_channels or min(noisy_td.shape) == 0:
            raise ValueError("noisy_td 必须为非空的 [B,6,T] 波形")
        if not torch.is_floating_point(noisy_td):
            raise ValueError("noisy_td 必须为实数浮点波形")
        if target_dirs.shape != (noisy_td.shape[0], 2):
            raise ValueError("target_dirs 必须为与波形同 batch 的 [B,2] 方向角")
        azimuth, elevation = target_dirs.unbind(-1)
        valid = (0 <= azimuth) & (azimuth < 360) & (elevation.abs() <= 90)
        if not valid.all():
            raise ValueError("target_dirs 方位角须在 [0,360)，俯仰角须在 [-90,90]")
        spectra = self.stft(noisy_td)
        # 对每一帧，使用 mic0 在频率维的平均幅度归一化全部通道。
        level = spectra[:, :1].abs().mean(dim=2, keepdim=True) + 1e-8
        spectra = spectra / level
        features = torch.view_as_real(spectra.permute(0, 3, 2, 1)).flatten(-2)
        features = self.up_conv(features.permute(0, 3, 1, 2).contiguous())
        clue = self.encode_direction(target_dirs.to(device=noisy_td.device))
        condition = self.doa_bandsplit_embedding(self.spin(spectra), clue)
        features = self.deepasa(features * condition)

        # BF16 卷积输出升至 FP32，再转为复数频谱并恢复参考麦尺度。
        real_pairs = torch.stack((self.ane_conv(features), self.rev_conv(features)), dim=1)
        estimates = torch.view_as_complex(real_pairs.permute(0, 1, 4, 3, 2).float().contiguous())
        direct, reflection = self.stft.inverse(estimates * level, noisy_td.shape[-1]).unbind(1)
        return (direct, reflection) if return_components else direct + reflection
