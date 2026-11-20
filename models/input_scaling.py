"""实现 SpatialNet、TF-GridNet 和 EaBNet 波形入口的原版尺度变换。"""

import torch


def normalize_spatialnet_spectrum(
    spectrum: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按 Mic0 的逐时频幅度缩放各麦复谱，返回归一化谱与恢复尺度。"""
    scale = spectrum[:, :1].abs() + 1.0e-6
    return spectrum / scale, scale


def normalize_tfgridnet_waveform(
    mixture: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """用每条混合的跨麦、跨采样点标准差缩放波形，保留输出恢复尺度。"""
    if mixture.ndim != 3:
        raise ValueError("混合波形必须为 [B, C, samples]")
    amplitude = mixture.std(dim=(1, 2), keepdim=True)
    if not torch.isfinite(amplitude).all():
        raise ValueError("混合波形的标准差包含非有限值")
    # 零方差输入保持有限，恢复时仍使用原始尺度。
    divisor = torch.where(amplitude > 0, amplitude, torch.ones_like(amplitude))
    return mixture / divisor, amplitude


def compress_eabnet_spectrum(spectrum: torch.Tensor) -> torch.Tensor:
    """对每个复数系数的幅度开平方，保持相位和零值。"""
    magnitude = spectrum.abs()
    divisor = torch.where(magnitude > 0, magnitude, torch.ones_like(magnitude)).sqrt()
    return spectrum / divisor


def restore_eabnet_spectrum(spectrum: torch.Tensor) -> torch.Tensor:
    """对估计复谱的幅度平方，恢复 iSTFT 所用的未压缩尺度。"""
    return spectrum * spectrum.abs()
