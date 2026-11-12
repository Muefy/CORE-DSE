"""为语音模型提供共享窗函数及波形与复频谱间的转换。"""

import math

import torch


def sqrt_hann_window(stft_length: int) -> torch.Tensor:
    """构造 DSE 使用的平方根 Hann 窗。"""
    return torch.sqrt(torch.hann_window(stft_length))


def multichannel_stft(
    waveform: torch.Tensor,
    stft_length: int,
    stft_shift: int,
    window: torch.Tensor,
) -> torch.Tensor:
    """将 [B,C,T] 波形转换为 [B,C,F,frames] 的单边复频谱。"""
    batch, channels, samples = waveform.shape
    spectrum = torch.stft(
        waveform.reshape(batch * channels, samples),
        stft_length,
        stft_shift,
        window=window,
        center=True,
        onesided=True,
        return_complex=True,
    )
    return spectrum.reshape(batch, channels, *spectrum.shape[-2:])


def inverse_stft(
    spectrum: torch.Tensor,
    stft_length: int,
    stft_shift: int,
    window: torch.Tensor,
    original_length: int,
) -> torch.Tensor:
    """将频谱末两轴还原为指定长度的波形，保留批次和声源轴。"""
    leading_shape = spectrum.shape[:-2]
    if spectrum.ndim > 3:
        spectrum = spectrum.reshape(math.prod(leading_shape), *spectrum.shape[-2:])
    waveform = torch.istft(
        spectrum,
        stft_length,
        stft_shift,
        window=window,
        center=True,
        onesided=True,
        return_complex=False,
        length=original_length,
    )
    return waveform.reshape(*leading_shape, original_length) if len(leading_shape) > 1 else waveform
