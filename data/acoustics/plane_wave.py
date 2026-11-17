"""按阵列几何计算远场时差，将单通道探针渲染为理想平面波。"""

from numbers import Integral

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq

from data.scene.array_geometry import direction_to_unit, validate_array


def plane_wave_delays(positions_m, doa_deg, sound_speed=343.0, reference_channel=0):
    """计算各麦相对参考通道的远场到达时差，方位零度指向 +Y。"""
    positions = np.asarray(positions_m, dtype=np.float64)
    validate_array(positions)
    direction = np.asarray(doa_deg, dtype=np.float64)
    if direction.ndim == 0:
        direction = np.array([float(direction), 0.0])
    if direction.shape != (2,) or not np.isfinite(direction).all() or abs(direction[1]) > 90.0:
        raise ValueError("DOA 必须为有限方位角或 [方位角, 俯仰角]，俯仰角须在 [-90, 90] 内")
    if (isinstance(reference_channel, bool) or not isinstance(reference_channel, Integral)
            or not 0 <= reference_channel < len(positions)):
        raise ValueError("参考通道超出麦克风阵列范围")
    if not np.isfinite(sound_speed) or sound_speed <= 0.0:
        raise ValueError("声速必须为有限正数")
    unit = direction_to_unit(direction[0] % 360.0, direction[1])
    return -(positions - positions[reference_channel]) @ unit / sound_speed


def fractional_delay(waveform, delays_seconds, sample_rate, periodic=False):
    """对单通道波形施加分数时延，返回 [C,T]，有限波形两端先补零。"""
    waveform = np.asarray(waveform, dtype=np.float64)
    delays = np.asarray(delays_seconds, dtype=np.float64)
    if waveform.ndim != 1 or waveform.size == 0 or not np.isfinite(waveform).all():
        raise ValueError("输入波形必须是非空的有限单通道序列")
    if delays.ndim != 1 or delays.size == 0 or not np.isfinite(delays).all():
        raise ValueError("每个通道需要一个有限时差")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, Integral) or sample_rate <= 0:
        raise ValueError("采样率必须为正整数")

    padding = 0 if periodic else max(512, int(np.ceil(np.max(np.abs(delays)) * sample_rate)) + 1)
    padded = np.pad(waveform, (padding, padding))
    fft_length = len(padded) if periodic else next_fast_len(len(padded))
    spectrum = rfft(padded, n=fft_length)
    frequencies = rfftfreq(fft_length, d=1.0 / sample_rate)
    phase = np.exp(-2j * np.pi * delays[:, None] * frequencies[None, :])
    shifted = irfft(spectrum[None, :] * phase, n=fft_length, axis=-1)
    result = shifted[:, padding:padding + waveform.size]
    result[delays == 0.0] = waveform
    return result.astype(np.float32)
