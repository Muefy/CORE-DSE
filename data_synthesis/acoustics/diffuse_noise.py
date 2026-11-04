"""按真实阵列间距生成解析扩散噪声，兼顾实频谱端点和短输入。"""

import math

import numpy as np
from scipy import signal

from data_synthesis.acoustics.rir_rendering import AcousticSamplingError
from data_synthesis.scene.array_geometry import validate_array


def make_diffuse_noise(noise, config, rng, array_positions):
    """将非静音单通道噪声转换为标准sinc空间相干的[C,T]扩散噪声。"""
    noise = np.asarray(noise, dtype=np.float64)
    if noise.ndim != 1 or noise.size == 0 or not np.isfinite(noise).all():
        raise ValueError("扩散噪声输入必须是非空、有限的单通道波形")
    input_power = float(np.mean(noise * noise))
    if input_power <= 0:
        raise ValueError("扩散噪声输入为全静音，不能用数值常数替代真实能量")
    offsets = np.asarray(array_positions, dtype=np.float64)
    validate_array(offsets)
    speed = float(config["sound_speed"])
    sample_rate = config["sample_rate"]
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError("sound_speed必须为有限正数")
    if isinstance(sample_rate, bool) or int(sample_rate) != sample_rate or sample_rate <= 0:
        raise ValueError("sample_rate必须为正整数")
    channels = len(offsets)
    distance = np.linalg.norm(offsets[:, None, :] - offsets[None, :, :], axis=-1)
    frame, overlap = 512, 384
    padded_noise = np.pad(noise, (0, max(0, frame - len(noise))))
    frequencies, _, spectrum = signal.stft(
        padded_noise, fs=int(sample_rate), window="hann", nperseg=frame,
        noverlap=overlap, nfft=frame, boundary="zeros", padded=True,
    )
    magnitude = np.abs(spectrum)
    phase = rng.uniform(0.0, 2.0 * math.pi, size=(channels, *magnitude.shape))
    uncorrelated = magnitude[None, :, :] * np.exp(1j * phase)
    # 实值时域信号要求DC及Nyquist频点本身为实数。
    for endpoint in (0, len(frequencies) - 1):
        signs = rng.choice([-1.0, 1.0], size=(channels, magnitude.shape[-1]))
        uncorrelated[:, endpoint, :] = magnitude[endpoint, :][None, :] * signs
    diffuse_spectrum = np.empty_like(uncorrelated)
    for index, frequency in enumerate(frequencies):
        coherence = np.sinc(2.0 * frequency * distance / speed)
        coherence = 0.5 * (coherence + coherence.T)
        values, vectors = np.linalg.eigh(coherence)
        # 只修正浮点误差引起的负特征值，DC保留理论上的秩一结构。
        factor = vectors * np.sqrt(np.maximum(values, 0.0))[None, :]
        diffuse_spectrum[:, index, :] = factor @ uncorrelated[:, index, :]
    waveforms = []
    for channel in range(channels):
        _, waveform = signal.istft(
            diffuse_spectrum[channel], fs=int(sample_rate), window="hann", nperseg=frame,
            noverlap=overlap, nfft=frame, input_onesided=True, boundary=True,
        )
        if len(waveform) < len(noise):
            raise AcousticSamplingError("扩散噪声逆变换长度不足")
        waveforms.append(waveform[:len(noise)])
    result = np.asarray(waveforms, dtype=np.float64)
    output_power = float(np.mean(result[0] * result[0]))
    if output_power <= 0 or not np.isfinite(result).all():
        raise AcousticSamplingError("扩散噪声变换后为空能量或包含非有限数值")
    result = (result * math.sqrt(input_power / output_power)).astype(np.float32)
    if not np.isfinite(result).all() or not np.any(result[0]):
        raise AcousticSamplingError("扩散噪声转换为FP32后不可用")
    return result
