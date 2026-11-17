"""为方向响应实验生成单频、线性调频、白噪声和语音平面波探针。"""

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from data.acoustics.plane_wave import fractional_delay


SIGNAL_KINDS = ("single_tone", "lfm", "white_noise", "clean_speech", "bandpass_clean_speech")


@dataclass(frozen=True)
class ProbeSignal:
    """保存单通道探针、采样率和匹配投影需要的相位参数。"""

    kind: str
    sample_rate: int
    waveform: np.ndarray
    amplitude: float = 0.0
    frequency_hz: float = 0.0
    chirp_rate_hz_s: float = 0.0
    phase_rad: float = 0.0

    def _phase(self, time):
        """计算探针在给定时刻的连续相位，单位为弧度。"""
        return 2.0 * np.pi * time * (self.frequency_hz + 0.5 * self.chirp_rate_hz_s * time)

    def render(self, delays_seconds):
        """通过解析相位或频域相移，生成各麦探针 [C,T]。"""
        if self.kind in {"single_tone", "lfm"}:
            delays = np.asarray(delays_seconds, dtype=np.float64)
            if delays.ndim != 1 or not delays.size or not np.isfinite(delays).all():
                raise ValueError("每个通道需要一个有限时差")
            time = np.arange(self.waveform.size, dtype=np.float64) / self.sample_rate
            phase = self._phase(time[None, :] - delays[:, None]) + self.phase_rad
            return (self.amplitude * np.sin(phase)).astype(np.float32)
        return fractional_delay(self.waveform, delays_seconds, self.sample_rate, periodic=self.kind == "white_noise")

    def matching_power(self, waveform, delay_seconds=0.0, start_sample=0):
        """估计与单频或扫频模板匹配的功率，语音和白噪声不做模板投影。"""
        if self.kind not in {"single_tone", "lfm"}:
            return None
        waveform = np.asarray(waveform, dtype=np.float64)
        if waveform.ndim != 1 or waveform.size < 3 or not np.isfinite(waveform).all():
            raise ValueError("探针匹配功率至少需要三个有限波形采样点")
        time = (start_sample + np.arange(waveform.size)) / self.sample_rate - delay_seconds
        phase = self._phase(time)
        basis = np.column_stack((np.sin(phase), np.cos(phase), np.ones_like(phase)))
        coefficients = np.linalg.lstsq(basis, waveform, rcond=None)[0]
        return float(0.5 * np.sum(coefficients[:2] ** 2))


def _number(signal, key, default, *, positive=False):
    """读取并校验探针设置中的数值。"""
    value = signal.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(f"{key} 必须为有限数值")
    if positive and value <= 0:
        raise ValueError(f"{key} 必须为正数")
    return float(value)


def _frequency(signal, key, default, sample_rate):
    """校验探针频率位于直流和奈奎斯特频率之间。"""
    frequency = _number(signal, key, default, positive=True)
    if frequency >= sample_rate / 2.0:
        raise ValueError(f"{key} 必须低于奈奎斯特频率")
    return frequency


def _read_speech(signal, sample_rate, kind):
    """读取同采样率的单通道语音，可选执行零相位带通。"""
    wav_path = signal.get("wav_path")
    if not isinstance(wav_path, (str, Path)) or not str(wav_path).strip():
        raise ValueError(f"{kind} 必须填写 wav_path")
    audio, source_rate = sf.read(Path(wav_path).expanduser(), dtype="float32", always_2d=True)
    if source_rate != sample_rate:
        raise ValueError(f"源语音采样率 {source_rate} Hz 与实验采样率 {sample_rate} Hz 不一致")
    channel = signal.get("channel", 0)
    if isinstance(channel, bool) or not isinstance(channel, Integral) or not 0 <= channel < audio.shape[1]:
        raise ValueError("源语音通道超出范围")
    waveform = audio[:, channel].copy()
    if not waveform.size or not np.isfinite(waveform).all() or not np.any(waveform):
        raise ValueError("源语音必须为非静音且有限的波形")
    if kind == "bandpass_clean_speech":
        low_hz = _frequency(signal, "low_hz", 300.0, sample_rate)
        high_hz = _frequency(signal, "high_hz", 3400.0, sample_rate)
        order = signal.get("filter_order", 6)
        if isinstance(order, bool) or not isinstance(order, Integral) or order <= 0 or high_hz <= low_hz:
            raise ValueError("带通滤波器要求正整数阶数，且上截止频率必须大于下截止频率")
        sections = butter(order, [low_hz, high_hz], btype="bandpass", fs=sample_rate, output="sos")
        try:
            waveform = sosfiltfilt(sections, waveform).astype(np.float32)
        except ValueError as error:
            raise ValueError("源语音太短，无法执行双向零相位带通滤波") from error
        if not np.isfinite(waveform).all() or not np.any(waveform):
            raise ValueError("带限源语音必须为非静音且有限的波形")
    return ProbeSignal(kind, sample_rate, waveform)


def make_probe(signal, sample_rate):
    """使用指定配置建立一条供全部扫描点复用的探针波形。"""
    if not isinstance(signal, Mapping):
        raise ValueError("signal 必须为配置映射")
    kind = signal.get("kind")
    if kind not in SIGNAL_KINDS:
        raise ValueError(f"未知探针类型 {kind!r}，可选 {', '.join(SIGNAL_KINDS)}")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, Integral) or sample_rate <= 0:
        raise ValueError("采样率必须为正整数")
    if kind in {"clean_speech", "bandpass_clean_speech"}:
        return _read_speech(signal, sample_rate, kind)

    duration = _number(signal, "duration_seconds", 4.0, positive=True)
    length = int(round(duration * sample_rate))
    if length < 3:
        raise ValueError("探针时长至少需要三个采样点")
    if kind == "white_noise":
        seed = signal.get("random_seed", 10)
        if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
            raise ValueError("random_seed 必须为非负整数")
        rms = _number(signal, "rms", 0.1, positive=True)
        waveform = np.random.default_rng(seed).standard_normal(length)
        if length % 2 == 0:
            # 奈奎斯特频点不能保留任意复相位，移除该分量后各通道功率一致。
            nyquist = np.ones(length)
            nyquist[1::2] = -1.0
            waveform -= np.mean(waveform * nyquist) * nyquist
        waveform *= rms / np.sqrt(np.mean(waveform ** 2))
        return ProbeSignal(kind, sample_rate, waveform.astype(np.float32))

    amplitude = _number(signal, "amplitude", 0.1, positive=True)
    phase_rad = np.deg2rad(_number(signal, "phase_deg", 0.0))
    chirp_rate = 0.0
    if kind == "single_tone":
        frequency = _frequency(signal, "frequency_hz", 100.0, sample_rate)
    else:
        frequency = _frequency(signal, "start_frequency_hz", 100.0, sample_rate)
        end_frequency = _frequency(signal, "end_frequency_hz", 7000.0, sample_rate)
        if end_frequency == frequency:
            raise ValueError("线性调频的起止频率必须不同")
        chirp_rate = (end_frequency - frequency) / duration
    time = np.arange(length, dtype=np.float64) / sample_rate
    phase = 2.0 * np.pi * time * (frequency + 0.5 * chirp_rate * time) + phase_rad
    waveform = (amplitude * np.sin(phase)).astype(np.float32)
    return ProbeSignal(kind, sample_rate, waveform, amplitude, frequency, chirp_rate, phase_rad)
