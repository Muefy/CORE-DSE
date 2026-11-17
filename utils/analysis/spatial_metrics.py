"""计算每个扫描点的时域、分频功率和探针匹配增益。"""

from numbers import Integral

import numpy as np
import torch


POWER_EPS = 1e-12


def power_db(power):
    """将线性功率转换为带数值下限的 dB。"""
    return 10.0 * np.log10(np.asarray(power, dtype=np.float64) + POWER_EPS)


def _gain_db(input_power, output_power):
    """计算相对输入参考通道的输出功率增益。"""
    return power_db(output_power) - power_db(input_power)


class ResponseMeter:
    """复用分析窗，统计同采样率的单通道输入和输出波形。"""

    def __init__(self, sample_rate, n_fft, hop_length, margin_seconds=0.0):
        """设置采样率、短时傅里叶变换参数和两端剔除时长。"""
        parameters = (sample_rate, n_fft, hop_length)
        if any(isinstance(value, bool) or not isinstance(value, Integral) or value <= 0 for value in parameters):
            raise ValueError("采样率、FFT 长度与帧移必须为正整数")
        if n_fft < 2 or hop_length > n_fft:
            raise ValueError("FFT 长度至少为 2，帧移不得超过窗长")
        if isinstance(margin_seconds, bool) or not np.isfinite(margin_seconds) or margin_seconds < 0.0:
            raise ValueError("两端剔除时长必须为有限非负数")
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.margin_samples = int(round(margin_seconds * sample_rate))
        self.frequencies_hz = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
        self.window = torch.hann_window(n_fft, dtype=torch.float64).sqrt()

    def _paired_waveforms(self, reference, prediction, *, trim):
        """校验两个波形的长度与数值，并按统计设置裁剪。"""
        reference = np.asarray(reference, dtype=np.float64)
        prediction = np.asarray(prediction, dtype=np.float64)
        if reference.ndim != 1 or reference.shape != prediction.shape or not reference.size:
            raise ValueError("输入参考和输出必须是非空等长的单通道波形")
        paired = np.stack((reference, prediction))
        if not np.isfinite(paired).all():
            raise ValueError("输入参考或输出含非有限采样点")
        if trim and self.margin_samples:
            if reference.size <= 2 * self.margin_samples:
                raise ValueError("两端剔除后没有可分析的波形采样点")
            paired = paired[:, self.margin_samples:-self.margin_samples]
        return paired

    def _stft_power(self, paired):
        """计算两条波形逐频率逐帧的 STFT 功率。"""
        # 短于反射填充要求的信号使用零填充，常规信号复用中心反射约定。
        pad_mode = "reflect" if paired.shape[-1] > self.n_fft // 2 else "constant"
        spectrum = torch.stft(
            torch.from_numpy(paired),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.window,
            center=True,
            pad_mode=pad_mode,
            return_complex=True,
        )
        return spectrum.abs().square().numpy()

    def measure(self, reference, prediction, probe=None, reference_delay_seconds=0.0):
        """返回总功率、时间平均频谱和可用的模板匹配功率。"""
        paired = self._paired_waveforms(reference, prediction, trim=True)
        input_power, output_power = np.mean(paired ** 2, axis=1)
        input_spectrum, output_spectrum = self._stft_power(paired).mean(axis=-1)
        result = {
            "input_power": float(input_power),
            "output_power": float(output_power),
            "gain_db": float(_gain_db(input_power, output_power)),
            "input_frequency_power": input_spectrum,
            "output_frequency_power": output_spectrum,
            "frequency_gain_db": _gain_db(input_spectrum, output_spectrum),
        }
        if probe is not None and probe.kind in {"single_tone", "lfm"}:
            if probe.sample_rate != self.sample_rate:
                raise ValueError("匹配探针采样率与波形分析采样率不一致")
            matched_input, matched_output = (
                probe.matching_power(waveform, reference_delay_seconds, self.margin_samples)
                for waveform in paired
            )
            result.update(
                matched_input_power=matched_input,
                matched_output_power=matched_output,
                matched_gain_db=float(_gain_db(matched_input, matched_output)),
            )
        return result

    def spectrogram_comparison(self, reference, prediction):
        """返回等坐标的整段输入、输出语谱功率和各帧中心时间。"""
        paired = self._paired_waveforms(reference, prediction, trim=False)
        input_power, output_power = self._stft_power(paired)
        return {
            "input_stft_power": input_power,
            "output_stft_power": output_power,
            "times_seconds": np.arange(input_power.shape[-1]) * self.hop_length / self.sample_rate,
        }
