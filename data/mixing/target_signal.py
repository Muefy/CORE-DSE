"""在参考麦克风的混合时基生成早期混响、直达声和干声参考。"""

import numpy as np
from scipy import signal

from data.output.audio_paths import REFERENCE_TYPES


def finite_array(value, name, ndim):
    """将非空实数数组转换为 float64，并拒绝维数或数值异常。"""
    if np.iscomplexobj(value):
        raise ValueError(f"{name} 必须是实数波形")
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != ndim or any(size <= 0 for size in array.shape):
        raise ValueError(f"{name} 必须是非空 {ndim} 维数组，当前形状为 {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} 包含非有限数值")
    return array


def first_significant_index(rir, threshold=1e-4):
    """返回相对于本条 RIR 峰值的首个显著采样点，并拒绝全零 RIR。"""
    impulse = finite_array(rir, "单通道 RIR", 1)
    threshold = float(threshold)
    if not np.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError("significant_threshold 必须处于 (0,1]")
    peak = float(np.max(np.abs(impulse)))
    if peak <= 0:
        raise ValueError("单通道 RIR 全零，无法确定到达时延")
    return int(np.flatnonzero(np.abs(impulse) >= peak * threshold)[0])


def convolve_audio(audio, rir):
    """将单源与各麦 RIR 卷积，仅保留与输入源相同的采样点数。"""
    waveform = finite_array(audio, "源波形", 1)
    impulses = finite_array(rir, "多通道 RIR", 2)
    result = signal.fftconvolve(waveform[None, :], impulses, mode="full", axes=-1)
    return finite_array(result[:, : waveform.shape[0]], "卷积波形", 2)


def selected_target_types(types):
    """校验有序参考列表，返回目标类型及主清单使用的首项。"""
    if (not isinstance(types, list) or not types
            or any(not isinstance(kind, str) or kind not in REFERENCE_TYPES for kind in types)
            or len(set(types)) != len(types)):
        raise ValueError("target_type 必须是由 early_reb、direct、dry 组成的非空无重复列表")
    return tuple(types)


def make_targets(audio, rir, config, *, direct_rir=None, dry_delay_samples=None):
    """生成所选 Mic 0 参考，并返回早期混响窗使用的首个显著到达点。"""
    waveform = finite_array(audio, "源波形", 1)
    impulse = finite_array(rir, "参考麦 RIR", 1)
    delay = first_significant_index(impulse, config.get("significant_threshold", 1e-4))
    kinds = selected_target_types(config["target_type"])
    targets = {}
    if "direct" in kinds:
        direct = finite_array(direct_rir, "参考麦直达 RIR", 1)
        targets["direct"] = convolve_audio(waveform, direct[None, :])[0]
    if "dry" in kinds:
        if type(dry_delay_samples) is not int or abs(dry_delay_samples) >= waveform.size:
            raise ValueError("干声参考须提供输出长度内的整数直达时延")
        source_start = max(0, -dry_delay_samples)
        output_start = max(0, dry_delay_samples)
        copy_length = waveform.size - abs(dry_delay_samples)
        target = np.zeros_like(waveform)
        # 仅搬移原始采样点，超出共同波形区间的部分截断。
        target[output_start:output_start + copy_length] = waveform[source_start:source_start + copy_length]
        targets["dry"] = target
    if "early_reb" not in kinds:
        return targets, delay
    length = waveform.size - delay
    if length <= 0:
        raise ValueError("参考麦首个显著到达点超出输出长度")
    sample_rate = float(config["sample_rate"])
    early_ms = float(config.get("early_ms", 50))
    if not np.isfinite(sample_rate) or sample_rate <= 0 or sample_rate != int(sample_rate):
        raise ValueError("sample_rate 必须为正整数")
    if not np.isfinite(early_ms) or early_ms <= 0:
        raise ValueError("early_ms 必须为正数")
    early_length = int(round(early_ms * sample_rate / 1000))
    if early_length <= 0:
        raise ValueError("early_ms 对应的采样点数必须为正")
    # 截窗卷积后还原首达位置，卷积长度无需覆盖后续混响尾部。
    window = impulse[delay:delay + min(early_length, length)]
    early = np.zeros_like(waveform)
    early[delay:] = signal.fftconvolve(waveform[:length], window, mode="full")[:length]
    targets["early_reb"] = finite_array(early, "早期混响参考", 1)
    return targets, delay
