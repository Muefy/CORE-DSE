"""卷积各源波形，生成保留相对时延的早期混响参考和干声参考。"""

import numpy as np
from scipy import signal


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


def selected_target_types(mode):
    """返回需保存的参考类型，首项供六列主清单使用。"""
    if mode == "both":
        return ("early_reb", "dry")
    if mode in ("early_reb", "dry"):
        return (mode,)
    raise ValueError(f"未知目标输出模式：{mode!r}")


def make_targets(audio, rir, config):
    """根据输出模式生成 Mic_0 参考，返回各类波形和共同相对时延。"""
    waveform = finite_array(audio, "源波形", 1)
    impulse = finite_array(rir, "参考麦 RIR", 1)
    delay = first_significant_index(impulse, config.get("significant_threshold", 1e-4))
    kinds = selected_target_types(config["target_type"])
    targets = {}
    if "dry" in kinds:
        target = np.zeros_like(waveform)
        if delay < waveform.size:
            target[delay:] = waveform[: waveform.size - delay]
        targets["dry"] = target
    if "early_reb" not in kinds:
        return targets, delay
    sample_rate = float(config["sample_rate"])
    early_ms = float(config.get("early_ms", 50))
    if not np.isfinite(sample_rate) or sample_rate <= 0 or sample_rate != int(sample_rate):
        raise ValueError("sample_rate 必须为正整数")
    if not np.isfinite(early_ms) or early_ms <= 0:
        raise ValueError("early_ms 必须为正数")
    early_length = int(round(early_ms * sample_rate / 1000))
    if early_length <= 0:
        raise ValueError("early_ms 对应的采样点数必须为正")
    scenario = str(config.get("scenario", "normal"))
    if scenario not in {"normal", "hard", "harder"}:
        raise ValueError(f"未知 scenario：{scenario}")
    # Normal、Hard 保留全局起点窗口，Harder 从各源显著到达点计时。
    start = delay if scenario == "harder" else 0
    early_rir = np.zeros_like(impulse)
    end = min(impulse.size, start + early_length)
    early_rir[start:end] = impulse[start:end]
    targets["early_reb"] = convolve_audio(waveform, early_rir[None, :])[0]
    return targets, delay
