"""以混合参考麦 RMS 控制共同电平，并对全部混合通道及参考统一防削波。"""

import math

import numpy as np

from data_synthesis.mixing.target_signal import finite_array


def energy(waveform, name="波形"):
    """用 float64 计算真实总能量，拒绝非有限值及真实零能量。"""
    values = np.asarray(waveform, dtype=np.float64)
    if not values.size or not np.isfinite(values).all():
        raise ValueError(f"{name} 为空或包含非有限数值")
    result = float(np.sum(values * values, dtype=np.float64))
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} 的真实能量必须为有限正数，不能使用全静音片段")
    return result


def rms_dbfs(waveform, name="波形"):
    """根据未加 epsilon 的真实均方值返回数字域 RMS 电平。"""
    values = np.asarray(waveform, dtype=np.float64)
    return float(10.0 * math.log10(energy(values, name) / values.size))


def sample_value(value, name, rng):
    """读取有限标量或双端范围，并使用给定随机流采样。"""
    if isinstance(value, (list, tuple, np.ndarray)):
        if len(value) != 2:
            raise ValueError(f"{name} 范围必须包含两个端点")
        low, high = (float(item) for item in value)
        if not math.isfinite(low) or not math.isfinite(high) or low > high:
            raise ValueError(f"{name} 的范围必须有限且按升序填写")
        return float(rng.uniform(low, high))
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} 必须是数值或双端范围")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} 必须是有限数值")
    return result


def matching_gain(reference, component, requested_db, name):
    """按真实能量比计算使目标与当前分量达到指定分贝比的增益。"""
    reference_energy = energy(reference, "目标完整混响参考")
    component_energy = energy(component, name)
    exponent = 0.5 * (math.log(reference_energy) - math.log(component_energy))
    exponent -= float(requested_db) * math.log(10.0) / 20.0
    try:
        gain = math.exp(exponent)
    except OverflowError as error:
        raise ValueError(f"{name} 的电平匹配增益溢出") from error
    if not math.isfinite(gain) or gain <= 0:
        raise ValueError(f"{name} 的电平匹配增益必须为有限正数")
    return float(gain)


def apply_level_control(mixture, targets, config, rng):
    """统一应用期望混合 RMS 和必要的峰值保护，返回电平诊断。"""
    mixture = finite_array(mixture, "混合波形", 2)
    targets = finite_array(targets, "全部参考", 2)
    if mixture.shape[-1] != targets.shape[-1]:
        raise ValueError("混合与参考的采样点数必须一致")
    for index, target in enumerate(targets):
        energy(target, f"第 {index} 个参考")
    original_dbfs = rms_dbfs(mixture[0], "混合 Mic_0")
    requested_dbfs = sample_value(config["rms_dbfs"], "rms_dbfs", rng)
    if requested_dbfs > 0:
        raise ValueError("rms_dbfs 不能大于 0")
    peak_limit = float(config.get("peak_limit", 0.9))
    if not math.isfinite(peak_limit) or not 0 < peak_limit <= 1:
        raise ValueError("peak_limit 必须处于 (0,1]")
    try:
        rms_gain = 10.0 ** ((requested_dbfs - original_dbfs) / 20.0)
    except OverflowError as error:
        raise ValueError("整体 RMS 增益溢出") from error
    if not math.isfinite(rms_gain) or rms_gain <= 0:
        raise ValueError("整体 RMS 增益必须为有限正数")
    mixture = finite_array(mixture * rms_gain, "RMS 缩放后混合", 2)
    targets = finite_array(targets * rms_gain, "RMS 缩放后参考", 2)
    peak_before = max(float(np.max(np.abs(mixture))), float(np.max(np.abs(targets))))
    peak_gain = min(1.0, peak_limit / peak_before)
    mixture = mixture * peak_gain
    targets = targets * peak_gain
    metadata = {
        "original_rms_dbfs": original_dbfs,
        "requested_rms_dbfs": requested_dbfs,
        "achieved_rms_dbfs": rms_dbfs(mixture[0], "最终混合 Mic_0"),
        "rms_gain": float(rms_gain),
        "peak_gain": float(peak_gain),
        "total_gain": float(rms_gain * peak_gain),
        "peak_limit": peak_limit,
        "peak_before_protection": peak_before,
        "mixture_peak": float(np.max(np.abs(mixture))),
        "targets_peak": float(np.max(np.abs(targets))),
        "peak_protection_applied": bool(peak_gain < 1.0),
    }
    return mixture, targets, metadata
