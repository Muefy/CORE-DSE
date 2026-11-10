"""组装全源混响、SIR/SNR、early/dry 标签及共同 RMS 与峰值电平控制。"""

import math

import numpy as np

from data_synthesis.acoustics.diffuse_noise import make_diffuse_noise
from data_synthesis.mixing.level_control import (
    apply_level_control,
    energy,
    matching_gain,
    rms_dbfs,
    sample_value,
)
from data_synthesis.mixing.target_signal import convolve_audio, finite_array, make_targets, selected_target_types


def build_mixture(speaker_audio, noise, rir, scene, config, rng, array_positions, noise_type="point"):
    """按固定源顺序返回 float32 混合、全源参考和可序列化电平诊断。"""
    speaker_audio = finite_array(speaker_audio, "全部源波形", 2)
    noise = finite_array(noise, "外部噪声", 1)
    rir = finite_array(rir, "全部 RIR", 3)
    array_positions = finite_array(array_positions, "麦克风坐标", 2)
    speaker_count, length = speaker_audio.shape
    channels = rir.shape[0]
    if noise_type not in {"point", "diffuse"}:
        raise ValueError(f"未知 noise_type：{noise_type}")
    expected_emitters = speaker_count + int(noise_type == "point")
    if noise.shape[0] != length or rir.shape[1] != expected_emitters:
        raise ValueError("噪声长度或 RIR 源数与当前混音任务不一致")
    if array_positions.shape != (channels, 3):
        raise ValueError("麦克风坐标必须为 [C,3]，且与 RIR 通道数一致")
    sample_rate = float(config["sample_rate"])
    duration = float(config["duration"])
    if (isinstance(config["sample_rate"], bool) or not math.isfinite(sample_rate)
            or sample_rate <= 0 or sample_rate != int(sample_rate)):
        raise ValueError("sample_rate 必须为正整数")
    if not math.isfinite(duration) or duration <= 0 or length != int(round(duration * sample_rate)):
        raise ValueError("源波形长度必须与 duration 和 sample_rate 一致")
    if not isinstance(scene, dict):
        raise ValueError("scene 必须是场景元数据字典")
    if config.get("scenario", "normal") not in {"normal", "hard", "harder"}:
        raise ValueError(f"未知 scenario：{config['scenario']}")
    if "num_speakers" in scene and scene["num_speakers"] != speaker_count:
        raise ValueError("scene.num_speakers 与源波形数量不一致")
    energy(noise, "原始外部噪声")
    speech = []
    kinds = selected_target_types(config["target_type"])
    target_signals = {kind: [] for kind in kinds}
    delays = []
    for index, audio in enumerate(speaker_audio):
        energy(audio, f"第 {index} 个原始源")
        full = convolve_audio(audio, rir[:, index])
        energy(full[0], f"第 {index} 个完整混响 Mic_0")
        speaker_targets, delay = make_targets(audio, rir[0, index], config)
        for kind in kinds:
            target = speaker_targets[kind]
            energy(target, f"第 {index} 个 {kind} 参考")
            target_signals[kind].append(target)
        speech.append(full)
        delays.append(int(delay))
    speech = np.stack(speech)
    if noise_type == "point":
        external_noise = convolve_audio(noise, rir[:, speaker_count])
    else:
        external_noise = finite_array(
            make_diffuse_noise(noise, config, rng, array_positions), "扩散噪声", 2
        )
        if external_noise.shape != (channels, length):
            raise ValueError("扩散噪声必须返回与混合一致的 [C,T] 波形")
    energy(external_noise[0], "外部噪声 Mic_0")
    requested_sir = []
    speaker_gains = [1.0]
    for index in range(1, speaker_count):
        sir = sample_value(config["sir_db"], "sir_db", rng)
        requested_sir.append(sir)
        speaker_gains.append(
            matching_gain(speech[0, 0], speech[index, 0], sir, f"第 {index} 个干扰源")
        )
    requested_snr = sample_value(config["snr_db"], "snr_db", rng)
    noise_gain = matching_gain(speech[0, 0], external_noise[0], requested_snr, "外部噪声")
    speaker_gains = np.asarray(speaker_gains, dtype=np.float64)
    speech = finite_array(speech * speaker_gains[:, None, None], "SIR 缩放后全部源", 3)
    external_noise = finite_array(external_noise * noise_gain, "SNR 缩放后噪声", 2)
    targets = np.concatenate([np.stack(target_signals[kind]) * speaker_gains[:, None] for kind in kinds])
    mixture = np.sum(speech, axis=0, dtype=np.float64) + external_noise
    mixture, targets, metadata = apply_level_control(mixture, targets, config, rng)
    total_gain = metadata["total_gain"]
    reference_energy = energy(speech[0, 0] * total_gain, "最终目标完整混响 Mic_0")
    actual_sir = [
        float(10.0 * (math.log10(reference_energy)
                     - math.log10(energy(speech[0] * total_gain, "最终干扰源 Mic_0"))))
        for speech in speech[1:]
    ]
    actual_snr = float(
        10.0 * (math.log10(reference_energy)
                - math.log10(energy(external_noise[0] * total_gain, "最终外部噪声 Mic_0")))
    )
    mixture = mixture.astype(np.float32)
    targets = targets.astype(np.float32)
    if not np.isfinite(mixture).all() or not np.isfinite(targets).all():
        raise ValueError("混合或参考转换为 float32 后包含非有限值")
    for index, target in enumerate(targets):
        energy(target, f"第 {index} 个 float32 参考")
    metadata.update({
        "reference_channel": 0,
        "target_mode": config["target_type"],
        "target_type": kinds[0],
        "scenario": str(config.get("scenario", "normal")),
        "noise_type": noise_type,
        "target_delays_samples": delays,
        "requested_sir_db": requested_sir,
        "achieved_sir_db": actual_sir,
        "requested_snr_db": requested_snr,
        "achieved_snr_db": actual_snr,
        "speaker_sir_gains": speaker_gains.tolist(),
        "speaker_total_gains": (speaker_gains * total_gain).tolist(),
        "noise_snr_gain": float(noise_gain),
        "noise_total_gain": float(noise_gain * total_gain),
        "achieved_rms_dbfs": rms_dbfs(mixture[0], "float32 混合 Mic_0"),
        "mixture_peak": float(np.max(np.abs(mixture))),
        "targets_peak": float(np.max(np.abs(targets))),
    })
    targets_by_type = {kind: targets[index * speaker_count:(index + 1) * speaker_count]
                       for index, kind in enumerate(kinds)}
    return {"mixture": mixture, "targets": targets_by_type, "metadata": metadata}
