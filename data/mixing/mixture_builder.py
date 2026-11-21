"""组装全源混响和各类参考，应用共同的 SIR、SNR、RMS 与峰值电平控制。"""

import math

import numpy as np

from data.acoustics.diffuse_noise import make_diffuse_noise
from data.mixing.level_control import (
    apply_level_control,
    energy,
    matching_gain,
    rms_dbfs,
    sample_value,
)
from data.mixing.target_signal import (
    convolve_audio, finite_array, first_significant_index, make_targets, selected_target_types,
)


class UnusableRenderedAudioError(ValueError):
    """合法素材在当前固定响应与截窗下无真实能量，应只重选对应来源。"""

    def __init__(self, message, source_kind, speaker_index=None):
        super().__init__(message)
        self.source_kind, self.speaker_index = source_kind, speaker_index

    def __reduce__(self):
        return type(self), (str(self), self.source_kind, self.speaker_index)


def _source_energy(waveform, name, source_kind, speaker_index=None):
    """仅把真实零能量分类为素材问题，非有限值及溢出保持立即失败。"""
    values = np.asarray(waveform, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} 包含非有限数值")
    power = float(np.sum(values * values, dtype=np.float64))
    if not math.isfinite(power):
        raise ValueError(f"{name} 的真实能量不是有限值")
    if power <= 0:
        raise UnusableRenderedAudioError(f"{name} 在当前响应和输出长度下全静音", source_kind, speaker_index)
    return power


def _require_reachable_audio(audio, impulse, name, source_kind, speaker_index=None, *, delay=None):
    """在 FFT 前验证因果可达的原始前缀，避免放大被裁掉信号的舍入残差。"""
    if delay is None:
        taps = np.flatnonzero(impulse != 0.0)
        if not taps.size:
            raise ValueError(f"{name} 的参考麦 RIR 全零")
        delay = int(taps[0])
    reachable = max(0, len(audio) - delay)
    _source_energy(audio[:reachable], f"{name} 的因果可达来源区间", source_kind, speaker_index)


def build_mixture(speaker_audio, noise, rir, scene, config, rng, array_positions,
                  noise_type="point", *, diffuse_rng=None, direct_rirs=None, dry_arrivals=None):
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
    if "num_speakers" in scene and scene["num_speakers"] != speaker_count:
        raise ValueError("scene.num_speakers 与源波形数量不一致")
    if noise_type == "point":
        _source_energy(noise, "原始外部噪声", "noise")
    else:
        energy(noise, "原始外部噪声")
    speech = []
    kinds = selected_target_types(config["target_type"])
    has_direct = "direct" in kinds
    if has_direct:
        direct_rirs = finite_array(direct_rirs, "各说话人的参考麦直达 RIR", 2)
        if direct_rirs.shape != (speaker_count, rir.shape[-1]):
            raise ValueError("直达 RIR 的说话人数量与长度必须与完整 RIR 一致")
    dry_delays = None
    if "dry" in kinds:
        arrivals = finite_array(dry_arrivals, "各说话人的参考麦直达时延", 1)
        if arrivals.shape != (speaker_count,):
            raise ValueError("干声时延数量必须与说话人数量一致")
        dry_delays = [round(arrival) for arrival in arrivals]
    target_signals = {kind: [] for kind in kinds}
    delays = []
    for index, audio in enumerate(speaker_audio):
        _source_energy(audio, f"第 {index} 个原始源", "speech", index)
        reference_rir = rir[0, index]
        _require_reachable_audio(audio, reference_rir, f"第 {index} 个完整混响", "speech", index)
        if "early_reb" in kinds:
            target_delay = first_significant_index(reference_rir, config.get("significant_threshold", 1e-4))
            _require_reachable_audio(audio, reference_rir, f"第 {index} 个早期混响参考", "speech", index,
                                     delay=target_delay)
        full = convolve_audio(audio, rir[:, index])
        _source_energy(full[0], f"第 {index} 个完整混响 Mic_0", "speech", index)
        direct_rir = direct_rirs[index] if has_direct else None
        if has_direct:
            _require_reachable_audio(audio, direct_rir, f"第 {index} 个直达声参考", "speech", index)
        speaker_targets, delay = make_targets(
            audio, reference_rir, config, direct_rir=direct_rir,
            dry_delay_samples=dry_delays[index] if dry_delays is not None else None,
        )
        for kind in kinds:
            target = speaker_targets[kind]
            _source_energy(target, f"第 {index} 个 {kind} 参考", "speech", index)
            target_signals[kind].append(target)
        speech.append(full)
        delays.append(int(delay))
    speech = np.stack(speech)
    if noise_type == "point":
        _require_reachable_audio(noise, rir[0, speaker_count], "点噪声", "noise")
        external_noise = convolve_audio(noise, rir[:, speaker_count])
    else:
        if diffuse_rng is None:
            raise ValueError("扩散噪声需要独立的渲染随机流")
        external_noise = finite_array(
            make_diffuse_noise(noise, config, diffuse_rng, array_positions), "扩散噪声", 2
        )
        if external_noise.shape != (channels, length):
            raise ValueError("扩散噪声必须返回与混合一致的 [C,T] 波形")
    if noise_type == "point":
        _source_energy(external_noise[0], "外部噪声 Mic_0", "noise")
    else:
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
    for index, target in enumerate(targets):
        _source_energy(target, f"第 {index} 个缩放后参考", "speech", index % speaker_count)
    mixture = np.sum(speech, axis=0, dtype=np.float64) + external_noise
    mixture, targets, metadata = apply_level_control(mixture, targets, config, rng)
    total_gain = metadata["total_gain"]
    reference_energy = _source_energy(speech[0, 0] * total_gain, "最终目标完整混响 Mic_0", "speech", 0)
    actual_sir = [
        float(10.0 * (math.log10(reference_energy)
                     - math.log10(_source_energy(source[0] * total_gain, "最终干扰源 Mic_0", "speech", index))))
        for index, source in enumerate(speech[1:], start=1)
    ]
    final_noise_energy = (
        _source_energy(external_noise[0] * total_gain, "最终外部噪声 Mic_0", "noise")
        if noise_type == "point" else energy(external_noise[0] * total_gain, "最终外部噪声 Mic_0")
    )
    actual_snr = float(
        10.0 * (math.log10(reference_energy)
                - math.log10(final_noise_energy))
    )
    mixture = mixture.astype(np.float32)
    targets = targets.astype(np.float32)
    if not np.isfinite(mixture).all() or not np.isfinite(targets).all():
        raise ValueError("混合或参考转换为 float32 后包含非有限值")
    for index, target in enumerate(targets):
        _source_energy(target, f"第 {index} 个 float32 参考", "speech", index % speaker_count)
    metadata.update({
        "reference_channel": 0,
        "target_mode": config["target_type"],
        "target_type": kinds[0],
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
    if dry_delays is not None:
        metadata["dry_delays_samples"] = dry_delays
    targets_by_type = {kind: targets[index * speaker_count:(index + 1) * speaker_count]
                       for index, kind in enumerate(kinds)}
    return {"mixture": mixture, "targets": targets_by_type, "metadata": metadata}
