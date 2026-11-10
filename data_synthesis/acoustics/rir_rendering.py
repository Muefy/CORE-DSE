"""按场景策略生成房间脉冲响应，隔离PRA随机流并记录有效声学参数。"""

import math

import numpy as np


class AcousticSamplingError(RuntimeError):
    """表示当前随机场景的RIR或声学信号未通过数值可用性检查。"""


def first_significant_index(response, relative_threshold=1e-4):
    """寻找相对峰值阈值下的首个显著采样点，不将其等同于几何直达中心。"""
    response = np.asarray(response)
    if response.ndim != 1 or not np.isfinite(response).all() or response.size == 0:
        raise AcousticSamplingError("RIR为空、维数错误或含非有限数值")
    threshold = float(relative_threshold)
    if not 0 < threshold <= 1:
        raise ValueError("significant_threshold必须处于(0,1]")
    peak = float(np.max(np.abs(response)))
    if peak <= 0:
        raise AcousticSamplingError("RIR全为零，无法确定显著到达点")
    return int(np.flatnonzero(np.abs(response) >= peak * threshold)[0])


def _backend_seed(rng):
    """从当前声学随机流派生可供NumPy旧全局生成器使用的种子。"""
    if hasattr(rng, "integers"):
        return int(rng.integers(0, 2 ** 32, dtype=np.uint32))
    return int(rng.randint(0, 2 ** 32, dtype=np.uint32))


def _check_scene(scene, config):
    """检查渲染输入的维数及物理参数，使配置错误直接暴露。"""
    dimensions = np.asarray(scene["room_dimensions"], dtype=np.float64)
    microphones = np.asarray(scene["microphone_positions_m"], dtype=np.float64)
    speakers = np.asarray(scene["speaker_positions_m"], dtype=np.float64)
    noise = scene["noise_position_m"]
    if noise is None:
        emitters = speakers
    else:
        noise = np.asarray(noise, dtype=np.float64)
        if noise.shape != (3,) or not np.isfinite(noise).all():
            raise ValueError("noise_position_m必须为三维有限坐标或None")
        if speakers.ndim != 2 or speakers.shape[1] != 3:
            raise ValueError("speaker_positions_m必须为非空的有限坐标数组")
        emitters = np.concatenate([speakers, noise[None, :]], axis=0)
    if dimensions.shape != (3,) or not np.isfinite(dimensions).all() or np.any(dimensions <= 0):
        raise ValueError("room_dimensions必须为三个有限正数")
    for positions, name in ((microphones, "microphone_positions_m"), (speakers, "speaker_positions_m"),
                            (emitters, "说话人及点噪声位置")):
        if (positions.ndim != 2 or positions.shape[0] < 1 or positions.shape[1] != 3
                or not np.isfinite(positions).all()):
            raise ValueError(f"{name}必须为非空的有限坐标数组")
        if np.any(positions <= 0) or np.any(positions >= dimensions):
            raise ValueError(f"{name}必须严格位于房间内部")
    speed = float(config["sound_speed"])
    rt60 = float(scene["rt60_requested_s"])
    fs = config["sample_rate"]
    if not math.isfinite(speed) or speed <= 0 or not math.isfinite(rt60) or rt60 <= 0:
        raise ValueError("声速与请求RT60必须为有限正数")
    if isinstance(fs, bool) or int(fs) != fs or fs <= 0:
        raise ValueError("sample_rate必须为正整数")
    scenario = config["scenario"]
    if scenario not in ("normal", "hard", "harder"):
        raise ValueError(f"未知场景策略：{scenario}")
    return dimensions, microphones, emitters, speed, rt60, int(fs)


def render_rir(scene, config, rng):
    """对一个既定场景生成[C,N,L]响应，不在渲染器内重新抽取房间或声源。"""
    import pyroomacoustics as pra

    dimensions, microphones, emitters, speed, rt60, fs = _check_scene(scene, config)
    harder = config["scenario"] == "harder"
    mode = scene["rir_mode"]
    if mode not in ("ism", "hybrid"):
        raise ValueError(f"未知房间脉冲响应渲染方式：{mode!r}")
    hybrid = mode == "hybrid"
    if hybrid:
        order = config["hybrid_max_order"]
        if isinstance(order, bool) or int(order) != order or order < 0:
            raise ValueError("hybrid_max_order必须为非负整数")
    surface = 2.0 * (dimensions[0] * dimensions[1] + dimensions[0] * dimensions[2]
                     + dimensions[1] * dimensions[2])
    predicted_absorption = 24.0 * math.log(10.0) * np.prod(dimensions) / (speed * surface * rt60)
    if not 0 < predicted_absorption <= 1:
        raise AcousticSamplingError("当前场景请求的RT60不能得到有效能量吸声系数")
    absorption, sabine_order = pra.inverse_sabine(rt60, dimensions.tolist(), c=speed)
    order = int(config["hybrid_max_order"]) if hybrid else int(sabine_order)
    seed = _backend_seed(rng)
    previous_state = np.random.get_state()
    try:
        # PRA尾声合成读取全局NumPy流，结束后恢复，避免影响语音与噪声来源抽样。
        np.random.seed(seed)
        room = pra.ShoeBox(
            dimensions.tolist(), fs=fs, materials=pra.Material(absorption), max_order=order,
            ray_tracing=hybrid, air_absorption=hybrid,
            temperature=(speed - 331.4) / 0.6, humidity=0.0,
        )
        room.set_sound_speed(speed)
        room.add_microphone_array(pra.MicrophoneArray(np.ascontiguousarray(microphones.T), fs))
        for position in emitters:
            room.add_source(position)
        if hybrid:
            room.set_ray_tracing()
        try:
            room.compute_rir()
        except (FloatingPointError, np.linalg.LinAlgError) as error:
            raise AcousticSamplingError(f"PRA的RIR数值计算失败：{error}") from error
        responses = room.rir
    finally:
        np.random.set_state(previous_state)

    channels, emitter_count = len(microphones), len(emitters)
    if len(responses) != channels or any(len(row) != emitter_count for row in responses):
        raise AcousticSamplingError("PRA返回的RIR通道数或声源数不符")
    lengths = []
    for row in responses:
        for response in row:
            response = np.asarray(response)
            if (response.ndim != 1 or len(response) <= 8 or not np.isfinite(response).all()
                    or not np.any(response)):
                raise AcousticSamplingError("PRA返回空、全零、过短或非有限的RIR")
            lengths.append(len(response))
    length = max(lengths) if harder else min(lengths)
    rir = np.zeros((channels, emitter_count, length), dtype=np.float32)
    for channel, row in enumerate(responses):
        for emitter_index, response in enumerate(row):
            count = min(length, len(response))
            rir[channel, emitter_index, :count] = np.asarray(response[:count], dtype=np.float32)
    if harder:
        threshold = float(config["significant_threshold"])
        start = min(first_significant_index(response, threshold) for row in rir for response in row)
        alignment = "global_first_significant"
    else:
        start = int(np.argmax(np.abs(rir), axis=-1).min())
        alignment = "global_earliest_peak"
    rir = np.ascontiguousarray(rir[:, :, start:])
    if rir.shape[-1] <= 8 or not np.isfinite(rir).all() or np.any(~np.any(rir != 0, axis=-1)):
        raise AcousticSamplingError("裁剪后的RIR过短、全零或包含非有限数值")
    distances = np.linalg.norm(microphones[:, None, :] - emitters[None, :, :], axis=-1)
    filter_delay = int(pra.constants.get("frac_delay_length")) // 2
    rt_parameters = {
        key: int(value) if isinstance(value, (int, np.integer)) else float(value)
        for key, value in room.rt_args.items()
    } if hybrid else None
    metadata = {
        "rir_mode": mode,
        "rir_max_order": order,
        "rir_length_samples": int(rir.shape[-1]),
        "rir_original_min_length_samples": int(min(lengths)),
        "rir_original_max_length_samples": int(max(lengths)),
        "rir_alignment": alignment,
        "rir_trim_start_samples": start,
        "energy_absorption": float(absorption),
        "rt60_requested_s": rt60,
        "sound_speed": float(room.c),
        "backend_seed": seed,
        "ray_tracing_parameters": rt_parameters,
        "air_absorption_enabled": hybrid,
        "air_absorption_coefficients": None if room.air_absorption is None else np.asarray(room.air_absorption).tolist(),
        "wall_scattering": 0.0,
        "fractional_delay_length": int(pra.constants.get("frac_delay_length")),
        "backend_num_threads": int(pra.constants.get("num_threads")),
        "pyroomacoustics_version": pra.__version__,
        "rir_emitter_order": [f"speaker_{index:02d}" for index in range(len(scene["speaker_positions_m"]))]
        + (["point_noise"] if scene["noise_position_m"] is not None else []),
        "direct_arrival_samples_after_trim": (distances / speed * fs + filter_delay - start).tolist(),
    }
    return rir, metadata
