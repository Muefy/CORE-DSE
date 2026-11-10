"""采样Harder分层房间，先固定阵列，再按球面方向和可行距离放置声源。"""

import numpy as np

from data_synthesis.scene.array_geometry import (
    SceneSamplingError, build_scene, checked_range, direction_to_unit,
    legal_distance, sample_center, sample_room_parameters,
    spherical_angle_distance, uniform_sphere_direction, validate_scene_inputs,
)


def _sample_emitter(config, rng, room, center, existing, distance_range):
    """在已固定房间和阵列中抽取满足球面角间隔的合法方向及距离。"""
    minimum, maximum = checked_range(distance_range, "声源距离", positive=True)
    for _ in range(int(config["direction_max_trials"])):
        direction = uniform_sphere_direction(rng, config["elevation_deg"])
        if any(spherical_angle_distance(direction, old) < config["min_speaker_angle_deg"] for old in existing):
            continue
        upper = min(maximum, legal_distance(room, center, direction_to_unit(*direction),
                                            float(config["min_wall_distance"])))
        if not np.isfinite(upper) or upper < minimum:
            continue
        return direction, float(rng.uniform(minimum, upper))
    raise SceneSamplingError("Harder固定阵列下无法采样合法的方向与距离")


def sample_scene(config, rng, speaker_count, array_positions, include_point_noise):
    """按房型概率采样房间，并返回球面方向约束的多说话人场景。"""
    validate_scene_inputs(config, speaker_count, array_positions)
    profiles = config["room_profiles"]
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError("room_profiles必须是非空房型字典")
    names = list(profiles)
    probabilities = np.array([profiles[name]["probability"] for name in names], dtype=np.float64)
    if (not np.isfinite(probabilities).all() or np.any(probabilities < 0)
            or not np.isclose(probabilities.sum(), 1.0, rtol=0.0, atol=1e-8)):
        raise ValueError("房型概率必须非负且总和为1")
    room_type = str(rng.choice(names, p=probabilities))
    for _ in range(int(config["scene_max_trials"])):
        try:
            room, rt60 = sample_room_parameters(config, rng, profiles[room_type])
            center = sample_center(room, array_positions, config, rng)
            directions, distances = [], []
            for _ in range(int(speaker_count)):
                direction, distance = _sample_emitter(config, rng, room, center, directions, config["speaker_distance"])
                directions.append(direction)
                distances.append(distance)
            noise_direction, noise_distance = (None, None)
            if include_point_noise:
                noise_direction, noise_distance = _sample_emitter(config, rng, room, center, [], config["noise_distance"])
            return build_scene(room, rt60, center, array_positions, directions, distances,
                               noise_direction, noise_distance, room_type, config,
                               rir_mode=profiles[room_type]["rir_mode"])
        except SceneSamplingError:
            continue
    raise SceneSamplingError("Harder房间与声源位置在限定次数内无法采样")
