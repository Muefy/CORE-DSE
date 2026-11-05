"""采样同高的Normal场景，先抽声源相对位置，再求阵列中心可行域。"""

import numpy as np

from data_synthesis.scene.array_geometry import (
    SceneSamplingError, build_scene, circular_angle_distance, direction_to_unit,
    sample_center, sample_room_parameters, validate_scene_inputs,
)


def sample_scene(config, rng, speaker_count, array_positions, include_point_noise):
    """生成同高说话人和可选同高点噪声，返回统一的房间与方向记录。"""
    validate_scene_inputs(config, speaker_count, array_positions)
    minimum_angle = float(config["min_speaker_angle_deg"])
    if speaker_count > 1 and speaker_count * minimum_angle >= 360:
        raise ValueError("Normal说话人数与最小方位角间隔不相容")
    trials = int(config["scene_max_trials"])
    for _ in range(trials):
        try:
            room, rt60 = sample_room_parameters(config, rng)
        except SceneSamplingError:
            continue
        for _ in range(trials):
            directions, distances = [], []
            try:
                for _ in range(int(speaker_count)):
                    distance = float(rng.uniform(*config["speaker_distance"]))
                    for _ in range(int(config["direction_max_trials"])):
                        direction = [float(rng.uniform(0.0, 360.0)), 0.0]
                        if all(circular_angle_distance(direction[0], old[0]) >= minimum_angle
                               for old in directions):
                            break
                    else:
                        raise SceneSamplingError("Normal方位角间隔采样失败")
                    directions.append(direction)
                    distances.append(distance)
                noise_distance = float(rng.uniform(*config["noise_distance"])) if include_point_noise else None
                noise_direction = [float(rng.uniform(0.0, 360.0)), 0.0] if include_point_noise else None
                offsets = [direction_to_unit(*doa) * distance for doa, distance in zip(directions, distances)]
                if include_point_noise:
                    offsets.append(direction_to_unit(*noise_direction) * noise_distance)
                center = sample_center(room, array_positions, config, rng, np.asarray(offsets))
                return build_scene(room, rt60, center, array_positions, directions, distances,
                                   noise_direction, noise_distance, "rectangular", config)
            except SceneSamplingError:
                continue
    raise SceneSamplingError("Normal房间与声源位置在限定次数内无法采样")
