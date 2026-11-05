"""采样Hard三维场景，保留分别均匀抽角及各角独立间隔的策略。"""

import numpy as np

from data_synthesis.scene.array_geometry import (
    SceneSamplingError, build_scene, checked_range, circular_angle_distance,
    direction_to_unit, sample_center, sample_room_parameters,
    uniform_sphere_direction, validate_scene_inputs,
)


def sample_scene(config, rng, speaker_count, array_positions, include_point_noise):
    """先抽距离及独立方位/俯仰角，再求容纳全部声源的阵列位置。"""
    validate_scene_inputs(config, speaker_count, array_positions)
    minimum_angle = float(config["min_speaker_angle_deg"])
    elevation = checked_range(config["elevation_deg"], "elevation_deg")
    if speaker_count > 1 and (speaker_count * minimum_angle >= 360
                            or (speaker_count - 1) * minimum_angle >= elevation[1] - elevation[0]):
        raise ValueError("Hard说话人数与独立角度间隔不相容")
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
                        direction = [float(rng.uniform(0.0, 360.0)), float(rng.uniform(*elevation))]
                        if all(circular_angle_distance(direction[0], old[0]) > minimum_angle
                               and abs(direction[1] - old[1]) > minimum_angle for old in directions):
                            break
                    else:
                        raise SceneSamplingError("Hard独立方位角和俯仰角间隔采样失败")
                    directions.append(direction)
                    distances.append(distance)
                noise_distance = float(rng.uniform(*config["noise_distance"])) if include_point_noise else None
                noise_direction = uniform_sphere_direction(config, rng) if include_point_noise else None
                offsets = [direction_to_unit(*doa) * distance for doa, distance in zip(directions, distances)]
                if include_point_noise:
                    offsets.append(direction_to_unit(*noise_direction) * noise_distance)
                center = sample_center(room, array_positions, config, rng, np.asarray(offsets))
                return build_scene(room, rt60, center, array_positions, directions, distances,
                                   noise_direction, noise_distance, "rectangular", config)
            except SceneSamplingError:
                continue
    raise SceneSamplingError("Hard房间与声源位置在限定次数内无法采样")
