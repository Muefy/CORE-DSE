"""按可选房型配置采样矩形房间，以及二维同高或三维球面摆位。"""

import math

import numpy as np

from data.scene.array_geometry import (
    SceneSamplingError, center_bounds, direction_to_unit, legal_distance, minimum_rt60,
    placement_offsets,
)


def _sample_emitter(config, rng, room, center, directions, distance_range):
    """从合法方向及距离交集中采样一个声源。"""
    low_elevation, high_elevation = map(math.radians, config["elevation_deg"])
    low_sine, high_sine = math.sin(low_elevation), math.sin(high_elevation)
    angle = config["min_speaker_angle_deg"]
    cosine_limit = math.cos(math.radians(angle))
    minimum, maximum = distance_range
    wall = config["min_wall_distance"]
    for _ in range(config["direction_max_trials"]):
        azimuth = float(rng.uniform(0.0, 360.0))
        if low_elevation == high_elevation:
            elevation = config["elevation_deg"][0]
        else:
            # 俯仰的正弦均匀取值，对应球面面积均匀。
            elevation = math.degrees(math.asin(rng.uniform(low_sine, high_sine)))
        unit = direction_to_unit(azimuth, elevation)
        if angle > 0 and any(np.dot(unit, previous) > cosine_limit for previous in directions):
            continue
        upper = min(maximum, legal_distance(room, center, unit, wall))
        if upper >= minimum:
            return [azimuth, elevation], unit, float(rng.uniform(minimum, upper))
    raise SceneSamplingError("当前阵列中心下无法采样满足角距、墙距和距离的声源")


def _check_points(room, points, wall):
    """复核麦克风和声源位于房间内且满足墙距。"""
    tolerance = 1e-10
    if (np.any(points <= 0) or np.any(points >= room)
            or np.any(points < wall - tolerance) or np.any(points > room - wall + tolerance)):
        raise SceneSamplingError("采样坐标位于房间外或不满足墙距")


def sample_scene(config, room_rng, geometry_rng, speaker_count, array_positions, include_point_noise):
    """先固定房型，再采样尺寸、混响时间和有序声源。"""
    profiles = config.get("room_profiles")
    if profiles is None:
        room_type = "rectangular"
        bounds, rt60_range, rir_mode = config["room_dimensions"], config["rt60"], config["rir_mode"]
    else:
        probabilities = [profile["probability"] for profile in profiles.values()]
        room_type = str(room_rng.choice(list(profiles), p=probabilities))
        profile = profiles[room_type]
        bounds, rt60_range, rir_mode = profile["dimensions"], profile["rt60"], profile["rir_mode"]
    dimensions = np.asarray(bounds, dtype=np.float64)
    rt60_min, rt60_max = rt60_range
    wall = config["min_wall_distance"]
    offsets = placement_offsets(config, array_positions)
    last_error = None
    for _ in range(config["scene_max_trials"]):
        room = room_rng.uniform(dimensions[:, 0], dimensions[:, 1])
        rt60_lower = max(rt60_min, minimum_rt60(room, config["sound_speed"]))
        if rt60_lower > rt60_max:
            last_error = SceneSamplingError("抽取的房间尺寸不能实现 RT60 上界")
            continue
        rt60 = float(room_rng.uniform(rt60_lower, rt60_max))
        lower, upper = center_bounds(room, offsets, config)
        if np.any(lower > upper):
            last_error = SceneSamplingError("抽取的房间无法容纳阵列并满足墙距和参考高度")
            continue
        center = geometry_rng.uniform(lower, upper)
        directions, units, distances = [], [], []
        noise_direction = noise_distance = noise_position = None
        try:
            _check_points(room, center + offsets, wall)
            for _ in range(speaker_count):
                direction, unit, distance = _sample_emitter(
                    config, geometry_rng, room, center, units, config["speaker_distance"],
                )
                directions.append(direction)
                units.append(unit)
                distances.append(distance)
            speaker_positions = center + np.asarray(units) * np.asarray(distances)[:, None]
            _check_points(room, speaker_positions, wall)
            if include_point_noise:
                noise_direction, noise_unit, noise_distance = _sample_emitter(
                    config, geometry_rng, room, center, (), config["noise_distance"],
                )
                noise_position = center + noise_unit * noise_distance
                _check_points(room, noise_position, wall)
        except SceneSamplingError as error:
            last_error = error
            continue

        return {
            "room_dimensions": room.tolist(),
            "rt60_requested_s": rt60,
            "array_center_m": center.tolist(),
            "microphone_positions_m": (center + array_positions).tolist(),
            "speaker_positions_m": speaker_positions.tolist(),
            "noise_position_m": None if noise_position is None else noise_position.tolist(),
            "speaker_doas_deg": directions,
            "speaker_distances_m": distances,
            "noise_doa_deg": noise_direction,
            "noise_distance_m": noise_distance,
            "room_type": room_type,
            "rir_mode": rir_mode,
        }
    raise SceneSamplingError(f"房型 {room_type} 的房间与摆位采样耗尽：{last_error}") from last_error
