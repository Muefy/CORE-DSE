"""定义阵列坐标、方向约定及房间可行域，供各场景策略共享。"""

import math

import numpy as np


class SceneSamplingError(RuntimeError):
    """表示当前随机场景在有限次尝试内无法满足几何条件。"""


def get_array_positions(config):
    """返回相对阵列参考原点的麦克风坐标，形状为[C,3]，单位为米。"""
    array_type = config["array_type"]
    if array_type == "circular_6ch":
        positions = np.array([
            [31.177, 18.0, 0.0], [31.177, -18.0, 0.0], [0.0, -36.0, 0.0],
            [-31.177, -18.0, 0.0], [-31.177, 18.0, 0.0], [0.0, 36.0, 0.0],
        ], dtype=np.float64) / 1000.0
    elif array_type == "rectangular_8ch":
        positions = np.array([
            [68.25, 22.75, 0.0], [22.75, 22.75, 0.0], [-22.75, 22.75, 0.0],
            [-68.25, 22.75, 0.0], [-68.25, -22.75, 0.0], [-22.75, -22.75, 0.0],
            [22.75, -22.75, 0.0], [68.25, -22.75, 0.0],
        ], dtype=np.float64) / 1000.0
    elif array_type == "custom":
        positions = np.asarray(config["microphone_positions_m"], dtype=np.float64)
    else:
        raise ValueError(f"未知阵列类型：{array_type}")
    validate_array(positions)
    return positions.copy()


def validate_array(positions):
    """校验实际麦克风坐标，拒绝空阵列、非有限坐标及重复通道位置。"""
    positions = np.asarray(positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3 or positions.shape[0] < 1:
        raise ValueError("麦克风坐标必须为非空的[C,3]数组")
    if not np.isfinite(positions).all():
        raise ValueError("麦克风坐标含非有限数值")
    if len(np.unique(positions, axis=0)) != len(positions):
        raise ValueError("麦克风坐标不能重复")


def checked_range(value, name, positive=False):
    """读取有限且有序的闭区间，必要时要求下界为正。"""
    values = np.asarray(value, dtype=np.float64)
    if values.shape != (2,) or not np.isfinite(values).all() or values[1] < values[0]:
        raise ValueError(f"{name}必须是有限且有序的[下界,上界]")
    if positive and values[0] <= 0:
        raise ValueError(f"{name}的下界必须为正")
    return values


def validate_scene_inputs(config, speaker_count, array_positions):
    """在抽样前检查公共场景参数，将配置错误与随机失败区分。"""
    validate_array(array_positions)
    if isinstance(speaker_count, bool) or int(speaker_count) != speaker_count or speaker_count < 1:
        raise ValueError("speaker_count必须为正整数")
    for name in ("scene_max_trials", "direction_max_trials"):
        if isinstance(config[name], bool) or int(config[name]) != config[name] or config[name] < 1:
            raise ValueError(f"{name}必须为正整数")
    wall = float(config["min_wall_distance"])
    speed = float(config["sound_speed"])
    angle = float(config["min_speaker_angle_deg"])
    if not np.isfinite(wall) or wall < 0 or not np.isfinite(speed) or speed <= 0:
        raise ValueError("墙距必须非负，声速必须为有限正数")
    if not np.isfinite(angle) or not 0 <= angle < 180:
        raise ValueError("min_speaker_angle_deg必须处于[0,180)")
    checked_range(config["speaker_distance"], "speaker_distance", positive=True)
    checked_range(config["noise_distance"], "noise_distance", positive=True)
    checked_range(config["array_height"], "array_height")
    elevation = checked_range(config["elevation_deg"], "elevation_deg")
    if elevation[0] < -90 or elevation[1] > 90:
        raise ValueError("俯仰角范围必须处于[-90,90]")


def validate_scene_feasibility(config, speaker_count, array_positions):
    """前置拒绝角距、阵列、墙距、高度及距离范围明显无解的配置。"""
    validate_scene_inputs(config, speaker_count, array_positions)
    angle = float(config["min_speaker_angle_deg"])
    scenario = config["scenario"]
    if speaker_count > 1:
        if scenario in ("normal", "hard") and speaker_count * angle >= 360:
            raise ValueError("说话人数与最小方位角间隔不相容")
        if scenario == "hard" and (speaker_count - 1) * angle >= np.ptp(config["elevation_deg"]):
            raise ValueError("Hard说话人数与独立俯仰角间隔不相容")
        if scenario == "harder" and 1 + (speaker_count - 1) * math.cos(math.radians(angle)) < -1e-10:
            raise ValueError("说话人数与球面最小角距不相容")
    offsets = np.asarray(array_positions, dtype=np.float64)
    wall = float(config["min_wall_distance"])
    profiles = ([(name, value) for name, value in config["room_profiles"].items()
                 if value["probability"] > 0] if scenario == "harder" else [("rectangular", config)])
    for name, profile in profiles:
        dimensions = np.asarray(profile["dimensions" if scenario == "harder" else "room_dimensions"])
        smallest, largest = dimensions[:, 0], dimensions[:, 1]
        surface = 2 * (smallest[0] * smallest[1] + smallest[0] * smallest[2] + smallest[1] * smallest[2])
        minimum_rt60 = 0.163 * 343.0 / config["sound_speed"] * np.prod(smallest) / surface
        if minimum_rt60 > profile["rt60"][1]:
            raise ValueError(f"房型{name}的全部尺寸均不能满足RT60上界")
        candidates = [largest]
        if scenario == "harder":
            candidates.append(largest[[1, 0, 2]])
        possible = False
        for room in candidates:
            lower = wall - offsets.min(axis=0)
            upper = room - wall - offsets.max(axis=0)
            lower[2] = max(lower[2], config["array_height"][0])
            upper[2] = min(upper[2], config["array_height"][1])
            if scenario == "normal":
                lower[2] = max(lower[2], wall)
                upper[2] = min(upper[2], room[2] - wall)
            if np.any(upper < lower):
                continue
            fixed = upper == lower
            if np.any(fixed & ((lower + offsets.min(axis=0) <= 0)
                               | (upper + offsets.max(axis=0) >= room))):
                continue
            farthest = np.maximum(np.abs(wall - upper), np.abs(room - wall - lower))
            nearest = np.maximum.reduce([wall - upper, lower - (room - wall), np.zeros(3)])
            if scenario == "normal":
                farthest, nearest = farthest[:2], nearest[:2]
            ranges = [config["speaker_distance"]]
            if config["diffuse_probability"] < 1:
                ranges.append(config["noise_distance"])
            if any(bounds[0] > np.linalg.norm(farthest) or bounds[1] < np.linalg.norm(nearest)
                   for bounds in ranges):
                continue
            possible = True
            break
        if not possible:
            raise ValueError(f"房型{name}的阵列、墙距、高度或声源距离范围明显无解")


def sample_room_parameters(config, rng, profile=None):
    """采样房间尺寸和可实现的请求RT60，保留默认的旧Sabine下界。"""
    settings = config if profile is None else profile
    dimensions_key = "room_dimensions" if profile is None else "dimensions"
    dimensions = np.asarray(settings[dimensions_key], dtype=np.float64)
    if dimensions.shape != (3, 2):
        raise ValueError(f"{dimensions_key}必须为三个尺寸区间")
    for axis in dimensions:
        checked_range(axis, dimensions_key, positive=True)
    rt60_range = checked_range(settings["rt60"], "rt60", positive=True)
    smallest = dimensions[:, 0]
    minimum_surface = 2.0 * (smallest[0] * smallest[1] + smallest[0] * smallest[2]
                             + smallest[1] * smallest[2])
    minimum_rt60 = (0.163 * 343.0 / float(config["sound_speed"])
                    * np.prod(smallest) / minimum_surface)
    if minimum_rt60 > rt60_range[1]:
        raise ValueError("全部允许房间尺寸均不能满足RT60上界")
    room = np.array([rng.uniform(*axis) for axis in dimensions], dtype=np.float64)
    if profile is not None and rng.uniform() >= 0.5:
        room[[0, 1]] = room[[1, 0]]
    volume = float(np.prod(room))
    surface = float(2.0 * (room[0] * room[1] + room[0] * room[2] + room[1] * room[2]))
    lower = max(0.163 * 343.0 / float(config["sound_speed"]) * volume / surface, rt60_range[0])
    if lower > rt60_range[1]:
        raise SceneSamplingError("当前房间尺寸不能满足配置的RT60范围")
    return room, float(rng.uniform(lower, rt60_range[1]))


def direction_to_unit(azimuth_deg, elevation_deg):
    """将方位角和俯仰角转换为单位方向，方位零度指向正Y轴。"""
    azimuth = math.radians(float(azimuth_deg))
    elevation = math.radians(float(elevation_deg))
    return np.array([
        math.cos(elevation) * math.sin(azimuth),
        math.cos(elevation) * math.cos(azimuth),
        math.sin(elevation),
    ], dtype=np.float64)


def circular_angle_distance(first, second):
    """返回两个方位角之间不超过180度的最小圆周距离。"""
    return abs((float(first) - float(second) + 180.0) % 360.0 - 180.0)


def spherical_angle_distance(first, second):
    """返回两个三维方向的真实球面夹角。"""
    dot = np.dot(direction_to_unit(*first), direction_to_unit(*second))
    return math.degrees(math.acos(float(np.clip(dot, -1.0, 1.0))))


def uniform_sphere_direction(config, rng):
    """在配置俯仰范围内按球面面积均匀采样方向。"""
    low, high = checked_range(config["elevation_deg"], "elevation_deg")
    sine = rng.uniform(math.sin(math.radians(low)), math.sin(math.radians(high)))
    return [float(rng.uniform(0.0, 360.0)), math.degrees(math.asin(float(sine)))]


def sample_center(room, offsets, config, rng, emitter_offsets=None):
    """采样同时满足全部麦克风、声源墙距和阵列参考高度的中心。"""
    all_offsets = np.asarray(offsets, dtype=np.float64)
    if emitter_offsets is not None:
        all_offsets = np.concatenate([all_offsets, np.asarray(emitter_offsets)], axis=0)
    wall = float(config["min_wall_distance"])
    lower = wall - all_offsets.min(axis=0)
    upper = np.asarray(room) - wall - all_offsets.max(axis=0)
    height = checked_range(config["array_height"], "array_height")
    lower[2] = max(lower[2], height[0])
    upper[2] = min(upper[2], height[1])
    if np.any(upper < lower):
        raise SceneSamplingError("当前房间不能容纳阵列、声源和指定墙距")
    return np.asarray(rng.uniform(lower, upper), dtype=np.float64)


def legal_distance(room, center, unit, wall):
    """计算指定方向上保持声源墙距所允许的最大距离。"""
    limits = []
    for axis in range(3):
        if unit[axis] > 1e-12:
            limits.append((room[axis] - wall - center[axis]) / unit[axis])
        elif unit[axis] < -1e-12:
            limits.append((center[axis] - wall) / -unit[axis])
    return float(min(limits)) if limits else float("inf")


def build_scene(room, rt60, center, array_positions, directions, distances,
                noise_direction, noise_distance, room_type, config):
    """生成统一场景记录，并复核所有实际麦克风和声源的墙距。"""
    speaker_offsets = [direction_to_unit(*doa) * distance for doa, distance in zip(directions, distances)]
    microphones = np.asarray(center)[None, :] + np.asarray(array_positions)
    speakers = np.asarray(center)[None, :] + np.asarray(speaker_offsets)
    noise_position = (None if noise_direction is None else
                      np.asarray(center) + direction_to_unit(*noise_direction) * noise_distance)
    wall = float(config["min_wall_distance"])
    tolerance = 1e-10
    point_positions = [microphones, speakers]
    if noise_position is not None:
        point_positions.append(noise_position[None, :])
    for positions in point_positions:
        if (np.any(positions < wall - tolerance)
                or np.any(positions > np.asarray(room) - wall + tolerance)
                or np.any(positions <= 0) or np.any(positions >= np.asarray(room))):
            raise SceneSamplingError("实际麦克风或声源不满足墙距")
    return {
        "room_dimensions": np.asarray(room).tolist(),
        "rt60_requested_s": float(rt60),
        "array_center_m": np.asarray(center).tolist(),
        "microphone_positions_m": microphones.tolist(),
        "speaker_positions_m": speakers.tolist(),
        "noise_position_m": None if noise_position is None else noise_position.tolist(),
        "speaker_doas_deg": [[float(az) % 360.0, float(el)] for az, el in directions],
        "speaker_distances_m": [float(value) for value in distances],
        "noise_doa_deg": None if noise_direction is None else [float(noise_direction[0]) % 360.0, float(noise_direction[1])],
        "noise_distance_m": None if noise_distance is None else float(noise_distance),
        "room_type": str(room_type),
    }
