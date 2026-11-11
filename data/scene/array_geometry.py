"""定义阵列坐标、方向约定与矩形房间的联合可行域。"""

import math

import numpy as np

from data.scene.array_presets import ARRAY_GEOMETRIES_MM, ARRAY_IDS


class SceneSamplingError(RuntimeError):
    """表示场景在有限次尝试内无法满足几何条件。"""


def get_array_positions(config):
    """返回相对参考原点的麦克风坐标，形状为[C,3]，单位为米。"""
    array_id = config["array_id"]
    if array_id not in ARRAY_IDS:
        raise ValueError(f"未知阵列编号：{array_id}")
    if array_id == "custom":
        positions = np.asarray(config["microphone_positions_m"], dtype=np.float64)
    else:
        positions = np.asarray(ARRAY_GEOMETRIES_MM[array_id], dtype=np.float64) / 1000.0
    validate_array(positions)
    return positions.copy()


def validate_array(positions):
    """拒绝空阵列、非有限坐标及重复通道位置。"""
    positions = np.asarray(positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3 or positions.shape[0] < 1:
        raise ValueError("麦克风坐标必须为非空的[C,3]数组")
    if not np.isfinite(positions).all():
        raise ValueError("麦克风坐标含非有限数值")
    if len(np.unique(positions, axis=0)) != len(positions):
        raise ValueError("麦克风坐标不能重复")


def placement_offsets(config, array_positions):
    """返回定位约束使用的坐标，内置阵列共用 A/B 联合坐标。"""
    if config["array_id"] in ("A", "B"):
        positions = np.asarray((*ARRAY_GEOMETRIES_MM["A"], *ARRAY_GEOMETRIES_MM["B"])) / 1000.0
    else:
        positions = np.asarray(array_positions)
    return np.vstack([np.zeros((1, 3)), positions])


def minimum_rt60(room, speed):
    """按 Pyroomacoustics 使用的 Sabine 公式计算完全吸声时的 RT60。"""
    x, y, z = np.asarray(room, dtype=np.float64)
    surface = 2.0 * (x * y + x * z + y * z)
    numerator = 24.0 * np.log(10.0) * np.prod(room)
    denominator = speed * surface
    lower = numerator / denominator
    return float(np.nextafter(lower, np.inf) if denominator * lower < numerator else lower)


def center_bounds(room, offsets, config):
    """计算满足全部麦克风、参考原点墙距和参考高度的中心区间。"""
    wall = config["min_wall_distance"]
    lower = wall - offsets.min(axis=0)
    upper = room - wall - offsets.max(axis=0)
    if wall == 0:
        lower = np.nextafter(lower, np.inf)
        upper = np.nextafter(upper, -np.inf)
    low_height, high_height = config["array_height"]
    lower[2] = max(lower[2], low_height)
    upper[2] = min(upper[2], high_height)
    return lower, upper


def _maximum_reach(room, center_lower, center_upper, config):
    """求允许俯仰范围内从合法阵列中心到声源的最大距离。"""
    wall = config["min_wall_distance"]
    low, high = np.radians(config["elevation_deg"])
    horizontal = np.linalg.norm(np.maximum(center_upper[:2] - wall, room[:2] - wall - center_lower[:2]))
    vertical_reaches = (center_upper[2] - wall, room[2] - wall - center_lower[2])
    reach = 0.0
    for start, end, vertical in ((-high, -low, vertical_reaches[0]), (low, high, vertical_reaches[1])):
        start = max(0.0, start)
        if start > end:
            continue
        angle = np.clip(math.atan2(vertical, horizontal), start, end)
        radial = horizontal / math.cos(angle) if angle < math.pi / 2 else math.inf
        vertical_distance = vertical / math.sin(angle) if angle > 0 else math.inf
        reach = max(reach, min(radial, vertical_distance))
    return reach


def validate_scene_feasibility(config, speaker_count, array_positions):
    """在启动时拒绝墙距、阵列、房间与 RT60 等联合约束无解的配置。"""
    validate_array(array_positions)
    angle = config["min_speaker_angle_deg"]
    if speaker_count > 1 and angle > 0:
        low, high = config["elevation_deg"]
        if low == high:
            elevation = math.radians(low)
            dot = math.sin(elevation) ** 2 + math.cos(elevation) ** 2 * math.cos(2 * math.pi / speaker_count)
            maximum_angle = math.degrees(math.acos(float(np.clip(dot, -1.0, 1.0))))
            if angle >= maximum_angle - 1e-10:
                raise ValueError("说话人数与固定俯仰下的最小角距不相容")
        else:
            pair_maximum = 180.0 - 2 * max(low, -high, 0.0)
            if angle >= pair_maximum or 1 + (speaker_count - 1) * math.cos(math.radians(angle)) <= 0:
                raise ValueError("说话人数与俯仰范围内的最小球面角距不相容")

    offsets = placement_offsets(config, array_positions)
    smallest, largest = np.asarray(config["room_dimensions"], dtype=np.float64).T
    wall = config["min_wall_distance"]
    lower, upper = center_bounds(largest, offsets, config)
    if np.any(upper < lower):
        raise ValueError("指定房间范围无法同时满足阵列、墙距和参考高度")

    # Sabine 下界随各边长单调增加，在能容纳阵列的最小房间处检查。
    smallest_fitting = np.maximum(smallest, lower + wall + offsets.max(axis=0))
    if minimum_rt60(smallest_fitting, config["sound_speed"]) > config["rt60"][1]:
        raise ValueError("能容纳阵列并满足墙距与高度的房间无法实现配置的 RT60 上界")

    reach = _maximum_reach(largest, lower, upper, config)
    distances = ["speaker_distance"]
    if config["diffuse_probability"] < 1:
        distances.append("noise_distance")
    for name in distances:
        if config[name][0] > reach:
            raise ValueError(f"{name} 下界超出房间与俯仰范围允许的最大距离")


def direction_to_unit(azimuth_deg, elevation_deg):
    """将方位和俯仰转换为单位方向，方位零度指向正Y轴。"""
    azimuth = math.radians(azimuth_deg)
    elevation = math.radians(elevation_deg)
    return np.array([
        math.cos(elevation) * math.sin(azimuth),
        math.cos(elevation) * math.cos(azimuth),
        math.sin(elevation),
    ])


def legal_distance(room, center, unit, wall):
    """计算该方向到声源墙距边界的最大距离。"""
    limits = []
    for axis in range(3):
        if unit[axis] > 1e-12:
            limits.append((room[axis] - wall - center[axis]) / unit[axis])
        elif unit[axis] < -1e-12:
            limits.append((center[axis] - wall) / -unit[axis])
    return min(limits)
