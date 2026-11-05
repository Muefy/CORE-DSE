"""校验扁平合成参数和逐划分覆盖，分别管理说话人及点噪声距离。"""

import copy
import math
import numbers
from pathlib import Path

import soundfile as sf

from data_synthesis.scene.array_geometry import get_array_positions, validate_scene_feasibility


SPLITS = ("train", "valid", "test")
SCENARIOS = ("normal", "hard", "harder")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
GLOBAL_FIELDS = {
    "librispeech_root", "train_csvs", "valid_csv", "test_csv", "noise_root",
    "noise_split_ratios", "sample_rate", "seed", "save_root", "splits",
    "sample_counts", "split_overrides", "scenario",
}


def _defaults(scenario):
    """提供三个入口共同使用的完整默认值，方案差异仍在入口中显式展示。"""
    corpus = "/data/ssd1/wentao.hua/DataSet/LibriSpeech"
    config = {
        "librispeech_root": corpus,
        "train_csvs": [f"{corpus}/metadata/LibriSpeech/train-clean-100.csv", f"{corpus}/metadata/LibriSpeech/train-clean-360.csv"],
        "valid_csv": f"{corpus}/metadata/LibriSpeech/dev-clean.csv",
        "test_csv": f"{corpus}/metadata/LibriSpeech/test-clean.csv",
        "noise_root": "/data/ssd1/wentao.hua/DataSet/DNS3_Noise",
        "save_root": f"/data/ssd1/wentao.hua/DataSet/CORE_DSE_Synthesis/{scenario.capitalize()}",
        "splits": list(SPLITS),
        "sample_counts": {"train": 100000 if scenario == "harder" else 60000, "valid": 1000, "test": 1000},
        "sample_rate": 16000, "duration": 10.0, "seed": 0,
        "num_workers": 32, "threads_per_worker": 1,
        "array_type": "rectangular_8ch" if scenario == "harder" else "circular_6ch",
        "microphone_positions_m": None,
        "speaker_count": 2 if scenario == "normal" else [1, 5 if scenario == "harder" else 4],
        "speaker_probabilities": [0.05, 0.25, 0.25, 0.25, 0.20] if scenario == "harder" else None,
        "target_type": "early", "early_ms": 50.0, "significant_threshold": 1e-4,
        "noise_split_ratios": [0.8, 0.1, 0.1],
        "snr_db": [-15.0, 5.0] if scenario == "harder" else [-10.0, 5.0],
        "sir_db": [-10.0, 10.0] if scenario == "harder" else [-5.0, 5.0],
        "rms_dbfs": [-35.0, -15.0], "peak_limit": 0.9, "wav_subtype": "PCM_16",
        "room_dimensions": [[3.0, 10.0], [3.0, 10.0], [2.5, 3.0]], "rt60": [0.1, 0.4],
        "room_profiles": {}, "min_wall_distance": 0.5,
        "speaker_distance": [0.5, 5.0] if scenario == "harder" else [0.5, 3.0],
        "noise_distance": [0.5, 5.0] if scenario == "harder" else [0.5, 3.0],
        "array_height": [0.8, 2.0],
        "min_speaker_angle_deg": 30.0 if scenario == "normal" else (5.0 if scenario == "harder" else 10.0),
        "elevation_deg": [0.0, 0.0] if scenario == "normal" else [-90.0, 90.0],
        "diffuse_probability": 0.0 if scenario == "normal" else 0.1,
        "sound_speed": 343.0, "hybrid_max_order": 3,
        "scene_max_trials": 25, "direction_max_trials": 2000, "sample_max_retries": 10,
        "split_overrides": {"valid": {"rms_dbfs": -25.0}, "test": {"rms_dbfs": -25.0}},
    }
    if scenario == "harder":
        config["room_profiles"] = {
            "small": {"probability": 1.0 / 3.0, "dimensions": [[3.0, 6.0], [3.0, 5.0], [2.4, 3.5]], "rt60": [0.1, 0.35]},
            "medium": {"probability": 1.0 / 3.0, "dimensions": [[5.0, 10.0], [4.0, 8.0], [2.5, 4.0]], "rt60": [0.25, 0.65]},
            "large": {"probability": 1.0 / 3.0, "dimensions": [[8.0, 15.0], [6.0, 10.0], [3.0, 6.0]], "rt60": [0.45, 1.0]},
        }
    return config


def _plain(value, name="args"):
    """把路径及数值转成可写入严格 JSON 的独立对象。"""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError(f"{name} 不允许 NaN 或无穷大")
        return result
    if isinstance(value, (list, tuple)):
        return [_plain(item, f"{name}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError(f"{name} 的键必须为字符串")
        return {key: _plain(item, f"{name}.{key}") for key, item in value.items()}
    raise TypeError(f"{name} 包含不支持的配置类型 {type(value).__name__}")


def _integer(value, name, minimum=1):
    """检查整数参数，避免布尔值被当成进程数或样本数。"""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} 必须为不小于 {minimum} 的整数，当前为 {value!r}")
    return value


def _number(value, name, minimum=None, maximum=None, strict_minimum=False):
    """检查有限实数及可选上下限。"""
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
        raise ValueError(f"{name} 必须为有限实数，当前为 {value!r}")
    result = float(value)
    if minimum is not None and (result < minimum or (strict_minimum and result == minimum)):
        raise ValueError(f"{name} 超出下限：{result}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{name} 超出上限：{result}")
    return result


def _pair(value, name, minimum=None, maximum=None, positive=False):
    """检查包含下界和上界的闭区间，允许两端相等表示固定值。"""
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{name} 必须是 [下界, 上界]")
    result = [_number(item, name, minimum, maximum, positive) for item in value]
    if result[0] > result[1]:
        raise ValueError(f"{name} 的下界不能大于上界")
    return result


def _level(value, name, maximum=None):
    """检查可使用固定值或随机区间的电平参数。"""
    if isinstance(value, list):
        return _pair(value, name, maximum=maximum)
    return _number(value, name, maximum=maximum)


def _dimensions(value, name):
    """检查房间三个方向的尺寸采样范围。"""
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{name} 必须包含长、宽、高三个区间")
    return [_pair(pair, f"{name}[{index}]", minimum=0.0, positive=True) for index, pair in enumerate(value)]


def _probabilities(value, length, name):
    """检查概率分布并消除浮点加和误差。"""
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{name} 必须包含 {length} 个概率")
    result = [_number(item, name, minimum=0.0, maximum=1.0) for item in value]
    total = sum(result)
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError(f"{name} 概率之和必须为 1，当前为 {total}")
    return [item / total for item in result]


def _validate_effective(config):
    """检查一个划分实际使用的声学、来源及输出参数。"""
    for key in ("sample_rate", "num_workers", "threads_per_worker", "scene_max_trials", "direction_max_trials", "sample_max_retries"):
        config[key] = _integer(config[key], key)
    config["seed"] = _integer(config["seed"], "seed", minimum=0)
    config["hybrid_max_order"] = _integer(config["hybrid_max_order"], "hybrid_max_order", minimum=0)
    config["duration"] = _number(config["duration"], "duration", minimum=0.0, strict_minimum=True)
    if round(config["duration"] * config["sample_rate"]) < 1:
        raise ValueError("duration 与 sample_rate 对应的采样点数必须大于 0")
    if config["array_type"] not in ("circular_6ch", "rectangular_8ch", "custom"):
        raise ValueError("array_type 必须为 circular_6ch、rectangular_8ch 或 custom")
    positions = config["microphone_positions_m"]
    if config["array_type"] == "custom":
        if not isinstance(positions, list) or not positions:
            raise ValueError("custom 阵列必须提供 microphone_positions_m")
        for index, position in enumerate(positions):
            if not isinstance(position, list) or len(position) != 3:
                raise ValueError(f"第 {index} 个麦克风必须提供 [x,y,z] 坐标")
            positions[index] = [_number(value, "microphone_positions_m") for value in position]
        if len({tuple(position) for position in positions}) != len(positions):
            raise ValueError("自定义阵列不能包含重复的麦克风坐标")
    elif positions is not None:
        raise ValueError("预设阵列不接受 microphone_positions_m，请选择 custom")
    count = config["speaker_count"]
    if isinstance(count, int) and not isinstance(count, bool):
        lower = upper = _integer(count, "speaker_count")
    elif isinstance(count, list) and len(count) == 2:
        lower, upper = [_integer(item, "speaker_count") for item in count]
        if lower > upper:
            raise ValueError("speaker_count 的下界不能大于上界")
    else:
        raise ValueError("speaker_count 必须为正整数或 [最少人数, 最多人数]")
    if config["speaker_probabilities"] is not None:
        config["speaker_probabilities"] = _probabilities(config["speaker_probabilities"], upper - lower + 1, "speaker_probabilities")
    if config["target_type"] not in ("early", "dry"):
        raise ValueError("target_type 必须为 early 或 dry")
    config["early_ms"] = _number(config["early_ms"], "early_ms", minimum=0.0, strict_minimum=True)
    if round(config["early_ms"] * config["sample_rate"] / 1000) < 1:
        raise ValueError("early_ms对应的采样点数必须至少为1")
    config["significant_threshold"] = _number(config["significant_threshold"], "significant_threshold", minimum=0.0, maximum=1.0, strict_minimum=True)
    config["noise_split_ratios"] = _probabilities(config["noise_split_ratios"], 3, "noise_split_ratios")
    for key in ("snr_db", "sir_db"):
        config[key] = _level(config[key], key)
    config["rms_dbfs"] = _level(config["rms_dbfs"], "rms_dbfs", maximum=0.0)
    config["peak_limit"] = _number(config["peak_limit"], "peak_limit", minimum=0.0, maximum=1.0, strict_minimum=True)
    if config["wav_subtype"] not in ("PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE") or not sf.check_format("WAV", config["wav_subtype"]):
        raise ValueError(f"不支持的 WAV 编码：{config['wav_subtype']!r}")
    config["room_dimensions"] = _dimensions(config["room_dimensions"], "room_dimensions")
    config["rt60"] = _pair(config["rt60"], "rt60", minimum=0.0, positive=True)
    profiles = config["room_profiles"]
    if not isinstance(profiles, dict):
        raise ValueError("room_profiles 必须为字典")
    if profiles:
        probabilities = []
        for name, profile in profiles.items():
            if not name or not isinstance(profile, dict) or set(profile) != {"probability", "dimensions", "rt60"}:
                raise ValueError("每个 room_profiles 项必须包含 probability、dimensions、rt60")
            probabilities.append(profile["probability"])
            profile["dimensions"] = _dimensions(profile["dimensions"], f"room_profiles.{name}.dimensions")
            profile["rt60"] = _pair(profile["rt60"], f"room_profiles.{name}.rt60", minimum=0.0, positive=True)
        for profile, probability in zip(profiles.values(), _probabilities(probabilities, len(profiles), "room_profiles")):
            profile["probability"] = probability
    if config["scenario"] == "harder" and not profiles:
        raise ValueError("harder 方案必须提供 room_profiles")
    config["min_wall_distance"] = _number(config["min_wall_distance"], "min_wall_distance", minimum=0.0)
    for key in ("speaker_distance", "noise_distance"):
        config[key] = _pair(config[key], key, minimum=0.0, positive=True)
    config["array_height"] = _pair(config["array_height"], "array_height", minimum=0.0)
    config["min_speaker_angle_deg"] = _number(config["min_speaker_angle_deg"], "min_speaker_angle_deg", minimum=0.0, maximum=180.0)
    if config["min_speaker_angle_deg"] >= 180:
        raise ValueError("min_speaker_angle_deg必须处于[0,180)")
    config["elevation_deg"] = _pair(config["elevation_deg"], "elevation_deg", minimum=-90.0, maximum=90.0)
    if config["scenario"] == "normal" and config["elevation_deg"] != [0.0, 0.0]:
        raise ValueError("normal 是二维场景，elevation_deg 必须为 [0,0]")
    config["diffuse_probability"] = _number(config["diffuse_probability"], "diffuse_probability", minimum=0.0, maximum=1.0)
    config["sound_speed"] = _number(config["sound_speed"], "sound_speed", minimum=0.0, strict_minimum=True)
    validate_scene_feasibility(config, upper, get_array_positions(config))


def validate_args(args, scenario):
    """合并默认值并检查覆盖规则，返回与输入互不共享对象的完整配置。"""
    if scenario not in SCENARIOS:
        raise ValueError(f"未知合成方案：{scenario!r}")
    if not isinstance(args, dict):
        raise TypeError("args 必须为字典")
    supplied = _plain(args)
    config = _defaults(scenario)
    unknown = set(supplied) - set(config)
    if unknown:
        raise ValueError(f"未知合成参数：{sorted(unknown)}")
    for name, value in supplied.items():
        if name == "sample_counts" and isinstance(value, dict):
            config[name].update(value)
        elif name == "split_overrides" and isinstance(value, dict):
            for split, override in value.items():
                if not isinstance(override, dict):
                    raise ValueError(f"split_overrides.{split} 必须为字典")
                config[name].setdefault(split, {}).update(override)
        else:
            config[name] = value
    config["scenario"] = scenario
    if not isinstance(config["splits"], list) or not config["splits"] or len(set(config["splits"])) != len(config["splits"]):
        raise ValueError("splits 必须为不重复的非空划分列表")
    if any(split not in SPLITS for split in config["splits"]):
        raise ValueError("splits 只允许 train、valid、test")
    if not isinstance(config["sample_counts"], dict) or set(config["sample_counts"]) != set(SPLITS):
        raise ValueError("sample_counts 必须分别配置 train、valid、test")
    for split, count in config["sample_counts"].items():
        _integer(count, f"sample_counts.{split}", minimum=1 if split in config["splits"] else 0)
    for key in ("librispeech_root", "noise_root", "save_root", "valid_csv", "test_csv"):
        value = config[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} 必须为非空路径字符串")
        path = Path(value).expanduser()
        config[key] = str(path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve())
    if not isinstance(config["train_csvs"], list) or ("train" in config["splits"] and not config["train_csvs"]):
        raise ValueError("train_csvs 必须为 CSV 路径列表，生成训练集时不能为空")
    resolved_csvs = []
    for value in config["train_csvs"]:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("train_csvs 中存在无效路径")
        path = Path(value).expanduser()
        resolved_csvs.append(str(path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()))
    config["train_csvs"] = resolved_csvs
    overrides = config["split_overrides"]
    if not isinstance(overrides, dict) or any(split not in SPLITS for split in overrides):
        raise ValueError("split_overrides 仅允许 train、valid、test")
    allowed = set(config) - GLOBAL_FIELDS
    for split, override in overrides.items():
        if not isinstance(override, dict) or set(override) - allowed:
            invalid = set(override) - allowed if isinstance(override, dict) else {"非字典"}
            raise ValueError(f"split_overrides.{split} 不能覆盖这些字段：{sorted(invalid)}")
    _validate_effective(config)
    # 即使本次只生成 test，也校验已填写的覆盖内容，但不访问未选中的语料索引。
    for split in SPLITS:
        effective = copy.deepcopy(config)
        effective.update(copy.deepcopy(overrides.get(split, {})))
        _validate_effective(effective)
    return _plain(config)


def resolve_split(config, split):
    """展开一个划分的实际配置，样本数与是否同时生成其他划分无关。"""
    if split not in SPLITS:
        raise ValueError(f"未知数据划分：{split!r}")
    result = copy.deepcopy(config)
    result.update(copy.deepcopy(result.pop("split_overrides", {}).get(split, {})))
    result["split"] = split
    result["num_samples"] = _integer(result["sample_counts"][split], f"sample_counts.{split}")
    _validate_effective(result)
    return _plain(result)
