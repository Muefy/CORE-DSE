"""读取合成 YAML，校验配套或独立测试命名、分组参数与混合评估配置。"""

import copy
import math
import numbers
import re
from pathlib import Path

import soundfile as sf
import yaml

from data.mixing.target_signal import selected_target_types
from data.scene.array_geometry import ARRAY_IDS, get_array_positions, validate_scene_feasibility
from data.audio.corpus_cache import DEFAULT_CACHE_ROOT


SPLITS = ("train", "valid", "test")
DIMENSIONS = ("2D", "3D")
DEFAULT_MIXTURE_EVAL_MIN_FREE_VRAM_GIB = 12.0
GLOBAL_FIELDS = {
    "librispeech_root", "train_csvs", "valid_csv", "test_csv", "noise_root",
    "noise_split_ratios", "sample_rate", "seed", "save_root", "splits",
    "sample_counts", "split_overrides", "dimension", "word_timestamp_paths",
    "array_id", "microphone_positions_m",
    "mixture_eval_enabled", "mixture_eval_min_free_vram_gib", "mixture_eval_resource_root",
    "mixture_eval_asr", "mixture_eval_metric_batch_size", "mixture_eval_metric_cpu_workers",
    "mixture_eval_metric_prefetch_batches", "corpus_cache_enabled", "corpus_cache_root", "corpus_cache_refresh",
}
CONFIG_SECTIONS = {
    "paths": {"librispeech_root", "noise_root", "save_root"},
    "dataset": {"splits", "sample_rate", "wav_subtype", "noise_split_ratios"},
    "array": {"array_id", "microphone_positions_m", "array_height"},
    "scene": {"name", "dimension", "room_dimensions", "rt60", "room_profiles", "min_wall_distance",
              "speaker_count", "speaker_probabilities", "speaker_distance", "noise_distance",
              "min_speaker_angle_deg", "elevation_deg", "diffuse_probability"},
    "acoustics": {"rir_mode", "target_type", "early_ms", "significant_threshold", "sound_speed", "hybrid_max_order"},
    "mixing": {"snr_db", "sir_db", "rms_dbfs", "peak_limit"},
    "annotation": {"enrollment_count", "enrollment_duration", "word_guard_ms",
                   "target_tail_guard_ms", "max_tail_padding_ms", "speech_max_retries",
                   "noise_max_retries", "enrollment_max_retries"},
    "runtime": {"seed", "num_workers", "threads_per_worker", "scene_max_trials",
                "direction_max_trials", "sample_max_retries", "diffuse_max_retries", "output_max_retries"},
    "evaluation": {"enabled", "min_free_vram_gib", "resource_root", "asr", "metric_batch_size",
                   "metric_cpu_workers", "metric_prefetch_batches"},
    "cache": {"enabled", "root", "refresh"},
}
SPLIT_SECTIONS = {name: fields - GLOBAL_FIELDS for name, fields in CONFIG_SECTIONS.items()}
SPLIT_SECTIONS.pop("evaluation")
SPLIT_SECTIONS.pop("cache")
SPLIT_SECTIONS["paths"] = {"speech_csvs", "word_timestamps"}
SPLIT_SECTIONS["dataset"].update({"sample_count", "duration"})
SPLIT_SECTIONS["scene"].remove("name")
REQUIRED_SPLIT_FIELDS = {"speech_csvs", "word_timestamps", "sample_count", "duration"}


class _SynthesisYamlLoader(yaml.SafeLoader):
    """读取 YAML 映射时拒绝重复键，避免一个设置被另一处静默覆盖。"""

    def construct_mapping(self, node, deep=False):
        """检查同一映射内每个键的唯一性。"""
        if not isinstance(node, yaml.MappingNode):
            return super().construct_mapping(node, deep=deep)
        self.flatten_mapping(node)
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise ValueError(f"配置键必须为字符串：{key_node.start_mark}")
            if key in seen:
                raise ValueError(f"配置键重复：{key!r}，{key_node.start_mark}")
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def _defaults():
    """提供统一场景和标注的默认值。"""
    corpus = "/data/ssd1/wentao.hua/DataSet/LibriSpeech"
    return {
        "librispeech_root": corpus,
        "train_csvs": [f"{corpus}/metadata/LibriSpeech/train-clean-100.csv", f"{corpus}/metadata/LibriSpeech/train-clean-360.csv"],
        "valid_csv": f"{corpus}/metadata/LibriSpeech/dev-clean.csv",
        "test_csv": f"{corpus}/metadata/LibriSpeech/test-clean.csv",
        "noise_root": "/data/ssd1/wentao.hua/DataSet/DNS3_Noise",
        "save_root": "/data/ssd1/yifei.yang/Datasets/SimMC/Synthesis",
        "splits": list(SPLITS),
        "sample_counts": {"train": 100000, "valid": 1000, "test": 1000},
        "sample_rate": 16000, "duration": 10.0, "seed": 10,
        "num_workers": 32, "threads_per_worker": 1,
        "dimension": "3D", "array_id": "B",
        "microphone_positions_m": None,
        "speaker_count": [1, 5], "speaker_probabilities": None,
        "target_type": ["early_reb", "direct"], "early_ms": 50.0, "significant_threshold": 1e-4,
        "noise_split_ratios": [0.8, 0.1, 0.1],
        "snr_db": [-15.0, 5.0], "sir_db": [-10.0, 10.0],
        "rms_dbfs": [-35.0, -15.0], "peak_limit": 0.9, "wav_subtype": "PCM_16",
        "room_dimensions": [[5.0, 10.0], [4.0, 8.0], [2.5, 4.0]],
        "rt60": [0.25, 0.65], "room_profiles": None, "min_wall_distance": 0.5,
        "speaker_distance": [0.5, 5.0], "noise_distance": [0.5, 5.0],
        "array_height": [0.5, 2.0],
        "min_speaker_angle_deg": 5.0, "elevation_deg": None, "diffuse_probability": 0.1,
        "rir_mode": "ism", "sound_speed": 343.0, "hybrid_max_order": 3,
        "scene_max_trials": 25, "direction_max_trials": 2000, "sample_max_retries": 10,
        "diffuse_max_retries": 10, "output_max_retries": 10,
        "split_overrides": {}, "word_timestamp_paths": {},
        "mixture_eval_enabled": True, "mixture_eval_min_free_vram_gib": DEFAULT_MIXTURE_EVAL_MIN_FREE_VRAM_GIB,
        "mixture_eval_resource_root": None,
        "mixture_eval_asr": None, "mixture_eval_metric_batch_size": 8,
        "mixture_eval_metric_cpu_workers": 32, "mixture_eval_metric_prefetch_batches": 2,
        "corpus_cache_enabled": True, "corpus_cache_root": None, "corpus_cache_refresh": False,
        "enrollment_count": 3, "enrollment_duration": 5.0, "word_guard_ms": 10.0,
        "target_tail_guard_ms": 50.0, "max_tail_padding_ms": 250.0, "speech_max_retries": 32,
        "noise_max_retries": 32, "enrollment_max_retries": 32,
    }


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
    """检查概率分布并生成可重复校验的归一化结果。"""
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{name} 必须包含 {length} 个概率")
    result = [_number(item, name, minimum=0.0, maximum=1.0) for item in value]
    total = math.fsum(result)
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError(f"{name} 概率之和必须为 1，当前为 {total}")
    if abs(total - 1.0) > math.ulp(1.0):
        result = [item / total for item in result]
        largest = result.index(max(result))
        result[largest] = 1.0 - math.fsum(result[:largest] + result[largest + 1:])
    return result


def max_sampled_speaker_count(config):
    """从已校验的配置读取实际可抽到的最大说话人数。"""
    count = config["speaker_count"]
    if isinstance(count, int):
        return count
    lower, upper = count
    probabilities = config["speaker_probabilities"]
    if probabilities is None:
        return upper
    return lower + max(index for index, probability in enumerate(probabilities) if probability > 0)


def _validate_rooms(config, speaker_count, positions):
    """校验单房间设置或各房型的抽样权重、声学参数及几何可行性。"""
    profiles = config["room_profiles"]
    if profiles is None:
        if config["rir_mode"] not in ("ism", "hybrid"):
            raise ValueError("rir_mode 必须为 ism 或 hybrid")
        config["room_dimensions"] = _dimensions(config["room_dimensions"], "room_dimensions")
        config["rt60"] = _pair(config["rt60"], "rt60", minimum=0.0, positive=True)
        validate_scene_feasibility(config, speaker_count, positions)
        return
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError("room_profiles 必须是非空房型映射或 null")
    if any(config[key] is not None for key in ("room_dimensions", "rt60", "rir_mode")):
        raise ValueError("启用 room_profiles 时，room_dimensions、rt60 和 rir_mode 必须为 null")
    fields = {"probability", "dimensions", "rt60", "rir_mode"}
    for name, profile in profiles.items():
        label = f"room_profiles.{name}"
        if not name.strip() or not isinstance(profile, dict) or set(profile) != fields:
            raise ValueError(f"{label} 必须定义 probability、dimensions、rt60 和 rir_mode")
        profile["dimensions"] = _dimensions(profile["dimensions"], f"{label}.dimensions")
        profile["rt60"] = _pair(profile["rt60"], f"{label}.rt60", minimum=0.0, positive=True)
        if profile["rir_mode"] not in ("ism", "hybrid"):
            raise ValueError(f"{label}.rir_mode 必须为 ism 或 hybrid")
    probabilities = _probabilities(
        [profile["probability"] for profile in profiles.values()], len(profiles), "room_profiles",
    )
    for (name, profile), probability in zip(profiles.items(), probabilities):
        profile["probability"] = probability
        if probability > 0:
            try:
                validate_scene_feasibility(
                    {**config, "room_dimensions": profile["dimensions"], "rt60": profile["rt60"]},
                    speaker_count, positions,
                )
            except ValueError as error:
                raise ValueError(f"room_profiles.{name} 不可用：{error}") from error


def _validate_effective(config):
    """检查一个划分实际使用的声学、来源及输出参数。"""
    if config["dimension"] not in DIMENSIONS:
        raise ValueError("dimension 必须为 2D 或 3D")
    for key in ("sample_rate", "num_workers", "threads_per_worker", "scene_max_trials", "direction_max_trials",
                "sample_max_retries", "diffuse_max_retries", "output_max_retries"):
        config[key] = _integer(config[key], key)
    config["seed"] = _integer(config["seed"], "seed", minimum=0)
    config["hybrid_max_order"] = _integer(config["hybrid_max_order"], "hybrid_max_order", minimum=0)
    config["duration"] = _number(config["duration"], "duration", minimum=0.0, strict_minimum=True)
    if round(config["duration"] * config["sample_rate"]) < 1:
        raise ValueError("duration 与 sample_rate 对应的采样点数必须大于 0")
    if config["array_id"] not in ARRAY_IDS:
        raise ValueError(f"array_id 必须为 {'、'.join(ARRAY_IDS)}")
    positions = config["microphone_positions_m"]
    if config["array_id"] == "custom":
        if not isinstance(positions, list) or not positions:
            raise ValueError("custom 阵列必须提供 microphone_positions_m")
        for index, position in enumerate(positions):
            if not isinstance(position, list) or len(position) != 3:
                raise ValueError(f"第 {index} 个麦克风必须提供 [x,y,z] 坐标")
            positions[index] = [_number(value, "microphone_positions_m") for value in position]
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
        config["speaker_probabilities"] = _probabilities(
            config["speaker_probabilities"], upper - lower + 1, "speaker_probabilities",
        )
    max_sampled_count = max_sampled_speaker_count(config)
    selected_target_types(config["target_type"])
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
    config["min_wall_distance"] = _number(config["min_wall_distance"], "min_wall_distance", minimum=0.0)
    for key in ("speaker_distance", "noise_distance"):
        config[key] = _pair(config[key], key, minimum=0.0, positive=True)
    config["array_height"] = _pair(config["array_height"], "array_height", minimum=0.0)
    config["min_speaker_angle_deg"] = _number(config["min_speaker_angle_deg"], "min_speaker_angle_deg", minimum=0.0, maximum=180.0)
    if config["min_speaker_angle_deg"] >= 180:
        raise ValueError("min_speaker_angle_deg必须处于[0,180)")
    if config["elevation_deg"] is None:
        config["elevation_deg"] = [0.0, 0.0] if config["dimension"] == "2D" else [-90.0, 90.0]
    config["elevation_deg"] = _pair(config["elevation_deg"], "elevation_deg", minimum=-90.0, maximum=90.0)
    if config["dimension"] == "2D" and config["elevation_deg"] != [0.0, 0.0]:
        raise ValueError("二维摆位的 elevation_deg 必须为 [0,0] 或 null")
    if (max_sampled_count > 1 and config["min_speaker_angle_deg"] > 0
            and config["elevation_deg"] in ([-90.0, -90.0], [90.0, 90.0])):
        raise ValueError("俯仰角固定在球极时，多个说话人无法满足正的最小球面夹角")
    config["diffuse_probability"] = _number(config["diffuse_probability"], "diffuse_probability", minimum=0.0, maximum=1.0)
    config["sound_speed"] = _number(config["sound_speed"], "sound_speed", minimum=0.0, strict_minimum=True)
    _validate_annotation(config)
    _validate_rooms(config, max_sampled_count, get_array_positions(config))


def _validate_annotation(config):
    """检查注册数量和词级保护区是否能容纳完整词。"""
    for key in ("enrollment_count", "speech_max_retries", "noise_max_retries", "enrollment_max_retries"):
        config[key] = _integer(config[key], key)
    config["enrollment_duration"] = _number(
        config["enrollment_duration"], "enrollment_duration", minimum=0.0, strict_minimum=True,
    )
    for key in ("word_guard_ms", "target_tail_guard_ms", "max_tail_padding_ms"):
        config[key] = _number(config[key], key, minimum=0.0)
    rate = config["sample_rate"]
    guard = round(config["word_guard_ms"] * rate / 1000)
    tail_guard = round(config["target_tail_guard_ms"] * rate / 1000)
    if round(config["enrollment_duration"] * rate) <= 2 * guard:
        raise ValueError("enrollment_duration 必须能容纳完整词及首尾保护区")
    if round(config["duration"] * rate) <= guard + max(guard, tail_guard):
        raise ValueError("duration 必须能容纳完整词及词级保护区")


def _path(value, name, base):
    """读取非空路径，并将相对路径锚定到指定目录。"""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} 必须为非空路径字符串")
    return str((base / Path(value).expanduser()).resolve())


def dataset_suffix(dimension, array_id):
    """生成数据集目录的维度和阵列后缀。"""
    array_name = "Custom" if array_id == "custom" else array_id
    return f"_{dimension}_Array{array_name}"


def _output_directory(config, base):
    """识别独立 Test 特点名称，以及既有维度阵列后缀和临时目录。"""
    value = config["save_root"]
    if not isinstance(value, str) or not value.strip():
        raise ValueError("save_root 必须为非空路径字符串")
    root = base / Path(value).expanduser()
    suffix = dataset_suffix(config["dimension"], config["array_id"])
    if not root.name:
        raise ValueError("save_root 必须包含数据集基名")
    root = root.parent.resolve() / root.name
    dataset_name = root.name.removesuffix("_tmp")
    test_name = re.fullmatch(r"Test_(2D|3D)_Array(A|B|C|D|E|Custom)_(.+)", dataset_name)
    if test_name:
        expected_array = "Custom" if config["array_id"] == "custom" else config["array_id"]
        if test_name.group(1) != config["dimension"] or test_name.group(2) != expected_array:
            raise ValueError(f"独立测试集名称与维度或阵列冲突：{root.name}")
        return str(root)
    if dataset_name.endswith(suffix):
        return str(root)
    if any(dataset_name.endswith(dataset_suffix(dimension, array)) for dimension in DIMENSIONS for array in ARRAY_IDS):
        raise ValueError(f"save_root 后缀与生效的维度或阵列冲突：{root.name}，应使用基名或 {suffix}")
    return str(root.with_name(root.name + suffix))


def _validate_splits(splits):
    """检查启用的划分名称及顺序表。"""
    if (not isinstance(splits, list) or not splits or any(split not in SPLITS for split in splits)
            or len(set(splits)) != len(splits)):
        raise ValueError("splits 必须为 train、valid、test 中不重复的非空划分列表")


def _validate_config(document, path_base):
    """合并默认值，校验已选划分，并确定最终输出目录。"""
    supplied = _plain(document)
    config = _defaults()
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
    splits = config["splits"]
    _validate_splits(splits)
    if not isinstance(config["sample_counts"], dict) or set(config["sample_counts"]) != set(SPLITS):
        raise ValueError("sample_counts 必须分别配置 train、valid、test")
    for split, count in config["sample_counts"].items():
        _integer(count, f"sample_counts.{split}", minimum=1 if split in config["splits"] else 0)
    path_base = Path(path_base)
    for key in ("librispeech_root", "noise_root", "valid_csv", "test_csv"):
        config[key] = _path(config[key], key, path_base)
    for key in ("enabled", "refresh"):
        if type(config[f"corpus_cache_{key}"]) is not bool:
            raise ValueError(f"cache.{key} 必须为布尔值")
    config["corpus_cache_root"] = _path(config["corpus_cache_root"] or DEFAULT_CACHE_ROOT, "cache.root", path_base)
    if type(config["mixture_eval_enabled"]) is not bool:
        raise ValueError("evaluation.enabled 必须为布尔值")
    config["mixture_eval_min_free_vram_gib"] = _number(
        config["mixture_eval_min_free_vram_gib"], "evaluation.min_free_vram_gib",
        minimum=0.0, strict_minimum=True,
    )
    resource_root = config["mixture_eval_resource_root"]
    if resource_root is None:
        resource_root = str(Path(__file__).resolve().parents[2] / "utils" / "evaluation" / "pretrained")
    config["mixture_eval_resource_root"] = _path(resource_root, "evaluation.resource_root", path_base)
    from utils.evaluation.asr_config import normalize_asr_config
    config["mixture_eval_asr"] = normalize_asr_config(config["mixture_eval_asr"])
    config["mixture_eval_metric_batch_size"] = _integer(
        config["mixture_eval_metric_batch_size"], "evaluation.metric_batch_size",
    )
    for key in ("metric_cpu_workers", "metric_prefetch_batches"):
        config[f"mixture_eval_{key}"] = _integer(config[f"mixture_eval_{key}"], f"evaluation.{key}")
    if not isinstance(config["train_csvs"], list) or ("train" in config["splits"] and not config["train_csvs"]):
        raise ValueError("train_csvs 必须为 CSV 路径列表，生成训练集时不能为空")
    config["train_csvs"] = [_path(value, "train_csvs", path_base) for value in config["train_csvs"]]
    timestamp_paths = config["word_timestamp_paths"]
    if not isinstance(timestamp_paths, dict) or set(timestamp_paths) - set(SPLITS):
        raise ValueError("word_timestamp_paths 只允许 train、valid、test 三个划分的 JSONL 路径")
    if set(splits) - set(timestamp_paths):
        raise ValueError(f"选中划分缺少词级时间戳文件：{sorted(set(splits) - set(timestamp_paths))}")
    config["word_timestamp_paths"] = {
        split: _path(value, f"word_timestamp_paths.{split}", path_base) for split, value in timestamp_paths.items()
    }
    overrides = config["split_overrides"]
    if not isinstance(overrides, dict) or any(split not in SPLITS for split in overrides):
        raise ValueError("split_overrides 仅允许 train、valid、test")
    allowed = set(config) - GLOBAL_FIELDS
    for split, override in overrides.items():
        if not isinstance(override, dict) or set(override) - allowed:
            invalid = set(override) - allowed if isinstance(override, dict) else {"非字典"}
            raise ValueError(f"split_overrides.{split} 不能覆盖这些字段：{sorted(invalid)}")
    for split in splits:
        resolve_split(config, split)
    config["save_root"] = _output_directory(config, path_base)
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


def _flatten_sections(document, label, allowed):
    """将分组 YAML 展开为扁平参数，并检查各字段所属的分组。"""
    if not isinstance(document, dict):
        raise ValueError(f"{label} 必须为分组字典")
    result = {}
    for name, section in document.items():
        if name not in allowed:
            raise ValueError(f"{label} 含未知分组：{name}")
        if not isinstance(section, dict):
            raise ValueError(f"{label}.{name} 必须为字典")
        unknown = set(section) - allowed[name]
        if unknown:
            raise ValueError(f"{label}.{name} 含未知字段：{sorted(unknown)}")
        result.update(section)
    return result


def _expand_save_root(value, scene_name):
    """将输出路径末级的场景名引用替换为单个目录名。"""
    if not isinstance(value, str) or "${" not in value:
        return value
    path = Path(value)
    if path.name != "${scene.name}" or "${" in str(path.parent):
        raise ValueError("save_root 仅支持在末级目录引用 ${scene.name}")
    if (not isinstance(scene_name, str) or not scene_name or scene_name != scene_name.strip()
            or scene_name.endswith(".") or "${" in scene_name
            or any(char in '/\\:*?"<>|' or ord(char) < 32 for char in scene_name)):
        raise ValueError("scene.name 必须是有效的单级目录名")
    return str(path.with_name(scene_name))


def _flatten_grouped_config(document):
    """将公共配置和独立划分展开为运行器使用的扁平配置。"""
    common = {name: value for name, value in document.items() if name not in SPLITS and name != "cache"}
    supplied = _flatten_sections(common, "合成配置", CONFIG_SECTIONS)
    for key in CONFIG_SECTIONS["evaluation"]:
        if key in supplied:
            supplied[f"mixture_eval_{key}"] = supplied.pop(key)
    cache = document.get("cache", {})
    if not isinstance(cache, dict) or set(cache) - CONFIG_SECTIONS["cache"]:
        raise ValueError("cache 只接受 enabled、root、refresh")
    supplied.update({f"corpus_cache_{key}": value for key, value in cache.items()})
    scene_name = supplied.pop("name", None)
    if "save_root" in supplied:
        supplied["save_root"] = _expand_save_root(supplied["save_root"], scene_name)
    selected = supplied.get("splits", list(SPLITS))
    _validate_splits(selected)
    counts, timestamp_paths, overrides = {}, {}, {}
    for split in SPLITS:
        values = _flatten_sections(document.get(split, {}), split, SPLIT_SECTIONS)
        missing = REQUIRED_SPLIT_FIELDS - set(values)
        if split in selected and missing:
            raise ValueError(f"选中划分 {split} 缺少字段：{sorted(missing)}")
        if "speech_csvs" in values:
            speech_csvs = values.pop("speech_csvs")
            if not isinstance(speech_csvs, list) or not speech_csvs or (split != "train" and len(speech_csvs) != 1):
                required = "非空 CSV 路径列表" if split == "train" else "只含一个 CSV 路径的列表"
                raise ValueError(f"{split}.paths.speech_csvs 必须为{required}")
            if split == "train":
                supplied["train_csvs"] = speech_csvs
            else:
                supplied[f"{split}_csv"] = speech_csvs[0]
        if "word_timestamps" in values:
            timestamp_paths[split] = values.pop("word_timestamps")
        if "sample_count" in values:
            counts[split] = values.pop("sample_count")
        if split != "train" and "rms_dbfs" not in supplied:
            values.setdefault("rms_dbfs", -25.0)
        if values:
            overrides[split] = values
    supplied.update(sample_counts=counts, word_timestamp_paths=timestamp_paths, split_overrides=overrides)
    return supplied


def load_synthesis_config(config_path, *, output_root=None, frozen=False):
    """读取通用入口的分组配置或已校验快照中的完整展开配置。"""
    config_path = Path(config_path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8-sig") as stream:
        document = yaml.load(stream, Loader=_SynthesisYamlLoader)
    if not isinstance(document, dict):
        raise ValueError(f"合成配置必须为字典：{config_path}")
    if frozen:
        required = set(_defaults())
        if set(document) != required:
            raise ValueError(f"冻结配置字段与当前入口不一致：{config_path}")
        supplied = document
    else:
        supplied = _flatten_grouped_config(document)
    if output_root is not None:
        supplied["save_root"] = output_root
    return _validate_config(supplied, config_path.parent)
