"""解析统一训练与推理元数据，严格区分监督目标和实际场景说话人。"""

import csv
import json
import math
from collections.abc import Mapping
from numbers import Integral
from pathlib import Path, PureWindowsPath


TASKS = {"enhancement", "extraction_2d", "extraction_3d", "separation", "doa_separation"}
FORMATS = {"unified", "legacy_normal", "legacy_hard", "legacy_harder"}
SYNTHESIS_COLUMNS = ("sample_id", "mixture_path", "target_paths", "speaker_doas_deg", "num_speakers", "target_index")


def _positive_integer(value, field):
    """校验监督数量为正整数，拒绝布尔值、空值和小数。"""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{field} 必须为正整数，当前为 {value!r}")
    return int(value)


def get_target_count(mapping, required=True):
    """读取规范的 target_count，允许明确声明不需要此字段的调用方缺省。"""
    if not isinstance(mapping, Mapping):
        raise TypeError("监督数量必须从字典或映射中读取")
    if "target_count" not in mapping:
        if required:
            raise ValueError("必须提供正整数 target_count")
        return None
    return _positive_integer(mapping["target_count"], "target_count")


def get_dataset_target_counts(dataset):
    """读取与完整样本表等长的规范 target_counts，并逐项检查正整数。"""
    raw = getattr(dataset, "target_counts", None)
    if isinstance(raw, (str, bytes, Mapping)):
        raise ValueError("Dataset 必须提供 target_counts 列表")
    try:
        values = list(raw)
    except TypeError as error:
        raise ValueError("Dataset 必须提供 target_counts 列表") from error
    if len(values) != len(dataset):
        raise ValueError("Dataset 的 target_counts 必须与完整样本表等长")
    return [_positive_integer(value, f"target_counts[{index}]")
            for index, value in enumerate(values)]


def parse_integer(value, field, minimum=0):
    """读取 CSV 整数字段，拒绝布尔值、小数和非有限值。"""
    if isinstance(value, bool):
        raise ValueError(f"{field} 必须为整数")
    try:
        result = int(str(value).strip())
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} 必须为整数，当前为 {value!r}") from error
    if result < minimum:
        raise ValueError(f"{field} 必须不小于 {minimum}")
    return result


def _present(value):
    """判断可选 CSV 单元格是否确实提供了值。"""
    return value is not None and (not isinstance(value, str) or bool(value.strip()))


def parse_json_list(value, field):
    """严格解析统一格式的 JSON 列表，不接受 Python 元组表达式。"""
    try:
        result = json.loads(value) if isinstance(value, str) else value
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"{field} 必须是 JSON 列表") from error
    if not isinstance(result, list):
        raise ValueError(f"{field} 必须是 JSON 列表")
    return result


def parse_speaker_directions(value, speaker_count=None):
    """读取与说话人候选同序的 [方位角,俯仰角] 度数列表。"""
    values = parse_json_list(value, "speaker_doas_deg")
    if not values or (speaker_count is not None and len(values) != speaker_count):
        raise ValueError("speaker_doas_deg 必须非空且与对应目标候选数量一致")
    result = []
    for direction in values:
        if not isinstance(direction, list) or len(direction) != 2:
            raise ValueError("每个 speaker_doas_deg 必须为 [方位角,俯仰角]")
        if any(isinstance(angle, bool) or not isinstance(angle, (int, float)) or not math.isfinite(angle) for angle in direction):
            raise ValueError("speaker_doas_deg 必须包含有限数值")
        azimuth, elevation = map(float, direction)
        if not 0 <= azimuth < 360 or not -90 <= elevation <= 90:
            raise ValueError("方位角必须位于 [0,360)，俯仰角必须位于 [-90,90]")
        result.append([azimuth, elevation])
    return result


def _relative_audio_path(value, csv_path, field):
    """按 CSV 所在目录解析显式相对音频路径。"""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} 必须为非空路径字符串")
    path = Path(value.replace("\\", "/"))
    if path.is_absolute() or PureWindowsPath(value).drive:
        raise ValueError(f"{field} 必须为相对 CSV 所在目录的路径")
    return (Path(csv_path).resolve().parent / path).resolve()


def parse_dataset_row(row, csv_path, task, *, require_targets=True, target_count=None,
                      format="unified", data_path=None, clean_path=None):
    """按任务解析一行元数据；无参考推理不检查目标文件，也不虚构场景人数。"""
    if task not in TASKS or format not in FORMATS:
        raise ValueError(f"未知 task 或 format：{task!r}，{format!r}")
    if not isinstance(row, Mapping):
        raise TypeError("元数据行必须为映射")
    if format != "unified":
        from utils.data.dataloader_legacy_extraction import parse_legacy_dataset_row

        return parse_legacy_dataset_row(
            row, csv_path, task, format=format, require_targets=require_targets,
            target_count=target_count, data_path=data_path, clean_path=clean_path,
        )
    if data_path is not None or clean_path is not None:
        raise ValueError("统一格式仅使用 CSV 中的路径，data_path/clean_path 只用于专用旧格式")
    sample_id = row.get("sample_id")
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError("sample_id 必须为非空字符串")
    mixture = _relative_audio_path(row.get("mixture_path"), csv_path, "mixture_path")
    if not mixture.is_file():
        raise FileNotFoundError(f"混合音频不存在：{mixture}")
    paths = []
    if _present(row.get("target_paths")):
        values = parse_json_list(row["target_paths"], "target_paths")
        paths = [_relative_audio_path(value, csv_path, "target_paths") for value in values]
        if len(set(paths)) != len(paths):
            raise ValueError("target_paths 不得重复引用同一文件")
        if mixture in paths:
            raise ValueError("mixture_path 不能同时作为目标参考")
    if require_targets and not paths:
        raise ValueError(f"{task} 的有参考数据必须提供非空 target_paths")
    directions = parse_speaker_directions(row["speaker_doas_deg"]) if _present(row.get("speaker_doas_deg")) else None
    directional = task in {"extraction_2d", "extraction_3d", "doa_separation"}
    if directional and directions is None:
        raise ValueError(f"{task} 必须提供 speaker_doas_deg")
    if paths and directions is not None and len(paths) != len(directions):
        raise ValueError("target_paths 与 speaker_doas_deg 的候选数量及顺序必须对应")
    candidate_count = len(paths) if paths else (len(directions) if directions is not None else None)
    supplied_count = None if target_count is None else _positive_integer(target_count, "target_count")
    single = task in {"enhancement", "extraction_2d", "extraction_3d"}
    if single and candidate_count is not None and candidate_count > 1 and not _present(row.get("target_index")):
        raise ValueError("多候选单目标任务必须显式提供 target_index")
    index = parse_integer(row["target_index"], "target_index") if _present(row.get("target_index")) else 0
    if candidate_count is not None and index >= candidate_count:
        raise ValueError("target_index 超出目标候选范围")
    count = 1 if single else (len(paths) if paths else (len(directions) if directional else supplied_count))
    if supplied_count is not None and count is not None and supplied_count != count:
        raise ValueError("配置 target_count 与当前任务实际目标数量不一致")
    physical_count = parse_integer(row["num_speakers"], "num_speakers", minimum=1) if _present(row.get("num_speakers")) else None
    if physical_count is not None and count is not None and physical_count < count:
        raise ValueError("num_speakers 不能小于实际监督目标数")
    if require_targets:
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"目标音频不存在：{path}")
    selected = [index] if single else list(range(count or candidate_count or 0))
    result = {
        "sample_id": sample_id.strip(), "mixture_path": mixture,
        "target_paths": [paths[item] for item in selected] if paths else [],
        "target_count": count, "num_speakers": physical_count, "target_indices": selected,
    }
    if directions is not None:
        if not single and count is not None and len(directions) != count:
            raise ValueError("speaker_doas_deg 与 target_count 不一致")
        result["speaker_doas_deg"] = [directions[item] for item in selected] if selected else directions
    return result


def read_metadata(csv_path, task, *, require_targets=True, target_count=None, format="unified",
                  data_path=None, clean_path=None, num_data_tot=None):
    """读取并校验完整 CSV，训练和全长推理共用唯一的元数据解释。"""
    path = Path(csv_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"CSV 不存在：{path}")
    if num_data_tot is not None:
        num_data_tot = _positive_integer(num_data_tot, "num_data_tot")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"CSV 表头为空或包含重复列：{path}")
        rows = list(reader)
    if num_data_tot is not None:
        rows = rows[:num_data_tot]
    result, known = [], set()
    for line, row in enumerate(rows, start=2):
        try:
            if None in row:
                raise ValueError("CSV 行的字段数量超过表头")
            sample = parse_dataset_row(
                row, path, task, require_targets=require_targets, target_count=target_count,
                format=format, data_path=data_path, clean_path=clean_path,
            )
            if sample["sample_id"] in known:
                raise ValueError(f"sample_id 重复：{sample['sample_id']}")
            known.add(sample["sample_id"])
            result.append(sample)
        except (TypeError, ValueError, FileNotFoundError) as error:
            raise type(error)(f"{path} 第 {line} 行：{error}") from error
    if not result:
        raise ValueError(f"CSV 中没有可用样本：{path}")
    return result
