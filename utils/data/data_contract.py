"""流式解析统一元数据，复用路径校验与任务索引，并报告准备进度。"""

import csv
import errno
import json
import math
import stat
import time
from collections.abc import Mapping
from itertools import islice
from numbers import Integral
from pathlib import Path, PureWindowsPath

from data.output.audio_paths import REFERENCE_TYPES, matches_reference_path


TASKS = {"enhancement", "extraction_2d", "extraction_3d", "separation", "doa_separation"}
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


class _MetadataPathCache:
    """在单次索引构建中复用规范路径和文件检查，不跨任务保留状态。"""

    def __init__(self, directory, stats):
        """接收已规范化的 CSV 目录及本次构建的统计容器。"""
        self.directory, self.stats = directory, stats
        self.resolved, self.files = {}, {}
        self.directories = {Path("."): directory}
        self.stats.setdefault("directory_resolves", 0)
        self.stats.setdefault("leaf_lstat_calls", 0)

    def _resolve_original(self, path):
        """对符号链接或特殊路径保留原有完整路径解析过程。"""
        self.stats["resolve_calls"] += 1
        return (self.directory / path).resolve()

    def resolve(self, path):
        """复用公共父目录，普通文件只检查叶节点并保留链接语义。"""
        if path in self.resolved:
            self.stats["cache_hits"] += 1
            return self.resolved[path]
        if not path.name or path.name == "..":
            result = self._resolve_original(path)
        else:
            parent = path.parent
            if parent not in self.directories:
                self.stats["resolve_calls"] += 1
                self.stats["directory_resolves"] += 1
                try:
                    self.directories[parent] = (self.directory / parent).resolve()
                except (OSError, RuntimeError):
                    result = self._resolve_original(path)
                    self.resolved[path] = result
                    return result
            else:
                self.stats["cache_hits"] += 1
            result = self.directories[parent] / path.name
            self.stats["leaf_lstat_calls"] += 1
            try:
                information = result.lstat()
            except OSError as error:
                if error.errno in {errno.ENOENT, errno.ENOTDIR}:
                    self.files[result] = False
                else:
                    result = self._resolve_original(path)
            else:
                if stat.S_ISLNK(information.st_mode):
                    result = self._resolve_original(path)
                else:
                    self.files[result] = stat.S_ISREG(information.st_mode)
        self.resolved[path] = result
        return result

    def is_file(self, path):
        """对规范化后的同一文件只进行一次存在性检查。"""
        if path in self.files:
            self.stats["cache_hits"] += 1
            return self.files[path]
        self.stats["file_checks"] += 1
        result = path.is_file()
        self.files[path] = result
        return result


def _relative_audio_path(value, csv_path, field, path_cache=None):
    """按 CSV 所在目录解析显式相对音频路径。"""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} 必须为非空路径字符串")
    path = Path(value.replace("\\", "/"))
    if path.is_absolute() or PureWindowsPath(value).drive:
        raise ValueError(f"{field} 必须为相对 CSV 所在目录的路径")
    if path_cache is not None:
        return path_cache.resolve(path)
    return (Path(csv_path).resolve().parent / path).resolve()


def parse_dataset_row(row, csv_path, task, *, require_targets=True, target_count=None,
                      _path_cache=None):
    """按任务解析一行元数据；无参考推理不检查目标文件，也不虚构场景人数。"""
    if task not in TASKS:
        raise ValueError(f"未知数据任务：{task!r}")
    if not isinstance(row, Mapping):
        raise TypeError("元数据行必须为映射")
    sample_id = row.get("sample_id")
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError("sample_id 必须为非空字符串")
    is_file = _path_cache.is_file if _path_cache is not None else Path.is_file
    mixture = _relative_audio_path(row.get("mixture_path"), csv_path, "mixture_path", _path_cache)
    if not is_file(mixture):
        raise FileNotFoundError(f"混合音频不存在：{mixture}")
    paths = []
    if _present(row.get("target_paths")):
        values = parse_json_list(row["target_paths"], "target_paths")
        paths = [_relative_audio_path(value, csv_path, "target_paths", _path_cache) for value in values]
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
            if not is_file(path):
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


def _reference_annotations(path, sample_ids):
    """逐行读取指定样本的各参考路径，核对标识和标签类型。"""
    if not path.is_file():
        raise FileNotFoundError(f"选择参考类型需要标注清单：{path}")
    seen = set()
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("sample_id"), str):
                    raise ValueError("每行必须是带 sample_id 的 JSON 对象")
                sample_id = row["sample_id"]
                if sample_ids is not None and sample_id not in sample_ids:
                    continue
                if sample_id in seen:
                    raise ValueError(f"sample_id 重复：{sample_id!r}")
                by_type = row.get("target_paths_by_type")
                if not isinstance(by_type, dict) or not by_type or not set(by_type).issubset(REFERENCE_TYPES):
                    raise ValueError(f"样本 {sample_id!r} 的参考索引必须包含 early_reb、direct 或 dry")
                seen.add(sample_id)
            except ValueError as error:
                raise ValueError(f"{path} 第 {line_number} 行：{error}") from error
            yield line_number, sample_id, by_type
    if sample_ids is not None:
        missing = sample_ids - seen
        if missing:
            raise ValueError(f"{path} 缺少 {len(missing)} 条样本标注，例如 {min(missing)!r}")


def read_reference_types(csv_path, sample_ids=None):
    """按标注顺序获取划分中每个指定样本都实际提供的参考类型。"""
    path = Path(csv_path).expanduser().resolve().parent / "annotations.jsonl"
    sample_ids = None if sample_ids is None else set(sample_ids)
    reference_types = None
    for line_number, sample_id, by_type in _reference_annotations(path, sample_ids):
        if reference_types is None:
            reference_types = tuple(by_type)
        elif set(by_type) != set(reference_types):
            raise ValueError(f"{path} 第 {line_number} 行的样本 {sample_id!r} 与其他样本的参考类型不一致")
    if reference_types is None:
        raise ValueError(f"标注清单没有指定样本的参考：{path}")
    return reference_types


def _read_annotated_targets(path, sample_ids, target_type):
    """按样本编号从逐行标注中保留本次使用的目标路径。"""
    targets = {}
    for line_number, sample_id, by_type in _reference_annotations(path, sample_ids):
        try:
            if target_type not in by_type:
                raise ValueError(f"样本 {sample_id!r} 未生成 {target_type!r} 目标")
            targets[sample_id] = parse_json_list(by_type[target_type], f"target_paths_by_type.{target_type}")
        except ValueError as error:
            raise ValueError(f"{path} 第 {line_number} 行：{error}") from error
    return targets


def _select_annotated_targets(row, csv_path, target_type, targets, path_cache):
    """核验目标候选数量和说话人槽位，再交给常规任务解析。"""
    sample_id = row.get("sample_id")
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError("sample_id 必须为非空字符串")
    sample_id = sample_id.strip()
    paths = targets[sample_id]
    primary = parse_json_list(row.get("target_paths"), "target_paths")
    if len(paths) != len(primary):
        raise ValueError(f"样本 {sample_id!r} 的 {target_type!r} 目标数量与主 CSV 不一致")
    for index, value in enumerate(paths):
        path = _relative_audio_path(value, csv_path, f"target_paths_by_type.{target_type}", path_cache)
        if not matches_reference_path(path, sample_id, target_type, index, csv_path.parent):
            raise ValueError(f"样本 {sample_id!r} 的 {target_type!r} 目标路径与说话人槽位 {index} 不一致：{path}")
    row["target_paths"] = paths


def read_metadata(csv_path, task, *, require_targets=True, target_count=None, num_data_tot=None,
                  progress_callback=None, target_type=None, sample_ids=None):
    """读取指定目标类型的任务索引，按间隔报告元数据准备进度。"""
    started = time.monotonic()
    last_report, completed, path = started, 0, csv_path
    stats = {"resolve_calls": 0, "file_checks": 0, "cache_hits": 0}

    def report(event, **details):
        """用独立统计快照发布即时事件或至少间隔两秒的处理进度。"""
        nonlocal last_report
        if progress_callback is None:
            return
        now = time.monotonic()
        if event == "progress" and now - last_report < 2:
            return
        progress_callback({"event": event, "path": str(path), "completed": completed,
                           "elapsed_seconds": now - started, "stats": dict(stats), **details})
        last_report = now

    try:
        report("start")
        stats["resolve_calls"] += 1
        path = Path(csv_path).expanduser().resolve()
        if num_data_tot is not None:
            num_data_tot = _positive_integer(num_data_tot, "num_data_tot")
        if target_type is not None and target_type not in REFERENCE_TYPES:
            raise ValueError("target_type 必须为 early_reb、direct、dry 或 null")
        from utils.data.metadata_cache import load_prepared_metadata
        selected = None if sample_ids is None else set(sample_ids)
        prepared = None if selected is not None else load_prepared_metadata(
            path, task, require_targets=require_targets, target_count=target_count,
            num_data_tot=num_data_tot, target_type=target_type,
        )
        if prepared is not None:
            completed = len(prepared)
            report("complete", source="prepared")
            return prepared
        stats["file_checks"] += 1
        if not path.is_file():
            raise FileNotFoundError(f"CSV 不存在：{path}")
        path_cache = _MetadataPathCache(path.parent, stats)
        result, known = [], set()
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
                raise ValueError(f"CSV 表头为空或包含重复列：{path}")
            missing = {"sample_id", "mixture_path"} - set(reader.fieldnames)
            if missing:
                raise ValueError(f"统一 CSV 缺少必需列 {sorted(missing)}：{path}")
            rows = reader if num_data_tot is None else islice(reader, num_data_tot)
            targets = None
            if target_type is not None:
                annotated_ids = {row["sample_id"].strip() for row in rows if row["sample_id"]}
                if selected is not None:
                    annotated_ids.intersection_update(selected)
                targets = _read_annotated_targets(path.parent / "annotations.jsonl", annotated_ids, target_type)
                stream.seek(0)
                reader = csv.DictReader(stream)
                rows = reader if num_data_tot is None else islice(reader, num_data_tot)
            for line, row in enumerate(rows, start=2):
                try:
                    if None in row:
                        raise ValueError("CSV 行的字段数量超过表头")
                    if selected is not None and (row["sample_id"] or "").strip() not in selected:
                        continue
                    if targets is not None:
                        _select_annotated_targets(row, path, target_type, targets, path_cache)
                    sample = parse_dataset_row(
                        row, path, task, require_targets=require_targets, target_count=target_count,
                        _path_cache=path_cache,
                    )
                    if sample["sample_id"] in known:
                        raise ValueError(f"sample_id 重复：{sample['sample_id']}")
                    known.add(sample["sample_id"])
                    result.append(sample)
                except (TypeError, ValueError, FileNotFoundError) as error:
                    raise type(error)(f"{path} 第 {line} 行：{error}") from error
                completed += 1
                report("progress")
        if selected is not None and selected - known:
            raise ValueError(f"测试集缺少指定 sample_id：{sorted(selected - known)[:5]}")
        if not result:
            raise ValueError(f"CSV 中没有可用样本：{path}")
        report("complete", source="csv")
        return result
    except Exception as error:
        try:
            report("error", error=f"{type(error).__name__}: {error}")
        except Exception:
            pass
        raise
