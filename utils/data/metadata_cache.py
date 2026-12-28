"""在单次训练任务内校验和共享 CSV 索引及所选目标标注，退出后清理缓存。"""

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


METADATA_CACHE_ENV = "CORE_DSE_METADATA_CACHE_MANIFEST"
_VERSION = 1


def _key(csv_path, task, require_targets, target_count, num_data_tot, target_type=None):
    """将实际索引根位置及读取规则编码为稳定的缓存键。"""
    fields = [str(Path(csv_path).expanduser().resolve()), task, require_targets, target_count, num_data_tot]
    if target_type is not None:
        fields.append(target_type)
    return json.dumps(fields, ensure_ascii=False, separators=(",", ":"))


def _source_state(path):
    """记录索引文件状态，拒绝任务执行期间可检测到的源索引变化。"""
    state = Path(path).stat()
    return [state.st_size, state.st_mtime_ns, state.st_ino, state.st_dev]


def _sha256(path):
    """流式计算完整文件的原始 SHA256，不受训练样本截取数量影响。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_manifest():
    """读取本次任务的私有清单，未启用缓存时返回空值。"""
    value = os.environ.get(METADATA_CACHE_ENV)
    if value is None:
        return None
    path = Path(value)
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest["version"] != _VERSION or not isinstance(manifest["entries"], dict):
            raise ValueError("索引缓存格式版本不符")
        return path, manifest
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise RuntimeError(f"无法读取本次任务的索引缓存清单：{path}：{error}") from error


def _validate_source(entry, path):
    """核对缓存绑定的数据根、CSV 及所选目标的标注状态。"""
    if entry["csv_path"] != str(path) or entry["root"] != str(path.parent):
        raise ValueError("索引缓存绑定的数据根目录不符")
    if entry["source_state"] != _source_state(path):
        raise ValueError(f"本次任务期间 CSV 已改变：{path}")
    if entry.get("target_type") is not None:
        annotations = entry["annotations"]
        annotation_path = path.parent / "annotations.jsonl"
        if annotations["path"] != str(annotation_path) or annotations["source_state"] != _source_state(annotation_path):
            raise ValueError(f"本次任务期间目标标注已改变：{annotation_path}")


def _validate_snapshot_identity(entry, saved):
    """核对原实验记录的 CSV 与目标标注指纹。"""
    if saved is None:
        return
    path = Path(entry["csv_path"])
    if saved["sha256"] != entry["csv_sha256"]:
        raise ValueError(f"CSV 内容与实验快照不一致：{path}")
    recorded = saved.get("annotations", {}).get("sha256")
    actual = entry.get("annotations", {}).get("sha256")
    if recorded != actual:
        raise ValueError(f"目标标注与实验快照不一致：{path.parent / 'annotations.jsonl'}")


def prepared_csv_sha256(csv_path):
    """复用本次任务已计算的 CSV 指纹，普通调用返回空值。"""
    loaded = _read_manifest()
    if loaded is None:
        return None
    path = Path(csv_path).expanduser().resolve()
    try:
        entries = [entry for entry in loaded[1]["entries"].values() if entry["csv_path"] == str(path)]
        if not entries or len({entry["csv_sha256"] for entry in entries}) != 1:
            raise ValueError("任务缓存未提供唯一的 CSV 指纹")
        for entry in entries:
            _validate_source(entry, path)
        return entries[0]["csv_sha256"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise RuntimeError(f"索引缓存身份核验失败：{path}：{error}") from error


def target_annotation_sha256(csv_path, target_type):
    """显式选择目标时返回标注指纹，优先复用本次已核验的缓存。"""
    if target_type is None:
        return None
    path = Path(csv_path).expanduser().resolve()
    loaded = _read_manifest()
    if loaded is None:
        return _sha256(path.parent / "annotations.jsonl")
    try:
        entries = [entry for entry in loaded[1]["entries"].values()
                   if entry["csv_path"] == str(path) and entry.get("target_type") == target_type]
        fingerprints = {entry["annotations"]["sha256"] for entry in entries}
        if len(fingerprints) != 1:
            raise ValueError("任务缓存未提供唯一的目标标注指纹")
        for entry in entries:
            _validate_source(entry, path)
        return fingerprints.pop()
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise RuntimeError(f"目标标注身份核验失败：{path.parent / 'annotations.jsonl'}：{error}") from error


def load_prepared_metadata(csv_path, task, *, require_targets=True, target_count=None, num_data_tot=None,
                           target_type=None):
    """读取并恢复已发布的元数据，启用缓存后任何异常都明确失败。"""
    loaded = _read_manifest()
    if loaded is None:
        return None
    from utils.training.startup_logger import startup_span

    path = Path(csv_path).expanduser().resolve()
    rank_value = os.environ.get("CORE_DSE_STARTUP_RANK")
    rank = int(rank_value) if rank_value is not None else None
    with startup_span("索引缓存读取", rank, csv_path=str(path)):
        try:
            manifest_path, manifest = loaded
            entry = manifest["entries"][_key(path, task, require_targets, target_count, num_data_tot, target_type)]
            _validate_source(entry, path)
            filename = entry["file"]
            if not isinstance(filename, str) or Path(filename).name != filename:
                raise ValueError("索引缓存文件名非法")
            content = (manifest_path.parent / filename).read_bytes()
            if hashlib.sha256(content).hexdigest() != entry["payload_sha256"]:
                raise ValueError("索引缓存内容指纹不符")
            samples = json.loads(content)
            if not isinstance(samples, list) or not samples or len(samples) != entry["count"]:
                raise ValueError("索引缓存样本数量不符")
            for sample in samples:
                sample["mixture_path"] = Path(sample["mixture_path"])
                sample["target_paths"] = [Path(value) for value in sample["target_paths"]]
            return samples
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise RuntimeError(f"索引缓存读取失败：{path}：{error}") from error


def _publish(path, value):
    """先写完临时 JSON，再原子发布完整清单或样本表。"""
    from utils.training.atomic_io import replace_file

    temporary = path.with_suffix(".tmp")
    content = json.dumps(value, ensure_ascii=False, allow_nan=False, default=str).encode("utf-8")
    with temporary.open("wb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    replace_file(temporary, path)
    return hashlib.sha256(content).hexdigest()


@contextmanager
def prepared_training_metadata(config, directory):
    """在训练进程启动前准备一次索引，供本次全部 rank 和 Probe 阶段共用。"""
    from utils.data.data_contract import read_metadata
    from utils.training.startup_logger import startup_event, startup_span

    previous = os.environ.pop(METADATA_CACHE_ENV, None)
    try:
        with tempfile.TemporaryDirectory(prefix="core_dse_metadata_", dir="/tmp" if os.name == "posix" else None) as temporary:
            folder = Path(temporary)
            entries, fingerprints, annotation_fingerprints = {}, {}, {}
            information = Path(directory) / "codes" / "experiment_info.json"
            indices = json.loads(information.read_text(encoding="utf-8")).get("data_indices", {}) if information.is_file() else {}
            with startup_span("数据索引准备"):
                localization = None
                if config["task"] == "localization_3d":
                    from utils.data.dataloader_localization import prepare_localization_indices
                    localization = prepare_localization_indices(config, indices)
                for section, split in (("train_dataset", "train"), ("validation_dataset", "validation")):
                    options = config[section]
                    path = Path(options["csv_path"]).expanduser().resolve()
                    task, limit = config["task"], options.get("num_data_tot")
                    target_type = options.get("target_type")
                    key = _key(path, task, True, None, limit, target_type)
                    saved = indices.get(split)
                    if key in entries:
                        _validate_snapshot_identity(entries[key], saved)
                        _validate_source(entries[key], path)
                        startup_event("索引准备结果复用", dataset=section, csv_path=str(path))
                        continue
                    before = _source_state(path)
                    with startup_span("CSV指纹计算", dataset=section, csv_path=str(path)):
                        if str(path) not in fingerprints:
                            fingerprints[str(path)] = _sha256(path)
                        fingerprint = fingerprints[str(path)]
                    entry = {"csv_path": str(path), "root": str(path.parent), "source_state": before,
                             "task": task, "require_targets": True, "target_count": None,
                             "num_data_tot": limit, "csv_sha256": fingerprint}
                    annotations = None
                    if target_type is not None:
                        annotation_path = path.parent / "annotations.jsonl"
                        annotation_state = _source_state(annotation_path)
                        if annotation_path not in annotation_fingerprints:
                            with startup_span("目标标注指纹计算", dataset=section, path=str(annotation_path)):
                                annotation_fingerprints[annotation_path] = {
                                    "path": str(annotation_path), "source_state": annotation_state,
                                    "sha256": _sha256(annotation_path),
                                }
                        annotations = annotation_fingerprints[annotation_path]
                        if annotations["source_state"] != annotation_state:
                            raise ValueError(f"准备索引期间目标标注已改变：{annotation_path}")
                        entry.update(target_type=target_type, annotations=annotations)
                    _validate_snapshot_identity(entry, saved)

                    def progress(record):
                        """将公共解析器的节流进度送入独立启动日志。"""
                        details = {key: value for key, value in record.items() if key != "event"}
                        startup_event("路径校验", dataset=section, status=record["event"], **details)

                    if localization is not None:
                        samples = localization.pop(str(path))
                    else:
                        samples = read_metadata(path, task, num_data_tot=limit, progress_callback=progress,
                                                target_type=target_type)
                    if _source_state(path) != before:
                        raise ValueError(f"准备索引期间 CSV 已改变：{path}")
                    if annotations is not None and _source_state(annotation_path) != annotations["source_state"]:
                        raise ValueError(f"准备索引期间目标标注已改变：{annotation_path}")
                    filename = f"index_{len(entries)}.json"
                    with startup_span("索引发布", dataset=section, samples=len(samples)):
                        payload_sha256 = _publish(folder / filename, samples)
                    entry.update(file=filename, payload_sha256=payload_sha256, count=len(samples))
                    entries[key] = entry
                manifest_path = folder / "manifest.json"
                _publish(manifest_path, {"version": _VERSION, "entries": entries})
            os.environ[METADATA_CACHE_ENV] = str(manifest_path)
            yield
    finally:
        if previous is None:
            os.environ.pop(METADATA_CACHE_ENV, None)
        else:
            os.environ[METADATA_CACHE_ENV] = previous
