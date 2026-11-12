"""在单次训练任务内准备和共享严格校验后的 CSV 索引，退出后结束缓存生命周期。"""

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


METADATA_CACHE_ENV = "CORE_DSE_METADATA_CACHE_MANIFEST"
_VERSION = 1


def _key(csv_path, task, require_targets, target_count, num_data_tot):
    """将实际索引根位置及读取规则编码为稳定的缓存键。"""
    return json.dumps([str(Path(csv_path).expanduser().resolve()), task, require_targets,
                       target_count, num_data_tot], ensure_ascii=False, separators=(",", ":"))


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
    """核对缓存绑定的真实根目录及源索引状态。"""
    if entry["csv_path"] != str(path) or entry["root"] != str(path.parent):
        raise ValueError("索引缓存绑定的数据根目录不符")
    if entry["source_state"] != _source_state(path):
        raise ValueError(f"本次任务期间 CSV 已改变：{path}")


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


def load_prepared_metadata(csv_path, task, *, require_targets=True, target_count=None, num_data_tot=None):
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
            entry = manifest["entries"][_key(path, task, require_targets, target_count, num_data_tot)]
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
            entries, fingerprints = {}, {}
            information = Path(directory) / "codes" / "experiment_info.json"
            indices = json.loads(information.read_text(encoding="utf-8")).get("data_indices", {}) if information.is_file() else {}
            with startup_span("数据索引准备"):
                for section, split in (("train_dataset", "train"), ("validation_dataset", "validation")):
                    options = config[section]
                    path = Path(options["csv_path"]).expanduser().resolve()
                    task, limit = config["task"], options.get("num_data_tot")
                    key = _key(path, task, True, None, limit)
                    if key in entries:
                        if split in indices and indices[split]["sha256"] != entries[key]["csv_sha256"]:
                            raise ValueError(f"CSV 内容与实验快照不一致：{path}")
                        _validate_source(entries[key], path)
                        startup_event("索引准备结果复用", dataset=section, csv_path=str(path))
                        continue
                    before = _source_state(path)
                    with startup_span("CSV指纹计算", dataset=section, csv_path=str(path)):
                        if str(path) not in fingerprints:
                            fingerprints[str(path)] = _sha256(path)
                        fingerprint = fingerprints[str(path)]
                    if split in indices and indices[split]["sha256"] != fingerprint:
                        raise ValueError(f"CSV 内容与实验快照不一致：{path}")

                    def progress(record):
                        """将公共解析器的节流进度送入独立启动日志。"""
                        details = {key: value for key, value in record.items() if key != "event"}
                        startup_event("路径校验", dataset=section, status=record["event"], **details)

                    samples = read_metadata(path, task, num_data_tot=limit, progress_callback=progress)
                    if _source_state(path) != before:
                        raise ValueError(f"准备索引期间 CSV 已改变：{path}")
                    filename = f"index_{len(entries)}.json"
                    with startup_span("索引发布", dataset=section, samples=len(samples)):
                        payload_sha256 = _publish(folder / filename, samples)
                    entries[key] = {"csv_path": str(path), "root": str(path.parent), "source_state": before,
                                    "task": task, "require_targets": True, "target_count": None,
                                    "num_data_tot": limit, "csv_sha256": fingerprint,
                                    "file": filename, "payload_sha256": payload_sha256, "count": len(samples)}
                manifest_path = folder / "manifest.json"
                _publish(manifest_path, {"version": _VERSION, "entries": entries})
            os.environ[METADATA_CACHE_ENV] = str(manifest_path)
            yield
    finally:
        if previous is None:
            os.environ.pop(METADATA_CACHE_ENV, None)
        else:
            os.environ[METADATA_CACHE_ENV] = previous
