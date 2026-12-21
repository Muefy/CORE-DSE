"""按明确映射重定位旧实验，核对路径与报告校验，并清理无依赖的临时产物。"""

import csv
import hashlib
import io
import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path

import psutil
import yaml
from filelock import FileLock, Timeout

from utils.inference.inference_output import write_json


DEFAULT_RESULTS_ROOT = Path("/data/ssd1/yifei.yang/EXP_Results")
EXPERIMENT_RENAMES = {
    "Easy_2D_ArrayA/JNF_CORE_v1_2026-11-16-05h04m14s": "Easy_2D_ArrayA/JNF_CORE_2026-11-16-05h04m14s",
    "Easy_2D_ArrayA/JNF_CORE_v1_probe_2026-11-14-15h04m04s": "Easy_2D_ArrayA/JNF_CORE_probe_2026-11-14-15h04m04s",
    "Easy_2D_ArrayA/JNF_CORE_v1_probe_2026-11-14-15h04m33s": "Easy_2D_ArrayA/JNF_CORE_probe_2026-11-14-15h04m33s",
    "Hard_3D_ArrayA/SpatialNet_CORE_v4_2026-11-16-04h32m15s": "Hard_3D_ArrayA/SpatialNet_CORE_Lw_2026-11-16-04h32m15s",
    "Hard_3D_ArrayA/SpatialNet_CORE_v4_2026-11-17-22h48m11s": "Hard_3D_ArrayA/SpatialNet_CORE_Lw_2026-11-17-22h48m11s",
}
_RECORD_SUFFIXES = {".json", ".yaml", ".yml", ".csv"}
_PRUNED_DIRECTORIES = {"audio", "codes", "source", "checkpoints", "LibriSpeech", "DSE_Postfilters",
                       "maintenance", "metric_reports", ".git", "__pycache__", ".cache"}


def file_digest(path):
    """分块计算维护记录及产物清单的内容身份。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_result_path(path):
    """在新实验目录已经存在时解析旧绝对路径，不创建旧名别名目录。"""
    path = Path(path).expanduser().resolve()
    if path.exists() or "EXP_Results" not in path.parts:
        return path
    position = path.parts.index("EXP_Results")
    root = Path(*path.parts[:position + 1]) / "SimMC"
    # 旧逐层实验目录改名后，仍支持读取迁移前的推理路径。
    array_root = root / "Hard_3D_ArrayA"
    if path.is_relative_to(array_root) and path != array_root:
        experiment, *suffix = path.relative_to(array_root).parts
        if experiment.startswith("SpatialNet_CORE_layerwise_"):
            renamed = array_root / experiment.replace("SpatialNet_CORE_layerwise_", "SpatialNet_CORE_Lw_", 1)
            if renamed.is_dir():
                return renamed.joinpath(*suffix)
    for old, new in EXPERIMENT_RENAMES.items():
        previous, current = root / old, root / new
        if (path == previous or path.is_relative_to(previous)) and current.is_dir():
            return current / path.relative_to(previous)
    return path


def runtime_dependencies():
    """收集本用户进程的实际工作目录、入口、已打开文件和内部任务路径。"""
    dependencies = []
    current_uid = os.getuid() if hasattr(os, "getuid") else None
    for process in psutil.process_iter(["pid", "uids", "cmdline"]):
        try:
            if process.pid == os.getpid() or (current_uid is not None and process.info["uids"].real != current_uid):
                continue
            paths = [(process.cwd(), "cwd")]
            paths.extend((item.path, "open_file") for item in process.open_files())
            paths.extend((argument, "entry") for argument in process.info["cmdline"] or []
                         if argument.startswith("/") and Path(argument).exists())
            environment = process.environ()
            paths.extend((value, "environment") for name, value in environment.items()
                         if name.startswith("CORE_DSE_") and value.startswith("/") and Path(value).exists())
            for value, kind in paths:
                dependencies.append({"pid": process.pid, "path": str(Path(value).resolve()), "kind": kind,
                                     "command": process.name()})
        except (psutil.Error, OSError, AttributeError):
            continue
    declared = []
    checked = set()
    for item in dependencies:
        location = Path(item["path"])
        if "python" in item.get("command", "").lower() and "SimMC" in location.parts:
            index = location.parts.index("SimMC")
            if len(location.parts) > index + 2 and location.parts[index + 1] != "DSE_Postfilters":
                owner = Path(*location.parts[:index + 3])
                if (owner / "codes/experiment_info.json").is_file():
                    declared.append({**item, "path": str(owner), "kind": "declared_input"})
        if "schedules" not in location.parts or item["kind"] not in {"entry", "cwd", "environment"}:
            continue
        if "python" not in item.get("command", "").lower() and item["kind"] != "environment":
            continue
        index = location.parts.index("schedules")
        if len(location.parts) <= index + 2:
            continue
        job = Path(*location.parts[:index + 3])
        for path in (job / "args.json", job / "queue_args.json", job / "source_manifest.json",
                     location.parent / "args.json"):
            if path in checked or not path.is_file():
                continue
            checked.add(path)
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue

            def inputs(value):
                """保护运行程序已声明的后续输入输出，不能只检查此刻打开的文件。"""
                if isinstance(value, str) and value.startswith("/") and any(
                        marker in value for marker in ("/Datasets/SimMC/", "/EXP_Results/SimMC/",
                                                       "/EXP_Results/schedules/")):
                    declared.append({**item, "path": str(Path(value).resolve()), "kind": "declared_input"})
                elif isinstance(value, dict):
                    for child in value.values():
                        inputs(child)
                elif isinstance(value, list):
                    for child in value:
                        inputs(child)

            inputs(payload)
    return dependencies + declared


def path_dependencies(path, dependencies, *, include_parent_cwd=False):
    """检查目录内的使用者，清理文件时还保护其所在的活动工作目录。"""
    path = Path(path).resolve()
    blocked = []
    for item in dependencies:
        candidate = Path(item["path"])
        if candidate == path or candidate.is_relative_to(path) or (
                (include_parent_cwd and item["kind"] == "cwd" or item["kind"] == "declared_input")
                and path.is_relative_to(candidate)):
            blocked.append(item)
    return blocked


def _records(root):
    """仅扫描可变运行记录，不进入音频、权重、源码快照或排除目录。"""
    for directory, names, files in os.walk(root, followlinks=False):
        names[:] = [name for name in names if name not in _PRUNED_DIRECTORIES
                    and not (Path(directory) / name).is_symlink()]
        for name in files:
            path = Path(directory) / name
            if path.suffix in _RECORD_SUFFIXES and not path.is_symlink():
                yield path


def _replace_paths(value, mapping):
    """只替换完整实验根或其子路径，不改相似前缀和冻结类名。"""
    if isinstance(value, str):
        for previous, current in mapping.items():
            if value == previous or value.startswith(previous + "/"):
                return current + value[len(previous):]
        return value
    if isinstance(value, list):
        return [_replace_paths(item, mapping) for item in value]
    if isinstance(value, dict):
        return {key: _replace_paths(item, mapping) for key, item in value.items()}
    return value


def _encode_record(path, payload):
    """按原文件类型保存可变记录，CSV 字段和数值文本不变。"""
    if path.suffix == ".json":
        return (json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if path.suffix in {".yaml", ".yml"}:
        return yaml.safe_dump(payload, allow_unicode=True, sort_keys=False).encode("utf-8")
    fields, rows = payload
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def _decode_record(path, content):
    """读取受支持的结构化运行记录，保留 CSV 的字符串表示。"""
    text = content.decode("utf-8-sig")
    if path.suffix == ".json":
        return json.loads(text)
    if path.suffix in {".yaml", ".yml"}:
        return yaml.safe_load(text)
    reader = csv.DictReader(io.StringIO(text, newline=""))
    return reader.fieldnames or [], list(reader)


def _rebase_record(path, content, mapping):
    """生成路径更新后的文件内容，没有实际更新时不重写文件。"""
    payload = _decode_record(path, content)
    if path.suffix == ".csv":
        fields, rows = payload
        replaced = fields, _replace_paths(rows, mapping)
    else:
        replaced = _replace_paths(payload, mapping)
    return content if replaced == payload else _encode_record(path, replaced)


def _refresh_checksums(paths, before_hashes):
    """同步路径重定位导致的清单及报告 SHA，保持模型和计算身份不变。"""
    digest_changes = {old: file_digest(path) for path, old in before_hashes.items()
                      if path.is_file() and file_digest(path) != old}
    for path in paths:
        if path.suffix != ".json" or not path.is_file():
            continue
        original = path.read_bytes()
        payload = json.loads(original.decode("utf-8-sig"))

        def update(value, key=""):
            """只更新声明为内容 SHA 的字段，不重写算法及计划指纹。"""
            if isinstance(value, dict):
                return {name: update(item, name) for name, item in value.items()}
            if isinstance(value, list):
                return [update(item, key) for item in value]
            if isinstance(value, str) and value in digest_changes and (
                    "sha256" in key or key.endswith((".csv", ".txt"))):
                return digest_changes[value]
            return value

        updated = update(payload)
        if path.name == "run.json" and isinstance(updated, dict) and isinstance(updated.get("outputs"), dict):
            for name, state in updated["outputs"].items():
                for folder in (path.parent / f"{name}_output", path.parent / name):
                    manifest = folder / "outputs.csv"
                    if manifest.is_file():
                        state["manifest_sha256"] = file_digest(manifest)
                        break
        if updated != payload:
            write_json(path, updated)


def rename_experiments(results_root=DEFAULT_RESULTS_ROOT, *, dry_run=True, dependencies=None, audit_dir=None):
    """按已验证的五项模型映射重命名，保留冻结源码及权重字节，失败时回滚。"""
    results = Path(results_root).resolve()
    sim = results / "SimMC"
    if type(dry_run) is not bool:
        raise ValueError("dry_run 必须为布尔值")
    if sim.is_symlink() or not sim.is_dir():
        raise ValueError(f"实验根目录必须为真实存在的目录：{sim}")
    dependencies = runtime_dependencies() if dependencies is None else dependencies
    planned, skipped = [], []
    for old, new in EXPERIMENT_RENAMES.items():
        previous, current = sim / old, sim / new
        if (not previous.resolve().is_relative_to(sim) or not current.resolve().is_relative_to(sim)
                or previous.parent.is_symlink() or current.parent.is_symlink()):
            raise ValueError(f"实验目录不能通过父级符号链接越过维护范围：{previous}")
        if not previous.exists():
            if current.is_dir():
                skipped.append({"old": str(previous), "new": str(current), "reason": "already_renamed"})
                continue
            raise FileNotFoundError(f"待改名实验不存在：{previous}")
        if previous.is_symlink() or current.exists() or current.is_symlink():
            raise ValueError(f"实验改名路径冲突或为符号链接：{previous} -> {current}")
        users = path_dependencies(previous, dependencies)
        if users:
            skipped.append({"old": str(previous), "new": str(current), "reason": "active", "dependencies": users})
            continue
        planned.append((previous, current))
    report = {"status": "dry_run" if dry_run else "completed", "renames": [
        {"old": str(old), "new": str(new)} for old, new in planned], "skipped": skipped}
    if dry_run or not planned:
        return report
    current_dependencies = runtime_dependencies()
    safe = []
    for old, new in planned:
        users = path_dependencies(old, current_dependencies)
        if users:
            skipped.append({"old": str(old), "new": str(new), "reason": "active", "dependencies": users})
        else:
            safe.append((old, new))
    planned = safe
    report["renames"] = [{"old": str(old), "new": str(new)} for old, new in planned]
    if not planned:
        return report
    mapping = {str(old): str(new) for old, new in planned}
    protected = {str(old): {str(path.relative_to(old)): file_digest(path)
                            for path in (old / "codes").rglob("*")
                            if path.is_file() and path.name != "experiment_info.json"}
                 for old, _ in planned}
    originals, moved, before_hashes = {}, [], {}
    try:
        for old, new in planned:
            old.rename(new)
            moved.append((old, new))
        paths = list(_records(sim))
        if (results / "schedules").is_dir():
            paths.extend(_records(results / "schedules"))
        paths.extend(new / "codes/experiment_info.json" for _, new in planned)
        paths = list(dict.fromkeys(path for path in paths if path.is_file()))
        mutable_paths = []
        for path in paths:
            if path_dependencies(path, dependencies):
                continue
            content = path.read_bytes()
            if not any(path.is_relative_to(new) for _, new in moved) and not any(
                    previous.encode("utf-8") in content for previous in mapping):
                continue
            originals[path] = content
            mutable_paths.append(path)
            before_hashes[path] = hashlib.sha256(content).hexdigest()
            replaced = _rebase_record(path, content, mapping)
            if replaced != content:
                path.write_bytes(replaced)
        _refresh_checksums(mutable_paths, before_hashes)
        for old, new in moved:
            for relative, digest in protected[str(old)].items():
                if file_digest(new / relative) != digest:
                    raise RuntimeError(f"实验改名改变了冻结文件：{new / relative}")
            info_path = new / "codes/experiment_info.json"
            info = json.loads(info_path.read_text(encoding="utf-8"))
            info.setdefault("path_migrations", []).append({"old_root": str(old), "new_root": str(new),
                "time": datetime.now().astimezone().isoformat(timespec="seconds")})
            write_json(info_path, info)
        report["updated_records"] = [str(path) for path, content in originals.items() if path.read_bytes() != content]
    except BaseException:
        for path, content in originals.items():
            if path.parent.exists():
                path.write_bytes(content)
        for old, new in reversed(moved):
            if new.exists() and not old.exists():
                new.rename(old)
        raise
    if audit_dir is not None:
        directory = Path(audit_dir)
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / "experiment_renames.json", report)
    return report


def _completion_record(scope, job):
    """父任务与相关子任务均须明确完成，保护待启动及失败后的恢复材料。"""
    scope, job = Path(scope), Path(job)
    current = scope if scope.is_dir() else scope.parent
    locations = []
    while current == job or current.is_relative_to(job):
        locations.append(current)
        if current == job:
            break
        current = current.parent
    evidence = None
    for current in reversed(locations):
        found = None
        for path in (current / "state.json", current / "state/state.json", current / "result.json"):
            if not path.is_file() or path.is_symlink():
                continue
            try:
                state = json.loads(path.read_text(encoding="utf-8"))
                status = state.get("status") if isinstance(state, dict) else None
            except (OSError, ValueError):
                return {"status": "unreadable", "path": str(path)}
            found = {"status": status or "unknown", "path": str(path)}
            break
        if current == job and found is None:
            return {"status": "unknown", "path": None}
        if found is not None:
            if found["status"] != "completed":
                return found
            evidence = found
    return evidence or {"status": "unknown", "path": None}


def _unfinished_subtask(job):
    """工作副本同时供子任务恢复使用，存在未完成子任务时保留整份副本。"""
    for path in _records(job):
        if path.name not in {"state.json", "result.json"}:
            continue
        completion = _completion_record(path, job)
        if completion["status"] != "completed":
            return completion
    return None


def _postfilter_lock_record(path):
    """只识别已完成正式后处理的空锁文件，不扩展到训练锁或持久缓存锁。"""
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size != 0:
        return {"status": "unknown", "path": str(path)}
    if path.name == ".runner.lock" and path.parent.parent.name == "postfilter_output":
        state_path = path.parent / "run.json"
        try:
            if state_path.is_symlink():
                raise ValueError("状态文件是符号链接")
            state = json.loads(state_path.read_text(encoding="utf-8"))
            evaluations = state.get("evaluations", {})
            completed = (state.get("status") == "completed" and state.get("inference_status") == "completed"
                         and bool(evaluations) and all(item.get("status") == "completed"
                                                       for item in evaluations.values()))
        except (OSError, ValueError, AttributeError):
            completed = False
        return {"status": "completed" if completed else "unknown", "path": str(state_path)}
    if (path.name == "batch.lock" and path.parent.name.startswith(".batch_")
            and path.parent.parent.name == "postfilter_output"):
        marker = path.parent / "exit_code"
        try:
            completed = (not marker.is_symlink() and marker.read_text(encoding="utf-8").strip() == "0"
                         and (path.parent / "comparison.csv").is_file() and (path.parent / "batch.log").is_file())
        except OSError:
            completed = False
        return {"status": "completed" if completed else "unknown", "path": str(marker)}
    return {"status": "unknown", "path": str(path)}


def cleanup_candidates(results_root=DEFAULT_RESULTS_ROOT, *, dependencies=None):
    """列出一次性脚本、无依赖工作副本和明确试跑目录，不按扩展名全库删除。"""
    root = Path(results_root).resolve()
    dependencies = runtime_dependencies() if dependencies is None else dependencies
    candidates = []
    source_references = set()
    for group in (root / "SimMC").iterdir():
        if not group.is_dir() or group.name == "DSE_Postfilters":
            continue
        for info_path in group.glob("*/codes/experiment_info.json"):
            info = json.loads(info_path.read_text(encoding="utf-8"))
            for value in (info.get("origin_code_root"), info.get("inference", {}).get("resource_root")):
                if value:
                    source_references.add(Path(value).resolve())
    datasets = root.parent / "Datasets" / "SimMC"
    if datasets.is_dir():
        for dataset in datasets.iterdir():
            path = dataset / "codes/config.yaml"
            if not path.is_file():
                continue
            configuration = yaml.safe_load(path.read_text(encoding="utf-8"))
            resource = configuration.get("mixture_eval_resource_root")
            if resource:
                source_references.add(Path(resource).resolve())
    schedules = root / "schedules"
    if schedules.is_dir():
        for family in schedules.iterdir():
            if not family.is_dir() or family.name in {"maintenance", "metric_reports"}:
                continue
            for job in family.iterdir():
                if not job.is_dir() or job.is_symlink():
                    continue
                for path in job.rglob("*.py"):
                    relative = path.relative_to(job)
                    if any(name in {"source", "codes", ".cache", "__pycache__"} for name in relative.parts):
                        continue
                    candidates.append((path, "temporary_script", job))
                source = job / "source"
                if source.is_dir() and not any(reference == source or reference.is_relative_to(source)
                                               for reference in source_references):
                    candidates.append((source, "completed_working_copy", job))
    for path in _records(root / "SimMC"):
        parent = path.parent
        lock = (parent / ".runner.lock" if path.name == "run.json" else
                parent / "batch.lock" if path.name == "comparison.csv" else None)
        if lock is not None and _postfilter_lock_record(lock)["status"] == "completed":
            candidates.append((lock, "finished_postfilter_lock", parent))
        if re.fullmatch(r"smoke_\d+", parent.name) and parent.parent.name == "postfilter_output":
            candidates.append((parent, "smoke_result", parent))
        for ancestor in path.parents:
            if ancestor == root or not ancestor.is_relative_to(root):
                break
            if re.fullmatch(r"smoke_\d+", ancestor.name) and ancestor.parent.name == "postfilter_output":
                candidates.append((ancestor, "smoke_result", ancestor))
                break
    unique = {}
    for path, kind, scope in candidates:
        path = path.absolute()
        if not path.exists() or path.is_symlink() or not path.resolve().is_relative_to(root):
            continue
        if kind == "temporary_script":
            users = path_dependencies(path, dependencies)
            users += [item for item in dependencies if Path(item["path"]).is_relative_to(scope) and (
                item["kind"] == "environment" or item["kind"] == "entry" and item["path"].endswith(".py")
                or item["kind"] == "cwd" and "python" in item.get("command", "").lower())]
        else:
            users = path_dependencies(scope, dependencies)
        completion = (None if kind == "smoke_result" else _postfilter_lock_record(path)
                      if kind == "finished_postfilter_lock" else _completion_record(path, scope))
        if kind == "completed_working_copy" and completion["status"] == "completed":
            completion = _unfinished_subtask(scope) or completion
        if completion is not None and completion["status"] != "completed":
            users.append({"kind": "unfinished_job", "path": completion["path"] or str(scope),
                          "status": completion["status"]})
        unique[str(path)] = {"path": str(path), "kind": kind, "scope": str(scope), "active": bool(users),
                             "dependencies": users, "completion": completion}
    return sorted(unique.values(), key=lambda item: item["path"])


def cleanup_temporary_results(results_root=DEFAULT_RESULTS_ROOT, *, dry_run=True, dependencies=None):
    """复查依赖后仅移除明确候选，保留正式结果和仍在使用的任务工作目录。"""
    if type(dry_run) is not bool:
        raise ValueError("dry_run 必须为布尔值")
    candidates = cleanup_candidates(results_root, dependencies=dependencies)
    report = {"status": "dry_run" if dry_run else "completed", "removed": [], "skipped": []}
    for item in candidates:
        if item["active"]:
            report["skipped"].append(item)
            continue
        path = Path(item["path"])
        if not dry_run:
            current = runtime_dependencies() if dependencies is None else dependencies
            fresh = {entry["path"]: entry for entry in cleanup_candidates(results_root, dependencies=current)}
            if fresh.get(item["path"], {}).get("active", True):
                report["skipped"].append({**item, "active": True})
                continue
            if item["kind"] == "finished_postfilter_lock":
                try:
                    with FileLock(str(path), timeout=0):
                        if path.is_symlink() or path.stat().st_size != 0:
                            report["skipped"].append({**item, "active": True})
                            continue
                        path.unlink()
                except Timeout:
                    report["skipped"].append({**item, "active": True, "reason": "lock_held"})
                    continue
            elif path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)
        report["removed"].append(item)
    return report
