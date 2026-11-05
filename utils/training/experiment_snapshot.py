"""冻结训练与匹配任务的推理工具，分开记录源码校验和原项目共享资源位置。"""

import ast
import csv
import hashlib
import importlib.metadata
import inspect
import json
import os
import platform
import shutil
import sys
import uuid
from datetime import datetime
from pathlib import Path

import torch
import yaml

from utils.training.training_config import format_yaml_sections


def _sha256(path):
    """按块计算文件 SHA256，避免一次读入大型索引或源码。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json_atomic(path, payload):
    """原子写入实验信息，保留可读的中文内容。"""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def create_experiment(config, entry_path=None, model_class=None, resume=False):
    """主进程独占创建时间戳实验目录，或定位显式指定的续训目录。"""
    resume_path = config.get("runtime", {}).get("resume_path")
    if resume or resume_path:
        if not resume_path:
            raise ValueError("续训必须通过 runtime.resume_path 指定已有实验")
        directory = Path(resume_path).expanduser().resolve()
        if not (directory / "config.yaml").is_file():
            raise FileNotFoundError(f"续训目录缺少 config.yaml：{directory}")
        if not (directory / "checkpoints" / "progress.tar").is_file():
            raise FileNotFoundError(f"续训目录缺少完整 epoch 断点：{directory}")
        return directory
    base = Path(config["trainer"]["exp_path"]).expanduser()
    if not base.is_absolute() and entry_path is not None:
        base = Path(entry_path).resolve().parent / base
    directory = Path(f"{base}_{datetime.now():%Y-%m-%d-%Hh%Mm%Ss}").resolve()
    directory.parent.mkdir(parents=True, exist_ok=True)
    # exist_ok=False 保证同一秒的重复启动不能覆盖已有实验。
    directory.mkdir(exist_ok=False)
    for name in ("checkpoints", "codes", "logs"):
        (directory / name).mkdir()
    return directory


def report_queue_experiment(experiment_dir):
    """向队列指定的外部事件文件报告实际实验目录，不增加实验内文件。"""
    event_file = os.environ.get("CORE_DSE_QUEUE_EVENT_FILE")
    if not event_file:
        return
    directory = Path(experiment_dir).resolve()
    destination = Path(event_file).expanduser().resolve()
    if destination.is_relative_to(directory):
        raise ValueError("队列事件文件必须保存在实验目录外")
    destination.parent.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(destination, {"experiment_dir": str(directory)})


def _local_module_file(module_name, source_root):
    """将本地模块名解析为源码路径，第三方依赖由版本记录描述。"""
    if not module_name:
        return None
    candidate = source_root.joinpath(*module_name.split("."))
    for path in (candidate.with_suffix(".py"), candidate / "__init__.py"):
        if path.is_file() and path.resolve().is_relative_to(source_root):
            return path.resolve()
    return None


def _source_dependencies(initial_paths, source_root):
    """递归补齐静态导入的本地源码以及包初始化文件。"""
    pending = list(initial_paths)
    sources = set()
    imported_packages = set()
    while pending:
        path = Path(pending.pop()).resolve()
        if path in sources:
            continue
        if not path.is_relative_to(source_root):
            raise ValueError(f"待冻结源码不在项目内：{path}")
        sources.add(path)
        relative = path.relative_to(source_root)
        parent_parts = relative.parts[:-1]
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                package = list(parent_parts)
                if node.level:
                    levels_to_remove = node.level - 1
                    if levels_to_remove:
                        package = package[:-levels_to_remove]
                    prefix = ".".join(package + ([node.module] if node.module else []))
                else:
                    prefix = node.module or ""
                names = [prefix] + [f"{prefix}.{alias.name}".strip(".") for alias in node.names]
            for name in names:
                if not name:
                    continue
                imported_packages.add(name.split(".")[0])
                dependency = _local_module_file(name, source_root)
                if dependency is not None:
                    pending.append(dependency)
        for parent in path.parents:
            if parent == source_root:
                break
            initialization = parent / "__init__.py"
            if initialization.is_file():
                pending.append(initialization)
    return sources, imported_packages


def _environment_info(imported_packages=()):
    """记录运行环境及实际源码引用的软件包版本。"""
    package_names = set(imported_packages) | {
        "torch", "numpy", "soundfile", "pandas", "yaml", "rich", "pesq", "tensorboard"
    }
    package_map = importlib.metadata.packages_distributions()
    distributions = {
        distribution
        for package in package_names
        for distribution in package_map.get(package, [])
    }
    # 续训传入的已记录名称可能是 distribution 名，和 import 名不完全一致。
    for package in package_names:
        try:
            importlib.metadata.version(package)
            distributions.add(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    versions = {}
    for distribution in sorted(distributions, key=str.lower):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            continue
    gpus = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            gpus.append({
                "index": index,
                "name": properties.name,
                "memory_bytes": properties.total_memory,
                "compute_capability": [properties.major, properties.minor],
            })
    return {
        "python": sys.version,
        "python_executable": sys.executable,
        "operating_system": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpus": gpus,
        "packages": versions,
    }


def _data_index_info(config):
    """记录外部训练和验证索引的路径、SHA256 与行数，不复制原索引。"""
    indices = {}
    for split, key in (("train", "train_dataset"), ("validation", "validation_dataset")):
        options = config.get(key, {})
        if not options.get("csv_path"):
            continue
        path = Path(options["csv_path"]).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"{split} 数据索引不存在：{path}")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            next(reader, None)
            count = sum(1 for row in reader if row)
        indices[split] = {"path": str(path), "sha256": _sha256(path), "rows": count}
    return indices


def _inference_only_source(path, source_root):
    """识别仅用于推理评估的模块，避免其变化影响训练源码身份。"""
    relative = Path(path).relative_to(source_root)
    parts = relative.parts
    return parts[:2] == ("utils", "inference") or (
        parts[:2] == ("utils", "evaluation") and relative.name != "validation_metrics.py"
    )


def _prepare_inference_snapshot(config, source_root, model_class):
    """选择匹配任务的推理模板并将 Model 占位绑定为实际训练类。"""
    entries = {
        "extraction_2d": "infer_2D.py", "extraction_3d": "infer_3D.py",
        "doa_separation": "infer_doa_separation.py", "enhancement": "infer_enhancement.py",
        "separation": "infer_separation.py",
    }
    if config["task"] not in entries:
        raise ValueError(f"没有匹配任务的推理入口：{config['task']}")
    entry = source_root / entries[config["task"]]
    inference_config = source_root / "configs" / "cfg_infer.yaml"
    if not entry.is_file() or not inference_config.is_file():
        raise FileNotFoundError(f"项目缺少推理入口或完整推理配置：{entry}，{inference_config}")
    if not model_class.__name__.isidentifier() or model_class.__module__ == "__main__":
        raise ValueError("冻结推理需要从可导入的本地模型模块直接导入模型主类")
    lines = entry.read_text(encoding="utf-8-sig").splitlines()
    markers = [index for index, line in enumerate(lines) if "# FROZEN_MODEL_IMPORT" in line]
    if len(markers) != 1:
        raise ValueError(f"推理入口必须包含唯一的模型绑定标记：{entry}")
    lines[markers[0]] = (
        f"from {model_class.__module__} import {model_class.__name__} as Model  # FROZEN_MODEL_IMPORT"
    )
    generated = "\n".join(lines) + "\n"
    ast.parse(generated, filename=str(entry))
    return entry, inference_config, generated


def _origin_resource_location(source_root):
    """原项目运行时记录来源，从冻结源码另建实验时继承最初资源目录。"""
    information_path = source_root / "experiment_info.json"
    if source_root.name == "codes" and information_path.is_file():
        previous = json.loads(information_path.read_text(encoding="utf-8"))
        origin = previous.get("origin_project_root")
        resources = previous.get("inference", {}).get("resource_root")
        if origin and resources:
            return str(origin), str(resources)
    return str(source_root), str(source_root / "utils" / "evaluation" / "pretrained")


def freeze_experiment(experiment_dir, config, entry_path, model_class, source_root):
    """分别冻结训练与推理源码，保留可编辑推理配置但不复制外部评估权重。"""
    directory = Path(experiment_dir).resolve()
    source_root = Path(source_root).resolve()
    entry_path = Path(entry_path).resolve()
    codes = directory / "codes"
    config_path = directory / "config.yaml"
    if config_path.exists() or any(codes.iterdir()):
        raise FileExistsError(f"原始实验快照不可覆盖：{directory}")
    initial_paths = [entry_path, Path(inspect.getfile(model_class)).resolve()]
    utility_root = source_root / "utils"
    if (utility_root / "__init__.py").is_file():
        initial_paths.append(utility_root / "__init__.py")
    for component in ("training", "data", "tasks", "losses"):
        initial_paths.extend((utility_root / component).rglob("*.py"))
    initial_paths.append(utility_root / "evaluation" / "validation_metrics.py")
    training_sources, training_packages = _source_dependencies(initial_paths, source_root)
    training_sources = {
        source for source in training_sources if not _inference_only_source(source, source_root)
    }
    inference_entry, inference_config, generated_entry = _prepare_inference_snapshot(
        config, source_root, model_class
    )
    inference_initial = [inference_entry, Path(inspect.getfile(model_class)).resolve()]
    for component in ("inference", "evaluation"):
        inference_initial.extend((utility_root / component).rglob("*.py"))
    inference_sources, inference_packages = _source_dependencies(inference_initial, source_root)
    sources = training_sources | inference_sources
    manifest, inference_manifest = {}, {}
    for source in sorted(sources):
        relative = source.relative_to(source_root)
        target = codes / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if source == inference_entry:
            target.write_text(generated_entry, encoding="utf-8", newline="\n")
        else:
            shutil.copy2(source, target)
        checksum = _sha256(target)
        if source in training_sources:
            manifest[relative.as_posix()] = checksum
        if source in inference_sources:
            inference_manifest[relative.as_posix()] = checksum
    requirements = source_root / "requirements.txt"
    if requirements.is_file():
        shutil.copy2(requirements, codes / "requirements.txt")
        manifest["requirements.txt"] = _sha256(codes / "requirements.txt")
        inference_manifest["requirements.txt"] = manifest["requirements.txt"]
    inference_target = codes / "configs" / "cfg_infer.yaml"
    inference_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(inference_config, inference_target)
    origin_root, resource_root = _origin_resource_location(source_root)
    info = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "entry": entry_path.relative_to(source_root).as_posix(),
        "model_class": f"{model_class.__module__}.{model_class.__qualname__}",
        "sources": manifest,
        "origin_project_root": origin_root,
        "inference": {
            "entry": inference_entry.relative_to(source_root).as_posix(),
            "config": "configs/cfg_infer.yaml", "sources": inference_manifest,
            "resource_root": resource_root,
        },
        "environment": _environment_info(training_packages | inference_packages),
        "data_indices": _data_index_info(config),
        "resumes": [],
    }
    _write_json_atomic(codes / "experiment_info.json", info)
    # 完整配置可独立读取，不再依赖原项目内分散的 YAML 预设。
    with config_path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(format_yaml_sections(yaml.safe_dump(config, allow_unicode=True, sort_keys=False)))


def record_resume(experiment_dir, config):
    """追加续训环境及允许变化的运行参数，不覆盖原配置与源码快照。"""
    path = Path(experiment_dir).resolve() / "codes" / "experiment_info.json"
    with path.open(encoding="utf-8") as stream:
        info = json.load(stream)
    info.setdefault("resumes", []).append({
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "runtime": config.get("runtime", {}),
        "data_indices": _data_index_info(config),
        "data_roots": {
            key: config.get(key, {}).get("data_path")
            for key in ("train_dataset", "validation_dataset")
        },
        "environment": _environment_info(info.get("environment", {}).get("packages", {})),
    })
    _write_json_atomic(path, info)


def validate_resume_sources(experiment_dir, source_root):
    """完整续训前比对冻结源码，拒绝以内容变化的同名实现继续原实验。"""
    directory = Path(experiment_dir).resolve()
    source_root = Path(source_root).resolve()
    information_path = directory / "codes" / "experiment_info.json"
    with information_path.open(encoding="utf-8") as stream:
        information = json.load(stream)
    manifest = information.get("sources")
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError(f"原实验缺少有效源码校验清单：{information_path}")
    changed = []
    for filename, expected in manifest.items():
        relative = Path(filename)
        candidate = source_root / relative
        if relative.is_absolute() or not candidate.resolve().is_relative_to(source_root):
            raise ValueError(f"原实验源码清单含越界路径：{filename}")
        if not candidate.is_file():
            changed.append(f"缺少 {filename}")
        elif _sha256(candidate) != expected:
            changed.append(f"内容变化 {filename}")
    if changed:
        details = "；".join(changed)
        frozen_entry = directory / "codes" / information.get("entry", "train_2D.py")
        raise ValueError(
            f"当前源码与原实验不一致，拒绝完整续训：{details}。"
            f"请使用 codes 中的冻结入口 {frozen_entry}，或仅加载权重新建实验。"
        )
