"""冻结训练与匹配推理工具，按 Probe 模型族保存独立可视化配置及兼容身份。"""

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

from utils.data.metadata_cache import target_annotation_sha256
from utils.training.atomic_io import replace_file, read_json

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
        replace_file(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def create_experiment(config, entry_path=None, model_class=None, resume=False):
    """主进程独占创建时间戳实验目录，或定位显式指定的续训目录。"""
    prepared = os.environ.get("CORE_DSE_PREPARED_EXPERIMENT")
    if prepared:
        directory = Path(prepared).resolve()
        if entry_path is None or Path(entry_path).resolve().parent != directory / "codes":
            raise ValueError("预建实验上下文与实际冻结入口不符")
        validate_resume_code(directory, directory / "codes")
        return directory
    resume_path = config.get("runtime", {}).get("resume_path")
    if resume or resume_path:
        if not resume_path:
            raise ValueError("续训必须通过 runtime.resume_path 指定已有实验")
        directory = Path(resume_path).expanduser().resolve()
        if not (directory / "config.yaml").is_file():
            raise FileNotFoundError(f"续训目录缺少 config.yaml：{directory}")
        probe = config.get("workflow_kind") in {"jnf_probe", "spatial_probe"}
        checkpoint_exists = any((directory / "checkpoints" / stage / "progress.tar").is_file() for stage in ("stage1", "stage2")) if probe else (directory / "checkpoints" / "progress.tar").is_file()
        if not checkpoint_exists:
            raise FileNotFoundError(f"续训目录缺少完整 epoch 断点：{directory}")
        return directory
    base = Path(config["trainer"]["exp_path"]).expanduser()
    if not base.is_absolute() and entry_path is not None:
        base = Path(__file__).resolve().parents[2] / base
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


def _local_module_file(module_name, code_root):
    """将本地模块名解析为源码路径，第三方依赖由版本记录描述。"""
    if not module_name:
        return None
    candidate = code_root.joinpath(*module_name.split("."))
    for path in (candidate.with_suffix(".py"), candidate / "__init__.py"):
        if path.is_file() and path.resolve().is_relative_to(code_root):
            return path.resolve()
    return None


def _code_dependencies(initial_paths, code_root, overrides=None):
    """递归补齐静态导入的本地源码以及包初始化文件。"""
    pending = list(initial_paths)
    overrides = {} if overrides is None else overrides
    code_files = set()
    imported_packages = set()
    while pending:
        path = Path(pending.pop()).resolve()
        if path in code_files:
            continue
        if not path.is_relative_to(code_root):
            raise ValueError(f"待冻结源码不在项目内：{path}")
        code_files.add(path)
        relative = path.relative_to(code_root)
        parent_parts = relative.parts[:-1]
        tree = ast.parse(overrides.get(path, path.read_text(encoding="utf-8-sig")), filename=str(path))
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
                dependency = _local_module_file(name, code_root)
                if dependency is not None:
                    pending.append(dependency)
        for parent in path.parents:
            if parent == code_root:
                break
            initialization = parent / "__init__.py"
            if initialization.is_file():
                pending.append(initialization)
    return code_files, imported_packages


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
    """记录外部索引及实际使用标注的路径和 SHA256。"""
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
        target_type = options.get("target_type")
        if target_type is not None:
            indices[split]["annotations"] = {"path": str(path.parent / "annotations.jsonl"),
                                              "sha256": target_annotation_sha256(path, target_type)}
    if config.get("task") == "localization_3d":
        path = Path(config["data_root"]) / "synthesis_metadata.jsonl"
        indices["synthesis_metadata"] = {"path": str(path), "sha256": _sha256(path)}
    return indices


def _inference_only_code(path, code_root):
    """识别仅用于推理评估的模块，避免其变化影响训练源码身份。"""
    relative = Path(path).relative_to(code_root)
    parts = relative.parts
    return parts[:2] == ("utils", "inference") or (
        parts[:2] == ("utils", "evaluation") and relative.name != "validation_metrics.py"
    )


def _bind_probe_template(entry, model_class, probe_class=None):
    """只把显式组件绑定到冻结模板，不扫描 YAML 的 network 名称。"""
    lines = entry.read_text(encoding="utf-8-sig").splitlines()
    for marker, component, alias in (("FROZEN_MODEL_IMPORT", model_class, "Model"), ("FROZEN_PROBE_IMPORT", probe_class, "Probe")):
        if component is None:
            continue
        indices = [index for index, line in enumerate(lines) if f"# {marker}" in line]
        if len(indices) != 1:
            raise ValueError(f"冻结入口缺少唯一 {marker} 标记：{entry}")
        lines[indices[0]] = f"from {component.__module__} import {component.__name__} as {alias}  # {marker}"
    generated = "\n".join(lines) + "\n"
    ast.parse(generated, filename=str(entry))
    return generated


def _prepare_inference_snapshot(config, code_root, model_class, probe_class=None):
    """选择匹配任务的推理模板并将 Model 占位绑定为实际训练类。"""
    entries = {
        "extraction_2d": "infer_2D.py", "extraction_3d": "infer_3D.py",
        "doa_separation": "infer_doa_separation.py", "enhancement": "infer_enhancement.py",
        "separation": "infer_separation.py", "localization_3d": "infer_3D_ssl.py",
    }
    if config["task"] not in entries:
        raise ValueError(f"没有匹配任务的推理入口：{config['task']}")
    entry_name = ("infer_2D_probe.py" if config["task"] == "extraction_2d" else "infer_3D_probe.py") if probe_class is not None else entries[config["task"]]
    frozen_source = code_root.name == "codes"
    entry_folder = code_root if frozen_source else code_root / "scripts" / "inference"
    entry = entry_folder / entry_name
    filename = "cfg_infer_ssl.yaml" if config["task"] == "localization_3d" else "cfg_infer.yaml"
    inference_config = code_root / ("configs" if frozen_source else "configs/inference") / filename
    if not entry.is_file() or not inference_config.is_file():
        raise FileNotFoundError(f"项目缺少推理入口或完整推理配置：{entry}，{inference_config}")
    if not model_class.__name__.isidentifier() or model_class.__module__ == "__main__":
        raise ValueError("冻结推理需要从可导入的本地模型模块直接导入模型主类")
    generated = _bind_probe_template(entry, model_class, probe_class)
    return entry, inference_config, generated


def _prepare_visualization_snapshot(config, code_root, model_class, probe_class):
    """按 Probe 模型族选择配置，已有冻结源码沿用登记的入口和版本。"""
    config_names = {
        "jnf_probe": "cfg_visualize_jnf_probe.yaml",
        "spatial_probe": "cfg_visualize_spatialnet_probe.yaml",
    }
    kind = config.get("workflow_kind")
    if kind not in config_names:
        raise ValueError(f"未知的 Probe 可视化工作流：{kind!r}")
    frozen_source = code_root.name == "codes"
    if frozen_source:
        previous = read_json(code_root / "experiment_info.json").get("visualization", {})
        if not previous.get("entry") or not previous.get("config"):
            raise ValueError("冻结源码缺少已登记的 Probe 可视化入口或配置")
        entry = (code_root / previous["entry"]).resolve()
        relative_config = Path(previous["config"])
        path = (code_root / relative_config).resolve()
        if (relative_config.is_absolute() or ".." in relative_config.parts
                or not entry.is_relative_to(code_root) or not path.is_relative_to(code_root)):
            raise ValueError("冻结 Probe 可视化入口或配置路径越界")
        schema_version = previous.get("schema_version")
    else:
        name = "visualize_2D_probe.py" if config["task"] == "extraction_2d" else "visualize_3D_probe.py"
        entry = code_root / "scripts" / "analysis" / name
        path = code_root / "configs" / "analysis" / config_names[kind]
        relative_config = Path("configs") / config_names[kind]
        schema_version = 2
    if not entry.is_file() or not path.is_file():
        raise FileNotFoundError(f"Probe workflow 缺少可视化入口或配置：{entry}，{path}")
    generated = entry.read_text(encoding="utf-8-sig") if frozen_source else _bind_probe_template(entry, model_class, probe_class)
    return entry, path, generated, relative_config, schema_version


def _write_visualization_snapshot(source, destination):
    """保存模型族绘图预设，清除一次运行的实验、样本和设备选择。"""
    options = yaml.safe_load(source.read_text(encoding="utf-8-sig"))
    options["experiment_dir"] = None
    options["sample_ids"] = []
    options["datasets"] = [{
        "name": "test", "root": None, "csv_path": None,
        "dimension": None, "sample_rate": None, "num_channels": None,
        "target_channel": None, "target_count": None,
    }]
    options["runtime"].update(device="auto", gpu_ids=[0])
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        yaml.safe_dump(options, allow_unicode=True, sort_keys=False), encoding="utf-8", newline="\n",
    )


def _origin_resource_location(code_root):
    """原项目运行时记录来源，从冻结源码另建实验时继承最初资源目录。"""
    information_path = code_root / "experiment_info.json"
    if code_root.name == "codes":
        previous = read_json(information_path)
        return str(previous["origin_code_root"]), str(previous["inference"]["resource_root"])
    return str(code_root), str(code_root / "utils" / "evaluation" / "pretrained")


def freeze_experiment(experiment_dir, config, entry_path, model_class, code_root, components, probe_class=None):
    """冻结训练、推理源码与日志布局身份，保留可编辑推理配置及外部评估权重引用。"""
    from utils.training.training_logger import _TENSORBOARD_LAYOUT_VERSION

    directory = Path(experiment_dir).resolve()
    code_root = Path(code_root).resolve()
    entry_path = Path(entry_path).resolve()
    codes = directory / "codes"
    config_path = directory / "config.yaml"
    if config_path.exists() or any(codes.iterdir()):
        raise FileExistsError(f"原始实验快照不可覆盖：{directory}")
    initial_paths = [entry_path, Path(inspect.getfile(model_class)).resolve()]
    utility_root = code_root / "utils"
    if (utility_root / "__init__.py").is_file():
        initial_paths.append(utility_root / "__init__.py")
    for component in ("training", "data", "tasks", "losses"):
        initial_paths.extend((utility_root / component).rglob("*.py"))
    initial_paths.append(utility_root / "evaluation" / "validation_metrics.py")
    training_code, training_packages = _code_dependencies(initial_paths, code_root)
    training_code = {
        code_path for code_path in training_code if not _inference_only_code(code_path, code_root)
    }
    if config["task"] == "localization_3d":
        training_code.update({utility_root / "inference" / "localization_decoder.py",
                              utility_root / "evaluation" / "localization_metrics.py"})
    inference_entry, inference_config, generated_entry = _prepare_inference_snapshot(
        config, code_root, model_class, probe_class
    )
    inference_initial = [inference_entry, Path(inspect.getfile(model_class)).resolve()]
    for component in ("inference", "evaluation"):
        inference_initial.extend((utility_root / component).rglob("*.py"))
    inference_code, inference_packages = _code_dependencies(inference_initial, code_root, {inference_entry: generated_entry})
    visual_entry, visual_config, generated_visual, visual_code = None, None, None, set()
    visual_relative_config, visual_schema_version = None, None
    if probe_class is not None:
        visual_entry, visual_config, generated_visual, visual_relative_config, visual_schema_version = _prepare_visualization_snapshot(
            config, code_root, model_class, probe_class,
        )
        visual_code, _ = _code_dependencies([visual_entry], code_root, {visual_entry: generated_visual})
        unselected = "plot_spatialnet_probe.py" if config["workflow_kind"] == "jnf_probe" else "plot_jnf_probe.py"
        visual_code = {path for path in visual_code if path.name != unselected}
    code_files = training_code | inference_code | visual_code
    manifest, inference_manifest, visual_manifest = {}, {}, {}
    # 实验冻结入口继续平铺在 codes 根，以便独立启动和续训。
    entries = {entry_path, inference_entry, visual_entry}
    for code_path in sorted(code_files):
        relative = Path(code_path.name) if code_path in entries else code_path.relative_to(code_root)
        target = codes / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if code_path == inference_entry:
            target.write_text(generated_entry, encoding="utf-8", newline="\n")
        elif code_path == visual_entry:
            target.write_text(generated_visual, encoding="utf-8", newline="\n")
        else:
            shutil.copy2(code_path, target)
        checksum = _sha256(target)
        if code_path in training_code:
            manifest[relative.as_posix()] = checksum
        if code_path in inference_code:
            inference_manifest[relative.as_posix()] = checksum
        if code_path in visual_code:
            visual_manifest[relative.as_posix()] = checksum
    requirements = code_root / "requirements.txt"
    if requirements.is_file():
        shutil.copy2(requirements, codes / "requirements.txt")
        manifest["requirements.txt"] = _sha256(codes / "requirements.txt")
        inference_manifest["requirements.txt"] = manifest["requirements.txt"]
    inference_target = codes / "configs" / inference_config.name
    inference_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(inference_config, inference_target)
    origin_root, resource_root = _origin_resource_location(code_root)
    naming_is_current = code_root.name != "codes" or read_json(
        code_root / "experiment_info.json"
    )["inference"].get("supports_zero_based_audio_names", False)
    info = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "tensorboard_layout_version": _TENSORBOARD_LAYOUT_VERSION,
        "entry": entry_path.name,
        "model_class": f"{model_class.__module__}.{model_class.__qualname__}",
        "components": components,
        "code_root": str(codes),
        "code_sha256": manifest,
        "origin_code_root": origin_root,
        "inference": {
            "entry": inference_entry.name,
            "config": inference_target.relative_to(codes).as_posix(), "code_root": str(codes), "code_sha256": inference_manifest,
            "resource_root": resource_root,
            "supports_reference_target_type": True,
            "supports_speech_metrics": True,
            "supports_cer": True,
            "supports_multi_asr": True,
            "supports_audio_retention": True,
            "supports_parallel_metrics": True,
            "supports_flac_output": True,
            "supports_zero_based_audio_names": naming_is_current,
        },
        "environment": _environment_info(training_packages | inference_packages),
        "data_indices": _data_index_info(config),
        "resumes": [],
    }
    if config["task"] == "localization_3d":
        for key in info["inference"]:
            if key.startswith("supports_"):
                info["inference"][key] = False
        info["inference"]["supports_localization"] = True
    if probe_class is not None:
        info["workflow_kind"] = config["workflow_kind"]
        info["visualization"] = {"entry": visual_entry.name, "config": visual_relative_config.as_posix(),
                                 "code_root": str(codes), "code_sha256": visual_manifest}
        if visual_schema_version is not None:
            info["visualization"]["schema_version"] = visual_schema_version
        _write_visualization_snapshot(visual_config, codes / visual_relative_config)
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
        "runtime": config["runtime"],
        "batch_runtime": {key: config["trainer"][key] for key in ("micro_batch_size", "validation_batch_size")},
        "data_indices": _data_index_info(config),
        "data_roots": {
            key: {"csv_path": config[key]["csv_path"],
                  "audio_root": str(Path(config[key]["csv_path"]).parent)}
            for key in ("train_dataset", "validation_dataset")
        },
        "environment": _environment_info(info.get("environment", {}).get("packages", {})),
    })
    _write_json_atomic(path, info)


def validate_resume_code(experiment_dir, code_root):
    """完整续训前比对冻结源码，拒绝以内容变化的同名实现继续原实验。"""
    directory = Path(experiment_dir).resolve()
    code_root = Path(code_root).resolve()
    information_path = directory / "codes" / "experiment_info.json"
    information = read_json(information_path)
    manifest = information.get("code_sha256")
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError(f"原实验缺少有效源码校验清单：{information_path}")
    if information.get("entry") not in manifest:
        raise ValueError("训练源码清单缺少实际入口")
    inference = information.get("inference")
    inference_manifest = inference.get("code_sha256") if isinstance(inference, dict) else None
    if not isinstance(inference_manifest, dict) or not inference_manifest or inference.get("entry") not in inference_manifest:
        raise ValueError("冻结推理源码清单缺失或未包含入口")
    for filename, checksum in inference_manifest.items():
        if filename in manifest and manifest[filename] != checksum:
            raise ValueError(f"训练与推理源码校验清单冲突：{filename}")
    visual_manifest = information.get("visualization", {}).get("code_sha256", {})
    for filename, checksum in visual_manifest.items():
        if filename in manifest and manifest[filename] != checksum or filename in inference_manifest and inference_manifest[filename] != checksum:
            raise ValueError(f"可视化与训练/推理清单冲突：{filename}")
    manifest = {**manifest, **inference_manifest, **visual_manifest}
    expected_python = {filename for filename in manifest if Path(filename).suffix == ".py"}
    actual_python = {path.relative_to(code_root).as_posix() for path in code_root.rglob("*.py")}
    if actual_python != expected_python:
        raise ValueError(f"冻结Python文件集合已改变：新增={sorted(actual_python - expected_python)}，缺失={sorted(expected_python - actual_python)}")
    changed = []
    for filename, expected in manifest.items():
        relative = Path(filename)
        candidate = code_root / relative
        if relative.is_absolute() or not candidate.resolve().is_relative_to(code_root):
            raise ValueError(f"原实验源码清单含越界路径：{filename}")
        if not candidate.is_file():
            changed.append(f"缺少 {filename}")
        elif _sha256(candidate) != expected:
            changed.append(f"内容变化 {filename}")
    if changed:
        details = "；".join(changed)
        frozen_entry = directory / "codes" / information["entry"]
        raise ValueError(
            f"当前源码与原实验不一致，拒绝完整续训：{details}。"
            f"请使用 codes 中的冻结入口 {frozen_entry}，或仅加载权重新建实验。"
        )


def record_model_backend(experiment_dir, backend):
    """记录模型实际计算后端和内部精度，便于核查官方扩展行为。"""
    path = Path(experiment_dir).resolve() / "codes" / "experiment_info.json"
    information = json.loads(path.read_text(encoding="utf-8"))
    previous = information.get("model_runtime_backend")
    if previous is not None and previous != backend:
        raise ValueError("模型计算后端已改变，请新建实验")
    information["model_runtime_backend"] = backend
    _write_json_atomic(path, information)
