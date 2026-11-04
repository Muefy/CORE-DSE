"""加载分层 YAML 配置，展开引用并校验入口、构造参数及训练约束。"""

import inspect
from pathlib import Path

from omegaconf import OmegaConf


def configuration_path(entry_path, default_path):
    """让普通入口读取项目配置，让冻结入口读取实验根目录配置。"""
    folder = Path(entry_path).resolve().parent
    frozen = folder.parent / "config.yaml"
    return str(frozen if folder.name == "codes" and frozen.is_file() else folder / default_path)


def _read_config(path, visited):
    """按声明顺序合并相对引用，并拒绝循环配置引用。"""
    path = Path(path).resolve()
    if path in visited:
        raise ValueError(f"配置存在循环引用：{path}")
    loaded = OmegaConf.load(path)
    if not OmegaConf.is_dict(loaded):
        raise ValueError(f"配置必须是映射：{path}")
    includes = loaded.pop("includes", [])
    merged = OmegaConf.create({})
    for item in includes:
        merged = OmegaConf.merge(merged, _read_config(path.parent / str(item), visited | {path}))
    return OmegaConf.merge(merged, loaded)


def validate_constructor(component, options, label):
    """在创建组件前检查未知参数和缺失必填参数。"""
    try:
        inspect.signature(component).bind(**options)
    except TypeError as error:
        raise ValueError(f"{label}构造参数错误：{error}") from error


def load_training_config(path, model_class, dataset_class, loss_class, expected_task):
    """展开全部配置并核对入口绑定及有效训练设置。"""
    config = OmegaConf.to_container(_read_config(path, set()), resolve=True, throw_on_missing=True)
    project_root = Path(__file__).resolve().parents[2]
    allowed = {"network", "network_config", "task", "exp_info", "data_root", "trainer",
               "runtime", "optimizer", "scheduler", "loss", "train_dataset", "validation_dataset"}
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"未知顶层配置：{sorted(unknown)}")
    if config["task"] != expected_task:
        raise ValueError(f"入口任务为 {expected_task}，配置任务为 {config['task']}")
    actual_name = model_class.__module__.split(".")[-1]
    if config["network"] != actual_name:
        raise ValueError(f"配置模型 {config['network']} 与实际导入 {actual_name} 不符")
    if not isinstance(config["exp_info"], str):
        raise ValueError("exp_info 必须为字符串，可使用 YAML 多行字符串")
    schemas = {
        "trainer": {"epochs", "exp_path", "global_batch_size", "micro_batch_size", "samples_per_epoch", "clip_grad_norm", "keep_top_k"},
        "runtime": {"device", "gpu_ids", "cpu_processes", "num_workers", "seed", "deterministic", "resume_path", "init_checkpoint", "log_interval", "tensorboard", "validation_batch_size", "cpu_threads"},
        "scheduler": {"type", "warmup_ratio", "min_lr", "factor", "patience", "threshold", "threshold_mode", "cooldown", "eps"},
    }
    for section, keys in schemas.items():
        if set(config[section]) - keys:
            raise ValueError(f"{section} 存在未知字段：{sorted(set(config[section]) - keys)}")
    for key in ("epochs", "global_batch_size", "micro_batch_size", "samples_per_epoch", "keep_top_k"):
        if not isinstance(config["trainer"][key], int) or config["trainer"][key] < 1:
            raise ValueError(f"trainer.{key} 必须为正整数")
    if config["trainer"]["keep_top_k"] != 5:
        raise ValueError("首版检查点固定保留每榜前5")
    runtime = config["runtime"]
    for field in ("resume_path", "init_checkpoint"):
        if runtime[field]:
            value = Path(runtime[field]).expanduser()
            runtime[field] = str((value if value.is_absolute() else project_root / value).resolve())
    prefix = Path(config["trainer"]["exp_path"]).expanduser()
    config["trainer"]["exp_path"] = str((prefix if prefix.is_absolute() else project_root / prefix).resolve())
    if runtime["resume_path"] and runtime["init_checkpoint"]:
        raise ValueError("完整续训与权重初始化不能同时配置")
    if runtime["device"] not in {"auto", "cpu", "cuda"}:
        raise ValueError("runtime.device 必须是 auto、cpu 或 cuda")
    for key in ("cpu_processes", "validation_batch_size", "log_interval", "cpu_threads"):
        if not isinstance(runtime[key], int) or runtime[key] < 1:
            raise ValueError(f"runtime.{key} 必须为正整数")
    if not isinstance(runtime["num_workers"], int) or runtime["num_workers"] < 0:
        raise ValueError("runtime.num_workers 必须为非负整数")
    if not isinstance(runtime["seed"], int):
        raise ValueError("runtime.seed 必须为整数")
    if config["trainer"]["clip_grad_norm"] <= 0:
        raise ValueError("梯度裁剪阈值必须为正数")
    validate_constructor(model_class, config["network_config"], "模型")
    validate_constructor(loss_class, config["loss"], "损失")
    for section, train in (("train_dataset", True), ("validation_dataset", False)):
        options = config[section]
        options.setdefault("seed", runtime["seed"])
        options.setdefault("num_channels", config["network_config"].get("n_channels", 6))
        options.setdefault("train", train)
        if options["seed"] != runtime["seed"] or options["train"] != train:
            raise ValueError(f"{section} 的 seed/train 必须与运行任务一致")
        if not train and options.get("random_start_point", False):
            raise ValueError("验证必须使用固定起点")
        for field in ("data_path", "csv_path", "clean_path"):
            if options.get(field):
                value = Path(options[field]).expanduser()
                options[field] = str((value if value.is_absolute() else project_root / value).resolve())
        if options["num_channels"] != config["network_config"].get("n_channels", 6):
            raise ValueError(f"{section} 通道数与模型不符")
        validate_constructor(dataset_class, options, section)
    if config["train_dataset"].get("sample_rate", 16000) != config["validation_dataset"].get("sample_rate", 16000):
        raise ValueError("训练和验证采样率必须一致")
    return config
