"""读取单个完整 YAML，补齐入口元数据并校验同文件引用、组件参数与训练约束。"""

import inspect
from pathlib import Path

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException


def configuration_path(entry_path, default_path):
    """让普通入口读取项目配置，让冻结入口读取实验根目录配置。"""
    folder = Path(entry_path).resolve().parent
    frozen = folder.parent / "config.yaml"
    return str(frozen if folder.name == "codes" and frozen.is_file() else folder / default_path)


def _read_config(path):
    """只读取指定 YAML 文件，拒绝任何外部配置合并。"""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"训练配置不存在：{path}")
    loaded = OmegaConf.load(path)
    if not OmegaConf.is_dict(loaded):
        raise ValueError(f"配置必须是映射：{path}")
    if "includes" in loaded:
        raise ValueError("不再支持 includes，请将本次实验的完整参数写入同一个 YAML")
    return loaded


def validate_constructor(component, options, label):
    """在创建组件前检查未知参数和缺失必填参数。"""
    if component is None:
        raise ValueError(f"{label}尚未绑定，请在训练入口直接导入实际组件")
    if not isinstance(options, dict):
        raise ValueError(f"{label}参数必须是映射")
    try:
        signature = inspect.signature(component)
        signature.bind(**options)
    except TypeError as error:
        raise ValueError(f"{label}构造参数错误：{error}") from error
    if inspect.isclass(component) and any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    ):
        accepted = set()
        for base in component.__mro__:
            parameters = inspect.signature(base).parameters
            accepted.update(name for name, parameter in parameters.items() if parameter.kind in {
                inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY,
            })
            if not any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
                unknown = set(options) - accepted
                if unknown:
                    raise ValueError(f"{label}存在未知参数：{sorted(unknown)}")
                break


def _check_fields(config, section, allowed, required):
    """检查一节配置的映射类型、未知字段和必填字段。"""
    if not isinstance(config[section], dict):
        raise ValueError(f"{section} 必须是映射")
    unknown = set(config[section]) - allowed
    missing = required - set(config[section])
    if unknown:
        raise ValueError(f"{section} 存在未知字段：{sorted(unknown)}")
    if missing:
        raise ValueError(f"{section} 缺少必填字段：{sorted(missing)}")


def _resolve_path(value, project_root, label):
    """按项目根目录解析显式路径，拒绝空路径或非字符串值。"""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} 必须是非空路径字符串")
    path = Path(value).expanduser()
    return str((path if path.is_absolute() else project_root / path).resolve())


def load_training_config(path, model_class, dataset_class, loss_class, expected_task):
    """注入入口的模型与任务信息，再展开单文件变量并校验实际训练参数。"""
    if model_class is None:
        raise ValueError("此入口尚未绑定实际模型，请先直接导入 Model 并填写 network_config")
    if not isinstance(expected_task, str) or not expected_task:
        raise ValueError("训练入口必须提供非空 expected_task")
    loaded = _read_config(path)
    actual_name = model_class.__module__.split(".")[-1]
    for key, actual in (("network", actual_name), ("task", expected_task)):
        if key in loaded and loaded[key] != actual:
            raise ValueError(f"配置元数据 {key}={loaded[key]} 与入口绑定 {actual} 不符")
        loaded[key] = actual
    try:
        config = OmegaConf.to_container(loaded, resolve=True, throw_on_missing=True)
    except OmegaConfBaseException as error:
        raise ValueError(f"训练配置变量展开失败，请检查同文件字段引用：{error}") from error
    project_root = Path(__file__).resolve().parents[2]
    allowed = {"network", "network_config", "task", "exp_info", "data_root", "trainer",
               "runtime", "optimizer", "scheduler", "loss", "train_dataset", "validation_dataset"}
    unknown = set(config) - allowed
    missing = allowed - {"data_root"} - set(config)
    if unknown:
        raise ValueError(f"未知顶层配置：{sorted(unknown)}")
    if missing:
        raise ValueError(f"训练配置缺少必填大类：{sorted(missing)}")
    if not isinstance(config["exp_info"], str):
        raise ValueError("exp_info 必须为字符串，可使用 YAML 多行字符串")
    schemas = {
        "trainer": {"epochs", "exp_path", "global_batch_size", "micro_batch_size", "samples_per_epoch", "clip_grad_norm", "keep_top_k"},
        "runtime": {"device", "gpu_ids", "cpu_processes", "num_workers", "seed", "deterministic", "resume_path", "init_checkpoint", "log_interval", "tensorboard", "validation_batch_size", "cpu_threads"},
        "scheduler": {"type", "warmup_ratio", "min_lr", "factor", "patience", "threshold", "threshold_mode", "cooldown", "eps"},
    }
    for section, keys in schemas.items():
        if not isinstance(config[section], dict):
            raise ValueError(f"{section} 必须是映射")
        required = keys if section != "scheduler" else {"type", "min_lr"}
        if section == "scheduler" and config[section].get("type") == "warmup_cosine":
            required.add("warmup_ratio")
        _check_fields(config, section, keys, required)
    for section in ("network_config", "optimizer", "loss", "train_dataset", "validation_dataset"):
        if not isinstance(config[section], dict):
            raise ValueError(f"{section} 必须是映射")
    if not {"type", "lr"} <= set(config["optimizer"]):
        raise ValueError("optimizer 必须显式配置 type 和 lr")
    for key in ("epochs", "global_batch_size", "micro_batch_size", "samples_per_epoch", "keep_top_k"):
        if not isinstance(config["trainer"][key], int) or config["trainer"][key] < 1:
            raise ValueError(f"trainer.{key} 必须为正整数")
    if config["trainer"]["keep_top_k"] != 5:
        raise ValueError("首版检查点固定保留每榜前5")
    runtime = config["runtime"]
    for field in ("resume_path", "init_checkpoint"):
        if runtime[field]:
            runtime[field] = _resolve_path(runtime[field], project_root, f"runtime.{field}")
    config["trainer"]["exp_path"] = _resolve_path(
        config["trainer"]["exp_path"], project_root, "trainer.exp_path"
    )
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
    for field in ("deterministic", "tensorboard"):
        if not isinstance(runtime[field], bool):
            raise ValueError(f"runtime.{field} 必须为布尔值")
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
                options[field] = _resolve_path(options[field], project_root, f"{section}.{field}")
        if options["num_channels"] != config["network_config"].get("n_channels", 6):
            raise ValueError(f"{section} 通道数与模型不符")
        validate_constructor(dataset_class, options, section)
    if config["train_dataset"].get("sample_rate", 16000) != config["validation_dataset"].get("sample_rate", 16000):
        raise ValueError("训练和验证采样率必须一致")
    return config
