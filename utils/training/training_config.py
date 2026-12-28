"""读取完整 YAML，兼容周期保存比例默认值，校验任务、训练参数及外部实验输出路径。"""

import copy
import inspect
import math
from collections.abc import Mapping
from pathlib import Path

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException

from data.output.audio_paths import REFERENCE_TYPES


def configuration_path(entry_path, default_path):
    """让普通入口读取项目配置，让冻结入口读取实验根目录配置。"""
    folder = Path(entry_path).resolve().parent
    frozen = folder.parent / "config.yaml"
    code_root = Path(__file__).resolve().parents[2]
    return str(frozen if folder.name == "codes" and frozen.is_file() else code_root / default_path)


def format_yaml_sections(text):
    """在 YAML 顶层配置大类之间保留一个空行。"""
    lines = []
    for line in text.splitlines():
        if line and not line[0].isspace() and not line.startswith(("#", "---")) and ":" in line:
            if lines and lines[-1].strip():
                lines.append("")
        lines.append(line)
    return "\n".join(lines).rstrip() + "\n"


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


def _copy_mapping(value, label):
    """复制普通字典或 OmegaConf 映射，并保留尚未展开的变量引用。"""
    if OmegaConf.is_dict(value):
        return OmegaConf.to_container(value, resolve=False)
    if isinstance(value, dict):
        return copy.deepcopy(value)
    raise ValueError(f"{label} 必须是字典或 OmegaConf 映射")


def apply_config_overrides(loaded, overrides=None, replace_sections=None):
    """不修改输入，先整体替换指定顶层配置节，再递归合并字段覆盖。"""
    config = OmegaConf.create(_copy_mapping(loaded, "训练配置"))
    if replace_sections is not None:
        replacements = _copy_mapping(replace_sections, "replace_sections")
        for section, value in replacements.items():
            if not isinstance(section, str) or not section or "." in section:
                raise ValueError("replace_sections 的键必须是顶层配置节名称")
            config[section] = value
    if overrides is not None:
        config = OmegaConf.merge(config, _copy_mapping(overrides, "overrides"))
    if "includes" in config:
        raise ValueError("不再支持 includes，请将本次实验的完整参数写入同一个 YAML")
    return config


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


def resolve_experiment_paths(config, project_root):
    """规范化实验根目录和输出前缀，禁止实验结果写入项目源码目录。"""
    project_root = Path(project_root).resolve()
    root = None
    # 旧冻结配置仍可沿用显式 exp_path，新配置通过 exp_root 统一管理。
    if "exp_root" in config:
        value = config["exp_root"]
        if not isinstance(value, str) or not value.strip():
            raise ValueError("exp_root 必须是非空绝对路径字符串")
        root = Path(value).expanduser()
        if not root.is_absolute():
            raise ValueError("exp_root 必须使用服务器硬盘的绝对路径")
        root = root.resolve()
        if root.is_relative_to(project_root):
            raise ValueError("exp_root 必须位于项目目录之外")
        config["exp_root"] = str(root)
    exp_path = Path(_resolve_path(config["trainer"]["exp_path"], project_root, "trainer.exp_path"))
    if exp_path.is_relative_to(project_root):
        raise ValueError("trainer.exp_path 必须位于项目目录之外")
    if root is not None and (exp_path == root or not exp_path.is_relative_to(root)):
        raise ValueError("trainer.exp_path 必须位于 exp_root 之下")
    config["trainer"]["exp_path"] = str(exp_path)


def _validate_finite_values(value, location="config"):
    """递归拒绝非有限数值，避免NaN绕过范围判断。"""
    if isinstance(value, dict):
        for key, item in value.items():
            _validate_finite_values(item, f"{location}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_finite_values(item, f"{location}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{location} 必须为有限数值")


def training_target_type(config):
    """从训练 YAML 或已展开的实验配置中读取共享监督目标。"""
    datasets = (config.get("train_dataset"), config.get("validation_dataset"))
    train, valid = (section.get("target_type") if isinstance(section, Mapping) else None for section in datasets)
    if "target_type" in config:
        target_type = config["target_type"]
        consistent = train in (None, target_type) and valid in (None, target_type)
    else:
        target_type = train
        consistent = train == valid
    if target_type is not None and target_type not in REFERENCE_TYPES:
        raise ValueError("target_type 必须为 early_reb、direct、dry 或 null")
    if not consistent:
        raise ValueError("训练和验证须使用同一个 target_type，请在 YAML 顶层设置")
    return target_type


def validate_resume_target_type(config, saved):
    """核对本次训练与原实验使用同一种监督目标。"""
    if training_target_type(config) != training_target_type(saved):
        raise ValueError("续训的 target_type 与原实验不一致，请新建实验")


def _validate_localization(config, project_root):
    """核对定位监督、阵列模板、角度统计和训练精度。"""
    network, trainer = config["network_config"], config["trainer"]
    config["data_root"] = _resolve_path(config["data_root"], project_root, "data_root")
    if config["runtime"]["device"] != "cuda" or trainer["precision"] not in ("bf16", "fp32"):
        raise ValueError("IPDNet2 使用 CUDA，precision 须为 bf16 或 fp32")
    if trainer["samples_per_epoch"] % trainer["global_batch_size"]:
        raise ValueError("每轮抽样数须能被全局批量整除")
    for field in ("max_sources", "sample_rate", "n_fft", "hop_length", "time_pool"):
        if type(network.get(field)) is not int or network[field] < 1:
            raise ValueError(f"network_config.{field} 必须为正整数")
    if network["max_sources"] > 5 or network["n_channels"] < 2:
        raise ValueError("定位至少需要两通道，支持 1 至 5 个槽位")
    head = network.get("head")
    if head not in ("dpipd", "sh_bottleneck", "sh_direct"):
        raise ValueError("定位输出头须为 dpipd、sh_bottleneck 或 sh_direct")
    if head != "dpipd" and network.get("variant") != "large":
        raise ValueError("球谐输出头仅支持 large 模型")
    speed, threshold = config["loss"]["sound_speed"], config["decoder"]["presence_mse"]
    if type(speed) not in (int, float) or speed <= 0:
        raise ValueError("定位声速必须为正数")
    if type(threshold) not in (int, float) or threshold < 0:
        raise ValueError("presence_mse 须为非负数")
    limits = config["decoder"]["elevation_range_deg"]
    if (not isinstance(limits, list) or len(limits) != 2 or any(type(x) not in (int, float) for x in limits)
            or not 0 <= limits[0] < limits[1] <= 90):
        raise ValueError("定位俯仰范围须满足 0 ≤ 下限 < 上限 ≤ 90")
    angles = config["metrics"]["tolerances_deg"]
    if (not isinstance(angles, list) or any(type(x) is not int or not 1 <= x <= 180 for x in angles)
            or angles != sorted(set(angles)) or 5 not in angles):
        raise ValueError("tolerances_deg 须为严格递增的 1 至 180 度整数列表，并包含 5 度")


def _bind_localization_dataset(config, options, section):
    """将槽位和采样率与模型对齐，拒绝无效的定位片段。"""
    network = config["network_config"]
    if not options.get("csv_path") or "records" in options:
        raise ValueError(f"{section} 必须指定 csv_path，几何记录由训练入口准备")
    if options.get("sample_rate") != network["sample_rate"]:
        raise ValueError(f"{section} 采样率与模型不符")
    if options.setdefault("max_sources", network["max_sources"]) != network["max_sources"]:
        raise ValueError(f"{section} 槽位数与模型不符")
    limit = options.get("num_data_tot")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError(f"{section}.num_data_tot 必须为正整数或 null")
    seconds = options.get("length_in_seconds", 4)
    minimum = max(network["n_fft"] // 2 + 1, (network["time_pool"] - 1) * network["hop_length"])
    if type(seconds) not in (int, float) or round(seconds * network["sample_rate"]) < minimum:
        raise ValueError(f"{section} 至少需要 {minimum} 个采样点")


def load_training_config(
    path, model_class, dataset_class, loss_class, expected_task,
    overrides=None, replace_sections=None,
):
    """先替换配置节和覆盖字段，再注入任务、展开变量并校验实际训练参数。"""
    if model_class is None:
        raise ValueError("此入口尚未绑定实际模型，请先直接导入 Model 并填写 network_config")
    if not isinstance(expected_task, str) or not expected_task:
        raise ValueError("训练入口必须提供非空 expected_task")
    loaded = apply_config_overrides(_read_config(path), overrides, replace_sections)
    if "network" not in loaded:
        raise ValueError("训练配置必须显式填写非空 network 名称")
    if "task" in loaded and loaded["task"] != expected_task:
        raise ValueError(f"配置元数据 task={loaded['task']} 与入口绑定 {expected_task} 不符")
    loaded["task"] = expected_task
    try:
        config = OmegaConf.to_container(loaded, resolve=True, throw_on_missing=True)
    except OmegaConfBaseException as error:
        raise ValueError(f"训练配置变量展开失败，请检查同文件字段引用：{error}") from error
    _validate_finite_values(config)
    project_root = Path(__file__).resolve().parents[2]
    optional = {"data_root", "exp_root", "target_type"}
    required = {"network", "network_config", "task", "exp_info", "trainer", "runtime",
                "optimizer", "scheduler", "loss", "train_dataset", "validation_dataset"}
    localization = expected_task == "localization_3d"
    if localization:
        required.update({"data_root", "decoder", "metrics"})
        optional = {"exp_root", "array_geometry"}
    unknown = set(config) - required - optional
    missing = required - set(config)
    if unknown:
        raise ValueError(f"未知顶层配置：{sorted(unknown)}")
    if missing:
        raise ValueError(f"训练配置缺少必填大类：{sorted(missing)}")
    if not isinstance(config["exp_info"], str):
        raise ValueError("exp_info 必须为字符串，可使用 YAML 多行字符串")
    if not isinstance(config["network"], str) or not config["network"].strip():
        raise ValueError("network 必须是非空名称字符串，可与模型模块名不同")
    schemas = {
        "trainer": {"epochs", "exp_path", "global_batch_size", "micro_batch_size", "validation_batch_size", "samples_per_epoch", "clip_grad_norm", "keep_top_k", "checkpoint_interval_ratio"},
        "runtime": {"device", "gpu_ids", "cpu_processes", "num_workers", "seed", "deterministic", "resume_path", "init_checkpoint", "log_interval", "tensorboard", "cpu_threads", "auto_evaluate"},
        "scheduler": {"type", "warmup_ratio", "min_lr", "factor", "patience", "threshold", "threshold_mode", "cooldown", "eps"},
    }
    if localization:
        schemas["trainer"].add("precision")
        schemas["loss"] = {"sound_speed"}
        schemas["decoder"] = {"elevation_range_deg", "presence_mse"}
        schemas["metrics"] = {"tolerances_deg"}
    for section, keys in schemas.items():
        if not isinstance(config[section], dict):
            raise ValueError(f"{section} 必须是映射")
        required = keys if section != "scheduler" else {"type", "min_lr"}
        if section == "trainer":
            required = keys - {"checkpoint_interval_ratio"}
        if section == "runtime":
            required = keys - {"log_interval"}
        if section == "scheduler" and config[section].get("type") == "warmup_cosine":
            required.add("warmup_ratio")
        _check_fields(config, section, keys, required)
    for section in ("network_config", "optimizer", "loss", "train_dataset", "validation_dataset"):
        if not isinstance(config[section], dict):
            raise ValueError(f"{section} 必须是映射")
    target_type = training_target_type(config)
    if target_type is None:
        config.pop("target_type", None)
    else:
        config["target_type"] = target_type
    if not {"type", "lr"} <= set(config["optimizer"]):
        raise ValueError("optimizer 必须显式配置 type 和 lr")
    for key in ("epochs", "global_batch_size", "micro_batch_size", "validation_batch_size", "samples_per_epoch", "keep_top_k"):
        if type(config["trainer"][key]) is not int or config["trainer"][key] < 1:
            raise ValueError(f"trainer.{key} 必须为正整数")
    if config["trainer"]["keep_top_k"] not in {3, 5}:
        raise ValueError("新实验固定保留每榜前3，旧版配置可使用 5")
    ratio = config["trainer"].setdefault("checkpoint_interval_ratio", 0.1)
    if type(ratio) not in (int, float) or not 0 < ratio <= 1:
        raise ValueError("trainer.checkpoint_interval_ratio 必须为 (0, 1] 范围内的数值")
    runtime = config["runtime"]
    runtime.setdefault("log_interval", 5)
    for field in ("resume_path", "init_checkpoint"):
        if runtime[field]:
            runtime[field] = _resolve_path(runtime[field], project_root, f"runtime.{field}")
    resolve_experiment_paths(config, project_root)
    if runtime["resume_path"] and runtime["init_checkpoint"]:
        raise ValueError("完整续训与权重初始化不能同时配置")
    if runtime["resume_path"]:
        saved = _read_config(Path(runtime["resume_path"]) / "config.yaml")
        validate_resume_target_type(config, saved)
        saved_keep_top_k = OmegaConf.select(saved, "trainer.keep_top_k")
        if type(saved_keep_top_k) is not int or saved_keep_top_k not in {3, 5}:
            raise ValueError("原始实验的 trainer.keep_top_k 不合法")
        config["trainer"]["keep_top_k"] = saved_keep_top_k
        if "checkpoint_interval_ratio" not in saved["trainer"]:
            if ratio != 0.1:
                raise ValueError("旧冻结实验仅支持 10% 周期保存，调整比例须新建实验")
            config["trainer"].pop("checkpoint_interval_ratio")
    else:
        config["trainer"]["keep_top_k"] = 3
    if runtime["device"] not in {"auto", "cpu", "cuda"}:
        raise ValueError("runtime.device 必须是 auto、cpu 或 cuda")
    for key in ("cpu_processes", "log_interval", "cpu_threads"):
        if type(runtime[key]) is not int or runtime[key] < 1:
            raise ValueError(f"runtime.{key} 必须为正整数")
    if type(runtime["num_workers"]) is not int or runtime["num_workers"] < 0:
        raise ValueError("runtime.num_workers 必须为非负整数")
    if type(runtime["seed"]) is not int or not 0 <= runtime["seed"] < 2**32:
        raise ValueError("runtime.seed 必须为[0,2^32)整数")
    for field in ("deterministic", "tensorboard", "auto_evaluate"):
        if not isinstance(runtime[field], bool):
            raise ValueError(f"runtime.{field} 必须为布尔值")
    if type(config["trainer"]["clip_grad_norm"]) not in (int, float) or config["trainer"]["clip_grad_norm"] <= 0:
        raise ValueError("梯度裁剪阈值必须为正数")
    schedule_type = config["scheduler"]["type"]
    scheduler_allowed = {
        "warmup_cosine": {"type", "warmup_ratio", "min_lr"},
        "plateau": {"type", "min_lr", "factor", "patience", "threshold", "threshold_mode", "cooldown", "eps"},
    }
    if schedule_type not in scheduler_allowed or set(config["scheduler"]) - scheduler_allowed[schedule_type]:
        raise ValueError("scheduler类型无效或包含其他调度类型的参数")
    for name in ("patience", "cooldown"):
        value = config["scheduler"].get(name, 0)
        if type(value) is not int or value < 0:
            raise ValueError(f"scheduler.{name} 必须为非负整数")
    if type(runtime["gpu_ids"]) is not list or any(type(item) is not int or item < 0 for item in runtime["gpu_ids"]):
        raise ValueError("runtime.gpu_ids 必须是非负整数列表")
    channels = config["network_config"].get("n_channels")
    if type(channels) is not int or channels < 1:
        raise ValueError("network_config.n_channels 必须显式为正整数")
    validate_constructor(model_class, config["network_config"], "模型")
    if localization:
        _validate_localization(config, project_root)
    else:
        validate_constructor(loss_class, config["loss"], "损失")
    for section, train in (("train_dataset", True), ("validation_dataset", False)):
        options = config[section]
        if target_type is None:
            options.pop("target_type", None)
        else:
            options["target_type"] = target_type
        options.setdefault("seed", runtime["seed"])
        options.setdefault("num_channels", channels)
        options.setdefault("train", train)
        if options["seed"] != runtime["seed"] or options["train"] != train:
            raise ValueError(f"{section} 的 seed/train 必须与运行任务一致")
        if not train and options.get("random_start_point", False):
            raise ValueError("验证必须使用固定起点")
        if options.get("csv_path"):
            options["csv_path"] = _resolve_path(options["csv_path"], project_root, f"{section}.csv_path")
        if options["num_channels"] != channels:
            raise ValueError(f"{section} 通道数与模型不符")
        if localization:
            _bind_localization_dataset(config, options, section)
        validate_constructor(dataset_class, options, section)
    if config["train_dataset"].get("sample_rate", 16000) != config["validation_dataset"].get("sample_rate", 16000):
        raise ValueError("训练和验证采样率必须一致")
    if localization:
        from utils.data.dataloader_localization import bind_array_geometry
        train = Path(config["train_dataset"]["csv_path"])
        valid = Path(config["validation_dataset"]["csv_path"])
        if train.parent.name == valid.parent.name:
            raise ValueError("定位训练和验证必须使用不同划分")
        bind_array_geometry(config)
    return config
