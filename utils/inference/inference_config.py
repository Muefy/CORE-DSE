"""读取独立推理 YAML，合并任务差异，并从训练快照补齐不可猜测的模型数据参数。"""

import copy
import json
from pathlib import Path

import yaml
from omegaconf import OmegaConf

from utils.training.training_config import apply_config_overrides, format_yaml_sections


TASK_ENTRIES = {
    "enhancement": "infer_enhancement.py", "extraction_2d": "infer_2D.py",
    "extraction_3d": "infer_3D.py", "separation": "infer_separation.py",
    "doa_separation": "infer_doa_separation.py",
}
METRIC_GROUPS = {
    "signal": {"snr", "snri", "si_snr", "si_snri", "sdr", "sdri", "si_sdr", "si_sdri"},
    "perceptual": {"pesq", "stoi", "estoi"}, "separation": {"sir", "sar"},
    "non_intrusive": {"dnsmos", "nisqa", "srmr"},
}


def read_json(path):
    """读取 UTF-8 的实验或进程协议记录。"""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def absolute_path(value, base):
    """将显式路径相对指定基准解析，绝不依赖启动工作目录。"""
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("显式路径必须是非空字符串或 Path，缺省路径请使用 null")
    path = Path(value).expanduser()
    return (path if path.is_absolute() else Path(base) / path).resolve()


def write_yaml(path, configuration):
    """保存完整配置，保持 YAML 顶层大类之间的空行。"""
    Path(path).write_text(format_yaml_sections(yaml.safe_dump(configuration, allow_unicode=True, sort_keys=False)), encoding="utf-8")


def read_inference_options(path, overrides=None, replace_sections=None):
    """先整节替换、再递归覆盖，保留引用直到实验路径已确定。"""
    options_path = Path(path).expanduser().resolve()
    if not options_path.is_file():
        raise FileNotFoundError(f"推理 YAML 不存在：{options_path}")
    configuration = OmegaConf.load(options_path)
    return apply_config_overrides(configuration, overrides=overrides, replace_sections=replace_sections)


def load_inference_config(experiment_dir, path, expected_task, overrides=None, replace_sections=None):
    """严格校验运行配置，并用冻结训练参数补齐每个测试集的默认参数。"""
    experiment = Path(experiment_dir).expanduser().resolve()
    information = read_json(experiment / "codes" / "experiment_info.json")
    train = yaml.safe_load((experiment / "config.yaml").read_text(encoding="utf-8"))
    if train.get("task") != expected_task:
        raise ValueError(f"推理入口任务 {expected_task} 与训练快照 {train.get('task')} 不一致")
    loaded = read_inference_options(path, overrides, replace_sections)
    if loaded.get("experiment_dir") and absolute_path(loaded.experiment_dir, Path(path).resolve().parent) != experiment:
        raise ValueError("推理配置 experiment_dir 与冻结实验目录不一致")
    loaded["experiment_dir"] = str(experiment)
    config = OmegaConf.to_container(loaded, resolve=True, throw_on_missing=True)
    allowed = {"exp_info", "experiment_dir", "mode", "prediction_run", "checkpoint", "datasets", "runtime", "metrics", "resources"}
    if set(config) != allowed:
        raise ValueError(f"推理配置大类不符，缺少={sorted(allowed-set(config))}，未知={sorted(set(config)-allowed)}")
    if not isinstance(config["exp_info"], str) or config["mode"] not in {"infer", "evaluate", "infer_evaluate"}:
        raise ValueError("exp_info 必须是字符串，mode 必须为 infer、evaluate 或 infer_evaluate")
    if not isinstance(config["checkpoint"], dict) or set(config["checkpoint"]) != {"metric", "rank", "file"}:
        raise ValueError("checkpoint 必须配置 metric、rank、file")
    checkpoint = config["checkpoint"]
    if checkpoint["metric"] not in {"loss", "pesq", "si_sdr"} or type(checkpoint["rank"]) is not int or checkpoint["rank"] < 1:
        raise ValueError("checkpoint 榜单或 rank 不合法")
    if checkpoint["file"] is not None and (not isinstance(checkpoint["file"], str) or not checkpoint["file"].strip()):
        raise ValueError("checkpoint.file 必须是文件路径字符串或 null")
    runtime = config["runtime"]
    runtime_keys = {"device", "gpu_ids", "cpu_threads", "metric_device", "seed", "deterministic"}
    if not isinstance(runtime, dict) or set(runtime) != runtime_keys:
        raise ValueError(f"runtime 必须显式配置 {sorted(runtime_keys)}")
    if runtime["device"] not in {"auto", "cpu", "cuda"} or runtime["metric_device"] not in {"cpu", "cuda"}:
        raise ValueError("runtime.device 或 metric_device 不合法")
    ids = runtime["gpu_ids"]
    if not isinstance(ids, list) or any(type(item) is not int or item < 0 for item in ids) or len(ids) != len(set(ids)):
        raise ValueError("gpu_ids 必须为不重复的非负整数列表")
    if runtime["device"] == "cuda" and not ids:
        raise ValueError("CUDA 推理至少需要一个 gpu_ids")
    if type(runtime["cpu_threads"]) is not int or runtime["cpu_threads"] < 1 or type(runtime["seed"]) is not int:
        raise ValueError("cpu_threads 必须为正整数，seed 必须为整数")
    if not isinstance(runtime["deterministic"], bool):
        raise ValueError("deterministic 必须为布尔值")
    if not isinstance(config["metrics"], dict) or set(config["metrics"]) != set(METRIC_GROUPS):
        raise ValueError("metrics 必须包含 signal、perceptual、separation、non_intrusive 四组")
    for group, names in METRIC_GROUPS.items():
        if not isinstance(config["metrics"][group], dict) or set(config["metrics"][group]) != names:
            raise ValueError(f"metrics.{group} 的指标键不完整或存在未知键")
        if any(not isinstance(value, bool) for value in config["metrics"][group].values()):
            raise ValueError(f"metrics.{group} 的各指标必须为布尔值")
    if not isinstance(config["resources"], dict) or set(config["resources"]) != {"root"}:
        raise ValueError("resources 只允许 root")
    resource = config["resources"]["root"]
    if resource is None:
        resource = information.get("inference", {}).get("resource_root")
        if not resource and information.get("origin_project_root"):
            resource = str(Path(information["origin_project_root"]) / "utils" / "evaluation" / "pretrained")
    if not resource:
        raise ValueError("快照缺少原始资源目录，请显式填写 resources.root")
    config["resources"]["root"] = str(absolute_path(resource, experiment))
    if config["prediction_run"] is not None:
        config["prediction_run"] = str(absolute_path(config["prediction_run"], experiment))
    if config["mode"] == "evaluate" and not config["prediction_run"]:
        raise ValueError("evaluate 必须通过 prediction_run 指定已有推理 run")
    datasets = config["datasets"]
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("datasets 必须为非空列表")
    data_defaults = train.get("validation_dataset", {})
    names = set()
    fields = {"name", "root", "noisy_dir", "clean_dir", "csv_path", "dimension", "filename_column", "doa_column", "references_column", "doas_column", "target_count_column", "reference_channel", "num_channels", "sample_rate", "noisy_suffix", "clean_suffix", "target_count"}
    for item in datasets:
        if not isinstance(item, dict) or set(item) - fields:
            raise ValueError("每个 dataset 必须为映射且不能含未知参数")
        name = item.get("name")
        if not isinstance(name, str) or not name or name in names or name in {".", ".."} or any(char in name for char in '/\\:'):
            raise ValueError(f"dataset.name 必须为唯一的目录名称：{name!r}")
        names.add(name)
        root = absolute_path(item["root"], experiment) if item.get("root") is not None else experiment
        item["root"] = str(root)
        for field in ("noisy_dir", "clean_dir", "csv_path"):
            if item.get(field) is not None:
                item[field] = str(absolute_path(item[field], root))
            else:
                item[field] = None
        defaults = {
            "sample_rate": data_defaults.get("sample_rate", 16000),
            "num_channels": train["network_config"].get("n_channels", data_defaults.get("num_channels", 6)),
            "reference_channel": data_defaults.get("reference_channel", 0),
            "dimension": data_defaults.get("dimension", 3 if expected_task == "extraction_3d" else 2),
            "filename_column": "filename", "references_column": "references", "doas_column": "doas",
            "target_count_column": "target_count", "target_count": None,
            "noisy_suffix": "", "clean_suffix": "",
        }
        for field, value in defaults.items():
            if item.get(field) is None:
                item[field] = copy.deepcopy(value)
        item.setdefault("doa_column", None)
        if not item["doa_column"]:
            item["doa_column"] = "target_doa_deg" if item["dimension"] == 2 else "target_doa_sph_deg"
        for field in ("sample_rate", "num_channels"):
            if type(item[field]) is not int or item[field] < 1:
                raise ValueError(f"dataset.{field} 必须为正整数")
        if item["dimension"] not in {2, 3} or type(item["reference_channel"]) is not int or item["reference_channel"] < 0:
            raise ValueError("dataset dimension/reference_channel 不合法")
        if item["num_channels"] != train["network_config"].get("n_channels", item["num_channels"]):
            raise ValueError("测试集通道数与训练模型不一致")
        if item["sample_rate"] != data_defaults.get("sample_rate", 16000):
            raise ValueError("测试集采样率与训练配置不一致，框架不隐式重采样")
        if expected_task in {"extraction_2d", "extraction_3d"} and item["dimension"] != (2 if expected_task.endswith("2d") else 3):
            raise ValueError("测试集 DOA dimension 与推理任务不一致")
        if item["target_count"] is not None and (type(item["target_count"]) is not int or item["target_count"] < 1):
            raise ValueError("target_count 必须为正整数或 null")
    return config, train, information
