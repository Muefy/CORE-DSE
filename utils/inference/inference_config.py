"""读取推理 YAML，校验音频保留数量、测试集与评估设备，并补齐训练参数。"""

import copy
import json
import time
from pathlib import Path

import yaml
from omegaconf import OmegaConf

from data.output.audio_paths import REFERENCE_TYPES
from utils.training.training_config import apply_config_overrides, format_yaml_sections
from utils.evaluation.asr_config import normalize_asr_config, normalize_asr_language


TASK_ENTRIES = {
    "enhancement": "infer_enhancement.py", "extraction_2d": "infer_2D.py",
    "extraction_3d": "infer_3D.py", "separation": "infer_separation.py",
    "doa_separation": "infer_doa_separation.py",
}
METRIC_GROUPS = {
    "perceptual": {"pesq", "estoi"},
    "signal": {"sdr", "sdri", "si_sdr", "si_sdri"},
    "speaker": {"spksim"}, "text": {"wer", "cer"}, "separation": {"sir", "sar"},
    "non_intrusive": {"dnsmos", "utmos", "nisqa", "srmr"},
}
_NEW_METRIC_KEYS = {"speaker": ("spksim",), "text": ("wer", "cer"), "non_intrusive": ("utmos",)}
_LEGACY_METRIC_KEYS = {"signal": ("snr", "snri", "si_snr", "si_snri"), "perceptual": ("stoi",)}


def read_json(path):
    """读取完整 JSON，短暂避让 Windows 原子替换时的共享锁。"""
    for attempt in range(51):
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except PermissionError:
            if attempt == 50:
                raise
            time.sleep(0.02)


def absolute_path(value, base):
    """将显式路径相对指定基准解析，绝不依赖启动工作目录。"""
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("显式路径必须是非空字符串或 Path，缺省路径请使用 null")
    path = Path(value).expanduser()
    from utils.runtime.results_maintenance import resolve_result_path

    return resolve_result_path(path if path.is_absolute() else Path(base) / path)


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


def validate_save_audio_count(value):
    """校验最终保留的测试样本数量，null 表示保留全部输出音频。"""
    if value is not None and (type(value) is not int or value < 1):
        raise ValueError("save_audio_count 必须为正整数或 null（保留全部），不影响参与推理评估的样本数")
    return value


def resolve_metric_runtime(runtime, device, gpu_count):
    """按实际推理设备解析自动评估设备，并补齐对应的默认并行数。"""
    if device not in {"cpu", "cuda"}:
        raise ValueError("评估设备继承需要明确的 cpu 或 cuda 推理设备")
    if runtime["metric_device"] == "auto":
        runtime["metric_device"] = device
    runtime.setdefault("metric_workers", max(1, gpu_count) if runtime["metric_device"] == "cuda" else 4)
    if runtime["metric_device"] == "cpu" and runtime.get("metric_dns_device") == "cuda":
        raise ValueError("CPU 评估 worker 不支持在 CUDA 上计算 DNSMOS")


def supply_legacy_metric_switches(options, *, supports_speech_metrics=True, supports_cer=True):
    """适配冻结快照的指标字段，返回其无法计算的已启用新增指标。"""
    metrics = options.get("metrics")
    if not OmegaConf.is_dict(metrics):
        return []
    for group, names in _LEGACY_METRIC_KEYS.items():
        switches = metrics.get(group)
        if OmegaConf.is_dict(switches):
            for name in names:
                switches.setdefault(name, False)
    unavailable = []
    unsupported = {}
    if not supports_speech_metrics:
        unsupported = _NEW_METRIC_KEYS
    elif not supports_cer:
        unsupported = {"text": ("cer",)}
    for group, names in unsupported.items():
        switches = metrics.get(group)
        if not OmegaConf.is_dict(switches):
            continue
        for name in names:
            enabled = switches.pop(name, False)
            if type(enabled) is not bool:
                raise ValueError(f"metrics.{group}.{name} 必须为布尔值")
            if enabled and options.get("mode") != "infer":
                unavailable.append(name)
        if group != "non_intrusive" and not switches:
            metrics.pop(group)
    return unavailable


def resolve_auto_test_csv(options, experiment_dir, train=None, *, preserve_test_name=False):
    """解析自动测试索引和数据集名称，可保留旧冻结配置的 test 名称。"""
    datasets = options.get("datasets")
    if not OmegaConf.is_list(datasets):
        return
    automatic_names = (None, "auto") if preserve_test_name else (None, "auto", "test")
    for dataset in datasets:
        if not OmegaConf.is_dict(dataset):
            continue
        if dataset.get("csv_path") == "auto":
            if train is None:
                train = yaml.safe_load((Path(experiment_dir) / "config.yaml").read_text(encoding="utf-8"))
            train_csv = Path(train.get("train_dataset", {}).get("csv_path") or "")
            if not train_csv.is_absolute() or train_csv.parts[-2:] != ("train", "train.csv"):
                raise ValueError("csv_path: auto 需要实验的训练索引位于 <数据集>/train/train.csv，请显式填写测试集 csv_path")
            dataset["csv_path"] = str(train_csv.parent.parent / "test" / "test.csv")
        if dataset.get("name") in automatic_names and dataset.get("csv_path"):
            root = absolute_path(dataset["root"], experiment_dir) if dataset.get("root") is not None else experiment_dir
            directory = absolute_path(dataset["csv_path"], root).parent
            if directory.name.lower() in {"train", "valid", "validation", "val", "test"}:
                directory = directory.parent
            dataset["name"] = directory.name


def _localization_options(config, train):
    """定位评分可改容差和存在判定，默认按冻结配置解释原始输出。"""
    from utils.evaluation.localization_metrics import LocalizationMetrics

    output = config["output"]
    if (not isinstance(output, dict) or set(output) != {"save_raw_predictions", "save_spatial_features"}
            or any(type(value) is not bool for value in output.values())):
        raise ValueError("定位 output 须以布尔值配置 save_raw_predictions 和 save_spatial_features")
    for section, keys in (("decoder", {"elevation_range_deg", "presence_mse"}), ("metrics", {"tolerances_deg"})):
        options = config[section]
        if not isinstance(options, dict) or set(options) - keys:
            raise ValueError(f"{section} 只接受 {sorted(keys)}")
        for key in keys:
            if options.get(key) is None:
                options[key] = train[section][key]
    bounds, threshold = (config["decoder"][key] for key in ("elevation_range_deg", "presence_mse"))
    if (not isinstance(bounds, list) or len(bounds) != 2 or any(type(x) not in (int, float) for x in bounds)
            or not 0 <= bounds[0] < bounds[1] <= 90):
        raise ValueError("定位搜索范围须位于 0 至 90 度内")
    if type(threshold) not in (int, float) or not 0 <= threshold < float("inf"):
        raise ValueError("presence_mse 须为非负有限数")
    LocalizationMetrics(**config["metrics"])


def _speech_options(config, information, experiment):
    """校验语音指标、ASR 与模型资源路径。"""
    metrics = config["metrics"]
    required_groups = {"signal", "perceptual", "separation", "non_intrusive"}
    if not isinstance(metrics, dict) or not required_groups <= metrics.keys() <= METRIC_GROUPS.keys():
        raise ValueError("metrics 必须包含 signal、perceptual、separation、non_intrusive，可包含 speaker 和 text")
    for group, names in METRIC_GROUPS.items():
        switches = metrics.get(group, {})
        optional_names = _NEW_METRIC_KEYS.get(group, ())
        allowed_names = names.union(_LEGACY_METRIC_KEYS.get(group, ()))
        if not isinstance(switches, dict) or not names.difference(optional_names) <= switches.keys() <= allowed_names:
            raise ValueError(f"metrics.{group} 的指标键不完整或存在未知键")
        if any(not isinstance(value, bool) for value in switches.values()):
            raise ValueError(f"metrics.{group} 的各指标必须为布尔值")
        metrics[group] = {name: enabled for name, enabled in switches.items() if name in names}
        for name in optional_names:
            metrics[group].setdefault(name, False)
    if not isinstance(config["resources"], dict) or set(config["resources"]) != {"root"}:
        raise ValueError("resources 只允许 root")
    resource = config["resources"]["root"]
    config["asr"] = normalize_asr_config(config.get("asr"))
    if any(config["metrics"]["text"].values()) and not config["asr"]["models"]:
        raise ValueError("启用 WER 或 CER 时，asr.models 至少选择一个模型")
    if resource is None:
        resource = information.get("inference", {}).get("resource_root")
        if not resource and information.get("origin_code_root"):
            resource = str(Path(information["origin_code_root"]) / "utils" / "evaluation" / "pretrained")
    if not resource:
        raise ValueError("快照缺少原始资源目录，请显式填写 resources.root")
    config["resources"]["root"] = str(absolute_path(resource, experiment))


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
    resolve_auto_test_csv(loaded, experiment, train)
    config = OmegaConf.to_container(loaded, resolve=True, throw_on_missing=True)
    localization = expected_task == "localization_3d"
    required = {"experiment_dir", "mode", "output_names", "prediction_run", "checkpoint", "datasets", "runtime", "metrics"}
    required.update({"output", "decoder"} if localization else {"resources"})
    missing = required - set(config)
    unknown = set(config) - required - (set() if localization else {"target_type", "asr", "save_audio_count"})
    if missing or unknown:
        raise ValueError(f"推理配置大类不符，缺少={sorted(missing)}，未知={sorted(unknown)}")
    validate_save_audio_count(config.setdefault("save_audio_count", None))
    target_type = config.setdefault("target_type", None)
    if target_type is not None and target_type not in REFERENCE_TYPES:
        raise ValueError("推理 target_type 必须为 early_reb、direct、dry 或 null")
    if config["mode"] not in {"infer", "evaluate", "infer_evaluate"}:
        raise ValueError("mode 必须为 infer、evaluate 或 infer_evaluate")
    outputs = config["output_names"]
    kind = train.get("workflow_kind", "normal")
    available = {"model"}
    if kind == "jnf_probe":
        available.add("probe_ce")
    elif kind == "spatial_probe":
        available.update({"probe_ce", *(f"probe_layer_{i}" for i in range(1, 7))})
    if not isinstance(outputs, list) or not outputs or any(not isinstance(name, str) or name not in available for name in outputs) or len(outputs) != len(set(outputs)):
        raise ValueError(f"output_names 必须为当前工作流可用输出的非空无重复列表：{sorted(available)}")
    if not isinstance(config["checkpoint"], dict) or set(config["checkpoint"]) != {"metric", "rank", "file"}:
        raise ValueError("checkpoint 必须配置 metric、rank、file")
    checkpoint = config["checkpoint"]
    if kind in {"jnf_probe", "spatial_probe"} and checkpoint != {"metric": "loss", "rank": 1, "file": None}:
        raise ValueError("Probe 工作流固定使用已完成阶段一的 LOSS-best，不允许手动替换底座或 Probe")
    rankings = {"loss", "f1_5deg"} if localization else {"loss", "pesq", "si_sdr"}
    if checkpoint["metric"] not in rankings or type(checkpoint["rank"]) is not int or checkpoint["rank"] < 1:
        raise ValueError("checkpoint 榜单或 rank 不合法")
    if checkpoint["file"] is not None and (not isinstance(checkpoint["file"], str) or not checkpoint["file"].strip()):
        raise ValueError("checkpoint.file 必须是文件路径字符串或 null")
    runtime = config["runtime"]
    runtime_keys = {"device", "gpu_ids", "cpu_threads", "metric_device", "seed", "deterministic"}
    optional_runtime_keys = {"metric_workers", "metric_dns_device", "metric_batch_size",
                             "metric_cpu_workers", "metric_prefetch_batches"}
    if localization:
        runtime_keys.remove("metric_device")
        optional_runtime_keys = set()
    if not isinstance(runtime, dict) or runtime_keys - set(runtime) or set(runtime) - runtime_keys - optional_runtime_keys:
        raise ValueError(f"runtime 必须显式配置 {sorted(runtime_keys)}，并可选配置 {sorted(optional_runtime_keys)}")
    if localization:
        runtime["metric_device"] = "cpu"  # 按单条预测的定位计数在 CPU 汇总。
    metric_workers = runtime.get("metric_workers", 4)
    if type(metric_workers) is not int or metric_workers < 1:
        raise ValueError("metric_workers 必须为正整数")
    metric_batch_size = runtime.setdefault("metric_batch_size", 8)
    if type(metric_batch_size) is not int or metric_batch_size < 1:
        raise ValueError("metric_batch_size 必须为正整数")
    for name, default in (("metric_cpu_workers", 32), ("metric_prefetch_batches", 2)):
        value = runtime.setdefault(name, default)
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} 必须为正整数")
    if runtime["device"] not in {"auto", "cpu", "cuda"} or runtime["metric_device"] not in {"auto", "cpu", "cuda"}:
        raise ValueError("runtime.device 或 metric_device 不合法")
    if runtime.get("metric_dns_device") not in (None, "cpu", "cuda"):
        raise ValueError("runtime.metric_dns_device 必须为 cpu、cuda 或 null")
    if runtime["metric_device"] == "cpu" and runtime.get("metric_dns_device") == "cuda":
        raise ValueError("CPU 评估 worker 不支持在 CUDA 上计算 DNSMOS")
    ids = runtime["gpu_ids"]
    if not isinstance(ids, list) or any(type(item) is not int or item < 0 for item in ids) or len(ids) != len(set(ids)):
        raise ValueError("gpu_ids 必须为不重复的非负整数列表")
    if runtime["device"] == "cuda" and not ids:
        raise ValueError("CUDA 推理至少需要一个 gpu_ids")
    if type(runtime["cpu_threads"]) is not int or runtime["cpu_threads"] < 1 or type(runtime["seed"]) is not int:
        raise ValueError("cpu_threads 必须为正整数，seed 必须为整数")
    if not isinstance(runtime["deterministic"], bool):
        raise ValueError("deterministic 必须为布尔值")
    if localization:
        _localization_options(config, train)
    else:
        _speech_options(config, information, experiment)
    if config["prediction_run"] is not None:
        config["prediction_run"] = str(absolute_path(config["prediction_run"], experiment))
    if config["mode"] == "evaluate" and not config["prediction_run"]:
        raise ValueError("evaluate 必须通过 prediction_run 指定已有推理 run")
    datasets = config["datasets"]
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("datasets 必须为非空列表")
    data_defaults = train.get("validation_dataset", {})
    names = set()
    fields = {"name", "root", "csv_path", "dimension",
              "target_channel", "num_channels", "sample_rate", "target_count", "language"}
    if localization:
        fields = {"name", "root", "csv_path", "sample_rate", "num_channels", "scene_metadata"}
    for item in datasets:
        if not isinstance(item, dict):
            raise ValueError("每个 dataset 必须为映射")
        if set(item) - fields:
            raise ValueError(f"dataset 包含未知参数：{sorted(set(item) - fields)}")
        name = item.get("name")
        if not isinstance(name, str) or not name or name in names or name in {".", ".."} or any(char in name for char in '/\\:'):
            raise ValueError(f"dataset.name 必须为唯一的目录名称：{name!r}")
        names.add(name)
        if "language" in item:
            item["language"] = normalize_asr_language(item["language"])
        root = absolute_path(item["root"], experiment) if item.get("root") is not None else experiment
        item["root"] = str(root)
        if item.get("csv_path") is None:
            raise ValueError("每个测试集必须显式提供 csv_path")
        item["csv_path"] = str(absolute_path(item["csv_path"], root))
        if localization and item.get("scene_metadata") == "auto":
            path = Path(item["csv_path"])
            metadata = path.parent.parent / "synthesis_metadata.jsonl"
            item["scene_metadata"] = str(metadata) if path.name == "test.csv" and metadata.is_file() else None
        elif localization and item.get("scene_metadata") is not None:
            item["scene_metadata"] = str(absolute_path(item["scene_metadata"], root))
        defaults = {
            "sample_rate": data_defaults.get("sample_rate", 16000),
            "num_channels": train["network_config"].get("n_channels", data_defaults.get("num_channels", 6)),
            "target_channel": data_defaults.get("target_channel", 0),
            "dimension": data_defaults.get("dimension", 3 if expected_task in {"extraction_3d", "doa_separation", "localization_3d"} else 2),
            "target_count": None,
        }
        for field, value in defaults.items():
            if item.get(field) is None:
                item[field] = copy.deepcopy(value)
        for field in ("sample_rate", "num_channels"):
            if type(item[field]) is not int or item[field] < 1:
                raise ValueError(f"dataset.{field} 必须为正整数")
        if type(item["dimension"]) is not int or item["dimension"] not in {2, 3} or type(item["target_channel"]) is not int or item["target_channel"] < 0:
            raise ValueError("dataset dimension/target_channel 不合法")
        if item["target_channel"] >= item["num_channels"]:
            raise ValueError("target_channel 亦用于混合比较通道，不能超出混合通道范围")
        if item["num_channels"] != train["network_config"].get("n_channels", item["num_channels"]):
            raise ValueError("测试集通道数与训练模型不一致")
        if item["sample_rate"] != data_defaults.get("sample_rate", 16000):
            raise ValueError("测试集采样率与训练配置不一致，框架不隐式重采样")
        if expected_task in {"extraction_2d", "extraction_3d"} and item["dimension"] != (2 if expected_task.endswith("2d") else 3):
            raise ValueError("测试集 DOA dimension 与推理任务不一致")
        if item["target_count"] is not None and (type(item["target_count"]) is not int or item["target_count"] < 1):
            raise ValueError("target_count 必须为正整数或 null")
    return config, train, information
