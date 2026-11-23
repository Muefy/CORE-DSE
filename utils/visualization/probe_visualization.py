"""手动选择字符串样本编号，现场捕获冻结底座与 Probe，仅覆盖该批样本的图片。"""

import copy
import os
import shutil
import tempfile
import traceback
from datetime import datetime
from pathlib import Path

import torch
import yaml
from omegaconf import OmegaConf

from utils.inference.inference_config import (METRIC_GROUPS, absolute_path, load_inference_config,
    read_inference_options, read_json, write_yaml)
from utils.inference.inference_data import build_samples, read_sample
from utils.inference.inference_engine import _seed_runtime
from utils.inference.inference_launcher import _frozen_entry, launch_frozen_visualization
from utils.inference.inference_output import write_json
from utils.inference.probe_adapter import load_probe_adapter, resolve_artifacts


def load_visualization_config(experiment, path, task, overrides=None, replace_sections=None):
    """检查独立绘图配置，并复用推理侧同一数据契约及训练默认值。"""
    options = read_inference_options(path, overrides, replace_sections)
    options["experiment_dir"] = str(experiment)
    config = OmegaConf.to_container(options, resolve=True, throw_on_missing=True)
    fields = {"experiment_dir", "output_names", "sample_ids", "datasets", "runtime", "plots", "style"}
    if set(config) != fields:
        raise ValueError("可视化配置大类不完整或存在未知字段")
    if config["runtime"]["device"] != "cpu" and len(config["runtime"]["gpu_ids"]) != 1:
        raise ValueError("手动可视化必须只指定一个 GPU")
    plot_fields = {"gates", "spectrograms", "masks", "complex_errors", "comparison", "overview"}
    if set(config["plots"]) != plot_fields or any(type(value) is not bool for value in config["plots"].values()) or not any(config["plots"].values()):
        raise ValueError("plots 必须为完整布尔开关且至少启用一类图片")
    style = config["style"]
    required_style = {"dpi", "output_formats", "figure_size_inches", "gate_cmap", "spectrogram_cmap", "error_cmap", "spectrogram_db_range", "error_db_range", "mask_percentile", "feature_cmaps", "comparison_figure_size", "comparison_padding_inches", "gate_branches", "gate_head_index"}
    if set(style) != required_style or type(style["dpi"]) is not int or style["dpi"] < 1:
        raise ValueError("style 字段不完整或 dpi 不合法")
    if not style["output_formats"] or len(set(style["output_formats"])) != len(style["output_formats"]) or set(style["output_formats"]) - {"png", "pdf", "svg"}:
        raise ValueError("output_formats 必须从 png、pdf、svg 中选择且不重复")
    for key in ("figure_size_inches", "comparison_figure_size"):
        if len(style[key]) != 2 or any(type(value) not in {int, float} or value <= 0 for value in style[key]):
            raise ValueError(f"style.{key} 必须为两个正数")
    for key in ("spectrogram_db_range", "error_db_range"):
        if len(style[key]) != 2 or not style[key][0] < style[key][1] == 0:
            raise ValueError(f"style.{key} 必须为 [负数,0]")
    if not 0 < style["mask_percentile"] <= 100 or style["comparison_padding_inches"] < 0:
        raise ValueError("mask_percentile 或 comparison_padding_inches 不合法")
    if style["gate_head_index"] is not None and (type(style["gate_head_index"]) is not int or style["gate_head_index"] < 0):
        raise ValueError("gate_head_index 必须为零基整数或 null")
    config, checked, train, information = check_visualization_data(experiment, config, task)
    if train["workflow_kind"] == "jnf_probe" and config["plots"]["comparison"] and not {"model", "probe_ce"} <= set(config["output_names"]):
        raise ValueError("JNF对比合图要求同时选择 model 和 probe_ce")
    return config, checked, train, information


def check_visualization_data(experiment, config, task):
    """校验样本编号和设备，并按冻结训练参数补齐数据配置。"""
    ids = config["sample_ids"]
    if not isinstance(ids, list) or not ids or any(not isinstance(item, str) or not item for item in ids) or len(ids) != len(set(ids)):
        raise ValueError("sample_ids 必须是显式非空、无重复的字符串列表")
    if set(config["runtime"]) != {"device", "gpu_ids", "cpu_threads", "seed", "deterministic"}:
        raise ValueError("可视化 runtime 参数不完整或存在未知项")
    proxy = {key: copy.deepcopy(config[key]) for key in ("experiment_dir", "output_names", "datasets", "runtime")}
    proxy.update(mode="infer", prediction_run=None, checkpoint={"metric": "loss", "rank": 1, "file": None},
        metrics={group: {name: False for name in names} for group, names in METRIC_GROUPS.items()}, resources={"root": None})
    proxy["runtime"]["metric_device"] = "cpu"
    with tempfile.TemporaryDirectory(prefix="core_visual_config_") as temporary:
        normal = Path(temporary) / "config.yaml"
        write_yaml(normal, proxy)
        checked, train, information = load_inference_config(experiment, normal, task)
    if train.get("workflow_kind") not in {"jnf_probe", "spatial_probe"}:
        raise ValueError("Probe 可视化只接入显式的 Probe 两阶段实验")
    config["datasets"] = checked["datasets"]
    return config, checked, train, information


def render_probe_sample(adapter, sample, dataset, device, directory, config, train):
    """执行现场推理并由相应工作流绘图，释放波形和门控缓存。"""
    model = adapter.model
    jnf = train["workflow_kind"] == "jnf_probe"
    plots = config.get("individual", config)["plots"]
    if jnf:
        from utils.visualization.plot_jnf_probe import plot_jnf_sample

        paper = config["paper"]["enabled"] if "paper" in config else plots["comparison"]
        model.set_capture(capture_gates=plots["gates"] or paper, capture_masks=plots["masks"] or paper)
    else:
        from utils.visualization.plot_spatialnet_probe import plot_spatialnet_sample

        gate_overview = config.get("overview", {}).get("gate_means", {}).get("enabled", False)
        model.set_capture(capture_gates=plots["gates"] or gate_overview)
    try:
        mixture, targets = read_sample(sample, dataset)
        waveform = torch.from_numpy(mixture).unsqueeze(0).to(device)
        target = torch.from_numpy(targets).to(device)
        direction = sample["query_doas_deg"][0]
        query = torch.tensor([direction[0]] if len(direction) == 1 else [direction], dtype=torch.float32, device=device)
        with torch.inference_mode():
            outputs, captures = adapter.forward_outputs(waveform, query, config["output_names"], capture=True)
            if jnf:
                return plot_jnf_sample(model, waveform, target, outputs, captures, directory, config)
            return plot_spatialnet_sample(model, waveform, target, outputs, captures, directory, config,
                                          network_config=train["network_config"])
    finally:
        model.set_capture(capture_gates=False, **({"capture_masks": False} if jnf else {}))


def execute_visualization(entry, model_class, probe_class, task, path, overrides=None, replace_sections=None, job=None):
    """现场捕获所选样本并写当前状态；不生成音频、PT 或新的评估结果。"""
    entry, job = Path(entry).resolve(), job or {}
    experiment = entry.parent.parent
    result = {"status": "failed", "run_dir": None, "error": None}
    try:
        config, infer, train, information = load_visualization_config(experiment, path, task, overrides, replace_sections)
        artifacts = resolve_artifacts(experiment, train, infer)
        selected = []
        for dataset in config["datasets"]:
            samples = build_samples(dataset, task, for_evaluation=True, sample_ids=config["sample_ids"])
            indexed = {sample["sample_id"]: sample for sample in samples}
            if any(sample_id not in indexed for sample_id in config["sample_ids"]):
                raise ValueError(f"测试集 {dataset['name']} 缺少指定 sample_id")
            samples = [indexed[sample_id] for sample_id in config["sample_ids"]]
            if any(len(sample["target_paths"]) != 1 for sample in samples):
                raise ValueError("现场 Probe 绘图严格要求单个选定目标参考")
            selected.append((dataset, samples))
        runtime = config["runtime"]
        torch.set_num_threads(runtime["cpu_threads"])
        _seed_runtime(runtime, runtime["seed"])
        cuda = runtime["device"] == "cuda" or runtime["device"] == "auto" and torch.cuda.is_available()
        if cuda and not torch.cuda.is_available():
            raise RuntimeError("指定的可视化 CUDA 不可用")
        device = torch.device("cuda:0" if cuda else "cpu")
        adapter = load_probe_adapter(model_class, probe_class, train, artifacts, config["output_names"], device)
        model = adapter.model
        root = experiment / "visualization" / (Path(artifacts["base"]["file"]).stem + "_plots")
        root.mkdir(parents=True, exist_ok=True)
        result["run_dir"] = str(root)
        for dataset, samples in selected:
            folder = root / dataset["name"]
            folder.mkdir(exist_ok=True)
            state_path = folder / "run.json"
            state = read_json(state_path) if state_path.is_file() else {"schema": 1, "experiment_dir": str(experiment), "samples": {}}
            config_path = folder / "config.yaml"
            current = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {"experiment_dir": str(experiment), "samples": {}}
            for sample in samples:
                sample_id = sample["sample_id"]
                state["samples"][sample_id] = {"status": "running", "artifacts": artifacts, "output_names": config["output_names"], "error": None}
                current["samples"][sample_id] = copy.deepcopy({**config, "datasets": [dataset], "sample_ids": [sample_id]})
                write_yaml(config_path, current)
                write_json(state_path, state)
                output = folder / ("sample_" + sample_id)
                if output.parent != folder:
                    raise ValueError("可视化样本路径越界")
                if output.exists():
                    shutil.rmtree(output)
                output.mkdir()
                try:
                    mixture, targets = read_sample(sample, dataset)
                    waveform = torch.from_numpy(mixture).unsqueeze(0).to(device)
                    target = torch.from_numpy(targets).to(device)
                    direction = sample["query_doas_deg"][0]
                    query = torch.tensor([direction[0]] if len(direction) == 1 else [direction], dtype=torch.float32, device=device)
                    capture_gate = config["plots"]["gates"] or config["plots"]["comparison"]
                    if artifacts["workflow_kind"] == "jnf_probe":
                        model.set_capture(capture_gates=capture_gate, capture_masks=True)
                        from utils.visualization.plot_jnf_probe import plot_jnf_sample as plot_sample
                    else:
                        model.set_capture(capture_gates=capture_gate)
                        from utils.visualization.plot_spatialnet_probe import plot_spatialnet_sample as plot_sample
                    with torch.inference_mode():
                        outputs, captures = adapter.forward_outputs(waveform, query, config["output_names"], capture=True)
                        plots = plot_sample(model, waveform, target, outputs, captures, output, config)
                    metadata = {"sample_id": sample_id, "artifacts": artifacts, "output_names": config["output_names"],
                        "mixture_path": sample["mixture_path"], "target_paths": sample["target_paths"], "speaker_doas_deg": sample["speaker_doas_deg"],
                        "sample_rate": sample["sample_rate"], "num_samples": sample["num_samples"], "source": "live_inference",
                        "network_config": train["network_config"], **plots}
                    write_json(output / "metadata.json", metadata)
                    state["samples"][sample_id].update(status="completed", image_count=len(plots["images"]))
                except BaseException as error:
                    state["samples"][sample_id].update(status="failed", error=f"{type(error).__name__}: {error}")
                    with (folder / "run.log").open("a", encoding="utf-8") as log:
                        traceback.print_exc(file=log)
                    raise
                finally:
                    model.set_capture(capture_gates=False, **({"capture_masks": False} if artifacts["workflow_kind"] == "jnf_probe" else {}))
                    write_json(state_path, state)
                    with (folder / "run.log").open("a", encoding="utf-8") as log:
                        log.write(f"sample_id={sample_id} status={state['samples'][sample_id]['status']} outputs={config['output_names']}\n")
        result["status"] = "completed"
    except Exception as error:
        traceback.print_exc()
        result["error"] = f"{type(error).__name__}: {error}"
    if job.get("event_file"):
        write_json(job["event_file"], result)
    if job.get("result_file"):
        write_json(job["result_file"], result)
    return result


def visualization_entry_main(entry_path, model_class, probe_class, task, config_path, overrides=None, replace_sections=None):
    """项目入口调度已核验冻结脚本，冻结入口直接运行手动现场观测。"""
    entry = Path(entry_path).resolve()
    if entry.parent.name == "codes" and (entry.parent / "experiment_info.json").is_file():
        frozen, _ = _frozen_entry(entry.parent.parent, kind="visualization")
        if frozen != entry:
            raise ValueError("直接运行的可视化入口未在当前实验登记")
        job = read_json(os.environ["CORE_DSE_INFERENCE_JOB"]) if os.environ.get("CORE_DSE_INFERENCE_JOB") else {}
        config_path = job.get("config_path", config_path)
        options = read_inference_options(config_path, overrides, replace_sections)
        if "individual" not in options:
            return execute_visualization(entry, model_class, probe_class, task, config_path, overrides, replace_sections, job)
        from utils.visualization.probe_visualization_runner import run_visualization

        result = run_visualization(entry.parent.parent, options, task, entry.parent)
        for key in ("event_file", "result_file"):
            if job.get(key):
                write_json(job[key], result)
        return result
    try:
        options = read_inference_options(config_path, overrides, replace_sections)
        if not options.get("experiment_dir"):
            raise ValueError("项目可视化入口必须填写 experiment_dir")
        experiment = absolute_path(options.experiment_dir, entry.parents[2])
        if OmegaConf.load(experiment / "config.yaml").get("task") != task:
            raise ValueError("可视化入口与实验任务不一致")
        if "individual" not in options:
            return launch_frozen_visualization(experiment, config_path, overrides, replace_sections)
        from utils.visualization.probe_visualization_runner import run_visualization

        return run_visualization(experiment, options, task, entry.parents[2])
    except Exception as error:
        return {"status": "failed", "run_dir": None, "error": f"{type(error).__name__}: {error}"}
