"""协调新版 Probe 绘图配置、冻结模型和按设备分片的样本发布。"""

import copy
import importlib.util
import math
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

from filelock import FileLock
from omegaconf import OmegaConf

from utils.inference.inference_config import read_json, write_yaml
from utils.inference.inference_data import build_samples, file_sha256, json_sha256
from utils.inference.inference_launcher import _device_options, _frozen_entry
from utils.inference.inference_output import write_json
from utils.inference.probe_adapter import load_probe_adapter, resolve_artifacts
from utils.visualization.probe_visualization import check_visualization_data, render_probe_sample


COMMON_FIELDS = {"experiment_dir", "output_names", "sample_ids", "datasets", "runtime", "individual"}
IMAGE_STYLE = {"dpi", "output_formats", "figure_size_inches"}
SPECTRUM_STYLE = {"spectrogram_cmap", "spectrogram_db_range"}
INDIVIDUAL_STYLE = IMAGE_STYLE | SPECTRUM_STYLE | {"gate_cmap"}
PAPER_STYLE = IMAGE_STYLE | SPECTRUM_STYLE | {
    "padding_inches", "mask_percentile", "feature_cmaps", "gate_branches", "gate_head_index",
}


def _fields(value, names, label):
    """报告配置中缺失和误放的字段。"""
    if not isinstance(value, dict) or set(value) != names:
        raise ValueError(f"{label} 必须配置以下字段：{', '.join(sorted(names))}")


def _style(style, fields, label):
    """检查绘图尺寸、色阶、格式和配色。"""
    from utils.visualization.plotting_common import resolve_cmap

    _fields(style, fields, label)
    dpi, formats, size = style["dpi"], style["output_formats"], style["figure_size_inches"]
    if type(dpi) is not int or dpi < 1:
        raise ValueError(f"{label}.dpi 必须为正整数")
    if (not isinstance(formats, list) or not formats
            or any(item not in ("png", "pdf", "svg") for item in formats)
            or len(set(formats)) != len(formats)):
        raise ValueError(f"{label}.output_formats 必须为不重复的 png、pdf 或 svg")
    if (not isinstance(size, list) or len(size) != 2
            or any(type(item) not in (int, float) or not math.isfinite(item) or item <= 0 for item in size)):
        raise ValueError(f"{label}.figure_size_inches 必须包含两个有限正数")
    for name in ("spectrogram_db_range", "error_db_range"):
        if name in style:
            limits = style[name]
            if (not isinstance(limits, list) or len(limits) != 2
                    or any(type(item) not in (int, float) or not math.isfinite(item) for item in limits)
                    or not limits[0] < limits[1] == 0):
                raise ValueError(f"{label}.{name} 必须为 [负数, 0]")
    for name in ("gate_cmap", "spectrogram_cmap", "error_cmap"):
        if name in style:
            resolve_cmap(style[name])
    if "columns" in style and (type(style["columns"]) is not int or style["columns"] < 1):
        raise ValueError(f"{label}.columns 必须为正整数")
    if "mask_percentile" in style:
        value = style["mask_percentile"]
        if type(value) not in (int, float) or not 0 < value <= 100:
            raise ValueError(f"{label}.mask_percentile 必须在 (0, 100] 内")


def _section(section, fields, label):
    """校验独立启停的总览或论文合图。"""
    _fields(section, {"enabled", "style"}, label)
    if type(section["enabled"]) is not bool:
        raise ValueError(f"{label}.enabled 必须为布尔值")
    _style(section["style"], fields, f"{label}.style")
    return section["enabled"]


def validate_plot_options(config, kind):
    """分别校验 JNF、SpatialNet 的图组与独立样式。"""
    jnf = kind == "jnf_probe"
    name = "paper" if jnf else "overview"
    _fields(config, COMMON_FIELDS | {name}, "可视化配置")
    _fields(config["individual"], {"plots", "style"}, "individual")
    plots = config["individual"]["plots"]
    _fields(plots, {"gates", "spectrograms"} | ({"masks", "overview"} if jnf else {"complex_errors"}),
            "individual.plots")
    if any(type(value) is not bool for value in plots.values()):
        raise ValueError("individual.plots 的开关必须为布尔值")
    extra_style = {"mask_percentile"} if jnf else {"error_cmap", "error_db_range"}
    _style(config["individual"]["style"], INDIVIDUAL_STYLE | extra_style, "individual.style")
    if jnf:
        enabled = _section(config["paper"], PAPER_STYLE, "paper")
        style = config["paper"]["style"]
        padding = style["padding_inches"]
        if type(padding) not in (int, float) or not math.isfinite(padding) or padding < 0:
            raise ValueError("paper.style.padding_inches 必须为有限非负数")
        head = style["gate_head_index"]
        if head is not None and (type(head) is not int or head < 0):
            raise ValueError("paper.style.gate_head_index 必须为零基整数或 null")
        branches = style["gate_branches"]
        if branches is not None and (not isinstance(branches, list)
                or any(not isinstance(item, str) or not item for item in branches)
                or len(set(branches)) != len(branches)):
            raise ValueError("paper.style.gate_branches 必须为无重复模块名列表或 null")
        from utils.visualization.plotting_common import resolve_cmap

        cmaps = style["feature_cmaps"]
        if (not isinstance(cmaps, list) or not cmaps or any(not isinstance(item, str) for item in cmaps)
                or len(set(cmaps)) != len(cmaps)):
            raise ValueError("paper.style.feature_cmaps 必须为非空且不重复的配色列表")
        for cmap in cmaps:
            resolve_cmap(cmap)
        if enabled and not {"model", "probe_ce"} <= set(config["output_names"]):
            raise ValueError("JNF 论文合图要求同时选择 model 和 probe_ce")
    else:
        overview = config["overview"]
        _fields(overview, {"reconstruction", "gate_means"}, "overview")
        reconstruction = _section(overview["reconstruction"], IMAGE_STYLE | SPECTRUM_STYLE | {"columns"},
                                  "overview.reconstruction")
        gates = _section(overview["gate_means"], IMAGE_STYLE | {"columns", "gate_cmap"}, "overview.gate_means")
        enabled = reconstruction or gates
    if not enabled and not any(plots.values()):
        raise ValueError("可视化至少需要开启一类图")


def _load_bindings(experiment, outputs):
    """按登记的全名加载冻结模型，保留检查点使用的类身份。"""
    _frozen_entry(experiment, kind="visualization")
    root = experiment / "codes"
    info = read_json(root / "experiment_info.json")
    classes = {}
    for key in ("Model", "Probe"):
        if key == "Probe" and all(output == "model" for output in outputs):
            classes[key] = None
            continue
        identity = info["components"][key]
        module_name, class_name = identity.rsplit(".", 1)
        source = root.joinpath(*module_name.split(".")).with_suffix(".py")
        relative = source.relative_to(root).as_posix()
        manifests = (info, info["inference"], info["visualization"])
        if not source.is_file() or not any(relative in item["code_sha256"] for item in manifests):
            raise ValueError(f"冻结源码缺少已登记的 {key} 类：{identity}")
        module = sys.modules.get(module_name)
        if module is None:
            spec = importlib.util.spec_from_file_location(module_name, source)
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
        if Path(module.__file__).resolve() != source.resolve():
            raise ValueError(f"{key} 类没有从冻结源码加载：{identity}")
        classes[key] = getattr(module, class_name)
        actual = classes[key]
        if f"{actual.__module__}.{actual.__qualname__}" != identity:
            raise ValueError(f"冻结 {key} 类身份不符：{identity}")
    if info["components"]["Model"] != info["model_class"]:
        raise ValueError("冻结模型和训练记录的类身份不一致")
    return classes["Model"], classes["Probe"]


def _worker(path):
    """在独立设备进程复用一个模型，按样本写入暂存目录。"""
    import torch
    from utils.inference.inference_engine import _seed_runtime

    job = read_json(path)
    experiment = Path(job["experiment"])
    config, train, artifacts = job["config"], job["train"], job["artifacts"]
    runtime = config["runtime"]
    torch.set_num_threads(runtime["cpu_threads"])
    _seed_runtime(runtime, runtime["seed"])
    token = job["device_token"]
    if token is not None and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError(f"GPU {token} 未映射为唯一的 CUDA 设备")
    device = torch.device("cuda:0" if token is not None else "cpu")
    uuid = str(getattr(torch.cuda.get_device_properties(device), "uuid", "")) if token is not None else None
    model, probe = _load_bindings(experiment, config["output_names"])
    adapter = load_probe_adapter(model, probe, train, artifacts, config["output_names"], device)
    for item in job["items"]:
        sample, dataset = item["sample"], item["dataset"]
        sample_id = sample["sample_id"]
        stage = Path(item["stage"])
        stage.mkdir()
        report = {"sample_id": sample_id, "device_token": token, "device_uuid": uuid}
        try:
            plots = render_probe_sample(adapter, sample, dataset, device, stage, config, train)
            metadata = {
                **report, "artifacts": artifacts, "output_names": config["output_names"],
                "mixture_path": sample["mixture_path"], "target_paths": sample["target_paths"],
                "speaker_doas_deg": sample["speaker_doas_deg"], "sample_rate": sample["sample_rate"],
                "num_samples": sample["num_samples"], "source": "live_inference",
                "renderer": job["renderer"], "network_config": train["network_config"], **plots,
            }
            write_json(stage / "metadata.json", metadata)
            report.update(status="completed", image_count=len(plots["images"]))
        except Exception as error:
            traceback.print_exc()
            report.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(stage.with_suffix(".json"), report)


def _image_relatives(folder, images):
    """确认绘图清单与目录内可发布文件一一对应。"""
    if not isinstance(images, list):
        raise ValueError("Probe 元数据没有图片清单")
    paths = [Path(path).resolve().relative_to(folder.resolve()) for path in images]
    known_formats = {".png", ".pdf", ".svg"}
    actual = {item.relative_to(folder) for item in folder.rglob("*") if item.suffix in known_formats}
    if (len(paths) != len(set(paths)) or set(paths) != actual
            or any(not (folder / path).is_file() or not (folder / path).stat().st_size for path in paths)):
        raise ValueError("Probe 图片清单与实际文件不一致")
    return paths


def _publish(item, report, artifacts):
    """重定位图片引用并替换完整样本，失败时还原上一份结果。"""
    stage, final = Path(item["stage"]), Path(item["final"])
    metadata = read_json(stage / "metadata.json")
    has_device = item["device_token"] is None or metadata.get("device_uuid")
    if (metadata["sample_id"] != item["sample"]["sample_id"] or metadata["artifacts"] != artifacts
            or metadata["device_token"] != item["device_token"] or not has_device):
        raise ValueError("Probe 样本身份、权重或运行设备不一致")
    relatives = _image_relatives(stage, metadata["images"])
    if len(relatives) != report["image_count"]:
        raise ValueError("Probe 图片数量与完成记录不符")
    metadata["images"] = [str(final / path) for path in relatives]
    metadata["fingerprint"] = item["fingerprint"]
    write_json(stage / "metadata.json", metadata)
    backup = stage.with_name(stage.name + "_previous")
    if final.exists():
        final.rename(backup)
    try:
        stage.rename(final)
    except BaseException:
        if backup.exists():
            backup.rename(final)
        raise


def _already_published(item):
    """只复用数据、权重和绘图参数一致的完整结果。"""
    final = Path(item["final"])
    try:
        metadata = read_json(final / "metadata.json")
        if metadata.get("fingerprint") == item["fingerprint"]:
            return len(_image_relatives(final, metadata["images"]))
    except (OSError, ValueError, KeyError):
        pass
    return None


def _launch_workers(shards, tokens, renderer_root, job, temporary):
    """启动设备分片，收集已完成样本并清理当前批次的子进程。"""
    processes = []
    try:
        for index, (items, token) in enumerate(zip(shards, tokens)):
            if not items:
                continue
            path = temporary / f"worker_{index}.json"
            write_json(path, {**job, "items": items, "device_token": token})
            log_path = temporary / f"worker_{index}.log"
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES=token if token is not None else "",
                               PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8",
                               CORE_DSE_PROBE_VISUALIZATION_JOB=str(path))
            with log_path.open("w", encoding="utf-8") as log:
                command = [sys.executable, "-B", "-m", "utils.visualization.probe_visualization_runner"]
                process = subprocess.Popen(command, cwd=renderer_root, env=environment,
                                           stdout=log, stderr=subprocess.STDOUT)
            processes.append((process, items, log_path))
        remaining = sum(len(items) for _, items, _ in processes)
        seen = set()
        while True:
            for _, items, _ in processes:
                for item in items:
                    status_path = Path(item["stage"]).with_suffix(".json")
                    if status_path.is_file() and status_path not in seen:
                        seen.add(status_path)
                        report = read_json(status_path)
                        label = "CPU" if report["device_token"] is None else f"GPU {report['device_token']}"
                        print(f"[Probe {len(seen)}/{remaining}] {label} {report['sample_id']} {report['status']}",
                              flush=True)
                        yield item, report
            if all(process.poll() is not None for process, _, _ in processes):
                break
            time.sleep(0.25)
        for process, items, log_path in processes:
            for item in items:
                path = Path(item["stage"]).with_suffix(".json")
                if path in seen:
                    continue
                if path.is_file():
                    yield item, read_json(path)
                else:
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
                    yield item, {"status": "failed", "error": f"绘图进程退出码 {process.returncode}\n{tail}"}
    finally:
        for process, _, _ in processes:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def _record(folder, item, report, config, artifacts):
    """由父进程独占更新样本状态、配置快照与日志。"""
    sample_id = item["sample"]["sample_id"]
    run_path = folder / "run.json"
    state = read_json(run_path) if run_path.is_file() else {"schema": 1, "experiment_dir": config["experiment_dir"], "samples": {}}
    events = state.setdefault("failures", {})
    if report["status"] == "completed":
        snapshot_path = folder / "config.yaml"
        snapshot = (OmegaConf.to_container(OmegaConf.load(snapshot_path)) if snapshot_path.is_file()
                    else {"experiment_dir": config["experiment_dir"], "samples": {}})
        snapshot["samples"][sample_id] = {**config, "datasets": [item["dataset"]], "sample_ids": [sample_id]}
        staged = snapshot_path.with_suffix(".yaml.tmp")
        write_yaml(staged, snapshot)
        staged.replace(snapshot_path)
        state["samples"][sample_id] = {**report, "artifacts": artifacts, "output_names": config["output_names"]}
        events.pop(sample_id, None)
    else:
        events[sample_id] = report
    write_json(run_path, state)
    with (folder / "run.log").open("a", encoding="utf-8") as log:
        log.write(f"sample_id={sample_id} status={report['status']} device_token={item['device_token']}\n")


def run_visualization(experiment, options, task, project):
    """校验配置、选择快照绘图器并发布各设备计算的样本。"""
    result = {"status": "failed", "run_dir": None, "error": None}
    try:
        experiment = Path(experiment).resolve()
        config = OmegaConf.to_container(options, resolve=True, throw_on_missing=True)
        config["experiment_dir"] = str(experiment)
        config, checked, train, _ = check_visualization_data(experiment, config, task)
        validate_plot_options(config, train["workflow_kind"])
        _, visual = _frozen_entry(experiment, kind="visualization")
        frozen = visual.get("schema_version") == 2
        renderer_root = experiment / "codes" if frozen else Path(project).resolve()
        visual_dir = renderer_root / "utils" / "visualization"
        plot_file = "plot_jnf_probe.py" if train["workflow_kind"] == "jnf_probe" else "plot_spatialnet_probe.py"
        renderer = {"schema": 2, "source": "frozen" if frozen else "project",
                    "sha256": {name: file_sha256(visual_dir / name) for name in
                               ("probe_visualization.py", "probe_visualization_runner.py", "plotting_common.py", plot_file)}}
        artifacts = resolve_artifacts(experiment, train, checked)
        runtime = copy.deepcopy(config["runtime"])
        if runtime["device"] == "auto":
            import torch

            if not torch.cuda.is_available():
                runtime["device"] = "cpu"
        tokens, _ = _device_options({"runtime": runtime}, None)
        tokens = tokens or [None]

        selected = []
        for dataset in config["datasets"]:
            samples = build_samples(dataset, task, for_evaluation=True, sample_ids=config["sample_ids"])
            indexed = {sample["sample_id"]: sample for sample in samples}
            for sample_id in config["sample_ids"]:
                sample = indexed[sample_id]
                if len(sample["target_paths"]) != 1:
                    raise ValueError(f"Probe 绘图必须有单个目标参考：{sample_id}")
                selected.append((dataset, sample))
        root = experiment / "visualization" / (Path(artifacts["base"]["file"]).stem + "_plots")
        root.mkdir(parents=True, exist_ok=True)
        result["run_dir"] = str(root)
        print(f"[Probe] {len(selected)} 条样本，结果目录 {root}", flush=True)
        job = {"experiment": str(experiment), "config": config, "train": train,
               "artifacts": artifacts, "renderer": renderer}
        failures = []
        with FileLock(str(root / ".probe.lock"), timeout=0), tempfile.TemporaryDirectory(prefix=".probe_", dir=root) as staging:
            temporary = Path(staging)
            shards = [[] for _ in tokens]
            count, extra = divmod(len(selected), len(tokens))
            devices = [index for index in range(len(tokens)) for _ in range(count + (index < extra))]
            for index, ((dataset, sample), device) in enumerate(zip(selected, devices)):
                folder = root / dataset["name"]
                folder.mkdir(exist_ok=True)
                item = {"dataset": dataset, "sample": sample, "device_token": tokens[device],
                        "stage": str(temporary / f"sample_{index:05d}"),
                        "final": str(folder / ("sample_" + sample["sample_id"]))}
                item["fingerprint"] = json_sha256({"config": config, "dataset": dataset, "sample": sample,
                                                    "artifacts": artifacts, "renderer": renderer,
                                                    "device_token": tokens[device]})
                image_count = _already_published(item)
                if image_count is None:
                    shards[device].append(item)
                else:
                    metadata = read_json(Path(item["final"]) / "metadata.json")
                    report = {"status": "completed", "sample_id": sample["sample_id"], "image_count": image_count,
                              "device_token": tokens[device], "device_uuid": metadata["device_uuid"]}
                    _record(folder, item, report, config, artifacts)
            for item, report in _launch_workers(shards, tokens, renderer_root, job, temporary):
                try:
                    if report["status"] == "completed":
                        _publish(item, report, artifacts)
                except Exception as error:
                    report.update(status="failed", error=f"{type(error).__name__}: {error}")
                if report["status"] != "completed":
                    failures.append(f"{item['dataset']['name']}/{item['sample']['sample_id']}：{report['error']}")
                _record(Path(item["final"]).parent, item, report, config, artifacts)
        if failures:
            raise RuntimeError("\n".join(failures))
        result["status"] = "completed"
        print(f"[Probe] 已发布 {len(selected)} 条样本", flush=True)
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    return result


if __name__ == "__main__":
    _worker(os.environ["CORE_DSE_PROBE_VISUALIZATION_JOB"])
