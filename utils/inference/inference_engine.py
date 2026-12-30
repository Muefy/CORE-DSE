"""全量推理评估后按样本顺序保留音频，沿用推理设备并汇总运行进度。"""

import inspect
import copy
import json
import os
import random
import signal
import subprocess
import sys
import tempfile
import time
import traceback

import yaml
from contextlib import ExitStack, nullcontext
from datetime import datetime
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf
import torch

from utils.inference.inference_config import absolute_path, load_inference_config, read_json, resolve_metric_runtime, write_yaml
from utils.inference.inference_data import audio_identity, build_samples, file_sha256, input_identity, json_sha256, read_sample
from utils.inference.inference_launcher import DSE_TASKS, map_device_tokens
from utils.evaluation.evaluation_engine import create_metric_suite, evaluate_output, prepare_evaluation, prepare_speaker_references
from utils.evaluation.evaluation_output import rebuild_summary
from utils.evaluation.evaluation_workers import evaluation_workers
from utils.inference.probe_adapter import branch_artifacts, load_probe_adapter, resolve_artifacts
from utils.inference.inference_output import (
    PREDICTION_NAMING, SAMPLE_ID_PREDICTION_NAMING, audio_sample_stems, output_directory, prediction_filenames, publish_output,
    retain_prediction_audio, save_prediction_audio, transcode_prediction_to_flac, write_json,
)
from utils.inference.inference_progress import InferenceProgress
from utils.runtime.processes import collect_processes, process_identity, terminate_processes


def _seed_runtime(runtime, seed):
    """初始化推理随机流，并为显式严格模式准备 CUDA 确定性环境。"""
    if runtime["deterministic"]:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(runtime["deterministic"])

def _emit(job, result):
    """向外部启动器报告实际 run，不在训练实验根目录增加控制文件。"""
    if job.get("event_file"):
        write_json(job["event_file"], result)

def _devices(config):
    """确定实际可见 GPU；显式指定 CUDA 时拒绝回退或更换设备。"""
    runtime = config["runtime"]
    use_cuda = runtime["device"] == "cuda" or runtime["device"] == "auto" and torch.cuda.is_available()
    if use_cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("指定的 CUDA 推理设备不可用")
        ids = runtime["gpu_ids"]
        if not ids or max(ids) >= torch.cuda.device_count():
            raise ValueError("gpu_ids 超出当前进程可见 CUDA 设备范围")
        tokens = map_device_tokens(ids, os.environ.get("CUDA_VISIBLE_DEVICES"))
        resolve_metric_runtime(runtime, "cuda", len(tokens))
        return [{"device": "cuda", "token": token} for token in tokens]
    resolve_metric_runtime(runtime, "cpu", 0)
    if runtime["metric_device"] == "cuda" and config["mode"] != "infer":
        raise ValueError("CPU 推理 worker 不能使用不可见的 CUDA 指标设备")
    return [{"device": "cpu", "token": ""}]


def _count_parameter(model_class):
    """只接受明确声明且可按关键字传入的 target_count，不扫描其他旧参数。"""
    if model_class is None:
        return None
    parameter = inspect.signature(model_class.forward).parameters.get("target_count")
    if parameter is not None and parameter.kind not in {
        inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY,
    }:
        raise ValueError("模型 target_count 必须为显式可按关键字传入的参数")
    return parameter


def _waveforms(output, count, length):
    """将单路输出适配为 [S,T]，拒绝错误目标数量、长度和非有限波形。"""
    if not isinstance(output, torch.Tensor) or not output.is_floating_point():
        raise TypeError("模型必须返回实数浮点波形 Tensor")
    if output.ndim == 2:
        output = output.unsqueeze(1)
    if count is None and output.ndim == 3 and output.shape[1] > 0:
        count = output.shape[1]
    if output.shape != (1, count, length) or not torch.isfinite(output).all():
        raise ValueError(f"模型输出应为 (1,{count},{length})，实际 {tuple(output.shape)}")
    return output[0]


def _forward(model, mixture, sample, task, device):
    """每次处理完整一条混合，DOA 查询固定配对，盲分离不在推理时匹配。"""
    inputs = torch.from_numpy(mixture).unsqueeze(0).to(device)
    count, length = sample["target_count"], sample["num_samples"]
    with torch.inference_mode():
        if task in {"extraction_2d", "extraction_3d", "doa_separation"}:
            outputs = []
            for direction in sample["query_doas_deg"]:
                value = torch.tensor([direction[0]] if len(direction) == 1 else [direction],
                                     dtype=torch.float32, device=device)
                outputs.append(_waveforms(model(inputs, value), 1, length)[0])
            prediction = torch.stack(outputs)
        elif task == "separation":
            parameter = _count_parameter(type(model))
            if parameter is not None and count is None and parameter.default is inspect.Parameter.empty:
                raise ValueError("模型要求 target_count，但当前无标签数据未声明输出数量")
            output = model(inputs, target_count=count) if parameter is not None and count is not None else model(inputs)
            prediction = _waveforms(output, count, length)
        else:
            prediction = _waveforms(model(inputs), 1, length)
    if count is not None and prediction.shape != (count, length):
        raise ValueError(f"模型查询数量与 target_count 不一致：{sample['sample_id']}")
    return prediction.detach().cpu().float().numpy()


def _run_worker(entry, model_class, probe_class, expected_task, spec):
    """隔离恢复一个底座，多个 Probe 输出共享本条混合的特征前向。"""
    result = {"status": "failed", "run_dir": spec["run_dir"], "error": None}
    counter = None
    try:
        config, train, artifacts = spec["config"], spec["train"], spec["artifacts"]
        if config["mode"] == "evaluate" or model_class is None:
            raise ValueError("纯评估不能启动模型 worker")
        runtime = config["runtime"]
        torch.set_num_threads(runtime["cpu_threads"])
        _seed_runtime(runtime, runtime["seed"] + 1000 * spec["rank"])
        device = torch.device(spec["device"] + (":0" if spec["device"] == "cuda" else ""))
        if getattr(model_class, "required_device", device.type) != device.type:
            raise RuntimeError("模型要求的设备与实际 worker 不符")
        check = getattr(sys.modules.get(model_class.__module__), "validate_official_dependencies", None)
        if check is not None:
            check()
        if device.type == "cuda":
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError("推理 worker 必须恰好看到被指派的一张 GPU")
            torch.cuda.set_device(0)
        if artifacts["workflow_kind"] in {"jnf_probe", "spatial_probe"}:
            adapter = load_probe_adapter(model_class, probe_class, train, artifacts, config["output_names"], device)
            model = adapter.model
        else:
            model = model_class(**train["network_config"]).to(device)
            checkpoint = torch.load(artifacts["base"]["file"], map_location="cpu", weights_only=False)
            metadata = checkpoint.get("metadata", {})
            actual = f"{model_class.__module__}.{model_class.__qualname__}"
            if metadata.get("task", expected_task) != expected_task or metadata.get("model_class", actual) != actual:
                raise ValueError("权重任务或模型与冻结入口不一致")
            weights = checkpoint if expected_task == "localization_3d" and "model" not in checkpoint else checkpoint["model"]
            model.load_state_dict(weights, strict=True)
            del weights
            model.eval()
            del checkpoint
            adapter = None
        if expected_task == "localization_3d":
            from utils.inference.localization_decoder import build_localization_decoder
            from utils.inference.localization_output import localize_sample

            decoder = build_localization_decoder({**train, "decoder": config["decoder"]}).to(device)
        write_json(spec["ready_file"], {"status": "ready"})
        while not Path(spec["start_file"]).is_file():
            time.sleep(0.05)
        counter = Path(spec["counter_file"]).open("ab", buffering=0)
        records = {}
        for dataset, samples in spec["datasets"]:
            records[dataset["name"]] = {name: [] for name in config["output_names"]}
            for sample in samples:
                order_by_reference = expected_task == "separation" and len(sample["target_paths"]) > 1
                mixture, targets = read_sample(sample, dataset, load_targets=order_by_reference)
                stem = spec["audio_stems"][dataset["name"]][sample["sample_id"]]
                if expected_task == "localization_3d":
                    folder = Path(spec["run_dir"]) / dataset["name"] / output_directory("model")
                    row = localize_sample(model, decoder, mixture, sample, device, folder, stem, config["output"])
                    records[dataset["name"]]["model"].append(row)
                    counter.write(b"\x01")
                    continue
                if adapter is None:
                    outputs = {"model": _forward(model, mixture, sample, expected_task, device)}
                else:
                    if len(sample["query_doas_deg"]) != 1:
                        raise ValueError("Probe 输出必须针对一个显式目标方向查询")
                    direction = sample["query_doas_deg"][0]
                    query = torch.tensor([direction[0]] if len(direction) == 1 else [direction], dtype=torch.float32, device=device)
                    with torch.inference_mode():
                        values = adapter.forward_outputs(torch.from_numpy(mixture).unsqueeze(0).to(device), query, config["output_names"])
                    outputs = {name: value.detach().cpu().float().numpy() for name, value in values.items()}
                for name, prediction in outputs.items():
                    folder = Path(spec["run_dir"]) / dataset["name"] / output_directory(name) / "audio"
                    records[dataset["name"]][name].extend(save_prediction_audio(folder, stem, sample, prediction, targets))
                # 每条 mixture 的所有输出回读校验通过后，才记一个完成项。
                counter.write(b"\x01")
                print(f"worker={spec['rank']} dataset={dataset['name']} sample_id={sample['sample_id']} outputs={list(outputs)}", flush=True)
        result.update(status="completed", records=records)
    except BaseException as error:
        result.update(status="cancelled" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed", error=f"{type(error).__name__}: {error}")
        traceback.print_exc()
    finally:
        if counter is not None:
            counter.close()
    write_json(spec["result_file"], result)
    return {key: result[key] for key in ("status", "run_dir", "error")}


def _run_workers(entry, model_class, probe_class, task, datasets, config, train, artifacts, devices, run, progress,
                 *, audio_stems=None):
    """隔离 worker 并汇总完成数，补推理可沿用完整测试集的编号。"""
    processes, known, counters = [], {}, []
    if audio_stems is None:
        audio_stems = {dataset["name"]: audio_sample_stems(samples) for dataset, samples in datasets}
    current = 0
    progress.start("infer", datasets[0][0], len(datasets[0][1]))

    def report_completed():
        """根据各 worker 的顺序分片推导每个数据集的真实完成数。"""
        nonlocal current
        totals = [0] * len(datasets)
        for path, sizes in counters:
            remaining = path.stat().st_size
            for index, size in enumerate(sizes):
                totals[index] += min(remaining, size)
                remaining = max(0, remaining - size)
        while current < len(datasets):
            progress.update(totals[current])
            if totals[current] != len(datasets[current][1]):
                return
            current += 1
            if current < len(datasets):
                dataset, samples = datasets[current]
                progress.start("infer", dataset, len(samples))

    with tempfile.TemporaryDirectory(prefix="core_dse_workers_") as temporary, (run / "run.log").open("a", encoding="utf-8") as log:
        folder = Path(temporary)
        try:
            for rank, device in enumerate(devices):
                counter = folder / f"count_{rank}"
                counter.touch()
                partitions = [(dataset, samples[rank::len(devices)]) for dataset, samples in datasets]
                counters.append((counter, [len(samples) for _, samples in partitions]))
                spec = {"run_dir": str(run), "rank": rank, "device": device["device"], "config": config,
                        "train": train, "artifacts": artifacts, "datasets": partitions, "audio_stems": audio_stems,
                        "ready_file": str(folder / f"ready_{rank}.json"), "start_file": str(folder / "start.json"),
                        "result_file": str(folder / f"result_{rank}.json"), "counter_file": str(counter)}
                spec_path = folder / f"worker_{rank}.json"
                write_json(spec_path, spec)
                environment = os.environ.copy()
                environment.update(CUDA_VISIBLE_DEVICES=device["token"], CORE_DSE_INFERENCE_PARTITION=str(spec_path),
                                   PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
                environment.pop("CORE_DSE_INFERENCE_JOB", None)
                child = subprocess.Popen([sys.executable, "-B", str(entry)], cwd=entry.parent,
                                         env=environment, stdout=log, stderr=subprocess.STDOUT, close_fds=True)
                identity = process_identity(psutil.Process(child.pid))
                processes.append((child, identity, spec))
                known[(identity["pid"], identity["create_time"])] = identity
            while not all(Path(spec["ready_file"]).is_file() for _, _, spec in processes):
                for child, identity, spec in processes:
                    collect_processes(identity, known)
                    if child.poll() is not None:
                        outcome = read_json(spec["result_file"]) if Path(spec["result_file"]).is_file() else {}
                        raise RuntimeError(outcome.get("error") or "推理 worker 预检未完成")
                time.sleep(0.05)
            write_json(folder / "start.json", {"start": True})
            while any(child.poll() is None for child, _, _ in processes):
                for child, identity, spec in processes:
                    collect_processes(identity, known)
                    if child.poll() not in (None, 0):
                        outcome = read_json(spec["result_file"]) if Path(spec["result_file"]).is_file() else {}
                        raise RuntimeError(outcome.get("error") or "推理 worker 异常退出")
                report_completed()
                time.sleep(0.1)
            outcomes = [read_json(spec["result_file"]) for _, _, spec in processes]
            failed = [outcome for outcome in outcomes if outcome["status"] != "completed"]
            if failed:
                raise RuntimeError(failed[0].get("error") or "推理 worker 未完整完成")
            if any(child.returncode != 0 for child, _, _ in processes):
                raise RuntimeError("推理 worker 返回了非零退出码")
            for _, identity, _ in processes:
                collect_processes(identity, known)
            terminate_processes(list(known.values()))
            report_completed()
            return outcomes
        except BaseException:
            for _, identity, _ in processes:
                collect_processes(identity, known)
            terminate_processes(list(known.values()))
            raise


def _prepare_labels(datasets):
    """只在评估阶段读取当前目标身份，缺标签保持为空并按指标标为不适用。"""
    for dataset, samples in datasets:
        for sample in samples:
            identities = []
            for path in sample["target_paths"]:
                identity = audio_identity(path, dataset["target_channel"])
                if identity["sample_rate"] != sample["sample_rate"] or identity["num_samples"] != sample["num_samples"]:
                    raise ValueError(f"目标参考与混合采样率或长度不一致：{path}")
                identities.append(identity)
            sample["target_identities"] = identities


def _staged_dse_output(directory, worker_output, rows, samples, *, task=None, dataset=None, use_sample_ids=False):
    """按数据集规则整理冻结 worker 音频，并无损转换历史 WAV。"""
    staged = directory / worker_output
    if any(Path(row["prediction_path"]).parent != staged / "audio" for row in rows):
        raise ValueError("冻结 worker 的音频越过暂存目录")
    stems = audio_sample_stems(samples, use_sample_ids=use_sample_ids)
    samples_by_id = {sample["sample_id"]: sample for sample in samples}
    reference_slots = {}
    if task == "separation":
        from utils.evaluation.validation_metrics import match_predictions

        for sample in samples:
            entries = sorted((row for row in rows if row["sample_id"] == sample["sample_id"]),
                             key=lambda row: row["prediction_index"])
            _, targets = read_sample(sample, dataset)
            permutation = range(len(entries))
            if targets is not None:
                waveforms = np.stack([sf.read(row["prediction_path"], dtype="float32")[0] for row in entries])
                _, permutation = match_predictions(waveforms, targets)
            for target_index, prediction_index in enumerate(permutation):
                reference_slots[(sample["sample_id"], entries[prediction_index]["prediction_index"])] = target_index
    names = []
    for row in rows:
        source = Path(row["prediction_path"])
        if source.parent != staged / "audio":
            raise ValueError("冻结 DSE worker 的音频越过暂存目录")
        sample_id = row["sample_id"]
        filenames = prediction_filenames(stems[sample_id], samples_by_id[sample_id], row["prediction_count"])
        index = reference_slots.get((sample_id, row["prediction_index"]), row["prediction_index"])
        filename = filenames[index]
        names.append((source, filename))
    if all(source.name == name for source, name in names):
        return staged
    normalized = directory / f".normalized_{worker_output}"
    audio = normalized / "audio"
    audio.mkdir(parents=True)
    for row, (source, name) in zip(rows, names):
        destination = audio / name
        if source.suffix.lower() == ".wav":
            transcode_prediction_to_flac(source, destination)
        elif source.suffix.lower() == ".flac":
            source.rename(destination)
        else:
            raise ValueError(f"冻结 worker 返回了未知音频格式：{source}")
        row["prediction_path"] = str(destination)
    return normalized


def _coordinate(entry, model_class, probe_class, task, config_path, overrides, replacements, job, progress):
    """按底座固定结果根目录，更新所选分支的当前状态，完整发布后再评估。"""
    experiment = entry.parent.parent
    dse_worker_output = job.get("dse_worker_output")
    use_sample_ids = job.get("use_sample_ids", False)
    training_task = task
    if dse_worker_output is not None:
        training_task = yaml.safe_load((experiment / "config.yaml").read_text(encoding="utf-8"))["task"]
        if ((task != training_task and not (task == "doa_separation" and training_task in DSE_TASKS))
                or dse_worker_output not in {"model", "model_output"}):
            raise ValueError("当前协调器只支持同任务冻结模型，或 DSE 模型的逐 DOA 推理")
    config, train, information = load_inference_config(experiment, config_path, training_task, overrides, replacements)
    localization = task == "localization_3d"
    extraction_to_doa = task == "doa_separation" and training_task in DSE_TASKS
    if extraction_to_doa and config["output_names"] != ["model"]:
        raise ValueError("兼容 DSE 协调器只支持 output_names: [model]")
    artifacts = resolve_artifacts(experiment, train, config)
    base = artifacts["base"]
    suffix = "_doa_separation_outputs" if extraction_to_doa else "_outputs"
    run = experiment / "inference" / (Path(base["file"]).stem + suffix)
    run.mkdir(parents=True, exist_ok=True)
    if config["mode"] != "evaluate" and model_class is None and dse_worker_output is None:
        raise ValueError("推理入口没有绑定实际模型")
    parameter = _count_parameter(model_class) if task == "separation" and config["mode"] != "evaluate" else None
    if task == "separation" and model_class is None and job.get("frozen_count_parameter") is not None:
        default = inspect.Parameter.empty if job["frozen_count_parameter"]["required"] else None
        parameter = inspect.Parameter("target_count", inspect.Parameter.KEYWORD_ONLY, default=default)
    conditioned = parameter is not None
    if config["mode"] == "evaluate":
        prior = read_json(run / config["datasets"][0]["name"] / "run.json")
        conditioned = prior["outputs"][config["output_names"][0]]["prediction_definition"]["count_conditioned"]
    target_type = config.get("target_type") if config["mode"] != "infer" or task == "separation" else None
    datasets = [(dataset, build_samples(dataset, task, target_type=target_type)) for dataset in config["datasets"]]
    if parameter is not None and parameter.default is inspect.Parameter.empty and any(sample["target_count"] is None for _, samples in datasets for sample in samples):
        raise ValueError("当前模型要求 target_count，无标签数据必须显式提供")
    definitions = {name: {"task": task, "model_class": information["model_class"], "network_config": train["network_config"],
        "artifacts": branch_artifacts(artifacts, name), "count_conditioned": conditioned,
        "runtime": {key: config["runtime"][key] for key in ("seed", "deterministic")}} for name in config["output_names"]}
    if localization:
        definitions["model"].update(array_geometry=train["array_geometry"], sound_speed=train["loss"]["sound_speed"])
    if extraction_to_doa:
        definitions["model"]["training_task"] = training_task
    identities = {dataset["name"]: input_identity(dataset, samples, task, conditioned) for dataset, samples in datasets}
    previous = prepare_evaluation(config, datasets, definitions, identities, run)
    reused = set()
    if job.get("reuse_completed_predictions"):
        if config["mode"] != "infer_evaluate" or config["output_names"] != ["model"]:
            raise ValueError("自动复用只允许 infer_evaluate 的 model 输出")
        for dataset, samples in datasets:
            try:
                confirmed = prepare_evaluation({**config, "mode": "evaluate", "prediction_run": str(run)},
                    [(dataset, samples)], definitions, identities, run)
            except (ValueError, OSError, KeyError):
                continue
            previous.update(confirmed)
            reused.add(dataset["name"])
    devices = [] if localization and config["mode"] == "evaluate" else _devices(config)
    states = {}
    for dataset, samples in datasets:
        folder = run / dataset["name"]
        folder.mkdir(exist_ok=True)
        json_path = folder / "run.json"
        info = read_json(json_path) if json_path.is_file() else {"schema": 1, "experiment_dir": str(experiment),
            "checkpoint": base["file"], "checkpoint_sha256": base["sha256"], "dataset": dataset["name"], "outputs": {}}
        if info["experiment_dir"] != str(experiment) or info["checkpoint_sha256"] != base["sha256"]:
            raise ValueError("同名底座目录的实验或权重内容身份不同")
        yaml_path = folder / "config.yaml"
        saved = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) if yaml_path.is_file() else {"experiment_dir": str(experiment), "dataset": dataset["name"], "outputs": {}}
        for name in config["output_names"]:
            info["outputs"][name] = {**info["outputs"].get(name, {}), "status": "running", "error": None,
                "inference_status": "completed" if config["mode"] == "evaluate" or dataset["name"] in reused else "running",
                "evaluation_status": "disabled" if config["mode"] == "infer" else "pending",
                "prediction_definition": definitions[name], "artifacts": branch_artifacts(artifacts, name),
                "input_identity": identities[dataset["name"]], "execution_runtime": config["runtime"],
                "execution_device": job.get("execution_device"),
                "started_at": datetime.now().astimezone().isoformat(timespec="seconds")}
            if revision := job.get("coordinator_git_revision"):
                info["outputs"][name]["coordinator_git_revision"] = revision
            if config["mode"] != "evaluate" and dataset["name"] not in reused:
                info["outputs"][name].pop("audio_retention", None)
            # 本次运行重新建立评估身份，旧的补评和注册记录不适用于新结果。
            for field in ("supplemental_evaluation", "speaker_reference_sha256"):
                info["outputs"][name].pop(field, None)
            saved["outputs"][name] = copy.deepcopy({**config, "datasets": [dataset], "output_names": [name], "prediction_run": None})
        write_yaml(yaml_path, saved)
        with (folder / "run.log").open("a", encoding="utf-8") as log:
            log.write(f"mode={config['mode']} outputs={config['output_names']}\n")
        states[dataset["name"]] = info

    def publish(stage=None, outcome=None, *, summarize=True, error_message=None):
        """发布测试集层当前状态，所选分支聚合结果用于自动恢复与父进程事件。"""
        selected = []
        for dataset, _ in datasets:
            info = states[dataset["name"]]
            write_json(run / dataset["name"] / "run.json", info)
            if summarize and not localization:
                rebuild_summary(run / dataset["name"], dataset["name"], info["outputs"])
            selected.extend(info["outputs"][name] for name in config["output_names"])
        status = "completed" if all(item["status"] == "completed" for item in selected) else "running"
        for candidate in ("failed", "cancelled"):
            if any(item["status"] == candidate for item in selected):
                status = candidate
        status = outcome or status
        inference_status = "completed" if all(item["inference_status"] == "completed" for item in selected) else status
        evaluation_status = "disabled" if config["mode"] == "infer" else ("completed" if all(item["evaluation_status"] == "completed" for item in selected) else status)
        event = {"status": status, "run_dir": str(run),
            "prediction_run": str(run) if inference_status == "completed" else None,
            "inference_status": inference_status, "evaluation_status": evaluation_status,
            "error": error_message or next((item["error"] for item in selected if item.get("error")), None)}
        if stage is not None:
            event["stage"] = stage
        _emit(job, event)
        return event

    publish("evaluate" if config["mode"] == "evaluate" else "infer")
    try:
        torch.set_num_threads(config["runtime"]["cpu_threads"])
        _seed_runtime(config["runtime"], config["runtime"]["seed"])
        pending_datasets = [(dataset, samples) for dataset, samples in datasets if dataset["name"] not in reused]
        if config["mode"] != "evaluate" and pending_datasets:
            with tempfile.TemporaryDirectory(prefix=".staging_", dir=run) as temporary:
                staging = Path(temporary)
                try:
                    # 多方向提取直接前向底座，冻结 worker 继续校验原训练任务和模型。
                    worker_artifacts = ({**artifacts, "workflow_kind": "normal"}
                                        if extraction_to_doa
                                        else artifacts)
                    outcomes = _run_workers(entry, model_class, probe_class, task, pending_datasets,
                                            config, train, worker_artifacts, devices, staging, progress)
                finally:
                    worker_log = staging / "run.log"
                    if worker_log.is_file():
                        for dataset, _ in datasets:
                            with (run / dataset["name"] / "run.log").open("a", encoding="utf-8") as log:
                                log.write(worker_log.read_text(encoding="utf-8", errors="replace"))
                for dataset, samples in pending_datasets:
                    progress.saving(dataset, len(samples))
                    name = dataset["name"]
                    previous[name] = {}
                    for output in config["output_names"]:
                        rows = [row for outcome in outcomes for row in outcome["records"][name][output]]
                        output_folder = output_directory(output)
                        staged = staging / name / output_folder
                        if dse_worker_output is not None:
                            worker_folder = f"{output}_output" if dse_worker_output == "model_output" else output
                            staged = _staged_dse_output(staging / name, worker_folder, rows, samples,
                                                        task=task, dataset=dataset, use_sample_ids=use_sample_ids)
                        if localization:
                            from utils.inference.localization_output import publish_localization

                            previous[name][output] = publish_localization(staged, run / name / output_folder, rows, samples)
                            states[name]["outputs"][output].update(
                                inference_status="completed", prediction_naming="localization_npz",
                                # 保存原始预测后可以在复评时重新搜索方向，否则只能复用原网格。
                                fixed_elevation_range_deg=(None if config["output"]["save_raw_predictions"]
                                                           else config["decoder"]["elevation_range_deg"]),
                                manifest_sha256=file_sha256(run / name / output_folder / "outputs.csv"),
                            )
                            continue
                        indexed = publish_output(staged, run / name / output_folder, rows, samples)
                        previous[name][output] = indexed
                        states[name]["outputs"][output].update(inference_status="completed",
                            prediction_naming=SAMPLE_ID_PREDICTION_NAMING if use_sample_ids else PREDICTION_NAMING,
                            manifest_sha256=file_sha256(run / name / output_folder / "outputs.csv"),
                            prediction_counts={sample_id: entries[0]["prediction_count"] for sample_id, entries in indexed.items()})
                publish("prediction_complete")
        if localization:
            from utils.evaluation.localization_evaluation import evaluate_localization, write_localization_summary

            for dataset, samples in datasets:
                name = dataset["name"]
                state = states[name]["outputs"]["model"]
                if config["mode"] != "infer":
                    state["evaluation_status"] = "running"
                    publish("evaluate")
                    progress.start("evaluate", dataset, len(samples))
                    summary = evaluate_localization(run / name, dataset, samples, previous[name]["model"],
                                                    config, train, progress.evaluated_sample, checkpoint=base["file"])
                    state.update(evaluation_status="completed", metric_metadata=summary)
                else:
                    state.pop("metric_metadata", None)
                    write_localization_summary(run / name, name)
                state.update(status="completed", finished_at=datetime.now().astimezone().isoformat(timespec="seconds"))
        elif config["mode"] == "infer":
            for dataset, samples in datasets:
                info = states[dataset["name"]]
                for output in config["output_names"]:
                    retention = retain_prediction_audio(run / dataset["name"], output, samples, config["save_audio_count"])
                    info["outputs"][output].update(
                        status="completed", finished_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                        audio_retention=retention,
                        manifest_sha256=file_sha256(run / dataset["name"] / output_directory(output) / "outputs.csv"),
                    )
        else:
            first_dataset, first_samples = datasets[0]
            output_count = len(config["output_names"])
            progress.start("evaluate", first_dataset, len(first_samples) * output_count)
            _prepare_labels(datasets)
            for dataset, samples in datasets:
                prepare_speaker_references(dataset, samples, config["metrics"])
            temporary_root = Path(job["event_file"]).parent if job.get("event_file") else None
            evaluation_root = Path(__file__).resolve().parents[2] if dse_worker_output is not None else entry.parent
            cuda_tokens = tuple(device["token"] for device in devices if device["device"] == "cuda")
            parallel_metrics = config["runtime"]["metric_device"] == "cpu" or len(cuda_tokens) > 1
            context = (evaluation_workers(evaluation_root, config, datasets, temporary_root=temporary_root,
                                          device_tokens=cuda_tokens) if parallel_metrics else nullcontext())
            with context as workers, ExitStack() as metric_cleanup:
                suite = create_metric_suite(config, datasets) if workers is None else None
                if suite is not None:
                    metric_cleanup.callback(suite.close)
                metadata = suite.metadata() if workers is None else workers.metadata
                for dataset_index, (dataset, samples) in enumerate(datasets):
                    if dataset_index:
                        progress.start("evaluate", dataset, len(samples) * output_count)
                    for output in config["output_names"]:
                        state = states[dataset["name"]]["outputs"][output]
                        state["evaluation_status"] = "running"
                        publish("evaluate", summarize=False)
                        dataset_dir = run / dataset["name"]
                        predictions = previous[dataset["name"]][output]
                        if workers is None:
                            annotations = evaluate_output(dataset_dir, output, task, dataset, samples, predictions,
                                                          suite, on_sample=progress.evaluated_sample)
                        else:
                            completed_before = progress.completed
                            saving = progress.saving if completed_before + len(samples) == progress.total else None
                            annotations = workers.evaluate(
                                dataset_dir, output, task, dataset, samples, predictions,
                                on_progress=lambda count: progress.update(completed_before + count), on_saving=saving,
                            )
                        if suite is not None:
                            metadata["performance"] = suite.performance()
                        state.update(
                            status="running", evaluation_status="completed", annotations=annotations,
                            evaluation_target_type=target_type, metric_metadata=metadata,
                            finished_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                            evaluation_samples=[
                                {"sample_id": sample["sample_id"], "target_count": sample["target_count"],
                                 "num_speakers": sample["num_speakers"],
                                 **({"language": sample["language"]} if "language" in sample else {})}
                                for sample in samples
                            ],
                        )
                        if "speaker_references" in samples[0]:
                            state["speaker_reference_sha256"] = json_sha256([
                                [sample["sample_id"], sample["speaker_references"]] for sample in samples
                            ])
                        state["audio_retention"] = retain_prediction_audio(
                            dataset_dir, output, samples, config["save_audio_count"],
                        )
                        state["manifest_sha256"] = file_sha256(dataset_dir / output_directory(output) / "outputs.csv")
                        state["status"] = "completed"
                        publish()
                        if workers is not None:
                            workers.release_branch()
    except BaseException as error:
        cancelled = isinstance(error, (KeyboardInterrupt, SystemExit))
        for dataset, _ in datasets:
            with (run / dataset["name"] / "run.log").open("a", encoding="utf-8") as log:
                traceback.print_exc(file=log)
            for output in config["output_names"]:
                state = states[dataset["name"]]["outputs"][output]
                if state["status"] == "completed":
                    continue
                state.update(status="cancelled" if cancelled else "failed", error=f"{type(error).__name__}: {error}",
                             finished_at=datetime.now().astimezone().isoformat(timespec="seconds"))
                if state["inference_status"] != "completed":
                    state["inference_status"] = state["status"]
                elif config["mode"] != "infer" and state["evaluation_status"] != "completed":
                    state["evaluation_status"] = state["status"]
        failure_status = "cancelled" if cancelled else "failed"
        result = publish(outcome=failure_status, error_message=f"{type(error).__name__}: {error}")
        if cancelled:
            raise
        return result
    return publish()


def execute_frozen_inference(entry_path, model_class, expected_task, config_path, overrides=None, replace_sections=None, job=None, probe_class=None):
    """冻结入口直接调用的公共流程，worker 分片通过内部环境协议传递。"""
    entry, job = Path(entry_path).resolve(), job or {}
    partition = os.environ.get("CORE_DSE_INFERENCE_PARTITION")
    if partition:
        return _run_worker(entry, model_class, probe_class, expected_task, read_json(partition))
    progress = InferenceProgress(job.get("progress_file"))
    old_term = signal.getsignal(signal.SIGTERM)
    def interrupted(signum, frame):
        """将终止信号转换为能够清理 worker 的用户中断。"""
        raise KeyboardInterrupt("推理收到终止信号")
    signal.signal(signal.SIGTERM, interrupted)
    try:
        result = _coordinate(entry, model_class, probe_class, expected_task, config_path,
                             overrides, replace_sections, job, progress)
    except KeyboardInterrupt:
        raise
    except Exception as error:
        traceback.print_exc()
        previous = read_json(job["event_file"]) if job.get("event_file") and Path(job["event_file"]).is_file() else {}
        result = {"status": "failed", "run_dir": previous.get("run_dir"), "error": f"{type(error).__name__}: {error}"}
        _emit(job, result)
    finally:
        signal.signal(signal.SIGTERM, old_term)
        progress.close()
    if job.get("result_file"):
        write_json(job["result_file"], result)
    elif progress.display is not None and result["status"] == "completed":
        progress.display.message(f"推理评估已完成：{result['run_dir']}")
    return result
