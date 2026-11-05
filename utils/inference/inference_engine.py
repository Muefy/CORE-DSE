"""隔离模型推理与指标评估，先完整发布原始预测，再执行可独立恢复的评估。"""

import inspect
import json
import os
import random
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf
import torch

from utils.inference.inference_config import absolute_path, load_inference_config, read_json, write_yaml
from utils.inference.inference_data import (audio_identity, build_samples, file_sha256, input_identity,
                                             read_sample, waveform_sha256)
from utils.inference.inference_launcher import (collect_processes, map_device_tokens, process_identity,
                                                 terminate_processes)
from utils.evaluation.evaluation_engine import (create_metric_suite, finalize_evaluation,
                                                 prepare_evaluation, resolve_prediction_run)
from utils.inference.inference_output import (PREDICTION_FIELDS, validate_predictions, write_csv, write_json)
from utils.training.checkpoint_manager import load_model_weights, resolve_checkpoint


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
        return [{"device": "cuda", "token": token} for token in tokens]
    if runtime["metric_device"] == "cuda" and config["mode"] != "infer":
        raise ValueError("CPU 推理 worker 不能使用不可见的 CUDA 指标设备")
    return [{"device": "cpu", "token": ""}]


def _checkpoint(experiment, config):
    """复评只核对原权重内容身份，不构建模型或加载权重 Tensor。"""
    if config["mode"] == "evaluate":
        _, previous = resolve_prediction_run(config["prediction_run"])
        if previous.get("experiment_dir") != str(experiment):
            raise ValueError("prediction_run 不属于当前实验")
        selected = Path(previous["checkpoint"])
        if not selected.is_file() or file_sha256(selected) != previous.get("checkpoint_sha256"):
            raise ValueError("原始推理权重缺失或内容已改变")
        if config["checkpoint"]["file"] is not None:
            requested = absolute_path(config["checkpoint"]["file"], experiment / "checkpoints")
            if requested != selected:
                raise ValueError("复评不得指定另一份模型权重")
        return selected
    selected = config["checkpoint"]["file"]
    if selected:
        checkpoint = absolute_path(selected, experiment / "checkpoints")
        if not checkpoint.is_file():
            raise FileNotFoundError(f"推理权重不存在：{checkpoint}")
        return checkpoint
    return resolve_checkpoint(experiment, config["checkpoint"]["metric"], config["checkpoint"]["rank"])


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


def _run_worker(entry, model_class, expected_task, spec):
    """只运行模型并写原始输出，所有参考读取、PIT 和指标留给评估阶段。"""
    result = {"status": "failed", "run_dir": spec["run_dir"], "error": None}
    try:
        config, train = spec["config"], spec["train"]
        if config["mode"] == "evaluate" or model_class is None:
            raise ValueError("推理 worker 必须绑定实际模型，不能执行纯评估")
        runtime = config["runtime"]
        torch.set_num_threads(runtime["cpu_threads"])
        _seed_runtime(runtime, runtime["seed"] + 1000 * spec["rank"])
        device = torch.device(spec["device"] + (":0" if spec["device"] == "cuda" else ""))
        required = getattr(model_class, "required_device", None)
        if required is not None and required != device.type:
            raise RuntimeError(f"模型 {model_class.__name__} 要求 {required}，当前推理设备为 {device.type}")
        module = sys.modules.get(model_class.__module__)
        dependency_check = getattr(module, "validate_official_dependencies", None)
        if dependency_check is not None:
            dependency_check()
        if device.type == "cuda":
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError("推理 worker 必须只看到被指派的一张 GPU")
            torch.cuda.set_device(0)
            torch.cuda.manual_seed_all(runtime["seed"] + 1000 * spec["rank"])
        checkpoint = torch.load(spec["checkpoint"], map_location="cpu", weights_only=False)
        metadata = checkpoint.get("metadata", {}) if isinstance(checkpoint, dict) else {}
        actual_class = f"{model_class.__module__}.{model_class.__qualname__}"
        if metadata.get("task", expected_task) != expected_task or metadata.get("model_class", actual_class) != actual_class:
            raise ValueError("权重的任务或模型身份与冻结入口不符")
        model = model_class(**train["network_config"]).to(device)
        weights = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else load_model_weights(spec["checkpoint"])
        model.load_state_dict(weights, strict=True)
        model.eval()
        del checkpoint, weights
        write_json(spec["ready_file"], {"status": "ready"})
        while not Path(spec["start_file"]).is_file():
            time.sleep(0.05)
        records = {}
        for dataset, samples in spec["datasets"]:
            predictions = []
            output_dir = Path(spec["run_dir"]) / dataset["name"] / "predictions"
            for sample in samples:
                mixture, _ = read_sample(sample, dataset, load_targets=False)
                prediction = _forward(model, mixture, sample, expected_task, device)
                count = len(prediction)
                for prediction_index, waveform in enumerate(prediction):
                    suffix = "_enhanced.wav" if count == 1 else f"_target_{prediction_index+1:02d}.wav"
                    path = output_dir / (sample["sample_id"] + suffix)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if path.exists():
                        raise FileExistsError(f"拒绝覆盖原始预测：{path}")
                    temporary = path.with_name("." + path.name + ".tmp")
                    sf.write(temporary, waveform, sample["sample_rate"], subtype="PCM_16", format="WAV")
                    decoded, rate = sf.read(temporary, dtype="float32", always_2d=True)
                    if decoded.shape != (sample["num_samples"], 1) or rate != sample["sample_rate"] or not np.isfinite(decoded).all():
                        raise ValueError("PCM16 输出回读失败")
                    os.replace(temporary, path)
                    predictions.append({"sample_id": sample["sample_id"], "prediction_index": prediction_index,
                                        "prediction_count": count, "mixture_path": sample["mixture_path"],
                                        "prediction_path": str(path.resolve()), "sample_rate": sample["sample_rate"],
                                        "num_samples": sample["num_samples"], "waveform_sha256": waveform_sha256(decoded[:, 0]),
                                        "output_peak": float(np.max(np.abs(waveform))),
                                        "clipped_samples": int(np.count_nonzero((waveform > 32767 / 32768) | (waveform < -1.0)))})
                print(f"worker={spec['rank']} dataset={dataset['name']} sample_id={sample['sample_id']}", flush=True)
            records[dataset["name"]] = predictions
        result.update(status="completed", records=records)
    except BaseException as error:
        result.update(status="cancelled" if isinstance(error, KeyboardInterrupt) else "failed",
                      error=f"{type(error).__name__}: {error}")
        traceback.print_exc()
    write_json(spec["result_file"], result)
    return {key: result[key] for key in ("status", "run_dir", "error")}


def _run_workers(entry, model_class, task, datasets, config, train, checkpoint, devices, run):
    """隔离并监控整组 worker，任何启动或前向异常都会结束已启动进程。"""
    processes, known = [], {}
    with tempfile.TemporaryDirectory(prefix="core_dse_workers_") as temporary, (run / "run.log").open("a", encoding="utf-8") as log:
        folder = Path(temporary)
        try:
            for rank, device in enumerate(devices):
                spec = {"run_dir": str(run), "rank": rank, "device": device["device"], "config": config,
                        "train": train, "checkpoint": str(checkpoint),
                        "datasets": [(dataset, samples[rank::len(devices)]) for dataset, samples in datasets],
                        "ready_file": str(folder / f"ready_{rank}.json"), "start_file": str(folder / "start.json"),
                        "result_file": str(folder / f"result_{rank}.json")}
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
                time.sleep(0.1)
            outcomes = [read_json(spec["result_file"]) for _, _, spec in processes]
            if any(child.returncode != 0 for child, _, _ in processes):
                raise RuntimeError("推理 worker 返回了非零退出码")
            failed = [outcome for outcome in outcomes if outcome["status"] != "completed"]
            if failed:
                raise RuntimeError(failed[0].get("error") or "推理 worker 未完整完成")
            for _, identity, _ in processes:
                collect_processes(identity, known)
            terminate_processes(list(known.values()))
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


def _coordinate(entry, model_class, task, config_path, overrides, replacements, job):
    """先提交可复用的原始预测，再独立提交评估状态和目标映射。"""
    experiment = entry.parent.parent
    config, train, information = load_inference_config(experiment, config_path, task, overrides, replacements)
    if config["mode"] != "evaluate" and model_class is None:
        raise ValueError("推理入口尚未绑定实际模型")
    parameter = _count_parameter(model_class) if task == "separation" and config["mode"] != "evaluate" else None
    count_conditioned = parameter is not None
    if config["mode"] == "evaluate":
        _, raw_information = resolve_prediction_run(config["prediction_run"])
        count_conditioned = raw_information.get("prediction_definition", {}).get("count_conditioned")
        if type(count_conditioned) is not bool:
            raise ValueError("原始预测缺少明确的模型数量调用定义")
    datasets = [(dataset, build_samples(dataset, task)) for dataset in config["datasets"]]
    if config["mode"] != "evaluate" and parameter is not None and parameter.default is inspect.Parameter.empty:
        if any(sample["target_count"] is None for _, samples in datasets for sample in samples):
            raise ValueError("模型要求 target_count，无标签分离必须显式提供")
    checkpoint = _checkpoint(experiment, config)
    definition = {"task": task, "model_class": information["model_class"], "network_config": train["network_config"],
                  "checkpoint_sha256": file_sha256(checkpoint), "count_conditioned": count_conditioned,
                  "runtime": {key: config["runtime"][key] for key in ("seed", "deterministic")}}
    identities = {dataset["name"]: input_identity(dataset, samples, task, count_conditioned)
                  for dataset, samples in datasets}
    previous, prediction_run = prepare_evaluation(config, datasets, definition, identities)
    devices = _devices(config)
    required = getattr(model_class, "required_device", None)
    if config["mode"] != "evaluate" and required is not None and any(device["device"] != required for device in devices):
        raise RuntimeError(f"模型 {model_class.__name__} 要求 {required}，当前推理设备不满足")
    run = experiment / "inference" / f"{checkpoint.stem}_{datetime.now():%Y-%m-%d-%Hh%Mm%Ss}"
    run.parent.mkdir(parents=True, exist_ok=True)
    run.mkdir(exist_ok=False)
    info = {"schema": 1, "status": "running", "run_dir": str(run),
            "experiment_dir": str(experiment), "checkpoint": str(checkpoint),
            "checkpoint_sha256": definition["checkpoint_sha256"], "task": task, "mode": config["mode"],
            "prediction_run": prediction_run, "prediction_definition": definition,
            "execution_runtime": config["runtime"], "execution_device": job.get("execution_device"),
            "inference_status": "completed" if prediction_run else "running",
            "evaluation_status": "disabled" if config["mode"] == "infer" else "pending",
            "started_at": datetime.now().astimezone().isoformat(timespec="seconds"), "error": None,
            "datasets": {dataset["name"]: {"input_identity": identities[dataset["name"]], "mixtures": len(samples)}
                         for dataset, samples in datasets}, "metric_metadata": []}
    write_yaml(run / "config.yaml", config)
    (run / "run.log").write_text(f"task={task} mode={config['mode']}\nexp_info:\n{config['exp_info']}\n", encoding="utf-8")

    def publish(stage=None):
        """完整发布阶段状态，再通知父进程选择正确的失败恢复路径。"""
        write_json(run / "run.json", info)
        event = {key: info[key] for key in ("status", "run_dir", "error", "inference_status", "evaluation_status", "prediction_run")}
        if stage is not None:
            event["stage"] = stage
        _emit(job, event)

    publish("evaluate" if prediction_run else "infer")
    try:
        torch.set_num_threads(config["runtime"]["cpu_threads"])
        _seed_runtime(config["runtime"], config["runtime"]["seed"])
        if not prediction_run:
            outcomes = _run_workers(entry, model_class, task, datasets, config, train, checkpoint, devices, run)
            indexed = {}
            for dataset, samples in datasets:
                name = dataset["name"]
                rows = [row for outcome in outcomes for row in outcome["records"][name]]
                grouped = validate_predictions(rows, samples)
                rows = [row for sample_id in sorted(grouped) for row in grouped[sample_id]]
                folder = run / name
                folder.mkdir(parents=True, exist_ok=True)
                manifest = folder / "predictions.csv"
                write_csv(manifest, rows, PREDICTION_FIELDS)
                indexed[name] = grouped
                info["datasets"][name]["manifest_sha256"] = file_sha256(manifest)
                info["datasets"][name]["prediction_counts"] = {sample_id: entries[0]["prediction_count"] for sample_id, entries in grouped.items()}
                for sample in samples:
                    sample["prediction_count"] = grouped[sample["sample_id"]][0]["prediction_count"]
                    if sample["target_count"] is None:
                        sample["target_count"] = sample["prediction_count"]
            previous = indexed
            info["inference_status"] = "completed"
            publish("prediction_complete")
        if config["mode"] != "infer":
            info["evaluation_status"] = "running"
            publish("evaluate")
            _prepare_labels(datasets)
            suite = create_metric_suite(config, datasets)
            info["metric_metadata"] = [suite.metadata()]
            records = [(dataset, samples, previous[dataset["name"]]) for dataset, samples in datasets]
            info["annotations"] = finalize_evaluation(run, task, records, suite)
            info["evaluation_status"] = "completed"
        info["status"] = "completed"
    except BaseException as error:
        cancelled = isinstance(error, (KeyboardInterrupt, SystemExit))
        info["status"] = "cancelled" if cancelled else "failed"
        if info["inference_status"] != "completed":
            info["inference_status"] = info["status"]
        elif config["mode"] != "infer":
            info["evaluation_status"] = info["status"]
        info["error"] = f"{type(error).__name__}: {error}"
        with (run / "run.log").open("a", encoding="utf-8") as log:
            traceback.print_exc(file=log)
        if cancelled:
            info["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
            publish()
            raise
    info["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    publish()
    return {key: info[key] for key in ("status", "run_dir", "error", "inference_status", "evaluation_status", "prediction_run")}


def execute_frozen_inference(entry_path, model_class, expected_task, config_path, overrides=None, replace_sections=None, job=None):
    """冻结入口直接调用的公共流程，worker 分片通过内部环境协议传递。"""
    entry, job = Path(entry_path).resolve(), job or {}
    partition = os.environ.get("CORE_DSE_INFERENCE_PARTITION")
    if partition:
        return _run_worker(entry, model_class, expected_task, read_json(partition))
    old_term = signal.getsignal(signal.SIGTERM)
    def interrupted(signum, frame):
        """将终止信号转换为能够清理 worker 的用户中断。"""
        raise KeyboardInterrupt("推理收到终止信号")
    signal.signal(signal.SIGTERM, interrupted)
    try:
        result = _coordinate(entry, model_class, expected_task, config_path, overrides, replace_sections, job)
    except KeyboardInterrupt:
        raise
    except Exception as error:
        traceback.print_exc()
        previous = read_json(job["event_file"]) if job.get("event_file") and Path(job["event_file"]).is_file() else {}
        result = {"status": "failed", "run_dir": previous.get("run_dir"), "error": f"{type(error).__name__}: {error}"}
        _emit(job, result)
    finally:
        signal.signal(signal.SIGTERM, old_term)
    if job.get("result_file"):
        write_json(job["result_file"], result)
    return result
