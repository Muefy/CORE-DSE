"""执行全长 batch=1 推理与独立评估，按 GPU 分派独立 worker 并保存逐源结果。"""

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
from utils.inference.inference_data import build_samples, read_sample
from utils.inference.inference_launcher import collect_processes, map_device_tokens, process_identity, terminate_processes
from utils.inference.inference_output import (
    METRIC_FIELDS, PREDICTION_FIELDS, read_predictions, summarize_metrics,
    write_csv, write_json, write_summary,
)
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
    """评估已有预测时复用原权重身份，其余模式按具体文件或榜单选择。"""
    if config["mode"] == "evaluate":
        previous = read_json(Path(config["prediction_run"]) / "run_info.json")
        if previous.get("experiment_dir") != str(experiment):
            raise ValueError("prediction_run 不属于当前训练实验")
        if previous.get("status") != "completed":
            raise ValueError("prediction_run 必须是完整完成的推理运行")
        return Path(previous["checkpoint"]).resolve()
    selected = config["checkpoint"]["file"]
    if selected:
        result = absolute_path(selected, experiment / "checkpoints")
        if not result.is_file():
            raise FileNotFoundError(f"推理权重不存在：{result}")
        return result
    return resolve_checkpoint(experiment, config["checkpoint"]["metric"], config["checkpoint"]["rank"])


def _prepare_evaluation(config, datasets):
    """逐项确认已有 PCM16 预测与本轮测试清单完全对应，不跳过缺失样本。"""
    if config["mode"] != "evaluate":
        return {}
    run = Path(config["prediction_run"])
    predictions = {}
    for dataset, samples in datasets:
        indexed = read_predictions(run / dataset["name"] / "predictions.csv")
        if set(indexed) != {sample["uid"] for sample in samples}:
            raise ValueError(f"已有预测与 dataset={dataset['name']} 的 mixture 清单不一致")
        for sample in samples:
            rows = indexed[sample["uid"]]
            if sample["source_count"] is None:
                sample["source_count"] = len(rows)
            if len(rows) != sample["source_count"]:
                raise ValueError(f"已有预测源数不一致：{sample['uid']}")
            for row in rows:
                path = absolute_path(row["prediction_path"], run)
                if not path.is_file():
                    raise FileNotFoundError(f"已有预测不存在：{path}")
                info = sf.info(path)
                if info.samplerate != sample["sample_rate"] or info.frames != sample["num_samples"] or info.channels != 1 or info.subtype != "PCM_16":
                    raise ValueError(f"已有预测采样率、长度、通道或 PCM16 格式不符：{path}")
                row["prediction_path"] = str(path)
        predictions[dataset["name"]] = indexed
    return predictions


def _waveforms(output, count, length):
    """将单路模型输出统一为 [1,S,T]，拒绝截断、补零或错误源数。"""
    if not isinstance(output, torch.Tensor):
        raise TypeError("模型必须返回波形 Tensor，特殊输出请显式接入模型适配器")
    if output.ndim == 2:
        output = output.unsqueeze(1)
    if count is None and output.ndim == 3 and output.shape[1] > 0:
        count = output.shape[1]
    if output.shape != (1, count, length) or not torch.isfinite(output).all():
        raise ValueError(f"模型输出形状或数值错误，预期 (1,{count},{length})，实际 {tuple(output.shape)}")
    return output[0]


def _forward(model, mixture, sample, task, device):
    """保持每次前向仅一个 mixture；逐 DOA 查询复用同一模型参数。"""
    inputs = torch.from_numpy(mixture).unsqueeze(0).to(device)
    count, length = sample["source_count"], sample["num_samples"]
    with torch.inference_mode():
        if task in {"extraction_2d", "extraction_3d", "doa_separation"}:
            outputs = []
            for direction in sample["doa"]:
                value = torch.tensor([direction[0]] if len(direction) == 1 else [direction], dtype=torch.float32, device=device)
                outputs.append(_waveforms(model(inputs, value), 1, length)[0])
            prediction = torch.stack(outputs)
        elif task == "separation":
            parameter = inspect.signature(model.forward).parameters.get("source_count")
            if parameter is not None:
                if parameter.kind not in {inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY}:
                    raise ValueError("source_count 必须是可按关键字传入的显式 forward 参数")
                if count is None and parameter.default is inspect.Parameter.empty:
                    raise ValueError("模型 forward 必须提供 source_count，测试集却未声明源数")
                output = model(inputs, source_count=count) if count is not None else model(inputs)
            else:
                output = model(inputs)
            prediction = _waveforms(output, count, length)
        else:
            prediction = _waveforms(model(inputs), 1, length)
    if count is None:
        count = prediction.shape[0]
        sample["source_count"] = count
    if prediction.shape != (count, length):
        raise ValueError(f"实际查询源数与 source_count 不符：{sample['uid']}")
    return prediction.detach().cpu().numpy()


def _run_worker(entry, model_class, expected_task, spec):
    """在唯一设备中处理分片；启动后先完成依赖和权重预检再开始写音频。"""
    result = {"status": "failed", "run_dir": spec["run_dir"], "error": None}
    try:
        config, train = spec["config"], spec["train"]
        if config["mode"] == "evaluate":
            raise ValueError("evaluate 只由 coordinator 执行，不启动模型 worker")
        runtime = config["runtime"]
        torch.set_num_threads(runtime["cpu_threads"])
        seed = runtime["seed"] + 1000 * spec["rank"]
        _seed_runtime(runtime, seed)
        device = torch.device(spec["device"] + (":0" if spec["device"] == "cuda" else ""))
        if device.type == "cuda":
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError("推理 worker 必须恰好看到其指派的一张 GPU")
            torch.cuda.set_device(0)
            torch.cuda.manual_seed_all(seed)
        model = None
        if model_class is None:
            raise ValueError("冻结推理入口未绑定实际模型")
        checkpoint = torch.load(spec["checkpoint"], map_location="cpu", weights_only=False)
        metadata = checkpoint.get("metadata", {}) if isinstance(checkpoint, dict) else {}
        actual_class = f"{model_class.__module__}.{model_class.__qualname__}"
        if metadata.get("task", expected_task) != expected_task or metadata.get("model_class", actual_class) != actual_class:
            raise ValueError("权重中的实际模型或任务元数据与冻结入口不一致")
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
            output_dir = Path(spec["run_dir"]) / dataset["name"] / "enhanced"
            for position, sample in enumerate(samples, 1):
                mixture, references = read_sample(sample, dataset)
                prediction = _forward(model, mixture, sample, expected_task, device)
                permutation = list(range(sample["source_count"]))
                paths = []
                for source, waveform in enumerate(prediction):
                    suffix = "_enhanced.wav" if sample["source_count"] == 1 else f"_source_{source+1:02d}.wav"
                    path = output_dir / (sample["uid"] + suffix)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(path, waveform, sample["sample_rate"], subtype="PCM_16")
                    paths.append(path.resolve())
                prediction = np.stack([sf.read(path, dtype="float32")[0] for path in paths])
                if prediction.shape != (sample["source_count"], sample["num_samples"]) or not np.isfinite(prediction).all():
                    raise ValueError(f"PCM16 预测形状或数值错误：{sample['uid']}")
                for source, path in enumerate(paths):
                    predictions.append({"uid": sample["uid"], "source_index": source,
                                        "prediction_source_index": permutation[source], "source_count": sample["source_count"],
                                        "mixture_path": sample["mixture_path"],
                                        "reference_path": sample["reference_paths"][source] if references is not None else "",
                                        "prediction_path": str(path), "sample_rate": sample["sample_rate"],
                                        "num_samples": sample["num_samples"],
                                        "doa": json.dumps(sample["doa"][source]) if sample["doa"] else "",
                                        "permutation": json.dumps(permutation), "matching": "unmatched" if expected_task == "separation" else "fixed"})
                print(f"worker={spec['rank']} dataset={dataset['name']} mixture={position}/{len(samples)} uid={sample['uid']}", flush=True)
            records[dataset["name"]] = {"predictions": predictions}
        result.update(status="completed", records=records)
    except BaseException as error:
        result.update(status="cancelled" if isinstance(error, KeyboardInterrupt) else "failed", error=f"{type(error).__name__}: {error}")
        traceback.print_exc()
    write_json(spec["result_file"], result)
    return {key: result[key] for key in ("status", "run_dir", "error")}


def _finalize_predictions(run, config, task, datasets, outcomes, previous, suite):
    """全部推理 worker 退出后，统一读取 PCM16、匹配源顺序并执行公共指标。"""
    summaries = []
    for dataset, samples in datasets:
        predictions = []
        if config["mode"] == "evaluate":
            for rows in previous[dataset["name"]].values():
                predictions.extend(rows)
        else:
            for outcome in outcomes:
                predictions.extend(outcome["records"][dataset["name"]]["predictions"])
        indexed = {}
        for row in predictions:
            indexed.setdefault(row["uid"], []).append(row)
        if set(indexed) != {sample["uid"] for sample in samples}:
            raise ValueError(f"worker 的 mixture 清单不完整：{dataset['name']}")
        predictions, metrics = [], []
        for position, sample in enumerate(samples, 1):
            rows = sorted(indexed[sample["uid"]], key=lambda row: int(row["source_index"]))
            count = len(rows)
            if sample["source_count"] is None:
                sample["source_count"] = count
            if count != sample["source_count"] or [int(row["source_index"]) for row in rows] != list(range(count)):
                raise ValueError(f"worker 的预测源数不完整：{sample['uid']}")
            mixture, references = read_sample(sample, dataset)
            prediction = np.stack([sf.read(row["prediction_path"], dtype="float32")[0] for row in rows])
            if prediction.shape != (count, sample["num_samples"]) or not np.isfinite(prediction).all():
                raise ValueError(f"PCM16 预测形状或数值错误：{sample['uid']}")
            if task == "separation" and references is not None and not all(row.get("matching") == "si_sdr" for row in rows):
                from utils.metrics.evaluation_metrics import match_predictions

                prediction, permutation = match_predictions(prediction, references)
                rows = [rows[int(index)] for index in permutation]
                original_order = [int(row["prediction_source_index"]) for row in rows]
                for source, row in enumerate(rows):
                    row.update(source_index=source, permutation=json.dumps(original_order), matching="si_sdr")
            for source, row in enumerate(rows):
                row.update(source_index=source, source_count=count,
                           reference_path=sample["reference_paths"][source] if references is not None else "")
            predictions.extend(rows)
            if suite is not None:
                for row in suite.evaluate(prediction, references, mixture, sample["sample_rate"], task,
                                          reference_channel=dataset["reference_channel"]):
                    metrics.append({"uid": sample["uid"], **row})
                    if row["status"] == "failed":
                        with (run / "run.log").open("a", encoding="utf-8") as log:
                            log.write(f"metric_failed dataset={dataset['name']} uid={sample['uid']} source={row['source_index']} metric={row['metric']} reason={row['reason']}\n")
            print(f"stage={'evaluate' if suite else 'index'} dataset={dataset['name']} mixture={position}/{len(samples)} uid={sample['uid']}", flush=True)
        predictions.sort(key=lambda row: (row["uid"], int(row["source_index"])))
        metrics.sort(key=lambda row: (row["uid"], row["source_index"], row["metric"]))
        write_csv(run / dataset["name"] / "predictions.csv", predictions, PREDICTION_FIELDS)
        write_csv(run / dataset["name"] / "metrics.csv", metrics, METRIC_FIELDS)
        summaries.extend(summarize_metrics(dataset["name"], samples, metrics))
    write_summary(run, summaries)


def _coordinate(entry, model_class, task, config_path, overrides, replacements, job):
    """独占创建 run 后派发全长样本，全部 worker 退出后汇总结果。"""
    experiment = entry.parent.parent
    config, train, information = load_inference_config(experiment, config_path, task, overrides, replacements)
    datasets = [(dataset, build_samples(dataset, task)) for dataset in config["datasets"]]
    if task == "separation" and config["mode"] != "evaluate" and any(sample["source_count"] is None for _, samples in datasets for sample in samples):
        parameter = inspect.signature(model_class.forward).parameters.get("source_count") if model_class else None
        if parameter is not None and parameter.default is inspect.Parameter.empty:
            raise ValueError("盲分离模型要求 source_count，请在无参考测试集显式提供")
    previous = _prepare_evaluation(config, datasets)
    checkpoint = _checkpoint(experiment, config)
    devices = _devices(config)
    run = experiment / "inference" / f"{checkpoint.stem}_{datetime.now():%Y-%m-%d-%Hh%Mm%Ss}"
    run.parent.mkdir(parents=True, exist_ok=True)
    run.mkdir(exist_ok=False)
    result = {"status": "running", "run_dir": str(run), "error": None}
    _emit(job, result)
    write_yaml(run / "config.yaml", config)
    info = {"status": "running", "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "experiment_dir": str(experiment), "checkpoint": str(checkpoint), "task": task,
            "model_class": information.get("model_class"), "mode": config["mode"],
            "execution_device": {**job.get("execution_device", {}), "device": devices[0]["device"],
                                 "device_tokens": [item["token"] for item in devices if item["token"]]},
            "metric_metadata": [], "datasets": {dataset["name"]: {"mixtures": len(samples), "target_queries": sum(item["source_count"] for item in samples) if all(item["source_count"] is not None for item in samples) else None} for dataset, samples in datasets}}
    write_json(run / "run_info.json", info)
    (run / "run.log").write_text(f"started_at={info['started_at']} task={task} mode={config['mode']} checkpoint={checkpoint}\nmodel={info['model_class']}\nexp_info:\n{config['exp_info']}\n计数单位：推理每个 worker batch=1 mixture，指标先平均各源再平均 mixture。\n", encoding="utf-8")
    processes, known = [], {}
    try:
        torch.set_num_threads(config["runtime"]["cpu_threads"])
        _seed_runtime(config["runtime"], config["runtime"]["seed"])
        suite = None
        if config["mode"] != "infer":
            from utils.metrics.evaluation_metrics import MetricSuite

            suite = MetricSuite(config["metrics"], config["resources"]["root"], device=config["runtime"]["metric_device"])
            info["metric_metadata"] = [suite.metadata()]
        for dataset, _ in datasets:
            (run / dataset["name"] / "enhanced").mkdir(parents=True)
        if config["mode"] == "evaluate":
            _emit(job, {**result, "stage": "evaluate"})
            _finalize_predictions(run, config, task, datasets, [], previous, suite)
            info["datasets"] = {dataset["name"]: {"mixtures": len(samples), "target_queries": sum(sample["source_count"] for sample in samples)} for dataset, samples in datasets}
            result["status"] = "completed"
            info.update(result, finished_at=datetime.now().astimezone().isoformat(timespec="seconds"))
            write_json(run / "run_info.json", info)
            (run / "run.log").touch(exist_ok=True)
            _emit(job, result)
            return result
        _emit(job, {**result, "stage": "infer"})
        with tempfile.TemporaryDirectory(prefix="core_dse_workers_") as temporary, (run / "run.log").open("a", encoding="utf-8") as log:
            folder = Path(temporary)
            for rank, device in enumerate(devices):
                spec = {"run_dir": str(run), "rank": rank, "device": device["device"], "config": config,
                        "train": train, "checkpoint": str(checkpoint), "predictions": previous,
                        "datasets": [(dataset, samples[rank::len(devices)]) for dataset, samples in datasets],
                        "ready_file": str(folder / f"ready_{rank}.json"), "start_file": str(folder / "start.json"),
                        "result_file": str(folder / f"result_{rank}.json")}
                path = folder / f"worker_{rank}.json"
                write_json(path, spec)
                environment = os.environ.copy()
                environment.update(CUDA_VISIBLE_DEVICES=device["token"], CORE_DSE_INFERENCE_PARTITION=str(path),
                                   PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
                environment.pop("CORE_DSE_INFERENCE_JOB", None)
                child = subprocess.Popen([sys.executable, "-B", str(entry)], cwd=entry.parent,
                                         env=environment, stdout=log, stderr=subprocess.STDOUT, close_fds=True)
                identity = process_identity(psutil.Process(child.pid))
                processes.append((child, identity, spec))
                known[(identity["pid"], identity["create_time"])] = identity
            try:
                while not all(Path(spec["ready_file"]).is_file() for _, _, spec in processes):
                    for child, identity, spec in processes:
                        collect_processes(identity, known)
                        if child.poll() is not None:
                            outcome = read_json(spec["result_file"]) if Path(spec["result_file"]).is_file() else {}
                            raise RuntimeError(outcome.get("error") or f"worker 预检失败，退出码={child.returncode}")
                    time.sleep(0.05)
                write_json(folder / "start.json", {"start": True})
                while True:
                    for child, identity, spec in processes:
                        collect_processes(identity, known)
                        if child.poll() not in (None, 0):
                            outcome = read_json(spec["result_file"]) if Path(spec["result_file"]).is_file() else {}
                            raise RuntimeError(outcome.get("error") or f"推理 worker 退出码={child.returncode}")
                    if all(child.poll() is not None for child, _, _ in processes):
                        break
                    time.sleep(0.1)
                outcomes = [read_json(spec["result_file"]) for _, _, spec in processes]
                if any(item["status"] != "completed" for item in outcomes):
                    raise RuntimeError("推理 worker 没有完整完成")
            except BaseException:
                for _, identity, _ in processes:
                    collect_processes(identity, known)
                terminate_processes(list(known.values()))
                raise
        _emit(job, {**result, "stage": "evaluate" if suite else "index"})
        _finalize_predictions(run, config, task, datasets, outcomes, previous, suite)
        info["datasets"] = {dataset["name"]: {"mixtures": len(samples), "target_queries": sum(sample["source_count"] for sample in samples)} for dataset, samples in datasets}
        result["status"] = "completed"
    except BaseException as error:
        terminate_processes(list(known.values()))
        result.update(status="cancelled" if isinstance(error, KeyboardInterrupt) else "failed", error=f"{type(error).__name__}: {error}")
        with (run / "run.log").open("a", encoding="utf-8") as log:
            traceback.print_exc(file=log)
        if isinstance(error, KeyboardInterrupt):
            info.update(result, finished_at=datetime.now().astimezone().isoformat(timespec="seconds"))
            write_json(run / "run_info.json", info)
            _emit(job, result)
            raise
    info.update(result, finished_at=datetime.now().astimezone().isoformat(timespec="seconds"))
    write_json(run / "run_info.json", info)
    _emit(job, result)
    return result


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
