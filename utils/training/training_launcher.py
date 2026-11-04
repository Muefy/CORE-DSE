"""启动训练进程并管理设备、DDP及退出清理，随后可在独立进程中自动推理评估。"""

import json
import os
import signal
import socket
import tempfile
import threading
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

import psutil
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from utils.training.random_seed import seed_everything
from utils.training.automatic_evaluation import (
    MANAGED_ENV, automatic_evaluation_enabled, load_completed_training,
    process_identity_alive, run_automatic_evaluation, stop_owned_processes, validate_completed_resume,
)


def _free_port():
    """为本机多进程训练选择空闲通信端口。"""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


@contextmanager
def training_process(rank, config, world_size, port):
    """先配置当前进程的设备与随机流，在训练结束或异常时释放 DDP 资源。"""
    runtime = config["runtime"]
    torch.set_num_threads(runtime["cpu_threads"])
    use_cuda = runtime["device"] == "cuda" or (
        runtime["device"] == "auto" and torch.cuda.is_available()
    )
    if use_cuda:
        device = torch.device("cuda", runtime["gpu_ids"][rank])
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    seed_everything(runtime["seed"], runtime["deterministic"])
    try:
        if world_size > 1:
            os.environ["MASTER_ADDR"] = "127.0.0.1"
            os.environ["MASTER_PORT"] = str(port)
            backend = "nccl" if use_cuda and dist.is_nccl_available() else "gloo"
            if use_cuda and backend == "gloo":
                raise RuntimeError("当前环境不支持 CUDA/NCCL 多卡，请使用单卡或 CPU/Gloo 验收")
            dist.init_process_group(backend, rank=rank, world_size=world_size, timeout=timedelta(minutes=5))
        yield device
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _spawn_training(worker, config, world_size):
    """监督实际训练子进程，取消时清理已确认身份的整个训练树。"""
    context = mp.spawn(worker, args=(config, world_size, _free_port() if world_size > 1 else None),
                       nprocs=world_size, join=False)
    known = {}
    try:
        while True:
            for child in context.processes:
                try:
                    process = psutil.Process(child.pid)
                    for item in [process, *process.children(recursive=True)]:
                        identity = {"pid": item.pid, "create_time": item.create_time()}
                        known[(identity["pid"], identity["create_time"])] = identity
                except psutil.NoSuchProcess:
                    continue
            if context.join(timeout=0.2):
                break
    except BaseException:
        state = {"processes": list(known.values())}
        stop_owned_processes(state)
        for child in context.processes:
            child.join(timeout=3)
        raise
    remaining = [identity for identity in known.values() if process_identity_alive(identity)]
    if remaining:
        state = {"processes": remaining}
        stop_owned_processes(state)
        if state["processes"]:
            raise RuntimeError("训练子进程尚未退出，不能启动自动推理评估")


def _launch_training(worker, config):
    """校验训练资源，终轮完成后按独立状态运行可选的自动评估。"""
    if not callable(worker):
        raise TypeError("worker 必须是模块顶层定义的可调用训练函数")
    runtime = config["runtime"]
    enabled = automatic_evaluation_enabled(config)
    managed = os.environ.get(MANAGED_ENV) == "1"
    automatic = enabled and not managed
    # 已完成训练的重启只进入后处理，不再次创建模型、数据集或训练日志。
    if not managed and runtime.get("resume_path"):
        completed = load_completed_training(runtime["resume_path"], config["trainer"]["epochs"])
        if completed is not None:
            validate_completed_resume(
                completed, config, Path(worker.__globals__["__file__"]).resolve().parent,
                worker.__globals__.get("Model"), worker.__globals__.get("Loss"),
            )
            return {"training_status": "completed", "experiment_dir": completed["experiment_dir"],
                    "automatic_evaluation": run_automatic_evaluation(completed["experiment_dir"], enabled=enabled)}
    use_cuda = runtime["device"] == "cuda" or (runtime["device"] == "auto" and torch.cuda.is_available())
    gpu_ids = runtime["gpu_ids"]
    if use_cuda and (not gpu_ids or len(set(gpu_ids)) != len(gpu_ids) or
                     any(not isinstance(item, int) or item < 0 or item >= torch.cuda.device_count() for item in gpu_ids)):
        raise ValueError(f"runtime.gpu_ids 无效，可用 GPU 数为 {torch.cuda.device_count()}")
    world_size = len(gpu_ids) if use_cuda else runtime["cpu_processes"]
    trainer = config["trainer"]
    if trainer["global_batch_size"] % (world_size * trainer["micro_batch_size"]):
        raise ValueError("global batch size 必须能被进程数与per-rank micro-batch size的乘积整除")
    os.environ["PYTHONHASHSEED"] = str(runtime["seed"])
    if automatic:
        with tempfile.TemporaryDirectory(prefix="core_training_") as temporary:
            event_path = Path(temporary) / "experiment.json"
            old_event = os.environ.get("CORE_DSE_QUEUE_EVENT_FILE")
            os.environ["CORE_DSE_QUEUE_EVENT_FILE"] = str(event_path)
            try:
                _spawn_training(worker, config, world_size)
                if not event_path.is_file():
                    raise RuntimeError("训练结束但没有报告实验目录，不能自动推理评估")
                directory = json.loads(event_path.read_text(encoding="utf-8"))["experiment_dir"]
                if load_completed_training(directory, trainer["epochs"]) is None:
                    raise RuntimeError("训练未提交目标 epoch 的完整断点")
            finally:
                if old_event is None:
                    os.environ.pop("CORE_DSE_QUEUE_EVENT_FILE", None)
                else:
                    os.environ["CORE_DSE_QUEUE_EVENT_FILE"] = old_event
        evaluation = run_automatic_evaluation(directory, enabled=enabled)
        if evaluation.get("status") == "eval_failed":
            print(f"训练已完成，自动推理评估失败：{evaluation.get('error')}", flush=True)
        return {"training_status": "completed", "experiment_dir": directory, "automatic_evaluation": evaluation}
    if world_size > 1:
        return _spawn_training(worker, config, world_size)
    return worker(0, config, 1, None)


def launch_training(worker, config):
    """将主监督进程的终止请求转换为可清理训练或评估树的中断。"""
    manage_signal = threading.current_thread() is threading.main_thread() and os.environ.get(MANAGED_ENV) != "1"
    previous = signal.getsignal(signal.SIGTERM) if manage_signal else None
    if manage_signal:
        def interrupted(signum, frame):
            """收到终止信号后沿正常异常路径清理本次子进程。"""
            raise KeyboardInterrupt("训练调度收到终止信号")
        signal.signal(signal.SIGTERM, interrupted)
    try:
        return _launch_training(worker, config)
    finally:
        if manage_signal:
            signal.signal(signal.SIGTERM, previous)
