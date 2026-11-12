"""准备任务共享索引，记录设备与 DDP 启动耗时，并管理训练退出和后续自动评估。"""

import os
import signal
import socket
import sys
import threading
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

import psutil
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from utils.training.random_seed import seed_everything
from utils.data.metadata_cache import prepared_training_metadata
from utils.training.startup_logger import startup_phase, startup_rank, startup_session, startup_span
from utils.training.validation_progress import run_with_validation_progress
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
    with startup_rank(rank):
        with startup_span("设备与随机流初始化", rank):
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
                with startup_span("多卡通信初始化", rank):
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
    slots = mp.get_context("spawn").Array("d", 4 * world_size) if world_size > 1 else None
    context = mp.spawn(run_with_validation_progress,
                       args=(worker, config, world_size, _free_port() if world_size > 1 else None, slots),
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
    """校验资源，协调冻结启动，并在冻结目录执行训练或完整进度修复。"""
    if not callable(worker):
        raise TypeError("worker 必须是模块顶层训练函数")
    runtime, trainer = config["runtime"], config["trainer"]
    use_cuda = runtime["device"] == "cuda" or (runtime["device"] == "auto" and torch.cuda.is_available())
    if runtime["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("配置要求 CUDA，但当前 CUDA 不可用")
    gpu_ids = runtime["gpu_ids"]
    if use_cuda and (not gpu_ids or len(set(gpu_ids)) != len(gpu_ids) or
                     any(type(item) is not int or item < 0 or item >= torch.cuda.device_count() for item in gpu_ids)):
        raise ValueError(f"runtime.gpu_ids 无效，可用 GPU 数为 {torch.cuda.device_count()}")
    world_size = len(gpu_ids) if use_cuda else runtime["cpu_processes"]
    if trainer["global_batch_size"] % (world_size * trainer["micro_batch_size"]):
        raise ValueError("global batch size 必须能被进程数与每卡微批量的乘积整除")
    if config.get("workflow_kind") in {"jnf_probe", "spatial_probe"}:
        from utils.training.probe_workflow import launch_probe_workflow
        return launch_probe_workflow(worker, config)
    completed = load_completed_training(runtime["resume_path"], trainer["epochs"]) if runtime["resume_path"] else None
    if completed is None:
        model_class = worker.__globals__["Model"]
        required_device = getattr(model_class, "required_device", None)
        if required_device is not None and required_device != ("cuda" if use_cuda else "cpu"):
            raise ValueError(f"{model_class.__name__} 官方后端要求 {required_device} 设备")
        dependency_check = getattr(sys.modules[model_class.__module__], "validate_official_dependencies", None)
        if dependency_check is not None:
            dependency_check()
    if not os.environ.get("CORE_DSE_PREPARED_EXPERIMENT"):
        from utils.training.frozen_training import run_frozen_training
        return run_frozen_training(worker, config)
    from utils.training.experiment_snapshot import validate_resume_code
    from utils.training.automatic_evaluation import reconcile_completed_training
    entry = Path(worker.__globals__["__file__"]).resolve()
    directory = Path(os.environ["CORE_DSE_PREPARED_EXPERIMENT"]).resolve()
    if entry.parent != directory / "codes":
        raise ValueError("实际训练入口不属于预建实验快照")
    validate_resume_code(directory, entry.parent)
    if runtime["resume_path"]:
        completed = load_completed_training(runtime["resume_path"], trainer["epochs"])
        if completed is not None:
            validate_completed_resume(
                completed, config, entry.parent, worker.__globals__["Model"], worker.__globals__["Loss"],
                worker.__globals__["Dataset"], worker.__globals__["Task"], entry.name,
            )
            reconcile_completed_training(directory)
            from utils.training.experiment_snapshot import report_queue_experiment
            report_queue_experiment(directory)
            return {"training_status": "completed", "experiment_dir": str(directory)}
    with startup_session(directory), startup_phase("training"):
        with prepared_training_metadata(config, directory):
            if world_size > 1:
                _spawn_training(worker, config, world_size)
            else:
                worker(0, config, 1, None)
    return {"training_status": "completed", "experiment_dir": str(directory)}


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
