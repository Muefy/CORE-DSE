"""启动入口提供的训练进程，并管理 CPU、CUDA 设备、随机流及 DDP 生命周期。"""

import os
import socket
from contextlib import contextmanager
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from utils.training.random_seed import seed_everything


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


def launch_training(worker, config):
    """校验设备与global batch size 后，启动入口中显式定义的训练组装流程。"""
    if not callable(worker):
        raise TypeError("worker 必须是模块顶层定义的可调用训练函数")
    runtime = config["runtime"]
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
    if world_size > 1:
        return mp.spawn(worker, args=(config, world_size, _free_port()), nprocs=world_size, join=True)
    return worker(0, config, 1, None)
