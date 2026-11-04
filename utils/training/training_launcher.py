"""从简短入口启动 CPU、单卡或 DDP 训练，并统一处理子进程退出。"""

import os
import socket
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from utils.training.random_seed import seed_everything
from utils.training.training_config import load_training_config


def _free_port():
    """为本机多进程训练选择空闲通信端口。"""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def _run_worker(rank, config, bindings, entry_path, world_size, use_cuda, port):
    """初始化单个进程并在异常或完成后释放分布式资源。"""
    from utils.training.training_engine import TrainingEngine

    runtime = config["runtime"]
    torch.set_num_threads(runtime["cpu_threads"])
    seed_everything(runtime["seed"], runtime["deterministic"])
    if use_cuda:
        device = torch.device("cuda", runtime["gpu_ids"][rank])
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    try:
        if world_size > 1:
            os.environ["MASTER_ADDR"] = "127.0.0.1"
            os.environ["MASTER_PORT"] = str(port)
            backend = "nccl" if use_cuda and dist.is_nccl_available() else "gloo"
            if use_cuda and backend == "gloo":
                raise RuntimeError("当前环境不支持 CUDA/NCCL 多卡，请使用单卡或 CPU/Gloo 验收")
            dist.init_process_group(backend, rank=rank, world_size=world_size, timeout=timedelta(minutes=5))
        engine = TrainingEngine(config, *bindings, entry_path=entry_path, rank=rank,
                                world_size=world_size, device=device)
        engine.fit()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def launch_training(config_path, model_class, dataset_class, loss_class, task_class, entry_path, expected_task):
    """校验入口绑定及资源后启动一次独立模型训练。"""
    if model_class is None:
        raise ValueError("此入口尚未绑定实际模型，请先直接导入 Model 并调整对应配置")
    config = load_training_config(config_path, model_class, dataset_class, loss_class, expected_task)
    runtime = config["runtime"]
    use_cuda = runtime["device"] == "cuda" or (runtime["device"] == "auto" and torch.cuda.is_available())
    gpu_ids = runtime["gpu_ids"]
    if use_cuda and (not gpu_ids or len(set(gpu_ids)) != len(gpu_ids) or
                     any(not isinstance(item, int) or item < 0 or item >= torch.cuda.device_count() for item in gpu_ids)):
        raise ValueError(f"runtime.gpu_ids 无效，可用 GPU 数为 {torch.cuda.device_count()}")
    world_size = len(gpu_ids) if use_cuda else runtime["cpu_processes"]
    trainer = config["trainer"]
    if trainer["global_batch_size"] % (world_size * trainer["micro_batch_size"]):
        raise ValueError("全局 batch 必须能被进程数与每卡微批量的乘积整除")
    bindings = (model_class, dataset_class, loss_class, task_class)
    os.environ["PYTHONHASHSEED"] = str(runtime["seed"])
    if world_size > 1:
        mp.spawn(_run_worker, args=(config, bindings, str(Path(entry_path).resolve()),
                                   world_size, use_cuda, _free_port()), nprocs=world_size, join=True)
    else:
        _run_worker(0, config, bindings, str(Path(entry_path).resolve()), 1, use_cuda, None)
