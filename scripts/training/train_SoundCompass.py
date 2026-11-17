"""组装 SoundCompass 三维双头提取训练，使用 CUDA BF16 和独立 YAML。"""

import sys
from pathlib import Path

# 新实验从项目启动，冻结实验从其 codes 目录启动。
_ENTRY_PATH = Path(__file__).resolve()
CODE_ROOT = _ENTRY_PATH.parent if _ENTRY_PATH.parent.name == "codes" else _ENTRY_PATH.parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from models.dse.SoundCompass import SoundCompass as Model
from utils.data.data_sampler import GlobalBatchSampler, ValidationBatchSampler
from utils.data.dataloader_soundcompass import (
    SoundCompassDataset as Dataset,
    bind_soundcompass_manifests,
    collate_soundcompass_batch,
)
from utils.evaluation.validation_metrics import SpeechMetrics
from utils.losses.loss_snr_si_snr import SNRSISNRLoss as Loss
from utils.tasks.task_soundcompass import SoundCompassTask as Task
from utils.training.checkpoint_manager import load_model_weights
from utils.training.optimizer_scheduler import OptimizerScheduler, create_optimizer
from utils.training.random_seed import seed_worker
from utils.training.startup_logger import startup_span
from utils.training.training_config import configuration_path, load_training_config
from utils.training.training_engine import TrainingEngine
from utils.training.training_launcher import launch_training, training_process

args = {
    "config_path": configuration_path(__file__, "configs/training/cfg_train_soundcompass.yaml"),  # 本次实验的完整配置路径。
}


def run(rank, config, world_size, port):
    """在单个训练进程中组装双头任务并运行公共训练循环。"""
    with training_process(rank, config, world_size, port) as device:
        runtime, trainer = config["runtime"], config["trainer"]
        train_dataset = Dataset(**config["train_dataset"])
        valid_dataset = Dataset(**config["validation_dataset"])
        train_sampler = GlobalBatchSampler(
            train_dataset, trainer["global_batch_size"], trainer["micro_batch_size"],
            rank=rank, world_size=world_size,
            samples_per_epoch=trainer["samples_per_epoch"], seed=runtime["seed"],
        )
        valid_sampler = ValidationBatchSampler(
            valid_dataset, trainer["validation_batch_size"], rank, world_size,
        )
        loader_options = {
            "num_workers": runtime["num_workers"], "collate_fn": collate_soundcompass_batch,
            "worker_init_fn": seed_worker, "pin_memory": True, "persistent_workers": False,
        }
        train_loader = DataLoader(
            train_dataset, batch_sampler=train_sampler, **loader_options,
            generator=torch.Generator().manual_seed(runtime["seed"] + 10000 + rank),
        )
        valid_loader = DataLoader(
            valid_dataset, batch_sampler=valid_sampler, **loader_options,
            generator=torch.Generator().manual_seed(runtime["seed"] + 20000 + rank),
        )

        # 训练任务负责 BF16 前向以及三项 FP32 波形损失。
        with startup_span("模型初始化", rank):
            model = Model(**config["network_config"]).to(device)
            if runtime["init_checkpoint"]:
                model.load_state_dict(load_model_weights(runtime["init_checkpoint"]), strict=True)
            task = Task(model, Loss(**config["loss"]).to(device), device=device).to(device)
        with startup_span("DDP包装", rank):
            wrapped_task = DistributedDataParallel(
                task, device_ids=[device.index],
            ) if world_size > 1 else task
        optimizer = create_optimizer(model.parameters(), config["optimizer"])
        scheduler = OptimizerScheduler(
            optimizer, config["scheduler"], trainer["epochs"] * train_sampler.updates_per_epoch,
        )
        metrics = SpeechMetrics(sample_rate=config["validation_dataset"]["sample_rate"])

        engine = TrainingEngine(
            config, task=task, wrapped_task=wrapped_task,
            train_loader=train_loader, valid_loader=valid_loader,
            optimizer=optimizer, scheduler=scheduler, metrics=metrics,
            entry_path=__file__, rank=rank, world_size=world_size, device=device,
        )
        engine.fit()


def main(config_path=None, overrides=None, replace_sections=None):
    """加载实验参数，绑定参考清单身份并启动冻结训练。"""
    config = load_training_config(
        args["config_path"] if config_path is None else config_path, Model, Dataset, Loss, "extraction_3d",
        overrides=overrides, replace_sections=replace_sections,
    )
    bind_soundcompass_manifests(config)
    return launch_training(run, config)


if __name__ == "__main__":
    main()
