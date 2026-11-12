"""组装待接入真实模型的单路增强的训练组件，支持单文件 YAML 配置及公共启动计时。"""

import sys
from pathlib import Path

# 项目入口位于 scripts/training，冻结入口位于实验的 codes 目录。
_ENTRY_PATH = Path(__file__).resolve()
CODE_ROOT = _ENTRY_PATH.parent if _ENTRY_PATH.parent.name == "codes" else _ENTRY_PATH.parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

Model = None  # 接入时直接导入真实模型，并填写配置中的 network_config。
from utils.data.dataloader_enhancement import EnhancementDataset as Dataset
from utils.losses.loss_hybrid import HybridLoss as Loss
from utils.tasks.task_enhancement import EnhancementTask as Task
from utils.data.batch_adapter import collate_batch
from utils.data.data_sampler import GlobalBatchSampler, ValidationBatchSampler
from utils.evaluation.validation_metrics import SpeechMetrics
from utils.training.checkpoint_manager import load_model_weights
from utils.training.optimizer_scheduler import OptimizerScheduler, create_optimizer
from utils.training.random_seed import seed_worker
from utils.training.training_config import configuration_path, load_training_config
from utils.training.training_engine import TrainingEngine
from utils.training.training_launcher import launch_training, training_process
from utils.training.startup_logger import startup_span

args = {
    "config_path": configuration_path(__file__, "configs/training/cfg_train_enhancement.yaml"),  # 本次实验的完整配置路径。
}


def run(rank, config, world_size, port):
    """在当前训练进程内组装数据、模型、优化器与引擎并执行训练。"""
    with training_process(rank, config, world_size, port) as device:
        runtime, trainer = config["runtime"], config["trainer"]

        # 完整数据表由 Dataset 读取，按 global batch 抽样并切分到各进程。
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
        train_generator = torch.Generator().manual_seed(runtime["seed"] + 10000 + rank)
        valid_generator = torch.Generator().manual_seed(runtime["seed"] + 20000 + rank)
        loader_options = {
            "num_workers": runtime["num_workers"], "collate_fn": collate_batch,
            "worker_init_fn": seed_worker, "pin_memory": device.type == "cuda",
            "persistent_workers": False,
        }
        train_loader = DataLoader(
            train_dataset, batch_sampler=train_sampler,
            generator=train_generator, **loader_options,
        )
        valid_loader = DataLoader(
            valid_dataset, batch_sampler=valid_sampler,
            generator=valid_generator, **loader_options,
        )

        # 设备与随机流已初始化，模型和任务在本进程内创建。
        with startup_span("模型初始化", rank):
            model = Model(**config["network_config"]).to(device)
            if runtime["init_checkpoint"]:
                model.load_state_dict(load_model_weights(runtime["init_checkpoint"]), strict=True)
        loss = Loss(**config["loss"]).to(device)
        task = Task(model, loss).to(device)
        with startup_span("DDP包装", rank):
            wrapped_task = DistributedDataParallel(
                task, device_ids=[device.index] if device.type == "cuda" else None,
            ) if world_size > 1 else task
        optimizer = create_optimizer(model.parameters(), config["optimizer"])
        scheduler = OptimizerScheduler(
            optimizer, config["scheduler"], trainer["epochs"] * train_sampler.updates_per_epoch,
        )
        metrics = SpeechMetrics(sample_rate=config["validation_dataset"]["sample_rate"])

        # 引擎接收已组装的对象，统一执行循环、续训、保存及日志记录。
        engine = TrainingEngine(
            config, task=task, wrapped_task=wrapped_task,
            train_loader=train_loader, valid_loader=valid_loader,
            optimizer=optimizer, scheduler=scheduler, metrics=metrics,
            entry_path=__file__, rank=rank, world_size=world_size, device=device,
        )
        engine.fit()


def main(config_path=None, overrides=None, replace_sections=None):
    """加载所选配置及外部覆盖，返回本次单进程或分布式启动结果。"""
    if Model is None:
        raise ValueError("此入口尚未绑定实际模型，请先直接导入 Model 并填写 network_config")
    config = load_training_config(
        args["config_path"] if config_path is None else config_path, Model, Dataset, Loss, "enhancement",
        overrides=overrides, replace_sections=replace_sections,
    )
    return launch_training(run, config)


if __name__ == "__main__":
    main()
