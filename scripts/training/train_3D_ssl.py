"""使用 IPDNet2 训练三维声源定位模型。"""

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

from utils.data.dataloader_localization import LocalizationDataset as Dataset
from utils.losses.loss_localization import DPIPDLoss as Loss
from utils.data.data_sampler import GlobalBatchSampler, ValidationBatchSampler
from utils.training.localization_training_engine import LocalizationTrainingEngine as TrainingEngine, build_scheduler
from utils.training.localization_workflow import launch_localization_training, load_localization_config
from utils.training.optimizer_scheduler import create_optimizer
from utils.training.random_seed import seed_worker
from utils.training.training_config import configuration_path
from utils.training.training_launcher import training_process
from utils.training.startup_logger import startup_span

from models.ssl.IPDNet2 import IPDNet2 as Model

args = {
    "config_path": configuration_path(__file__, "configs/training/cfg_train_3D_ssl.yaml"),  # 本次实验的完整配置路径。
}


def run(rank, config, world_size, port, directory, mics, records):
    """在当前训练进程内组装数据、模型、优化器与引擎并执行训练。"""
    with training_process(rank, config, world_size, port) as device:
        runtime, trainer = config["runtime"], config["trainer"]
        network = config["network_config"]
        if trainer["precision"] == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("当前卡不支持 BF16，请改为 fp32")

        # 各进程复用主进程核验的几何记录，按 global batch 抽样并切分。
        train_options, valid_options = config["train_dataset"], config["validation_dataset"]
        train_dataset = Dataset(
            data_root=config["data_root"], records=records[train_options["split"]],
            network_config=network, **train_options,
        )
        valid_dataset = Dataset(
            data_root=config["data_root"], records=records[valid_options["split"]],
            network_config=network, **valid_options,
        )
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
            "num_workers": runtime["num_workers"],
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

        # 各进程独立构造定位模板，仅对模型做 DDP 包装。
        with startup_span("模型初始化", rank):
            model = Model(**network).to(device)
        loss = Loss(
            mics, n_fft=network["n_fft"], sample_rate=network["sample_rate"],
            max_sources=network["max_sources"], **config["loss"],
        ).to(device)
        with startup_span("DDP包装", rank):
            wrapped_model = DistributedDataParallel(
                model, device_ids=[device.index],
            ) if world_size > 1 else model
        optimizer = create_optimizer(model.parameters(), config["optimizer"])
        scheduler = build_scheduler(
            optimizer, config["scheduler"], trainer["epochs"] * train_sampler.updates_per_epoch,
        )

        # 引擎接收已组装的对象，统一执行循环、续训、保存及日志记录。
        engine = TrainingEngine(
            config, model=model, wrapped_model=wrapped_model, loss=loss,
            train_loader=train_loader, valid_loader=valid_loader,
            optimizer=optimizer, scheduler=scheduler, directory=directory,
            rank=rank, world_size=world_size, device=device,
        )
        engine.fit()


def main(config_path=None, overrides=None, replace_sections=None):
    """加载所选配置及外部覆盖，返回本次单进程或分布式启动结果。"""
    config = load_localization_config(
        args["config_path"] if config_path is None else config_path,
        overrides=overrides, replace_sections=replace_sections,
    )
    return launch_localization_training(run, config, entry_path=__file__)


if __name__ == "__main__":
    main()
