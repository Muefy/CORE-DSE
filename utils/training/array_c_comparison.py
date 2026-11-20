"""校验四麦 Array C 数据来源，并组装两个 SpatialNet 对照模型的共享训练流程。"""

import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from data.scene.array_presets import ARRAY_GEOMETRIES_MM
from utils.data.batch_adapter import collate_batch
from utils.data.data_contract import parse_dataset_row
from utils.data.data_sampler import GlobalBatchSampler, ValidationBatchSampler
from utils.data.dataloader_extraction import ExtractionDataset as Dataset
from utils.evaluation.validation_metrics import SpeechMetrics
from utils.losses.loss_hybrid import HybridLoss as Loss
from utils.tasks.task_extraction import ExtractionTask as Task
from utils.training.checkpoint_manager import load_model_weights
from utils.training.optimizer_scheduler import OptimizerScheduler, create_optimizer
from utils.training.random_seed import seed_worker
from utils.training.startup_logger import startup_span
from utils.training.training_config import load_training_config
from utils.training.training_engine import TrainingEngine
from utils.training.training_launcher import launch_training, training_process


def _matches_array_c(positions):
    """判断米制坐标和麦克风通道顺序是否与 Array C 一致。"""
    expected = np.asarray(ARRAY_GEOMETRIES_MM["C"], dtype=float) / 1000.0
    try:
        actual = np.asarray(positions, dtype=float)
    except (TypeError, ValueError):
        return False
    return actual.shape == expected.shape and np.allclose(actual, expected, rtol=0.0, atol=1e-8)


def validate_array_c_split(csv_path, split, sample_rate=16000):
    """核对合成记录中的阵列和角度约定，并检查首条混合音频的头信息。"""
    csv_path = Path(csv_path).expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"缺少 {split} 数据索引：{csv_path}，请配置 Hard_3D_ArrayC 的数据路径")
    if csv_path.parent.name != split:
        raise ValueError(f"{split} 索引须位于数据集的 {split} 划分内：{csv_path}")
    info_path = csv_path.parent.parent / "generation_info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"缺少用于核对 Array C 来源的合成记录：{info_path}")
    info = json.loads(info_path.read_text(encoding="utf-8-sig"))
    if info.get("status") != "completed" or info.get("dimension") != "3D":
        raise ValueError(f"数据未完成三维场景合成：{info_path}")
    synthesis = info.get("args", {})
    if synthesis.get("name", "Hard") != "Hard":
        raise ValueError(f"Array C 对照实验需要 Hard 场景：{info_path}")
    split_args = synthesis.get("split_overrides", {}).get(split, {})
    sound_speed = split_args.get("sound_speed", synthesis.get("sound_speed", 343.0))
    if sound_speed != 343.0:
        raise ValueError(f"{split} 合成声速须与 343 m/s 相位模板一致：{info_path}")
    angles = info.get("angle_convention", {})
    if (angles.get("azimuth_deg") != "[0,360), +Y=0, +X=90"
            or angles.get("elevation_deg") != "[-90,90], +Z positive"):
        raise ValueError(f"合成记录的来向角约定与项目不符：{info_path}")
    array = info.get("arrays", {}).get(split, {})
    if array.get("array_id") != "C" or not _matches_array_c(array.get("microphone_positions_m")):
        raise ValueError(f"{split} 的阵列几何或通道顺序与 Array C 不符：{info_path}")

    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        row = next(csv.DictReader(stream), None)
    if row is None:
        raise ValueError(f"数据索引没有样本：{csv_path}")
    sample = parse_dataset_row(row, csv_path, "extraction_3d", require_targets=False)
    mixture = sf.info(str(sample["mixture_path"]))
    if mixture.channels != 4 or mixture.samplerate != sample_rate:
        raise ValueError(f"{split} 首条混合音频应为四通道、{sample_rate} Hz：{sample['mixture_path']}")


def launch_array_c(worker, model_class, config_path, overrides=None, replace_sections=None):
    """加载实际模型的配置，并在冻结实验前核对数据与参考通道。"""
    config = load_training_config(
        config_path, model_class, Dataset, Loss, "extraction_3d",
        overrides=overrides, replace_sections=replace_sections,
    )
    model_config = config["network_config"]
    if model_config["n_channels"] != 4:
        raise ValueError("Array C 对照实验要求四通道输入")
    if config.get("target_type") != "early_reb":
        raise ValueError("Array C 对照实验要求使用 early_reb 目标")
    if "mic_positions_m" in model_config and model_config["mic_positions_m"] is not None:
        if not _matches_array_c(model_config["mic_positions_m"]):
            raise ValueError("模型的麦克风坐标或通道顺序与 Array C 不符")
    train_options = config["train_dataset"]
    dataset_root = Path(train_options["csv_path"]).parent.parent
    if Path(config["validation_dataset"]["csv_path"]).parent.parent != dataset_root:
        raise ValueError("训练和验证索引须来自同一 Hard_3D_ArrayC 数据集")
    sample_rate = train_options.get("sample_rate", 16000)
    if model_config.get("sample_rate", sample_rate) != sample_rate:
        raise ValueError("模型与数据的采样率必须一致")
    for split, section in (("train", "train_dataset"), ("valid", "validation_dataset")):
        options = config[section]
        if options.get("dimension", 2) != 3 or options.get("target_channel", 0) != 0:
            raise ValueError("Array C 对照实验要求三维来向及 Mic_0 监督")
        validate_array_c_split(options["csv_path"], split, sample_rate)
    if config["runtime"]["auto_evaluate"]:
        test_csv = dataset_root / "test" / "test.csv"
        validate_array_c_split(test_csv, "test", sample_rate)
    return launch_training(worker, config)


def run_array_c(rank, config, world_size, port, model_class, entry_path):
    """用共享数据、损失和训练引擎训练指定的四麦 SpatialNet 模型。"""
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
        train_generator = torch.Generator().manual_seed(runtime["seed"] + 10000 + rank)
        valid_generator = torch.Generator().manual_seed(runtime["seed"] + 20000 + rank)
        loader_options = {
            "num_workers": runtime["num_workers"], "collate_fn": collate_batch,
            "worker_init_fn": seed_worker, "pin_memory": device.type == "cuda",
            "persistent_workers": False,
        }
        train_loader = DataLoader(
            train_dataset, batch_sampler=train_sampler, generator=train_generator, **loader_options,
        )
        valid_loader = DataLoader(
            valid_dataset, batch_sampler=valid_sampler, generator=valid_generator, **loader_options,
        )

        # 进程初始化完成后加载指定模型，并使用相同的三维提取任务。
        with startup_span("模型初始化", rank):
            model = model_class(**config["network_config"]).to(device)
            if runtime["init_checkpoint"]:
                model.load_state_dict(load_model_weights(runtime["init_checkpoint"]), strict=True)
        loss = Loss(**config["loss"]).to(device)
        task = Task(model, loss, dimension=3).to(device)
        with startup_span("DDP包装", rank):
            wrapped_task = DistributedDataParallel(
                task, device_ids=[device.index] if device.type == "cuda" else None,
            ) if world_size > 1 else task
        optimizer = create_optimizer(model.parameters(), config["optimizer"])
        scheduler = OptimizerScheduler(
            optimizer, config["scheduler"], trainer["epochs"] * train_sampler.updates_per_epoch,
        )
        metrics = SpeechMetrics(sample_rate=valid_dataset.sample_rate)
        engine = TrainingEngine(
            config, task=task, wrapped_task=wrapped_task,
            train_loader=train_loader, valid_loader=valid_loader,
            optimizer=optimizer, scheduler=scheduler, metrics=metrics,
            entry_path=entry_path, rank=rank, world_size=world_size, device=device,
        )
        engine.fit()
