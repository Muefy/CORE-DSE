"""加载三维定位配置，在主进程核对阵列几何、冻结实验并启动训练。"""

import shutil
from pathlib import Path

import torch
import torch.multiprocessing as mp
import yaml
from omegaconf import OmegaConf

from utils.data.dataloader_localization import load_localization_data
from utils.training.experiment_snapshot import _code_dependencies, create_experiment
from utils.training.training_config import apply_config_overrides, format_yaml_sections, resolve_experiment_paths
from utils.training.training_launcher import _free_port


def load_localization_config(path, overrides=None, replace_sections=None):
    """先替换配置节和覆盖字段，再展开路径、训练划分与定位参数。"""
    loaded = apply_config_overrides(OmegaConf.load(path), overrides, replace_sections)
    # 旧定位配置仅在顶层设置片段长度，实验目录前缀由入口生成。
    for section, split in (("train_dataset", "train"), ("validation_dataset", "valid")):
        if section not in loaded:
            loaded[section] = {"split": split, "length_in_seconds": "${length_in_seconds}"}
    loaded.trainer.setdefault("exp_path", "${exp_root}/${network}")
    config = OmegaConf.to_container(loaded, resolve=True, throw_on_missing=True)
    resolve_experiment_paths(config, Path(__file__).resolve().parents[2])

    trainer = config["trainer"]
    if config["network_config"]["head"] != "dpipd" or trainer["precision"] not in ("bf16", "fp32"):
        raise ValueError("独立入口使用 dpipd，精度须为 bf16 或 fp32")
    if trainer["samples_per_epoch"] % trainer["global_batch_size"]:
        raise ValueError("每轮抽样数须能被全局批量整除")
    if config["train_dataset"]["split"] == config["validation_dataset"]["split"]:
        raise ValueError("训练和验证必须使用不同的数据划分")
    return config


def _prepare_data(config):
    """按两个划分一次性扫描合成记录，并检查声源数、俯仰范围和抽样数。"""
    splits = (config["train_dataset"]["split"], config["validation_dataset"]["split"])
    mics, records = load_localization_data(
        config["data_root"], splits, config["network_config"], config["loss"]["sound_speed"],
    )
    low, high = config["loss"]["elevation_range_deg"]
    for split, rows in records.items():
        elevations = [row[3][:row[4], 1] for row in rows]
        if min(el.min() for el in elevations) < low or max(el.max() for el in elevations) > high:
            raise ValueError(f"搜索网格未覆盖 {split} 中的折叠俯仰角")
        print(f"{split} 共 {len(rows)} 条，最大同时声源数 {max(row[4] for row in rows)}", flush=True)
    if not 0 < config["trainer"]["samples_per_epoch"] <= len(records[splits[0]]):
        raise ValueError("每轮抽样数须在训练集有效范围内")
    return mics, records


def _prepare_experiment(config, entry_path):
    """冻结入口及静态依赖，续训时核对模型、数据、训练配置和代码。"""
    entry = Path(entry_path).resolve()
    code_root = Path(__file__).resolve().parents[2]
    directory = create_experiment(config, entry_path=entry)
    resume = config["runtime"]["resume_path"]
    sources, _ = _code_dependencies([entry], code_root)
    if resume:
        old = yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8"))
        for key in ("resume_path", "gpu_ids", "num_workers", "cpu_threads"):
            old["runtime"][key] = config["runtime"][key]
        if old != config:
            raise ValueError("续训参数与原定位实验不一致")
    else:
        text = format_yaml_sections(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
        (directory / "config.yaml").write_text(text, encoding="utf-8")
    for path in sources:
        rel = path.name if path == entry else path.relative_to(code_root)
        frozen = directory / "codes" / rel
        if resume:
            if not frozen.is_file() or frozen.read_bytes() != path.read_bytes():
                raise ValueError(f"源文件已变化，请从实验冻结入口续训：{rel}")
        else:
            frozen.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, frozen)
    return directory


def launch_localization_training(worker, config, entry_path):
    """核对 GPU 和全局批量，将同一份已核验的几何记录交给各训练进程。"""
    runtime, trainer = config["runtime"], config["trainer"]
    devices = runtime["gpu_ids"]
    world_size = len(devices)
    if (runtime["device"] != "cuda" or not devices or len(set(devices)) != world_size
            or any(i < 0 or i >= torch.cuda.device_count() for i in devices)):
        raise ValueError("请选择可用的 CUDA 卡")
    if trainer["global_batch_size"] % (world_size * trainer["micro_batch_size"]):
        raise ValueError("全局批量须能被卡数和每卡微批量的乘积整除")

    mics, records = _prepare_data(config)
    directory = _prepare_experiment(config, entry_path)
    print(f"定位实验目录 {directory}", flush=True)
    if world_size == 1:
        worker(0, config, 1, None, directory, mics, records)
    else:
        mp.spawn(worker, args=(config, world_size, _free_port(), directory, mics, records), nprocs=world_size)
    return directory
