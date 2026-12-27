"""独立训练 ArrayB 的 IPDNet2。逐帧匹配全部声源，按验证定位损失保存最佳模型。"""

import sys
from pathlib import Path

_ENTRY_PATH = Path(__file__).resolve()
CODE_ROOT = _ENTRY_PATH.parent if _ENTRY_PATH.parent.name == "codes" else _ENTRY_PATH.parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import json
import math
import shutil
from contextlib import nullcontext

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from models.ssl.IPDNet2 import IPDNet2 as Model
from utils.data.data_sampler import GlobalBatchSampler, ValidationBatchSampler
from utils.data.dataloader_localization import LocalizationDataset as Dataset, load_localization_data
from utils.losses.loss_localization import DPIPDLoss as Loss
from utils.training.experiment_snapshot import _code_dependencies, create_experiment
from utils.training.optimizer_scheduler import create_optimizer
from utils.training.random_seed import seed_worker
from utils.training.training_config import apply_config_overrides, configuration_path, format_yaml_sections
from utils.training.training_launcher import _free_port, training_process

args = {
    "config_path": configuration_path(__file__, "configs/training/cfg_train_IPDNet2_ArrayB.yaml"),  # 独立定位配置。
}


def build_scheduler(optimizer, settings, total):
    """复现独立定位的逐步学习率，从最低值线性升至峰值，再余弦衰减。"""
    warm = round(total * settings["warmup_ratio"])
    floor = settings["min_lr"] / optimizer.param_groups[0]["lr"]
    if settings["type"] != "warmup_cosine" or not 0 <= warm < total or not 0 <= floor <= 1:
        raise ValueError("定位学习率或预热比例不合法")

    def factor(step):
        """按已完成的训练步数给出下次更新倍率。"""
        if step < warm:
            return floor + (1 - floor) * step / warm
        progress = min(1., (step - warm) / (total - warm))
        return floor + 0.5 * (1 - floor) * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def run_epoch(model, loader, objective, device, trainer, optimizer=None, scheduler=None, *, log_interval=0):
    """训练或验证一轮，跨卡汇总样本加权损失与逐帧定位统计。"""
    training = optimizer is not None
    model.train(training)
    totals = torch.zeros(2 + objective.stat_size, device=device, dtype=torch.float64)
    accumulation = loader.batch_sampler.accumulation_steps if training else 1
    if training:
        optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(loader, 1):
        wave, xyz, count = [batch[k].to(device, non_blocking=True) for k in ("waveform", "xyz", "count")]
        update = step % accumulation == 0
        sync = nullcontext() if update or not isinstance(model, DistributedDataParallel) else model.no_sync()
        with torch.set_grad_enabled(training), sync:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=trainer["precision"] == "bf16"):
                prediction = model(wave)
            loss = objective(prediction, xyz, count)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"定位损失非有限值，样本 {batch['sample_id']}")
            if training:
                (loss / accumulation).backward()
                if update:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), trainer["clip_grad_norm"], error_if_nonfinite=True)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
            else:
                totals[2:] += objective.doa_totals(prediction, batch["doa"].to(device), count)
        totals[0] += loss.detach() * len(wave)
        totals[1] += len(wave)
        if log_interval and step % log_interval == 0:
            print(f"训练微批 {step}/{len(loader)}，本卡平均损失 {(totals[0] / totals[1]).item():.6f}", flush=True)
    if dist.is_initialized():
        dist.all_reduce(totals)
    report = {} if training else objective.doa_report(totals[2:])
    return (totals[0] / totals[1]).item(), report


def save_state(directory, state, improved):
    """原子替换完整轮次断点，并单独保留验证损失最小的权重。"""
    root = directory / "checkpoints"
    if improved:
        torch.save({k: state[k] for k in ("model", "epoch", "best", "config")}, root / "best.tmp")
        (root / "best.tmp").replace(root / "best.tar")
    torch.save(state, root / "progress.tmp")
    (root / "progress.tmp").replace(root / "progress.tar")


def run(rank, config, world_size, port, directory, mics, records):
    """各进程独立创建网络和定位模板，验证时避免对不等长数据分片执行 DDP 同步。"""
    with training_process(rank, config, world_size, port) as device:
        runtime, trainer, network = config["runtime"], config["trainer"], config["network_config"]
        if trainer["precision"] == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("当前卡不支持 BF16，请改为 fp32")
        train, valid = [Dataset(config["data_root"], split, records[split], network, config["length_in_seconds"])
                        for split in ("train", "valid")]
        sampler = GlobalBatchSampler(
            train, trainer["global_batch_size"], trainer["micro_batch_size"], rank, world_size,
            samples_per_epoch=trainer["samples_per_epoch"], seed=runtime["seed"],
        )
        valid_sampler = ValidationBatchSampler(valid, trainer["validation_batch_size"], rank, world_size)
        options = dict(num_workers=runtime["num_workers"], worker_init_fn=seed_worker, pin_memory=True)
        train_loader = DataLoader(train, batch_sampler=sampler, **options)
        valid_loader = DataLoader(valid, batch_sampler=valid_sampler, **options)
        model = Model(**network).to(device)
        objective = Loss(mics, n_fft=network["n_fft"], sample_rate=network["sample_rate"],
                         max_sources=network["max_sources"], **config["loss"]).to(device)
        optimizer = create_optimizer(model.parameters(), config["optimizer"])
        scheduler = build_scheduler(optimizer, config["scheduler"], trainer["epochs"] * sampler.updates_per_epoch)
        start, best = 1, math.inf
        if runtime["resume_path"]:
            state = torch.load(directory / "checkpoints/progress.tar", map_location="cpu", weights_only=True)
            model.load_state_dict(state["model"], strict=True)
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            start, best = state["epoch"] + 1, state["best"]
            del state
        wrapped = DistributedDataParallel(model, device_ids=[device.index]) if world_size > 1 else model
        for epoch in range(start, trainer["epochs"] + 1):
            sampler.set_epoch(epoch - 1)
            if rank == 0:
                print(f"第 {epoch}/{trainer['epochs']} 轮，每轮 {sampler.updates_per_epoch} 次更新", flush=True)
            train_loss, _ = run_epoch(
                wrapped, train_loader, objective, device, trainer, optimizer, scheduler,
                log_interval=runtime["log_interval"] if rank == 0 else 0,
            )
            valid_loss, report = run_epoch(model, valid_loader, objective, device, trainer)
            if rank == 0:
                improved = valid_loss < best
                best = min(best, valid_loss)
                metrics = dict(epoch=epoch, updates=scheduler.last_epoch, train_loss=train_loss,
                               valid_loss=valid_loss, lr=optimizer.param_groups[0]["lr"], **report)
                state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                             scheduler=scheduler.state_dict(), epoch=epoch, best=best, config=config)
                save_state(directory, state, improved)
                with (directory / "logs/history.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(metrics, allow_nan=False) + "\n")
                print(metrics, flush=True)
            if world_size > 1:
                dist.barrier()


def prepare_experiment(config):
    """冻结入口及静态依赖，续训时核对模型、数据、训练配置和代码。"""
    directory = create_experiment(config, entry_path=__file__)
    resume = config["runtime"]["resume_path"]
    sources, _ = _code_dependencies([_ENTRY_PATH], CODE_ROOT)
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
        rel = path.name if path == _ENTRY_PATH else path.relative_to(CODE_ROOT)
        frozen = directory / "codes" / rel
        if resume:
            if not frozen.is_file() or frozen.read_bytes() != path.read_bytes():
                raise ValueError(f"源文件已变化，请从实验冻结入口续训：{rel}")
        else:
            frozen.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, frozen)
    return directory


def main(config_path=None, overrides=None, replace_sections=None):
    """核对 GPU 和训练条件，在主进程扫描一次完整几何记录，随后按卡启动。"""
    raw = OmegaConf.load(args["config_path"] if config_path is None else config_path)
    merged = apply_config_overrides(raw, overrides, replace_sections)
    config = OmegaConf.to_container(merged, resolve=True, throw_on_missing=True)
    runtime, trainer, network = config["runtime"], config["trainer"], config["network_config"]
    devices = runtime["gpu_ids"]
    if (runtime["device"] != "cuda" or not devices or len(set(devices)) != len(devices)
            or any(i < 0 or i >= torch.cuda.device_count() for i in devices)):
        raise ValueError("请选择可用的 CUDA 卡")
    if network["head"] != "dpipd" or trainer["precision"] not in ("bf16", "fp32"):
        raise ValueError("独立入口使用 dpipd，精度须为 bf16 或 fp32")
    if trainer["global_batch_size"] % (len(devices) * trainer["micro_batch_size"]):
        raise ValueError("全局批量须能被卡数和每卡微批量的乘积整除")
    mics, records = load_localization_data(config["data_root"], ("train", "valid"), network,
                                            config["loss"]["sound_speed"])
    low, high = config["loss"]["elevation_range_deg"]
    for split, rows in records.items():
        elevations = [row[3][:row[4], 1] for row in rows]
        if min(el.min() for el in elevations) < low or max(el.max() for el in elevations) > high:
            raise ValueError(f"搜索网格未覆盖 {split} 中的折叠俯仰角")
        print(f"{split} 共 {len(rows)} 条，最大同时声源数 {max(row[4] for row in rows)}", flush=True)
    if not 0 < trainer["samples_per_epoch"] <= len(records["train"]):
        raise ValueError("每轮抽样数须在训练集有效范围内")
    if trainer["samples_per_epoch"] % trainer["global_batch_size"]:
        raise ValueError("每轮抽样数须能被全局批量整除")
    trainer["exp_path"] = str(Path(config["exp_root"]) / config["network"])
    directory = prepare_experiment(config)
    print(f"定位实验目录 {directory}", flush=True)
    if len(devices) == 1:
        run(0, config, 1, None, directory, mics, records)
    else:
        mp.spawn(run, args=(config, len(devices), _free_port(), directory, mics, records), nprocs=len(devices))
    return directory


if __name__ == "__main__":
    main()
