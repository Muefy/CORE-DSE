"""执行 IPDNet2 的训练、逐帧定位验证、断点恢复与最佳权重保存。"""

import json
import math
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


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


class LocalizationTrainingEngine:
    """管理定位任务的梯度累积、跨卡统计和完整轮次断点。"""

    def __init__(self, config, model, wrapped_model, loss, train_loader, valid_loader,
                 optimizer, scheduler, directory, rank, world_size, device):
        """接收入口组装的训练组件，续训时恢复模型、优化器和调度器。"""
        self.config = config
        self.trainer, self.runtime = config["trainer"], config["runtime"]
        self.model, self.wrapped_model, self.loss = model, wrapped_model, loss
        self.train_loader, self.valid_loader = train_loader, valid_loader
        self.optimizer, self.scheduler = optimizer, scheduler
        self.directory, self.rank, self.world_size, self.device = directory, rank, world_size, device
        self.start_epoch, self.best = 1, math.inf
        if self.runtime["resume_path"]:
            state = torch.load(directory / "checkpoints/progress.tar", map_location="cpu", weights_only=True)
            model.load_state_dict(state["model"], strict=True)
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            self.start_epoch, self.best = state["epoch"] + 1, state["best"]

    def _run_epoch(self, training):
        """训练或验证一轮，跨卡汇总样本加权损失与逐帧定位统计。"""
        # 验证分片的批次数可能不同，直接调用原模型以免 DDP 同步阻塞。
        model = self.wrapped_model if training else self.model
        loader = self.train_loader if training else self.valid_loader
        accumulation = loader.batch_sampler.accumulation_steps if training else 1
        log_interval = self.runtime["log_interval"] if training and self.rank == 0 else 0
        model.train(training)
        totals = torch.zeros(2 + self.loss.stat_size, device=self.device, dtype=torch.float64)
        if training:
            self.optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader, 1):
            wave, xyz, count = [
                batch[key].to(self.device, non_blocking=True) for key in ("waveform", "xyz", "count")
            ]
            update = step % accumulation == 0
            sync = model.no_sync() if not update and isinstance(model, DistributedDataParallel) else nullcontext()
            with torch.set_grad_enabled(training), sync:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.trainer["precision"] == "bf16"):
                    prediction = model(wave)
                loss = self.loss(prediction, xyz, count)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"定位损失非有限值，样本 {batch['sample_id']}")
                if training:
                    (loss / accumulation).backward()
                    if update:
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), self.trainer["clip_grad_norm"], error_if_nonfinite=True,
                        )
                        self.optimizer.step()
                        self.scheduler.step()
                        self.optimizer.zero_grad(set_to_none=True)
                else:
                    totals[2:] += self.loss.doa_totals(prediction, batch["doa"].to(self.device), count)
            totals[0] += loss.detach() * len(wave)
            totals[1] += len(wave)
            if log_interval and step % log_interval == 0:
                print(f"训练微批 {step}/{len(loader)}，本卡平均损失 {(totals[0] / totals[1]).item():.6f}", flush=True)
        if dist.is_initialized():
            dist.all_reduce(totals)
        report = {} if training else self.loss.doa_report(totals[2:])
        return (totals[0] / totals[1]).item(), report

    def _save_state(self, epoch, valid_loss):
        """原子替换完整轮次断点，并单独保留验证损失最小的权重。"""
        root = self.directory / "checkpoints"
        improved = valid_loss < self.best
        self.best = min(self.best, valid_loss)
        state = {"model": self.model.state_dict(), "epoch": epoch, "best": self.best, "config": self.config}
        if improved:
            torch.save(state, root / "best.tmp")
            (root / "best.tmp").replace(root / "best.tar")
        state.update(optimizer=self.optimizer.state_dict(), scheduler=self.scheduler.state_dict())
        torch.save(state, root / "progress.tmp")
        (root / "progress.tmp").replace(root / "progress.tar")

    def fit(self):
        """逐轮更新采样顺序，在主进程保存权重和定位指标。"""
        sampler = self.train_loader.batch_sampler
        for epoch in range(self.start_epoch, self.trainer["epochs"] + 1):
            sampler.set_epoch(epoch - 1)
            if self.rank == 0:
                print(f"第 {epoch}/{self.trainer['epochs']} 轮，每轮 {sampler.updates_per_epoch} 次更新", flush=True)
            train_loss, _ = self._run_epoch(training=True)
            valid_loss, report = self._run_epoch(training=False)
            if self.rank == 0:
                metrics = {
                    "epoch": epoch, "updates": self.scheduler.last_epoch,
                    "train_loss": train_loss, "valid_loss": valid_loss,
                    "lr": self.optimizer.param_groups[0]["lr"], **report,
                }
                self._save_state(epoch, valid_loss)
                with (self.directory / "logs/history.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(metrics, allow_nan=False) + "\n")
                print(metrics, flush=True)
            if self.world_size > 1:
                dist.barrier()
