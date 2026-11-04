"""执行共享训练与验证循环，维护全局统计、源码快照及完整 epoch 断点。"""

import contextlib
import hashlib
import time
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from utils.data.batch_adapter import collate_batch, to_device
from utils.data.data_sampler import GlobalBatchSampler, ValidationBatchSampler
from utils.metrics.speech_metrics import SpeechMetrics
from utils.training.checkpoint_manager import CheckpointManager, load_model_weights
from utils.training.distributed_training import (
    gather_objects, rank_zero_call, require_finite, synchronize_buffers,
)
from utils.training.experiment_snapshot import (
    create_experiment, freeze_experiment, record_resume, validate_resume_sources,
)
from utils.training.optimizer_scheduler import OptimizerScheduler, create_optimizer
from utils.training.random_seed import capture_random_state, restore_random_state, seed_worker
from utils.training.training_logger import TrainingLogger


def _dataset_identity(dataset, options):
    """用索引内容与读取规则辨别数据，允许音频根目录迁移。"""
    rules = {key: value for key, value in options.items()
             if key not in {"data_path", "csv_path", "clean_path"}}
    return {"count": len(dataset), "rules": rules,
            "csv_sha256": hashlib.sha256(Path(options["csv_path"]).read_bytes()).hexdigest()}


def _qualified_mean(records, key):
    """对完整且有限的样本指标求均值，任何额外失败使该榜无资格。"""
    eligible = [row for row in records if key != "pesq" or row["pesq_eligible"]]
    values = [row.get(key) for row in eligible]
    if not values or any(value is None or not torch.isfinite(torch.tensor(value)) for value in values):
        return None
    return sum(values) / len(values)


class TrainingEngine:
    """将独立模型、数据、损失及任务组合为可恢复的训练流程。"""

    def __init__(self, config, model_class, dataset_class, loss_class, task_class,
                 entry_path, rank=0, world_size=1, device=torch.device("cpu")):
        """构建独立随机数据流、优化器、任务适配及实验记录。"""
        self.config, self.rank, self.world_size, self.device = config, rank, world_size, device
        self.trainer, self.runtime = config["trainer"], config["runtime"]
        self.train_dataset = dataset_class(**config["train_dataset"])
        self.valid_dataset = dataset_class(**config["validation_dataset"])
        self.sampler = GlobalBatchSampler(
            self.train_dataset, self.trainer["global_batch_size"], self.trainer["micro_batch_size"],
            rank=rank, world_size=world_size, samples_per_epoch=self.trainer["samples_per_epoch"],
            seed=self.runtime["seed"],
        )
        self.accumulation = self.trainer["global_batch_size"] // (world_size * self.trainer["micro_batch_size"])
        self.generators = [torch.Generator().manual_seed(self.runtime["seed"] + offset + rank)
                           for offset in (10000, 20000)]
        common = {"num_workers": self.runtime["num_workers"], "collate_fn": collate_batch,
                  "worker_init_fn": seed_worker, "pin_memory": device.type == "cuda",
                  "persistent_workers": False}
        self.train_loader = DataLoader(self.train_dataset, batch_sampler=self.sampler,
                                       generator=self.generators[0], **common)
        self.valid_loader = DataLoader(self.valid_dataset,
                                       batch_sampler=ValidationBatchSampler(self.valid_dataset, self.runtime["validation_batch_size"], rank, world_size),
                                       generator=self.generators[1], **common)
        model = model_class(**config["network_config"]).to(device)
        if self.runtime["init_checkpoint"]:
            model.load_state_dict(load_model_weights(self.runtime["init_checkpoint"]), strict=True)
        self.task = task_class(model, loss_class(**config["loss"]).to(device)).to(device)
        self.wrapped = DistributedDataParallel(
            self.task, device_ids=[device.index] if device.type == "cuda" else None
        ) if world_size > 1 else self.task
        self.optimizer = create_optimizer(model.parameters(), config["optimizer"])
        self.scheduler = OptimizerScheduler(self.optimizer, config["scheduler"],
                                             self.trainer["epochs"] * self.sampler.updates_per_epoch)
        self.metrics = SpeechMetrics(sample_rate=config["validation_dataset"].get("sample_rate", 16000))
        self.identity = {
            "schema": 1, "model": f"{model_class.__module__}.{model_class.__qualname__}",
            "network_config": config["network_config"], "task": config["task"],
            "loss_class": f"{loss_class.__module__}.{loss_class.__qualname__}", "loss": config["loss"],
            "optimizer": config["optimizer"], "scheduler": config["scheduler"],
            "seed": self.runtime["seed"], "deterministic": self.runtime["deterministic"],
            "global_batch_size": self.trainer["global_batch_size"], "epochs": self.trainer["epochs"],
            "samples_per_epoch": self.trainer["samples_per_epoch"],
            "clip_grad_norm": self.trainer["clip_grad_norm"],
            "train_dataset": _dataset_identity(self.train_dataset, config["train_dataset"]),
            "validation_dataset": _dataset_identity(self.valid_dataset, config["validation_dataset"]),
        }
        resume = bool(self.runtime["resume_path"])
        self.experiment_dir = Path(rank_zero_call(
            lambda: str(create_experiment(config, entry_path, model_class, resume=resume))
        ))
        self.checkpoints = CheckpointManager(self.experiment_dir, keep_top_k=self.trainer["keep_top_k"])
        self.history, self.start_epoch = [], 1
        restored_state = None
        if resume:
            rank_zero_call(lambda: validate_resume_sources(self.experiment_dir, Path(entry_path).resolve().parent))
            progress = torch.load(self.experiment_dir / "checkpoints" / "progress.tar",
                                  map_location="cpu", weights_only=False)
            if progress["identity"] != self.identity:
                raise ValueError("续训语义已改变：模型、损失、数据、batch或调度不同，请新建实验")
            rank_zero_call(lambda: self.checkpoints.load_progress() and None)
            self.task.model.load_state_dict(progress["model"], strict=True)
            self.optimizer.load_state_dict(progress["optimizer"])
            self.scheduler.load_state_dict(progress["scheduler"])
            self.history = progress["history"]
            self.start_epoch = progress["epoch"] + 1
            if progress["world_size"] == world_size:
                restored_state = progress["rank_states"][rank]
                self.train_dataset.load_state_dict(restored_state["train_dataset"])
                self.valid_dataset.load_state_dict(restored_state["valid_dataset"])
                self.sampler.load_state_dict(restored_state["sampler"])
                for generator, saved in zip(self.generators, restored_state["loader_generators"]):
                    generator.set_state(saved)
            rank_zero_call(lambda: record_resume(self.experiment_dir, config))
        else:
            rank_zero_call(lambda: freeze_experiment(
                self.experiment_dir, config, entry_path, model_class, Path(entry_path).resolve().parent
            ))
        self.logger = TrainingLogger(self.experiment_dir, rank=rank,
                                     tensorboard=self.runtime["tensorboard"], log_interval=self.runtime["log_interval"],
                                     resume_epoch=self.start_epoch - 1 if resume else None)
        if resume:
            rank_zero_call(lambda: self.logger.restore_history(self.history))
        self.logger.log(f"模型={config['network']} 任务={config['task']} 设备={device} 进程={world_size} "
                        f"全局batch={self.trainer['global_batch_size']} 累积={self.accumulation}")
        self.logger.log(f"实验说明：\n{config['exp_info']}")
        if resume:
            self.logger.log(f"从完整epoch={self.start_epoch - 1}恢复，源码及原始配置保持冻结")
            if progress["world_size"] != world_size:
                self.logger.log("GPU/进程拓扑已改变，保持全局batch与调度进度，重新建立各rank随机流")
        if restored_state is not None:
            restore_random_state(restored_state["rng"])

    def _train_epoch(self, epoch):
        """按固定全局批次累积梯度并按实际混合条数统计损失。"""
        self.train_dataset.set_epoch(epoch)
        self.sampler.set_epoch(epoch)
        self.wrapped.train()
        self.optimizer.zero_grad(set_to_none=True)
        total_loss, count, target_queries = 0.0, 0, 0
        gradient_norm, used_lr = 0.0, self.optimizer.param_groups[0]["lr"]
        started = time.perf_counter()
        for step, batch in enumerate(self.train_loader, 1):
            batch = to_device(batch, self.device)
            update = step % self.accumulation == 0
            context = self.wrapped.no_sync() if self.world_size > 1 and not update else contextlib.nullcontext()
            with context:
                prediction = self.wrapped(batch)
                losses, _ = self.task.objective(prediction, batch)
                require_finite(losses, self.device, f"训练epoch={epoch},样本={batch['uid']}")
                (losses.mean() / self.accumulation).backward()
            total_loss += losses.detach().double().sum().item()
            count += len(losses)
            target_queries += len(losses) * batch["source_count"]
            if update:
                norm = torch.nn.utils.clip_grad_norm_(self.task.model.parameters(), self.trainer["clip_grad_norm"])
                require_finite(norm, self.device, f"梯度epoch={epoch}")
                gradient_norm = float(norm)
                used_lr = self.optimizer.param_groups[0]["lr"]
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step_update()
            if step == 1 or step % self.runtime["log_interval"] == 0 or step == len(self.train_loader):
                elapsed = time.perf_counter() - started
                self.logger.progress(epoch, self.trainer["epochs"], "train", step, len(self.train_loader),
                                     loss=total_loss / count, lr=used_lr, grad_norm=gradient_norm,
                                     updates=self.scheduler.completed_updates,
                                     throughput=count * self.world_size / max(elapsed, 1e-6),
                                     memory_mb=torch.cuda.max_memory_allocated(self.device) / 2**20 if self.device.type == "cuda" else 0,
                                     eta_seconds=elapsed * (len(self.train_loader) - step) / step)
        totals = gather_objects((total_loss, count, target_queries))
        loss = sum(row[0] for row in totals) / sum(row[1] for row in totals)
        return {"train_loss": loss, "lr": used_lr, "grad_norm": gradient_norm,
                "train_samples": sum(row[1] for row in totals),
                "train_target_queries": sum(row[2] for row in totals),
                "dropped_samples": self.sampler.dropped_count,
                "train_seconds": time.perf_counter() - started}

    @torch.no_grad()
    def _validate_epoch(self, epoch):
        """无重复验证并保持损失匹配下的 PESQ 和 SI-SDR 统计一致。"""
        self.task.eval()
        synchronize_buffers(self.task)
        self.valid_dataset.set_epoch(0)
        records = []
        started = time.perf_counter()
        for step, batch in enumerate(self.valid_loader, 1):
            batch = to_device(batch, self.device)
            prediction = self.task(batch)
            losses, aligned = self.task.objective(prediction, batch)
            if not torch.isfinite(losses).all():
                raise FloatingPointError(f"验证loss非有限，样本={batch['uid']}")
            rows = self.metrics.evaluate(aligned, batch)
            for row, loss in zip(rows, losses.cpu().tolist()):
                row["loss"] = loss
            records.extend(rows)
            if step == 1 or step % self.runtime["log_interval"] == 0 or step == len(self.valid_loader):
                elapsed = time.perf_counter() - started
                self.logger.progress(epoch, self.trainer["epochs"], "valid", step, len(self.valid_loader),
                                     loss=sum(row["loss"] for row in records) / len(records),
                                     eta_seconds=elapsed * (len(self.valid_loader) - step) / step)
        records = [row for group in gather_objects(records) for row in group]
        if len(records) != len(self.valid_dataset) or len({row["uid"] for row in records}) != len(records):
            raise ValueError("验证样本出现重复或遗漏")
        records.sort(key=lambda row: row["uid"])
        for row in records:
            if row.get("pesq_failure"):
                self.logger.log(f"PESQ uid={row['uid']} eligible={row['pesq_eligible']}：{row['pesq_failure']}", level="WARNING")
            if row.get("si_sdr_failure"):
                self.logger.log(f"SI-SDR uid={row['uid']}：{row['si_sdr_failure']}", level="WARNING")
        scores = {"loss": _qualified_mean(records, "loss"),
                  "pesq": _qualified_mean(records, "pesq"), "si_sdr": _qualified_mean(records, "si_sdr")}
        groups = {}
        for source_count in sorted({row["source_count"] for row in records}):
            subset = [row for row in records if row["source_count"] == source_count]
            groups[str(source_count)] = {"count": len(subset), **{key: _qualified_mean(subset, key) for key in scores}}
        scene_groups = {}
        for scene in sorted({str(row["scene_speaker_count"]) if row["scene_speaker_count"] is not None else "unknown" for row in records}):
            subset = [row for row in records if (str(row["scene_speaker_count"]) if row["scene_speaker_count"] is not None else "unknown") == scene]
            scene_groups[scene] = {"count": len(subset), **{key: _qualified_mean(subset, key) for key in scores}}
        return scores, {"validation_samples": len(records), "by_source_count": groups,
                        "by_scene_speaker_count": scene_groups,
                        "validation_target_queries": sum(row["source_count"] for row in records),
                        "pesq_eligible_samples": sum(row["pesq_eligible"] for row in records),
                        "validation_seconds": time.perf_counter() - started}

    def _rank_state(self):
        """保存本 rank 数据集、读取器及通用随机状态。"""
        return {"rng": capture_random_state(),
                "loader_generators": [generator.get_state() for generator in self.generators],
                "train_dataset": self.train_dataset.state_dict(),
                "valid_dataset": self.valid_dataset.state_dict(), "sampler": self.sampler.state_dict()}

    def fit(self):
        """训练到指定完整 epoch，结束或失败时始终关闭日志资源。"""
        try:
            for epoch in range(self.start_epoch, self.trainer["epochs"] + 1):
                started = time.perf_counter()
                training = self._train_epoch(epoch)
                scores, validation = self._validate_epoch(epoch)
                self.scheduler.step_epoch(scores["loss"])
                record = {"epoch": epoch, **training, "valid_loss": scores["loss"],
                          "pesq": scores["pesq"], "si_sdr": scores["si_sdr"], **validation,
                          "updates": self.scheduler.completed_updates,
                          "epoch_seconds": time.perf_counter() - started}
                self.history.append(record)
                rank_states = gather_objects(self._rank_state())
                state = {"optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict(),
                         "history": self.history, "identity": self.identity, "world_size": self.world_size,
                         "rank_states": rank_states, "updates": self.scheduler.completed_updates}
                rankings = rank_zero_call(lambda: self.checkpoints.save_epoch(
                    epoch, self.task.model.state_dict(), state, scores,
                    metadata={"network": self.config["network"], "network_config": self.config["network_config"],
                              "task": self.config["task"]},
                ))
                self.logger.epoch(record, rankings=rankings)
        except Exception as error:
            self.logger.log(f"训练失败：{type(error).__name__}: {error}", level="ERROR")
            raise
        finally:
            self.logger.close()
