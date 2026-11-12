"""记录 Probe 首批等待，按 head 独立更新优化器并保存冻结底座上的完整训练进度。"""

import contextlib
import time
from pathlib import Path

import torch

from utils.data.batch_adapter import to_device
from utils.training.automatic_evaluation import capture_execution_device
from utils.training.distributed_training import gather_objects, rank_zero_call, require_finite, synchronize_buffers
from utils.training.probe_checkpoint_manager import ProbeCheckpointManager
from utils.training.random_seed import capture_random_state, restore_random_state
from utils.training.training_engine import _dataset_identity
from utils.training.startup_logger import first_batch_event
from utils.training.training_logger import TrainingLogger
from utils.training.validation_progress import ValidationProgress


def probe_head_module(probe, kind, head):
    """返回实际独立优化的读出器，不把特征观测 head 当作目标源。"""
    return probe if kind == "crm" else probe.heads[head]


class ProbeTrainingEngine:
    """维护阶段二逐头 MSE 统计、完整 epoch 恢复与各 head 唯一 best。"""

    def __init__(self, experiment_dir, config, task, wrapped_task, train_loader, valid_loader,
                 optimizers, schedulers, base_artifact, workflow_identity,
                 rank=0, world_size=1, device=torch.device("cpu")):
        """接收入口显式组装的 Probe 组件，并只恢复当前阶段的完整进度。"""
        self.directory, self.config = Path(experiment_dir).resolve(), config
        self.task, self.wrapped = task, wrapped_task
        self.train_loader, self.valid_loader = train_loader, valid_loader
        self.optimizers, self.schedulers = optimizers, schedulers
        self.base_artifact = dict(base_artifact)
        self.rank, self.world_size, self.device = rank, world_size, device
        self._first_batch_reported = False
        self.names = list(task.feature_names)
        self.trainer, self.runtime = config["trainer"], config["runtime"]
        self.accumulation = self.trainer["global_batch_size"] // (world_size * self.trainer["micro_batch_size"])
        self.generators = [train_loader.generator, valid_loader.generator]
        self.sampler = train_loader.batch_sampler
        self.identity = {"schema": 1, "stage": "stage2", "workflow_identity": workflow_identity,
                         "base_checkpoint_sha256": base_artifact["sha256"],
                         "model_class": f"{type(task.base_model).__module__}.{type(task.base_model).__qualname__}",
                         "probe_class": f"{type(task.probe_model).__module__}.{type(task.probe_model).__qualname__}",
                         "feature_names": self.names, "loss": config["loss"], "optimizer": config["optimizer"],
                         "scheduler": config["scheduler"], "trainer": {key: self.trainer[key] for key in (
                             "epochs", "global_batch_size", "samples_per_epoch", "clip_grad_norm")},
                         "train_dataset": _dataset_identity(train_loader.dataset, config["train_dataset"]),
                         "validation_dataset": _dataset_identity(valid_loader.dataset, config["validation_dataset"])}
        self.checkpoints = ProbeCheckpointManager(self.directory, self.names)
        self.history, self.start_epoch = [], 1
        restored = None
        if self.checkpoints.progress_path.is_file():
            progress = self.checkpoints.load_progress()
            if progress["identity"] != self.identity:
                raise ValueError("Probe 阶段二身份已改变，请新建实验")
            if progress["base_model"]["sha256"] != base_artifact["sha256"]:
                raise ValueError("阶段二完整进度绑定的底座已改变")
            task.probe_model.load_state_dict(progress["probe"], strict=True)
            for name in self.names:
                optimizers[name].load_state_dict(progress["optimizers"][name])
                schedulers[name].load_state_dict(progress["schedulers"][name])
            self.history, self.start_epoch = progress["history"], progress["epoch"] + 1
            if progress["world_size"] == world_size:
                restored = progress["rank_states"][rank]
                for generator, value in zip(self.generators, restored["loader_generators"]):
                    generator.set_state(value)
                train_loader.dataset.load_state_dict(restored["train_dataset"])
                valid_loader.dataset.load_state_dict(restored["valid_dataset"])
                self.sampler.load_state_dict(restored["sampler"])
        self.logger = TrainingLogger(self.directory, rank=rank, tensorboard=self.runtime["tensorboard"],
                                     resume_epoch=self.start_epoch - 1 if self.start_epoch > 1 else None,
                                     log_dir=self.directory / "logs" / "stage2", stage="stage2")
        if self.start_epoch > 1:
            self.logger.restore_history(self.history)
        self.logger.log(f"stage2 heads={self.names} base=eval/no_grad，逐 head 独立优化，损失求和")
        if restored is not None:
            restore_random_state(restored["rng"])
        probe_class = f"{type(task.probe_model).__module__}.{type(task.probe_model).__qualname__}"
        self.metadata = {}
        for name in self.names:
            module = probe_head_module(task.probe_model, task.kind, name)
            dimension = task.probe_model.input_channels if task.kind == "crm" else module.in_channels
            self.metadata[name] = {"artifact_kind": "probe_head", "head_name": name, "head_class": probe_class,
                                   "kind": task.kind, "input_dim": dimension,
                                   "base_checkpoint_sha256": base_artifact["sha256"]}

    def _objective(self, batch, forward, synchronize=True):
        """执行当前 Task 并为错误补齐阶段和样本身份。"""
        try:
            result = forward(batch)
            losses, waveforms = self.task.objective(result, batch)
            if set(losses) != set(self.names):
                raise ValueError("Probe 损失未覆盖全部 head")
            values = torch.cat(list(losses.values()))
            if synchronize:
                require_finite(values, self.device, f"Probe 样本={batch['sample_id']}")
            elif not torch.isfinite(values).all():
                raise FloatingPointError(f"Probe 验证损失非有限，样本={batch['sample_id']}")
            return losses, waveforms
        except (RuntimeError, ValueError, FloatingPointError) as error:
            raise RuntimeError(f"stage2 样本={batch['sample_id']}：{error}") from error

    def _train_epoch(self, epoch):
        """共享一次冻结底座前向，对全部 head 的平均 MSE 求和反传。"""
        self.train_loader.dataset.set_epoch(epoch)
        self.sampler.set_epoch(epoch)
        self.wrapped.train()
        totals, count = {name: 0.0 for name in self.names}, 0
        norms, lrs = {name: 0.0 for name in self.names}, {}
        for optimizer in self.optimizers.values():
            optimizer.zero_grad(set_to_none=True)
        clipped_updates, completed_updates = 0, 0
        first_head = self.names[0]
        scheduler = self.schedulers[first_head]
        total_steps = len(self.train_loader)
        started = time.perf_counter()

        def show_progress(step):
            """同步更新一次按一次计数，显示各 head 中最大的裁剪前范数。"""
            if self.rank != 0:
                return
            elapsed = time.perf_counter() - started
            self.logger.progress(
                epoch, self.trainer["epochs"], "stage2/train", step, total_steps,
                loss=sum(totals.values()) / count if count else None,
                lr=lrs.get(first_head, self.optimizers[first_head].param_groups[0]["lr"]),
                grad_norm=max(norms.values()) if completed_updates else None,
                clip_rate=100.0 * clipped_updates / completed_updates if completed_updates else None,
                updates=scheduler.completed_updates, total_updates=scheduler.total_updates,
                throughput=count * self.world_size / max(elapsed, 1e-6),
                memory_mb=torch.cuda.max_memory_allocated(self.device) / 2**20 if self.device.type == "cuda" else 0,
                elapsed_seconds=elapsed, force=step in (0, total_steps),
            )

        show_progress(0)
        for step, raw in enumerate(self.train_loader, 1):
            if not self._first_batch_reported:
                first_batch_event(time.perf_counter() - started, self.rank)
                self._first_batch_reported = True
            batch = to_device(raw, self.device)
            update = step % self.accumulation == 0
            context = self.wrapped.no_sync() if self.world_size > 1 and not update else contextlib.nullcontext()
            with context:
                losses, _ = self._objective(batch, self.wrapped)
                (sum(value.mean() for value in losses.values()) / self.accumulation).backward()
            for name in self.names:
                totals[name] += losses[name].detach().double().sum().item()
                if update:
                    module = probe_head_module(self.task.probe_model, self.task.kind, name)
                    norm = torch.nn.utils.clip_grad_norm_(module.parameters(), self.trainer["clip_grad_norm"])
                    require_finite(norm, self.device, f"Probe {name} 梯度")
                    norms[name] = float(norm)
                    lrs[name] = self.optimizers[name].param_groups[0]["lr"]
                    self.optimizers[name].step()
                    self.optimizers[name].zero_grad(set_to_none=True)
                    self.schedulers[name].step_update()
            count += len(batch["sample_id"])
            if update:
                completed_updates += 1
                clipped_updates += max(norms.values()) > self.trainer["clip_grad_norm"]
            if step % self.runtime["log_interval"] == 0 or step == total_steps:
                show_progress(step)
        merged = gather_objects((totals, count))
        total_count = sum(item[1] for item in merged)
        return {name: {"train_mse": sum(item[0][name] for item in merged) / total_count,
                       "lr": lrs[name], "grad_norm": norms[name]} for name in self.names}, total_count

    @torch.no_grad()
    def _validate_epoch(self, epoch):
        """按真实 mixture 等权统计每个 head 的原生 MSE，不引入伪目标轴。"""
        self.task.eval()
        synchronize_buffers(self.task)
        self.valid_loader.dataset.set_epoch(0)
        records = []
        started = time.perf_counter()
        total = len(self.valid_loader.dataset)
        batches = iter(self.valid_loader)
        with ValidationProgress(self.logger, epoch, self.trainer["epochs"], "stage2/valid", total,
                                self.rank, self.runtime["log_interval"], started) as progress:
            for raw in batches:
                batch = to_device(raw, self.device)
                losses, _ = self._objective(batch, self.task, synchronize=False)
                rows = [{"sample_id": sample_id, **{name: float(losses[name][index]) for name in self.names}}
                        for index, sample_id in enumerate(batch["sample_id"])]
                records.extend(rows)
                progress.report(len(rows), sum(sum(row[name] for name in self.names) for row in rows))
            records = [row for part in gather_objects(records) for row in part]
            if len(records) != total or len({row["sample_id"] for row in records}) != len(records):
                raise ValueError("Probe 验证出现重复或遗漏")
            records.sort(key=lambda row: row["sample_id"])
            scores = {name: sum(row[name] for row in records) / len(records) for name in self.names}
            progress.finish(len(records), sum(scores.values()) * len(records))
        return scores, len(records)

    def _rank_state(self):
        """保存 rank 随机流、Dataset、Sampler 和读取器状态。"""
        return {"rng": capture_random_state(), "loader_generators": [item.get_state() for item in self.generators],
                "train_dataset": self.train_loader.dataset.state_dict(), "valid_dataset": self.valid_loader.dataset.state_dict(),
                "sampler": self.sampler.state_dict()}

    def fit(self):
        """保存完整 epoch 后发布各 head 新 best，失败时保留最后完整进度。"""
        try:
            for epoch in range(self.start_epoch, self.trainer["epochs"] + 1):
                started = time.perf_counter()
                self.logger.start_epoch(self.history, started)
                heads, count = self._train_epoch(epoch)
                validation_started = time.perf_counter()
                scores, valid_count = self._validate_epoch(epoch)
                validation_seconds = time.perf_counter() - validation_started
                for name in self.names:
                    self.schedulers[name].step_epoch(scores[name])
                    heads[name].update(valid_mse=scores[name], updates=self.schedulers[name].completed_updates)
                record = {"epoch": epoch, "train_loss": sum(item["train_mse"] for item in heads.values()),
                          "valid_loss": sum(scores.values()), "heads": heads, "train_samples": count,
                          "validation_samples": valid_count, "train_seconds": validation_started - started,
                          "validation_seconds": validation_seconds, "epoch_seconds": time.perf_counter() - started}
                self.history.append(record)
                states = gather_objects(self._rank_state())
                state = {"optimizers": {name: value.state_dict() for name, value in self.optimizers.items()},
                         "schedulers": {name: value.state_dict() for name, value in self.schedulers.items()},
                         "history": self.history, "rank_states": states, "world_size": self.world_size,
                         "identity": self.identity, "execution_device": capture_execution_device(self.config, self.device.type == "cuda")}
                save_started = time.perf_counter()
                rankings = rank_zero_call(lambda: self.checkpoints.save_epoch(
                    epoch, self.base_artifact, self.task.probe_model.state_dict(), state, scores,
                    {name: probe_head_module(self.task.probe_model, self.task.kind, name).state_dict() for name in self.names}, self.metadata))
                self.logger.record_checkpoint_time(time.perf_counter() - save_started)
                self.logger.epoch(record, rankings)
        finally:
            self.logger.close()
