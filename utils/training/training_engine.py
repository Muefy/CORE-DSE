"""执行公共训练循环和完整 epoch 恢复，分别汇总波形任务和声源定位的验证指标。"""

import contextlib
import hashlib
import time
from pathlib import Path

import torch
from utils.data.batch_adapter import to_device
from utils.data.data_contract import get_target_count
from utils.data.metadata_cache import prepared_csv_sha256, target_annotation_sha256
from utils.training.checkpoint_manager import CheckpointManager
from utils.training.automatic_evaluation import capture_execution_device
from utils.training.distributed_training import (
    gather_objects, rank_zero_call, require_finite, synchronize_buffers,
)
from utils.training.experiment_snapshot import (
    create_experiment, record_resume, report_queue_experiment, record_model_backend,
    validate_resume_code,
)
from utils.training.random_seed import capture_random_state, restore_random_state
from utils.training.training_logger import TrainingLogger
from utils.training.startup_logger import first_batch_event
from utils.training.validation_progress import ValidationProgress


def _dataset_identity(dataset, options):
    """用索引、选用的目标标注与读取规则辨别数据，允许音频根目录迁移。"""
    rules = {key: value for key, value in options.items() if key != "csv_path"}
    path = options["csv_path"]
    identity = {"class": f"{type(dataset).__module__}.{type(dataset).__qualname__}",
                "count": len(dataset), "rules": rules,
                "csv_sha256": prepared_csv_sha256(path) or hashlib.sha256(Path(path).read_bytes()).hexdigest()}
    if options.get("target_type") is not None:
        identity["annotations_sha256"] = target_annotation_sha256(path, options["target_type"])
    return identity


def _qualified_mean(records, key):
    """对完整且有限的样本指标求均值，任何额外失败使该榜无资格。"""
    eligible = [row for row in records if key != "pesq" or row["pesq_eligible"]]
    values = [row.get(key) for row in eligible]
    if not values or any(value is None or not torch.isfinite(torch.tensor(value)) for value in values):
        return None
    return sum(values) / len(values)


class TrainingEngine:
    """维护已组装训练组件的共享循环、实验记录与完整恢复状态。"""

    def __init__(self, config, task, wrapped_task, train_loader, valid_loader,
                 optimizer, scheduler, metrics, entry_path, rank=0, world_size=1,
                 device=torch.device("cpu"), stage=None, workflow_identity=None):
        """接收入口创建的对象，校验关联后初始化实验记录与恢复状态。"""
        self.config, self.rank, self.world_size, self.device = config, rank, world_size, device
        self._first_batch_reported = False
        self.trainer, self.runtime = config["trainer"], config["runtime"]
        self.localization = config["task"] == "localization_3d"
        self.task, self.wrapped = task, wrapped_task
        self.train_loader, self.valid_loader = train_loader, valid_loader
        self.train_dataset, self.valid_dataset = train_loader.dataset, valid_loader.dataset
        self.sampler = train_loader.batch_sampler
        self.optimizer, self.scheduler, self.metrics = optimizer, scheduler, metrics
        self.accumulation = self.trainer["global_batch_size"] // (world_size * self.trainer["micro_batch_size"])
        self.generators = [train_loader.generator, valid_loader.generator]
        if getattr(wrapped_task, "module", wrapped_task) is not task:
            raise ValueError("DDP 包装与任务对象必须指向同一实例")
        if self.accumulation < 1 or self.sampler.accumulation_steps != self.accumulation:
            raise ValueError("训练采样器与配置的梯度累积次数不一致")
        if any(generator is None for generator in self.generators):
            raise ValueError("训练和验证 DataLoader 均须提供独立的 generator")
        model_class = type(task.model)
        loss_class = task.loss_factory if self.localization else type(task.loss_function)
        self.identity = {
            "schema": 2, "model": f"{model_class.__module__}.{model_class.__qualname__}",
            "network_config": config["network_config"], "task": config["task"],
            "entry": Path(entry_path).name,
            "task_class": f"{type(task).__module__}.{type(task).__qualname__}",
            "loss_class": f"{loss_class.__module__}.{loss_class.__qualname__}", "loss": config["loss"],
            "optimizer": config["optimizer"], "scheduler": config["scheduler"],
            "seed": self.runtime["seed"], "deterministic": self.runtime["deterministic"],
            "global_batch_size": self.trainer["global_batch_size"], "epochs": self.trainer["epochs"],
            "samples_per_epoch": self.trainer["samples_per_epoch"],
            "clip_grad_norm": self.trainer["clip_grad_norm"],
            "train_dataset": _dataset_identity(self.train_dataset, config["train_dataset"]),
            "validation_dataset": _dataset_identity(self.valid_dataset, config["validation_dataset"]),
        }
        if self.localization:
            self.identity.update(array_geometry=config["array_geometry"], decoder=config["decoder"],
                                 metrics=config["metrics"], precision=self.trainer["precision"])
        if stage is not None:
            self.identity.update(stage=stage, workflow_identity=workflow_identity)
        resume = bool(self.runtime["resume_path"])
        self.experiment_dir = Path(rank_zero_call(
            lambda: str(create_experiment(config, entry_path, model_class, resume=resume))
        ))
        if not resume:
            rank_zero_call(lambda: report_queue_experiment(self.experiment_dir))
        checkpoint_dir = self.experiment_dir / "checkpoints" / stage if stage else None
        self.checkpoints = CheckpointManager(
            self.experiment_dir, keep_top_k=self.trainer["keep_top_k"], checkpoint_dir=checkpoint_dir,
            total_epochs=self.trainer["epochs"], task=config["task"],
            checkpoint_interval_ratio=self.trainer.get("checkpoint_interval_ratio", 0.1),
        )
        if stage is not None:
            resume = self.checkpoints.progress_path.is_file()
        self.history, self.start_epoch = [], 1
        restored_state = None
        if resume:
            rank_zero_call(lambda: validate_resume_code(self.experiment_dir, Path(entry_path).resolve().parent))
            progress = torch.load(self.checkpoints.progress_path,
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
            if stage is None:
                rank_zero_call(lambda: record_resume(self.experiment_dir, config))
            rank_zero_call(lambda: report_queue_experiment(self.experiment_dir))
        else:
            rank_zero_call(lambda: validate_resume_code(self.experiment_dir, Path(entry_path).resolve().parent))
        self.logger = TrainingLogger(self.experiment_dir, rank=rank, tensorboard=self.runtime["tensorboard"],
                                     resume_epoch=self.start_epoch - 1 if resume else None,
                                     log_dir=self.experiment_dir / "logs" / stage if stage else None, stage=stage)
        if resume:
            rank_zero_call(lambda: self.logger.restore_history(self.history))
        self.logger.log(f"network={config['network']} model={model_class.__module__}.{model_class.__qualname__} "
                        f"task={config['task']} device={device} world_size={world_size} "
                        f"global batch size={self.trainer['global_batch_size']} 累积={self.accumulation}")
        self.logger.log(f"实验说明：\n{config['exp_info']}")
        backend = getattr(self.task.model, "runtime_backend", {})
        rank_zero_call(lambda: record_model_backend(self.experiment_dir, backend))
        if backend:
            self.logger.log(f"模型实际后端：{backend}")
        if resume:
            self.logger.log(f"从完整epoch={self.start_epoch - 1}恢复，源码及原始配置保持冻结")
            if progress["world_size"] != world_size:
                self.logger.log("GPU/进程拓扑已改变，保持global batch size与调度进度，重新建立各rank随机流")
        if restored_state is not None:
            restore_random_state(restored_state["rng"])

    def _train_epoch(self, epoch):
        """按固定global batch累积梯度并按实际mixture 数统计损失。"""
        self.train_dataset.set_epoch(epoch)
        self.sampler.set_epoch(epoch)
        self.wrapped.train()
        self.optimizer.zero_grad(set_to_none=True)
        total_loss, count, targets = 0.0, 0, 0
        gradient_norm, used_lr = None, self.optimizer.param_groups[0]["lr"]
        clipped_updates, completed_updates = 0, 0
        total_steps = len(self.train_loader)
        started = time.perf_counter()

        def show_progress(step):
            """按训练 step 展示最新的优化和梯度裁剪统计。"""
            if self.rank != 0:
                return
            elapsed = time.perf_counter() - started
            self.logger.progress(
                epoch, self.trainer["epochs"], "train", step, total_steps,
                loss=total_loss / count if count else None, lr=used_lr, grad_norm=gradient_norm,
                clip_rate=100.0 * clipped_updates / completed_updates if completed_updates else None,
                updates=self.scheduler.completed_updates, total_updates=self.scheduler.total_updates,
                throughput=count * self.world_size / max(elapsed, 1e-6),
                memory_mb=torch.cuda.max_memory_allocated(self.device) / 2**20 if self.device.type == "cuda" else 0,
                elapsed_seconds=elapsed, force=step in (0, total_steps),
            )

        show_progress(0)
        for step, batch in enumerate(self.train_loader, 1):
            if not self._first_batch_reported:
                first_batch_event(time.perf_counter() - started, self.rank)
                self._first_batch_reported = True
            batch = to_device(batch, self.device)
            update = step % self.accumulation == 0
            context = self.wrapped.no_sync() if self.world_size > 1 and not update else contextlib.nullcontext()
            with context:
                losses, _ = self._forward_objective(batch, self.wrapped, f"训练epoch={epoch}")
                require_finite(losses, self.device, f"训练epoch={epoch},样本={batch['sample_id']}")
                (losses.mean() / self.accumulation).backward()
            total_loss += losses.detach().double().sum().item()
            count += len(losses)
            targets += int(batch["count"].sum()) if self.localization else len(losses) * get_target_count(batch)
            if update:
                norm = torch.nn.utils.clip_grad_norm_(self.task.model.parameters(), self.trainer["clip_grad_norm"])
                require_finite(norm, self.device, f"梯度epoch={epoch}")
                gradient_norm = float(norm)
                used_lr = self.optimizer.param_groups[0]["lr"]
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step_update()
                completed_updates += 1
                clipped_updates += gradient_norm > self.trainer["clip_grad_norm"]
            if step % self.runtime["log_interval"] == 0 or step == total_steps:
                show_progress(step)
        totals = gather_objects((total_loss, count, targets))
        loss = sum(row[0] for row in totals) / sum(row[1] for row in totals)
        target_key = "train_sources" if self.localization else "train_target_queries"
        return {"train_loss": loss, "lr": used_lr, "grad_norm": gradient_norm,
                "train_samples": sum(row[1] for row in totals),
                target_key: sum(row[2] for row in totals),
                "dropped_samples": self.sampler.dropped_count,
                "train_seconds": time.perf_counter() - started}

    @torch.no_grad()
    def _validate_epoch(self, epoch):
        """无重复验证，盲分离的损失与指标分别使用训练损失和 SI-SDR 配对。"""
        self.task.eval()
        # 定位模板由各卡按同一几何独立生成，只需同步模型缓冲区。
        synchronize_buffers(self.task.model if self.localization else self.task)
        self.valid_dataset.set_epoch(0)
        records = []
        started = time.perf_counter()
        batches = iter(self.valid_loader)
        with ValidationProgress(self.logger, epoch, self.trainer["epochs"], "valid", len(self.valid_dataset),
                                self.rank, self.runtime["log_interval"], started) as progress:
            for batch in batches:
                batch = to_device(batch, self.device)
                match_sources = self.config["task"] == "separation"
                losses, aligned = self._forward_objective(
                    batch, self.task, f"验证epoch={epoch}", return_prediction=match_sources,
                )
                if not torch.isfinite(losses).all():
                    raise FloatingPointError(f"验证loss非有限，样本={batch['sample_id']}")
                if self.localization:
                    rows = self.task.validation_rows(aligned, batch, self.metrics)
                else:
                    metric_options = {"match_sources": True} if match_sources else {}
                    rows = self.metrics.evaluate(aligned, batch, **metric_options)
                for row, loss in zip(rows, losses.cpu().tolist()):
                    row["loss"] = loss
                records.extend(rows)
                progress.report(len(rows), sum(row["loss"] for row in rows))
            records = [row for group in gather_objects(records) for row in group]
            if len(records) != len(self.valid_dataset) or len({row["sample_id"] for row in records}) != len(records):
                raise ValueError("验证样本出现重复或遗漏")
            progress.finish(len(records), sum(row["loss"] for row in records))
        records.sort(key=lambda row: row["sample_id"])
        if self.localization:
            scores, groups = self.task.validation_scores(records, self.metrics)
            return scores, {"validation_samples": len(records), **groups,
                            "validation_seconds": time.perf_counter() - started}
        for row in records:
            if row.get("pesq_failure"):
                self.logger.log(f"PESQ sample_id={row['sample_id']} eligible={row['pesq_eligible']}：{row['pesq_failure']}", level="WARNING")
            if row.get("si_sdr_failure"):
                self.logger.log(f"SI-SDR sample_id={row['sample_id']}：{row['si_sdr_failure']}", level="WARNING")
        scores = {"loss": _qualified_mean(records, "loss"),
                  "pesq": _qualified_mean(records, "pesq"), "si_sdr": _qualified_mean(records, "si_sdr")}
        groups = {}
        for target_count in sorted({row["target_count"] for row in records}):
            subset = [row for row in records if row["target_count"] == target_count]
            groups[str(target_count)] = {"count": len(subset), **{key: _qualified_mean(subset, key) for key in scores}}
        scene_groups = {}
        for scene in sorted({str(row["num_speakers"]) if row["num_speakers"] is not None else "unknown" for row in records}):
            subset = [row for row in records if (str(row["num_speakers"]) if row["num_speakers"] is not None else "unknown") == scene]
            scene_groups[scene] = {"count": len(subset), **{key: _qualified_mean(subset, key) for key in scores}}
        return scores, {"validation_samples": len(records), "by_target_count": groups,
                        "by_num_speakers": scene_groups,
                        "validation_target_queries": sum(row["target_count"] for row in records),
                        "pesq_eligible_samples": sum(row["pesq_eligible"] for row in records),
                        "validation_seconds": time.perf_counter() - started}

    def _forward_objective(self, batch, forward, phase, *, return_prediction=False):
        """计算任务损失，可保留原始输出供指标独立配对，并补齐错误定位信息。"""
        try:
            prediction = forward(batch)
            losses, aligned = self.task.objective(prediction, batch)
            return losses, prediction if return_prediction else aligned
        except (RuntimeError, ValueError, FloatingPointError) as error:
            model = type(self.task.model)
            raise RuntimeError(
                f"{phase}，模型={model.__module__}.{model.__qualname__}，"
                f"样本={batch['sample_id']}：{error}"
            ) from error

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
                self.logger.start_epoch(self.history, started)
                training = self._train_epoch(epoch)
                scores, validation = self._validate_epoch(epoch)
                self.scheduler.step_epoch(scores["loss"])
                record = {"epoch": epoch, **training, "valid_loss": scores["loss"],
                          **{key: value for key, value in scores.items() if key != "loss"}, **validation,
                          "updates": self.scheduler.completed_updates,
                          "epoch_seconds": time.perf_counter() - started}
                self.history.append(record)
                rank_states = gather_objects(self._rank_state())
                state = {"optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict(),
                         "history": self.history, "identity": self.identity, "world_size": self.world_size,
                         "rank_states": rank_states, "updates": self.scheduler.completed_updates,
                         "execution_device": capture_execution_device(
                             self.config, self.device.type == "cuda"
                         )}
                save_started = time.perf_counter()
                rankings = rank_zero_call(lambda: self.checkpoints.save_epoch(
                    epoch, self.task.model.state_dict(), state, scores,
                    metadata={"network": self.config["network"], "network_config": self.config["network_config"],
                              "model_class": f"{type(self.task.model).__module__}.{type(self.task.model).__qualname__}",
                              "task": self.config["task"]},
                ))
                self.logger.record_checkpoint_time(time.perf_counter() - save_started)
                self.logger.epoch(record, rankings=rankings)
        except Exception as error:
            self.logger.log(f"训练失败：{type(error).__name__}: {error}", level="ERROR")
            raise
        finally:
            self.logger.close()
