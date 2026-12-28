"""统一展示训练进度、保存完整历史，并按类别和优先级记录 TensorBoard 标量。"""

import csv
import json
import logging
import math
import os
import time
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path
from statistics import median

from utils.runtime.progress_display import ProgressDisplay, completion_time, duration_hms, phase_fields

from utils.training.atomic_io import replace_file


# 仅映射展示标签，原始历史、CSV 和检查点继续使用训练字段。
_TENSORBOARD_LAYOUT_VERSION = 1
_TENSORBOARD_TAGS = {
    "valid_loss": "01_Loss/01_valid_loss",
    "train_loss": "01_Loss/02_train_loss",
    "si_sdr": "02_Quality/01_si_sdr",
    "pesq": "02_Quality/02_pesq",
    "f1_5deg": "02_Localization/01_f1_5deg",
    "recall_5deg": "02_Localization/02_recall_5deg",
    "precision_5deg": "02_Localization/03_precision_5deg",
    "mae_matched_5deg": "02_Localization/04_mae_matched_5deg",
    "mae_unthresholded_deg": "02_Localization/05_mae_unthresholded_deg",
    "mdr": "02_Localization/06_mdr",
    "far": "02_Localization/07_far",
    "lr": "04_Optimization/01_lr",
    "grad_norm": "04_Optimization/02_grad_norm",
    "epoch_seconds": "06_Timing/01_epoch_seconds",
    "train_seconds": "06_Timing/02_train_seconds",
    "validation_seconds": "06_Timing/03_validation_seconds",
}
_TENSORBOARD_HEADS = ("ce", "layer_1", "layer_2", "layer_3", "layer_4", "layer_5", "layer_6")
_TENSORBOARD_BREAKDOWNS = {"by_num_speakers": "01_num_speakers", "by_target_count": "02_target_count"}
_TENSORBOARD_GROUP_METRICS = ("loss", "si_sdr", "pesq", "f1_5deg", "mae_unthresholded_deg")


def _plain_value(value):
    """将张量和嵌套指标转换为日志可序列化的普通值。"""
    if isinstance(value, dict):
        return {str(key): _plain_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_value(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, RuntimeError):
            return str(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _format_value(value):
    """用紧凑可读形式显示终端指标。"""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _numeric_items(record, prefix=""):
    """展开嵌套字典中的有限标量供 TensorBoard 统一写入。"""
    for key, value in record.items():
        name = f"{prefix}/{key}" if prefix else str(key)
        if isinstance(value, dict):
            yield from _numeric_items(value, name)
        elif isinstance(value, (float, int)) and not isinstance(value, bool):
            if math.isfinite(float(value)):
                yield name, value


def _tensorboard_tag(name, probe=False):
    """将白名单指标映射为稳定分组标签，忽略计数和未识别字段。"""
    if name in _TENSORBOARD_TAGS:
        tag = _TENSORBOARD_TAGS[name]
        if probe and name in {"valid_loss", "train_loss"}:
            tag = tag.replace("valid_loss", "valid_mse_total").replace("train_loss", "train_mse_total")
        return tag
    if name.startswith(("f1_", "recall_", "precision_")) and name.endswith("deg"):
        return f"02_Localization/08_tolerance/{name}"
    parts = name.split("/")
    if len(parts) != 3:
        return None
    group, identity, metric = parts
    if group == "heads" and identity in _TENSORBOARD_HEADS:
        head = f"{_TENSORBOARD_HEADS.index(identity) + 1:02d}_{identity}"
        if metric in {"valid_mse", "train_mse"}:
            priority = "01" if metric == "valid_mse" else "02"
            return f"03_Probe/{head}/{priority}_{metric}"
        if metric in {"lr", "grad_norm"}:
            priority = "01" if metric == "lr" else "02"
            return f"04_Optimization/03_heads/{head}/{priority}_{metric}"
    if group in _TENSORBOARD_BREAKDOWNS and metric in _TENSORBOARD_GROUP_METRICS:
        if identity == "unknown":
            label = "unknown"
        elif identity.isdecimal() and int(identity) > 0 and str(int(identity)) == identity:
            label = f"{int(identity):04d}"
        else:
            return None
        priority = _TENSORBOARD_GROUP_METRICS.index(metric) + 1
        return f"05_Breakdown/{_TENSORBOARD_BREAKDOWNS[group]}/{label}/{priority:02d}_{metric}"
    return None


def _tensorboard_items(record):
    """筛选有限的主要指标并按标签优先级排序，不修改完整训练记录。"""
    probe = isinstance(record.get("heads"), dict)
    selected = []
    for name, value in _numeric_items(record):
        tag = _tensorboard_tag(name, probe)
        if tag is not None:
            selected.append((tag, value))
    return sorted(selected)


def _tensorboard_layout_version(experiment_dir):
    """按实验冻结的布局版本写入标签，旧快照缺省沿用原始标签。"""
    path = Path(experiment_dir) / "codes" / "experiment_info.json"
    if not path.is_file():
        return _TENSORBOARD_LAYOUT_VERSION
    information = json.loads(path.read_text(encoding="utf-8"))
    version = information.get("tensorboard_layout_version", 0)
    if type(version) is not int or version not in {0, _TENSORBOARD_LAYOUT_VERSION}:
        raise ValueError(f"不支持的 TensorBoard 布局版本：{version!r}")
    return version


def _median_seconds(records, key):
    """从最近五轮已确认的耗时中取中位数。"""
    durations = [row[key] for row in records[-5:] if row.get(key) is not None]
    return median(durations) if durations else None


def _metric_text(value, decimals, unit=""):
    """用固定精度显示逐轮指标，保留缺失值占位。"""
    return f"{value:.{decimals}f}{unit}" if value is not None else "--"


def _console_epoch_summary(record, rankings):
    """返回一轮简洁摘要及本轮刷新的榜首指标。"""
    epoch = record["epoch"]
    probe = "heads" in record
    parts = [f"第 {epoch} 轮完成", f"耗时 {_metric_text(record.get('epoch_seconds'), 1, ' s')}"]
    metrics = [
        ("train_loss", "训练 MSE 合计" if probe else "训练 loss", 4, ""),
        ("valid_loss", "验证 MSE 合计" if probe else "验证 loss", 4, ""),
        ("pesq", "PESQ", 3, ""),
        ("si_sdr", "SI-SDR", 2, " dB"),
        ("f1_5deg", "F1@5°", 4, ""),
        ("mae_matched_5deg", "命中 MAE@5°", 2, "°"),
        ("mae_unthresholded_deg", "无门限 MAE", 2, "°"),
    ]
    parts.extend(f"{label} {_metric_text(record[key], decimals, unit)}"
                 for key, label, decimals, unit in metrics if key in record)
    lines = ["  ".join(parts)]
    if rankings is not None:
        if "heads" in rankings:
            best = [(f"{name} MSE", item, "mse", 4, "") for name, item in rankings["heads"].items()]
        else:
            best = []
            for key, label, decimals, unit in (("loss", "验证 loss", 4, ""), *metrics[2:]):
                if key not in rankings:
                    continue
                entries = rankings[key]
                best.append((label, entries[0] if entries else None, "score", decimals, unit))
        refreshed = [
            f"{label} {_metric_text(item[key], decimals, unit)}"
            for label, item, key, decimals, unit in best
            if item is not None and item["epoch"] == epoch
        ]
        if refreshed:
            lines.append("指标刷新  " + "  ".join(refreshed))
    lines.append("─" * 32)
    return "\n".join(lines)


class TrainingLogger:
    """仅在主进程显示进度并保存同源日志和逐轮指标。"""

    def __init__(
        self, experiment_dir, rank=0, tensorboard=False, log_interval=5, resume_epoch=None,
        log_dir=None, stage=None
    ):
        """建立主进程日志和逐轮监督目标统计的写出状态。"""
        self.rank = int(rank)
        self.log_interval = max(1, int(log_interval))
        self.tensorboard_layout_version = _TENSORBOARD_LAYOUT_VERSION
        self.stage = stage
        self.writer = None
        self.display = None
        self.logger = None
        self.history = []
        self.history_fields = []
        self.epoch_started = None
        self.confirmed_seconds = 0.0
        self.epoch_estimate = None
        self.validation_estimate = None
        self.checkpoint_times = deque(maxlen=5)
        self.closed = False
        if self.rank != 0:
            return
        if tensorboard:
            self.tensorboard_layout_version = _tensorboard_layout_version(experiment_dir)
        self.directory = Path(log_dir).resolve() if log_dir is not None else Path(experiment_dir).resolve() / "logs"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.history_path = self.directory / "history.csv"
        self.logger = logging.getLogger(f"core_dse.training.{uuid.uuid4().hex}")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        handler = logging.FileHandler(self.directory / "train.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        self.logger.addHandler(handler)
        if self.history_path.is_file():
            with self.history_path.open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                self.history_fields = list(reader.fieldnames or [])
                self.history = list(reader)
        self.display = ProgressDisplay()
        if tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            writer_options = {"log_dir": str(self.directory / "tensorboard")}
            if resume_epoch is not None:
                if int(resume_epoch) < 0:
                    raise ValueError("resume_epoch 必须为非负整数")
                writer_options["purge_step"] = int(resume_epoch)
            self.writer = SummaryWriter(**writer_options)

    def log(self, message, level="INFO"):
        """同步记录文件日志与主进程终端消息。"""
        if self.rank != 0 or self.closed:
            return
        text = str(message)
        severity = getattr(logging, str(level).upper(), logging.INFO)
        self.logger.log(severity, text)
        self.display.message(text)

    def start_epoch(self, history, started):
        """从断点确认的轮次接续累计时间，并更新剩余时间估算。"""
        if self.rank != 0 or self.closed:
            return
        self.epoch_started = started
        self.confirmed_seconds = sum(row.get("epoch_seconds", 0.0) for row in history)
        self.epoch_estimate = _median_seconds(history, "epoch_seconds")
        self.validation_estimate = _median_seconds(history, "validation_seconds")

    def record_checkpoint_time(self, seconds):
        """保留近期断点保存耗时，用于估算最后一轮结束时间。"""
        if self.rank == 0 and not self.closed:
            self.checkpoint_times.append(seconds)

    def progress(self, epoch, epochs, phase, completed, total, **stats):
        """显示当前环节进度、训练计时及优化状态。"""
        if self.rank != 0 or self.closed:
            return
        elapsed = stats.pop("elapsed_seconds", 0.0)
        eta = stats.pop("eta_seconds", None)
        if eta is None and completed:
            eta = elapsed * max(0, total - completed) / completed
        epoch_elapsed = max(0.0, time.perf_counter() - self.epoch_started) if self.epoch_started is not None else elapsed
        training = phase.endswith("train")
        remaining = None
        if eta is not None and self.epoch_estimate is not None:
            current = eta
            if training:
                validation = self.validation_estimate
                if validation is None:
                    validation = max(0.0, self.epoch_estimate - epoch_elapsed - eta)
                current += validation
            pending_epochs = epochs - epoch
            checkpoint = median(self.checkpoint_times) if self.checkpoint_times else 0.0
            remaining = current + pending_epochs * self.epoch_estimate + (pending_epochs + 1) * checkpoint
        now = datetime.now()
        fields = phase_fields(completed, total, elapsed, now=now, eta_seconds=eta, epoch_time=True)
        fields.update({
            "累计训练耗时(时:分:秒)": duration_hms(self.confirmed_seconds + epoch_elapsed),
            "预计剩余时间(时:分:秒)": duration_hms(remaining) if remaining is not None else "估算中",
            "预计完成时间": completion_time(now, remaining),
        })
        for key, label in (("loss", "loss"), ("lr", "学习率"),
                           ("grad_norm", "裁剪前梯度范数")):
            if key in stats:
                fields[label] = stats[key]
        if "clip_rate" in stats:
            rate = stats["clip_rate"]
            fields["本轮裁剪触发率(%)"] = f"{rate:.1f}" if rate is not None else "--"
        if "updates" in stats:
            total_updates = stats.get("total_updates")
            fields["更新进度"] = f"{stats['updates']}/{total_updates}" if total_updates is not None else stats["updates"]
        if "throughput" in stats:
            fields["训练速度(samples/s)"] = stats["throughput"]
        if "memory_mb" in stats:
            fields["峰值显存(MiB)"] = stats["memory_mb"]
        title = f"第 {epoch}/{epochs} 轮 · {'训练' if training else '验证'}"
        stage = {"stage1": "底座", "stage2": "探针"}.get(self.stage)
        if stage is not None:
            title = f"{stage} · {title}"
        self.display.show(title, fields, force=stats.get("force", False) or completed in (0, total))

    def _write_history(self):
        """原子重写小型逐轮指标表，支持续训时增加字段。"""
        temporary = self.history_path.with_name(f".history.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("x", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=self.history_fields)
                writer.writeheader()
                writer.writerows(self.history)
                stream.flush()
                os.fsync(stream.fileno())
            replace_file(temporary, self.history_path)
        finally:
            if temporary.exists():
                temporary.unlink()

    def truncate_after(self, epoch):
        """续训时移除晚于已确认完整进度的逐轮指标。"""
        if self.rank != 0 or self.closed:
            return
        self.history = [
            record for record in self.history
            if int(record.get("epoch", 0)) <= int(epoch)
        ]
        if self.history_path.exists():
            self._write_history()

    def _history_row(self, record):
        """将逐轮原始记录转换为统一的 CSV 行。"""
        record = _plain_value(record)
        if "epoch" not in record:
            raise ValueError("逐轮日志必须包含 epoch")
        row = {
            key: (
                json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
                if isinstance(value, (dict, list)) else value
            )
            for key, value in record.items()
        }
        row["epoch"] = int(record["epoch"])
        return row

    def _write_tensorboard(self, record):
        """按稳定的分类标签写入主要标量，完整逐轮字段仍保留在历史中。"""
        if self.writer is None:
            return
        record = _plain_value(record)
        epoch = int(record["epoch"])
        items = _tensorboard_items(record) if self.tensorboard_layout_version else (
            (name, value) for name, value in _numeric_items(record) if name != "epoch"
        )
        for name, value in items:
            self.writer.add_scalar(name, value, epoch)
        self.writer.flush()

    def restore_history(self, records):
        """按完整进度一次性重建 CSV，并补写最后确认 epoch 的标量。"""
        if self.rank != 0 or self.closed:
            return
        confirmed = {}
        for record in records:
            original = _plain_value(record)
            row = self._history_row(original)
            confirmed[row["epoch"]] = (original, row)
        self.history = []
        self.history_fields = []
        for epoch in sorted(confirmed):
            row = confirmed[epoch][1]
            self.history.append(row)
            for key in row:
                if key not in self.history_fields:
                    self.history_fields.append(key)
        if not self.history_fields:
            self.history_fields = ["epoch"]
        self._write_history()
        if confirmed:
            self._write_tensorboard(confirmed[max(confirmed)][0])

    def epoch(self, record, rankings=None):
        """将同一份逐轮统计写入 CSV、摘要日志和可选 TensorBoard。"""
        if self.rank != 0 or self.closed:
            return
        record = _plain_value(record)
        row = self._history_row(record)
        epoch = row["epoch"]
        self.history = [item for item in self.history if int(item["epoch"]) != epoch]
        self.history.append(row)
        self.history.sort(key=lambda item: int(item["epoch"]))
        for key in row:
            if key not in self.history_fields:
                self.history_fields.append(key)
        self._write_history()
        summary = [f"epoch={epoch}"]
        for key in ("train_loss", "valid_loss", "pesq", "si_sdr", "f1_5deg", "mae_matched_5deg",
                    "mae_unthresholded_deg", "lr", "epoch_seconds"):
            if key in record:
                summary.append(f"{key}={_format_value(record[key])}")
        if rankings is not None:
            if "heads" in rankings:
                for name, item in rankings["heads"].items():
                    summary.append(f"{name}-MSE-best=epoch{item['epoch']}")
            else:
                for metric in ("loss", "pesq", "si_sdr", "f1_5deg"):
                    if metric not in rankings:
                        continue
                    entries = rankings[metric]
                    summary.append(f"{metric}-best=epoch{entries[0]['epoch']}" if entries else f"{metric}-best=无")
        self.logger.info(" | ".join(summary))
        self.display.close()
        self.display.message(_console_epoch_summary(record, rankings))
        self._write_tensorboard(record)

    def close(self):
        """释放动态终端、TensorBoard 及文件日志句柄。"""
        if self.closed:
            return
        if self.display is not None:
            self.display.close()
        if self.writer is not None:
            self.writer.close()
        if self.logger is not None:
            for handler in list(self.logger.handlers):
                handler.flush()
                handler.close()
                self.logger.removeHandler(handler)
        self.closed = True
