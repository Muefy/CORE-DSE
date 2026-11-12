"""统一保存完整训练记录，并按类别和优先级展示 TensorBoard 主要标量。"""

import csv
import json
import logging
import math
import os
import time
import uuid
from pathlib import Path

from utils.training.atomic_io import replace_file


# 仅映射展示标签，原始历史、CSV 和检查点继续使用训练字段。
_TENSORBOARD_LAYOUT_VERSION = 1
_TENSORBOARD_TAGS = {
    "valid_loss": "01_Loss/01_valid_loss",
    "train_loss": "01_Loss/02_train_loss",
    "si_sdr": "02_Quality/01_si_sdr",
    "pesq": "02_Quality/02_pesq",
    "lr": "04_Optimization/01_lr",
    "grad_norm": "04_Optimization/02_grad_norm",
    "epoch_seconds": "06_Timing/01_epoch_seconds",
    "train_seconds": "06_Timing/02_train_seconds",
    "validation_seconds": "06_Timing/03_validation_seconds",
}
_TENSORBOARD_HEADS = ("ce", "layer_1", "layer_2", "layer_3", "layer_4", "layer_5", "layer_6")
_TENSORBOARD_BREAKDOWNS = {"by_num_speakers": "01_num_speakers", "by_target_count": "02_target_count"}
_TENSORBOARD_GROUP_METRICS = ("loss", "si_sdr", "pesq")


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


class TrainingLogger:
    """仅在主进程显示进度并保存同源日志和逐轮指标。"""

    def __init__(
        self, experiment_dir, rank=0, tensorboard=False, log_interval=20, resume_epoch=None, log_dir=None
    ):
        """建立主进程日志和逐轮监督目标统计的写出状态。"""
        self.rank = int(rank)
        self.log_interval = max(1, int(log_interval))
        self.tensorboard_layout_version = _TENSORBOARD_LAYOUT_VERSION
        self.writer = None
        self.live = None
        self.console = None
        self.logger = None
        self.history = []
        self.history_fields = []
        self.phase_key = None
        self.phase_started = None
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
        try:
            from rich.console import Console
            from rich.live import Live

            self.console = Console(stderr=True)
            if self.console.is_terminal:
                self.live = Live(console=self.console, auto_refresh=False, transient=True)
                self.live.start(refresh=False)
        except ImportError:
            self.console = None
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
        if self.console is not None:
            self.console.print(text, markup=False, highlight=False)
        else:
            print(text, flush=True)

    def progress(self, epoch, epochs, phase, completed, total, **stats):
        """显示当前阶段进度、优化状态、吞吐和预计剩余时间。"""
        if self.rank != 0 or self.closed:
            return
        key = (int(epoch), str(phase))
        if key != self.phase_key:
            self.phase_key = key
            self.phase_started = time.monotonic()
        elapsed = float(stats.pop("elapsed_seconds", time.monotonic() - self.phase_started))
        eta = stats.pop("eta_seconds", elapsed * max(0, total - completed) / completed if completed else None)
        stats = _plain_value(stats)
        values = {
            "进度": f"{completed}/{total}",
            "耗时(s)": round(elapsed, 1),
            "剩余(s)": round(eta, 1) if eta is not None else "--",
            **stats,
        }
        if self.live is not None:
            from rich.table import Table

            table = Table(title=f"Epoch {epoch}/{epochs} · {phase}", expand=True)
            table.add_column("项目")
            table.add_column("数值")
            for name, value in values.items():
                table.add_row(str(name), _format_value(value))
            self.live.update(table, refresh=True)
        elif completed in (0, 1, total) or completed % self.log_interval == 0:
            detail = " | ".join(f"{name}={_format_value(value)}" for name, value in values.items())
            self.log(f"epoch={epoch}/{epochs} {phase} | {detail}")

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
        for key in ("train_loss", "valid_loss", "pesq", "si_sdr", "lr", "epoch_seconds"):
            if key in record:
                summary.append(f"{key}={_format_value(record[key])}")
        if rankings is not None:
            if "heads" in rankings:
                for name, item in rankings["heads"].items():
                    summary.append(f"{name}-MSE-best=epoch{item['epoch']}")
            else:
                for metric in ("loss", "pesq", "si_sdr"):
                    entries = rankings[metric]
                    summary.append(f"{metric}-best=epoch{entries[0]['epoch']}" if entries else f"{metric}-best=无")
        self.log(" | ".join(summary))
        self._write_tensorboard(record)

    def close(self):
        """释放动态终端、TensorBoard 及文件日志句柄。"""
        if self.closed:
            return
        if self.live is not None:
            self.live.stop()
        if self.writer is not None:
            self.writer.close()
        if self.logger is not None:
            for handler in list(self.logger.handlers):
                handler.flush()
                handler.close()
                self.logger.removeHandler(handler)
        self.closed = True
