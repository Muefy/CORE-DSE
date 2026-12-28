"""按任务保留各指标榜单、周期权重与完整进度，标记当前 LOSS-best。"""

import copy
import json
import math
import os
import re
import shutil
import uuid
from fractions import Fraction
from pathlib import Path

from utils.training.atomic_io import replace_file, read_json

import torch


METRICS = ("loss", "pesq", "si_sdr")
LOCALIZATION_METRICS = ("loss", "f1_5deg")
WEIGHT_PATTERN = re.compile(r"(?:best_)?model_epoch_(\d+)\.tar")
TEMPORARY_PATTERN = re.compile(
    r"\.(?:progress\.tar|rankings\.json|(?:best_)?model_epoch_\d+\.tar)\.[0-9a-f]{32}\.tmp"
)


def _atomic_torch_save(payload, destination):
    """先写同目录临时文件，再原子替换目标断点。"""
    destination = Path(destination)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        replace_file(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_json_save(payload, destination):
    """以 UTF-8 原子发布可读排名清单。"""
    destination = Path(destination)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        replace_file(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_copy_weight(source, destination):
    """准备新的候选文件名，提交进度前保留旧名称可供完整恢复。"""
    destination = Path(destination)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        with Path(source).open("rb") as reader, temporary.open("xb") as writer:
            shutil.copyfileobj(reader, writer)
            writer.flush()
            os.fsync(writer.fileno())
        replace_file(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def _weight_path(directory, filename):
    """校验权重池文件名和解析路径，禁止越过当前检查点目录。"""
    directory = Path(directory).resolve()
    if Path(filename).name != filename or not WEIGHT_PATTERN.fullmatch(filename):
        raise ValueError(f"非法排名权重文件名：{filename}")
    result = directory / filename
    if result.is_symlink() or result.resolve().parent != directory:
        raise ValueError(f"权重路径超出当前检查点目录：{result}")
    return result


def _empty_rankings(task=None):
    """语音保留原三榜，定位按验证损失和 F1@5° 分榜。"""
    metrics = LOCALIZATION_METRICS if task == "localization_3d" else METRICS
    return {**{metric: [] for metric in metrics}, "periodic": [], "best": None, "updated_epoch": 0}


def _weight_entries(rankings):
    """遍历共享权重池的全部引用，兼容旧断点没有周期权重的情况。"""
    for name in (*METRICS, "f1_5deg", "periodic"):
        yield from rankings.get(name, [])


class CheckpointManager:
    """管理每项指标前 K 名、周期权重及最新完整训练状态。"""

    def __init__(self, experiment_dir, keep_top_k=3, checkpoint_dir=None, *, total_epochs=None,
                 checkpoint_interval_ratio=0.1, task=None):
        """按总轮次比例向上取整生成周期轮次，始终包含最后一轮，仅读取时可省略总轮次。"""
        self.experiment_dir = Path(experiment_dir).resolve()
        root = self.experiment_dir / "checkpoints"
        selected = Path(checkpoint_dir).expanduser() if checkpoint_dir is not None else root
        if not selected.is_absolute():
            selected = self.experiment_dir / selected
        if root.is_symlink() or selected.is_symlink():
            raise ValueError("checkpoints 不能为符号链接")
        self.directory = selected.resolve()
        if not self.directory.is_relative_to(root.resolve()):
            raise ValueError("阶段检查点目录必须位于当前实验 checkpoints 内")
        self.directory.mkdir(parents=True, exist_ok=True)
        self.keep_top_k = keep_top_k
        if type(keep_top_k) is not int or keep_top_k < 1:
            raise ValueError("keep_top_k 必须为正整数")
        if total_epochs is not None and (type(total_epochs) is not int or total_epochs < 1):
            raise ValueError("total_epochs 必须为正整数")
        if type(checkpoint_interval_ratio) not in (int, float) or not 0 < checkpoint_interval_ratio <= 1:
            raise ValueError("checkpoint_interval_ratio 必须为 (0, 1] 范围内的数值")
        self.periodic_epochs = set()
        if total_epochs is not None:
            ratio = Fraction(str(checkpoint_interval_ratio))
            interval = ratio * total_epochs
            self.periodic_epochs = set(range(1, total_epochs + 1)) if interval <= 1 else {
                math.ceil(index * interval) for index in range(1, ratio.denominator // ratio.numerator + 1)
            }
            self.periodic_epochs.add(total_epochs)
        self.progress_path = self.directory / "progress.tar"
        self.rankings_path = self.directory / "rankings.json"
        self.rankings = _empty_rankings(task)
        self.last_epoch = 0

    def _candidate_rankings(self, epoch, scores):
        """更新任务榜单与周期权重，同分时优先保留更早的 epoch。"""
        rankings = copy.deepcopy(self.rankings)
        filename = f"model_epoch_{epoch:03d}.tar"
        for metric in LOCALIZATION_METRICS if "f1_5deg" in rankings else METRICS:
            score = scores.get(metric)
            if score is None:
                continue
            score = float(score)
            if not math.isfinite(score):
                continue
            entries = [item for item in rankings[metric] if item["epoch"] != epoch]
            entries.append({"epoch": epoch, "score": score, "file": filename})
            entries.sort(key=lambda item: (
                item["score"] if metric == "loss" else -item["score"], item["epoch"]
            ))
            rankings[metric] = entries[:self.keep_top_k]
        periodic = rankings.setdefault("periodic", [])
        if epoch in self.periodic_epochs:
            periodic.append({"epoch": epoch, "file": filename})
        best_epoch = rankings["loss"][0]["epoch"] if rankings["loss"] else None
        for item in _weight_entries(rankings):
            prefix = "best_" if item["epoch"] == best_epoch else ""
            item["file"] = f"{prefix}model_epoch_{item['epoch']:03d}.tar"
        rankings["best"] = (
            {"metric": "loss", **rankings["loss"][0]} if rankings["loss"] else None
        )
        rankings["updated_epoch"] = epoch
        return rankings

    def _referenced_files(self, rankings):
        """获得各榜单和周期清单共同引用的安全文件名集合。"""
        references = set()
        for item in _weight_entries(rankings):
            filename = item["file"]
            path = _weight_path(self.directory, filename)
            match = WEIGHT_PATTERN.fullmatch(filename)
            if int(match.group(1)) != int(item["epoch"]):
                raise ValueError(f"权重文件名与 epoch 不一致：{path}")
            references.add(filename)
        return references

    def _prune_weights(self, rankings):
        """仅移除当前权重池中已确认清单之外的标准权重。"""
        references = self._referenced_files(rankings)
        for candidate in self.directory.iterdir():
            if WEIGHT_PATTERN.fullmatch(candidate.name) and candidate.name not in references:
                path = _weight_path(self.directory, candidate.name)
                if path.is_file():
                    path.unlink()

    def _prune_temporaries(self):
        """恢复后仅清理本管理器创建且未完成替换的临时文件。"""
        directory = self.directory.resolve()
        for candidate in self.directory.iterdir():
            if not TEMPORARY_PATTERN.fullmatch(candidate.name):
                continue
            if candidate.is_symlink() or candidate.resolve().parent != directory:
                raise ValueError(f"断点临时文件路径不安全：{candidate}")
            if candidate.is_file():
                candidate.unlink()

    def save_epoch(self, epoch, model_state, training_state, scores, metadata=None):
        """提交完整 epoch，先保存权重和进度，再发布排名及定向清理。"""
        epoch = int(epoch)
        if self.progress_path.exists() and self.last_epoch == 0:
            self.load_progress()
        if epoch <= self.last_epoch:
            raise ValueError(f"保存 epoch 必须晚于已确认进度 {self.last_epoch}：{epoch}")
        rankings = self._candidate_rankings(epoch, scores)
        metadata = copy.deepcopy(metadata or {})
        previous_files = {item["epoch"]: item["file"] for item in _weight_entries(self.rankings)}
        for filename in sorted(self._referenced_files(rankings)):
            selected_epoch = int(WEIGHT_PATTERN.fullmatch(filename).group(1))
            destination = _weight_path(self.directory, filename)
            if selected_epoch == epoch:
                _atomic_torch_save(
                    {"model": model_state, "epoch": epoch, "metadata": metadata}, destination,
                )
            elif previous_files.get(selected_epoch) != filename:
                source_name = previous_files.get(selected_epoch)
                if source_name is None:
                    raise ValueError(f"新清单引用了未提交的旧 epoch：{selected_epoch}")
                _atomic_copy_weight(_weight_path(self.directory, source_name), destination)
        progress = {
            **training_state,
            "model": model_state,
            "epoch": epoch,
            "rankings": rankings,
            "metadata": metadata,
        }
        _atomic_torch_save(progress, self.progress_path)
        # progress 已持久化后才改变内存排名，失败重启以该文件为准。
        self.rankings = rankings
        self.last_epoch = epoch
        _atomic_json_save(rankings, self.rankings_path)
        self._prune_weights(rankings)
        return copy.deepcopy(rankings)

    def load_progress(self, map_location="cpu"):
        """恢复完整进度，并据其重建清单及清理未提交的候选权重。"""
        if not self.progress_path.is_file():
            raise FileNotFoundError(f"完整恢复断点不存在：{self.progress_path}")
        progress = torch.load(self.progress_path, map_location=map_location, weights_only=False)
        if not isinstance(progress, dict) or not {"model", "epoch", "rankings"} <= progress.keys():
            raise ValueError(f"不是完整训练断点：{self.progress_path}")
        rankings = progress["rankings"]
        epoch = int(progress["epoch"])
        if int(rankings.get("updated_epoch", -1)) != epoch:
            raise ValueError("完整进度中的排名 epoch 不一致")
        for filename in self._referenced_files(rankings):
            path = _weight_path(self.directory, filename)
            if not path.is_file():
                raise FileNotFoundError(f"完整进度引用的权重缺失：{path}")
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            if checkpoint.get("epoch") != int(WEIGHT_PATTERN.fullmatch(filename).group(1)):
                raise ValueError(f"权重载荷与文件名 epoch 不一致：{path}")
            if "model" not in checkpoint:
                raise ValueError(f"权重文件缺少 model：{path}")
        self.rankings = copy.deepcopy(rankings)
        self.last_epoch = epoch
        _atomic_json_save(rankings, self.rankings_path)
        self._prune_weights(rankings)
        self._prune_temporaries()
        return progress


def resolve_checkpoint(experiment_dir, metric="loss", rank=1, checkpoint_dir=None):
    """按榜单及名次解析轻量模型权重，也接受具体权重文件。"""
    location = Path(experiment_dir).expanduser().resolve()
    if location.is_file():
        return location
    if metric not in METRICS and metric not in LOCALIZATION_METRICS:
        raise ValueError(f"未知榜单：{metric}")
    rank = int(rank)
    if rank < 1:
        raise ValueError("榜单名次从 1 开始")
    if checkpoint_dir is None:
        directory = location if location.name == "checkpoints" else location / "checkpoints"
    else:
        directory = Path(checkpoint_dir).expanduser()
        if not directory.is_absolute():
            directory = location / directory
    if directory.is_symlink():
        raise ValueError("检查点目录不能为符号链接")
    directory = directory.resolve()
    progress_path = directory / "progress.tar"
    # 未完成清单发布时仍可按完整进度选出正确权重，此读取不执行清理。
    if progress_path.is_file():
        rankings = torch.load(progress_path, map_location="cpu", weights_only=False)["rankings"]
    else:
        rankings = read_json(directory / "rankings.json")
    if metric not in rankings:
        raise ValueError(f"本实验没有 {metric} 榜")
    entries = rankings[metric]
    if len(entries) < rank:
        raise ValueError(f"{metric} 榜只有 {len(entries)} 项，无法读取第 {rank} 名")
    result = _weight_path(directory, entries[rank - 1]["file"])
    if not result.is_file():
        raise FileNotFoundError(f"排名权重不存在：{result}")
    return result


def load_model_weights(path, map_location="cpu"):
    """从 model 载荷或原始参数字典读取权重，不翻译历史字段和参数键。"""
    checkpoint = torch.load(Path(path), map_location=map_location, weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"权重文件必须包含字典：{path}")
    if "model" in checkpoint:
        return checkpoint["model"]
    if checkpoint and all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
        return checkpoint
    raise ValueError(f"无法识别模型权重字段：{path}")
