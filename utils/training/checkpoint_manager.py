"""原子保存三榜单共享权重池与完整 epoch 断点，并按已确认进度恢复文件。"""

import copy
import json
import math
import os
import re
import uuid
from pathlib import Path

import torch


METRICS = ("loss", "pesq", "si_sdr")
WEIGHT_PATTERN = re.compile(r"model_epoch_(\d+)\.tar")
TEMPORARY_PATTERN = re.compile(
    r"\.(?:progress\.tar|rankings\.json|model_epoch_\d+\.tar)\.[0-9a-f]{32}\.tmp"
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
        os.replace(temporary, destination)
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
        os.replace(temporary, destination)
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


def _empty_rankings():
    """建立三个独立榜单及最终 LOSS-best 的空记录。"""
    return {**{metric: [] for metric in METRICS}, "best": None, "updated_epoch": 0}


class CheckpointManager:
    """管理每项指标前 K 名的共享权重及最新完整训练状态。"""

    def __init__(self, experiment_dir, keep_top_k=5):
        self.experiment_dir = Path(experiment_dir).resolve()
        self.directory = self.experiment_dir / "checkpoints"
        if self.directory.is_symlink():
            raise ValueError("checkpoints 不能为符号链接")
        self.directory.mkdir(parents=True, exist_ok=True)
        self.keep_top_k = int(keep_top_k)
        if self.keep_top_k < 1:
            raise ValueError("keep_top_k 必须为正整数")
        self.progress_path = self.directory / "progress.tar"
        self.rankings_path = self.directory / "rankings.json"
        self.rankings = _empty_rankings()
        self.last_epoch = 0

    def _candidate_rankings(self, epoch, scores):
        """独立更新三榜单，同分时优先保留更早的 epoch。"""
        rankings = copy.deepcopy(self.rankings)
        filename = f"model_epoch_{epoch:03d}.tar"
        for metric in METRICS:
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
        rankings["best"] = (
            {"metric": "loss", **rankings["loss"][0]} if rankings["loss"] else None
        )
        rankings["updated_epoch"] = epoch
        return rankings

    def _referenced_files(self, rankings):
        """获得三榜单共同引用的安全文件名集合。"""
        references = set()
        for metric in METRICS:
            for item in rankings.get(metric, []):
                filename = item["file"]
                path = _weight_path(self.directory, filename)
                match = WEIGHT_PATTERN.fullmatch(filename)
                if int(match.group(1)) != int(item["epoch"]):
                    raise ValueError(f"排名文件名与 epoch 不一致：{path}")
                references.add(filename)
        return references

    def _prune_weights(self, rankings):
        """仅移除当前权重池内未被已确认榜单引用的标准权重。"""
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
        filename = f"model_epoch_{epoch:03d}.tar"
        metadata = copy.deepcopy(metadata or {})
        if filename in self._referenced_files(rankings):
            _atomic_torch_save(
                {"model": model_state, "epoch": epoch, "metadata": metadata},
                _weight_path(self.directory, filename),
            )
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
                raise FileNotFoundError(f"完整进度引用的排名权重缺失：{path}")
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


def resolve_checkpoint(experiment_dir, metric="loss", rank=1):
    """按榜单及名次解析轻量模型权重，也接受具体权重文件。"""
    location = Path(experiment_dir).expanduser().resolve()
    if location.is_file():
        return location
    if metric not in METRICS:
        raise ValueError(f"未知榜单：{metric}")
    rank = int(rank)
    if rank < 1:
        raise ValueError("榜单名次从 1 开始")
    directory = location if location.name == "checkpoints" else location / "checkpoints"
    progress_path = directory / "progress.tar"
    # 未完成清单发布时仍可按完整进度选出正确权重，此读取不执行清理。
    if progress_path.is_file():
        rankings = torch.load(progress_path, map_location="cpu", weights_only=False)["rankings"]
    else:
        with (directory / "rankings.json").open(encoding="utf-8") as stream:
            rankings = json.load(stream)
    entries = rankings[metric]
    if len(entries) < rank:
        raise ValueError(f"{metric} 榜只有 {len(entries)} 项，无法读取第 {rank} 名")
    result = _weight_path(directory, entries[rank - 1]["file"])
    if not result.is_file():
        raise FileNotFoundError(f"排名权重不存在：{result}")
    return result


def load_model_weights(path, map_location="cpu"):
    """从新旧 model 载荷或原始 state_dict 中读取模型参数。"""
    checkpoint = torch.load(Path(path), map_location=map_location, weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"权重文件必须包含字典：{path}")
    if "model" in checkpoint:
        return checkpoint["model"]
    if "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    if checkpoint and all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
        return checkpoint
    raise ValueError(f"无法识别模型权重字段：{path}")
