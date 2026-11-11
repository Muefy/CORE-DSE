"""原子保存各 Probe 的唯一 MSE-best 与阶段二完整进度，恢复只以完整进度为准。"""

import copy
import hashlib
import json
import re
from pathlib import Path

import torch

from utils.training.checkpoint_manager import _atomic_json_save, _atomic_torch_save, resolve_checkpoint


HEAD_PATTERN = re.compile(r"best_probe_(ce|layer_[1-6])_epoch_(\d+)\.tar")
TEMPORARY_PATTERN = re.compile(r"\.(?:progress\.tar|rankings\.json|best_probe_(?:ce|layer_[1-6])_epoch_\d+\.tar)\.[0-9a-f]{32}\.tmp")


def file_sha256(path):
    """按块计算权重内容身份，不依赖可变的 best 文件名。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class ProbeCheckpointManager:
    """管理阶段二各 head 唯一最优读出器及全部优化、随机和历史状态。"""

    def __init__(self, experiment_dir, feature_names):
        """建立明确的阶段二目录，不扫描或猜测其他实验的权重。"""
        self.experiment_dir = Path(experiment_dir).resolve()
        checkpoints = self.experiment_dir / "checkpoints"
        if checkpoints.is_symlink():
            raise ValueError("checkpoints 不能为符号链接")
        self.directory = self.experiment_dir / "checkpoints" / "stage2"
        if self.directory.is_symlink() or not self.directory.resolve().is_relative_to(checkpoints.resolve()):
            raise ValueError("Probe stage2 目录越界或为符号链接")
        self.directory.mkdir(parents=True, exist_ok=True)
        self.feature_names = list(feature_names)
        self.progress_path = self.directory / "progress.tar"
        self.rankings_path = self.directory / "rankings.json"
        self.rankings = {"schema": 1, "heads": {}, "updated_epoch": 0}
        self.last_epoch = 0

    def _path(self, filename):
        """只接受本管理器的 head 文件名，拒绝越界与符号链接。"""
        path = self.directory / filename
        if Path(filename).name != filename or not HEAD_PATTERN.fullmatch(filename) or path.is_symlink() or path.resolve().parent != self.directory.resolve():
            raise ValueError(f"非法 Probe 权重路径：{filename}")
        return path

    def _repair_files(self, rankings, base_artifact=None):
        """校验完整进度引用并清理未被确认的旧 best，不触及其他文件。"""
        referenced = set()
        if set(rankings["heads"]) != set(self.feature_names):
            raise ValueError("Probe 完整进度的 head 集合与配置不一致")
        for head, item in rankings["heads"].items():
            path = self._path(item["file"])
            match = HEAD_PATTERN.fullmatch(path.name)
            if match.group(1) != head or int(match.group(2)) != item["epoch"]:
                raise ValueError("Probe best 文件名、head 和 epoch 不一致")
            if not path.is_file() or file_sha256(path) != item["sha256"]:
                raise ValueError(f"Probe best 缺失或内容改变：{path}")
            payload = torch.load(path, map_location="cpu", weights_only=False)
            if payload.get("epoch") != item["epoch"] or payload.get("metadata", {}).get("head_name") != head or "model" not in payload:
                raise ValueError("Probe best 载荷与排名不一致")
            metadata = payload["metadata"]
            if item.get("head_name") != head or any(item.get(key) != value for key, value in metadata.items()):
                raise ValueError("Probe best 排名与载荷元数据不一致")
            if base_artifact is not None and metadata.get("base_checkpoint_sha256") != base_artifact["sha256"]:
                raise ValueError("Probe best 与阶段二完整进度绑定的底座不一致")
            referenced.add(path.name)
        for path in self.directory.iterdir():
            if HEAD_PATTERN.fullmatch(path.name) and path.name not in referenced:
                self._path(path.name).unlink()
            elif TEMPORARY_PATTERN.fullmatch(path.name):
                if path.is_symlink() or path.resolve().parent != self.directory.resolve():
                    raise ValueError("Probe 临时文件越界或为符号链接")
                if path.is_file():
                    path.unlink()

    def save_epoch(self, epoch, base_model, probe, training_state, scores, head_states, metadata):
        """先写改进的 head 和完整 progress，再发布索引并删除旧 best。"""
        epoch = int(epoch)
        if epoch <= self.last_epoch:
            raise ValueError("Probe epoch 必须晚于完整进度")
        if set(scores) != set(self.feature_names):
            raise ValueError("Probe 验证分数未覆盖全部 head")
        if not isinstance(base_model, dict) or not isinstance(base_model.get("sha256"), str):
            raise ValueError("阶段二必须显式绑定底座权重引用")
        for head in self.feature_names:
            if metadata[head].get("head_name") != head or metadata[head].get("base_checkpoint_sha256") != base_model["sha256"]:
                raise ValueError("Probe head 元数据与底座引用或名称不一致")
        rankings = copy.deepcopy(self.rankings)
        for head in self.feature_names:
            score = float(scores[head])
            if not torch.isfinite(torch.tensor(score)):
                raise ValueError(f"Probe {head} 验证 MSE 非有限")
            previous = rankings["heads"].get(head)
            if previous is None or score < previous["mse"]:
                filename = f"best_probe_{head}_epoch_{epoch:03d}.tar"
                payload = {"model": head_states[head], "epoch": epoch, "metadata": metadata[head]}
                _atomic_torch_save(payload, self._path(filename))
                rankings["heads"][head] = {"file": filename, "epoch": epoch, "mse": score,
                                               "sha256": file_sha256(self._path(filename)), **copy.deepcopy(metadata[head])}
        rankings["updated_epoch"] = epoch
        progress = {**training_state, "base_model": base_model, "probe": probe,
                    "epoch": epoch, "rankings": rankings}
        _atomic_torch_save(progress, self.progress_path)
        self.last_epoch, self.rankings = epoch, rankings
        _atomic_json_save(rankings, self.rankings_path)
        self._repair_files(rankings, base_model)
        return copy.deepcopy(rankings)

    def load_progress(self):
        """核验阶段二完整恢复载荷并按其重建 MSE-best 索引。"""
        progress = torch.load(self.progress_path, map_location="cpu", weights_only=False)
        required = {"base_model", "probe", "optimizers", "schedulers", "history", "rank_states", "identity", "epoch", "rankings"}
        if not isinstance(progress, dict) or not required <= set(progress):
            raise ValueError("不是阶段二完整 Probe 断点")
        if progress["rankings"]["updated_epoch"] != progress["epoch"]:
            raise ValueError("Probe 进度与排名 epoch 不一致")
        self._repair_files(progress["rankings"], progress["base_model"])
        self.last_epoch, self.rankings = int(progress["epoch"]), copy.deepcopy(progress["rankings"])
        _atomic_json_save(self.rankings, self.rankings_path)
        return progress


def resolve_probe_checkpoint(experiment_dir, output_name):
    """只解析已绑定阶段的底座 LOSS-best 或对应 head 的唯一 MSE-best。"""
    directory = Path(experiment_dir).expanduser().resolve()
    workflow = json.loads((directory / "checkpoints" / "workflow.json").read_text(encoding="utf-8"))
    if output_name == "model":
        item = workflow["stage1"].get("best")
        if not item:
            raise ValueError("阶段一尚未绑定 LOSS-best")
    else:
        names = {"probe_ce": "ce", **{f"probe_layer_{index}": f"layer_{index}" for index in range(1, 7)}}
        if output_name not in names or workflow["stage2"]["status"] != "completed":
            raise ValueError("请求的 Probe 输出无效或阶段二尚未完成")
        item = workflow["stage2"].get("heads", {}).get(names[output_name])
        if item is None:
            raise ValueError(f"缺少唯一 MSE-best：{output_name}")
    path = (directory / item["file"]).resolve()
    if not path.is_relative_to(directory / "checkpoints") or not path.is_file() or file_sha256(path) != item["sha256"]:
        raise ValueError(f"已绑定权重缺失、越界或内容改变：{path}")
    return path
