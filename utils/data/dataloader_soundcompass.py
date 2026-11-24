"""读取 SoundCompass 的完整混响和直达声参考，并统一裁剪与补齐。"""

import hashlib
import json
from pathlib import Path

import torch
from torch.nn.functional import pad

from data.output.audio_paths import matches_reference_path
from utils.data.batch_adapter import collate_batch
from utils.data.dataloader_extraction import ExtractionDataset


def _manifest_path(csv_path, manifest_path):
    """从所在划分解析参考清单路径，避免跨划分加载标签。"""
    split = Path(csv_path).resolve().parent
    path = (split / Path(manifest_path).expanduser()).resolve()
    if path.parent != split:
        raise ValueError(f"SoundCompass 参考清单须与对应 CSV 位于同一目录：{path}")
    return path


def _check_manifest_digest(path, actual, expected):
    """核对冻结配置记录的参考清单指纹。"""
    if expected is not None and actual != expected:
        raise ValueError(f"SoundCompass 参考清单与冻结配置不一致：{path}")


def bind_soundcompass_manifests(config):
    """在创建实验前将两份参考清单的绝对路径及 SHA256 记录到配置。"""
    for section in ("train_dataset", "validation_dataset"):
        options = config[section]
        path = _manifest_path(options["csv_path"], options["direct_manifest_path"])
        with path.open("rb") as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        actual = digest.hexdigest()
        _check_manifest_digest(path, actual, options.get("direct_manifest_sha256"))
        options.update(direct_manifest_path=str(path), direct_manifest_sha256=actual)


def _read_references(path, expected_digest):
    """读取按样本编号索引的两种参考，同时校验清单哈希及路径。"""
    references = {}
    digest = hashlib.sha256()
    kinds = ("direct", "full_reb")
    with path.open("rb") as stream:
        for number, line in enumerate(stream, start=1):
            digest.update(line)
            try:
                row = json.loads(line)
                sample_id, paths = row["sample_id"], row["target_paths"]
                if (not isinstance(sample_id, str) or not sample_id or sample_id in {".", ".."}
                        or any(character in sample_id for character in "/\\:") or sample_id in references):
                    raise ValueError("样本编号为空、不合法或重复")
                if not isinstance(paths, dict) or paths.keys() != set(kinds) or any(
                    not isinstance(paths[kind], str) or not matches_reference_path(Path(paths[kind]), sample_id, kind, 0)
                    for kind in kinds
                ):
                    raise ValueError("参考路径必须与样本编号及 direct、full_reb 标签类型一致")
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path} 第 {number} 行：{error}") from error
            references[sample_id] = tuple(path.parent / paths[kind] for kind in kinds)
    _check_manifest_digest(path, digest.hexdigest(), expected_digest)
    return references


class SoundCompassDataset(ExtractionDataset):
    """从同一时间轴返回单路完整混响目标及其直达声参考。"""

    def __init__(self, csv_path, direct_manifest_path, direct_manifest_sha256=None, dimension=3, **kwargs):
        """绑定派生索引与参考清单，并核对本轮可用样本的标签配对。"""
        super().__init__(csv_path, dimension=dimension, **kwargs)
        if self.dimension != 3 or self.target_channel != 0 or self.target_type is not None:
            raise ValueError("SoundCompass 需要三维方向及派生 CSV 的 mic 0 完整混响目标")
        manifest = _manifest_path(self.csv_path, direct_manifest_path)
        references = _read_references(manifest, direct_manifest_sha256)
        self.direct_paths = {}
        for sample in self.samples:
            sample_id = sample["sample_id"]
            if sample_id not in references:
                raise ValueError(f"SoundCompass 参考清单缺少样本：{sample_id}")
            direct, full_reb = references[sample_id]
            if sample["target_paths"] != [full_reb]:
                raise ValueError(f"样本 {sample_id} 的完整混响路径与参考清单不一致")
            if not direct.is_file():
                raise FileNotFoundError(f"样本 {sample_id} 的直达声不存在：{direct}")
            self.direct_paths[sample_id] = direct

    def _read_aligned(self, sample):
        """用公共读取器同步裁剪完整混响、直达声和原六麦混合。"""
        return super()._read_aligned(sample, auxiliary_paths=(self.direct_paths[sample["sample_id"]],))

    def __getitem__(self, index):
        """将直达声放在辅助字段，完整混响保持单目标协议。"""
        result = super().__getitem__(index)
        result["targets"], result["direct"] = result["targets"].split(1, dim=0)
        result["target_count"] = 1
        return result


def collate_soundcompass_batch(samples):
    """用相同的时长补齐直达声，并沿用公共的单目标 batch 协议。"""
    batch = collate_batch(samples)
    length = batch["mixture"].shape[-1]
    direct = []
    for sample in samples:
        waveform = torch.as_tensor(sample["direct"], dtype=torch.float32)
        if waveform.shape != sample["targets"].shape or not torch.isfinite(waveform).all():
            raise ValueError(f"样本 {sample['sample_id']} 的直达声形状或数值无效")
        direct.append(pad(waveform, (0, length - waveform.shape[-1])))
    batch["direct"] = torch.stack(direct)
    return batch
