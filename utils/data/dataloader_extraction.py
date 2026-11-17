"""读取统一格式目标参考，保持混合与全部目标同步裁剪及随机状态可恢复。"""

import hashlib
import math
from numbers import Integral
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

from utils.data.data_contract import read_metadata


def _integer(value, field, minimum=0):
    """检查读取参数为具有明确下限的整数。"""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{field} 必须为不小于 {minimum} 的整数")
    return int(value)


class OfflineWaveDataset(Dataset):
    """管理规范元数据、同步波形读取和独立于模型的裁剪随机流。"""

    TASK = "enhancement"

    def __init__(self, csv_path, length_in_seconds=4, sample_rate=16000,
                 random_start_point=False, train=True, seed=10, num_channels=6,
                 num_data_tot=None, target_channel=0, target_type=None):
        """配置统一索引及同步波形读取参数。"""
        self.csv_path = Path(csv_path).expanduser().resolve()
        self.sample_rate = _integer(sample_rate, "sample_rate", 1)
        if isinstance(length_in_seconds, bool) or not isinstance(length_in_seconds, (int, float)) or not math.isfinite(length_in_seconds) or length_in_seconds <= 0:
            raise ValueError("length_in_seconds 必须为有限正数")
        self.segment_samples = int(round(float(length_in_seconds) * self.sample_rate))
        if self.segment_samples < 1:
            raise ValueError("片段时长不足一个采样点")
        if not isinstance(train, bool) or not isinstance(random_start_point, bool):
            raise ValueError("train 和 random_start_point 必须为布尔值")
        self.train, self.random_start_point = train, random_start_point
        if not train and random_start_point:
            raise ValueError("验证必须固定使用前段音频，不能随机裁剪")
        self.seed = _integer(seed, "seed")
        self.num_channels = _integer(num_channels, "num_channels", 1)
        self.target_channel = _integer(target_channel, "target_channel")
        self.target_type = target_type
        self.epoch = 0
        self.samples = self._load_metadata(num_data_tot)
        self.target_counts = [sample["target_count"] for sample in self.samples]

    def _load_metadata(self, num_data_tot):
        """解析当前任务的统一元数据。"""
        return read_metadata(self.csv_path, self.TASK, num_data_tot=num_data_tot, target_type=self.target_type)

    def set_epoch(self, epoch):
        """切换独立裁剪流所属轮次，保持同样本在同轮可复现。"""
        self.epoch = _integer(epoch, "epoch")

    def state_dict(self):
        """保存裁剪使用的种子、轮次和规则版本。"""
        return {"seed": self.seed, "epoch": self.epoch, "random_rule_version": 1}

    def load_state_dict(self, state):
        """核对规则后恢复裁剪轮次。"""
        if state.get("seed") != self.seed or state.get("random_rule_version") != 1:
            raise ValueError("Dataset 的种子或裁剪规则与断点不一致")
        self.set_epoch(state["epoch"])

    def _read_aligned(self, sample, *, auxiliary_paths=()):
        """校验音频头后，同步读取并补齐混合、目标和辅助参考。"""
        target_paths = sample["target_paths"]
        paths = [sample["mixture_path"], *target_paths, *auxiliary_paths]
        infos = [sf.info(str(path)) for path in paths]
        if any(info.samplerate != self.sample_rate for info in infos):
            raise ValueError(f"样本 {sample['sample_id']} 的采样率不等于 {self.sample_rate}")
        if infos[0].channels != self.num_channels:
            raise ValueError(f"样本 {sample['sample_id']} 的混合通道数为 {infos[0].channels}，预期 {self.num_channels}")
        if infos[0].frames <= 0 or any(info.frames != infos[0].frames for info in infos):
            raise ValueError(f"样本 {sample['sample_id']} 的配对波形为空或长度不一致")
        if any(info.channels <= self.target_channel for info in infos[1:]):
            raise ValueError(f"样本 {sample['sample_id']} 不存在目标通道 {self.target_channel}")
        max_start = max(0, infos[0].frames - self.segment_samples)
        start = 0
        if self.train and self.random_start_point and max_start:
            token = f"{self.seed}:{self.epoch}:{sample['sample_id']}".encode("utf-8")
            derived_seed = int.from_bytes(hashlib.blake2b(token, digest_size=8).digest(), "little")
            start = int(np.random.default_rng(derived_seed).integers(max_start + 1))
        length = min(infos[0].frames - start, self.segment_samples)
        waveforms = []
        for path in paths:
            audio, _ = sf.read(str(path), start=start, frames=length, dtype="float32", always_2d=True)
            if audio.shape[0] != length or not np.isfinite(audio).all():
                raise ValueError(f"样本 {sample['sample_id']} 的音频不完整或包含非有限数值：{path}")
            waveforms.append(np.pad(audio, ((0, self.segment_samples - length), (0, 0))))
        mixture = torch.from_numpy(np.ascontiguousarray(waveforms[0].T))
        targets = np.stack([audio[:, self.target_channel] for audio in waveforms[1:]])
        for target, waveform in enumerate(targets[:len(target_paths)]):
            if not np.any(waveform[:length] != 0):
                raise ValueError(f"样本 {sample['sample_id']} 的目标 {target} 有效片段全静音，请调整片段")
        return mixture, torch.from_numpy(np.ascontiguousarray(targets)), length

    def __getitem__(self, index):
        """返回规范训练样本，不把未知场景人数推断为监督数量。"""
        sample = self.samples[index]
        mixture, targets, length = self._read_aligned(sample)
        result = {
            "sample_id": sample["sample_id"], "mixture": mixture, "targets": targets,
            "valid_length": length, "sample_rate": self.sample_rate,
            "target_count": targets.shape[0], "num_speakers": sample["num_speakers"],
        }
        if "speaker_doas_deg" in sample:
            result["speaker_doas_deg"] = torch.tensor(sample["speaker_doas_deg"], dtype=torch.float32)
        return result

    def __len__(self):
        """返回完整样本表长度，抽样由公共采样器负责。"""
        return len(self.samples)


class ExtractionDataset(OfflineWaveDataset):
    """读取以方位角或三维方向为条件的单目标统一格式样本。"""

    def __init__(self, csv_path, dimension=2, **kwargs):
        """确定任务维数，元数据和样本中的方向始终保留两维度数。"""
        self.dimension = _integer(dimension, "dimension", 2)
        if self.dimension not in (2, 3):
            raise ValueError("dimension 必须为 2 或 3")
        self.TASK = f"extraction_{self.dimension}d"
        super().__init__(csv_path, **kwargs)
