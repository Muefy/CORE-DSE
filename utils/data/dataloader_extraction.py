"""读取二维或三维离线目标提取数据，并对mixture与参考执行同步裁剪。"""

import ast
import csv
import hashlib
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset


def parse_sequence(value, field):
    """解析 CSV 中的 JSON 或 Python 列表，不执行其中的代码。"""
    if isinstance(value, (list, tuple)):
        return list(value)
    try:
        result = ast.literal_eval(str(value).strip())
    except (SyntaxError, ValueError) as error:
        raise ValueError(f"{field} 必须是列表或元组，当前为 {value!r}") from error
    if not isinstance(result, (list, tuple)):
        raise ValueError(f"{field} 必须是列表或元组，当前为 {value!r}")
    return list(result)


def parse_direction(value, dimension, field):
    """将方位角或球坐标方向转换为有限的角度向量。"""
    if dimension == 2:
        values = [float(value)]
    else:
        values = [float(angle) for angle in parse_sequence(value, field)]
        if len(values) != 2:
            raise ValueError(f"{field} 应包含方位角和仰角，当前为 {value!r}")
    if not all(math.isfinite(angle) for angle in values):
        raise ValueError(f"{field} 包含非有限角度：{value!r}")
    values[0] %= 360.0
    if dimension == 3 and not -90.0 <= values[1] <= 90.0:
        raise ValueError(f"{field} 的仰角须处于 [-90,90]：{value!r}")
    return values


class OfflineWaveDataset(Dataset):
    """管理离线配对波形、CSV 标注及独立于模型随机流的裁剪状态。"""

    def __init__(
        self,
        data_path,
        csv_path,
        length_in_seconds=4,
        sample_rate=16000,
        random_start_point=False,
        train=True,
        seed=10,
        num_channels=6,
        clean_path=None,
        filename_column="filename",
        scene_speaker_column="num_speakers",
        num_data_tot=None,
        reference_channel=0,
    ):
        """校验公共配置并加载稳定的完整样本表，抽样由外部采样器负责。"""
        self.data_path = Path(data_path).expanduser().resolve()
        self.csv_path = Path(csv_path).expanduser().resolve()
        self.clean_path = Path(clean_path).expanduser().resolve() if clean_path else None
        self.sample_rate = int(sample_rate)
        self.segment_samples = int(round(float(length_in_seconds) * self.sample_rate))
        self.train = bool(train)
        self.seed = int(seed)
        self.num_channels = int(num_channels)
        self.reference_channel = int(reference_channel)
        self.filename_column = str(filename_column)
        self.scene_speaker_column = str(scene_speaker_column)
        self.random_start_point = bool(random_start_point)
        self.epoch = 0
        if self.sample_rate <= 0 or self.segment_samples <= 0 or self.num_channels <= 0:
            raise ValueError("采样率、片段长度和通道数必须为正")
        if self.reference_channel < 0:
            raise ValueError("reference_channel 不能为负数")
        if self.random_start_point and not self.train:
            raise ValueError("验证必须固定使用前段音频，不能启用随机裁剪")
        if not self.data_path.is_dir() or not self.csv_path.is_file():
            raise FileNotFoundError(f"数据目录或 CSV 不存在：{self.data_path}，{self.csv_path}")
        with self.csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or self.filename_column not in reader.fieldnames:
                raise ValueError(f"CSV 缺少 {self.filename_column} 列：{self.csv_path}")
            self.csv_columns = tuple(reader.fieldnames)
            rows = list(reader)
        if num_data_tot is not None:
            limit = int(num_data_tot)
            if limit <= 0:
                raise ValueError("num_data_tot 必须为正数或 null")
            rows = rows[:limit]
        self.samples = []
        known = set()
        for line, row in enumerate(rows, start=2):
            uid = (row.get(self.filename_column) or "").strip()
            if not uid or uid in known:
                raise ValueError(f"CSV 第 {line} 行文件名为空或重复：{uid!r}")
            known.add(uid)
            try:
                sample = self._parse_row(row, uid)
                for path in [sample["noisy_path"], *sample["reference_paths"]]:
                    if not path.is_file():
                        raise FileNotFoundError(f"音频不存在：{path}")
            except (TypeError, ValueError, FileNotFoundError) as error:
                raise type(error)(f"样本 {uid}，CSV 第 {line} 行：{error}") from error
            self.samples.append(sample)
        if not self.samples:
            raise ValueError(f"CSV 没有可用样本：{self.csv_path}")
        self.source_counts = [len(sample["reference_paths"]) for sample in self.samples]

    def _path_from_csv(self, value):
        """将 CSV 中的相对音频路径解析为相对 CSV 所在目录的路径。"""
        path = Path(str(value)).expanduser()
        return path.resolve() if path.is_absolute() else (self.csv_path.parent / path).resolve()

    def _paired_reference(self, uid):
        """从显式 clean 目录或 noisy 的同级 clean 目录确定单路参考。"""
        if self.clean_path is not None:
            return self.clean_path / uid
        parts = list((self.data_path / uid).parts)
        matches = [index for index, part in enumerate(parts) if part == "noisy"]
        if not matches:
            raise ValueError("data_path 中没有 noisy 目录，请显式配置 clean_path")
        parts[matches[-1]] = "clean"
        return Path(*parts)

    def _scene_count(self, row, source_count):
        """读取有依据的场景人数，未提供人数或明确干扰源信息时保留未知。"""
        value = row.get(self.scene_speaker_column)
        if value is None or not str(value).strip():
            interferer = row.get("interferer_doa_deg")
            try:
                has_interferer = interferer is not None and math.isfinite(float(interferer))
            except (TypeError, ValueError):
                has_interferer = False
            return 2 if has_interferer else None
        numeric = float(value)
        if not math.isfinite(numeric) or numeric != int(numeric) or numeric < source_count:
            raise ValueError(f"场景人数必须为不小于监督源数的整数：{value!r}")
        return int(numeric)

    def _parse_row(self, row, uid):
        """读取无方向的单路配对元数据，供增强任务及子类复用。"""
        return {
            "uid": uid,
            "noisy_path": self.data_path / uid,
            "reference_paths": [self._paired_reference(uid)],
            "scene_speaker_count": self._scene_count(row, 1),
        }

    def set_epoch(self, epoch):
        """切换裁剪所属 epoch，使每条样本的裁剪可以单独复现。"""
        if int(epoch) < 0:
            raise ValueError("epoch 不能为负数")
        self.epoch = int(epoch)

    def state_dict(self):
        """保存裁剪使用的种子、epoch 和规则版本。"""
        return {"seed": self.seed, "epoch": self.epoch, "random_rule_version": 1}

    def load_state_dict(self, state):
        """校验裁剪规则后恢复 epoch，避免静默改变数据随机流。"""
        if state.get("seed") != self.seed or state.get("random_rule_version") != 1:
            raise ValueError("Dataset 的 seed 或随机规则与断点不一致")
        self.set_epoch(state["epoch"])

    def _read_aligned(self, sample):
        """检查采样率及长度后，对mixture与全部参考使用相同起点读取。"""
        paths = [sample["noisy_path"], *sample["reference_paths"]]
        infos = [sf.info(str(path)) for path in paths]
        if any(info.samplerate != self.sample_rate for info in infos):
            raise ValueError(f"样本 {sample['uid']} 采样率不等于 {self.sample_rate}")
        if infos[0].channels != self.num_channels:
            raise ValueError(
                f"样本 {sample['uid']} mixture通道数为 {infos[0].channels}，预期 {self.num_channels}"
            )
        if infos[0].frames <= 0 or any(info.frames != infos[0].frames for info in infos):
            raise ValueError(f"样本 {sample['uid']} 的配对波形为空或长度不一致")
        if any(info.channels <= self.reference_channel for info in infos[1:]):
            raise ValueError(f"样本 {sample['uid']} 不存在参考通道 {self.reference_channel}")
        max_start = max(0, infos[0].frames - self.segment_samples)
        start = 0
        if self.train and self.random_start_point and max_start:
            token = f"{self.seed}:{self.epoch}:{sample['uid']}".encode("utf-8")
            derived_seed = int.from_bytes(hashlib.blake2b(token, digest_size=8).digest(), "little")
            start = int(np.random.default_rng(derived_seed).integers(max_start + 1))
        length = min(infos[0].frames - start, self.segment_samples)
        waveforms = []
        for path in paths:
            audio, _ = sf.read(str(path), start=start, frames=length, dtype="float32", always_2d=True)
            if audio.shape[0] != length or not np.isfinite(audio).all():
                raise ValueError(f"样本 {sample['uid']} 的音频读取失败或包含非有限数值：{path}")
            waveforms.append(np.pad(audio, ((0, self.segment_samples - length), (0, 0))))
        noisy = torch.from_numpy(np.ascontiguousarray(waveforms[0].T))
        references = np.stack([audio[:, self.reference_channel] for audio in waveforms[1:]])
        for index, reference in enumerate(references):
            if not np.any(reference[:length]):
                raise ValueError(f"样本 {sample['uid']} 的第 {index} 个有效参考全静音，请调整片段")
        return noisy, torch.from_numpy(np.ascontiguousarray(references)), length

    def __getitem__(self, index):
        """返回标准化的mixture、参考、有效长度和可选目标方向。"""
        sample = self.samples[index]
        noisy, references, length = self._read_aligned(sample)
        result = {
            "uid": sample["uid"],
            "noisy": noisy,
            "references": references,
            "length": length,
            "sample_rate": self.sample_rate,
            "source_count": references.shape[0],
            "scene_speaker_count": sample["scene_speaker_count"],
        }
        if "doa" in sample:
            result["doa"] = torch.tensor(sample["doa"], dtype=torch.float32)
        return result

    def __len__(self):
        """返回完整可用样本数，避免 Dataset 与采样器重复抽样。"""
        return len(self.samples)


class ExtractionDataset(OfflineWaveDataset):
    """读取以二维方位角或三维球坐标为条件的单路目标提取样本。"""

    def __init__(self, data_path, csv_path, dimension=2, doa_column=None, **kwargs):
        """配置方向维数及 CSV 列后加载配对数据。"""
        self.dimension = int(dimension)
        if self.dimension not in (2, 3):
            raise ValueError("dimension 必须为 2 或 3")
        self.doa_column = doa_column or ("target_doa_deg" if self.dimension == 2 else "target_doa_sph_deg")
        super().__init__(data_path, csv_path, **kwargs)

    def _parse_row(self, row, uid):
        """在配对元数据中附加与唯一参考对应的方向。"""
        if self.doa_column not in row:
            raise ValueError(f"CSV 缺少 {self.doa_column} 列")
        sample = super()._parse_row(row, uid)
        sample["doa"] = [parse_direction(row[self.doa_column], self.dimension, self.doa_column)]
        return sample
