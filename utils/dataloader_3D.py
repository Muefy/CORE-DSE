"""加载带三维目标方向标注的 LibriSpeech 音频，支持分轮抽样、截取与补零。"""

import argparse
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from torch.utils import data


_FLOAT_RE = re.compile(
    r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|[-+]?inf|nan",
    re.IGNORECASE,
)


class LibriSpeechJoint3DDataset(data.Dataset):
    """
    读取带三维目标方向标注的 LibriSpeech 联合任务样本。

    期望目录结构:
        split/noisy/000001.wav
        split/clean/000001.wav
        split/train.csv or split/valid.csv

    返回:
        noisy: [C, L]
        clean: [L]
        target_dir:
            [2] float32 数组 [方位角, 仰角]，对应 target_format="spherical"
            float32 方位角标量，对应 target_format="azimuth"
    """

    def __init__(
        self,
        data_path,
        csv_path,
        fs=16000,
        length_in_seconds=10,
        num_data_tot=60000,
        num_data_per_epoch=60000,
        random_start_point=False,
        train=True,
        doa_column="target_doa_sph_deg",
        target_format="spherical",
    ):
        self.data_path = Path(data_path)
        self.csv_path = Path(csv_path)
        self.fs = int(fs)
        self.length_in_seconds = float(length_in_seconds)
        self.L = int(round(self.length_in_seconds * self.fs))
        self.num_data_per_epoch = int(num_data_per_epoch)
        self.random_start_point = bool(random_start_point)
        self.train = bool(train)
        self.doa_column = doa_column
        self.target_format = str(target_format).lower()
        self.noisy_data_train = None

        if self.target_format not in {"spherical", "azimuth"}:
            raise ValueError(
                "target_format must be 'spherical' or 'azimuth', "
                f"got {target_format!r}"
            )
        if self.L <= 0:
            raise ValueError("length_in_seconds and fs must produce a positive length")
        if not self.data_path.exists():
            raise FileNotFoundError(f"data_path does not exist: {self.data_path}")
        if not self.csv_path.exists():
            raise FileNotFoundError(f"csv_path does not exist: {self.csv_path}")

        self.samples = self._load_samples()
        if self.train:
            self.samples = self.samples[: int(num_data_tot)]
            if self.num_data_per_epoch > len(self.samples):
                raise ValueError(
                    "num_data_per_epoch cannot exceed available training samples: "
                    f"{self.num_data_per_epoch} > {len(self.samples)}"
                )
            print(
                f"LibriSpeech hard train set: {self.data_path}, "
                f"samples={len(self.samples)}"
            )
        else:
            print(
                f"LibriSpeech hard validation set: {self.data_path}, "
                f"samples={len(self.samples)}"
            )

    @staticmethod
    def _replace_path_part(path, old, new):
        """替换路径中最后一个指定目录名，保留其余路径部分。"""
        parts = list(Path(path).parts)
        matching = [idx for idx, part in enumerate(parts) if part == old]
        if not matching:
            raise ValueError(f"path does not contain a '{old}' directory: {path}")
        parts[matching[-1]] = new
        return Path(*parts)

    @staticmethod
    def _parse_angle_pair(value):
        """解析方位角与仰角，校验有限值并归一化方位角。"""
        if isinstance(value, (tuple, list)) and len(value) == 2:
            phi, theta = value
        else:
            if pd.isna(value):
                raise ValueError("empty angle pair")
            text = str(value).strip()
            numbers = _FLOAT_RE.findall(text)
            if len(numbers) != 2:
                raise ValueError(f"expected '(phi,theta)', got {value!r}")
            phi, theta = numbers

        phi = float(phi)
        theta = float(theta)
        if not (np.isfinite(phi) and np.isfinite(theta)):
            raise ValueError(f"non-finite angle pair: {value!r}")
        return phi % 360.0, theta

    def _format_target_dir(self, phi_deg, theta_deg):
        """将目标方向转换为方位角标量或球坐标角度对。"""
        if self.target_format == "azimuth":
            return np.float32(phi_deg)
        return np.asarray([phi_deg, theta_deg], dtype=np.float32)

    def _load_samples(self):
        """读取 CSV 标注并校验文件、重复条目和目标方向。"""
        df = pd.read_csv(self.csv_path)
        required = {"filename", self.doa_column}
        missing = sorted(required - set(df.columns))
        if missing:
            raise ValueError(
                f"CSV {self.csv_path} is missing required column(s): {missing}"
            )

        if df["filename"].duplicated().any():
            duplicates = df.loc[df["filename"].duplicated(), "filename"].head(5).tolist()
            raise ValueError(f"CSV contains duplicate filename entries: {duplicates}")

        samples = []
        missing_files = []
        bad_doa = []

        for row in df.itertuples(index=False):
            row_dict = row._asdict()
            filename = str(row_dict["filename"]).strip()
            if not filename:
                continue

            noisy_path = self.data_path / filename
            clean_path = self._replace_path_part(noisy_path, "noisy", "clean")

            if not noisy_path.exists():
                missing_files.append(str(noisy_path))
                continue
            if not clean_path.exists():
                missing_files.append(str(clean_path))
                continue

            try:
                phi_deg, theta_deg = self._parse_angle_pair(row_dict[self.doa_column])
                target_dir = self._format_target_dir(phi_deg, theta_deg)
            except (TypeError, ValueError):
                bad_doa.append(filename)
                continue

            samples.append(
                {
                    "filename": filename,
                    "noisy_path": str(noisy_path),
                    "clean_path": str(clean_path),
                    "target_dir": target_dir,
                }
            )

        if missing_files:
            preview = "\n".join(missing_files[:10])
            raise FileNotFoundError(
                f"CSV references missing noisy/clean file(s), first entries:\n{preview}"
            )
        if bad_doa:
            raise ValueError(
                f"Invalid {self.doa_column} value for file(s): {bad_doa[:10]}"
            )
        if not samples:
            raise ValueError(f"No valid samples found from CSV: {self.csv_path}")

        return samples

    def sample_data_per_epoch(self):
        """从训练样本中无放回抽取当前轮次的数据。"""
        self.noisy_data_train = random.sample(self.samples, self.num_data_per_epoch)

    def _read_segment(self, file_path):
        """读取指定长度的音频片段，对短音频补零。"""
        info = sf.info(file_path)
        if info.samplerate != self.fs:
            raise ValueError(
                f"sample rate mismatch for {file_path}: "
                f"got {info.samplerate}, expected {self.fs}"
            )

        if info.frames > self.L:
            if self.random_start_point:
                start = int(np.random.randint(0, info.frames - self.L + 1))
            else:
                start = 0
            stop = start + self.L
        else:
            start = 0
            stop = info.frames

        audio, _ = sf.read(file_path, dtype="float32", start=start, stop=stop)
        audio = np.asarray(audio, dtype=np.float32)

        current_len = audio.shape[0]
        if current_len < self.L:
            pad_len = self.L - current_len
            if audio.ndim == 1:
                audio = np.pad(audio, (0, pad_len), mode="constant")
            else:
                audio = np.pad(audio, ((0, pad_len), (0, 0)), mode="constant")

        return audio[: self.L]

    def __getitem__(self, idx):
        """返回当前样本的带噪音频、参考音频和目标方向。"""
        if self.train:
            if self.noisy_data_train is None:
                self.sample_data_per_epoch()
            sample = self.noisy_data_train[idx]
        else:
            sample = self.samples[idx]

        noisy = self._read_segment(sample["noisy_path"])
        clean = self._read_segment(sample["clean_path"])

        if noisy.ndim == 1:
            noisy = noisy[None, :]
        else:
            noisy = noisy.T

        if clean.ndim > 1:
            clean = clean[:, 0]

        return (
            np.ascontiguousarray(noisy, dtype=np.float32),
            np.ascontiguousarray(clean, dtype=np.float32),
            sample["target_dir"],
        )

    def __len__(self):
        """返回当前训练轮次或验证集的样本数量。"""
        if self.train:
            return self.num_data_per_epoch
        return len(self.samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smoke-test the 3D hard dataset loader.")
    parser.add_argument("--data-path", required=True, help="Path to split/noisy.")
    parser.add_argument("--csv-path", required=True, help="Path to split CSV.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--target-format",
        choices=["spherical", "azimuth"],
        default="spherical",
    )
    args = parser.parse_args()

    dataset = LibriSpeechJoint3DDataset(
        data_path=args.data_path,
        csv_path=args.csv_path,
        train=False,
        target_format=args.target_format,
    )
    loader = data.DataLoader(dataset, batch_size=args.batch_size)

    for noisy, clean, target_dir in loader:
        print(f"Noisy shape: {noisy.shape}")
        print(f"Clean shape: {clean.shape}")
        print(f"Target DOA shape: {target_dir.shape}")
        print(f"Target DOA values: {target_dir}")
        break
