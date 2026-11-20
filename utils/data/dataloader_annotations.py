"""独立读取统一 CSV、逐说话人标注及注册音频，返回完整时间轴。"""

import copy
import json
from numbers import Integral
from pathlib import Path, PureWindowsPath

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

from data.output.audio_paths import REFERENCE_TYPES, reference_relative_path
from utils.data.data_contract import read_metadata


def _integer(value, name, minimum=0):
    """校验 JSON 和调用参数中的整数及下限。"""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} 必须为不小于 {minimum} 的整数")
    return int(value)


def _string(value, name):
    """校验标注中的非空文本或标识。"""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} 必须为非空字符串")
    return value


def _read_jsonl(path, key):
    """按唯一标识读取 JSON Lines，报告文件和行号。"""
    rows = {}
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("每行必须为一个 JSON 对象")
                identity = _string(row.get(key), key)
                if identity in rows:
                    raise ValueError(f"{key} 重复：{identity!r}")
                rows[identity] = row
            except ValueError as error:
                raise ValueError(f"{path} 第 {line_number} 行：{error}") from error
    if not rows:
        raise ValueError(f"标注清单为空：{path}")
    return rows


def _text_fields(row, name, length=None, *, offset=0):
    """校验转写和非空逐词记录，区间为升序、无重叠的整数半开区间。"""
    transcript = _string(row.get("transcript"), f"{name}.transcript")
    words = row.get("words")
    if not isinstance(words, list) or not words:
        raise ValueError(f"{name}.words 必须为非空列表")
    previous_end = 0
    for index, item in enumerate(words):
        field = f"{name}.words[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{field} 必须为对象")
        _string(item.get("word"), f"{field}.word")
        start = _integer(item.get("start_sample"), f"{field}.start_sample")
        end = _integer(item.get("end_sample"), f"{field}.end_sample", 1)
        if start < previous_end or end <= start or (length is not None and end > length):
            raise ValueError(f"{field} 的词区间为空、重叠或超出波形长度")
        previous_end = end
    if " ".join(item["word"] for item in words) != transcript:
        raise ValueError(f"{name} 的转写与逐词记录不一致")
    if offset:
        words = [{**item, "start_sample": item["start_sample"] + offset, "end_sample": item["end_sample"] + offset}
                 for item in words]
        if words[0]["start_sample"] < 0 or (length is not None and words[-1]["end_sample"] > length):
            raise ValueError(f"{name} 偏移后的词区间超出波形长度")
    return {"transcript": transcript, "words": words}


def _audio_path(value, root, name):
    """解析相对划分根目录的标注音频路径并校验其范围。"""
    value = _string(value, name)
    path = Path(value.replace("\\", "/"))
    if path.is_absolute() or PureWindowsPath(value).drive:
        raise ValueError(f"{name} 必须为相对划分目录的路径")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"{name} 路径超出划分目录：{value}")
    if not resolved.is_file():
        raise FileNotFoundError(f"{name} 音频不存在：{resolved}")
    return resolved


def _target_paths(row, sample, root, target_type, enrollment_paths):
    """校验各目标类型的样本和说话人槽位，再选择本次读取路径。"""
    primary = sample["target_paths"]
    sample_id = sample["sample_id"]
    name = f"样本 {sample_id!r} 的 target_paths_by_type"
    by_type = row.get("target_paths_by_type")
    if not isinstance(by_type, dict) or not by_type or set(by_type) - set(REFERENCE_TYPES):
        raise ValueError(f"{name} 必须提供 early_reb、direct 或 dry 目标路径")
    if target_type is not None and target_type not in by_type:
        raise ValueError(f"样本 {sample_id!r} 未生成 target_type={target_type!r} 的目标 WAV")
    resolved = {}
    for kind, values in by_type.items():
        if not isinstance(values, list) or len(values) != len(primary):
            raise ValueError(f"{name}.{kind} 的路径数量与主 CSV 不一致")
        paths = []
        for index, value in enumerate(values):
            field = f"{name}.{kind}[{index}]"
            path = _audio_path(value, root, field)
            expected = root / reference_relative_path(sample_id, kind, index)
            if path != expected:
                raise ValueError(f"{field} 与样本编号或说话人槽位不一致：{path}")
            if path == sample["mixture_path"] or path in enrollment_paths:
                raise ValueError(f"{field} 不能同时作为混合或注册 WAV")
            paths.append(path)
        resolved[kind] = paths
    primary_type = next((kind for kind, paths in resolved.items() if paths == primary), None)
    if primary_type is None:
        raise ValueError(f"{name} 的目标路径与主 CSV 不一致")
    return (primary_type, primary) if target_type is None else (target_type, resolved[target_type])


def _read_wave(path, name, sample_rate, channels=None, frames=None):
    """核对 WAV 音频头及实际内容，返回 [通道,采样点] 波形。"""
    with sf.SoundFile(path) as stream:
        if stream.format not in {"WAV", "WAVEX", "RF64"}:
            raise ValueError(f"{name} 必须为 WAV：{path}")
        if stream.samplerate != sample_rate:
            raise ValueError(f"{name} 的采样率为 {stream.samplerate}，预期 {sample_rate}：{path}")
        if channels is not None and stream.channels != channels:
            raise ValueError(f"{name} 的通道数为 {stream.channels}，预期 {channels}：{path}")
        if stream.frames < 1 or (frames is not None and stream.frames != frames):
            raise ValueError(f"{name} 的波形长度无效或与配对数据不一致：{path}")
        expected_frames = stream.frames
        audio = stream.read(dtype="float32", always_2d=True)
    if audio.shape[0] != expected_frames or not np.isfinite(audio).all():
        raise ValueError(f"{name} 的波形读取不完整或包含非有限数值：{path}")
    return torch.from_numpy(np.ascontiguousarray(audio.T))


class AnnotationDataset(Dataset):
    """使用同一划分下的主 CSV、annotations.jsonl 和 enrollment.jsonl。"""

    def __init__(self, csv_path, speaker_index=None, *, target_type=None, sample_rate=None, num_channels=None):
        """指定主 CSV、可选的零基说话人序号和目标类型。"""
        if target_type is not None and target_type not in REFERENCE_TYPES:
            raise ValueError("target_type 必须为 early_reb、direct、dry 或 null")
        self.csv_path = Path(csv_path).expanduser().resolve()
        root = self.csv_path.parent
        self.speaker_index = None if speaker_index is None else _integer(speaker_index, "speaker_index")
        self.num_channels = None if num_channels is None else _integer(num_channels, "num_channels", 1)
        self.samples = read_metadata(self.csv_path, "doa_separation")
        self._samples_by_id = {sample["sample_id"]: sample for sample in self.samples}
        self._enrollments = self._load_enrollments(root)
        rates = {row["sample_rate"] for row in self._enrollments.values()}
        if len(rates) != 1:
            raise ValueError(f"同一划分的注册清单必须使用同一采样率：{root}")
        self.sample_rate = rates.pop()
        if sample_rate is not None and self.sample_rate != _integer(sample_rate, "sample_rate", 1):
            raise ValueError(f"注册清单采样率为 {self.sample_rate}，预期 {sample_rate}")
        self._annotations = self._load_annotations(root, target_type)

    @staticmethod
    def _load_enrollments(root):
        """读取注册记录，检查原句标识、WAV 路径和逐词区间。"""
        result = {}
        seen_paths = set()
        for identity, row in _read_jsonl(root / "enrollment.jsonl", "enrollment_id").items():
            name = f"注册记录 {identity!r}"
            path = _audio_path(row.get("enrollment_path"), root, f"{name}.enrollment_path")
            if path in seen_paths:
                raise ValueError(f"多个 enrollment_id 引用同一注册路径：{path}")
            seen_paths.add(path)
            length = _integer(row.get("num_samples"), f"{name}.num_samples", 1)
            result[identity] = {
                "enrollment_id": identity,
                "speaker_id": _string(row.get("speaker_id"), f"{name}.speaker_id"),
                "enrollment_path": path,
                "utterance_id": _string(row.get("utterance_id"), f"{name}.utterance_id"),
                "start_sample": _integer(row.get("start_sample"), f"{name}.start_sample"),
                "num_samples": length,
                "sample_rate": _integer(row.get("sample_rate"), f"{name}.sample_rate", 1),
                **_text_fields(row, name, length),
            }
        return result

    def _load_annotations(self, root, target_type):
        """按主 CSV 校验每条标注的样本键及说话人顺序。"""
        rows = _read_jsonl(root / "annotations.jsonl", "sample_id")
        missing, extra = self._samples_by_id.keys() - rows.keys(), rows.keys() - self._samples_by_id.keys()
        if missing or extra:
            raise ValueError(
                f"标注与主 CSV 的 sample_id 不一致，缺失 {len(missing)} 条 {sorted(missing)[:5]}，"
                f"额外 {len(extra)} 条 {sorted(extra)[:5]}"
            )
        enrollment_paths = {row["enrollment_path"] for row in self._enrollments.values()}
        result = {}
        for sample_id, sample in self._samples_by_id.items():
            name = f"样本 {sample_id!r}"
            paths = [sample["mixture_path"], *sample["target_paths"]]
            if any(not path.is_relative_to(root) for path in paths):
                raise ValueError(f"{name} 的混合或目标路径超出划分目录")
            if any(path in enrollment_paths for path in paths):
                raise ValueError(f"{name} 的混合或目标 WAV 同时被用作注册 WAV")
            annotation = rows[sample_id]
            speakers = annotation.get("speakers")
            count = sample["num_speakers"]
            if not isinstance(speakers, list) or len(speakers) != count or count != sample["target_count"]:
                raise ValueError(f"{name} 的场景人数、标注数量与目标音频数量不一致")
            chosen_type, target_paths = _target_paths(annotation, sample, root, target_type, enrollment_paths)
            seen_speakers = set()
            speaker_rows = []
            for index, row in enumerate(speakers):
                field = f"{name}.speakers[{index}]"
                if not isinstance(row, dict) or _integer(row.get("speaker_index"), f"{field}.speaker_index") != index:
                    raise ValueError(f"{field} 的 speaker_index 必须与主 CSV 的零基顺序一致")
                speaker_id = _string(row.get("speaker_id"), f"{field}.speaker_id")
                if speaker_id in seen_speakers:
                    raise ValueError(f"{name} 的 speaker_id 重复：{speaker_id!r}")
                seen_speakers.add(speaker_id)
                enrollment_id = _string(row.get("enrollment_id"), f"{field}.enrollment_id")
                enrollment = self._enrollments.get(enrollment_id)
                if enrollment is None or enrollment["speaker_id"] != speaker_id:
                    raise ValueError(f"{field} 的注册记录不存在或说话人不匹配：{enrollment_id!r}")
                offset_key = f"{chosen_type}_word_offset_samples"
                if chosen_type == "direct":
                    offset = row.get(offset_key)
                else:
                    offset = row.get(offset_key, 0) if chosen_type == "dry" else 0
                if type(offset) is not int:
                    raise ValueError(f"{field}.{offset_key} 必须为整数")
                speaker_rows.append({
                    "speaker_index": index,
                    "speaker_id": speaker_id,
                    "enrollment_id": enrollment_id,
                    **_text_fields(row, field, offset=offset),
                })
            result[sample_id] = {"speakers": speaker_rows, "target_type": chosen_type, "target_paths": target_paths}
        return result

    def get_sample(self, sample_id, speaker_index=None):
        """按样本 ID 读取完整混合和选定目标类型的波形与共用标注。"""
        sample = self._samples_by_id[sample_id]
        annotation = self._annotations[sample_id]
        speakers = annotation["speakers"]
        if speaker_index is None:
            selected = list(range(len(speakers)))
        else:
            index = _integer(speaker_index, "speaker_index")
            if index >= len(speakers):
                raise ValueError(f"样本 {sample_id!r} 的 speaker_index={index} 超出 {len(speakers)} 路目标")
            selected = [index]
        name = f"样本 {sample_id!r}"
        mixture = _read_wave(sample["mixture_path"], f"{name} 混合", self.sample_rate, channels=self.num_channels)
        length = mixture.shape[-1]
        for row in speakers:
            if row["words"][-1]["end_sample"] > length:
                raise ValueError(f"{name} 第 {row['speaker_index']} 路的词区间超出目标 WAV 长度")

        targets, directions, selected_speakers = [], [], []
        for index in selected:
            targets.append(_read_wave(
                annotation["target_paths"][index], f"{name} 第 {index} 路目标", self.sample_rate,
                channels=1, frames=length,
            )[0])
            directions.append(sample["speaker_doas_deg"][index])
            speaker = copy.deepcopy(speakers[index])
            enrollment = copy.deepcopy(self._enrollments[speaker["enrollment_id"]])
            enrollment["waveform"] = _read_wave(
                enrollment["enrollment_path"], f"{name} 第 {index} 路注册", self.sample_rate,
                channels=1, frames=enrollment["num_samples"],
            )[0]
            speaker["enrollment"] = enrollment
            selected_speakers.append(speaker)
        return {
            "sample_id": sample_id, "mixture": mixture, "targets": torch.stack(targets),
            "target_type": annotation["target_type"],
            "speaker_doas_deg": torch.tensor(directions, dtype=torch.float32), "speakers": selected_speakers,
            "target_indices": selected, "target_count": len(selected), "num_speakers": len(speakers),
            "sample_rate": self.sample_rate, "valid_length": length,
        }

    def __getitem__(self, index):
        """按主 CSV 行号读取样本，并应用构造时设置的说话人序号。"""
        return self.get_sample(self.samples[index]["sample_id"], self.speaker_index)

    def __len__(self):
        """返回划分中的混合条数。"""
        return len(self.samples)
