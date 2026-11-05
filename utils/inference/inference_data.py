"""兼容统一六列与旧 CSV 的全长测试读取，严格检查 DOA、源数和参考对应关系。"""

import ast
import csv
import math
from pathlib import Path

import numpy as np
import soundfile as sf


def _sequence(value, label):
    """安全解析 CSV 列表或元组，不执行 CSV 中的代码。"""
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError) as error:
            raise ValueError(f"{label} 不是有效列表：{value!r}") from error
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{label} 必须为列表或元组")
    return list(value)


def _direction(value, dimension):
    """解析度数方向，归一化方位角并检查俯仰角范围。"""
    values = [float(value)] if dimension == 2 else [float(item) for item in _sequence(value, "DOA")]
    if len(values) != (1 if dimension == 2 else 2) or not all(math.isfinite(item) for item in values):
        raise ValueError(f"DOA 维度或数值不合法：{value!r}")
    values[0] %= 360.0
    if dimension == 3 and abs(values[1]) > 90:
        raise ValueError(f"俯仰角必须位于 [-90,90]：{value!r}")
    return values


def _path(value, folder):
    """解析明确提供的参考路径，并检查文件真实存在。"""
    path = Path(value).expanduser()
    path = (path if path.is_absolute() else Path(folder) / path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"音频文件不存在：{path}")
    return str(path)


def _validate_audio(sample, dataset):
    """统一预检新旧格式的波形头，要求全部参考与 mixture 严格对齐。"""
    info = sf.info(sample["mixture_path"])
    if info.samplerate != dataset["sample_rate"] or info.channels != dataset["num_channels"] or info.frames < 1:
        raise ValueError(f"样本 {sample['uid']} 的采样率、通道数或音频长度不符：{info}")
    for reference in sample["reference_paths"]:
        ref = sf.info(reference)
        if ref.samplerate != info.samplerate or ref.frames != info.frames or ref.channels <= dataset["reference_channel"]:
            raise ValueError(f"样本 {sample['uid']} 参考采样率、长度或 reference_channel 不符：{reference}")
    sample.update(sample_rate=info.samplerate, num_samples=info.frames)
    return sample


def _canonical_samples(dataset, task, csv_path):
    """读取统一六列 CSV，按 target_index 选择单目标或保留全部分离源。"""
    from utils.data.dataloader_extraction import parse_integer, parse_json_list, parse_speaker_directions

    fields = {"sample_id", "mixture_path", "target_paths", "speaker_doas_deg", "num_speakers", "target_index"}
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = set(reader.fieldnames or [])
        if not columns.intersection(fields - {"num_speakers"}):
            return None
        if not fields <= columns:
            raise ValueError(f"统一测试 CSV 六列不完整，缺少：{sorted(fields-columns)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"测试 CSV 没有样本：{csv_path}")
    samples, known = [], set()
    for row in rows:
        uid = str(row["sample_id"] or "").strip()
        if not uid or uid in known or uid in {".", ".."} or any(char in uid for char in '/\\:'):
            raise ValueError(f"sample_id 为空、重复或包含目录分隔符：{uid!r}")
        known.add(uid)
        if not row["mixture_path"]:
            raise ValueError(f"样本 {uid} 的 mixture_path 为空")
        targets = parse_json_list(row["target_paths"], "target_paths")
        if not isinstance(targets, list) or not targets or any(not isinstance(path, str) or not path.strip() for path in targets):
            raise ValueError(f"样本 {uid} 的 target_paths 必须为非空路径列表")
        directions = parse_speaker_directions(row["speaker_doas_deg"], len(targets))
        scene_count = parse_integer(row["num_speakers"], "num_speakers", minimum=1)
        if scene_count != len(targets):
            raise ValueError(f"样本 {uid} 的全源列表数量与 num_speakers 不一致")
        if not str(row["target_index"] or "").strip():
            raise ValueError(f"样本 {uid} 的 target_index 为空")
        selected = parse_integer(row["target_index"], "target_index")
        if not 0 <= selected < len(targets):
            raise ValueError(f"样本 {uid} 的 target_index 越界")
        references = [_path(path, csv_path.parent) for path in targets]
        if len(references) != len(set(references)):
            raise ValueError(f"样本 {uid} 的 target_paths 引用重复文件")
        if task in {"enhancement", "extraction_2d", "extraction_3d"}:
            references = [references[selected]]
            directions = [directions[selected]]
        if dataset["dimension"] == 2:
            directions = [[value[0]] for value in directions]
        if task == "enhancement":
            directions = None
        count = len(references)
        if dataset.get("target_count") is not None and dataset["target_count"] != count:
            raise ValueError(f"样本 {uid} 的监督源数与 dataset.target_count 不符")
        sample = {"uid": uid, "filename": Path(row["mixture_path"]).name,
                  "mixture_path": _path(row["mixture_path"], csv_path.parent), "reference_paths": references,
                  "target_count": count, "scene_speaker_count": scene_count, "doa": directions}
        samples.append(_validate_audio(sample, dataset))
    return samples


def build_samples(dataset, task):
    """在启动模型前建立完整测试清单，拒绝缺失或重复的标注与参考。"""
    if dataset.get("csv_path") and Path(dataset["csv_path"]).is_file():
        canonical = _canonical_samples(dataset, task, Path(dataset["csv_path"]))
        if canonical is not None:
            return canonical
    noisy_dir = Path(dataset["noisy_dir"] or "")
    if not dataset["noisy_dir"] or not noisy_dir.is_dir():
        raise FileNotFoundError(f"测试 mixture 目录不存在：{dataset['noisy_dir']}")
    clean_dir = Path(dataset["clean_dir"]) if dataset["clean_dir"] else None
    if clean_dir is not None and not clean_dir.is_dir():
        raise FileNotFoundError(f"测试参考目录不存在：{clean_dir}")
    csv_path = Path(dataset["csv_path"]) if dataset["csv_path"] else None
    rows = {}
    if csv_path is not None:
        if not csv_path.is_file():
            raise FileNotFoundError(f"测试 CSV 不存在：{csv_path}")
        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if dataset["filename_column"] not in (reader.fieldnames or []):
                raise ValueError(f"CSV 缺少 {dataset['filename_column']}：{csv_path}")
            for row in reader:
                name = row[dataset["filename_column"]].replace("\\", "/")
                if not name or name in rows:
                    raise ValueError(f"CSV 文件名为空或重复：{name!r}")
                rows[name] = row
    if task in {"extraction_2d", "extraction_3d", "doa_separation"} and csv_path is None:
        raise ValueError(f"{task} 必须提供含 DOA 的 csv_path")
    files = sorted(path for path in noisy_dir.rglob("*") if path.is_file() and path.suffix.lower() == ".wav")
    if not files:
        raise ValueError(f"mixture 目录没有 WAV：{noisy_dir}")
    if csv_path is not None and set(rows) != {path.relative_to(noisy_dir).as_posix() for path in files}:
        raise ValueError("CSV 与 mixture 文件清单不一致，存在缺失或多余标注")
    samples = []
    known_uids = set()
    for audio in files:
        name = audio.relative_to(noisy_dir).as_posix()
        row = rows.get(name, {})
        if csv_path is not None and name not in rows:
            raise ValueError(f"mixture 在 CSV 中没有精确匹配：{name}")
        references = []
        raw_references = row.get(dataset["references_column"])
        if raw_references and str(raw_references).strip():
            values = _sequence(raw_references, dataset["references_column"])
            if not values or any(not isinstance(value, str) or not value.strip() for value in values):
                raise ValueError(f"样本 {name} references 必须为非空路径列表")
            references = [_path(value, csv_path.parent) for value in values]
        elif clean_dir is not None:
            reference_name = name
            noisy_suffix, clean_suffix = dataset["noisy_suffix"], dataset["clean_suffix"]
            if noisy_suffix:
                if not name.endswith(noisy_suffix):
                    raise ValueError(f"样本 {name} 不符合 noisy_suffix={noisy_suffix}")
                reference_name = name[:-len(noisy_suffix)] + clean_suffix
            elif clean_suffix:
                raise ValueError("clean_suffix 非空时必须显式提供 noisy_suffix")
            references = [_path(reference_name, clean_dir)]
        if len(set(references)) != len(references):
            raise ValueError(f"样本 {name} 的参考路径重复")
        count = dataset.get("target_count")
        raw_count = row.get(dataset["target_count_column"])
        if raw_count is not None and str(raw_count).strip():
            number = float(raw_count)
            if not math.isfinite(number) or number != int(number) or number < 1:
                raise ValueError(f"样本 {name} 的 target_count 非法")
            if count is not None and count != int(number):
                raise ValueError(f"样本 {name} 的 target_count 与配置不符")
            count = int(number)
        if references:
            if count is not None and count != len(references):
                raise ValueError(f"样本 {name} 的 target_count 与参考数量不符")
            count = len(references)
        if task in {"enhancement", "extraction_2d", "extraction_3d"}:
            if count not in (None, 1):
                raise ValueError(f"单路任务 {task} 的 target_count 必须为 1")
            count = 1
        directions = None
        if task in {"extraction_2d", "extraction_3d"}:
            raw = row.get(dataset["doa_column"])
            if raw is None or not str(raw).strip():
                raise ValueError(f"样本 {name} 缺少 {dataset['doa_column']}，不使用默认 DOA")
            directions = [_direction(raw, dataset["dimension"])]
        elif task == "doa_separation":
            raw = row.get(dataset["doas_column"])
            if raw is None or not str(raw).strip():
                raise ValueError(f"样本 {name} 缺少 {dataset['doas_column']}")
            directions = []
            for value in _sequence(raw, dataset["doas_column"]):
                if dataset["dimension"] == 2 and isinstance(value, (list, tuple)):
                    if len(value) != 1:
                        raise ValueError("二维 doas 每源只能有一个方位角")
                    value = value[0]
                directions.append(_direction(value, dataset["dimension"]))
            if count is None:
                count = len(directions)
            if count != len(directions) or count < 1:
                raise ValueError(f"样本 {name} 的 DOA 数量与 target_count 不符")
        if (count is None and task != "separation") or count is not None and (type(count) is not int or count < 1):
            raise ValueError(f"样本 {name} 无法确定 target_count，请在 CSV 或 dataset 中显式提供")
        uid = name[:-len(dataset["noisy_suffix"])] if dataset["noisy_suffix"] and name.endswith(dataset["noisy_suffix"]) else str(Path(name).with_suffix(""))
        sample = {"uid": uid.replace("\\", "/"), "filename": name,
                  "mixture_path": str(audio.resolve()), "reference_paths": references,
                  "target_count": count, "doa": directions}
        if sample["uid"] in known_uids:
            raise ValueError(f"去除扩展名后的 uid 重复：{sample['uid']}")
        known_uids.add(sample["uid"])
        # 预检只读取音频头，不截取或重采样；完整数值检查在 worker 中进行。
        samples.append(_validate_audio(sample, dataset))
    return samples


def read_sample(sample, dataset):
    """读取完整 [C,T] mixture 与可选 [S,T] 参考，拒绝静音参考和非有限值。"""
    mixture, rate = sf.read(sample["mixture_path"], dtype="float32", always_2d=True)
    mixture = mixture.T.copy()
    if rate != sample["sample_rate"] or mixture.shape != (dataset["num_channels"], sample["num_samples"]):
        raise ValueError(f"mixture 在预检后发生变化：{sample['uid']}")
    if not np.isfinite(mixture).all():
        raise ValueError(f"mixture 含 NaN 或 Inf：{sample['uid']}")
    references = []
    for path in sample["reference_paths"]:
        audio, ref_rate = sf.read(path, dtype="float32", always_2d=True)
        if ref_rate != rate or len(audio) != sample["num_samples"] or audio.shape[1] <= dataset["reference_channel"]:
            raise ValueError(f"参考在预检后发生变化：{path}")
        reference = audio[:, dataset["reference_channel"]]
        if not np.isfinite(reference).all() or not np.any(reference != 0):
            raise ValueError(f"有效参考为全静音或含非有限值：{sample['uid']}，{path}")
        references.append(reference)
    return mixture, np.stack(references) if references else None
