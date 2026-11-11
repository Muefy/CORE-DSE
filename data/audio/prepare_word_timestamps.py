"""用 MFA 强制对齐或导入已有 TextGrid，生成单个划分的词级时间戳文件。"""

import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
from importlib.util import find_spec
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if sys.path[:1] != [str(PROJECT_ROOT)]:
    sys.path.insert(0, str(PROJECT_ROOT))

# 导入前检查命名空间，避免加载环境中其他同名包。
try:
    _data_spec = find_spec("data")
except ValueError as error:
    raise RuntimeError("无法确认 data 命名空间的来源") from error
_data_paths = getattr(_data_spec, "submodule_search_locations", None) or ()
if (getattr(_data_spec, "origin", None) is not None
        or {Path(path).resolve() for path in _data_paths} != {PROJECT_ROOT / "data"}):
    raise RuntimeError(f"data 命名空间应仅来自 {PROJECT_ROOT / 'data'}，请检查同名包或 PYTHONPATH")

import soundfile as sf

from data.audio.word_timestamps import WORD_TIMESTAMPS_VERSION

args = {
    "librispeech_root": "/data/ssd1/wentao.hua/DataSet/LibriSpeech",  # 原始 LibriSpeech 根目录
    "split": "train",  # 每次准备 train、valid 或 test 的索引
    "speech_csvs": None,  # 可填语音索引路径列表；None 时扫描该划分的全部 FLAC
    "sample_rate": 16000,  # 原始音频与输出词级坐标的采样率
    "output_path": "/data/ssd1/yifei.yang/Datasets/SimMC/word_timestamps/train.words.jsonl",  # 文件名应与 split 对应
    "textgrid_root": None,  # 已有对齐结果目录；None 时在临时工作目录运行 MFA
    "mfa_executable": "mfa",  # MFA 可执行文件，须安装在运行环境中
    "mfa_version": None,  # 导入已有 TextGrid 时填写实际生成所用的 MFA 版本
    "dictionary": "english_mfa",  # MFA 词典名或模型文件路径
    "acoustic_model": "english_mfa",  # MFA 声学模型名或文件路径
    "num_jobs": 8,  # 执行 MFA 时使用的进程数
    "work_root": None,  # 可指定 MFA 临时工作目录的父目录
}

_SUBSETS = {"train": ("train-clean-100", "train-clean-360"), "valid": ("dev-clean",), "test": ("test-clean",)}
_ITEM = re.compile(r"^\s*item \[\d+\]:\s*$", re.MULTILINE)
_INTERVAL = re.compile(r"^\s*intervals \[\d+\]:\s*$", re.MULTILINE)
_WORDS_TIER = re.compile(r"(^|\s+-\s+)words$", re.IGNORECASE)


def _digest(path):
    """以固定大小的数据块计算源文件校验值。"""
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _collect_audio(root, split, csvs):
    """按官方子集和可选输入索引建立原始录音清单。"""
    subsets = _SUBSETS[split]
    if csvs is None:
        paths = []
        for subset in subsets:
            folder = root / subset
            if not folder.is_dir():
                raise FileNotFoundError(f"缺少 LibriSpeech 子集目录：{folder}")
            paths.extend(folder.rglob("*.flac"))
    else:
        if not isinstance(csvs, list) or not csvs:
            raise ValueError("speech_csvs 必须是非空 CSV 路径列表或 None")
        paths = []
        for csv_path in csvs:
            with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as stream:
                rows = csv.DictReader(stream)
                if not {"subset", "origin_path"} <= set(rows.fieldnames or ()):
                    raise ValueError(f"语音 CSV 缺少 subset 或 origin_path：{csv_path}")
                for row in rows:
                    subset = row["subset"]
                    supplied = Path(row["origin_path"].replace("\\", "/"))
                    if subset not in subsets:
                        raise ValueError(f"CSV 子集不属于 {split}：{subset}")
                    if not supplied.is_absolute() and supplied.parts[:1] != (subset,):
                        supplied = Path(subset) / supplied
                    path = (root / supplied).resolve()
                    if path.relative_to(root).parts[:1] != (subset,):
                        raise ValueError(f"CSV 子集与路径不一致：{path}")
                    paths.append(path)
    paths = sorted(path.resolve() for path in paths)
    if not paths or len(set(paths)) != len(paths) or len({path.stem for path in paths}) != len(paths):
        raise ValueError("原始录音为空，或路径／录音 ID 重复")
    for path in paths:
        relative = path.relative_to(root)
        if (len(relative.parts) != 4 or relative.parts[0] not in subsets
                or path.suffix.lower() != ".flac" or not path.is_file()):
            raise ValueError(f"录音路径必须为 子集/说话人/章节/句子.flac：{path}")
    return paths


def _transcripts(paths):
    """按章节读取 LibriSpeech 官方转录，再匹配每条原始录音 ID。"""
    chapter = None
    lines = {}
    for path in paths:
        if chapter != path.parent:
            chapter = path.parent
            transcript_path = chapter / f"{chapter.parent.name}-{chapter.name}.trans.txt"
            lines = {}
            try:
                transcript_lines = transcript_path.read_text(encoding="utf-8-sig").splitlines()
            except FileNotFoundError:
                transcript_lines = []
            for line in transcript_lines:
                if not line.strip():
                    continue
                fields = line.split(maxsplit=1)
                if len(fields) != 2 or fields[0] in lines:
                    raise ValueError(f"转录缺少文本或句子 ID 重复：{transcript_path} / {line}")
                lines[fields[0]] = fields[1].strip()
        yield path, lines.get(path.stem)


def _quoted(value):
    """解码 Praat 引号，保留词内的标点。"""
    if len(value) < 2 or value[0] != '"' or value[-1] != '"':
        raise ValueError(f"TextGrid 字符串无效：{value}")
    return value[1:-1].replace('""', '"')


def _long_intervals(text):
    """读取 MFA 长格式 TextGrid 的唯一词级 tier。"""
    tiers = []
    for tier in _ITEM.split(text)[1:]:
        intervals = _INTERVAL.split(tier)
        fields = dict(re.findall(r"^\s*(class|name)\s*=\s*(.+?)\s*$", intervals[0], re.MULTILINE))
        if _WORDS_TIER.search(_quoted(fields.get("name", '""'))):
            if _quoted(fields.get("class", '""')) != "IntervalTier":
                raise ValueError("TextGrid 词级 tier 不是 IntervalTier")
            words = []
            for interval in intervals[1:]:
                bounds = dict(re.findall(r"^\s*(xmin|xmax|text)\s*=\s*(.+?)\s*$", interval, re.MULTILINE))
                if set(bounds) != {"xmin", "xmax", "text"}:
                    raise ValueError("TextGrid 词级 interval 缺少时间或文本")
                words.append((float(bounds["xmin"]), float(bounds["xmax"]), _quoted(bounds["text"])))
            tiers.append(words)
    return tiers


def _short_intervals(text):
    """读取 Praat 短格式 TextGrid 的唯一词级 tier。"""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    try:
        if lines[4] != "<exists>":
            raise ValueError("短格式 TextGrid 缺少 tier 标记")
        cursor = iter(lines[6:])
        tiers = []
        for _ in range(int(lines[5])):
            tier_type = _quoted(next(cursor))
            name = _quoted(next(cursor))
            next(cursor)
            next(cursor)
            count = int(next(cursor))
            if tier_type == "IntervalTier":
                values = [(float(next(cursor)), float(next(cursor)), _quoted(next(cursor)))
                          for _ in range(count)]
                if _WORDS_TIER.search(name):
                    tiers.append(values)
            elif tier_type == "TextTier":
                for _ in range(count):
                    next(cursor)
                    next(cursor)
            else:
                raise ValueError(f"不支持的 TextGrid tier：{tier_type}")
    except (StopIteration, IndexError) as error:
        raise ValueError("短格式 TextGrid 内容不完整") from error
    return tiers


def _normalized_text(text):
    """比较 MFA 词序与原始转录，允许大小写、标点和词内分割差异。"""
    return "".join(char for char in unicodedata.normalize("NFKC", text).casefold() if char.isalnum())


def read_textgrid(path, frames, sample_rate, transcript):
    """将 TextGrid 词时间转换为原始音频半开采样区间。"""
    encoded = Path(path).read_bytes()
    encoding = "utf-16" if encoded.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    text = encoded.decode(encoding)
    if "TextGrid" not in text[:100]:
        raise ValueError("文件不是 TextGrid")
    tiers = _long_intervals(text) if _ITEM.search(text) else _short_intervals(text)
    if len(tiers) != 1:
        raise ValueError(f"预期一个词级 tier，实际 {len(tiers)} 个")
    previous = 0
    words = []
    for begin, end, label in tiers[0]:
        label = label.strip()
        if not label or label.lower() in {"sil", "sp", "<eps>", "<sil>", "<sp>"}:
            continue
        if not math.isfinite(begin) or not math.isfinite(end):
            raise ValueError("词级时间包含非有限数")
        start_sample, end_sample = round(begin * sample_rate), round(end * sample_rate)
        if end_sample == frames + 1:
            end_sample = frames
        if not previous <= start_sample < end_sample <= frames:
            raise ValueError("词级区间重叠、逆序或超出音频长度")
        if label.lower() in {"<unk>", "<oov>", "spn", "[unk]"}:
            raise ValueError(f"词级区间存在未识别的词：{label}")
        words.append({"word": label, "start_sample": start_sample, "end_sample": end_sample})
        previous = end_sample
    if not words:
        raise ValueError("TextGrid 没有可用词")
    if _normalized_text(" ".join(word["word"] for word in words)) != _normalized_text(transcript):
        raise ValueError("TextGrid 词序与原始 LibriSpeech 转录不符")
    return words


def _asset(value):
    """记录实际 MFA 模型标识，本地模型文件额外记录 SHA256。"""
    path = Path(value).expanduser()
    if path.is_file():
        path = path.resolve()
        return {"path": str(path), "sha256": _digest(path)}
    return {"name": value}


def _run_mfa(work, recordings, config, identity):
    """暂存带说话人层级的配对转录并调用 MFA，原始语料只读。"""
    executable = str(Path(config["mfa_executable"]).expanduser())
    try:
        version = subprocess.check_output([executable, "version"], text=True).strip()
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError(f"无法运行 MFA 或获取版本：{executable}") from error
    if not version:
        raise ValueError("MFA 未返回可记录的版本")
    corpus = work / "corpus"
    corpus.mkdir()
    for audio_path, transcript in recordings:
        if not transcript:
            continue
        speaker_dir = corpus / audio_path.parent.parent.name
        speaker_dir.mkdir(exist_ok=True)
        link = speaker_dir / audio_path.name
        try:
            link.symlink_to(audio_path)
        except OSError:
            try:
                os.link(audio_path, link)
            except OSError as error:
                raise RuntimeError("无法为 MFA 暂存语音链接，请将 work_root 设在语料所在文件系统") from error
        link.with_suffix(".lab").write_text(transcript + "\n", encoding="utf-8")
    output = work / "textgrids"
    command = [
        executable, "align", "--num_jobs", str(config["num_jobs"]), "--output_format", "long_textgrid",
        "--temporary_directory", str(work / "mfa_work"), str(corpus),
        identity["dictionary"].get("path", str(config["dictionary"])),
        identity["acoustic_model"].get("path", str(config["acoustic_model"])), str(output),
    ]
    subprocess.run(command, check=True)
    return output, version


def _write_word_timestamps(destination, root, recordings, textgrid_root, config, identity):
    """逐条转换对齐结果并记录不可用原因，完整写出后才发布时间戳文件。"""
    textgrids = {}
    if not textgrid_root.is_dir():
        raise FileNotFoundError(f"TextGrid 目录不存在：{textgrid_root}")
    for path in textgrid_root.rglob("*"):
        if path.is_file() and path.suffix.lower() == ".textgrid":
            if path.stem in textgrids:
                raise ValueError(f"同一原始句对应多个 TextGrid：{path.stem}")
            textgrids[path.stem] = path
    sample_rate = config["sample_rate"]
    header = {"type": "header", "version": WORD_TIMESTAMPS_VERSION, "split": config["split"],
              "sample_rate": sample_rate, "alignment": identity}
    counts = {"aligned": 0, "unavailable": 0}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=destination.parent,
                                     prefix=destination.name + ".", suffix=".tmp", delete=False) as stream:
        pending = Path(stream.name)
        try:
            stream.write(json.dumps(header, ensure_ascii=False, allow_nan=False) + "\n")
            for audio_path, transcript in recordings:
                info = sf.info(str(audio_path))
                stat = audio_path.stat()
                if info.samplerate != sample_rate or info.frames <= 0:
                    raise ValueError(f"原始音频采样率或长度不符：{audio_path}")
                relative_path = audio_path.relative_to(root).as_posix()
                row = {"relative_path": relative_path, "sample_rate": sample_rate, "frames": info.frames,
                       "audio_size_bytes": stat.st_size, "audio_mtime_ns": stat.st_mtime_ns}
                try:
                    if not transcript:
                        raise ValueError("原始转录缺少这条录音")
                    if audio_path.stem not in textgrids:
                        raise ValueError("没有匹配的 MFA TextGrid")
                    row["words"] = read_textgrid(textgrids[audio_path.stem], info.frames, sample_rate, transcript)
                    row["status"] = "aligned"
                    row["textgrid_sha256"] = _digest(textgrids[audio_path.stem])
                except (UnicodeError, ValueError) as error:
                    row.update(status="unavailable", reason=str(error))
                counts[row["status"]] += 1
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            if not counts["aligned"]:
                raise ValueError("没有可用的词级时间戳")
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            try:
                # 临时文件与目标同目录，硬链接发布可原子拒绝覆盖其他进程的结果。
                os.link(pending, destination)
            except FileExistsError as error:
                raise FileExistsError(f"拒绝覆盖词级时间戳文件：{destination}") from error
        finally:
            stream.close()
            pending.unlink(missing_ok=True)
    return counts


def main(run_args=None):
    """准备一个划分的词级时间戳文件，可直接从 VS Code 运行。"""
    config = {**args, **(run_args or {})}
    if config["split"] not in _SUBSETS:
        raise ValueError("split 必须为 train、valid 或 test")
    for key in ("sample_rate", "num_jobs"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"{key} 必须为正整数")
    root = Path(config["librispeech_root"]).expanduser().resolve()
    destination = Path(config["output_path"]).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"拒绝覆盖词级时间戳文件：{destination}")
    recordings = list(_transcripts(_collect_audio(root, config["split"], config["speech_csvs"])))
    identity = {
        "engine": "Montreal Forced Aligner",
        "dictionary": _asset(config["dictionary"]),
        "acoustic_model": _asset(config["acoustic_model"]),
        "sample_coordinates": "half_open",
    }
    if config["textgrid_root"] is not None:
        version = config["mfa_version"]
        if not isinstance(version, str) or not version.strip():
            raise ValueError("导入已有 TextGrid 时必须填写实际生成所用的 mfa_version")
        identity.update(mode="import_textgrid", version=version.strip())
        counts = _write_word_timestamps(destination, root, recordings, Path(config["textgrid_root"]).resolve(), config, identity)
    else:
        with tempfile.TemporaryDirectory(prefix="core_dse_mfa_", dir=config["work_root"]) as work:
            textgrids, version = _run_mfa(Path(work), recordings, config, identity)
            identity.update(mode="run_mfa", version=version)
            counts = _write_word_timestamps(destination, root, recordings, textgrids, config, identity)
    print(f"词级时间戳文件已保存至 {destination}，有效 {counts['aligned']} 条，不可用 {counts['unavailable']} 条。")
    return counts


if __name__ == "__main__":
    main()
