"""校验词级时间戳文件，并按字节偏移读取单条录音的词序列。"""

import hashlib
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path, PurePosixPath


WORD_TIMESTAMPS_VERSION = 1


def _check_word_row(row, expected_frames, sample_rate):
    """读取严格递增且不重叠的半开采样区间。"""
    if type(row.get("sample_rate")) is not int or row["sample_rate"] != sample_rate:
        raise ValueError("词级时间戳文件采样率与原始音频不一致")
    if type(row.get("frames")) is not int or row["frames"] != expected_frames:
        raise ValueError("词级时间戳文件音频帧数与原始音频不一致")
    words = row.get("words")
    if not isinstance(words, list) or not words:
        raise ValueError("没有可用的词级区间")
    previous = 0
    for item in words:
        if not isinstance(item, dict) or set(item) != {"word", "start_sample", "end_sample"}:
            raise ValueError("词级区间必须包含 word、start_sample、end_sample")
        word, start, end = item["word"], item["start_sample"], item["end_sample"]
        if not isinstance(word, str) or not word.strip() or word != word.strip():
            raise ValueError("对齐词必须为去掉首尾空白的非空字符串")
        if type(start) is not int or type(end) is not int or not previous <= start < end <= expected_frames:
            raise ValueError("词级区间重叠、逆序或超出音频长度")
        previous = end
    return words


def _relative_path(row):
    """拒绝越界路径和跨平台解释不一致的对齐键。"""
    value = row.get("relative_path")
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise ValueError("relative_path 必须为语料根下的 POSIX 相对路径")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or value != path.as_posix() or len(path.parts) < 2:
        raise ValueError("relative_path 必须为规范的语料相对路径")
    return value


def scan_word_timestamps(path, audio_records, sample_rate, split, *, progress=None):
    """逐行校验词级时间戳，仅给有效的音频记录附加字节偏移。"""
    if progress is not None:
        progress(0)
    path = Path(path).resolve()
    stat = path.stat()
    records = {record["relative_path"]: record for record in audio_records}
    seen = set()
    statuses = Counter()
    examples = []
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        first = stream.readline()
        digest.update(first)
        try:
            header = json.loads(first.decode("utf-8-sig"))
        except (UnicodeError, json.JSONDecodeError) as error:
            raise ValueError(f"词级时间戳文件首行不是 JSON：{path}") from error
        if (not isinstance(header, dict) or header.get("type") != "header"
                or header.get("version") != WORD_TIMESTAMPS_VERSION or header.get("sample_rate") != sample_rate
                or header.get("split") != split
                or not isinstance(header.get("alignment"), dict)):
            raise ValueError(f"词级时间戳文件首行的版本、划分、采样率或对齐器身份不匹配：{path}")
        line_number = 1
        while True:
            offset = stream.tell()
            raw = stream.readline()
            if not raw:
                break
            line_number += 1
            if progress is not None:
                progress(line_number - 1)
            digest.update(raw)
            try:
                row = json.loads(raw)
                if not isinstance(row, dict):
                    raise ValueError("词级时间戳行必须为 JSON 对象")
                relative_path = _relative_path(row)
                if relative_path in seen:
                    raise ValueError(f"重复的相对路径：{relative_path}")
                seen.add(relative_path)
            except (UnicodeError, ValueError) as error:
                raise ValueError(f"{path} 第 {line_number} 行：{error}") from error
            if relative_path not in records:
                statuses["outside_speech_index"] += 1
                continue
            record = records[relative_path]
            status = row.get("status", "aligned")
            try:
                if status != "aligned":
                    raise ValueError(str(row.get("reason", status)))
                if (row.get("audio_size_bytes"), row.get("audio_mtime_ns")) != (
                    record["size_bytes"], record["mtime_ns"]
                ):
                    raise ValueError("原始音频大小或修改时间与词级时间戳记录不一致")
                _check_word_row(row, record["frames"], sample_rate)
            except ValueError as error:
                statuses["unusable"] += 1
                if len(examples) < 10:
                    examples.append({"relative_path": relative_path, "reason": str(error)})
                continue
            record["word_timestamp_offset"] = offset
            statuses["aligned"] += 1
    after = path.stat()
    if (after.st_size, after.st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
        raise ValueError(f"读取时词级时间戳文件发生变化：{path}")
    missing = sorted(records.keys() - seen)
    statuses["missing"] = len(missing)
    for relative_path in missing[:max(0, 10 - len(examples))]:
        examples.append({"relative_path": relative_path, "reason": "词级时间戳文件没有该路径"})
    return {
        "path": str(path), "sha256": digest.hexdigest(), "version": WORD_TIMESTAMPS_VERSION,
        "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
        "alignment": header["alignment"], "statuses": dict(sorted(statuses.items())),
        "unusable_examples": examples,
    }


@lru_cache(maxsize=256)
def _read_words(path, offset, frames, sample_rate, identity, _timestamp_sha256):
    """每个进程只缓存最近读取的少量词序列。"""
    with Path(path).open("rb") as stream:
        stream.seek(offset)
        row = json.loads(stream.readline())
    if _relative_path(row) != identity:
        raise ValueError(f"词级时间戳文件偏移指向了其他语音：{identity}")
    return _check_word_row(row, frames, sample_rate)


def read_word_timestamps(record, timestamps):
    """按偏移读取录音词序列，同时校验时间戳文件未被替换。"""
    stat = Path(timestamps["path"]).stat()
    if (stat.st_size, stat.st_mtime_ns) != (timestamps["size_bytes"], timestamps["mtime_ns"]):
        raise ValueError(f"扫描后词级时间戳文件发生变化：{timestamps['path']}")
    words = _read_words(timestamps["path"], record["word_timestamp_offset"], record["frames"],
                        record["sample_rate"], record["relative_path"], timestamps["sha256"])
    after = Path(timestamps["path"]).stat()
    if (after.st_size, after.st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
        raise ValueError(f"读取词级区间时，时间戳文件发生变化：{timestamps['path']}")
    return words
