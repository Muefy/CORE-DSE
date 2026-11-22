"""持久复用素材音频头、噪声划分与注册候选池，保持抽样及复现身份不变。"""

import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path

import soundfile as sf

from data.audio.aligned_audio import build_enrollment_pool
from data.audio.audio_plan import _segment
from data.audio.corpus_cache import CorpusCache, file_fingerprint, speech_pool_rules
from data.audio.word_timestamps import scan_word_timestamps
from data.runtime.random_seed import RANDOM_RULE_VERSION, make_rng, stage_seed
from data.runtime.synthesis_args import SPLITS, max_sampled_speaker_count, resolve_split


def _json_sha256(value):
    """对稳定排序后的来源身份记录计算校验值。"""
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _path_key(path):
    """使用规范绝对路径识别重复文件及 Windows 大小写别名。"""
    return os.path.normcase(str(Path(path).resolve()))


def _audio_record(path, root, sample_rate, cache):
    """只读取音频头，检查文件身份、长度及采样率并生成基础记录。"""
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"音频文件不存在：{path}")
    try:
        relative = path.relative_to(root).as_posix()
    except ValueError as error:
        raise ValueError(f"音频路径超出指定语料根目录：{path}") from error
    key = _path_key(path)
    stat = path.stat()
    header = cache.header(key, stat)
    if header is None:
        try:
            info = sf.info(str(path))
        except (RuntimeError, OSError) as error:
            raise ValueError(f"无法读取音频头：{path}；{error}") from error
        after = path.stat()
        if (after.st_size, after.st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
            raise ValueError(f"读取音频头时文件发生变化：{path}")
        header = {"frames": int(info.frames), "sample_rate": int(info.samplerate), "channels": int(info.channels),
                  "size_bytes": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}
        cache[key] = header
    if header["frames"] <= 0 or header["channels"] <= 0:
        raise ValueError(f"音频为空或通道数无效：{path}")
    if header["sample_rate"] != sample_rate:
        raise ValueError(f"采样率不匹配：{path}，实际 {header['sample_rate']}，配置 {sample_rate}")
    return {"path": str(path), "relative_path": relative, **header}


def _resolve_utterance(root, origin_path, subset):
    """解析原始 utterance 路径，并检查标注的 subset 与真实路径一致。"""
    supplied = Path(origin_path.replace("\\", "/")).expanduser()
    candidates = [supplied] if supplied.is_absolute() else [root / supplied]
    if not supplied.is_absolute() and (not supplied.parts or supplied.parts[0] != subset):
        candidates.append(root / subset / supplied)
    path = next((candidate.resolve() for candidate in candidates if candidate.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"origin_path 无法定位：{origin_path!r}，语料根目录为 {root}")
    try:
        relative = path.relative_to(root)
    except ValueError as error:
        raise ValueError(f"origin_path 指向语料根目录之外：{path}") from error
    if not relative.parts or relative.parts[0] != subset:
        raise ValueError(f"CSV subset={subset!r} 与实际音频路径不一致：{path}")
    return path


def _build_speech_index(config, split, cache, report):
    """建立选中划分的说话人索引，任何无效行均明确失败。"""
    label = f"{split} 语音索引"
    scanned = 0
    report(label, scanned)
    root = Path(config["librispeech_root"]).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"LibriSpeech 根目录不存在：{root}")
    csv_paths = config["train_csvs"] if split == "train" else [config[f"{split}_csv"]]
    files = {}
    known_paths = {}
    csv_records = []
    allowed_subsets = {"train-clean-100", "train-clean-360"} if split == "train" else {"dev-clean" if split == "valid" else "test-clean"}
    for configured_path in csv_paths:
        csv_path = Path(configured_path).resolve()
        if not csv_path.is_file():
            raise FileNotFoundError(f"{split} 的语音 CSV 不存在：{csv_path}")
        row_count = 0
        csv_bytes = csv_path.read_bytes()
        with io.StringIO(csv_bytes.decode("utf-8-sig"), newline="") as stream:
            reader = csv.DictReader(stream)
            required = {"speaker_ID", "subset", "origin_path"}
            if reader.fieldnames is None or required - set(reader.fieldnames):
                raise ValueError(f"CSV 缺少字段 {sorted(required - set(reader.fieldnames or []))}：{csv_path}")
            for line, row in enumerate(reader, start=2):
                row_count += 1
                try:
                    values = {key: row.get(key) for key in required}
                    if any(not isinstance(value, str) or not value.strip() for value in values.values()):
                        raise ValueError("speaker_ID、subset、origin_path 均不能为空")
                    speaker_id, subset, origin_path = (values[key].strip() for key in ("speaker_ID", "subset", "origin_path"))
                    if subset not in allowed_subsets:
                        raise ValueError(f"{split} 不接受 subset={subset!r}")
                    if csv_path.stem in {"train-clean-100", "train-clean-360", "dev-clean", "test-clean"} and subset != csv_path.stem:
                        raise ValueError(f"subset={subset!r} 与索引文件名 {csv_path.name!r} 不一致")
                    path = _resolve_utterance(root, origin_path, subset)
                    key = _path_key(path)
                    if key in known_paths:
                        raise ValueError(f"同一音频重复出现或关联多个说话人：{path}，已有说话人 {known_paths[key]!r}")
                    record = _audio_record(path, root, config["sample_rate"], cache)
                    parts = Path(record["relative_path"]).parts
                    if len(parts) != 4 or parts[1] != speaker_id or not path.stem.startswith(f"{speaker_id}-{parts[2]}-"):
                        raise ValueError(f"说话人或原始语句 ID 与 LibriSpeech 路径不符：{path}")
                    record.update({"speaker_id": speaker_id, "subset": subset})
                    files.setdefault(speaker_id, []).append(record)
                    known_paths[key] = speaker_id
                except (ValueError, FileNotFoundError) as error:
                    raise type(error)(f"{csv_path} 第 {line} 行：{error}") from error
                scanned += 1
                report(label, scanned)
        if row_count == 0:
            raise ValueError(f"CSV 中没有语音记录：{csv_path}")
        csv_records.append({"path": str(csv_path), "sha256": hashlib.sha256(csv_bytes).hexdigest(), "rows": row_count})
    speaker_ids = sorted(files)
    if not speaker_ids:
        raise ValueError(f"{split} 没有可用说话人")
    maximum = max_sampled_speaker_count(config)
    if len(speaker_ids) < maximum:
        raise ValueError(f"{split} 只有 {len(speaker_ids)} 名说话人，少于配置的最大人数 {maximum}")
    for records in files.values():
        records.sort(key=lambda record: record["relative_path"])
    return {"speaker_ids": speaker_ids, "files": files, "csvs": csv_records, "root": str(root)}


def _record_identity(record):
    """提取路径、音频头和文件属性摘要，此摘要不代表完整内容哈希。"""
    return {key: record[key] for key in ("relative_path", "frames", "sample_rate", "channels", "size_bytes", "mtime_ns")}


def _partition_noise(config, cache, report):
    """用固定全库建立三个互斥噪声池，不受本次生成划分和样本数影响。"""
    label = "噪声文件扫描"
    report(label, 0)
    root = Path(config["noise_root"]).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"噪声根目录不存在：{root}")
    candidates = []
    for path in root.rglob("*"):
        if path.suffix.lower() == ".wav" and path.is_file():
            candidates.append(path)
            report(label, len(candidates))
    candidates.sort(key=lambda path: path.relative_to(root).as_posix())
    if not candidates:
        raise ValueError(f"噪声根目录中没有 WAV 文件：{root}")
    records = []
    known = set()
    label = "噪声音频头校验"
    report(label, 0, len(candidates))
    for path in candidates:
        key = _path_key(path)
        if key in known:
            raise ValueError(f"噪声库包含重复文件路径或链接别名：{path}")
        known.add(key)
        records.append(_audio_record(path, root, config["sample_rate"], cache))
        report(label, len(records), len(candidates))
    cache.prune_noise(root, known)
    dependencies = {"root": str(root), "records": _json_sha256([_record_identity(record) for record in records]),
                    "seed": config["seed"], "ratios": list(config["noise_split_ratios"]),
                    "random_rule_version": RANDOM_RULE_VERSION, "partition_rule": 1}

    def build():
        """保持原随机排列和最大余数划分规则，构建三个互斥噪声池。"""
        ratios = config["noise_split_ratios"]
        positive = [index for index, ratio in enumerate(ratios) if ratio > 0.0]
        if len(records) < len(positive):
            raise ValueError(f"噪声文件只有 {len(records)} 个，无法划分为 {len(positive)} 个非空互斥池")
        expected = [len(records) * ratio for ratio in ratios]
        counts = [math.floor(value) for value in expected]
        order = sorted(range(3), key=lambda index: (-(expected[index] - counts[index]), index))
        for index in order[:len(records) - sum(counts)]:
            counts[index] += 1
        # 小语料在比例舍入后仍为每个正比例划分保留至少一个独立文件。
        for index in positive:
            if counts[index] == 0:
                donor = max(positive, key=lambda item: (counts[item], -item))
                counts[donor] -= 1
                counts[index] += 1
        permutation = make_rng(config["seed"], "all", 0, "noise_corpus_partition").permutation(len(records))
        pools = {}
        start = 0
        for split, count in zip(SPLITS, counts):
            pools[split] = sorted((records[int(index)] for index in permutation[start:start + count]), key=lambda record: record["relative_path"])
            start += count
            if split in config["splits"] and not pools[split]:
                raise ValueError(f"{split} 的噪声池为空，请调整 noise_split_ratios")
        identity = {
            "root": str(root), "partition_rule": "seeded_permutation_largest_remainder_nonempty_v1",
            "partition_seed": stage_seed(config["seed"], "all", 0, "noise_corpus_partition"),
            "requested_ratios": list(ratios), "file_count": len(records),
            "index_sha256": _json_sha256([_record_identity(record) for record in records]),
            "splits": {split: {"file_count": len(pool), "index_sha256": _json_sha256([_record_identity(record) for record in pool])} for split, pool in pools.items()},
        }
        return {"pools": pools, "identity": identity}

    result = cache.derived("noise", dependencies, build)
    for split in config["splits"]:
        if not result["pools"][split]:
            raise ValueError(f"{split} 的噪声池为空，请调整 noise_split_ratios")
    return result["pools"], result["identity"]


def _prepare_speech_pool(index, identity, effective, split, report):
    """按现有词边界和注册互斥规则构建一个划分的完整候选池。"""
    identity = dict(identity)
    all_records = [record for records in index["files"].values() for record in records]
    word_timestamps = scan_word_timestamps(
        effective["word_timestamp_paths"][split], all_records, effective["sample_rate"], split,
        progress=lambda count: report(f"{split} 词级时间戳", count),
    )
    try:
        mix_files, ids_by_speaker, entries, mix_file_count = build_enrollment_pool(
            index, word_timestamps, effective, _segment,
            progress=lambda count: report(f"{split} 注册池预检", count, len(index["speaker_ids"])),
        )
    except ValueError as error:
        raise ValueError(f"{error}；{split} 词级时间戳预检统计：{word_timestamps['statuses']}，"
                         f"异常示例：{word_timestamps['unusable_examples']}") from error
    index["files"] = mix_files
    index["word_timestamps"] = word_timestamps
    index["enrollment_ids"] = ids_by_speaker
    identity.update({
        "word_timestamps": word_timestamps,
        "mix_file_count": mix_file_count,
        "mix_index_sha256": _json_sha256([
            {"speaker_id": speaker_id, **_record_identity(record)}
            for speaker_id, records in mix_files.items() for record in records
        ]),
        "enrollment_file_count": len(entries),
        "enrollment_index_sha256": _json_sha256([
            {**{key: entry[key] for key in ("speaker_id", "enrollment_id", "utterance_id",
                                            "start_sample", "num_samples", "words")},
             "relative_path": entry["segments"][0]["relative_path"],
             "waveform_sha256": entry["waveform_sha256"]}
            for entry in entries
        ]),
    })
    return {"index": index, "identity": identity, "enrollment": entries}


def _prepare_indexes(config, cache, progress):
    """复用基础音频头与派生池，校验文件、说话人及噪声划分身份。"""
    speech = {}
    speaker_owners = {}
    file_owners = {}
    speech_identity = {}
    enrollment = {}

    def report(label, scanned, total=None):
        """把扫描进度交给启动器，无终端调用时直接返回。"""
        if progress is not None:
            progress(label, scanned, total)

    for split in config["splits"]:
        effective = resolve_split(config, split)
        index = _build_speech_index(effective, split, cache, report)
        for speaker_id in index["speaker_ids"]:
            if speaker_id in speaker_owners:
                raise ValueError(f"说话人 {speaker_id!r} 同时出现在 {speaker_owners[speaker_id]} 和 {split}")
            speaker_owners[speaker_id] = split
            for record in index["files"][speaker_id]:
                key = _path_key(record["path"])
                if key in file_owners:
                    raise ValueError(f"音频同时用于多个划分：{record['path']}")
                file_owners[key] = split
        ordered = [{"speaker_id": speaker_id, **_record_identity(record)} for speaker_id in index["speaker_ids"] for record in index["files"][speaker_id]]
        speech_identity[split] = {
            "root": index["root"], "csvs": index["csvs"], "speaker_count": len(index["speaker_ids"]),
            "file_count": len(ordered), "index_sha256": _json_sha256(ordered),
        }
        options = ("sample_rate", "seed", "split", "duration", "enrollment_count", "enrollment_duration",
                   "word_guard_ms", "target_tail_guard_ms", "max_tail_padding_ms", "speech_max_retries",
                   "enrollment_max_retries", "wav_subtype")
        dependencies = {"speech": speech_identity[split], "timestamp": file_fingerprint(effective["word_timestamp_paths"][split]),
                        "options": {key: effective[key] for key in options}, "rules": speech_pool_rules()}
        prepared = cache.derived("speech", dependencies, lambda: _prepare_speech_pool(
            index, speech_identity[split], effective, split, report,
        ))
        speech[split], speech_identity[split] = prepared["index"], prepared["identity"]
        enrollment[split] = prepared["enrollment"]
    noise, noise_identity = _partition_noise(config, cache, report)
    for pool in noise.values():
        for record in pool:
            if _path_key(record["path"]) in file_owners:
                raise ValueError(f"同一文件不能同时作为语音和噪声：{record['path']}")
    return {
        "speech": speech, "noise": noise, "enrollment": enrollment,
        "identity": {
            "version": 3, "random_rule_version": RANDOM_RULE_VERSION,
            "quality_rule": "nonzero_candidates_and_encoded_enrollment_v1",
            "speech": speech_identity, "noise": noise_identity,
            "audio_identity_scope": "relative_path_header_size_mtime_plus_enrollment_waveforms",
            "speech_disjointness_checked_splits": list(config["splits"]),
        },
    }


def prepare_indexes(config, *, progress=None):
    """准备选中划分，跨任务复用缓存并单独返回命中统计。"""
    with CorpusCache(config) as cache:
        result = _prepare_indexes(config, cache, progress)
    result["cache_statistics"] = dict(cache.statistics)
    return result
