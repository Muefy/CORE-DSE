"""规划完整词语音窗口，以及各说话人独立且与混合互斥的注册池。"""

from bisect import bisect_right
from pathlib import PurePosixPath, PureWindowsPath

from data.audio.audio_quality import UnusableAudioError, require_audio_energy
from data.audio.waveform_preparation import read_enrollment_waveform, read_speech_waveform
from data.audio.word_timestamps import read_word_timestamps
from data.output.audio_paths import sample_number
from data.runtime.random_seed import make_rng, stage_seed


def _samples(config, key):
    """将毫秒保护量按实际采样率转换为采样点。"""
    return round(config[key] * config["sample_rate"] / 1000)


def _windows(record, words, frames, guard, tail_guard=0, max_padding=0, final=True):
    """枚举可行的首词起点，每个起点保留最靠后的完整末词。"""
    starts = [word["start_sample"] for word in words]
    ends = [word["end_sample"] for word in words]
    end_guard = max(guard, tail_guard)
    for first, word in enumerate(words):
        latest_start = word["start_sample"] - guard
        earliest_start = ends[first - 1] + guard if first else 0
        if latest_start < earliest_start:
            continue
        last = bisect_right(ends, latest_start + frames - end_guard, lo=first) - 1
        while last >= first:
            next_start = starts[last + 1] - guard if last + 1 < len(words) else record["frames"]
            word_end = ends[last]
            if next_start >= word_end + guard:
                if not final:
                    yield latest_start, word_end + guard, first, last + 1
                    break
                # 起点可在首词前的静音内移动，使恰好定长的终点也落在合法区间。
                start = min(latest_start, next_start + max_padding - frames)
                if start < earliest_start:
                    break
                if start + frames >= word_end + end_guard:
                    yield start, min(start + frames, next_start), first, last + 1
                    break
            last -= 1


def _attach_words(output, words, first, stop, start, offset):
    """将原文件采样点换算成当前拼接波形的相对采样点。"""
    output.extend({
        "word": word["word"],
        "start_sample": offset + word["start_sample"] - start,
        "end_sample": offset + word["end_sample"] - start,
    } for word in words[first:stop])


def _transcript(words):
    """依照有效词的时间顺序生成当前片段的文本。"""
    return " ".join(item["word"] for item in words)


def _safe_speaker_id(speaker_id):
    """拒绝不能跨平台安全用于注册文件名的说话人 ID。"""
    windows_name = PureWindowsPath(speaker_id)
    if (speaker_id in {".", ".."} or len(PurePosixPath(speaker_id).parts) != 1
            or windows_name.is_reserved() or speaker_id[-1] in " ."
            or any(char in '<>:"/\\|?*' or ord(char) < 32 for char in speaker_id)):
        raise ValueError(f"说话人 ID 不能用于注册文件名：{speaker_id!r}")


def _plan_enrollments(options, word_timestamps, speaker_id, config, segment_record, rng):
    """验证每条注册的实际窗口，保留独立原录音并有界重选无效内容。"""
    split, sample_rate = config["split"], config["sample_rate"]
    frames = round(config["enrollment_duration"] * sample_rate)
    remaining = [(record, windows) for record, windows in options if windows]
    required = config["enrollment_count"]
    if len(remaining) < required:
        raise UnusableAudioError(f"只有 {len(remaining)} 个可用的独立注册文件，要求 {required}")
    selected = []
    for slot in range(required):
        failures = []
        for retry in range(config.get("enrollment_max_retries", 32)):
            # 第一次保持原先文件顺序和窗口抽样；内容失败才使用独立流。
            option_index = retry % len(remaining)
            record, windows = remaining[option_index]
            if retry == 0:
                window_rng = rng
                seed = stage_seed(config["seed"], split, 0, f"enrollment_pool:{speaker_id}")
            else:
                stage = f"enrollment_content:{speaker_id}"
                window_rng = make_rng(config["seed"], split, 0, stage, slot, retry)
                seed = stage_seed(config["seed"], split, 0, stage, slot, retry)
            start, end, first, stop = windows[int(window_rng.randint(len(windows)))]
            words = []
            _attach_words(words, read_word_timestamps(record, word_timestamps), first, stop, start, 0)
            candidate = {
                "speaker_id": speaker_id, "enrollment_id": f"{speaker_id}_{slot:02d}",
                "utterance_id": PurePosixPath(record["relative_path"]).stem, "start_sample": start,
                "num_samples": frames, "sample_rate": sample_rate, "transcript": _transcript(words),
                "words": words, "segments": [segment_record(record, start, end - start)], "channel": 0,
                "enrollment_retry": retry, "seed": seed,
            }
            try:
                audio = read_enrollment_waveform(candidate, sample_rate)
                require_audio_energy(audio, f"注册语音 {candidate['enrollment_id']}",
                                     wav_subtype=config.get("wav_subtype", "PCM_16"))
            except UnusableAudioError as error:
                failures.append({"retry": retry, "seed": seed,
                                 "segments": candidate["segments"], "reason": str(error)})
                continue
            candidate["rejected_candidates"] = failures
            selected.append((record, candidate))
            remaining.pop(option_index)
            break
        else:
            raise UnusableAudioError(f"注册 {speaker_id}_{slot:02d} 在 "
                                     f"{config.get('enrollment_max_retries', 32)} 次内无有效窗口；"
                                     f"最后候选：{failures[-3:]}")
    return selected


def build_enrollment_pool(speech_index, word_timestamps, config, segment_record, *, progress=None):
    """为每位说话人预制独立注册，保留可拼接的混合候选和筛查统计。"""
    split, sample_rate = config["split"], config["sample_rate"]
    enrollment_frames = round(config["enrollment_duration"] * sample_rate)
    mix_frames = round(config["duration"] * sample_rate)
    guard = _samples(config, "word_guard_ms")
    tail_guard = _samples(config, "target_tail_guard_ms")
    entries, mix_files, ids_by_speaker, problems = [], {}, {}, []
    mix_file_count = 0
    safe_speaker_ids = set()
    for scanned, speaker_id in enumerate(speech_index["speaker_ids"]):
        if progress is not None:
            progress(scanned)
        _safe_speaker_id(speaker_id)
        if speaker_id.casefold() in safe_speaker_ids:
            raise ValueError(f"说话人 ID 在大小写不敏感的注册目录冲突：{speaker_id!r}")
        safe_speaker_ids.add(speaker_id.casefold())
        rng = make_rng(config["seed"], split, 0, f"enrollment_pool:{speaker_id}")
        files = [record for record in speech_index["files"][speaker_id] if "word_timestamp_offset" in record]
        # 仅在处理当前说话人时保留这几条录音的候选窗口。
        options = []
        for position in rng.permutation(len(files)):
            record = files[int(position)]
            words = read_word_timestamps(record, word_timestamps)
            windows = list(_windows(record, words, enrollment_frames, guard))
            options.append((record, windows))
        required = config["enrollment_count"]
        try:
            selected = _plan_enrollments(options, word_timestamps, speaker_id, config, segment_record, rng)
        except UnusableAudioError as error:
            problems.append(f"{speaker_id}: {error}")
            continue
        excluded = {record["relative_path"] for record, _ in selected}
        mix_records = []
        for record in files:
            if record["relative_path"] not in excluded:
                words = read_word_timestamps(record, word_timestamps)
                if next(_windows(record, words, mix_frames - tail_guard, guard, final=False), None):
                    mix_records.append(record)
        if not mix_records:
            problems.append(f"{speaker_id}: 排除注册整条录音后没有可混合的完整词文件")
            continue
        enrollment_ids = [f"{speaker_id}_{slot:02d}" for slot in range(required)]
        try:
            plan_aligned_speech(
                mix_records, word_timestamps, speaker_id, 0, enrollment_ids, config, 0, mix_frames, segment_record,
            )
        except UnusableAudioError as error:
            problems.append(f"{speaker_id}: 保留 {len(mix_records)} 个混合文件，{error}")
            continue
        mix_files[speaker_id] = mix_records
        mix_file_count += len(mix_records)
        ids_by_speaker[speaker_id] = enrollment_ids
        entries.extend(candidate for _, candidate in selected)
    if progress is not None:
        progress(len(speech_index["speaker_ids"]))
    if problems:
        raise ValueError(f"{split} 词级与注册预检失败，涉及 {len(problems)} 名说话人："
                         + "；".join(problems[:10])
                         + f"。词级时间戳候选统计：{word_timestamps['statuses']}")
    return mix_files, ids_by_speaker, entries, mix_file_count


def plan_aligned_speech(records, word_timestamps, speaker_id, slot, ids, config, index, frames, segment_record,
                        *, retry_start=0):
    """同说话人内有界重抽完整词与非静音内容，保留最后一个词的保护区。"""
    if not records or not ids:
        raise ValueError("语音候选和注册标识均不能为空")
    if type(retry_start) is not int or retry_start < 0:
        raise ValueError("语音 retry_start 必须为非负整数")
    split = config["split"]
    guard = _samples(config, "word_guard_ms")
    tail_guard = _samples(config, "target_tail_guard_ms")
    max_padding = _samples(config, "max_tail_padding_ms")
    stage = "speaker_word_audio"
    failures = []
    for retry in range(retry_start, retry_start + config["speech_max_retries"]):
        rng = make_rng(config["seed"], split, index, stage, slot, retry)
        segments, words = [], []
        offset = 0
        while offset < frames:
            record = records[int(rng.randint(len(records)))]
            original_words = read_word_timestamps(record, word_timestamps)
            remaining = frames - offset
            final = list(_windows(record, original_words, remaining, guard, tail_guard, max_padding))
            if final:
                start, end, first, stop = final[int(rng.randint(len(final)))]
                segments.append(segment_record(record, start, end - start))
                _attach_words(words, original_words, first, stop, start, offset)
                padding = frames - (offset + end - start)
                enrollment_rng = make_rng(config["seed"], split, index, "speaker_enrollment", slot)
                candidate = {
                    "speaker_id": speaker_id, "speaker_index": slot, "channel": 0, "frames": frames,
                    "sample_rate": config["sample_rate"], "seed": stage_seed(config["seed"], split, index, stage, slot, retry),
                    "speech_retry": retry, "segments": segments, "words": words, "transcript": _transcript(words),
                    "enrollment_id": ids[int(enrollment_rng.randint(len(ids)))],
                    "tail_padding": padding, "tail_guard_samples": tail_guard,
                }
                try:
                    read_speech_waveform(candidate, config["sample_rate"], frames)
                except UnusableAudioError as error:
                    failures.append({"retry": retry, "seed": candidate["seed"],
                                     "segments": segments, "reason": str(error)})
                    break
                candidate["rejected_candidates"] = failures
                return candidate
            # 中间窗应给最后一个完整词及其保护区保留空间。
            available = remaining - max(1, tail_guard + 2 * guard)
            middle = list(_windows(record, original_words, available, guard, final=False))
            if not middle:
                break
            start, end, first, stop = middle[int(rng.randint(len(middle)))]
            segments.append(segment_record(record, start, end - start))
            _attach_words(words, original_words, first, stop, start, offset)
            offset += end - start
    raise UnusableAudioError(f"{split}/{sample_number(index + 1, config['num_samples'])} 说话人 {speaker_id!r} 在 "
                             f"{config['speech_max_retries']} 次内无法拼接 {frames} 个采样点的非静音完整词语音；"
                             f"最后拒绝候选：{failures[-3:]}")
