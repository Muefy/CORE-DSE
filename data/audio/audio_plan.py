"""冻结原始语音和噪声区间，规划完整词及注册语音。"""

import math

from data.audio.aligned_audio import plan_aligned_speech
from data.runtime.random_seed import RANDOM_RULE_VERSION, make_rng, stage_seed


def _segment(record, start, frames):
    """记录一个可直接读取的原文件区间及其音频头身份。"""
    return {
        "path": str(record["path"]), "relative_path": str(record["relative_path"]),
        "start": int(start), "frames": int(frames), "file_frames": int(record["frames"]),
        "sample_rate": int(record["sample_rate"]), "channels": int(record["channels"]),
        "size_bytes": int(record["size_bytes"]), "mtime_ns": int(record["mtime_ns"]),
    }


def _speaker_count(config, index):
    """只在人数组的专用随机流中确定总人数，固定值不消耗随机数。"""
    setting = config["speaker_count"]
    if isinstance(setting, int):
        return setting
    lower, upper = setting
    if lower == upper:
        return int(lower)
    rng = make_rng(config["seed"], config["split"], index, "speaker_count")
    return int(rng.choice(list(range(lower, upper + 1)), p=config.get("speaker_probabilities")))


def _plan_noise_audio(records, config, index, frames):
    """冻结噪声文件和起点，用最多两个读取区间描述一个循环周期。"""
    if not records:
        raise ValueError(f"{config['split']} 的噪声池为空")
    rng = make_rng(config["seed"], config["split"], index, "noise_audio")
    record = records[int(rng.randint(len(records)))]
    file_frames = int(record["frames"])
    if file_frames <= 0:
        raise ValueError(f"噪声索引长度无效：{record['path']}")
    start = int(rng.randint(file_frames))
    template_frames = min(file_frames, frames)
    first = min(template_frames, file_frames - start)
    segments = [_segment(record, start, first)]
    if first < template_frames:
        segments.append(_segment(record, 0, template_frames - first))
    return {
        "channel": 0, "sample_rate": int(config["sample_rate"]), "frames": int(frames),
        "seed": stage_seed(config["seed"], config["split"], index, "noise_audio"),
        "segments": segments,
        "loop": {
            "method": "circular_repeat", "start_frame": start, "period_frames": file_frames,
            "template_frames": template_frames, "output_frames": int(frames),
            "repetitions": int(math.ceil(frames / template_frames)),
            "file_wrap_count": int((start + frames - 1) // file_frames), "crossfade_frames": 0,
        },
    }


def plan_audio(indexes, split_config, index):
    """冻结说话人顺序及每个原始片段，声学重试不得重新生成此计划。"""
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError("样本 index 必须为非负整数")
    split = split_config["split"]
    if split not in indexes["speech"] or split not in indexes["noise"]:
        raise ValueError(f"尚未准备 {split} 的语料索引")
    if index >= int(split_config["num_samples"]):
        raise ValueError(f"样本 index={index} 超出当前划分数量")
    frames = int(round(float(split_config["duration"]) * int(split_config["sample_rate"])))
    if frames <= 0:
        raise ValueError("片段采样点数必须为正数")
    speaker_count = _speaker_count(split_config, index)
    speech_index = indexes["speech"][split]
    speaker_ids = speech_index["speaker_ids"]
    if not 1 <= speaker_count <= len(speaker_ids):
        raise ValueError(f"需要 {speaker_count} 名不同说话人，但 {split} 只有 {len(speaker_ids)} 名")
    # 固定全池排列再取前缀，增加人数时不会替换已有说话人或改变源的顺序。
    order = make_rng(split_config["seed"], split, index, "speaker_order").permutation(len(speaker_ids))
    selected = [str(speaker_ids[int(position)]) for position in order[:speaker_count]]
    speech = [
        plan_aligned_speech(
            speech_index["files"][speaker_id], speech_index["word_timestamps"], speaker_id, slot,
            speech_index["enrollment_ids"][speaker_id], split_config, index, frames, _segment,
        )
        for slot, speaker_id in enumerate(selected)
    ]
    return {
        "version": 3, "random_rule_version": RANDOM_RULE_VERSION,
        "split": split, "index": int(index), "sample_id": f"{index + 1:06d}",
        "sample_rate": int(split_config["sample_rate"]), "frames": frames,
        "num_speakers": int(speaker_count), "speaker_ids": selected, "target_index": 0,
        "speaker_audio": speech,
        "noise_audio": _plan_noise_audio(indexes["noise"][split], split_config, index, frames),
    }
