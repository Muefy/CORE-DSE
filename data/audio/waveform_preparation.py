"""按冻结区间读取混合来源与注册语音，并记录实际波形 SHA256。"""

import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf

from data.audio.audio_quality import require_audio_energy


def _waveform_sha256(audio):
    """对小端 float32 连续字节计算校验值，不改变原波形。"""
    encoded = np.ascontiguousarray(audio, dtype="<f4").tobytes(order="C")
    return hashlib.sha256(encoded).hexdigest()


def _check_file_identity(segment):
    """读取前后核对索引时的文件属性，拒绝运行中更换同音频头的内容。"""
    stat = Path(segment["path"]).stat()
    if stat.st_size != segment["size_bytes"] or stat.st_mtime_ns != segment["mtime_ns"]:
        raise ValueError(f"建立索引后音频文件大小或mtime发生变化：{segment['path']}")


def _read_segments(audio_record, sample_rate, cache):
    """只读取计划内的区间，校验音频头并记录实际选中通道的内容校验值。"""
    channel = int(audio_record.get("channel", 0))
    if channel < 0 or not audio_record.get("segments"):
        raise ValueError("来源计划的通道或区间列表无效")
    pieces = []
    for segment in audio_record["segments"]:
        _check_file_identity(segment)
        start, frames = int(segment["start"]), int(segment["frames"])
        if start < 0 or frames <= 0:
            raise ValueError(f"来源区间必须非空且起点非负：{segment}")
        key = (segment["path"], start, frames, channel)
        if key not in cache:
            try:
                with sf.SoundFile(segment["path"], "r") as stream:
                    if stream.samplerate != sample_rate or stream.samplerate != int(segment["sample_rate"]):
                        raise ValueError(f"采样率发生变化：{segment['path']}")
                    if stream.frames != int(segment["file_frames"]) or stream.channels != int(segment["channels"]):
                        raise ValueError(f"建立索引后音频长度或通道发生变化：{segment['path']}")
                    if channel >= stream.channels or start + frames > stream.frames:
                        raise ValueError(f"来源通道或读取区间超出音频边界：{segment['path']}")
                    stream.seek(start)
                    audio = stream.read(frames, dtype="float32", always_2d=True)
            except (RuntimeError, OSError) as error:
                raise ValueError(f"读取来源区间失败：{segment['path']}，{error}") from error
            if audio.shape[0] != frames or not np.isfinite(audio).all():
                raise ValueError(f"来源区间不完整或包含非有限数：{segment['path']}")
            cache[key] = np.ascontiguousarray(audio[:, channel], dtype=np.float32)
            _check_file_identity(segment)
        digest = _waveform_sha256(cache[key])
        if segment.get("waveform_sha256", digest) != digest:
            raise ValueError(f"已规划的来源区间内容发生变化：{segment['path']}")
        segment["waveform_sha256"] = digest
        pieces.append(cache[key])
    return np.ascontiguousarray(np.concatenate(pieces), dtype=np.float32)


def _require_energy(audio, description):
    """保留读取层的真实零能量校验，候选重选由规划阶段完成。"""
    require_audio_energy(audio, description)


def read_speech_waveform(audio_record, sample_rate, frames, cache=None):
    """读取一个合法词计划并校验长度、尾补零和已冻结的内容哈希。"""
    audio = _read_segments(audio_record, sample_rate, {} if cache is None else cache)
    padding = audio_record.get("tail_padding", 0)
    if type(padding) is not int or padding < 0 or len(audio) + padding != frames:
        raise ValueError(f"语音长度为 {len(audio)}，尾补零 {padding}，预期总长 {frames}")
    if padding:
        audio = np.pad(audio, (0, padding))
    _require_energy(audio, f"说话人 {audio_record.get('speaker_id', '?')} 语音")
    digest = _waveform_sha256(audio)
    if audio_record.get("waveform_sha256", digest) != digest:
        raise ValueError("已规划语音内容哈希发生变化")
    audio_record["waveform_sha256"] = digest
    return audio


def prepare_waveforms(audio_plan, config):
    """读取语音 [S,T] 和噪声 [T]，在计划中补齐内容哈希且不重新抽样。"""
    sample_rate = int(config["sample_rate"])
    frames = int(round(float(config["duration"]) * sample_rate))
    if int(audio_plan["sample_rate"]) != sample_rate or int(audio_plan["frames"]) != frames:
        raise ValueError("来源计划的采样率或时长与当前划分配置不一致")
    if len(audio_plan["speaker_audio"]) != int(audio_plan["num_speakers"]) or not audio_plan["speaker_audio"]:
        raise ValueError("来源计划的语音数量与 num_speakers 不一致")
    audio_plan["waveform_hash_format"] = "sha256_float32_little_endian_contiguous"
    cache = {}
    speaker_audio = []
    for audio_record in audio_plan["speaker_audio"]:
        speaker_audio.append(read_speech_waveform(audio_record, sample_rate, frames, cache))
    noise_plan = audio_plan["noise_audio"]
    template = _read_segments(noise_plan, sample_rate, cache)
    loop = noise_plan["loop"]
    if len(template) != int(loop["template_frames"]) or int(loop["output_frames"]) != frames:
        raise ValueError("噪声循环模板长度或输出长度与来源计划不一致")
    _require_energy(template, f"样本 {audio_plan['sample_id']} 噪声")
    digest = _waveform_sha256(template)
    if noise_plan.get("template_sha256", digest) != digest:
        raise ValueError("已规划噪声模板内容哈希发生变化")
    noise_plan["template_sha256"] = digest
    repetitions = (frames + len(template) - 1) // len(template)
    noise = np.ascontiguousarray(np.tile(template, repetitions)[:frames], dtype=np.float32)
    noise_plan["waveform_sha256"] = _waveform_sha256(noise)
    return np.ascontiguousarray(np.stack(speaker_audio), dtype=np.float32), noise


def read_enrollment_waveform(record, sample_rate):
    """读取天然连续的单声道注册片段并补齐内容校验值。"""
    if record["sample_rate"] != sample_rate or len(record.get("segments", ())) != 1:
        raise ValueError(f"注册语音必须来自一个原始区间且采样率匹配：{record['enrollment_id']}")
    audio = _read_segments(record, sample_rate, {})
    if len(audio) != record["num_samples"]:
        raise ValueError(f"注册语音长度不符：{record['enrollment_id']}")
    _require_energy(audio, f"注册语音 {record['enrollment_id']}")
    digest = _waveform_sha256(audio)
    if record.get("waveform_sha256", digest) != digest:
        raise ValueError(f"已规划注册语音内容哈希发生变化：{record['enrollment_id']}")
    record["waveform_sha256"] = digest
    return audio
