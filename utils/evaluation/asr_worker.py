"""在独立 ASR 环境中持久加载两个识别器，按波形路数和时长上限批量转录。"""

import gc
import json
import math
import os
import sys
import time
import traceback
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch


def _publish(path, value):
    """原子发布初始化状态、转录结果或错误。"""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


class _Whisper:
    """为官方 Turbo 提供独立短音频批处理和完整长音频转录。"""

    def __init__(self, directory, device, dtype):
        """加载固定本地模型及处理器，关闭旧前缀并使用 SDPA。"""
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.processor = WhisperProcessor.from_pretrained(directory, local_files_only=True)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            directory, local_files_only=True, torch_dtype=dtype, attn_implementation="sdpa",
        ).to(device).eval()
        self.model.generation_config.forced_decoder_ids = None
        self.device, self.dtype = device, dtype

    def transcribe(self, audio, language):
        """相同批次的短波形共同解码，长波形沿用时间戳长音频算法。"""
        long_audio = len(audio) == 1 and len(audio[0]) > self.processor.feature_extractor.n_samples
        if len(audio) > 1 and any(len(waveform) > self.processor.feature_extractor.n_samples for waveform in audio):
            return [self.transcribe([waveform], language)[0] for waveform in audio]
        inputs = self.processor(
            audio if not long_audio else audio[0], sampling_rate=16000, return_tensors="pt",
            return_attention_mask=True, truncation=False, padding="longest" if long_audio else "max_length",
        )
        with torch.inference_mode():
            tokens = self.model.generate(
                input_features=inputs.input_features.to(self.device, dtype=self.dtype),
                attention_mask=inputs.attention_mask.to(self.device), language=language, task="transcribe",
                do_sample=False, num_beams=1, condition_on_prev_tokens=False,
                return_timestamps=long_audio,
            )
        return self.processor.batch_decode(tokens.cpu(), skip_special_tokens=True)


class _Qwen:
    """为官方 Qwen3-ASR 提供指定语言、无上下文提示的批量转录。"""

    def __init__(self, directory, device, dtype, batch_size):
        """仅加载 ASR 模型，不加载时间戳强制对齐器。"""
        from qwen_asr import Qwen3ASRModel

        self.model = Qwen3ASRModel.from_pretrained(
            directory, local_files_only=True, torch_dtype=dtype, device_map=str(device),
            attn_implementation="sdpa", max_inference_batch_size=batch_size, max_new_tokens=512,
        )
        self.model.model.generation_config.do_sample = False
        self.model.model.generation_config.num_beams = 1

    def transcribe(self, audio, language):
        """把独立波形交给官方 processor 和 generate 的同一批次。"""
        duration = max(len(waveform) for waveform in audio) / 16000
        self.model.max_new_tokens = max(512, math.ceil(min(duration, 1200) * 16))
        values = self.model.transcribe(
            audio=[(waveform, 16000) for waveform in audio], language={"en": "English", "zh": "Chinese"}[language],
        )
        return [value.text for value in values]


def _groups(audio, batch_size, max_seconds):
    """按有效长度排序分桶，并同时限制单批路数和累计音频时长。"""
    group, seconds = [], 0.0
    for index in sorted(range(len(audio)), key=lambda value: len(audio[value])):
        duration = len(audio[index]) / 16000
        if group and (len(group) >= batch_size or seconds + duration > max_seconds
                      or len(audio[index]) != len(audio[group[0]])):
            yield group
            group, seconds = [], 0.0
        group.append(index)
        seconds += duration
    if group:
        yield group


def _safe_batch(model, audio, indices, results, statistics, device, language):
    """OOM 或单条异常时二分隔离，保留其他音频和另一个识别器的结果。"""
    started = time.perf_counter()
    try:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        with torch.inference_mode():
            values = model.transcribe([audio[index] for index in indices], language)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if len(values) != len(indices) or any(not isinstance(text, str) for text in values):
            raise ValueError("ASR 转录返回数量或类型错误")
        for index, text in zip(indices, values):
            results[index] = {"text": text}
        statistics["batches"] += 1
        statistics["decoded_audio"] += len(indices)
        statistics["seconds"] += time.perf_counter() - started
    except Exception as error:
        statistics["seconds"] += time.perf_counter() - started
        message = f"{type(error).__name__}: {error}"
        error.__traceback__ = None
        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()
        if len(indices) > 1:
            statistics["split_batches"] += 1
            middle = len(indices) // 2
            _safe_batch(model, audio, indices[:middle], results, statistics, device, language)
            _safe_batch(model, audio, indices[middle:], results, statistics, device, language)
        else:
            results[indices[0]] = {"error": message}
            statistics["failed_audio"] += 1


def run(directory):
    """记录模型初始化时间，并串行服务父评估进程发布的有界任务。"""
    directory = Path(directory)
    try:
        options = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        torch.set_num_threads(options["cpu_threads"])
        torch.set_num_interop_threads(1)
        config = options["config"]
        languages = options.get("languages", ["en"])
        device = torch.device("cuda:0" if options["device"] == "cuda" else "cpu")
        if device.type == "cuda":
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError("ASR CUDA 子进程必须恰好看到指派的一张卡")
            torch.cuda.set_device(device)
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        models, metadata, initialization = {}, {}, {}
        for name in config["models"]:
            asset = options["assets"][name]
            started = time.perf_counter()
            models[name] = (_Whisper(asset["path"], device, dtype) if name == "whisper"
                            else _Qwen(asset["path"], device, dtype, config["batch_size"]))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            initialization[name] = time.perf_counter() - started
            metadata[name] = {**{key: asset[key] for key in ("model", "revision", "sha256")},
                              "backend": "transformers", "device": options["device"], "dtype": str(dtype),
                              "attention": "sdpa", "decoding": "greedy",
                              "vad": False, "timestamps": False,
                              "max_new_tokens": "max(512,ceil(min(duration_s,1200)*16))" if name == "qwen" else 448,
                              "long_form": "native chunks" if name == "qwen" else "timestamped above 30s"}
            if len(languages) == 1:
                metadata[name]["language"] = languages[0]
            else:
                metadata[name]["languages"] = languages
        dependencies = ["torch", "transformers"] + (["qwen-asr"] if "qwen" in models else [])
        _publish(directory / "initialization.json", initialization)
        _publish(directory / "ready.json", {
            "models": metadata, "model_order": config["models"], "batch_size": config["batch_size"],
            "max_batch_seconds": config["max_batch_seconds"],
            "dependencies": {name: version(name) for name in dependencies},
        })
        sequence = 0
        while not (directory / "stop").is_file() and os.getppid() == options["parent_pid"]:
            job_path = directory / f"job_{sequence}.json"
            if not job_path.is_file():
                time.sleep(0.02)
                continue
            job = json.loads(job_path.read_text(encoding="utf-8"))
            language = job.get("language", "en")
            if language not in languages:
                raise ValueError(f"ASR 子进程收到未启用语言：{language}")
            with np.load(directory / job["audio"], allow_pickle=False) as batch:
                audio = [np.asarray(batch[f"audio_{index}"], dtype=np.float32) for index in range(job["count"])]
            result, timings = {}, {}
            for name, model in models.items():
                values = [None] * len(audio)
                stats = {"seconds": 0.0, "batches": 0, "split_batches": 0, "decoded_audio": 0,
                         "failed_audio": 0, "peak_memory_bytes": 0}
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                batch_size = config["batch_size"] if device.type == "cuda" else 1
                for indices in _groups(audio, batch_size, config["max_batch_seconds"]):
                    _safe_batch(model, audio, indices, values, stats, device, language)
                if device.type == "cuda":
                    stats["peak_memory_bytes"] = torch.cuda.max_memory_allocated(device)
                result[name], timings[name] = values, stats
            _publish(directory / f"result_{sequence}.json", {"models": result, "statistics": timings})
            sequence += 1
    except BaseException as error:
        _publish(directory / "error.json", {"error": f"{type(error).__name__}: {error}"})
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(run(sys.argv[1]))
