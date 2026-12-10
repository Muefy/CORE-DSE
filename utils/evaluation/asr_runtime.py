"""管理同卡持久 ASR 子进程，按语言批量转录并统计词、字符错误次数。"""

import copy
import hashlib
import json
import os
import subprocess
import tempfile
import time
import unicodedata
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from utils.evaluation.asr_config import (
    ASR_MANIFEST_SHA256, ASR_MODEL_SPECS, CHINESE_NORMALIZER, NORMALIZER_SHA256,
    normalize_asr_config, normalize_asr_language,
)
from utils.evaluation.speaker_text_metrics import _edit_counts, _mono_16k, character_error_counts

if TYPE_CHECKING:
    # 快照依赖收集器需要登记在独立解释器执行的同一份源码。
    import utils.evaluation.asr_worker


def _sha256(path):
    """分块计算本地资源哈希。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path, value):
    """在任务目录中原子发布控制信息。"""
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def _device_environment(device):
    """让 ASR 子进程只看到主评估进程当前使用的同一张 GPU。"""
    value = str(device)
    if value == "cpu":
        return "cpu", ""
    if value != "cuda" and not value.startswith("cuda:"):
        raise ValueError("ASR 设备只支持 cpu 或 cuda")
    index = int(value.partition(":")[2] or "0")
    if index < 0:
        raise ValueError("ASR CUDA 编号不得为负数")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return "cuda", str(index)
    tokens = [token.strip() for token in visible.split(",") if token.strip()]
    if index >= len(tokens) or tokens[index] == "-1":
        raise ValueError("ASR CUDA 编号超出当前可见设备")
    return "cuda", tokens[index]


def _chinese_normalizer():
    """把简繁、全半角和大小写统一，保留原数字读法，只计字母和数字。"""
    from opencc import OpenCC

    package, expected = CHINESE_NORMALIZER["opencc"].split("==")
    if version(package) != expected:
        raise ValueError(f"中文 CER 需要 {CHINESE_NORMALIZER['opencc']}")
    converter = OpenCC(CHINESE_NORMALIZER["conversion"])

    def normalize(text):
        """执行 RealMC 与 CORE_DSE 共用的中文 CER 规范化。"""
        converted = converter.convert(unicodedata.normalize("NFKC", text)).casefold()
        return "".join(character for character in converted if unicodedata.category(character)[0] in "LN")

    return normalize


class MultiASR:
    """在独立解释器中复用所选 ASR 模型，并保留逐条失败。

    参数：resource_root 为共享评估权重目录；device 为当前评估设备；
    config 为识别器列表、批次大小、音频时长上限和解释器路径；cpu_threads 为子进程线程数；
    languages 为评估包含的转录语言。
    """

    def __init__(self, resource_root, device="cpu", config=None, cpu_threads=None, languages=("en",)):
        """核验选中模型的资源并启动一次持久子进程。"""
        self.config = normalize_asr_config(config)
        self.models = tuple(self.config["models"])
        self.process, self._log, self._temporary = None, None, None
        self.sequence = 0
        self.statistics = {"calls": 0, "audio_seconds": 0.0, "models": {}}
        self._metadata = {}
        root = (Path(resource_root).resolve() / "asr").resolve()
        self.normalizers = {}
        normalizer_metadata = {}
        languages = sorted({normalize_asr_language(language) for language in languages})
        if "en" in languages:
            from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

            normalizer_path = root / "normalizer.json"
            if not normalizer_path.is_file() or _sha256(normalizer_path) != NORMALIZER_SHA256:
                raise ValueError(f"公共英语规范化词表缺失或校验失败：{normalizer_path}")
            self.normalizers["en"] = EnglishTextNormalizer(json.loads(normalizer_path.read_text(encoding="utf-8")))
            normalizer_metadata.update(normalizer="Whisper EnglishTextNormalizer", normalizer_sha256=NORMALIZER_SHA256,
                                       normalizer_transformers_version=version("transformers"))
        if "zh" in languages:
            self.normalizers["zh"] = _chinese_normalizer()
            normalizer_metadata["chinese_normalizer"] = dict(CHINESE_NORMALIZER)
        assets = {}
        for name in self.models:
            expected = ASR_MODEL_SPECS[name]
            directory = (root / expected["directory"]).resolve()
            manifest_path = directory / "manifest.json"
            if not manifest_path.is_file() or _sha256(manifest_path) != ASR_MANIFEST_SHA256[name]:
                raise ValueError(f"ASR {name} 资源清单缺失或版本不符：{manifest_path}")
            declared = json.loads(manifest_path.read_text(encoding="utf-8"))
            if any(declared.get(key) != expected[key] for key in ("model", "revision", "directory")):
                raise ValueError(f"ASR {name} 的固定来源记录不符")
            hashes = declared.get("sha256")
            if not isinstance(hashes, dict) or not hashes:
                raise ValueError(f"ASR {name} 缺少完整文件校验表")
            for relative, checksum in hashes.items():
                path = (directory / relative).resolve()
                if (not path.is_relative_to(directory) or not path.is_file()
                        or _sha256(path) != checksum):
                    raise ValueError(f"ASR {name} 文件缺失或校验失败：{relative}")
            assets[name] = {**declared, "path": str(directory)}
        executable = Path(self.config["python_executable"])
        if not executable.is_file():
            raise FileNotFoundError(f"独立 ASR 解释器不存在：{executable}")
        kind, token = _device_environment(device)
        self._temporary = tempfile.TemporaryDirectory(prefix="core_dse_asr_")
        self.directory = Path(self._temporary.name)
        try:
            options = {"parent_pid": os.getpid(), "device": kind, "config": self.config, "languages": languages,
                       "cpu_threads": 1 if cpu_threads is None else int(cpu_threads), "assets": assets}
            _write_json(self.directory / "config.json", options)
            environment = os.environ.copy()
            environment.update(CUDA_VISIBLE_DEVICES=token, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
                               TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                               OMP_NUM_THREADS=str(options["cpu_threads"]), MKL_NUM_THREADS=str(options["cpu_threads"]),
                               OPENBLAS_NUM_THREADS=str(options["cpu_threads"]))
            self._log = (self.directory / "worker.log").open("w", encoding="utf-8")
            self.process = subprocess.Popen(
                [str(executable), "-u", "-B", str(Path(__file__).with_name("asr_worker.py")), str(self.directory)],
                env=environment, stdout=self._log, stderr=subprocess.STDOUT, close_fds=True,
            )
            self._wait(self.directory / "ready.json", timeout=600)
            self.statistics["initialization"] = json.loads(
                (self.directory / "initialization.json").read_text(encoding="utf-8")
            )
            self._metadata = json.loads((self.directory / "ready.json").read_text(encoding="utf-8"))
            self._metadata.update(normalizer_metadata,
                                  manifest_sha256={name: ASR_MANIFEST_SHA256[name] for name in self.models})
        except BaseException:
            self.close()
            raise

    def _wait(self, path, timeout):
        """等待完整控制文件，并立即报告子进程的初始化或执行异常。"""
        deadline = time.monotonic() + timeout
        while not path.is_file():
            error = self.directory / "error.json"
            if error.is_file():
                raise RuntimeError(json.loads(error.read_text(encoding="utf-8"))["error"])
            if self.process.poll() is not None:
                tail = (self.directory / "worker.log").read_text(encoding="utf-8", errors="replace")[-6000:]
                raise RuntimeError(f"ASR 子进程退出码={self.process.returncode}\n{tail}")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"ASR 子进程等待超时：{path.name}")
            time.sleep(0.02)

    def metadata(self):
        """返回固定的模型、资源和解码口径，不混入各 worker 的耗时。"""
        return copy.deepcopy(self._metadata)

    def transcribe_batch(self, waveforms, sample_rate, *, language="en"):
        """跨独立波形批量转录，并按输入顺序返回各模型的文本或异常。"""
        if normalize_asr_language(language) not in self.normalizers:
            raise ValueError(f"ASR 当前任务未启用语言：{language}")
        result = {name: [None] * len(waveforms) for name in self.models}
        arrays, positions = {}, []
        for index, waveform in enumerate(waveforms):
            try:
                audio = _mono_16k(waveform, sample_rate, "ASR").numpy()
            except Exception as error:
                for name in self.models:
                    result[name][index] = error
                continue
            arrays[f"audio_{len(positions)}"] = audio
            positions.append(index)
        if not positions:
            return result
        sequence = self.sequence
        self.sequence += 1
        audio_path = self.directory / f"audio_{sequence}.npz"
        job_path = self.directory / f"job_{sequence}.json"
        response_path = self.directory / f"result_{sequence}.json"
        np.savez(audio_path, **arrays)
        try:
            _write_json(job_path, {"audio": audio_path.name, "count": len(positions), "language": language})
            self._wait(response_path, timeout=1800)
            payload = json.loads(response_path.read_text(encoding="utf-8"))
            for name in self.models:
                entries = payload["models"][name]
                if len(entries) != len(positions):
                    raise RuntimeError(f"ASR {name} 返回数量与输入不符")
                for position, entry in zip(positions, entries):
                    result[name][position] = RuntimeError(entry["error"]) if "error" in entry else entry["text"]
            self.statistics["calls"] += 1
            self.statistics["audio_seconds"] += sum(len(audio) for audio in arrays.values()) / 16000
            for name, values in payload.get("statistics", {}).items():
                totals = self.statistics["models"].setdefault(name, {})
                for key, value in values.items():
                    if key == "peak_memory_bytes":
                        totals[key] = max(totals.get(key, 0), value)
                    else:
                        totals[key] = totals.get(key, 0) + value
        finally:
            for path in (audio_path, job_path, response_path):
                path.unlink(missing_ok=True)
        return result

    def score_transcript(self, reference, hypothesis, *, language="en"):
        """使用同一英语规范化口径返回 WER 比例与编辑次数。"""
        if not isinstance(reference, str) or not isinstance(hypothesis, str):
            raise ValueError("WER 参考和转录必须为字符串")
        if language != "en":
            raise ValueError("中文评估使用 CER")
        normalizer = self.normalizers["en"]
        expected = normalizer(reference).split()
        if not expected:
            raise ValueError("WER 参考规范化后没有单词")
        return _edit_counts(expected, normalizer(hypothesis).split(), "reference_words")

    def score_character_error(self, reference, hypothesis, *, language="en"):
        """使用同一转录和规范化口径返回 CER 比例与编辑次数。"""
        return character_error_counts(reference, hypothesis, self.normalizers[language])

    def close(self):
        """通知持久子进程退出，异常时终止本对象拥有的进程。"""
        if self.process is not None:
            if self.process.poll() is None:
                (self.directory / "stop").touch()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait(timeout=5)
            self.process = None
        if self._log is not None:
            self._log.close()
            self._log = None
        if self._temporary is not None:
            self._temporary.cleanup()
            self._temporary = None

    def __del__(self):
        """在显式关闭遗漏时回收本对象创建的辅助进程。"""
        try:
            self.close()
        except Exception:
            pass
