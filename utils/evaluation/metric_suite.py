"""重叠 CPU 指标进程池与 GPU 神经评分，复用参考资格并统一逐目标记录。"""

import copy
import hashlib
import importlib
import importlib.metadata
import time
from pathlib import Path

import numpy as np
import torch

from utils.evaluation.asr_config import normalize_asr_config
from utils.evaluation.cpu_metrics import CPUScoreError, CPUScorePool, calculate_cpu_pair, calculate_cpu_scene, paired_key
from utils.evaluation.evaluation_output import text_metric_name
from utils.evaluation.pesq_reference_cache import cached_reference_status
from utils.evaluation.validation_metrics import match_predictions


DEFAULT_METRICS = {
    "signal": {name: True for name in ("sdr", "sdri", "si_sdr", "si_sdri")},
    "perceptual": {name: True for name in ("pesq", "estoi")},
    "speaker": {"spksim": False},
    "text": {"wer": False, "cer": False},
    "separation": {name: True for name in ("sir", "sar")},
    "non_intrusive": {"dnsmos": True, "utmos": False, "nisqa": True, "srmr": True},
}
SIGNAL_NAMES = {
    "sdr": "SDR", "sdri": "SDRi", "si_sdr": "SI-SDR", "si_sdri": "SI-SDRi",
}
DNSMOS_NAMES = ("OVRL", "SIG", "BAK", "P808_MOS")
NISQA_MODEL_OUTPUT_NAMES = ("MOS", "NOISINESS", "DISCONTINUITY", "COLORATION", "LOUDNESS")
NISQA_NAMES = ("MOS",)
BSS_PARAMETERS = {"filter_length": 512, "zero_mean": True, "load_diag": 1e-8}
SRMR_PARAMETERS = {"n_cochlear_filters": 23, "low_freq": 125, "min_cf": 4, "max_cf": 128, "norm": False, "fast": False}


def _version(*names):
    """读取实际安装的 distribution 版本，兼容 ONNX Runtime 的两种发行包名称。"""
    for name in names:
        try:
            return {"distribution": name, "version": importlib.metadata.version(name)}
        except importlib.metadata.PackageNotFoundError:
            continue
    return {"distribution": names[0], "version": None}


def _array(value, label):
    """将波形转换为连续 FP32，并明确拒绝空波形、错误维度和非有限值。"""
    value = np.asarray(value, dtype=np.float32)
    if value.ndim != 2 or min(value.shape) < 1 or not np.isfinite(value).all():
        raise ValueError(f"{label} 必须为非空、有限的二维波形")
    return np.ascontiguousarray(value)


class MetricSuite:
    """按启用组计算逐目标指标，分开记录计算失败和条件不适用。"""

    def __init__(self, metrics, resource_root, device="cpu", has_targets=True,
                 has_multiple_targets=True, *, has_enrollment=True, has_transcript=True, cpu_threads=None, dns_device=None,
                 asr=None, metric_batch_size=8, metric_cpu_workers=32, metric_prefetch_batches=2,
                 metric_cpu_worker_budget=None, asr_languages=("en",)):
        """初始化常驻模型、当前 CPU 份额和预读上限，整轮预算单独用于一致性记录。"""
        self.metrics = copy.deepcopy(DEFAULT_METRICS)
        if metrics is not None:
            if not isinstance(metrics, dict) or set(metrics) - set(self.metrics):
                raise ValueError("metrics 包含未知分组")
            for group, options in metrics.items():
                if not isinstance(options, dict) or set(options) - set(self.metrics[group]):
                    raise ValueError(f"未知或错误的指标组：{group}")
                if any(type(value) is not bool for value in options.values()):
                    raise ValueError(f"metrics.{group} 内的指标开关必须为布尔值")
                self.metrics[group].update(options)
        self.device = torch.device(device)
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("评估设备只支持 cpu 或 cuda")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("所选 CUDA 评估设备不可用")
        dns_device = self.device if dns_device is None else torch.device(dns_device)
        if dns_device.type not in {"cpu", "cuda"}:
            raise ValueError("DNSMOS 评估设备只支持 cpu 或 cuda")
        self.resource_root = Path(resource_root).expanduser().resolve()
        self.functions, self.resources, self.dependencies = {}, {}, {}
        self.speech_metrics = {}
        self.asr_config = normalize_asr_config(asr)
        self.asr_models = self.asr_config["models"]
        if type(metric_batch_size) is not int or metric_batch_size < 1:
            raise ValueError("metric_batch_size 必须为正整数")
        self.metric_batch_size = metric_batch_size
        if type(metric_prefetch_batches) is not int or metric_prefetch_batches < 1:
            raise ValueError("metric_prefetch_batches 必须为正整数")
        self.metric_prefetch_batches = metric_prefetch_batches
        self.metric_cpu_worker_budget = metric_cpu_workers if metric_cpu_worker_budget is None else metric_cpu_worker_budget
        self._cpu_pool = CPUScorePool(metric_cpu_workers)
        self._cpu_active = {"pairs": {}, "references": {}, "scenes": {}}
        self._cpu_dns = dns_device.type == "cpu"
        self._batch_results, self._timings = {}, {}
        self._pesq_eligibility = {}
        self.dependencies["torch"] = _version("torch")
        self.dependencies["numpy"] = _version("numpy")
        if any(any(self.metrics[group].values()) for group in ("signal", "perceptual", "separation")) or self.metrics["non_intrusive"]["srmr"]:
            self.dependencies["torchmetrics"] = _version("torchmetrics")
        if has_targets and any(self.metrics["signal"].values()):
            from torchmetrics.functional.audio.sdr import scale_invariant_signal_distortion_ratio, signal_distortion_ratio
            self.functions.update(sdr=signal_distortion_ratio, si_sdr=scale_invariant_signal_distortion_ratio)
        if has_targets and self.metrics["perceptual"]["pesq"]:
            pesq_module = importlib.import_module("pesq")
            self._pesq_reference_errors = (pesq_module.BufferTooShortError, pesq_module.NoUtterancesError)
            from torchmetrics.functional.audio.pesq import perceptual_evaluation_speech_quality

            self.functions["pesq"] = perceptual_evaluation_speech_quality
            self.dependencies["pesq"] = _version("pesq")
        if has_targets and self.metrics["perceptual"]["estoi"]:
            importlib.import_module("pystoi")
            from torchmetrics.functional.audio.stoi import short_time_objective_intelligibility

            self.functions["estoi"] = short_time_objective_intelligibility
            self.dependencies["pystoi"] = _version("pystoi")
        if has_multiple_targets and any(self.metrics["separation"].values()):
            from utils.evaluation.bss_metrics import fixed_bss_metrics

            self.functions["bss"] = fixed_bss_metrics
            self.dependencies["fast_bss_eval"] = _version("fast-bss-eval")
        if has_enrollment and self.metrics["speaker"]["spksim"]:
            from utils.evaluation.speaker_text_metrics import LocalSpeakerSimilarity

            self.speech_metrics["spksim"] = LocalSpeakerSimilarity(self.resource_root, self.device, cpu_threads=cpu_threads)
        if has_transcript and any(self.metrics["text"].values()):
            from utils.evaluation.asr_runtime import MultiASR

            self.speech_metrics["asr"] = MultiASR(
                self.resource_root, self.device, config=self.asr_config, cpu_threads=cpu_threads, languages=asr_languages,
            )
        if self.metrics["non_intrusive"]["dnsmos"]:
            from utils.evaluation.dnsmos import LocalDNSMOS

            primary = self._resource("dnsmos/sig_bak_ovr.onnx")
            p808 = self._resource("dnsmos/model_v8.onnx")
            self.dnsmos = LocalDNSMOS(primary, p808, str(dns_device), cpu_threads=cpu_threads)
            self.dependencies["onnxruntime"] = _version("onnxruntime-gpu", "onnxruntime")
        if self.metrics["non_intrusive"]["utmos"]:
            from utils.evaluation.utmos import LocalUTMOS

            self.speech_metrics["utmos"] = LocalUTMOS(self.resource_root, self.device, cpu_threads=cpu_threads)
        if self.metrics["non_intrusive"]["nisqa"]:
            from utils.evaluation.nisqa import LocalNISQA

            self.nisqa = LocalNISQA(self._resource("nisqa/nisqa.tar"), str(self.device))
        if self.metrics["non_intrusive"]["srmr"]:
            importlib.import_module("gammatone")
            importlib.import_module("torchaudio")
            from torchmetrics.functional.audio.srmr import speech_reverberation_modulation_energy_ratio

            self.functions["srmr"] = speech_reverberation_modulation_energy_ratio
            self.dependencies["torchaudio"] = _version("torchaudio")
            self.dependencies["gammatone"] = _version("gammatone")
        if any(self.metrics["non_intrusive"][name] for name in ("dnsmos", "nisqa")):
            self.dependencies["librosa"] = _version("librosa")

    @staticmethod
    def _waveform_key(waveform, sample_rate):
        """按采样率及波形内容定位当前样本块内可复用的推理结果。"""
        audio = np.ascontiguousarray(waveform, dtype=np.float32)
        return int(sample_rate), audio.size, hashlib.sha256(audio.tobytes()).hexdigest()

    def _batch_value(self, waveform, sample_rate, name, calculate):
        """读取已预计算的模型结果，未预热的直接调用保持原接口可用。"""
        cached = self._batch_results.get(self._waveform_key(waveform, sample_rate), {})
        value = cached[name] if name in cached else calculate()
        if isinstance(value, Exception):
            raise value
        return value

    def clear_batch(self):
        """释放当前块的预测与特征缓存，注册嵌入缓存继续跨块复用。"""
        self._batch_results.clear()
        self._cpu_active = {"pairs": {}, "references": {}, "scenes": {}}

    def prepare_cpu_batch(self, paired_requests, scene_requests=()):
        """异步提交当前块的波形参考和场景 CPU 指标，返回可稍后激活的有界任务票据。"""
        ticket = {"pairs": {}, "references": {}, "scenes": {}}
        options = self.metrics["perceptual"]
        if any(options.values()):
            for estimate, reference, sample_rate in paired_requests:
                if reference is None:
                    continue
                estimate = np.ascontiguousarray(estimate, dtype=np.float32)
                reference = np.ascontiguousarray(reference, dtype=np.float32)
                key = paired_key(estimate, reference, sample_rate)
                if key not in ticket["pairs"]:
                    future = self._cpu_pool.submit(calculate_cpu_pair, estimate, reference, sample_rate, options)
                    ticket["pairs"][key] = future
                    ticket["references"].setdefault(self._waveform_key(reference, sample_rate), future)
        if self._cpu_dns and self.metrics["non_intrusive"]["dnsmos"]:
            for waveform, sample_rate in scene_requests:
                waveform = np.ascontiguousarray(waveform, dtype=np.float32)
                key = self._waveform_key(waveform, sample_rate)
                if key not in ticket["scenes"]:
                    ticket["scenes"][key] = self._cpu_pool.submit(
                        calculate_cpu_scene, waveform, sample_rate, str(self.resource_root))
        return ticket

    def activate_cpu_batch(self, ticket):
        """在本块 GPU 预计算后切换对应的 CPU 任务，避免覆盖尚未消费的下一块。"""
        self._cpu_active = ticket

    def _cpu_payload(self, future):
        """回收异步结果，每个任务的计算与等待时间只记一次。"""
        started = time.perf_counter()
        result = future.result()
        if not getattr(future, "_core_timing_recorded", False):
            future._core_timing_recorded = True
            for name, seconds in result["timings"].items():
                record = self._timings.setdefault(name, {"seconds": 0.0, "groups": 0, "waveforms": 0})
                record["seconds"] += seconds
                record["groups"] += 1
                record["waveforms"] += 1
            waiting = self._timings.setdefault("CPU_wait", {"seconds": 0.0, "groups": 0})
            waiting["seconds"] += time.perf_counter() - started
            waiting["groups"] += 1
            eligibility = result["values"].get("eligibility", {}).get("value")
            if eligibility is not None:
                cache = self._timings.setdefault("PESQ_reference_cache", {"hits": 0, "misses": 0})
                cache["hits" if eligibility[2] else "misses"] += 1
        return result["values"]

    @staticmethod
    def _cpu_value(entry):
        """将 CPU 指标错误恢复为可由统一评分接口记录的异常。"""
        if entry["error"] is not None:
            raise CPUScoreError(entry["error"])
        return entry["value"]

    def performance(self):
        """返回累计阶段耗时、分模型加载时间及参与计算的波形数量。"""
        result = copy.deepcopy(self._timings)
        result["CPU_workers"] = {"count": self._cpu_pool.workers}
        asr = self.speech_metrics.get("asr")
        statistics = getattr(asr, "statistics", {})
        for model in getattr(asr, "models", ()):
            values = statistics.get("models", {}).get(model, {})
            result[f"ASR_{model}"] = {"seconds": values.get("seconds", 0.0), "groups": values.get("batches", 0),
                "waveforms": values.get("decoded_audio", 0), "peak_memory_bytes": values.get("peak_memory_bytes", 0),
                "split_batches": values.get("split_batches", 0), "failed_waveforms": values.get("failed_audio", 0),
                "load_seconds": statistics.get("initialization", {}).get(model, 0.0)}
        return result

    def _timed_batch(self, name, calculate, count):
        """记录含预处理和数据回传的批次耗时，不增加逐条终端输出。"""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        started = time.perf_counter()
        try:
            return calculate()
        finally:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            record = self._timings.setdefault(name, {"seconds": 0.0, "groups": 0, "waveforms": 0, "peak_memory_bytes": 0})
            record["seconds"] += time.perf_counter() - started
            record["groups"] += 1
            record["waveforms"] += count
            if self.device.type == "cuda":
                record["peak_memory_bytes"] = max(record["peak_memory_bytes"], torch.cuda.max_memory_allocated(self.device))

    def prepare_batch(self, requests):
        """跨样本去重并批量预热神经指标，结果仍由逐目标评分接口发布。"""
        self.clear_batch()
        grouped = {}
        enrollments = []
        for waveform, sample_rate, references in requests:
            key = self._waveform_key(waveform, sample_rate)
            if key not in grouped:
                grouped[key] = {"waveform": waveform, "sample_rate": sample_rate, "references": []}
            grouped[key]["references"].extend(references)
            enrollments.extend(reference["enrollment"] for reference in references if reference.get("enrollment"))
        spksim = self.speech_metrics.get("spksim")
        if spksim is not None:
            pending = {spksim._enrollment_key(item): item for item in enrollments
                       if spksim._enrollment_key(item) not in spksim._embeddings}
            if pending:
                self._timed_batch("SpkSim_enrollment", lambda: spksim.prepare_enrollments(list(pending.values()), self.metric_batch_size),
                                  len(pending))
        rates = {}
        for key, entry in grouped.items():
            rates.setdefault(entry["sample_rate"], []).append((key, entry))
            self._batch_results[key] = {}
        for sample_rate, entries in rates.items():
            keys = [key for key, _ in entries]
            waveforms = [entry["waveform"] for _, entry in entries]
            # 三个16k模型复用同一份重采样；NISQA保留自己的原始采样率特征口径。
            from utils.evaluation.speaker_text_metrics import _mono_16k
            prepared = []
            for waveform in waveforms:
                try:
                    prepared.append(_mono_16k(waveform, sample_rate, "神经评估").numpy())
                except Exception as error:
                    prepared.append(error)
            for name, implementation, eligible in (
                ("spksim", spksim, [any(ref.get("enrollment") for ref in entry["references"]) for _, entry in entries]),
                ("utmos", self.speech_metrics.get("utmos"), [True] * len(entries)),
                ("nisqa", getattr(self, "nisqa", None), [True] * len(entries)),
            ):
                if implementation is None:
                    continue
                positions = [index for index, enabled in enumerate(eligible) if enabled]
                usable = [index for index in positions if name == "nisqa" or not isinstance(prepared[index], Exception)]
                if usable:
                    source = waveforms if name == "nisqa" else prepared
                    method = implementation.encode_batch if name == "spksim" else implementation.score_batch
                    values = self._timed_batch(name, lambda: method([source[index] for index in usable],
                        sample_rate if name == "nisqa" else 16000, self.metric_batch_size), len(usable))
                    for index, value in zip(usable, values):
                        self._batch_results[keys[index]][name] = value
                for index in set(positions) - set(usable):
                    self._batch_results[keys[index]][name] = prepared[index]
            if "asr" in self.speech_metrics:
                self._prepare_asr_batch(entries, prepared)

    def _prepare_asr_batch(self, entries, prepared):
        """按参考语言分组解码，同波形的不同语言缓存分别保存。"""
        groups = {}
        for index, (_, entry) in enumerate(entries):
            languages = {ref.get("language", "en") for ref in entry["references"] if ref.get("transcript")}
            for language in sorted(languages):
                if language == "en" or self.metrics["text"]["cer"]:
                    groups.setdefault(language, []).append(index)
        asr = self.speech_metrics["asr"]
        for language, positions in groups.items():
            usable = [index for index in positions if not isinstance(prepared[index], Exception)]
            result = {}
            if usable:
                waves = [prepared[index] for index in usable]
                try:
                    result = self._timed_batch("ASR", lambda: asr.transcribe_batch(waves, 16000, language=language), len(waves))
                except Exception as error:
                    result = {model: [error] * len(waves) for model in self.asr_models}
            for model in self.asr_models:
                values = result.get(model, [])
                if len(values) != len(usable):
                    values = [RuntimeError(f"ASR {model} 的批量结果数量错误")] * len(usable)
                key = f"asr:{language}:{model}"
                for index, value in zip(usable, values):
                    self._batch_results[entries[index][0]][key] = value
                for index in set(positions) - set(usable):
                    self._batch_results[entries[index][0]][key] = prepared[index]

    def close(self):
        """关闭当前套件拥有的持久ASR子进程并释放块内缓存。"""
        asr = self.speech_metrics.get("asr")
        if asr is not None:
            asr.close()
        self._cpu_pool.close()
        self.clear_batch()

    def _resource(self, relative):
        """定位并记录共享资产的实际绝对路径与 SHA256，不复制或下载资产。"""
        path = self.resource_root / relative
        if not path.is_file():
            raise FileNotFoundError(f"评估共享权重不存在：{path}")
        self.resources[relative] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}
        return path

    def metadata(self):
        """返回实际依赖、共享资产校验值、数值参数和源代码来源。"""
        return copy.deepcopy({
            "metrics": self.metrics, "device": str(self.device), "resource_root": str(self.resource_root),
            "asr": self.asr_config, "metric_batch_size": self.metric_batch_size,
            "metric_cpu_workers": self.metric_cpu_worker_budget,
            "metric_prefetch_batches": self.metric_prefetch_batches,
            "resources": self.resources, "dependencies": self.dependencies,
            "speech_metrics": {name: implementation.metadata() for name, implementation in self.speech_metrics.items()},
            "dnsmos_device": self.dnsmos.device if self.metrics["non_intrusive"]["dnsmos"] else None,
            "dnsmos_providers": self.dnsmos.providers if self.metrics["non_intrusive"]["dnsmos"] else [],
            "parameters": {"si_sdr_zero_mean": True,
                           "bss": {**BSS_PARAMETERS, "backend": "numpy", "dtype": "float64", "compute_permutation": False},
                           "srmr": SRMR_PARAMETERS,
                           "pesq": "8000Hz:nb;16000Hz:wb;higher rates resampled to16000Hz",
                           "improvement": "same-target enhanced score minus mixture reference-channel score",
                           "dnsmos": {"sample_rate": 16000, "window_seconds": 9.01, "hop_seconds": 1, "personalized": False},
                           "nisqa_output_order": list(NISQA_MODEL_OUTPUT_NAMES),
                           "nisqa_reported_outputs": list(NISQA_NAMES),
                           "nisqa": {key: value for key, value in self.nisqa.args.items() if key.startswith(("ms_", "cnn_", "td_", "pool_"))}
                           if self.metrics["non_intrusive"]["nisqa"] else {}},
            "implementations": {"dnsmos": "ESPnet 202509 DNSMOS_local ONNX algorithm; Microsoft DNS-Challenge",
                                "nisqa": "TorchMetrics 1.8.2 NISQA model/preprocessing; official NISQA v2 nisqa.tar"},
        })

    @staticmethod
    def _record(target, metric, value=None, status="ok", reason=""):
        """构造统一逐目标记录，并将非有限的计算结果明确记为失败。"""
        if status == "ok":
            value = float(value)
            if not np.isfinite(value):
                value, status, reason = None, "failed", "指标返回 NaN 或 Inf"
        return {"target_index": int(target), "metric": metric, "value": value, "status": status, "reason": reason}

    def _signal(self, name, estimate, reference):
        """按固定参数计算一项信号指标，复用 improvement 的基础分数。"""
        if name == "sdr":
            return self._timed_batch("SDR", lambda: self.functions[name](estimate, reference, **BSS_PARAMETERS), 1)
        return self._timed_batch("SI-SDR", lambda: self.functions[name](estimate, reference, zero_mean=True), 1)

    def _paired(self, name, estimate, reference, mixture_channel_waveform, sample_rate, *, enhanced_scores=None):
        """在同一目标内复用增强基础分数，PESQ 转采样仅用于该项。"""
        if name in SIGNAL_NAMES:
            improvement = name.endswith("i")
            base = name[:-1] if improvement else name
            enhanced = enhanced_scores.get(base) if enhanced_scores is not None else None
            if enhanced is None:
                enhanced = self._signal(base, estimate, reference)
            return enhanced - self._signal(base, mixture_channel_waveform, reference) if improvement else enhanced
        if name == "pesq":
            future = self._cpu_active["pairs"].get(paired_key(estimate.cpu().numpy(), reference.cpu().numpy(), sample_rate))
            if future is not None:
                return self._cpu_value(self._cpu_payload(future)["pesq"])
            if sample_rate not in {8000, 16000}:
                if sample_rate < 16000:
                    raise ValueError("PESQ 仅支持8000Hz或不低于16000Hz的输入")
                import librosa

                estimate = torch.from_numpy(librosa.resample(estimate.cpu().numpy(), orig_sr=sample_rate, target_sr=16000))
                reference = torch.from_numpy(librosa.resample(reference.cpu().numpy(), orig_sr=sample_rate, target_sr=16000))
                sample_rate = 16000
            phase = "PESQ_reference" if getattr(self, "_pesq_check_active", False) else "PESQ"
            return self._timed_batch(phase, lambda: self.functions["pesq"](
                estimate, reference, sample_rate, "wb" if sample_rate == 16000 else "nb"), 1)
        future = self._cpu_active["pairs"].get(paired_key(estimate.cpu().numpy(), reference.cpu().numpy(), sample_rate))
        if future is not None:
            return self._cpu_value(self._cpu_payload(future)["estoi"])
        return self._timed_batch("ESTOI", lambda: self.functions["estoi"](estimate, reference, sample_rate, extended=True), 1)

    def _reference_pesq_status(self, target, sample_rate):
        """用同一 PESQ 数值实现预检参考资格，预测变化不改变资格集合。"""
        values = target.detach().cpu().numpy()
        future = self._cpu_active["references"].get(self._waveform_key(values, sample_rate))
        if future is not None:
            entry = self._cpu_payload(future)["eligibility"]
            if entry["error"] is not None:
                raise RuntimeError(f"PESQ 参考资格预检失败：{entry['error']}")
            eligible, reason, _ = entry["value"]
            return eligible, reason
        key = sample_rate, values.size, hashlib.sha256(values.tobytes()).hexdigest()
        if key not in self._pesq_eligibility:
            def calculate():
                """保持原始参考自比较规则，未知异常不进入持久缓存。"""
                self._pesq_check_active = True
                try:
                    value = float(self._paired("pesq", target, target, target, sample_rate))
                    if not np.isfinite(value):
                        raise RuntimeError("PESQ 参考自比较返回非有限值")
                    return True, ""
                except self._pesq_reference_errors as error:
                    return False, f"参考无 PESQ 资格：{type(error).__name__}: {error}"
                except Exception as error:
                    raise RuntimeError(f"PESQ 参考资格预检失败：{error}") from error
                finally:
                    self._pesq_check_active = False

            eligible, reason, _ = cached_reference_status(values, sample_rate, calculate)
            self._pesq_eligibility[key] = eligible, reason
        return self._pesq_eligibility[key]

    @staticmethod
    def _shared_result(cache, name, calculate):
        """缓存一次混合的模型输出或失败，供该混合的所有目标复用。"""
        if name not in cache:
            try:
                cache[name] = (calculate(), None)
            except Exception as error:
                cache[name] = (None, error)
        value, error = cache[name]
        if error is not None:
            raise error
        return value

    def _speaker_text_records(self, target, waveform, sample_rate, reference, shared=None):
        """评估已配对说话人的身份相似度和转写错误率。"""
        records = []
        if self.metrics["speaker"]["spksim"]:
            enrollment = reference.get("enrollment")
            if enrollment:
                try:
                    spksim = self.speech_metrics["spksim"]
                    if shared is None:
                        embedding = self._batch_value(waveform, sample_rate, "spksim", lambda: spksim.encode(waveform, sample_rate))
                        value = spksim.compare(embedding, enrollment)
                    else:
                        embedding = self._shared_result(shared, "spksim", lambda: self._batch_value(
                            waveform, sample_rate, "spksim", lambda: spksim.encode(waveform, sample_rate)))
                        value = spksim.compare(embedding, enrollment)
                    records.append(self._record(target, "SpkSim", value))
                except Exception as error:
                    records.append(self._record(target, "SpkSim", status="failed", reason=f"{type(error).__name__}: {error}"))
            else:
                records.append(self._record(target, "SpkSim", status="not_applicable", reason="缺少已配对说话人的注册语音"))
        records.extend(self._text_records(target, waveform, sample_rate, reference, shared))
        return records

    def _text_records(self, target, waveform, sample_rate, reference, shared=None):
        """按所选ASR模型评分，一份转录同时生成百分数WER和CER。"""
        metrics = [name for name in ("wer", "cer") if self.metrics["text"][name]]
        if not metrics:
            return []
        language = reference.get("language", "en")
        records = []
        if language == "zh" and "wer" in metrics:
            metrics.remove("wer")
            records.extend(self._record(target, text_metric_name("wer", model), status="not_applicable", reason="中文评估使用 CER")
                           for model in self.asr_models)
            if not metrics:
                return records
        transcript = reference.get("transcript")
        if not transcript:
            return records + [self._record(target, text_metric_name(name, model), status="not_applicable", reason="缺少已配对说话人的参考转录")
                              for name in metrics for model in self.asr_models]
        asr = self.speech_metrics["asr"]
        decoded = {}

        def decode_all():
            """直接调用时两个识别器也只执行一遍，mixture继续跨目标复用。"""
            if "result" not in decoded:
                calculate = lambda: asr.transcribe_batch([waveform], sample_rate, language=language)
                decoded["result"] = calculate() if shared is None else self._shared_result(shared, f"asr_all:{language}", calculate)
            return decoded["result"]

        for model in self.asr_models:
            try:
                key = f"asr:{language}:{model}"

                def decode():
                    """从当前块或单次共享解码读取当前模型的转录。"""
                    def calculate():
                        """为没有外部批处理的直接Suite调用保留完整转录能力。"""
                        return decode_all()[model][0]
                    return self._batch_value(waveform, sample_rate, key, calculate)
                hypothesis = decode() if shared is None else self._shared_result(shared, key, decode)
                if isinstance(hypothesis, Exception):
                    raise hypothesis
            except Exception as error:
                records.extend(self._record(target, text_metric_name(name, model), status="failed", reason=f"{type(error).__name__}: {error}")
                               for name in metrics)
                continue
            scores = {"wer": asr.score_transcript, "cer": asr.score_character_error}
            transcript_saved = False
            for name in metrics:
                try:
                    counts = scores[name](transcript, hypothesis, language=language)
                    record = self._record(target, text_metric_name(name, model), counts.pop("value") * 100.0)
                    if record["status"] == "ok":
                        record.update(counts)
                        if not transcript_saved:
                            record.update(reference_transcript=transcript, asr_transcript=hypothesis, asr_model=model,
                                          speaker_index=reference.get("speaker_index"), speaker_id=reference.get("speaker_id"))
                            transcript_saved = True
                    records.append(record)
                except Exception as error:
                    records.append(self._record(target, text_metric_name(name, model), status="failed", reason=f"{type(error).__name__}: {error}"))
        return records

    def _paired_records(self, target, estimate, expected, mixture, sample_rate):
        """计算一个固定目标的波形参考指标，并保持 PESQ 资格与异常口径。"""
        records, enhanced_scores = [], {}
        low_energy = expected is not None and torch.sum((expected - expected.mean()) ** 2).item() <= 1e-8
        signal_inputs = None
        if expected is not None and not low_energy and any(self.metrics["signal"].values()):
            signal_inputs = tuple(value.to(self.device) for value in (estimate, expected, mixture))
        for group in ("signal", "perceptual"):
            for name, enabled in self.metrics[group].items():
                if not enabled:
                    continue
                label = SIGNAL_NAMES.get(name, name.upper())
                if name == "pesq":
                    label = "NB-PESQ" if sample_rate == 8000 else "WB-PESQ"
                if expected is None:
                    records.append(self._record(target, label, status="not_applicable", reason="缺少参考目标"))
                    continue
                if name == "pesq":
                    eligible, reason = self._reference_pesq_status(expected, sample_rate)
                    if not eligible:
                        records.append(self._record(target, label, status="not_applicable", reason=reason))
                        continue
                if low_energy:
                    records.append(self._record(target, label, status="failed", reason="有效参考为静音或去均值后能量过低"))
                    continue
                try:
                    with torch.inference_mode():
                        inputs = signal_inputs if group == "signal" else (estimate, expected, mixture)
                        value = self._paired(name, *inputs, sample_rate, enhanced_scores=enhanced_scores)
                    record = self._record(target, label, value)
                    if self.metrics["signal"].get(f"{name}i") and record["status"] == "ok":
                        enhanced_scores[name] = value
                    records.append(record)
                except Exception as error:
                    records.append(self._record(target, label, status="failed", reason=getattr(error, "metric_reason", f"{type(error).__name__}: {error}")))
        return records

    def _non_intrusive_records(self, target, waveform, estimate, sample_rate):
        """评分无波形参考指标，其中 NISQA 仅记录模型第一维总体 MOS。"""
        records = []
        for name, enabled in self.metrics["non_intrusive"].items():
            if not enabled:
                continue
            if name == "dnsmos":
                labels = [f"DNSMOS_{key}" for key in DNSMOS_NAMES]
            elif name == "nisqa":
                labels = ["NISQA"]
            else:
                labels = [name.upper()]
            try:
                with torch.inference_mode():
                    if name == "dnsmos":
                        future = self._cpu_active["scenes"].get(self._waveform_key(waveform, sample_rate))
                        result = (self._cpu_value(self._cpu_payload(future)["dnsmos"]) if future is not None
                                  else self._timed_batch("DNSMOS", lambda: self.dnsmos(waveform, sample_rate), 1))
                        values = [result[key] for key in DNSMOS_NAMES]
                    elif name == "nisqa":
                        result = self._batch_value(waveform, sample_rate, "nisqa", lambda: self.nisqa(waveform, sample_rate))
                        values = [result[0]]
                    elif name == "utmos":
                        values = [self._batch_value(waveform, sample_rate, "utmos",
                            lambda: self.speech_metrics["utmos"](waveform, sample_rate))]
                    else:
                        values = [self._timed_batch("SRMR", lambda: self.functions["srmr"](
                            estimate.to(self.device), sample_rate, **SRMR_PARAMETERS), 1)]
                records.extend(self._record(target, label, value) for label, value in zip(labels, values))
            except Exception as error:
                records.extend(self._record(target, label, status="failed", reason=getattr(error, "metric_reason", f"{type(error).__name__}: {error}")) for label in labels)
        return records

    def evaluate_mixture(self, mixture, targets_by_type, sample_rate, speaker_references):
        """对 Mic 0 按各类型参考评分，共用单次场景指标、声纹和转录。"""
        waveform = np.ascontiguousarray(mixture, dtype=np.float32)
        if waveform.ndim != 1 or not waveform.size or not np.isfinite(waveform).all():
            raise ValueError("混合参考麦必须为非空、有限的一维波形")
        estimate = torch.from_numpy(waveform)
        paired = {}
        for kind, targets in targets_by_type.items():
            targets = _array(targets, f"{kind} 参考")
            if targets.shape != (len(speaker_references), waveform.size):
                raise ValueError(f"{kind} 的参考数量或长度与混合标注不一致")
            expected = torch.from_numpy(targets)
            paired[kind] = [record for target, reference in enumerate(expected)
                            for record in self._paired_records(target, estimate, reference, estimate, sample_rate)]
        shared = {}
        speaker = [record for target, reference in enumerate(speaker_references)
                   for record in self._speaker_text_records(target, waveform, sample_rate, reference, shared)]
        return paired, self._non_intrusive_records(0, waveform, estimate, sample_rate), speaker

    def evaluate_speech_output(self, prediction, sample_rate, speaker_references):
        """仅凭真实输出、注册语音及转录评分，不要求提供混合或目标波形。"""
        if any(enabled for group in ("perceptual", "signal", "separation")
               for enabled in self.metrics[group].values()):
            raise ValueError("语音输出补评不能启用依赖混合或目标波形的指标")
        prediction = _array(prediction, "prediction[S,T]")
        if type(sample_rate) is not int or sample_rate <= 0 or len(speaker_references) != len(prediction):
            raise ValueError("语音输出的采样率或说话人参考数量无效")
        records = []
        for target, waveform in enumerate(prediction):
            records.extend(self._speaker_text_records(target, waveform, sample_rate, speaker_references[target]))
            records.extend(self._non_intrusive_records(target, waveform, torch.from_numpy(waveform), sample_rate))
        return records

    def evaluate(self, prediction, targets, mixture, sample_rate, task, mixture_channel=0, *, speaker_references=None):
        """评估已配对的完整有效波形，返回逐目标指标及其成功、失败或不适用原因。"""
        prediction, mixture = _array(prediction, "prediction[S,T]"), _array(mixture, "mixture[C,T]")
        targets = None if targets is None else _array(targets, "targets[S,T]")
        if type(sample_rate) is not int or sample_rate <= 0:
            raise ValueError("sample_rate 必须为正整数")
        if mixture.shape[-1] != prediction.shape[-1] or (targets is not None and targets.shape != prediction.shape):
            raise ValueError("评估波形的目标数和有效长度必须严格一致")
        if type(mixture_channel) is not int or not 0 <= mixture_channel < mixture.shape[0]:
            raise ValueError("mixture_channel 超出 mixture 的通道范围")
        if speaker_references and len(speaker_references) != prediction.shape[0]:
            raise ValueError("说话人参考数量与已配对输出不一致")
        estimate = torch.from_numpy(prediction)
        expected = None if targets is None else torch.from_numpy(targets)
        mixture_channel_waveform = torch.from_numpy(mixture[mixture_channel])
        records = []
        for target in range(prediction.shape[0]):
            reference_waveform = None if expected is None else expected[target]
            records.extend(self._paired_records(target, estimate[target], reference_waveform,
                                               mixture_channel_waveform, sample_rate))
            reference = speaker_references[target] if speaker_references else {}
            records.extend(self._speaker_text_records(target, prediction[target], sample_rate, reference))
            records.extend(self._non_intrusive_records(target, prediction[target], estimate[target], sample_rate))
        bss_names = [name.upper() for name, enabled in self.metrics["separation"].items() if enabled]
        if bss_names:
            reason = "" if expected is not None and prediction.shape[0] > 1 and task in {"separation", "doa_separation"} else "SIR/SAR 仅用于具备完整参考和全部输出的多源分离"
            if reason:
                records.extend(self._record(target, name, status="not_applicable", reason=reason) for target in range(prediction.shape[0]) for name in bss_names)
            else:
                try:
                    if torch.any(torch.sum((expected - expected.mean(dim=-1, keepdim=True)) ** 2, dim=-1) <= 1e-8):
                        raise ValueError("SIR/SAR 的完整参考包含静音或能量过低的源")
                    # 本地精确求解适配兼容 NumPy 2，并避开 Windows MKL 的 Torch batch 限制。
                    _, sir, sar = self.functions["bss"](
                        targets.astype(np.float64), prediction.astype(np.float64),
                        compute_permutation=False, **BSS_PARAMETERS,
                    )
                    values = {"SIR": sir, "SAR": sar}
                    records.extend(self._record(target, name, values[name][target]) for target in range(prediction.shape[0]) for name in bss_names)
                except Exception as error:
                    records.extend(self._record(target, name, status="failed", reason=f"{type(error).__name__}: {error}") for target in range(prediction.shape[0]) for name in bss_names)
        return records
