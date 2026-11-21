"""统一离线评估指标及失败记录，复用验证的 SI-SDR 源配对并读取显式共享权重。"""

import copy
import hashlib
import importlib
import importlib.metadata
from pathlib import Path

import numpy as np
import torch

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
NISQA_NAMES = ("MOS", "NOISINESS", "DISCONTINUITY", "COLORATION", "LOUDNESS")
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
                 has_multiple_targets=True, *, has_enrollment=True, has_transcript=True, cpu_threads=None, dns_device=None):
        """校验布尔开关、依赖和共享权重，提前构造需要复用的评估模型。"""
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
            from utils.evaluation.speaker_text_metrics import LocalWordErrorRate

            self.speech_metrics["asr"] = LocalWordErrorRate(self.resource_root, self.device, cpu_threads=cpu_threads)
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
                           "nisqa_output_order": list(NISQA_NAMES),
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
            return self.functions[name](estimate, reference, **BSS_PARAMETERS)
        return self.functions[name](estimate, reference, zero_mean=True)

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
            if sample_rate not in {8000, 16000}:
                if sample_rate < 16000:
                    raise ValueError("PESQ 仅支持8000Hz或不低于16000Hz的输入")
                import librosa

                estimate = torch.from_numpy(librosa.resample(estimate.cpu().numpy(), orig_sr=sample_rate, target_sr=16000))
                reference = torch.from_numpy(librosa.resample(reference.cpu().numpy(), orig_sr=sample_rate, target_sr=16000))
                sample_rate = 16000
            return self.functions["pesq"](estimate, reference, sample_rate, "wb" if sample_rate == 16000 else "nb")
        return self.functions["estoi"](estimate, reference, sample_rate, extended=True)

    def _reference_pesq_status(self, target, sample_rate):
        """用同一 PESQ 数值实现预检参考资格，预测变化不改变资格集合。"""
        values = target.detach().cpu().numpy()
        key = sample_rate, values.size, hashlib.sha256(values.tobytes()).hexdigest()
        if key not in self._pesq_eligibility:
            try:
                value = float(self._paired("pesq", target, target, target, sample_rate))
                if not np.isfinite(value):
                    raise RuntimeError("PESQ 参考自比较返回非有限值")
                status = True, ""
            except self._pesq_reference_errors as error:
                status = False, f"参考无 PESQ 资格：{type(error).__name__}: {error}"
            except Exception as error:
                raise RuntimeError(f"PESQ 参考资格预检失败：{error}") from error
            self._pesq_eligibility[key] = status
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
                        value = spksim(waveform, sample_rate, enrollment)
                    else:
                        embedding = self._shared_result(shared, "spksim", lambda: spksim.encode(waveform, sample_rate))
                        value = spksim.compare(embedding, enrollment)
                    records.append(self._record(target, "SpkSim", value))
                except Exception as error:
                    records.append(self._record(target, "SpkSim", status="failed", reason=f"{type(error).__name__}: {error}"))
            else:
                records.append(self._record(target, "SpkSim", status="not_applicable", reason="缺少已配对说话人的注册语音"))
        records.extend(self._text_records(target, waveform, sample_rate, reference, shared))
        return records

    def _text_records(self, target, waveform, sample_rate, reference, shared=None):
        """一次解码供 WER 和 CER 共用，并保留一份原始文本。"""
        metrics = [name for name in ("wer", "cer") if self.metrics["text"][name]]
        if not metrics:
            return []
        transcript = reference.get("transcript")
        if not transcript:
            return [self._record(target, name.upper(), status="not_applicable", reason="缺少已配对说话人的参考转录")
                    for name in metrics]
        asr = self.speech_metrics["asr"]
        try:
            if shared is None:
                hypothesis = asr.transcribe(waveform, sample_rate)
            else:
                hypothesis = self._shared_result(shared, "asr", lambda: asr.transcribe(waveform, sample_rate))
        except Exception as error:
            return [self._record(target, name.upper(), status="failed", reason=f"{type(error).__name__}: {error}")
                    for name in metrics]
        scores = {"wer": asr.score_transcript, "cer": asr.score_character_error}
        records, transcript_saved = [], False
        for name in metrics:
            try:
                counts = scores[name](transcript, hypothesis)
                record = self._record(target, name.upper(), counts.pop("value"))
                if record["status"] == "ok":
                    record.update(counts)
                    if not transcript_saved:
                        record.update(reference_transcript=transcript, asr_transcript=hypothesis,
                                      speaker_index=reference.get("speaker_index"), speaker_id=reference.get("speaker_id"))
                        transcript_saved = True
                records.append(record)
            except Exception as error:
                records.append(self._record(target, name.upper(), status="failed", reason=f"{type(error).__name__}: {error}"))
        return records

    def _paired_records(self, target, estimate, expected, mixture, sample_rate):
        """计算一个固定目标的波形参考指标，并保持 PESQ 资格与异常口径。"""
        records, enhanced_scores = [], {}
        low_energy = expected is not None and torch.sum((expected - expected.mean()) ** 2).item() <= 1e-8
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
                        value = self._paired(name, estimate, expected, mixture, sample_rate,
                                             enhanced_scores=enhanced_scores)
                    record = self._record(target, label, value)
                    if self.metrics["signal"].get(f"{name}i") and record["status"] == "ok":
                        enhanced_scores[name] = value
                    records.append(record)
                except Exception as error:
                    records.append(self._record(target, label, status="failed", reason=f"{type(error).__name__}: {error}"))
        return records

    def _non_intrusive_records(self, target, waveform, estimate, sample_rate):
        """评分一条待测语音的各项无波形参考指标。"""
        records = []
        for name, enabled in self.metrics["non_intrusive"].items():
            if not enabled:
                continue
            if name == "dnsmos":
                labels = [f"DNSMOS_{key}" for key in DNSMOS_NAMES]
            elif name == "nisqa":
                labels = [f"NISQA_{key}" for key in NISQA_NAMES]
            else:
                labels = [name.upper()]
            try:
                with torch.inference_mode():
                    if name == "dnsmos":
                        result = self.dnsmos(waveform, sample_rate)
                        values = [result[key] for key in DNSMOS_NAMES]
                    elif name == "nisqa":
                        values = self.nisqa(waveform, sample_rate)
                    elif name == "utmos":
                        values = [self.speech_metrics["utmos"](waveform, sample_rate)]
                    else:
                        values = [self.functions["srmr"](estimate, sample_rate, **SRMR_PARAMETERS)]
                records.extend(self._record(target, label, value) for label, value in zip(labels, values))
            except Exception as error:
                records.extend(self._record(target, label, status="failed", reason=f"{type(error).__name__}: {error}") for label in labels)
        return records

    def evaluate_mixture(self, mixture, targets_by_type, sample_rate, speaker_references):
        """对 Mic 0 按各类型参考评分，共用单次场景指标、声纹和转录。"""
        waveform = np.ascontiguousarray(mixture, dtype=np.float32)
        if waveform.ndim != 1 or not waveform.size or not np.isfinite(waveform).all():
            raise ValueError("混合参考麦必须为非空、有限的一维波形")
        estimate = torch.from_numpy(waveform).to(self.device)
        paired = {}
        for kind, targets in targets_by_type.items():
            targets = _array(targets, f"{kind} 参考")
            if targets.shape != (len(speaker_references), waveform.size):
                raise ValueError(f"{kind} 的参考数量或长度与混合标注不一致")
            expected = torch.from_numpy(targets).to(self.device)
            paired[kind] = [record for target, reference in enumerate(expected)
                            for record in self._paired_records(target, estimate, reference, estimate, sample_rate)]
        shared = {}
        speaker = [record for target, reference in enumerate(speaker_references)
                   for record in self._speaker_text_records(target, waveform, sample_rate, reference, shared)]
        return paired, self._non_intrusive_records(0, waveform, estimate, sample_rate), speaker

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
        estimate = torch.from_numpy(prediction).to(self.device)
        expected = None if targets is None else torch.from_numpy(targets).to(self.device)
        mixture_channel_waveform = torch.from_numpy(mixture[mixture_channel]).to(self.device)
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
