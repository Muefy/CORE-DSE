"""在 evaluation 目录统一离线评估指标、固定目标配对和失败记录，只读取显式共享权重。"""

import copy
import hashlib
import importlib
import importlib.metadata
import itertools
from pathlib import Path

import numpy as np
import torch


DEFAULT_METRICS = {
    "signal": {name: True for name in ("snr", "snri", "si_snr", "si_snri", "sdr", "sdri", "si_sdr", "si_sdri")},
    "perceptual": {name: True for name in ("pesq", "stoi", "estoi")},
    "separation": {name: True for name in ("sir", "sar")},
    "non_intrusive": {name: True for name in ("dnsmos", "nisqa", "srmr")},
}
SIGNAL_NAMES = {
    "snr": "SNR", "snri": "SNRi", "si_snr": "SI-SNR", "si_snri": "SI-SNRi",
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


def match_predictions(prediction, targets):
    """按去均值 SI-SDR 最大总分匹配1至5路源，仅确定一次评估排列。"""
    from torchmetrics.functional.audio.sdr import scale_invariant_signal_distortion_ratio

    prediction, targets = _array(prediction, "prediction[S,T]"), _array(targets, "targets[S,T]")
    if prediction.shape != targets.shape or not 1 <= prediction.shape[0] <= 5:
        raise ValueError("盲分离匹配要求预测和参考形状一致，且目标数为1至5")
    if np.any(np.sum((targets - targets.mean(axis=-1, keepdims=True)) ** 2, axis=-1) <= 1e-8):
        raise ValueError("盲分离匹配的有效参考包含静音或去均值后能量过低的源")
    target_count = prediction.shape[0]
    estimate, expected = torch.from_numpy(prediction), torch.from_numpy(targets)
    with torch.inference_mode():
        pairwise = scale_invariant_signal_distortion_ratio(
            estimate[None, :, :].expand(target_count, -1, -1),
            expected[:, None, :].expand(-1, target_count, -1), zero_mean=True,
        ).numpy()
    if not np.isfinite(pairwise).all():
        raise ValueError("盲分离 SI-SDR 配对矩阵包含非有限值")
    # 枚举顺序稳定；相同总分保留较早的排列。
    permutation = max(itertools.permutations(range(target_count)), key=lambda order: sum(
        float(pairwise[index, candidate]) for index, candidate in enumerate(order)
    ))
    return np.ascontiguousarray(prediction[list(permutation)]), list(permutation)


class MetricSuite:
    """按启用组计算逐目标指标，分开记录计算失败和条件不适用。"""

    def __init__(self, metrics, resource_root, device="cpu", has_targets=True,
                 has_multiple_targets=True, *, cpu_threads=None):
        """校验布尔开关、依赖和共享权重，提前构造需要复用的评估模型。"""
        self.metrics = copy.deepcopy(DEFAULT_METRICS)
        if metrics is not None:
            if not isinstance(metrics, dict) or set(metrics) - set(self.metrics):
                raise ValueError("metrics 只允许 signal/perceptual/separation/non_intrusive 分组")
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
        self.resource_root = Path(resource_root).expanduser().resolve()
        self.functions, self.resources, self.dependencies = {}, {}, {}
        self._pesq_eligibility = {}
        self.dependencies["torch"] = _version("torch")
        self.dependencies["numpy"] = _version("numpy")
        if any(any(options.values()) for group, options in self.metrics.items() if group != "non_intrusive") or self.metrics["non_intrusive"]["srmr"]:
            self.dependencies["torchmetrics"] = _version("torchmetrics")
        if has_targets and any(self.metrics["signal"].values()):
            from torchmetrics.functional.audio.sdr import scale_invariant_signal_distortion_ratio, signal_distortion_ratio
            from torchmetrics.functional.audio.snr import scale_invariant_signal_noise_ratio, signal_noise_ratio

            self.functions.update(snr=signal_noise_ratio, si_snr=scale_invariant_signal_noise_ratio,
                                  sdr=signal_distortion_ratio, si_sdr=scale_invariant_signal_distortion_ratio)
        if has_targets and self.metrics["perceptual"]["pesq"]:
            pesq_module = importlib.import_module("pesq")
            self._pesq_reference_errors = (pesq_module.BufferTooShortError, pesq_module.NoUtterancesError)
            from torchmetrics.functional.audio.pesq import perceptual_evaluation_speech_quality

            self.functions["pesq"] = perceptual_evaluation_speech_quality
            self.dependencies["pesq"] = _version("pesq")
        if has_targets and (self.metrics["perceptual"]["stoi"] or self.metrics["perceptual"]["estoi"]):
            importlib.import_module("pystoi")
            from torchmetrics.functional.audio.stoi import short_time_objective_intelligibility

            self.functions["stoi"] = short_time_objective_intelligibility
            self.dependencies["pystoi"] = _version("pystoi")
        if has_multiple_targets and any(self.metrics["separation"].values()):
            from utils.evaluation.bss_metrics import fixed_bss_metrics

            self.functions["bss"] = fixed_bss_metrics
            self.dependencies["fast_bss_eval"] = _version("fast-bss-eval")
        if self.metrics["non_intrusive"]["dnsmos"]:
            from utils.evaluation.dnsmos import LocalDNSMOS

            primary = self._resource("dnsmos/sig_bak_ovr.onnx")
            p808 = self._resource("dnsmos/model_v8.onnx")
            self.dnsmos = LocalDNSMOS(primary, p808, str(self.device), cpu_threads=cpu_threads)
            self.dependencies["onnxruntime"] = _version("onnxruntime-gpu", "onnxruntime")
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
            "dnsmos_providers": self.dnsmos.providers if self.metrics["non_intrusive"]["dnsmos"] else [],
            "parameters": {"snr_zero_mean": False, "si_snr_zero_mean": True, "si_sdr_zero_mean": True,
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
        if name == "snr":
            return self.functions[name](estimate, reference, zero_mean=False)
        if name == "si_snr":
            return self.functions[name](estimate, reference)
        if name == "sdr":
            return self.functions[name](estimate, reference, **BSS_PARAMETERS)
        return self.functions[name](estimate, reference, zero_mean=True)

    def _paired(self, name, estimate, reference, mixture_channel_waveform, sample_rate, *, enhanced_scores=None):
        """在同一目标内复用增强基础分数，PESQ 转采样仅用于该项。"""
        if name in SIGNAL_NAMES:
            improvement = name in {"snri", "si_snri", "sdri", "si_sdri"}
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
        return self.functions["stoi"](estimate, reference, sample_rate, extended=name == "estoi")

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

    def evaluate(self, prediction, targets, mixture, sample_rate, task, mixture_channel=0):
        """评估已配对的完整有效波形，返回逐目标指标及其成功、失败或不适用原因。"""
        prediction, mixture = _array(prediction, "prediction[S,T]"), _array(mixture, "mixture[C,T]")
        targets = None if targets is None else _array(targets, "targets[S,T]")
        if type(sample_rate) is not int or sample_rate <= 0:
            raise ValueError("sample_rate 必须为正整数")
        if mixture.shape[-1] != prediction.shape[-1] or (targets is not None and targets.shape != prediction.shape):
            raise ValueError("评估波形的目标数和有效长度必须严格一致")
        if type(mixture_channel) is not int or not 0 <= mixture_channel < mixture.shape[0]:
            raise ValueError("mixture_channel 超出 mixture 的通道范围")
        estimate = torch.from_numpy(prediction).to(self.device)
        expected = None if targets is None else torch.from_numpy(targets).to(self.device)
        mixture_channel_waveform = torch.from_numpy(mixture[mixture_channel]).to(self.device)
        records = []
        for target in range(prediction.shape[0]):
            enhanced_scores = {}
            reference_error = None
            if expected is not None and torch.sum((expected[target] - expected[target].mean()) ** 2).item() <= 1e-8:
                reference_error = "有效参考为静音或去均值后能量过低"
            for group in ("signal", "perceptual"):
                for name, enabled in self.metrics[group].items():
                    if not enabled:
                        continue
                    label = SIGNAL_NAMES.get(name, name.upper())
                    if expected is None:
                        records.append(self._record(target, label, status="not_applicable", reason="缺少参考目标"))
                    elif name == "pesq" and not self._reference_pesq_status(expected[target], sample_rate)[0]:
                        records.append(self._record(target, label, status="not_applicable",
                                                    reason=self._reference_pesq_status(expected[target], sample_rate)[1]))
                    elif reference_error:
                        records.append(self._record(target, label, status="failed", reason=reference_error))
                    else:
                        try:
                            with torch.inference_mode():
                                value = self._paired(
                                    name, estimate[target], expected[target], mixture_channel_waveform, sample_rate,
                                    enhanced_scores=enhanced_scores,
                                )
                            record = self._record(target, label, value)
                            if self.metrics["signal"].get(f"{name}i") and record["status"] == "ok":
                                enhanced_scores[name] = value
                            records.append(record)
                        except Exception as error:
                            records.append(self._record(target, label, status="failed", reason=f"{type(error).__name__}: {error}"))
            for name, enabled in self.metrics["non_intrusive"].items():
                if not enabled:
                    continue
                labels = [f"DNSMOS_{key}" for key in DNSMOS_NAMES] if name == "dnsmos" else (
                    [f"NISQA_{key}" for key in NISQA_NAMES] if name == "nisqa" else ["SRMR"]
                )
                try:
                    with torch.inference_mode():
                        if name == "dnsmos":
                            result = self.dnsmos(prediction[target], sample_rate)
                            values = [result[key] for key in DNSMOS_NAMES]
                        elif name == "nisqa":
                            values = self.nisqa(prediction[target], sample_rate)
                        else:
                            values = [self.functions["srmr"](estimate[target], sample_rate, **SRMR_PARAMETERS)]
                    records.extend(self._record(target, label, value) for label, value in zip(labels, values))
                except Exception as error:
                    records.extend(self._record(target, label, status="failed", reason=f"{type(error).__name__}: {error}") for label in labels)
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
