"""在 evaluation 中读取本地 ONNX 权重计算 DNSMOS，保留原 ESPnet 的分帧与校准定义。"""

# Adapted from espnet2.enh.layers.dnsmos.DNSMOS_local (ESPnet 202509),
# licensed under Apache-2.0; original algorithm:
# https://github.com/microsoft/DNS-Challenge/tree/master/DNSMOS (MIT License).
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See pretrained/README.md for asset sources.

from pathlib import Path

import librosa
import numpy as np


class LocalDNSMOS:
    """复用两个本地 ONNX session，返回原始分数及非个性化校准后的分数。"""

    def __init__(self, primary_model, p808_model, device="cpu", *, cpu_threads=None):
        """校验显式模型文件和运行设备，不下载模型，也不隐式改用其他设备。"""
        import onnxruntime as ort
        import torch

        paths = [Path(primary_model).resolve(), Path(p808_model).resolve()]
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"DNSMOS 共享权重不存在：{path}")
        target = torch.device(device)
        if target.type not in {"cpu", "cuda"}:
            raise ValueError("DNSMOS 评估设备只支持 cpu 或 cuda")
        provider = "CUDAExecutionProvider" if target.type == "cuda" else "CPUExecutionProvider"
        if provider not in ort.get_available_providers():
            raise RuntimeError(f"ONNX Runtime 不支持所选评估设备：{provider}")
        providers = [(provider, {"device_id": target.index or 0})] if target.type == "cuda" else [provider]
        options = None
        if cpu_threads is not None:
            if type(cpu_threads) is not int or cpu_threads < 1:
                raise ValueError("DNSMOS cpu_threads 必须为正整数")
            options = ort.SessionOptions()
            options.intra_op_num_threads = cpu_threads
            options.inter_op_num_threads = cpu_threads
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.primary = ort.InferenceSession(str(paths[0]), sess_options=options, providers=providers)
        self.p808 = ort.InferenceSession(str(paths[1]), sess_options=options, providers=providers)
        if any(provider not in session.get_providers() for session in (self.primary, self.p808)):
            raise RuntimeError(f"ONNX Runtime 未能初始化所选评估设备：{provider}")
        self.device = str(target)
        self.providers = self.primary.get_providers()

    @staticmethod
    def _melspec(audio):
        """使用原 DNSMOS P.808 模型的 mel 谱和幅度映射。"""
        spectrum = librosa.feature.melspectrogram(
            y=audio, sr=16000, n_fft=321, hop_length=160, n_mels=120,
        )
        return ((librosa.power_to_db(spectrum, ref=np.max) + 40) / 40).T

    def __call__(self, audio, sample_rate):
        """按9.01秒窗口及1秒步长计算分数，短音频按原规则循环拼接。"""
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 1 or audio.size == 0 or not np.isfinite(audio).all():
            raise ValueError("DNSMOS 需要非空、有限的单通道波形")
        if sample_rate != 16000:
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
        window = int(9.01 * 16000)
        while audio.size < window:
            audio = np.append(audio, audio)
        count = int(np.floor(len(audio) / 16000) - 9.01) + 1
        scores = {key: [] for key in ("OVRL_raw", "SIG_raw", "BAK_raw", "OVRL", "SIG", "BAK", "P808_MOS")}
        for index in range(count):
            segment = audio[int(index * 16000):int((index + 9.01) * 16000)]
            if segment.size < window:
                continue
            features = np.array(segment).astype("float32")[None, :]
            mel = np.array(self._melspec(segment[:-160])).astype("float32")[None, :, :]
            p808 = self.p808.run(None, {"input_1": mel})[0][0][0]
            sig, bak, ovr = self.primary.run(None, {"input_1": features})[0][0]
            values = {
                "SIG_raw": sig, "BAK_raw": bak, "OVRL_raw": ovr,
                "SIG": np.poly1d([-0.08397278, 1.22083953, 0.0052439])(sig),
                "BAK": np.poly1d([-0.13166888, 1.60915514, -0.39604546])(bak),
                "OVRL": np.poly1d([-0.06766283, 1.11546468, 0.04602535])(ovr),
                "P808_MOS": p808,
            }
            for key, value in values.items():
                scores[key].append(value)
        if not scores["OVRL"]:
            raise ValueError("DNSMOS 没有可用评估窗口")
        return {key: float(np.array(values).mean()) for key, values in scores.items()}
