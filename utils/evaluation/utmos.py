"""用本地 SpeechMOS UTMOS22 Strong 检查点按严格等长批次评估完整语音自然度。"""

# 评分头和时间平均来自 SpeechMOS v1.2.0（MIT，Copyright (c) 2023 tarepan）。
# 使用 TorchAudio 的 wav2vec2_base 复现相同的 Fairseq 主干。声明见 pretrained/README.md。

from importlib.metadata import version
from pathlib import Path

import torch
from torch import nn

from utils.evaluation.batch_inference import equal_length_batches
from utils.evaluation.speaker_text_metrics import _metric_device, _mono_16k, _resource_hashes


_CHECKPOINT = "utmos22_strong_step7459_v1.pt"
_SHA256 = "38aa51ab79e2a4e09a1449758a4b37e9cbb2e8235a49662a732d33a9ba1e9bff"
_SOURCE = "https://github.com/tarepan/SpeechMOS/tree/ed25eacbfa42b99156c36ebec67a733b5dbb9b79"


def _torch_audio_state(state):
    """将 SpeechMOS 的 Fairseq 参数键映射到 TorchAudio wav2vec2 主干。"""
    transformer_layers = {
        "self_attn.": "attention.", "self_attn_layer_norm.": "layer_norm.",
        "fc1.": "feed_forward.intermediate_dense.", "fc2.": "feed_forward.output_dense.",
    }
    position = {"weight_g": "parametrizations.weight.original0", "weight_v": "parametrizations.weight.original1"}
    converted = {}
    for name, value in state.items():
        key = name.removeprefix("wav2vec2.")
        if key == name:
            converted[name] = value
            continue
        if key == "mask_emb":
            continue
        if key.startswith("feature_extractor.conv_layers."):
            layer, slot, param = key.removeprefix("feature_extractor.conv_layers.").split(".")
            component = {"0": "conv", "2": "layer_norm"}[slot]
            key = f"feature_extractor.conv_layers.{layer}.{component}.{param}"
        elif key.startswith("post_extract_proj."):
            key = "encoder.feature_projection.projection." + key.removeprefix("post_extract_proj.")
        elif key.startswith("layer_norm."):
            key = "encoder.feature_projection." + key
        elif key.startswith("encoder.pos_conv.0."):
            param = key.removeprefix("encoder.pos_conv.0.")
            key = "encoder.transformer.pos_conv_embed.conv." + position.get(param, param)
        elif key.startswith("encoder.layers."):
            layer, suffix = key.removeprefix("encoder.layers.").split(".", 1)
            for before, after in transformer_layers.items():
                if suffix.startswith(before):
                    suffix = after + suffix.removeprefix(before)
                    break
            key = f"encoder.transformer.layers.{layer}.{suffix}"
        elif key.startswith("encoder.layer_norm."):
            key = "encoder.transformer." + key.removeprefix("encoder.")
        else:
            raise ValueError(f"UTMOS 无法转换检查点参数：{name}")
        converted[f"wav2vec2.{key}"] = value
    return converted


class _UTMOS22Strong(nn.Module):
    """以 wav2vec2 特征、域和评分者嵌入预测整条音频的自然度。"""

    def __init__(self):
        """构造与 SpeechMOS 固定检查点形状一致的主干和评分头。"""
        from torchaudio.models import wav2vec2_base

        super().__init__()
        self.wav2vec2 = wav2vec2_base()
        self.domain_emb = nn.Parameter(torch.empty(1, 128), requires_grad=False)
        self.judge_emb = nn.Parameter(torch.empty(1, 128), requires_grad=False)
        self.blstm = nn.LSTM(1024, 512, batch_first=True, bidirectional=True)
        self.projection = nn.Sequential(nn.Linear(1024, 2048), nn.ReLU(), nn.Linear(2048, 1))

    def forward(self, waveform):
        """融合域、评分者条件和帧级特征，按时间平均得到每条 MOS。"""
        frames, _ = self.wav2vec2(waveform)
        batch, count, _ = frames.shape
        conditions = (self.domain_emb.expand(batch, count, -1), self.judge_emb.expand(batch, count, -1))
        recurrent, _ = self.blstm(torch.cat((frames, *conditions), dim=-1))
        return self.projection(recurrent).mean(dim=1).squeeze(-1) * 2 + 3


class LocalUTMOS:
    """从本地权重计算整条语音的 UTMOS22 Strong 分数。"""

    def __init__(self, resource_root, device="cpu", cpu_threads=None):
        """验证资源与设备、加载检查点并切换到评估模式。"""
        self.device = _metric_device(device, cpu_threads)
        directory = Path(resource_root).resolve() / "utmos"
        assets = _resource_hashes(directory, {_CHECKPOINT: _SHA256})
        with torch.random.fork_rng(devices=[]):
            self.model = _UTMOS22Strong()
        state = torch.load(directory / _CHECKPOINT, map_location="cpu", weights_only=True, mmap=True)
        self.model.load_state_dict(_torch_audio_state(state), strict=True)
        self.model.to(self.device).eval()
        self._metadata = {
            "model": "UTMOS22 Strong", "version": "SpeechMOS v1.2.0", "source": _SOURCE,
            "resource_dir": str(directory), "sha256": assets, "device": str(self.device),
            "dependencies": {name: version(name) for name in ("torch", "torchaudio")},
            "sample_rate": 16000, "inference": "whole utterance", "dtype": "float32",
        }

    def metadata(self):
        """记录 UTMOS 来源、权重哈希和实际依赖版本。"""
        return self._metadata

    def _score_batch(self, waveforms):
        """对严格等长的完整波形批量预测，不补零或改变时间平均范围。"""
        if any(len(waveform) < 400 for waveform in waveforms):
            raise ValueError("UTMOS 音频短于形成一帧 wav2vec2 特征所需的长度")
        with torch.inference_mode():
            scores = self.model(torch.stack(waveforms).to(self.device)).cpu()
        return scores.tolist()

    def score_batch(self, waveforms, sample_rate, batch_size=8):
        """按长度分桶并隔离异常，逐条返回自然度或异常。"""
        converted, positions, result = [], [], [None] * len(waveforms)
        for index, waveform in enumerate(waveforms):
            try:
                converted.append(_mono_16k(waveform, sample_rate, "UTMOS"))
                positions.append(index)
            except Exception as error:
                result[index] = error
        values = equal_length_batches(converted, self._score_batch, batch_size)
        for index, value in zip(positions, values):
            result[index] = value
        return result

    def __call__(self, waveform, sample_rate):
        """将有效单路音频重采样至 16 kHz 后预测自然度。"""
        return self._score_batch([_mono_16k(waveform, sample_rate, "UTMOS")])[0]
