"""批量评估独立注册语音的声纹相似度，并保留历史转写及词、字符错误率实现。"""

# WavLM 权重转换及 ECAPA-TDNN 推理结构参考 Hugging Face Open TTS Leaderboard
# (Apache-2.0) 和 Microsoft UniSpeech。来源及许可见 pretrained/README.md。

import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F

from utils.evaluation.batch_inference import equal_length_batches
from utils.inference.inference_data import file_sha256, waveform_sha256


_SAMPLE_RATE = 16_000
_SPEAKER_CHECKPOINT = "wavlm_large_finetune.pth"
_SPEAKER_SHA256 = "51f07e3b94d9e0262a6a675ef5a087be3dd09e8c62e9d886827f44f82fe7f94b"
_SPEAKER_CONFIG_SHA256 = "a3d8fe831aaf63d725b54a8ac36f3549cd4365c5086774b2c89cabbc6f9e129d"
_SPEAKER_MIRROR_REVISION = "f127f699a44abb1c6e05f03522bd1b8c48be3184"
_SPEAKER_CONFIG_REVISION = "c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c"
_SPEAKER_SOURCE_REVISION = "2e35df74c115fe5d2a3b652acd2907820aeee8d5"
_WHISPER_REVISION = "06f233fe06e710322aca913c1bc4249a0d71fce1"
_WHISPER_SHA256 = {
    "model.safetensors": "a8e94b85976e5864ba3e9525c7e6c83b2a1eca42d4b797a0c7c24d778e40fd95",
    "config.json": "ad0e8d1e46f4d01f7861a21509e5d0f977d6cc1f367a370603c92541d819807b",
    "generation_config.json": "fbdfa70135de9b1d31553393f14e80aaeb1936ea36576b2ba864055943c09d23",
    "preprocessor_config.json": "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711",
    "tokenizer.json": "6d8cbd7cd0d8d5815e478dac67b85a26bbe77c1f5e0c6d76d1ce2abc0e5f21ca",
    "tokenizer_config.json": "844b642c73a91359722f47b35705f7174686df33d252695d8572cf9ac03a6389",
    "normalizer.json": "bf1c507dc8724ca9cf9903640dacfb69dae2f00edee4f21ceba106a7392f26dd",
    "special_tokens_map.json": "1c70773c078cb2ca96e0fcff113102f1d3e2b1504272c3bb63b035d4a6700d87",
    "added_tokens.json": "3c51f66c4c21f9e126970078f11ae77a78c74aee8df606ee9daba86e467108e0",
    "merges.txt": "2df2990a395e35e8dfbc7511e08c12d56018d8d04691e0133e5d63b21e154dc6",
    "vocab.json": "e2aa043ef015641d363d8288e7c241c85e36a5c761fb303598e0710233344387",
}


def _metric_device(device, cpu_threads):
    """验证评估设备和宿主进程传入的线程数。"""
    device = torch.device(device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("语音评估设备只支持 cpu 或 cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("语音评估所选 CUDA 设备不可用")
    if cpu_threads is not None and (type(cpu_threads) is not int or cpu_threads < 1):
        raise ValueError("语音评估 cpu_threads 必须为正整数")
    return device


def _mono_16k(audio, sample_rate, metric):
    """校验单路波形，并用 TorchAudio 重采样至三个模型共用的 16 kHz。"""
    if type(sample_rate) is not int or sample_rate < 1:
        raise ValueError(f"{metric} 采样率必须为正整数")
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
        raise ValueError(f"{metric} 需要非空、有限的单通道波形")
    waveform = torch.from_numpy(np.ascontiguousarray(samples))
    if sample_rate != _SAMPLE_RATE:
        from torchaudio.functional import resample

        waveform = resample(waveform, sample_rate, _SAMPLE_RATE)
    return waveform


def _resource_hashes(directory, expected):
    """逐文件校验固定共享资源，并返回实际读取的 SHA256。"""
    paths = [directory / name for name in expected]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"语音评估共享资源缺失：{missing}")
    actual = {path.name: file_sha256(path) for path in paths}
    mismatched = [str(directory / name) for name, digest in actual.items() if expected[name] != digest]
    if mismatched:
        raise ValueError(f"语音评估共享资源的 SHA256 与固定版本不一致：{mismatched}")
    return actual


class _ConvBlock(nn.Module):
    """保留 ECAPA-TDNN 的 Conv1d、ReLU、BatchNorm 次序。"""

    def __init__(self, input_dim, output_dim, kernel_size=1, padding=0):
        """创建声纹检查点中的卷积与归一化参数。"""
        super().__init__()
        self.conv = nn.Conv1d(input_dim, output_dim, kernel_size, padding=padding)
        self.bn = nn.BatchNorm1d(output_dim)

    def forward(self, x):
        """在通道维映射帧序列。"""
        return self.bn(F.relu(self.conv(x)))


class _Res2Block(nn.Module):
    """沿通道分组逐级传递局部上下文。"""

    def __init__(self, channels, dilation):
        """固定上游检查点的八组扩张卷积。"""
        super().__init__()
        self.width = channels // 8
        self.convs = nn.ModuleList(
            nn.Conv1d(self.width, self.width, 3, padding=dilation, dilation=dilation) for _ in range(7)
        )
        self.bns = nn.ModuleList(nn.BatchNorm1d(self.width) for _ in range(7))

    def forward(self, x):
        """逐组融合前一组，保留最后一组的旁路。"""
        groups = x.split(self.width, dim=1)
        outputs = []
        for group, conv, norm in zip(groups, self.convs, self.bns):
            if outputs:
                group = group + outputs[-1]
            outputs.append(norm(F.relu(conv(group))))
        return torch.cat([*outputs, groups[-1]], dim=1)


class _ChannelGate(nn.Module):
    """以整段帧均值生成声纹通道权重。"""

    def __init__(self, channels):
        """构造 128 维压缩的通道门控。"""
        super().__init__()
        self.linear1 = nn.Linear(channels, 128)
        self.linear2 = nn.Linear(128, channels)

    def forward(self, x):
        """对通道进行门控并保持帧数。"""
        weights = torch.sigmoid(self.linear2(F.relu(self.linear1(x.mean(dim=-1)))))
        return x * weights.unsqueeze(-1)


class _SERes2Block(nn.Module):
    """结合残差、多尺度扩张卷积与通道门控。"""

    def __init__(self, channels, dilation):
        """保留原始检查点使用的子模块键名。"""
        super().__init__()
        self.Conv1dReluBn1 = _ConvBlock(channels, channels)
        self.Res2Conv1dReluBn = _Res2Block(channels, dilation)
        self.Conv1dReluBn2 = _ConvBlock(channels, channels)
        self.SE_Connect = _ChannelGate(channels)

    def forward(self, x):
        """提取上下文特征并叠加残差。"""
        features = self.Conv1dReluBn1(x)
        features = self.Res2Conv1dReluBn(features)
        return x + self.SE_Connect(self.Conv1dReluBn2(features))


class _AttentionPool(nn.Module):
    """通过帧级注意力汇总逐通道均值和标准差。"""

    def __init__(self, channels):
        """创建上游 Global context disabled 的池化头。"""
        super().__init__()
        self.linear1 = nn.Conv1d(channels, 128, 1)
        self.linear2 = nn.Conv1d(128, channels, 1)

    def forward(self, x):
        """以时间轴归一化权重计算前两阶矩。"""
        weights = self.linear2(torch.tanh(self.linear1(x))).softmax(dim=-1)
        mean = (weights * x).sum(dim=-1)
        variance = (weights * x.square()).sum(dim=-1) - mean.square()
        return torch.cat((mean, variance.clamp_min(1e-9).sqrt()), dim=1)


class _WavLMSpeakerEncoder(nn.Module):
    """通过 WavLM-Large 的各层特征和 ECAPA-TDNN 生成 256 维说话人嵌入。"""

    def __init__(self, backbone):
        """组装 WavLM 主干与 UniSpeech 检查点中的声纹头。"""
        super().__init__()
        self.wavlm = backbone
        self.feature_weight = nn.Parameter(torch.zeros(backbone.config.num_hidden_layers + 1))
        self.instance_norm = nn.InstanceNorm1d(backbone.config.hidden_size)
        self.layer1 = _ConvBlock(backbone.config.hidden_size, 512, kernel_size=5, padding=2)
        self.layer2 = _SERes2Block(512, 2)
        self.layer3 = _SERes2Block(512, 3)
        self.layer4 = _SERes2Block(512, 4)
        self.conv = nn.Conv1d(1536, 1536, 1)
        self.pooling = _AttentionPool(1536)
        self.bn = nn.BatchNorm1d(3072)
        self.linear = nn.Linear(3072, 256)

    def forward(self, audio):
        """对等长的 `[B,T]` 波形计算未归一化声纹嵌入。"""
        hidden = self.wavlm(audio, output_hidden_states=True).hidden_states
        weights = self.feature_weight.softmax(dim=0).reshape(-1, 1, 1, 1)
        weighted = (weights * torch.stack(hidden)).sum(dim=0).transpose(1, 2)
        first = self.layer1(self.instance_norm(weighted + 1e-6))
        second = self.layer2(first)
        third = self.layer3(second)
        fourth = self.layer4(third)
        frames = F.relu(self.conv(torch.cat((second, third, fourth), dim=1)))
        return self.linear(self.bn(self.pooling(frames)))


def _speaker_state(state):
    """将原始 UniSpeech 主干键转换为 Transformers WavLM 键，保留声纹头参数。"""
    prefixes = {
        "post_extract_proj.": "feature_projection.projection.",
        "layer_norm.": "feature_projection.layer_norm.",
        "encoder.layer_norm.": "encoder.layer_norm.",
    }
    suffixes = {
        "self_attn.q_proj.": "attention.q_proj.", "self_attn.k_proj.": "attention.k_proj.",
        "self_attn.v_proj.": "attention.v_proj.", "self_attn.out_proj.": "attention.out_proj.",
        "self_attn.grep_linear.": "attention.gru_rel_pos_linear.",
        "self_attn.relative_attention_bias.": "attention.rel_attn_embed.",
        "self_attn_layer_norm.": "layer_norm.", "final_layer_norm.": "final_layer_norm.",
        "fc1.": "feed_forward.intermediate_dense.", "fc2.": "feed_forward.output_dense.",
    }
    position = {
        "bias": "bias", "weight_g": "parametrizations.weight.original0",
        "weight_v": "parametrizations.weight.original1",
    }
    result = {}
    for name, value in state.items():
        if name.startswith("loss_calculator."):
            continue
        key = name.removeprefix("feature_extract.model.")
        if key == name:
            result[name] = value
            continue
        mapped = None
        if key == "mask_emb":
            mapped = "masked_spec_embed"
        elif key.startswith("encoder.pos_conv.0."):
            suffix = position.get(key.removeprefix("encoder.pos_conv.0."))
            if suffix is not None:
                mapped = f"encoder.pos_conv_embed.conv.{suffix}"
        elif key.startswith("feature_extractor.conv_layers."):
            layer, suffix = key.removeprefix("feature_extractor.conv_layers.").split(".", 1)
            if suffix == "0.weight":
                mapped = f"feature_extractor.conv_layers.{layer}.conv.weight"
            elif suffix.startswith("2.1."):
                mapped = f"feature_extractor.conv_layers.{layer}.layer_norm.{suffix.removeprefix('2.1.')}"
        elif key.startswith("encoder.layers."):
            layer, suffix = key.removeprefix("encoder.layers.").split(".", 1)
            if suffix == "self_attn.grep_a":
                mapped = f"encoder.layers.{layer}.attention.gru_rel_pos_const"
            else:
                for source, target in suffixes.items():
                    if suffix.startswith(source):
                        mapped = f"encoder.layers.{layer}.{target}{suffix.removeprefix(source)}"
                        break
        else:
            for source, target in prefixes.items():
                if key.startswith(source):
                    mapped = target + key.removeprefix(source)
                    break
        if mapped is None:
            raise ValueError(f"SpkSim 无法转换检查点参数：{name}")
        result[f"wavlm.{mapped}"] = value
    return result


class LocalSpeakerSimilarity:
    """计算增强语音与独立注册语音的 WavLM-Large/ECAPA 嵌入余弦。"""

    def __init__(self, resource_root, device="cpu", cpu_threads=None):
        """从共享 spksim 目录加载固定 UniSpeech 权重及架构配置。"""
        from transformers import WavLMConfig, WavLMModel

        self.device = _metric_device(device, cpu_threads)
        directory = Path(resource_root).resolve() / "spksim"
        assets = _resource_hashes(directory, {_SPEAKER_CHECKPOINT: _SPEAKER_SHA256, "config.json": _SPEAKER_CONFIG_SHA256})
        config = WavLMConfig.from_json_file(directory / "config.json")
        config.apply_spec_augment = False
        config.layerdrop = 0.0
        with torch.random.fork_rng(devices=[]):
            self.model = _WavLMSpeakerEncoder(WavLMModel(config))
        state = torch.load(directory / _SPEAKER_CHECKPOINT, map_location="cpu", weights_only=True, mmap=True)
        self.model.load_state_dict(_speaker_state(state["model"]), strict=True)
        self.model.to(self.device).eval()
        self._embeddings = {}
        self._metadata = {
            "model": "UniSpeech WavLM-Large + ECAPA-TDNN",
            "source": "https://github.com/microsoft/UniSpeech/tree/main/downstreams/speaker_verification",
            "mirror_revision": _SPEAKER_MIRROR_REVISION,
            "architecture_revision": _SPEAKER_CONFIG_REVISION, "adapter_revision": _SPEAKER_SOURCE_REVISION,
            "resource_dir": str(directory), "sha256": assets, "device": str(self.device),
            "dependencies": {name: version(name) for name in ("torch", "torchaudio", "transformers", "soundfile")},
            "sample_rate": _SAMPLE_RATE, "reference": "enrollment", "similarity": "cosine", "dtype": "float32",
        }

    def metadata(self):
        """记录声纹模型来源、配置、实际权重哈希和依赖版本。"""
        return self._metadata

    def _embed_batch(self, waveforms):
        """编码严格等长的完整波形，以逐条归一化保持原声纹口径。"""
        for waveform in waveforms:
            if waveform.numel() < 720 or not torch.any(waveform != 0):
                raise ValueError("SpkSim 音频全静音或短于形成两帧声纹特征所需的长度")
        with torch.inference_mode():
            audio = torch.stack(waveforms).to(self.device)
            audio = F.layer_norm(audio, (audio.shape[-1],))
            embeddings = self.model(audio)
            norms = torch.linalg.vector_norm(embeddings, dim=-1, keepdim=True)
            if not torch.isfinite(norms).all() or torch.any(norms <= 0):
                raise ValueError("SpkSim 声纹嵌入的模长无效")
            return list((embeddings / norms).cpu())

    def _embed(self, waveform):
        """编码一条完整波形，供旧调用入口与注册缓存复用。"""
        return self._embed_batch([waveform])[0]

    def encode(self, waveform, sample_rate):
        """编码一条音频，供多个注册语音比较共用。"""
        return self._embed(_mono_16k(waveform, sample_rate, "SpkSim"))

    def encode_batch(self, waveforms, sample_rate, batch_size=8):
        """按有效长度分桶批量编码，逐条返回嵌入或异常。"""
        converted, positions, result = [], [], [None] * len(waveforms)
        for index, waveform in enumerate(waveforms):
            try:
                converted.append(_mono_16k(waveform, sample_rate, "SpkSim"))
                positions.append(index)
            except Exception as error:
                result[index] = error
        values = equal_length_batches(converted, self._embed_batch, batch_size)
        for index, value in zip(positions, values):
            result[index] = value
        return result

    @staticmethod
    def _enrollment_key(enrollment):
        """以注册标识、文件和内容身份定位可复用的嵌入。"""
        return (enrollment["enrollment_id"], Path(enrollment["enrollment_path"]), enrollment["waveform_sha256"])

    def prepare_enrollments(self, enrollments, batch_size=8):
        """去重读取尚未缓存的注册音频，按采样率和长度批量预热。"""
        pending = {}
        for enrollment in enrollments:
            key = self._enrollment_key(enrollment)
            if key in self._embeddings or key in pending:
                continue
            try:
                reference, rate = sf.read(key[1], dtype="float32", always_2d=True)
                if (reference.shape != (enrollment["num_samples"], 1) or rate != enrollment["sample_rate"]
                        or waveform_sha256(reference[:, 0]) != enrollment["waveform_sha256"]):
                    raise ValueError(f"SpkSim 注册音频的采样率、形状或内容身份不一致：{key[1]}")
                pending[key] = _mono_16k(reference[:, 0], rate, "SpkSim")
            except Exception as error:
                self._embeddings[key] = error
        keys = list(pending)
        values = equal_length_batches([pending[key] for key in keys], self._embed_batch, batch_size)
        self._embeddings.update(zip(keys, values))

    def compare(self, estimate, enrollment):
        """比较已编码音频与校验后缓存的注册语音。"""
        key = self._enrollment_key(enrollment)
        if key not in self._embeddings:
            self.prepare_enrollments([enrollment], 1)
        reference = self._embeddings[key]
        if isinstance(reference, Exception):
            raise RuntimeError(f"{type(reference).__name__}: {reference}") from None
        return float(estimate.dot(reference).clamp(-1.0, 1.0))

    def __call__(self, waveform, sample_rate, enrollment):
        """返回单条待测语音和目标注册语音的余弦相似度。"""
        return self.compare(self.encode(waveform, sample_rate), enrollment)


def _edit_counts(reference, hypothesis, reference_field):
    """用同一确定性最短编辑路径统计词或字符的替换、删除和插入。"""
    previous = [(index, 0, 0, index) for index in range(len(hypothesis) + 1)]
    for index, expected in enumerate(reference, start=1):
        row = [(index, 0, index, 0)]
        for column, actual in enumerate(hypothesis, start=1):
            if expected == actual:
                row.append(previous[column - 1])
                continue
            cost, substitutions, deletions, insertions = previous[column - 1]
            replace = (cost + 1, substitutions + 1, deletions, insertions)
            cost, substitutions, deletions, insertions = previous[column]
            delete = (cost + 1, substitutions, deletions + 1, insertions)
            cost, substitutions, deletions, insertions = row[-1]
            insert = (cost + 1, substitutions, deletions, insertions + 1)
            row.append(min((replace, delete, insert), key=lambda entry: entry[0]))
        previous = row
    errors, substitutions, deletions, insertions = previous[-1]
    return {"value": errors / len(reference), "substitutions": substitutions, "deletions": deletions,
            "insertions": insertions, reference_field: len(reference)}


def character_error_counts(reference, asr_transcript, normalizer):
    """使用与 WER 一致的文本规范化，去空白后按 Unicode 码点计算 CER。"""
    if not isinstance(reference, str) or not isinstance(asr_transcript, str):
        raise ValueError("CER 参考和 ASR 转写必须为字符串")
    expected = "".join(normalizer(reference).split())
    if not expected:
        raise ValueError("CER 参考转写经英语规范化后没有字符")
    hypothesis = "".join(normalizer(asr_transcript).split())
    return _edit_counts(expected, hypothesis, "reference_chars")


class LocalWordErrorRate:
    """对完整单路音频使用 Whisper large-v3 解码并比较英语标注转写。"""

    def __init__(self, resource_root, device="cpu", cpu_threads=None):
        """从本地 wer 目录加载模型、处理器和英语文本规范化词表。"""
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

        self.device = _metric_device(device, cpu_threads)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        directory = Path(resource_root).resolve() / "wer"
        assets = _resource_hashes(directory, _WHISPER_SHA256)
        self.processor = WhisperProcessor.from_pretrained(directory, local_files_only=True)
        with torch.random.fork_rng(devices=[]):
            self.model = WhisperForConditionalGeneration.from_pretrained(
                directory, local_files_only=True, use_safetensors=True, torch_dtype=self.dtype,
            )
        self.model.to(self.device).eval()
        # 用显式的英语转写设置构造前缀，关闭检查点内带的旧解码前缀。
        self.model.generation_config.forced_decoder_ids = None
        self.normalizer = EnglishTextNormalizer(json.loads((directory / "normalizer.json").read_text(encoding="utf-8")))
        self._metadata = {
            "model": "openai/whisper-large-v3", "revision": _WHISPER_REVISION,
            "source": "https://huggingface.co/openai/whisper-large-v3", "resource_dir": str(directory),
            "sha256": assets, "device": str(self.device), "dtype": str(self.dtype),
            "dependencies": {name: version(name) for name in ("torch", "torchaudio", "transformers", "safetensors")},
            "sample_rate": _SAMPLE_RATE, "language": "en", "task": "transcribe", "decoding": "greedy",
            "forced_decoder_ids": None, "condition_on_prev_tokens": False,
            "normalizer": "Whisper EnglishTextNormalizer", "reference": "annotated transcript",
        }

    def metadata(self):
        """记录 ASR 模型来源及哈希、解码和文本规范化口径。"""
        return self._metadata

    def _reference_tokens(self, reference):
        """规范化参考转写并拒绝无法计算 WER 的空参考。"""
        if not isinstance(reference, str):
            raise ValueError("WER 参考转写必须为字符串")
        tokens = self.normalizer(reference).split()
        if not tokens:
            raise ValueError("WER 参考转写经英语规范化后没有单词")
        return tokens

    def _decode(self, audio, *, long_audio=False):
        """在已重采样波形上执行同一套贪心解码。"""
        inputs = self.processor(
            audio, sampling_rate=_SAMPLE_RATE, return_tensors="pt", return_attention_mask=True,
            truncation=False, padding="longest" if long_audio else "max_length",
        )
        with torch.inference_mode():
            token_ids = self.model.generate(
                input_features=inputs.input_features.to(device=self.device, dtype=self.dtype),
                attention_mask=inputs.attention_mask.to(self.device),
                language="en", task="transcribe", do_sample=False, num_beams=1,
                return_timestamps=long_audio, condition_on_prev_tokens=False,
            )
        return self.processor.batch_decode(token_ids.cpu(), skip_special_tokens=True)

    def transcribe(self, waveform, sample_rate):
        """返回单路音频的原始英语转写，长音频按时间戳分段。"""
        audio = _mono_16k(waveform, sample_rate, "WER").numpy()
        long_audio = len(audio) > self.processor.feature_extractor.n_samples
        return self._decode(audio, long_audio=long_audio)[0]

    def transcribe_batch(self, waveforms, sample_rate):
        """同长度短音频共用一次解码，长音频或长度不同时逐路解码。"""
        audio = [_mono_16k(waveform, sample_rate, "WER").numpy() for waveform in waveforms]
        if not audio:
            return []
        sample_limit = self.processor.feature_extractor.n_samples
        lengths = {len(waveform) for waveform in audio}
        if len(lengths) == 1 and len(audio[0]) <= sample_limit:
            return self._decode(audio)
        return [self._decode(waveform, long_audio=len(waveform) > sample_limit)[0] for waveform in audio]

    def score_transcript(self, reference, asr_transcript):
        """对标注和原始 ASR 转写应用相同规范化，返回 WER 与编辑计数。"""
        if not isinstance(asr_transcript, str):
            raise ValueError("WER ASR 转写必须为字符串")
        return _edit_counts(self._reference_tokens(reference), self.normalizer(asr_transcript).split(), "reference_words")

    def score_character_error(self, reference, asr_transcript):
        """复用同一 ASR 转写和英语规范化计算 CER。"""
        return character_error_counts(reference, asr_transcript, self.normalizer)

    def __call__(self, waveform, sample_rate, transcript):
        """返回逐目标 WER、编辑计数与未作文本规范化的 ASR 转写。"""
        reference = self._reference_tokens(transcript)
        text = self.transcribe(waveform, sample_rate)
        return {**_edit_counts(reference, self.normalizer(text).split(), "reference_words"), "asr_transcript": text}
