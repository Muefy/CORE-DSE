"""按真实有效长度训练冻结表征的独立 Probe，波形重建显式可选且不参与频谱监督。"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from utils.data.data_contract import get_target_count
from utils.tasks.task_base import TaskBase, validate_audio_configuration, validate_audio_length


class ProbeTask(nn.Module):
    """组织冻结表征、逐头频谱损失和仅供验证使用的重建波形。"""

    def __init__(self, base_model, probe_model, loss, kind, feature_names=None, dimension=2, crm_decode_clip=0.999999):
        """绑定底座与独立读出器，统一保持底座 eval/no_grad 并校验实际音频边界。"""
        super().__init__()
        if kind not in {"crm", "complex_spectrum"} or getattr(loss, "kind", None) != kind:
            raise ValueError("ProbeTask kind 必须与 ProbeLoss 一致")
        if isinstance(dimension, bool) or dimension not in {2, 3}:
            raise ValueError("Probe dimension 必须为 2 或 3")
        if isinstance(crm_decode_clip, bool) or not isinstance(crm_decode_clip, (int, float)) or not math.isfinite(crm_decode_clip) or not 0 < crm_decode_clip < 1:
            raise ValueError("crm_decode_clip 必须位于 (0,1)")
        self.base_model, self.probe_model, self.loss_function = base_model, probe_model, loss
        self.kind, self.dimension, self.crm_decode_clip = kind, dimension, float(crm_decode_clip)
        default_names = ["ce"] if kind == "crm" else list(probe_model.feature_channels)
        names = default_names if feature_names is None else list(feature_names)
        if not names or len(names) != len(set(names)) or any(not isinstance(name, str) or not name for name in names):
            raise ValueError("feature_names 必须为非空、无重复的特征名列表")
        if set(names) != set(default_names):
            raise ValueError("feature_names 必须与本次 Probe 实际创建的头一致")
        self.feature_names = tuple(names)
        self.base_model.requires_grad_(False)
        self.base_model.eval()
        self.audio_configuration = validate_audio_configuration(base_model, loss)
        self.audio_configuration["minimum_valid_samples"] = max(
            self.audio_configuration["minimum_input_samples"], self.audio_configuration["minimum_valid_samples"],
        )

    def train(self, mode=True):
        """仅切换 Probe 与损失的模式，任何训练切换后底座仍保持 eval。"""
        super().train(mode)
        self.base_model.eval()
        return self

    def _batch(self, batch, require_targets=False):
        """校验单目标规范 batch 及真实长度，需要监督时拒绝缺失或静音目标。"""
        mixture = TaskBase._validate_batch_audio(self, batch)
        if get_target_count(batch) != 1:
            raise ValueError("当前两条 Probe 链仅支持每条 mixture 一个监督目标")
        if not torch.isfinite(mixture).all():
            raise ValueError("Probe mixture 包含 NaN 或 Inf")
        lengths = batch.get("valid_lengths")
        if lengths is None:
            raise ValueError("Probe batch 必须提供 valid_lengths，不能用 padding 作为频谱监督")
        lengths = lengths.detach().cpu().tolist() if isinstance(lengths, torch.Tensor) else list(lengths)
        for length in lengths:
            validate_audio_length(length, self.audio_configuration, valid=True, context="Probe 有效片段")
        directions = TaskBase._directions(batch)[:, 0]
        if self.dimension == 2:
            directions = directions[:, 0]
        if require_targets:
            targets = batch.get("targets")
            if not isinstance(targets, torch.Tensor) or tuple(targets.shape) != (len(mixture), 1, mixture.shape[-1]):
                raise ValueError("Probe 监督需要 targets[B,1,T]，且与 mixture 严格对齐")
            if not torch.isfinite(targets).all():
                raise ValueError("Probe 目标包含 NaN 或 Inf")
            for index, length in enumerate(lengths):
                if not torch.any(targets[index, 0, :length] != 0):
                    sample_id = batch.get("sample_id", list(range(len(mixture))))[index]
                    raise ValueError(f"Probe 有效目标全静音：{sample_id}")
        return mixture, directions, [int(length) for length in lengths]

    @staticmethod
    def _groups(lengths):
        """将同长 mixture 放入同组，避免 padding 参与底座前向及中心 STFT 边界。"""
        groups = {}
        for index, length in enumerate(lengths):
            groups.setdefault(length, []).append(index)
        return groups.items()

    @torch.no_grad()
    def _waveform(self, prediction, mixture, length):
        """按链路原公式重建观察波形，解码不参与频谱监督的梯度计算。"""
        if self.kind == "crm":
            compressed = prediction.clamp(min=-self.crm_decode_clip, max=self.crm_decode_clip)
            mask = self.base_model._get_complex_masks_from_stacked(compressed)
            spectrum = self.base_model._get_stft(mixture)[:, 0] * mask
        else:
            spectrum = torch.complex(prediction[:, 0], prediction[:, 1])
        waveform = self.base_model._get_istft(spectrum, length)
        if waveform.shape != (len(mixture), length) or not torch.isfinite(waveform).all():
            raise ValueError("Probe 重建波形形状或数值无效")
        return waveform

    def forward(self, batch, reconstruct=False):
        """按真实长度分组返回逐头 RI，仅在显式请求时重建并补齐观察波形。"""
        if type(reconstruct) is not bool:
            raise ValueError("reconstruct 必须为布尔值")
        mixture, directions, lengths = self._batch(batch)
        self.base_model.eval()
        spectra = {name: [None] * len(mixture) for name in self.feature_names}
        waveforms = {name: [None] * len(mixture) for name in self.feature_names} if reconstruct else {}
        for length, indices in self._groups(lengths):
            waves, angles = mixture[indices, :, :length], directions[indices]
            input_scale = None
            with torch.no_grad():
                if self.kind == "crm":
                    features = self.base_model.extract_ce_feature(waves, angles)
                elif hasattr(self.base_model, "forward_with_probe_features"):
                    _, features, input_scale = self.base_model.forward_with_probe_features(waves, angles)
                else:
                    _, features = self.base_model.forward_with_features(waves, angles)
            outputs = {"ce": self.probe_model(features)} if self.kind == "crm" else self.probe_model(features)
            if set(outputs) != set(self.feature_names):
                raise ValueError("Probe 输出头与 feature_names 不一致")
            for name in self.feature_names:
                output = outputs[name]
                # 复谱 Probe 的监督目标仍使用原始幅度。
                if input_scale is not None:
                    output = output * input_scale
                rebuilt = self._waveform(output.detach(), waves, length) if reconstruct else None
                for offset, index in enumerate(indices):
                    spectra[name][index] = output[offset:offset + 1]
                    if reconstruct:
                        waveforms[name][index] = F.pad(rebuilt[offset:offset + 1], (0, mixture.shape[-1] - length))
        return {"spectra": spectra, "waveforms": {name: torch.stack(values) for name, values in waveforms.items()}, "valid_lengths": lengths}

    def objective(self, output, batch):
        """对每条 mixture 的真实片段构造监督，返回每头 [B] MSE 与验证波形。"""
        mixture, _, lengths = self._batch(batch, require_targets=True)
        if output.get("valid_lengths") != lengths or set(output.get("spectra", {})) != set(self.feature_names):
            raise ValueError("Probe 前向输出与当前 batch 的有效长度或头名称不一致")
        values = {name: [None] * len(mixture) for name in self.feature_names}
        for length, indices in self._groups(lengths):
            target = self.loss_function.build_target(self.base_model, mixture[indices, :, :length], batch["targets"][indices, 0, :length])
            for name in self.feature_names:
                prediction = torch.cat([output["spectra"][name][index] for index in indices])
                loss = self.loss_function(prediction, target)
                for offset, index in enumerate(indices):
                    values[name][index] = loss[offset]
        return {name: torch.stack(losses) for name, losses in values.items()}, output["waveforms"]
