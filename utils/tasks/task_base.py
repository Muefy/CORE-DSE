"""统一训练与推理任务，预检实际 STFT 可重建条件并只对有效目标片段计算损失。"""

from numbers import Integral

import torch
from torch import nn
from torch.nn import functional as F

from utils.data.data_contract import get_target_count


def _stft_settings(module):
    """提取现有模型或损失实际使用的 STFT 参数，不更改其实现。"""
    if hasattr(module, "stft_length") and hasattr(module, "stft_shift"):
        size, hop = module.stft_length, module.stft_shift
        win = getattr(module, "win_length", size)
        mode = getattr(module, "pad_mode", "reflect")
    elif hasattr(module, "n_fft") and hasattr(module, "hop_len"):
        size, hop = module.n_fft, module.hop_len
        win = getattr(module, "win_len", size)
        mode = "constant" if type(module).__name__ == "STFTLoss" else getattr(module, "pad_mode", "reflect")
    else:
        return None
    values = (size, hop, win)
    if any(isinstance(value, bool) or not isinstance(value, Integral) or value < 1 for value in values) or win > size:
        raise ValueError("STFT 参数必须为正整数且 win_length 不大于 n_fft")
    size, hop, win = map(int, values)
    window = getattr(module, "window", None)
    window = torch.ones(win, dtype=torch.float64) if window is None else torch.as_tensor(window).detach().cpu().to(torch.float64)
    if window.ndim != 1 or len(window) != win or not torch.isfinite(window).all():
        raise ValueError("STFT 实际窗函数长度或数值无效")
    centered = bool(getattr(module, "center", True))
    return size, hop, win, window, mode, centered


def validate_audio_configuration(model, loss=None):
    """预检实际窗和帧移的 NOLA 及重建，返回模型与损失的最短有效输入边界。"""
    result = {"minimum_input_samples": 1, "minimum_valid_samples": 1, "stft": []}
    for owner_name, owner, key in (("model", model, "minimum_input_samples"), ("loss", loss, "minimum_valid_samples")):
        if owner is None:
            continue
        for name, module in owner.named_modules():
            settings = _stft_settings(module)
            if settings is None:
                continue
            size, hop, win, window, mode, centered = settings
            minimum = size // 2 + 1 if centered and mode == "reflect" else (1 if centered else size)
            result[key] = max(result[key], minimum)
            if owner_name == "model":
                # 仅重建模型要求 NOLA，纯频谱损失无需执行逆变换。
                padded = F.pad(window, ((size - win) // 2, size - win - (size - win) // 2))
                envelope = torch.zeros(hop, dtype=torch.float64)
                envelope.index_add_(0, torch.arange(size) % hop, padded.square())
                if torch.any(envelope <= 1e-11):
                    raise ValueError(f"{owner_name}.{name} 的实际窗与 hop={hop} 不满足 NOLA 可重建条件")
                length = max(minimum, size + hop + 17)
                probe = torch.linspace(-0.7, 0.9, length, dtype=torch.float64)
                try:
                    spectrum = torch.stft(probe, size, hop, win, window, center=centered, pad_mode=mode, return_complex=True)
                    rebuilt = torch.istft(spectrum, size, hop, win, window, center=centered, length=length)
                except RuntimeError as error:
                    raise ValueError(f"{owner_name}.{name} 的实际 STFT 配置无法重建：{error}") from error
                if not torch.allclose(probe, rebuilt, atol=1e-7, rtol=1e-6):
                    raise ValueError(f"{owner_name}.{name} 的实际 STFT 配置不能重建输入")
            result["stft"].append({"module": f"{owner_name}.{name}", "n_fft": size, "hop_length": hop, "win_length": win, "minimum_samples": minimum})
    return result


def validate_audio_length(length, configuration, *, valid=False, context="audio"):
    """在调用反射填充或损失前检查真实长度，并给出明确的边界诊断。"""
    minimum = configuration["minimum_valid_samples" if valid else "minimum_input_samples"]
    if isinstance(length, bool) or not isinstance(length, Integral) or length < minimum:
        raise ValueError(f"{context} 的长度必须不小于 {minimum} 个采样点，当前为 {length!r}")


class TaskBase(nn.Module):
    """管理规范 [B,S,T] 预测、音频边界及逐混合等权目标损失。"""

    validate_audio_configuration = staticmethod(validate_audio_configuration)
    validate_audio_length = staticmethod(validate_audio_length)

    def __init__(self, model, loss=None):
        """保存入口绑定的模型和损失，并立即预检其真实 STFT 参数。"""
        super().__init__()
        self.model, self.loss_function = model, loss
        self.audio_configuration = validate_audio_configuration(model, loss)

    @staticmethod
    def _as_waveforms(output):
        """将单路输出统一为 [B,S,T]，不截断或补齐错误目标数。"""
        if not isinstance(output, torch.Tensor):
            raise TypeError("模型必须返回波形 Tensor")
        if output.ndim == 2:
            return output.unsqueeze(1)
        if output.ndim != 3:
            raise ValueError(f"模型输出必须为 [B,T] 或 [B,S,T]，当前为 {tuple(output.shape)}")
        return output

    def _validate_batch_audio(self, batch):
        """在模型前向前验证混合形状及可获得的有效长度。"""
        mixture = batch.get("mixture")
        if not isinstance(mixture, torch.Tensor) or mixture.ndim != 3 or min(mixture.shape) <= 0:
            raise ValueError("任务需要非空 mixture[B,C,T]")
        validate_audio_length(mixture.shape[-1], self.audio_configuration, context="模型输入")
        if "valid_lengths" in batch:
            lengths = batch["valid_lengths"]
            lengths = lengths.detach().cpu().tolist() if isinstance(lengths, torch.Tensor) else list(lengths)
            if len(lengths) != len(mixture):
                raise ValueError("valid_lengths 与 batch 大小不一致")
            for length in lengths:
                validate_audio_length(length, self.audio_configuration, valid=self.loss_function is not None, context="有效目标片段")
                if length > mixture.shape[-1]:
                    raise ValueError("有效长度超过混合波形长度")
        return mixture

    def forward(self, batch):
        """由具体任务实现模型前向。"""
        raise NotImplementedError

    @staticmethod
    def _directions(batch):
        """校验与目标同序的 [B,S,2] 说话人方向，保持统一角度表示。"""
        count = get_target_count(batch)
        mixture, directions = batch.get("mixture"), batch.get("speaker_doas_deg")
        if not isinstance(mixture, torch.Tensor) or mixture.ndim != 3:
            raise ValueError("定向任务需要 mixture[B,C,T]")
        if not isinstance(directions, torch.Tensor) or tuple(directions.shape) != (mixture.shape[0], count, 2):
            raise ValueError("定向任务需要与目标同序的 speaker_doas_deg[B,S,2]")
        if not torch.isfinite(directions).all() or torch.any((directions[..., 0] < 0) | (directions[..., 0] >= 360) | (directions[..., 1].abs() > 90)):
            raise ValueError("speaker_doas_deg 数值或角度范围无效")
        return directions

    def _check_prediction(self, prediction, batch):
        """检查预测、目标数量和有效长度，拒绝用 padding 或静音目标掩盖错误。"""
        if self.loss_function is None:
            raise ValueError("有参考损失计算必须绑定实际 Loss")
        targets = batch.get("targets")
        if not isinstance(targets, torch.Tensor) or prediction.ndim != 3 or prediction.shape != targets.shape:
            raise ValueError("预测与 targets 必须均为形状一致的 [B,S,T]")
        if prediction.shape[1] != get_target_count(batch):
            raise ValueError("预测目标数与 target_count 不一致")
        if not torch.isfinite(prediction).all() or not torch.isfinite(targets).all():
            raise ValueError("预测或目标包含非有限数")
        lengths = batch["valid_lengths"]
        lengths = lengths.detach().cpu().tolist() if isinstance(lengths, torch.Tensor) else list(lengths)
        if len(lengths) != len(prediction) or not lengths:
            raise ValueError("有效长度数量与非空 batch 大小不一致")
        for index, length in enumerate(lengths):
            validate_audio_length(length, self.audio_configuration, valid=True, context=f"样本 {batch['sample_id'][index]} 的目标")
            if length > prediction.shape[-1]:
                raise ValueError("有效长度超过预测长度")
            for target, waveform in enumerate(targets[index, :, :length]):
                if not torch.any(waveform != 0):
                    raise ValueError(f"样本 {batch['sample_id'][index]} 目标 {target} 有效片段全静音")
        return targets, lengths

    def objective(self, prediction, batch):
        """先平均每条混合的目标损失，再返回逐混合损失与固定对应预测。"""
        targets, lengths = self._check_prediction(prediction, batch)
        losses = []
        for index, length in enumerate(lengths):
            per_target = []
            for target in range(targets.shape[1]):
                try:
                    value = self.loss_function(prediction[index:index + 1, target, :length], targets[index:index + 1, target, :length]).mean()
                except (RuntimeError, ValueError) as error:
                    raise ValueError(f"样本 {batch['sample_id'][index]} 目标 {target} 损失失败：{error}") from error
                if not torch.isfinite(value):
                    raise ValueError("目标损失包含非有限数")
                per_target.append(value)
            losses.append(torch.stack(per_target).mean())
        return torch.stack(losses), prediction
