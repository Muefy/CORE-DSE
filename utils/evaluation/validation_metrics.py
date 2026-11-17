"""提供验证与离线评估共用的 SI-SDR 源配对，并计算逐 mixture 指标及失败记录。"""

import hashlib
import itertools

import numpy as np
import torch

from utils.losses.loss_si_sdr import si_sdr_score


def match_predictions(prediction, targets):
    """按去均值 SI-SDR 最大总分匹配1至5路源，仅确定一次评估排列。"""
    from torchmetrics.functional.audio.sdr import scale_invariant_signal_distortion_ratio

    waveforms = []
    for value, label in ((prediction, "prediction[S,T]"), (targets, "targets[S,T]")):
        value = np.asarray(value, dtype=np.float32)
        if value.ndim != 2 or min(value.shape) < 1 or not np.isfinite(value).all():
            raise ValueError(f"{label} 必须为非空、有限的二维波形")
        waveforms.append(np.ascontiguousarray(value))
    prediction, targets = waveforms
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


class SpeechMetrics:
    """按固定或 SI-SDR 配对计算全部指标，并按源平均为mixture级记录。"""

    def __init__(self, sample_rate=16000, zero_mean=True):
        """配置采样率与 SI-SDR 去均值选项，并初始化参考资格缓存。"""
        if int(sample_rate) not in {8000, 16000}:
            raise ValueError("PESQ 只支持 8000 或 16000 Hz；框架不隐式重采样")
        try:
            from pesq import BufferTooShortError, NoUtterancesError, pesq
        except ImportError as error:
            raise ImportError("验证 PESQ 需要安装 requirements.txt 中的 pesq") from error
        self.sample_rate = int(sample_rate)
        self.zero_mean = bool(zero_mean)
        self.mode = "wb" if self.sample_rate == 16000 else "nb"
        self._pesq = pesq
        self._reference_errors = (BufferTooShortError, NoUtterancesError)
        self._reference_cache = {}

    def _reference_status(self, reference):
        """仅根据参考本身预检 PESQ，并缓存内容校验值对应的资格和原因。"""
        reference = np.asarray(reference, dtype=np.float32)
        digest = hashlib.sha256(reference.tobytes()).hexdigest()
        key = (self.sample_rate, reference.size, digest)
        if key not in self._reference_cache:
            if not np.isfinite(reference).all() or not np.any(reference != 0):
                status = (False, "参考包含非有限值或为全静音")
            else:
                try:
                    result = float(self._pesq(self.sample_rate, reference, reference, self.mode))
                    if not np.isfinite(result):
                        raise RuntimeError("参考自比较 PESQ 非有限")
                    status = (True, None)
                except self._reference_errors as error:
                    status = (False, f"{type(error).__name__}: {error}")
                except Exception as error:
                    raise RuntimeError(f"PESQ 参考资格预检执行失败：{error}") from error
            self._reference_cache[key] = status
        return self._reference_cache[key]

    def reference_eligible(self, targets, length):
        """返回单条mixture的全部有效参考能否参与 PESQ 榜单。"""
        if isinstance(targets, torch.Tensor):
            targets = targets.detach().cpu().numpy()
        targets = np.asarray(targets)
        if targets.ndim != 2 or not 0 < int(length) <= targets.shape[-1]:
            raise ValueError("参考资格预检需要 [S,T] 波形及合法有效长度")
        return all(self._reference_status(waveform[:int(length)])[0] for waveform in targets)

    def evaluate(self, prediction, batch, *, match_sources=False):
        """按有效长度逐目标计算指标，盲分离可统一按 SI-SDR 配对全部指标。"""
        reference = batch["targets"]
        if prediction.shape != reference.shape or prediction.ndim != 3:
            raise ValueError("指标预测与参考必须均为形状一致的 [B,S,T] 波形")
        if int(batch["sample_rate"]) != self.sample_rate:
            raise ValueError("指标配置采样率与当前batch不一致")
        prediction = prediction.detach().cpu()
        reference = reference.detach().cpu()
        lengths = batch["valid_lengths"]
        lengths = lengths.detach().cpu().tolist() if isinstance(lengths, torch.Tensor) else list(lengths)
        if len(lengths) != prediction.shape[0]:
            raise ValueError("指标有效长度数量与batch大小不符")
        results = []
        for index, length in enumerate(lengths):
            if int(length) != length or not 0 < int(length) <= prediction.shape[-1]:
                raise ValueError(f"指标有效长度非法：{batch['sample_id'][index]}，{length}")
            length = int(length)
            expected = reference[index, :, :length]
            estimated = prediction[index, :, :length]
            if match_sources:
                try:
                    matched, _ = match_predictions(estimated.numpy(), expected.numpy())
                except (RuntimeError, ValueError) as error:
                    raise ValueError(f"SI-SDR 配对失败：{batch['sample_id'][index]}：{error}") from error
                estimated = torch.from_numpy(matched)
            statuses = [self._reference_status(waveform.numpy()) for waveform in expected]
            eligible = all(status[0] for status in statuses)
            target_count = reference.shape[1]
            record = {
                "sample_id": str(batch["sample_id"][index]), "target_count": target_count,
                "pesq": None, "si_sdr": None, "pesq_eligible": eligible,
                "pesq_failure": None, "si_sdr_failure": None,
            }
            scene_counts = batch.get("num_speakers")
            scene_count = scene_counts[index] if scene_counts is not None else None
            record["num_speakers"] = int(scene_count) if scene_count is not None else None
            if not eligible:
                record["pesq_failure"] = "; ".join(
                    f"参考目标 {target} 无资格：{status[1]}"
                    for target, status in enumerate(statuses) if not status[0]
                )
            else:
                target_scores = []
                for target in range(target_count):
                    try:
                        value = float(self._pesq(
                            self.sample_rate, expected[target].numpy(),
                            estimated[target].numpy(), self.mode,
                        ))
                        if not np.isfinite(value):
                            raise ValueError("PESQ 返回非有限值")
                        target_scores.append(value)
                    except Exception as error:
                        record["pesq_failure"] = f"预测目标 {target}：{type(error).__name__}: {error}"
                        break
                if len(target_scores) == target_count:
                    record["pesq"] = float(np.mean(target_scores))
            try:
                scores = si_sdr_score(estimated, expected, zero_mean=self.zero_mean)
                if not torch.isfinite(scores).all():
                    raise ValueError("SI-SDR 返回非有限值")
                record["si_sdr"] = float(scores.mean())
            except (RuntimeError, ValueError) as error:
                record["si_sdr_failure"] = f"{type(error).__name__}: {error}"
            results.append(record)
        return results
