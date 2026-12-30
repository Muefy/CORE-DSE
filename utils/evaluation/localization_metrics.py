"""多声源定位的逐帧一对一匹配、跨卡计数与离线误差分布。"""

from functools import lru_cache
from itertools import permutations

import torch


@lru_cache(maxsize=10)
def _assignments(slots, device):
    """缓存最多五槽的全排列及对应行号，用于小规模精确指派。"""
    if not 1 <= slots <= 5:
        raise ValueError("定位匹配支持 1 至 5 个槽位")
    return torch.arange(slots, device=device), torch.tensor(list(permutations(range(slots))), device=device)


def _angular_errors(located, doa):
    """用半正矢公式计算所有预测与真值之间的球面角误差，跨零点取最短方位角差。"""
    observed = located.double().unsqueeze(-2)
    truth = doa.double()[:, None, None]
    azimuth, elevation = (observed - truth).unbind(-1)
    azimuth = ((azimuth + 180) % 360 - 180).abs()
    elevation = elevation.abs()
    cosine = observed[..., 1].deg2rad().cos() * truth[..., 1].deg2rad().cos()
    half_chord_sq = (elevation.deg2rad() / 2).sin().square() + cosine * (azimuth.deg2rad() / 2).sin().square()
    spherical = 2 * half_chord_sq.clamp(0, 1).sqrt().asin().rad2deg()
    return spherical, azimuth, elevation


class LocalizationMetrics:
    """按登记人数和有效帧数统计命中率，离线复评时另存无门限匹配的角误差。"""

    def __init__(self, tolerances_deg=(1, 2, 3, 4, 5, 10, 15, 20)):
        """固定 5° 为选优和条件误差的容差，其他容差独立匹配。"""
        self.tolerances = tuple(tolerances_deg)
        if (5 not in self.tolerances or tuple(sorted(set(self.tolerances))) != self.tolerances
                or any(type(a) is not int or not 1 <= a <= 180 for a in self.tolerances)):
            raise ValueError("定位容差应为递增的 1 至 180 度整数，且包含 5 度")
        self.stat_size = 15 + len(self.tolerances)
        self._totals = torch.zeros(self.stat_size, dtype=torch.float64)
        self._errors = []

    @torch.no_grad()
    def _match(self, located, detected, doa, count, valid_frames):
        """对每条样本分别求各容差最大命中数、5° 内误差及不限角度的最优匹配。"""
        batch, frames, slots = detected.shape
        tracks, orders = _assignments(slots, detected.device)
        if located.shape != (batch, frames, slots, 2) or doa.shape != (batch, slots, 2):
            raise ValueError("定位角和真值应为 [B,T,S,2] 与补齐到同一槽数的 [B,S,2]")
        valid = torch.arange(frames, device=detected.device)[None, :]
        if valid_frames is None:
            valid_frames = torch.full_like(count, frames)
        valid = valid < valid_frames[:, None]
        active = detected & valid[..., None]
        occupied = tracks < count[:, None]
        eligible = active[..., None] & occupied[:, None, None, :]
        angular, azimuth, elevation = _angular_errors(located, doa)
        perm_error = angular[..., tracks, orders]
        perm_eligible = eligible[..., tracks, orders]
        hits = []
        for angle in self.tolerances:
            # 给恰好位于角度边界的浮点运算留出舍入余量。
            success = perm_eligible & (perm_error <= angle + 1.e-9)
            hits.append(success.sum(-1).amax(-1).sum(1))

        def match_at(threshold):
            """先最大化配对数，再最小化这些配对的总误差。"""
            allowed = perm_eligible & (perm_error <= threshold + 1.e-9)
            cost = torch.where(allowed, perm_error, 180. * slots + 1).sum(-1)
            best = orders[cost.argmin(-1)][..., None]
            error = angular.gather(-1, best).squeeze(-1)
            matched = eligible.gather(-1, best).squeeze(-1) & (error <= threshold + 1.e-9)
            return best, error, matched

        def axis_sums(best, matched):
            """沿用球面角的最优配对，分别累加方位和俯仰误差。"""
            az = azimuth.gather(-1, best).squeeze(-1)
            el = elevation.gather(-1, best).squeeze(-1)
            return (az * matched).sum((1, 2)), (el * matched).sum((1, 2))

        best_5, error_5, matched_5 = match_at(5)
        best, error, matched = match_at(180)
        predicted = active.sum(-1)
        truth = valid * count[:, None]
        # 无效帧的预测数和真值均为零，只从有效帧数中扣除低估与高估帧。
        count_error = predicted - truth
        rows = torch.stack((
            valid.sum(1), truth.sum(1), predicted.sum(1), matched.sum((1, 2)),
            (error_5 * matched_5).sum((1, 2)), *axis_sums(best_5, matched_5),
            (error * matched).sum((1, 2)), *axis_sums(best, matched),
            count_error.abs().sum(1), (count_error < 0).sum(1), (count_error > 0).sum(1),
            ((error > 10 + 1.e-9) & matched).sum((1, 2)), ((error > 30 + 1.e-9) & matched).sum((1, 2)), *hits,
        ), dim=-1)
        return rows, error, matched

    def totals(self, located, detected, doa, count, valid_frames=None, reduction="sum"):
        """返回可直接求和的双精度统计量，按样本保留时可进一步按人数分组。"""
        rows, _, _ = self._match(located, detected, doa, count, valid_frames)
        if reduction == "none":
            return rows
        if reduction != "sum":
            raise ValueError("定位统计仅支持 sum 或 none")
        return rows.sum(0)

    def report(self, totals):
        """按总计数计算各指标，漏检率和误检率均沿用真实声源帧数作分母。"""
        values = totals.tolist() if torch.is_tensor(totals) else totals
        if len(values) != self.stat_size:
            raise ValueError("定位统计长度与当前容差设置不一致")
        (frames, truth, detected, pairs, mae5, az5, el5, mae, az, el,
         count_ae, under, over, over10, over30, *hits) = values
        correct = frames - under - over
        hit5 = hits[self.tolerances.index(5)]
        scores = {
            "valid_frames": int(frames), "source_frames": int(truth), "predicted_frames": int(detected),
            "matched_pairs": int(pairs),
            "mdr": (truth - hit5) / truth if truth else None,
            "far": (detected - hit5) / truth if truth else None,
            "mae_matched_5deg": mae5 / hit5 if hit5 else None,
            "azimuth_mae_matched_5deg": az5 / hit5 if hit5 else None,
            "elevation_mae_matched_5deg": el5 / hit5 if hit5 else None,
            "mae_unthresholded_deg": mae / pairs if pairs else None,
            "count_mae": count_ae / frames if frames else None,
            "error_gt_10deg": over10 / pairs if pairs else None,
            "error_gt_30deg": over30 / pairs if pairs else None,
            "azimuth_mae_unthresholded_deg": az / pairs if pairs else None,
            "elevation_mae_unthresholded_deg": el / pairs if pairs else None,
            "avg_true_count": truth / frames if frames else None,
            "avg_predicted_count": detected / frames if frames else None,
            "count_correct_frames": int(correct),
            "count_underestimated_frames": int(under),
            "count_overestimated_frames": int(over),
            "count_accuracy": correct / frames if frames else None,
            "count_underestimation_rate": under / frames if frames else None,
            "count_overestimation_rate": over / frames if frames else None,
        }
        for angle, hit in zip(self.tolerances, hits):
            scores[f"precision_{angle}deg"] = hit / detected if detected else None
            scores[f"recall_{angle}deg"] = hit / truth if truth else None
            scores[f"f1_{angle}deg"] = 2 * hit / (truth + detected) if truth + detected else None
        return scores

    def _summary(self, totals, errors):
        """在可匹配方向的全部角误差上计算分位数，不对单条分位数求平均。"""
        scores = self.report(totals)
        fractions = torch.tensor([.5, .9, .95], dtype=torch.float64)
        quantiles = [None] * 3
        if errors:
            quantiles = torch.quantile(torch.as_tensor(errors, dtype=torch.float64), fractions).tolist()
        scores.update(zip(("median_deg", "p90_deg", "p95_deg"), quantiles))
        return scores

    def update(self, located, detected, doa, count, valid_frames=None):
        """累计当前样本并返回可独立保存、跨进程汇总或按场景分组的评分记录。"""
        # 长录音只在当前分块展开五槽全排列，跨块保留统计量和已配对角误差。
        totals = torch.zeros(self.stat_size, device=located.device, dtype=torch.float64)
        errors = []
        for start in range(0, located.size(1), 512):
            part = slice(start, start + 512)
            lengths = None if valid_frames is None else valid_frames - start
            rows, error, matched = self._match(located[:, part], detected[:, part], doa, count, lengths)
            totals += rows.sum(0)
            errors.extend(error[matched].tolist())
        totals = totals.tolist()
        row = dict(totals=totals, errors_deg=errors, **self._summary(totals, errors))
        self.merge(row)
        return row

    def merge(self, row):
        """合并同一组容差下的原始统计与无门限角误差，保留不同场景的帧数权重。"""
        self._totals += torch.as_tensor(row["totals"], dtype=torch.float64)
        self._errors.extend(row["errors_deg"])

    def compute(self):
        """汇总已累积的样本，输出整体指标。"""
        return self._summary(self._totals, self._errors)
