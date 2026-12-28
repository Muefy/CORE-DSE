"""为 IPDNet2 的直达相位差和七阶球谐输出构造标签，逐帧计算排列不变损失。"""

from itertools import permutations

import torch
from torch import nn
from torch.nn import functional as F

from utils.evaluation.localization_metrics import LocalizationMetrics
from utils.inference.localization_decoder import DPIPDDecoder, SHDecoder, decoder_options, to_array_doa


def build_localization_loss(config):
    """按输出头选取监督方式，槽数与搜索范围始终取自实验配置。"""
    network = config["network_config"]
    loss = DPIPDLoss if network["head"] == "dpipd" else SHLoss
    return loss(max_sources=network["max_sources"], **decoder_options(config))


class _LocalizationLoss(nn.Module):
    """通过枚举槽位排列计算均方误差，支持逐样本损失和已知目标的诊断。"""

    tolerances = (1, 2, 3, 4, 5)

    def __init__(self, max_sources, decoder):
        """注册排列索引，并与验证解码共用一份模板。"""
        super().__init__()
        if not 1 <= max_sources <= 5:
            raise ValueError("当前全排列匹配支持 1 至 5 个槽位")
        self.decoder = decoder
        self.register_buffer("permutations", torch.tensor(list(permutations(range(max_sources)))))
        self.register_buffer("tracks", torch.arange(max_sources))
        self._legacy_metrics = LocalizationMetrics(self.tolerances)
        self.stat_size = self._legacy_metrics.stat_size

    def match(self, prediction, target, valid_frames=None, reduction="mean"):
        """逐帧寻找最优排列，只将指派过程从梯度图中分离。"""
        estimate = prediction.float().flatten(3)
        target = target.flatten(2)
        batch, frames, tracks, features = estimate.shape
        if tracks != len(self.tracks) or target.shape != (batch, tracks, features):
            raise ValueError("预测与目标的槽位数或特征维数不一致")
        with torch.no_grad():
            dots = torch.bmm(estimate.detach().reshape(batch, frames * tracks, features),
                             target.transpose(1, 2)).view(batch, frames, tracks, tracks)
            best = dots[..., self.tracks, self.permutations].sum(-1).argmax(-1)
            assignment = self.permutations[best]
            aligned = target[:, None].expand(-1, frames, -1, -1).gather(
                2, assignment[..., None].expand(-1, -1, -1, features)
            )
        error = F.mse_loss(estimate, aligned, reduction="none").mean((-1, -2))
        if valid_frames is None:
            loss = error.mean(1)
        else:
            mask = torch.arange(frames, device=estimate.device) < valid_frames[:, None]
            loss = error.masked_fill(~mask, 0).sum(1) / mask.sum(1)
        loss = self.decoder.scale * loss
        if reduction == "none":
            return loss, assignment
        if reduction != "mean":
            raise ValueError("定位损失仅支持 mean 或 none")
        return loss.mean(), assignment

    def forward(self, prediction, reference, count, valid_frames=None, reduction="mean"):
        """根据实际人数填充空槽，按有效帧计算每条混音的损失。"""
        target = self.targets(reference, count)
        return self.match(prediction, target, valid_frames, reduction)[0]

    def oracle_track(self, prediction, reference, count, target_index):
        """利用真值选出指定说话人的轨迹，限训练或已知身份的诊断。"""
        loss, order = self.match(prediction, self.targets(reference, count))
        if ((target_index < 0) | (target_index >= count)).any():
            raise ValueError("目标索引超出有效声源范围")
        slots = (order == target_index[:, None, None]).int().argmax(-1)
        q = prediction.float().flatten(3)
        return loss, q.gather(2, slots[..., None, None].expand(-1, -1, 1, q.size(-1))).squeeze(2)

    def decode(self, prediction):
        """兼容仅需方向角与存在掩码的旧调用。"""
        return self.decoder(prediction)[:2]

    def doa_totals(self, prediction, doa, count):
        """兼容已有定位验证入口，将匹配统计交给独立评价组件。"""
        return self._legacy_metrics.totals(*self.decode(prediction), doa, count)

    def doa_report(self, totals):
        """将统一的定位统计转换为旧版 1 至 5 度嵌套报告。"""
        scores = self._legacy_metrics.report(totals)
        report = {key: scores[key] for key in ("source_frames", "predicted_frames", "mdr", "far")}
        for name in ("precision", "recall", "f1"):
            report[f"{name}_at_deg"] = {str(a): scores[f"{name}_{a}deg"] for a in self.tolerances}
        for name in ("mae", "azimuth_mae", "elevation_mae"):
            report[f"{name}_deg"] = scores[f"{name}_matched_5deg"]
        return report


class DPIPDLoss(_LocalizationLoss):
    """由相对阵心的声源和阵元位置（米）生成直达相位差，空槽取网格均值。"""

    reference_key = "xyz"

    def __init__(self, mic_xyz, n_fft=512, sample_rate=16000, max_sources=4, sound_speed=343.0,
                 elevation_range_deg=(0.0, 60.0), presence_mse=0.4):
        """由阵列、声速和频率参数构造相位参考。"""
        decoder = DPIPDDecoder(mic_xyz, n_fft, sample_rate, sound_speed, elevation_range_deg, presence_mse)
        super().__init__(max_sources, decoder)

    @property
    def empty(self):
        """返回未占用槽位的平均相位标签。"""
        return self.decoder.empty

    def targets(self, xyz, count):
        """按近场路程差构造 X0 乘以 Xm 共轭的相位标签。"""
        distance = (xyz.float().unsqueeze(-2) - self.decoder.mic_xyz).norm(dim=-1)
        path_difference = distance[..., 1:] - distance[..., :1]
        phase = path_difference[..., None] * self.decoder.phase_scale
        q = torch.stack((phase.cos(), phase.sin()), dim=-1)
        occupied = self.tracks < count[:, None]
        return torch.where(occupied[..., None, None, None], q, self.empty)

    def soft_query(self, selected, temperature=0.004):
        """保留用于 Joint_Task 诊断的可微方向查询。"""
        return self.decoder.soft_query(selected, temperature)


class SHLoss(_LocalizationLoss):
    """使用项目中的七阶球谐编码复现 Joint_Task_v2 的定位损失。"""

    reference_key = "doa"

    def __init__(self, max_sources=4, elevation_range_deg=(0., 60.), presence_mse=0.4):
        """为两种球谐预测头建立同一组方向模板。"""
        super().__init__(max_sources, SHDecoder(elevation_range_deg, presence_mse))

    def targets(self, doa, count):
        """生成球谐监督，未占用的轨迹全部置零。"""
        active = self.tracks < count[:, None]
        return self.decoder.encode(doa).masked_fill(~active[..., None], 0.)
