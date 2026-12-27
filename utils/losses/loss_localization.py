"""定位的帧级排列匹配、方向解码和命中统计，兼容 Joint_Task 的两类监督。"""

import math
from itertools import permutations

import torch
from torch import nn
from torch.nn import functional as F

from models.dse.SpatialNet_CORE_Lw import SphericalHarmonicEncoder


def to_array_doa(doa):
    """把定位坐标（+X 起，朝 +Y）转换为 SimMC 查询（+Y 起，朝 +X），单位为度。"""
    az, el = doa.unbind(-1)
    return torch.stack(((90.0 - az) % 360.0, el.abs()), -1)


class _LocalizationLoss(nn.Module):
    """两类定位目标共用的搜索网格、排列不变训练和球面角误差统计。"""

    tolerances = (1, 2, 3, 4, 5)
    stat_size = 5 + len(tolerances)
    scale = 1.0

    def __init__(self, max_sources, elevation_range_deg, presence_mse):
        super().__init__()
        if not 1 <= max_sources <= 5:
            raise ValueError("当前全排列匹配支持 1 至 5 个槽位")
        low, high = elevation_range_deg
        if high > 90 or low < 0 or low >= high:
            raise ValueError("Expected an upper-hemisphere elevation range")
        azimuth = torch.arange(-180, 180, dtype=torch.float32)
        elevation = torch.linspace(low, high, math.ceil(high - low) + 1)
        angles = torch.cartesian_prod(elevation, azimuth)[:, [1, 0]]
        if high == 90:
            # 天顶的不同方位角代表同一方向。
            angles = angles[:-(len(azimuth) - 1)]
        self.register_buffer("angles", angles)
        self.register_buffer("permutations", torch.tensor(list(permutations(range(max_sources)))))
        self.register_buffer("tracks", torch.arange(max_sources))
        self.presence_mse = presence_mse

    @staticmethod
    def directions(doa):
        """将定位坐标的方位角、俯仰角转换为单位向量。"""
        azimuth, elevation = doa.float().deg2rad().unbind(-1)
        horizontal = elevation.cos()
        return torch.stack((horizontal * azimuth.cos(), horizontal * azimuth.sin(), elevation.sin()), -1)

    def match(self, prediction, target):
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
        return self.scale * F.mse_loss(estimate, aligned), assignment

    def forward(self, prediction, reference, count):
        """按说话人数填充空槽，计算所有帧的最小排列均方误差。"""
        return self.match(prediction, self.targets(reference, count))[0]

    def oracle_track(self, prediction, reference, count, target_index):
        """利用真值选出指定说话人的轨迹，限训练或已知身份的诊断。"""
        loss, order = self.match(prediction, self.targets(reference, count))
        if ((target_index < 0) | (target_index >= count)).any():
            raise ValueError("目标索引超出有效声源范围")
        slots = (order == target_index[:, None, None]).int().argmax(-1)
        q = prediction.float().flatten(3)
        return loss, q.gather(2, slots[..., None, None].expand(-1, -1, 1, q.size(-1))).squeeze(2)

    @torch.no_grad()
    def doa_totals(self, prediction, doa, count):
        """累计 1 至 5 度内的配对命中数以及 5 度内的角度误差。"""
        located, detected = self.decode(prediction)
        observed = self.directions(located)
        reference = self.directions(doa)
        chord = (observed[..., None, :] - reference[:, None, None, :, :]).norm(dim=-1)
        error = (2 * (chord / 2).clamp(max=1).asin()).rad2deg()
        occupied = self.tracks < count[:, None]
        eligible = detected[..., None] & occupied[:, None, None, :]
        perm_error = error[..., self.tracks, self.permutations]
        perm_eligible = eligible[..., self.tracks, self.permutations]
        hits = [
            (perm_eligible & (perm_error <= angle)).sum(-1).amax(-1).sum()
            for angle in self.tolerances
        ]

        valid = perm_eligible & (perm_error <= self.tolerances[-1])
        cost = torch.where(valid, perm_error, 1000.0).sum(-1)
        order = self.permutations[cost.argmin(-1)]
        matched = eligible.gather(-1, order[..., None]).squeeze(-1)
        matched_error = error.gather(-1, order[..., None]).squeeze(-1)
        matched = matched & (matched_error <= self.tolerances[-1])
        truth_doa = doa[:, None].expand(-1, prediction.size(1), -1, -1).gather(
            2, order[..., None].expand(-1, -1, -1, 2)
        )
        offset = located - truth_doa
        az_error = ((offset[..., 0] + 180) % 360 - 180).abs()
        el_error = offset[..., 1].abs()
        return torch.stack((
            occupied.sum() * prediction.size(1), detected.sum(), *hits,
            (matched_error * matched).sum(), (az_error * matched).sum(), (el_error * matched).sum(),
        )).double()

    def doa_report(self, totals):
        """从全量计数计算定位精度、召回率和误差。"""
        truth, detected, *rest = totals.tolist()
        *hits, spherical_sum, azimuth_sum, elevation_sum = rest
        hits_5 = hits[-1]
        return {
            "source_frames": int(truth),
            "predicted_frames": int(detected),
            "recall_at_deg": {str(a): h / truth for a, h in zip(self.tolerances, hits)},
            "precision_at_deg": {str(a): h / detected if detected else None
                                 for a, h in zip(self.tolerances, hits)},
            "f1_at_deg": {str(a): 2 * h / (truth + detected) for a, h in zip(self.tolerances, hits)},
            "mdr": (truth - hits_5) / truth,
            "far": (detected - hits_5) / truth,
            "mae_deg": spherical_sum / hits_5 if hits_5 else None,
            "azimuth_mae_deg": azimuth_sum / hits_5 if hits_5 else None,
            "elevation_mae_deg": elevation_sum / hits_5 if hits_5 else None,
        }


class DPIPDLoss(_LocalizationLoss):
    """由相对阵心的声源和阵元位置（米）生成直达相位差，空槽取网格均值。"""

    def __init__(self, mic_xyz, n_fft=512, sample_rate=16000, max_sources=4, sound_speed=343.0,
                 elevation_range_deg=(0.0, 60.0), presence_mse=0.4):
        super().__init__(max_sources, elevation_range_deg, presence_mse)
        mics = torch.as_tensor(mic_xyz, dtype=torch.float32)
        baselines = mics[1:] - mics[0]
        phase_scale = 2 * math.pi * torch.arange(1, n_fft // 2 + 1) * sample_rate / (n_fft * sound_speed)
        unit = self.directions(self.angles)
        paths = -(unit @ baselines.T)
        feature_size = baselines.size(0) * phase_scale.numel() * 2
        templates = torch.empty(len(self.angles), feature_size)
        for path_chunk, template_chunk in zip(paths.split(2048), templates.split(2048)):
            phase = path_chunk[..., None] * phase_scale
            output = template_chunk.view(*phase.shape, 2)
            torch.cos(phase, out=output[..., 0])
            torch.sin(phase, out=output[..., 1])

        self.register_buffer("mic_xyz", mics)
        self.register_buffer("phase_scale", phase_scale)
        self.register_buffer("empty", templates.mean(0).view(baselines.size(0), -1, 2))
        self.register_buffer("templates", templates)

    def targets(self, xyz, count):
        """按近场路程差构造 X0 乘以 Xm 共轭的相位标签。"""
        distance = (xyz.float().unsqueeze(-2) - self.mic_xyz).norm(dim=-1)
        path_difference = distance[..., 1:] - distance[..., :1]
        phase = path_difference[..., None] * self.phase_scale
        q = torch.stack((phase.cos(), phase.sin()), dim=-1)
        occupied = self.tracks < count[:, None]
        return torch.where(occupied[..., None, None, None], q, self.empty)

    @torch.no_grad()
    def decode(self, prediction):
        """分块搜索远场模板，返回定位坐标角度和存在掩码。"""
        estimate = prediction.float().flatten(3)
        best_score = estimate.new_full(estimate.shape[:-1], -torch.inf)
        best_index = torch.zeros_like(best_score, dtype=torch.long)
        for offset in range(0, self.templates.size(0), 4096):
            templates = self.templates[offset:offset + 4096]
            score, index = (estimate @ templates.T).max(-1)
            improve = score > best_score
            best_score = torch.maximum(best_score, score)
            best_index = torch.where(improve, index + offset, best_index)
        residual = estimate.square().mean(-1) + 0.5 - 2 * best_score / estimate.size(-1)
        empty_residual = (estimate - self.empty.flatten()).square().mean(-1)
        detected = (residual <= self.presence_mse) & (residual < empty_residual)
        return self.angles[best_index], detected

    def soft_query(self, selected, temperature=0.004):
        """把已选中的静态声源轨迹可微地转换为 Joint_Task 的有符号方位和折叠俯仰。"""
        if temperature <= 0:
            raise ValueError("温度须为正")
        mean = selected.float().mean(1)
        logits = 2 * (mean @ self.templates.T) / mean.size(-1)
        x, y, z = ((logits / temperature).softmax(-1) @ self.directions(self.angles)).unbind(-1)
        az = torch.atan2(x, y + 1e-8)
        el = torch.atan2(z, torch.sqrt(x.square() + y.square() + 1e-12))
        return torch.stack((az, el), -1).rad2deg()


class SHLoss(_LocalizationLoss):
    """使用项目中的七阶球谐编码复现 Joint_Task_v2 的定位损失。"""

    scale = 4 * math.pi

    def __init__(self, max_sources=4, elevation_range_deg=(0., 60.), presence_mse=0.4):
        super().__init__(max_sources, elevation_range_deg, presence_mse)
        self.encoder = SphericalHarmonicEncoder(7)
        self.register_buffer("templates", self.encode(self.angles))

    def encode(self, doa):
        """将定位坐标变换到提取坐标并编码成 128 维实部、虚部。"""
        return self.encoder(to_array_doa(doa).reshape(-1, 2)).reshape(*doa.shape[:-1], 128)

    def targets(self, doa, count):
        """生成球谐监督，未占用的轨迹全部置零。"""
        active = self.tracks < count[:, None]
        return self.encode(doa).masked_fill(~active[..., None], 0.)

    @torch.no_grad()
    def decode(self, prediction):
        """搜索归一化球谐模板，返回角度及存在掩码。"""
        q = prediction.float()
        flat = q.flatten(0, -2)
        # 每个模板的模平方均为 64 / (4π)。
        scores, ids = zip(*[(chunk @ self.templates.T).max(-1) for chunk in flat.split(512)])
        best_score = torch.cat(scores).view(q.shape[:-1])
        best_index = torch.cat(ids).view(q.shape[:-1])
        empty = self.scale * q.square().mean(-1)
        residual = empty + 0.5 - (2 * self.scale / q.size(-1)) * best_score
        detected = (residual <= self.presence_mse) & (residual < empty)
        return self.angles[best_index], detected
