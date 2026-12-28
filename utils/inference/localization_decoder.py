"""将 DP-IPD 与七阶球谐预测解码成方向和存在判决，供验证、独立推理和复评使用。"""

import math

import torch
from torch import nn

from models.dse.SpatialNet_CORE_Lw import SphericalHarmonicEncoder


def to_array_doa(doa):
    """把定位坐标（+X 起，朝 +Y）转换为 SimMC 查询（+Y 起，朝 +X），单位为度。"""
    az, el = doa.unbind(-1)
    return torch.stack(((90.0 - az) % 360.0, el.abs()), -1)


def directions(doa):
    """将定位坐标的方位角、俯仰角转换为单位向量。"""
    azimuth, elevation = doa.float().deg2rad().unbind(-1)
    horizontal = elevation.cos()
    return torch.stack((horizontal * azimuth.cos(), horizontal * azimuth.sin(), elevation.sin()), -1)


def decoder_options(config):
    """根据冻结的输出头、阵列和搜索参数生成训练与推理共用的解码设置。"""
    network = config["network_config"]
    options = dict(config["decoder"])
    if network["head"] == "dpipd":
        options.update(
            mic_xyz=config["array_geometry"], n_fft=network["n_fft"],
            sample_rate=network["sample_rate"], sound_speed=config["loss"]["sound_speed"],
        )
    elif network["head"] not in ("sh_bottleneck", "sh_direct"):
        raise ValueError(f"不支持的定位输出头：{network['head']}")
    return options


def build_localization_decoder(config):
    """只构造方向模板，不需要真实声源位置或人数。"""
    options = decoder_options(config)
    decoder = DPIPDDecoder if config["network_config"]["head"] == "dpipd" else SHDecoder
    return decoder(**options)


class _LocalizationDecoder(nn.Module):
    """在上半球网格上寻找与每帧各槽位最接近的模板。"""

    scale = 1.0

    def __init__(self, elevation_range_deg, presence_mse):
        """按一度步长生成方向网格，天顶只保留一个方位。"""
        super().__init__()
        low, high = elevation_range_deg
        if not 0 <= low < high <= 90:
            raise ValueError("上半球俯仰范围须满足 0 ≤ 下限 < 上限 ≤ 90")
        if not math.isfinite(presence_mse) or presence_mse < 0:
            raise ValueError("声源存在判定阈值须为非负有限数值")
        azimuth = torch.arange(-180, 180, dtype=torch.float32)
        elevation = torch.linspace(low, high, math.ceil(high - low) + 1)
        angles = torch.cartesian_prod(elevation, azimuth)[:, [1, 0]]
        if high == 90:
            angles = angles[:-(len(azimuth) - 1)]
        self.register_buffer("angles", angles)
        self.elevation_range_deg = (low, high)
        self.presence_mse = presence_mse

    @torch.no_grad()
    def forward(self, prediction):
        """返回 [B,T,S,2] 定位角、存在掩码及最佳方向与空槽的两个均方残差。"""
        estimate = prediction.float().flatten(3)
        if estimate.size(-1) != self.templates.size(-1):
            raise ValueError("定位输出特征与解码模板维数不一致")
        # 分块搜索，避免整段实录一次性展开为所有候选方向的分数矩阵。
        scores, indices = [], []
        for chunk in estimate.flatten(0, 2).split(256):
            score, index = (chunk @ self.templates.T).max(-1)
            scores.append(score)
            indices.append(index)
        best_score = torch.cat(scores).view(estimate.shape[:-1])
        best_index = torch.cat(indices).view(estimate.shape[:-1])

        # 两类模板按各自损失系数缩放后，每个特征的平均平方均为 0.5。
        residual = self.scale * (estimate.square().mean(-1) - 2 * best_score / estimate.size(-1)) + 0.5
        residual.clamp_min_(0.)  # 有限精度的内积可使完全重合的模板残差略小于零。
        empty_residual = self.scale * (estimate - self.empty.flatten()).square().mean(-1)
        detected = (residual <= self.presence_mse) & (residual < empty_residual)
        return self.angles[best_index], detected, residual, empty_residual


class DPIPDDecoder(_LocalizationDecoder):
    """根据麦克风相对位置和声速构造远场相位模板。"""

    def __init__(self, mic_xyz, n_fft, sample_rate, sound_speed, elevation_range_deg, presence_mse):
        """沿用第 0 通道作参考，频率范围从第 1 个正频点到奈奎斯特频率。"""
        super().__init__(elevation_range_deg, presence_mse)
        mics = torch.as_tensor(mic_xyz, dtype=torch.float32)
        baselines = mics[1:] - mics[0]
        phase_scale = 2 * math.pi * torch.arange(1, n_fft // 2 + 1) * sample_rate / (n_fft * sound_speed)
        paths = -(directions(self.angles) @ baselines.T)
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

    def soft_query(self, selected, temperature=0.004):
        """把已选中的静态声源轨迹可微地转换为 Joint_Task 的有符号方位和折叠俯仰。"""
        if temperature <= 0:
            raise ValueError("温度须为正")
        mean = selected.float().mean(1)
        logits = 2 * (mean @ self.templates.T) / mean.size(-1)
        x, y, z = ((logits / temperature).softmax(-1) @ directions(self.angles)).unbind(-1)
        az = torch.atan2(x, y + 1e-8)
        el = torch.atan2(z, torch.sqrt(x.square() + y.square() + 1e-12))
        return torch.stack((az, el), -1).rad2deg()


class SHDecoder(_LocalizationDecoder):
    """两种七阶球谐输出头共用的方向模板和空槽。"""

    scale = 4 * math.pi

    def __init__(self, elevation_range_deg, presence_mse):
        """构造实部与虚部拼接的 128 维球谐模板。"""
        super().__init__(elevation_range_deg, presence_mse)
        self.encoder = SphericalHarmonicEncoder(7)
        self.register_buffer("templates", self.encode(self.angles))
        self.register_buffer("empty", torch.zeros(self.encoder.output_dim))

    def encode(self, doa):
        """将定位坐标变换到提取坐标后编码，保持任意数量的前导维。"""
        return self.encoder(to_array_doa(doa).reshape(-1, 2)).reshape(*doa.shape[:-1], self.encoder.output_dim)
