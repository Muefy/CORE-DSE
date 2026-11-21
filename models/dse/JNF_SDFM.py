"""用 Array A 六麦二维 SDFM 前端和标准 FT-JNF 提取目标语音，并统计分模块复杂度。"""

import sys
from pathlib import Path

import torch
from torch import nn

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data.scene.array_presets import ARRAY_GEOMETRIES_MM
from models.dse.JNF_CORE import CORE, FTJNF
from models.dse.SpatialNet_SDFM import _SDFMFrontEnd, SpatialNetSDFMComplexityProfiler
from models.input_scaling import normalize_spatialnet_spectrum


class JNFSDFM(nn.Module):
    """使用 Array A 二维方向匹配前端与标准 FT-JNF 执行单目标提取。

    输入:
        noisy_td: [B,6,samples] 六麦混合波形，通道顺序采用 Array A 预设。
        target_dirs: [B] 方位角，或俯仰严格为零的 [B,2] 方向，单位为度。
            方位零度指向正 Y 轴，朝正 X 轴增加。

    输出:
        [B,samples] Mic0 原始幅度尺度下的目标波形。
    """

    def __init__(
        self,
        stft_length: int = 512,
        stft_shift: int = 256,
        n_channels: int = 6,
        *,
        sample_rate: int = 16000,
        ftjnf_n_lstm_hidden1: int = 256,
        ftjnf_n_lstm_hidden2: int = 128,
        ftjnf_dropout: float = 0.0,
    ):
        """初始化固定的 Array A 二维 SDFM 与原版 FT-JNF 主干。

        参数:
            stft_length: STFT 窗长及 FFT 点数。
            stft_shift: STFT 帧移，单位为采样点。
            n_channels: 麦克风通道数，Array A 固定为 6。
            sample_rate: 音频采样率，单位为 Hz。
            ftjnf_n_lstm_hidden1: 频率轴双向 LSTM 的单向隐藏维度。
            ftjnf_n_lstm_hidden2: 时间轴双向 LSTM 的单向隐藏维度。
            ftjnf_dropout: 两层 LSTM 输出后的丢弃概率。
        """
        super().__init__()
        if type(n_channels) is not int or n_channels != 6:
            raise ValueError("JNFSDFM 固定使用 Array A 六麦阵列")
        if type(stft_length) is not int or stft_length < 2:
            raise ValueError("stft_length 必须是不小于 2 的整数")
        if type(stft_shift) is not int or not 0 < stft_shift < stft_length:
            raise ValueError("stft_shift 必须是小于 stft_length 的正整数")
        if type(sample_rate) is not int or sample_rate <= 0:
            raise ValueError("sample_rate 必须是正整数")
        self.stft_length = stft_length
        self.stft_shift = stft_shift
        self.n_channels = n_channels
        self.sample_rate = sample_rate
        self.cirm_K = 10.0
        self.cirm_C = 0.1
        self.ce_output_dim = 128
        self.ftjnf_n_lstm_hidden1 = ftjnf_n_lstm_hidden1
        self.ftjnf_n_lstm_hidden2 = ftjnf_n_lstm_hidden2
        self.ftjnf_dropout = ftjnf_dropout
        self.register_buffer("window", torch.hann_window(stft_length).sqrt())
        positions = torch.tensor(ARRAY_GEOMETRIES_MM["A"], dtype=torch.float32) / 1000.0
        self.front_end = _SDFMFrontEnd(
            stft_length, sample_rate, positions, elevation_offsets_deg=(0.0,), direction_dim=2,
        )
        self.ft_jnf = FTJNF(
            input_dim=self.ce_output_dim,
            n_lstm_hidden1=ftjnf_n_lstm_hidden1,
            n_lstm_hidden2=ftjnf_n_lstm_hidden2,
            dropout=ftjnf_dropout,
        )

    # 变换及掩码解码直接复用标准 JNF CORE 的实现。
    _get_stft = CORE._get_stft
    _get_istft = CORE._get_istft
    _get_complex_masks_from_stacked = CORE._get_complex_masks_from_stacked

    @staticmethod
    def _planar_directions(target_dirs: torch.Tensor, batch_size: int, device: torch.device) -> torch.Tensor:
        """将一维方位查询转为俯仰固定为零的 [B,2] 方向。"""
        if not isinstance(target_dirs, torch.Tensor):
            raise TypeError("target_dirs 必须为 torch.Tensor")
        if target_dirs.shape == (batch_size,):
            target_dirs = torch.stack((target_dirs, torch.zeros_like(target_dirs)), dim=-1)
        elif target_dirs.shape != (batch_size, 2):
            raise ValueError("target_dirs 必须为 [B] 方位角或 [B,2] 平面方向")
        directions = target_dirs.to(device=device, dtype=torch.float32)
        if not torch.isfinite(directions).all() or torch.any(directions[:, 1] != 0):
            raise ValueError("二维方向必须为有限角度，俯仰角固定为 0 度")
        return directions

    def forward(self, noisy_td: torch.Tensor, target_dirs: torch.Tensor) -> torch.Tensor:
        """提取二维 SDFM 特征，估计 CRM 并在原始 Mic0 复谱上重建目标。"""
        if noisy_td.ndim != 3 or not torch.is_floating_point(noisy_td):
            raise ValueError("noisy_td 必须为 [B,6,samples] 的浮点波形")
        batch, _, samples = noisy_td.shape
        if batch < 1 or samples <= self.stft_length // 2:
            raise ValueError("批量不能为空，波形长度必须大于 STFT 窗长的一半")
        directions = self._planar_directions(target_dirs, batch, noisy_td.device)
        with torch.autocast(device_type=noisy_td.device.type, enabled=False):
            raw_stft = self._get_stft(noisy_td.float())
            normalized_stft, _ = normalize_spatialnet_spectrum(raw_stft)
            features = self.front_end(normalized_stft, raw_stft, directions)
        compressed_mask = self.ft_jnf(features)
        speech_mask = self._get_complex_masks_from_stacked(compressed_mask.float())
        estimated_stft = raw_stft[:, 0] * speech_mask
        return self._get_istft(estimated_stft, samples)


class JNFSDFMComplexityProfiler(SpatialNetSDFMComplexityProfiler):
    """统计二维 SDFM 和 FT-JNF，沿用 SDFM 前端的折叠投影及网络层计数。

    参数:
        model: 待统计的 JNFSDFM 实例。
        n_samples: 输入采样点数，默认对应 16 kHz 下的一秒。
        batch_size: 输入批量，MACs 随批量线性缩放。

    统计边界:
        包含 SDFM 学习分支、折叠空间投影和 FT-JNF 主干；
        STFT/iSTFT、固定特征计算、掩码反解与复乘沿用项目的外部运算口径。
    """

    _model_type = JNFSDFM
    _backbone_name = "ft_jnf"


if __name__ == "__main__":
    args = {
        "seed": 16,  # 模型初始化与前向自检的随机种子。
        "n_samples": 16000,  # 复杂度统计的采样点数。
        "batch_size": 1,  # 自检与统计的批大小。
        "self_check_samples": 1027,  # 前向自检的短波形长度。
        "network_config": {},  # JNFSDFM 构造参数。
    }
    torch.manual_seed(args["seed"])
    torch.set_num_threads(1)
    model = JNFSDFM(**args["network_config"]).cpu().eval()
    mixture = torch.randn(args["batch_size"], model.n_channels, args["self_check_samples"])
    with torch.no_grad():
        output = model(mixture, torch.zeros(args["batch_size"]))
    if output.shape != (args["batch_size"], args["self_check_samples"]) or not torch.isfinite(output).all():
        raise RuntimeError("JNF SDFM 前向自检的输出形状或数值无效")
    print(f"JNF SDFM 输出形状：{tuple(output.shape)}")
    JNFSDFMComplexityProfiler(
        model, n_samples=args["n_samples"], batch_size=args["batch_size"],
    ).print_report()
