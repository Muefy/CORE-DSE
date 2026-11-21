"""用四麦 SDFM 和 SpatialNet 提取三维目标语音，提供可复用前端及分模块复杂度统计。"""

import copy
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data.scene.array_presets import ARRAY_GEOMETRIES_MM
from models.dse.SpatialNet_CORE import LinearGroup, SpatialNet, _ComplexityReport
from models.input_scaling import normalize_spatialnet_spectrum


class _ChannelLayerNorm(nn.LayerNorm):
    """在每个时频点沿通道维执行归一化。"""

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        """接收并返回 [B, C, F, T] 特征。"""
        return super().forward(feature.movedim(1, -1)).movedim(-1, 1)


class _ResidualFeatureBlock(nn.Module):
    """通过可选的时频深度卷积与通道前馈网络提取残差特征。"""

    def __init__(self, channels: int, local_tf: bool):
        """初始化局部卷积与两倍隐藏宽度的通道前馈网络。"""
        super().__init__()
        self.local_mix = (
            nn.Sequential(
                _ChannelLayerNorm(channels),
                nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            )
            if local_tf else None
        )
        self.channel_mix = nn.Sequential(
            _ChannelLayerNorm(channels),
            nn.Conv2d(channels, 2 * channels, 1),
            nn.GELU(),
            nn.Conv2d(2 * channels, channels, 1),
        )

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        """依次叠加局部时频残差与通道残差。"""
        if self.local_mix is not None:
            feature = feature + self.local_mix(feature)
        return feature + self.channel_mix(feature)


class _SpatialProjection(nn.Linear):
    """合并 IPD、候选相位匹配和有符号方向条件的逐时频线性投影。"""

    def __init__(self, num_pairs: int, num_candidates: int, channels: int, direction_dim: int = 3):
        """为每对麦克风、候选方向及查询方向分量分配独立投影权重。"""
        super().__init__((2 + num_candidates) * num_pairs + direction_dim, channels)
        self.num_pairs = num_pairs
        self.num_candidates = num_candidates
        self.direction_dim = direction_dim

    def forward(
        self,
        cross: torch.Tensor,
        phase: torch.Tensor,
        query_unit: torch.Tensor,
    ) -> torch.Tensor:
        """在首层投影中折叠匹配分数，避免显式展开候选时频图。"""
        num_pairs = self.num_pairs
        ipd_imag, ipd_real, matching, direction = self.weight.split(
            (num_pairs, num_pairs, self.num_candidates * num_pairs, self.direction_dim), dim=1,
        )
        matching = matching.reshape(self.out_features, self.num_candidates, num_pairs)
        # 理论相位不随帧号变化，先沿候选方向求和，再与观测互谱相乘。
        real_weights = torch.einsum("hkp,bkpf->bhpf", matching, phase.cos())
        imag_weights = torch.einsum("hkp,bkpf->bhpf", matching, phase.sin())
        real_weights = real_weights + ipd_real[None, :, :, None]
        imag_weights = imag_weights + ipd_imag[None, :, :, None]
        real_feature = torch.einsum("bhpf,bpft->bhft", real_weights, cross.real)
        imag_feature = torch.einsum("bhpf,bpft->bhft", imag_weights, cross.imag)
        direction_feature = F.linear(query_unit, direction, self.bias)
        return real_feature + imag_feature + direction_feature[:, :, None, None]


class _SDFMFrontEnd(nn.Module):
    """提取归一化谱、原始对数幅度和带阵列几何先验的空间特征。"""

    output_dim = 128

    def __init__(
        self,
        stft_length: int,
        sample_rate: int,
        mic_positions_m: torch.Tensor,
        *,
        elevation_offsets_deg: Sequence[float] = (-15.0, 0.0, 15.0),
        direction_dim: int = 3,
    ):
        """按实际麦数构造全配对、候选网格和两个 64 通道分支。"""
        super().__init__()
        n_channels = mic_positions_m.shape[0]
        pairs = torch.triu_indices(n_channels, n_channels, offset=1)
        self.register_buffer("mic_positions_m", mic_positions_m)
        self.register_buffer("pair_first", pairs[0], persistent=False)
        self.register_buffer("pair_second", pairs[1], persistent=False)
        self.register_buffer(
            "azimuth_offsets", torch.tensor([-15., -10., -5., 0., 5., 10., 15.]), persistent=False,
        )
        self.register_buffer("elevation_offsets", torch.tensor(elevation_offsets_deg), persistent=False)
        self.register_buffer(
            "frequencies_hz", torch.fft.rfftfreq(stft_length, d=1.0 / sample_rate), persistent=False,
        )
        channels = self.output_dim // 2
        self.tf_branch = nn.Sequential(
            nn.Conv2d(3 * n_channels, channels, 1),
            nn.GELU(),
            _ResidualFeatureBlock(channels, local_tf=True),
            _ResidualFeatureBlock(channels, local_tf=True),
            _ChannelLayerNorm(channels),
        )
        num_candidates = self.azimuth_offsets.numel() * self.elevation_offsets.numel()
        self.spatial_projection = _SpatialProjection(
            pairs.shape[1], num_candidates, channels, direction_dim=direction_dim,
        )
        self.spatial_branch = nn.Sequential(
            nn.GELU(),
            _ResidualFeatureBlock(channels, local_tf=False),
            _ResidualFeatureBlock(channels, local_tf=False),
            _ChannelLayerNorm(channels),
        )

    @staticmethod
    def _direction_unit(azimuth_deg: torch.Tensor, elevation_deg: torch.Tensor) -> torch.Tensor:
        """以正 Y 轴为方位零度，朝正 X 轴增大，构造声源方向单位向量。"""
        azimuth, elevation = torch.broadcast_tensors(azimuth_deg.deg2rad(), elevation_deg.deg2rad())
        horizontal = elevation.cos()
        return torch.stack(
            (horizontal * azimuth.sin(), horizontal * azimuth.cos(), elevation.sin()), dim=-1,
        )

    def _direction_features(self, target_dirs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """返回 [B,候选数,麦对数,F] 的理论相位与查询方向分量。"""
        azimuth = target_dirs[:, 0].remainder(360)
        elevation = target_dirs[:, 1]
        query_unit = self._direction_unit(azimuth, elevation)
        candidate_units = self._direction_unit(
            (azimuth[:, None, None] + self.azimuth_offsets[None, :, None]).remainder(360),
            (elevation[:, None, None] + self.elevation_offsets[None, None, :]).clamp(-90, 90),
        ).flatten(1, 2)
        baselines = self.mic_positions_m[self.pair_first] - self.mic_positions_m[self.pair_second]
        # 对 X_i X_j*，声源方向上的麦间位移对应正相位差。
        distance = torch.einsum("bkd,pd->bkp", candidate_units, baselines)
        phase = (2 * math.pi / 343.0) * distance[..., None] * self.frequencies_hz
        return phase, query_unit[:, :self.spatial_projection.direction_dim]

    def forward(
        self,
        normalized_stft: torch.Tensor,
        raw_stft: torch.Tensor,
        target_dirs: torch.Tensor,
    ) -> torch.Tensor:
        """从对齐的原始与归一化频谱输出 [B,128,F,T] 特征。"""
        phase, query_unit = self._direction_features(target_dirs)
        first = normalized_stft[:, self.pair_first]
        second = normalized_stft[:, self.pair_second]
        cross = first * second.conj()
        cross = cross / cross.abs().clamp_min(1.0e-8)
        log_magnitude = raw_stft.abs().clamp_min(1.0e-6).log()
        tf_features = torch.cat((normalized_stft.real, normalized_stft.imag, log_magnitude), dim=1)
        spatial_features = self.spatial_projection(cross, phase, query_unit)
        return torch.cat((self.tf_branch(tf_features), self.spatial_branch(spatial_features)), dim=1)


class SpatialNetSDFM(nn.Module):
    """使用 SDFM V4 的双分支结构与标准 SpatialNet 完成四麦三维目标提取。

    输入:
        noisy_td: [B, 4, samples] 多通道时域信号，通道顺序与麦克风坐标一致。
        target_dirs: [B, 2] 方位角与俯仰角，单位为度，采用仓库的方位约定。

    输出:
        [B, samples] 参考麦克风 Mic0 尺度下的增强波形。
    """

    def __init__(
        self,
        stft_length: int = 512,
        stft_shift: int = 256,
        n_channels: int = 4,
        *,
        sample_rate: int = 16000,
        mic_positions_m: Sequence[Sequence[float]] | None = None,
        spatialnet_num_layers: int = 6,
        spatialnet_dim_hidden: int = 128,
        spatialnet_dim_ffn: int = 256,
        spatialnet_dim_squeeze: int = 4,
        spatialnet_num_heads: int = 4,
        spatialnet_encoder_kernel_size: int = 5,
        spatialnet_kernel_size: tuple[int, int] = (5, 3),
        spatialnet_conv_groups: tuple[int, int] = (8, 8),
        spatialnet_full_share: int = 0,
        spatialnet_padding: str = "zeros",
        spatialnet_dropout: tuple[float, float, float] = (0, 0, 0),
    ):
        """初始化固定的四麦 SDFM 前端与可配置的 SpatialNet 主干。

        参数:
            stft_length: STFT 窗长和 FFT 点数。
            stft_shift: STFT 帧移，单位为采样点。
            n_channels: 输入麦克风数量，固定为 4。
            sample_rate: 波形采样率，单位为 Hz。
            mic_positions_m: 按输入通道排列的四个三维坐标，单位为米，默认使用 Array C。
            spatialnet_num_layers: 主干层数。
            spatialnet_dim_hidden: 主干隐藏通道数。
            spatialnet_dim_ffn: 主干时间卷积前馈网络的中间通道数。
            spatialnet_dim_squeeze: 全频线性模块的压缩通道数。
            spatialnet_num_heads: 主干自注意力头数。
            spatialnet_encoder_kernel_size: 主干输入时间卷积的核大小。
            spatialnet_kernel_size: 主干频率和时间卷积的核大小。
            spatialnet_conv_groups: 主干频率和时间卷积的分组数。
            spatialnet_full_share: 编号大于该值的层共享前层的全频线性参数。
            spatialnet_padding: 主干频率卷积的边界填充模式。
            spatialnet_dropout: 主干自注意力、时间前馈及全频模块的丢弃概率。
        """
        super().__init__()
        if type(n_channels) is not int or n_channels != 4:
            raise ValueError("SpatialNetSDFM 需要四个输入麦克风")
        if type(stft_length) is not int or stft_length < 2:
            raise ValueError("stft_length 必须是不小于 2 的整数")
        if type(stft_shift) is not int or not 0 < stft_shift < stft_length:
            raise ValueError("stft_shift 必须是小于 stft_length 的正整数")
        if type(sample_rate) is not int or sample_rate <= 0:
            raise ValueError("sample_rate 必须是正整数")

        if mic_positions_m is None:
            positions = torch.tensor(ARRAY_GEOMETRIES_MM["C"], dtype=torch.float32) / 1000.0
        else:
            positions = torch.as_tensor(mic_positions_m, dtype=torch.float32).detach().clone()
        if positions.shape != (4, 3) or not torch.isfinite(positions).all():
            raise ValueError("mic_positions_m 必须包含四个有限的三维麦克风坐标")
        if torch.unique(positions, dim=0).shape[0] != 4:
            raise ValueError("麦克风坐标不能重合")

        self.stft_length = stft_length
        self.stft_shift = stft_shift
        self.n_channels = n_channels
        self.sample_rate = sample_rate
        self.register_buffer("window", torch.hann_window(stft_length).sqrt())
        self.front_end = _SDFMFrontEnd(stft_length, sample_rate, positions)
        self.spatial_net = SpatialNet(
            input_dim=self.front_end.output_dim,
            num_freqs=stft_length // 2 + 1,
            num_layers=spatialnet_num_layers,
            dim_hidden=spatialnet_dim_hidden,
            dim_ffn=spatialnet_dim_ffn,
            dim_squeeze=spatialnet_dim_squeeze,
            num_heads=spatialnet_num_heads,
            dropout=spatialnet_dropout,
            kernel_size=spatialnet_kernel_size,
            conv_groups=spatialnet_conv_groups,
            padding=spatialnet_padding,
            full_share=spatialnet_full_share,
            encoder_kernel_size=spatialnet_encoder_kernel_size,
        )

    def _get_stft(self, noisy_td: torch.Tensor) -> torch.Tensor:
        """使用与 SpatialNet CORE 相同的平方根 Hann 窗计算原始复谱。"""
        batch, channels, samples = noisy_td.shape
        spectrum = torch.stft(
            noisy_td.reshape(batch * channels, samples),
            self.stft_length,
            self.stft_shift,
            window=self.window,
            center=True,
            onesided=True,
            return_complex=True,
        )
        return spectrum.reshape(batch, channels, *spectrum.shape[-2:])

    def _get_istft(self, spectrum: torch.Tensor, original_length: int) -> torch.Tensor:
        """把恢复 Mic0 尺度后的单通道复谱重建为原采样点数的波形。"""
        return torch.istft(
            spectrum,
            self.stft_length,
            self.stft_shift,
            window=self.window,
            center=True,
            onesided=True,
            length=original_length,
        )

    def forward(self, noisy_td: torch.Tensor, target_dirs: torch.Tensor) -> torch.Tensor:
        """提取方向融合特征，预测目标复谱并重建波形。"""
        if noisy_td.ndim != 3 or noisy_td.shape[1] != 4 or not torch.is_floating_point(noisy_td):
            raise ValueError("noisy_td 必须为 [B, 4, samples] 的浮点张量")
        batch, _, samples = noisy_td.shape
        if not batch or samples <= self.stft_length // 2:
            raise ValueError("批量不能为空，波形长度必须大于 STFT 窗长的一半")
        if target_dirs.shape != (batch, 2):
            raise ValueError("target_dirs 必须为与波形对齐的 [B, 2] 方位角和俯仰角")
        target_dirs = target_dirs.to(device=noisy_td.device, dtype=torch.float32)
        if not torch.isfinite(target_dirs).all() or (target_dirs[:, 1].abs() > 90).any():
            raise ValueError("目标方向必须为有限角度，俯仰角必须位于 [-90, 90] 度")

        # 参考麦幅度很小的频点可能产生较大的实虚部，前端保留 FP32。
        with torch.autocast(device_type=noisy_td.device.type, enabled=False):
            raw_stft = self._get_stft(noisy_td.float())
            normalized_stft, scale = normalize_spatialnet_spectrum(raw_stft)
            features = self.front_end(normalized_stft, raw_stft, target_dirs)
        estimated_stft = self.spatial_net(features)
        return self._get_istft(estimated_stft * scale[:, 0], samples)


class SpatialNetSDFMComplexityProfiler:
    """按项目 ptflops 口径统计 SDFM 前端、SpatialNet 主干及整体复杂度。

    参数:
        model: 待统计的 SpatialNetSDFM 实例。
        n_samples: 输入波形的采样点数，默认对应 16 kHz 下的一秒。
        batch_size: 输入批量，MACs 随批量线性缩放，参数量保持唯一计数。

    统计边界:
        前端包含两路学习分支及空间投影，后端沿用标准 CORE 的网络层计数。
        空间投影按实际折叠后的四次张量收缩和方向线性映射统计；
        共享 LinearGroup 按实际前向调用次数补计，沿用 CORE 的无偏置乘加口径。
        不计 STFT/iSTFT、幅度归一化、IPD、对数幅度、几何及三角函数、
        复谱构造与幅度恢复，函数式逐元素加法沿用项目关闭计数的设置。
    """

    _model_type = SpatialNetSDFM
    _backbone_name = "spatial_net"

    class _SpatialProjectionProfileWrapper(nn.Module):
        """用单个实数特征张量适配空间投影的三个输入。"""

        def __init__(self, projection: _SpatialProjection, n_freq: int):
            """保存投影及不随帧号变化的零相位和方向条件。"""
            super().__init__()
            self.projection = projection
            self.register_buffer("phase", torch.zeros(1, projection.num_candidates, projection.num_pairs, n_freq))
            self.register_buffer("query_unit", torch.zeros(1, projection.direction_dim))

        def forward(self, features: torch.Tensor) -> torch.Tensor:
            """将互谱实虚部组合后执行实际的折叠投影。"""
            real, imag = features.chunk(2, dim=1)
            batch = features.shape[0]
            return self.projection(
                torch.complex(real, imag),
                self.phase.expand(batch, -1, -1, -1),
                self.query_unit.expand(batch, -1),
            )

    def __init__(self, model: SpatialNetSDFM, n_samples: int = 16000, batch_size: int = 1):
        """校验统计规模，并根据中心填充 STFT 计算频点和帧数。"""
        if not isinstance(model, self._model_type):
            raise TypeError(f"model 必须为 {self._model_type.__name__} 实例")
        if type(n_samples) is not int or n_samples <= model.stft_length // 2:
            raise ValueError("n_samples 必须为大于 STFT 窗长一半的整数")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size 必须为正整数")
        self.model = model
        self.n_samples = n_samples
        self.batch_size = batch_size
        self.n_freq = model.stft_length // 2 + 1
        padded_samples = n_samples + 2 * (model.stft_length // 2)
        self.n_times = (padded_samples - model.stft_length) // model.stft_shift + 1

    @staticmethod
    def _spatial_projection_macs_hook(module, inputs, output):
        """统计候选折叠、互谱投影及仅执行一次的方向线性映射。"""
        cross, phase, query_unit = inputs
        batch, channels, n_freq, n_times = output.shape
        pairs, candidates = cross.shape[1], phase.shape[1]
        folding_macs = 2 * batch * channels * candidates * pairs * n_freq
        cross_macs = 2 * batch * channels * pairs * n_freq * n_times
        direction_macs = batch * channels * (query_unit.shape[1] + int(module.bias is not None))
        module.__flops__ += int(folding_macs + cross_macs + direction_macs)

    @staticmethod
    def _channel_norm_macs_hook(module, inputs, output):
        """沿用 ptflops 原生 LayerNorm 的逐元素计数处理其自定义子类。"""
        del output
        # ptflops 对 LayerNorm 的原生口径是每个输入元素计一次。
        module.__flops__ += inputs[0].numel()

    def _profile_module(self, module: nn.Module, input_res: tuple[int, ...]) -> tuple[int, int]:
        """在 CPU 副本上统计网络层，另按实际调用补计共享全频线性层。"""
        try:
            from ptflops import get_model_complexity_info
        except ImportError as error:
            raise ImportError("复杂度统计需要安装 ptflops") from error

        profiled = copy.deepcopy(module).cpu().float().eval()
        linear_group_macs = [0]
        handles = []

        def count_linear_group(layer, inputs, output):
            """按实际调用次数累计 LinearGroup 的全频线性乘加。"""
            del inputs
            linear_group_macs[0] += output.numel() * layer.in_features

        def create_input(input_res):
            """构造有限零输入，保持统计过程的可重复性。"""
            return torch.zeros(1, *input_res)

        try:
            for layer in profiled.modules():
                if isinstance(layer, LinearGroup):
                    handles.append(layer.register_forward_hook(count_linear_group))
            with torch.no_grad(), torch.random.fork_rng(devices=[]):
                macs, _ = get_model_complexity_info(
                    profiled, input_res, input_constructor=create_input,
                    custom_modules_hooks={
                        _SpatialProjection: self._spatial_projection_macs_hook,
                        _ChannelLayerNorm: self._channel_norm_macs_hook,
                    },
                    backend="pytorch", backend_specific_config={"count_functional": False},
                    as_strings=False, print_per_layer_stat=False, verbose=False,
                )
            if macs is None or not math.isfinite(macs):
                raise RuntimeError("ptflops 未返回有效的模块 MACs")
            params = sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)
            return int((macs + linear_group_macs[0]) * self.batch_size), params
        finally:
            for handle in handles:
                handle.remove()

    def profile(self) -> dict[str, int]:
        """分别统计时频分支、空间投影、空间残差分支和精增强主干。"""
        front_end = self.model.front_end
        projection = front_end.spatial_projection
        modules = (
            ("tf_branch", front_end.tf_branch, (3 * self.model.n_channels, self.n_freq, self.n_times)),
            ("spatial_projection", self._SpatialProjectionProfileWrapper(projection, self.n_freq),
             (2 * projection.num_pairs, self.n_freq, self.n_times)),
            ("spatial_branch", front_end.spatial_branch, (projection.out_features, self.n_freq, self.n_times)),
            ("fe", getattr(self.model, self._backbone_name), (front_end.output_dim, self.n_freq, self.n_times)),
        )
        stats = {}
        for name, module, input_res in modules:
            stats[f"{name}_macs"], stats[f"{name}_params"] = self._profile_module(module, input_res)
        for unit in ("macs", "params"):
            stats[f"frontend_{unit}"] = sum(
                stats[f"{name}_{unit}"] for name in ("tf_branch", "spatial_projection", "spatial_branch")
            )
            stats[f"total_{unit}"] = stats[f"frontend_{unit}"] + stats[f"fe_{unit}"]
        unique_params = sum(parameter.numel() for parameter in self.model.parameters() if parameter.requires_grad)
        if stats["total_params"] != unique_params:
            raise RuntimeError("分模块参数之和与模型唯一可训练参数量不一致")
        return stats

    def print_report(self) -> dict[str, int]:
        """打印输入规模、前端分解及总复杂度，并返回原始计数。"""
        stats = self.profile()
        print(
            f"Input: [{self.batch_size}, {self.model.n_channels}, {self.n_samples}] "
            f"| duration={self.n_samples / self.model.sample_rate:.3f} s "
            f"| feature=[{self.batch_size}, 128, {self.n_freq}, {self.n_times}]"
        )
        _ComplexityReport.print_breakdown(
            "Frontend Breakdown", stats,
            (("TF Branch", "tf_branch"), ("Spatial Projection", "spatial_projection"),
             ("Spatial Blocks", "spatial_branch"), ("Frontend", "frontend")),
            total_key="frontend",
        )
        _ComplexityReport.print_breakdown(
            "Total Complexity (ptflops)", stats,
            (("Frontend", "frontend"), ("FE", "fe"), ("Total", "total")),
            total_key="total",
        )
        return stats


if __name__ == "__main__":
    args = {
        "seed": 16,  # 模型初始化及短波形自检的随机种子。
        "n_samples": 16000,  # 复杂度统计的输入采样点数。
        "batch_size": 1,  # 自检与 MACs 统计的批大小。
        "self_check_samples": 1027,  # 前向自检的短波形采样点数。
        "network_config": {},  # SpatialNetSDFM 的模型配置。
    }
    torch.manual_seed(args["seed"])
    torch.set_num_threads(1)
    model = SpatialNetSDFM(**args["network_config"]).cpu().eval()
    mixture = torch.randn(args["batch_size"], model.n_channels, args["self_check_samples"])
    directions = torch.zeros(args["batch_size"], 2)
    with torch.no_grad():
        output = model(mixture, directions)
    if output.shape != (args["batch_size"], args["self_check_samples"]) or not torch.isfinite(output).all():
        raise RuntimeError("SpatialNet SDFM 前向自检的输出形状或数值无效")
    print(f"SpatialNet SDFM 输出形状：{tuple(output.shape)}")
    SpatialNetSDFMComplexityProfiler(
        model, n_samples=args["n_samples"], batch_size=args["batch_size"],
    ).print_report()
