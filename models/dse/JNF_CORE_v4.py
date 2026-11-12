"""CORE-DSE JNF v4：原始频谱与 DOA 时频特征双分支消融模型。

本脚本仅保留原始多通道复数频谱分支、beam/phase_distance 二选一的
DOA 特征分支、主干输入投影和 FT-JNF 主干，用于对比不同 DOA 融合方式。
"""

import sys
from pathlib import Path

import torch
from torch import nn

# 直接运行模型脚本时，从当前仓库或冻结源码根目录导入工具。
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from models.dse.common import complexity
from models.dse.common.doa_encoder import DASBeamFeature, DOA_FEATURE_TYPES, PhaseDistanceFeature
from models.dse.common.stft import inverse_stft, multichannel_stft, sqrt_hann_window



class FTJNF(nn.Module):
    """沿频率轴和时间轴依次建模的双向 LSTM JNF 主干。"""

    def __init__(
        self,
        input_dim: int,
        n_lstm_hidden1: int = 256,
        n_lstm_hidden2: int = 128,
        dropout: float = 0.0,
    ):
        """初始化频率与时间维度的 JNF 增强网络。"""
        super().__init__()
        if input_dim <= 0:
            raise ValueError(f"input_dim 必须为正数，当前为 {input_dim}")
        if n_lstm_hidden1 <= 0 or n_lstm_hidden2 <= 0:
            raise ValueError("LSTM 隐藏维度必须为正数")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError(f"dropout 必须位于 [0, 1]，当前为 {dropout}")

        self.input_dim = input_dim
        self.lstm1 = nn.LSTM(
            input_size=input_dim,
            hidden_size=n_lstm_hidden1,
            bidirectional=True,
            batch_first=False,
        )
        self.lstm1_out = 2 * n_lstm_hidden1
        self.lstm2 = nn.LSTM(
            input_size=self.lstm1_out,
            hidden_size=n_lstm_hidden2,
            bidirectional=True,
            batch_first=False,
        )
        self.lstm2_out = 2 * n_lstm_hidden2
        self.dropout_layer = nn.Dropout(dropout)
        self.ff = nn.Linear(self.lstm2_out, 2)
        self.mask_activation = nn.Tanh()

    def forward(self, fused_feature: torch.Tensor) -> torch.Tensor:
        """将 [B, C, F, T] 融合特征映射为两通道压缩 CRM。"""
        if fused_feature.ndim != 4 or fused_feature.shape[1] != self.input_dim:
            raise ValueError(
                "fused_feature 必须为 [B, input_dim, F, T]，且 "
                f"input_dim={self.input_dim}，当前为 {tuple(fused_feature.shape)}"
            )

        n_batch, _, n_freq, n_times = fused_feature.shape
        x = fused_feature.permute(2, 0, 3, 1).reshape(
            n_freq,
            n_batch * n_times,
            self.input_dim,
        )
        x, _ = self.lstm1(x)
        x = self.dropout_layer(x)
        x = (
            x.reshape(n_freq, n_batch, n_times, self.lstm1_out)
            .permute(2, 1, 0, 3)
            .reshape(n_times, n_batch * n_freq, self.lstm1_out)
        )
        x, _ = self.lstm2(x)
        x = self.dropout_layer(x)
        x = self.ff(x)
        x = x.reshape(n_times, n_batch, n_freq, 2).permute(1, 3, 2, 0)
        return self.mask_activation(x)


class CORE(nn.Module):
    """组装原始频谱与 DOA 特征双分支的 FT-JNF 增强模型。

    输入参数:
        noisy_td: [B, 6, samples] 的六通道时域波形。
        target_dirs: [B] 的水平面目标方位角，单位为度；DOA 分支关闭时可为 None。
    输出:
        [B, samples] 的参考通道增强波形。
    """

    def __init__(
        self,
        stft_length: int = 512,
        stft_shift: int = 256,
        sample_rate: int = 16000,
        n_channels: int = 6,
        use_spectral_branch: bool = True,
        use_doa_branch: bool = True,
        doa_feature_type: str = "beam",
        fe_projection_dim: int | None = 128,
    ):
        """初始化 v4 模型及其可选的 beam/phase_distance DOA 分支。"""
        super().__init__()
        if stft_length <= 0:
            raise ValueError(f"stft_length 必须为正数，当前为 {stft_length}")
        if stft_shift <= 0:
            raise ValueError(f"stft_shift 必须为正数，当前为 {stft_shift}")
        if sample_rate <= 0:
            raise ValueError(f"sample_rate 必须为正数，当前为 {sample_rate}")
        if n_channels != 6:
            raise ValueError(
                "CORE v4 固定使用六麦水平圆阵，n_channels 必须为 6"
            )
        if not isinstance(use_spectral_branch, bool):
            raise TypeError("use_spectral_branch 必须是 bool")
        if not isinstance(use_doa_branch, bool):
            raise TypeError("use_doa_branch 必须是 bool")
        if not use_spectral_branch and not use_doa_branch:
            raise ValueError("频谱分支和 DOA 分支不能同时关闭")
        if doa_feature_type not in DOA_FEATURE_TYPES:
            raise ValueError(
                f"doa_feature_type 必须是 {DOA_FEATURE_TYPES} 之一，"
                f"当前为 {doa_feature_type!r}"
            )
        if fe_projection_dim is not None and (
            not isinstance(fe_projection_dim, int)
            or isinstance(fe_projection_dim, bool)
            or fe_projection_dim <= 0
        ):
            raise ValueError(
                "fe_projection_dim 必须为正整数或 None，"
                f"当前为 {fe_projection_dim}"
            )

        self.stft_length = stft_length
        self.stft_shift = stft_shift
        self.sample_rate = sample_rate
        self.n_channels = n_channels
        self.use_spectral_branch = use_spectral_branch
        self.use_doa_branch = use_doa_branch
        self.doa_feature_type = doa_feature_type
        self.fe_projection_dim = fe_projection_dim
        self.reference_channel = 0
        self.cirm_K = 10.0
        self.cirm_C = 0.1
        self.register_buffer(
            "window",
            sqrt_hann_window(stft_length),
        )

        if doa_feature_type == "beam":
            self.doa_feature_encoder = DASBeamFeature(
                stft_length=stft_length,
                sample_rate=sample_rate,
                sound_speed=343.0,
                reference_channel=self.reference_channel,
            )
        else:
            self.doa_feature_encoder = PhaseDistanceFeature(
                stft_length=stft_length,
                sample_rate=sample_rate,
                sound_speed=343.0,
            )

        spectral_feature_channels = 2 * n_channels
        doa_feature_channels = self.doa_feature_encoder.output_channels
        self.feature_fusion_output_dim = 0
        if use_spectral_branch:
            self.feature_fusion_output_dim += spectral_feature_channels
        if use_doa_branch:
            self.feature_fusion_output_dim += doa_feature_channels

        self.fe_input_dim = (
            fe_projection_dim
            if fe_projection_dim is not None
            else self.feature_fusion_output_dim
        )
        self.fe_input_projection = None
        if fe_projection_dim is not None:
            self.fe_input_projection = nn.Conv2d(
                self.feature_fusion_output_dim,
                fe_projection_dim,
                kernel_size=1,
            )
        self.ft_jnf = FTJNF(input_dim=self.fe_input_dim)

    def _get_stft(self, td_signal: torch.Tensor) -> torch.Tensor:
        """将 [B, 6, samples] 时域信号转换为 [B, 6, F, T] 复数 STFT。"""
        if td_signal.ndim != 3:
            raise ValueError("noisy_td 必须为 [B, 6, samples]")
        n_channels = td_signal.shape[1]
        if n_channels != self.n_channels:
            raise ValueError(
                f"期望 {self.n_channels} 个通道，当前为 {n_channels}"
            )
        return multichannel_stft(td_signal, self.stft_length, self.stft_shift, self.window)

    def _get_istft(
        self,
        stft: torch.Tensor,
        original_length: int,
    ) -> torch.Tensor:
        """将参考通道复数 STFT 恢复为指定长度的时域波形。"""
        return inverse_stft(
            stft, self.stft_length, self.stft_shift, self.window, original_length,
        )

    def _get_complex_masks_from_stacked(
        self,
        real_mask: torch.Tensor,
    ) -> torch.Tensor:
        """将两通道压缩 CRM 恢复为复数掩码。"""
        compressed_mask = real_mask[:, 0, ...] + 1j * real_mask[:, 1, ...]
        return (-1 / self.cirm_C) * torch.log(
            (self.cirm_K - self.cirm_K * compressed_mask)
            / (self.cirm_K + self.cirm_K * compressed_mask)
        )

    def _build_fused_feature_from_stft(
        self,
        noisy_stft: torch.Tensor,
        target_dirs: torch.Tensor | None,
    ) -> torch.Tensor:
        """按开关生成并拼接原始频谱和 DOA 时频特征。"""
        branch_outputs = []
        if self.use_spectral_branch:
            branch_outputs.append(
                torch.cat((noisy_stft.real, noisy_stft.imag), dim=1)
            )
        if self.use_doa_branch:
            if target_dirs is None:
                raise ValueError("启用 DOA 分支时必须提供 target_dirs")
            branch_outputs.append(self.doa_feature_encoder(noisy_stft, target_dirs))
        if not branch_outputs:
            raise RuntimeError("前端至少需要一个启用的特征分支")
        return torch.cat(branch_outputs, dim=1)

    def forward(
        self,
        noisy_td: torch.Tensor,
        target_dirs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """执行双分支特征融合、CRM 估计和参考通道波形重建。"""
        original_length = noisy_td.shape[-1]
        noisy_stft = self._get_stft(noisy_td)
        fused_feature = self._build_fused_feature_from_stft(noisy_stft, target_dirs)
        if self.fe_input_projection is not None:
            fused_feature = self.fe_input_projection(fused_feature)
        compressed_mask = self.ft_jnf(fused_feature)
        speech_mask = self._get_complex_masks_from_stacked(compressed_mask)
        estimated_stft = noisy_stft[:, self.reference_channel, ...] * speech_mask
        return self._get_istft(estimated_stft, original_length)

    def extra_repr(self) -> str:
        """返回模型的分支和通道配置。"""
        return (
            f"n_channels={self.n_channels}, "
            f"use_spectral_branch={self.use_spectral_branch}, "
            f"use_doa_branch={self.use_doa_branch}, "
            f"doa_feature_type={self.doa_feature_type!r}, "
            f"feature_fusion_output_dim={self.feature_fusion_output_dim}, "
            f"fe_input_dim={self.fe_input_dim}"
        )


class COREComplexityProfiler:
    """统计 v4 的主干输入投影、FT-JNF 主干和总复杂度。"""

    def __init__(
        self,
        model: CORE,
        n_samples: int = 16000,
        batch_size: int = 1,
    ):
        """配置待统计模型、输入长度及批量大小。"""
        if not isinstance(model, CORE):
            raise TypeError("model 必须是 CORE 实例")
        if n_samples <= 0 or batch_size <= 0:
            raise ValueError("n_samples 和 batch_size 必须为正数")
        self.model = model
        self.batch_size = batch_size
        self.n_freq = model.stft_length // 2 + 1
        self.n_times = n_samples // model.stft_shift + 1

    @staticmethod
    def _profile_module(
        module: nn.Module,
        input_res: tuple[int, ...],
        batch_size: int,
    ) -> tuple[int, int]:
        """使用 ptflops 统计模块，并按 batch 大小缩放 MACs。"""
        return complexity.profile_module(module, input_res, batch_size)

    def profile(self) -> dict[str, float | int]:
        """统计主干输入投影、FT-JNF 主干及总量。"""
        projection_macs = 0
        projection_params = 0
        if self.model.fe_input_projection is not None:
            projection_macs, projection_params = self._profile_module(
                self.model.fe_input_projection,
                (
                    self.model.fe_input_projection.in_channels,
                    self.n_freq,
                    self.n_times,
                ),
                self.batch_size,
            )

        fe_macs, fe_params = self._profile_module(
            self.model.ft_jnf,
            (self.model.fe_input_dim, self.n_freq, self.n_times),
            self.batch_size,
        )
        feature_fusion_macs = projection_macs
        feature_fusion_params = projection_params
        total_macs = feature_fusion_macs + fe_macs
        total_params = feature_fusion_params + fe_params
        unique_model_params = complexity.count_trainable_parameters(self.model)
        if total_params != unique_model_params:
            raise RuntimeError("分模块参数量之和与模型唯一可训练参数量不一致")

        return {
            "fe_projection_macs": projection_macs,
            "feature_fusion_macs": feature_fusion_macs,
            "fe_macs": fe_macs,
            "total_macs": total_macs,
            "fe_projection_params": projection_params,
            "feature_fusion_params": feature_fusion_params,
            "fe_params": fe_params,
            "total_params": total_params,
            "feature_fusion_macs_ratio": feature_fusion_macs / total_macs
            if total_macs > 0
            else 0.0,
            "feature_fusion_params_ratio": feature_fusion_params / total_params
            if total_params > 0
            else 0.0,
        }

    def print_report(self) -> dict[str, float | int]:
        """打印各模块的复杂度表并返回原始统计。"""
        stats = self.profile()
        complexity.print_complexity_table(
            "Feature Fusion Breakdown",
            stats,
            (
                ("FE Input Projection", "fe_projection"),
                ("Feature Fusion", "feature_fusion"),
            ),
            total_key="feature_fusion",
        )
        complexity.print_complexity_table(
            "Total Complexity (ptflops)",
            stats,
            (("Feature Fusion", "feature_fusion"), ("FE", "fe"), ("Total", "total")),
            total_key="total",
        )
        return stats


if __name__ == "__main__":
    # 使用字典集中管理脚本自检参数，便于在编辑器中直接运行。
    args = {
        "stft_length": 512,
        "stft_shift": 256,
        "sample_rate": 16000,
        "n_channels": 6,
        "use_spectral_branch": True,
        "use_doa_branch": True,
        "doa_feature_type": "beam",
        "fe_projection_dim": 128,
    }
    model = CORE(**args).cpu().eval()
    print(model)
    try:
        COREComplexityProfiler(model).print_report()
    except Exception as error:
        print(f"ptflops complexity check failed (optional): {error}")
