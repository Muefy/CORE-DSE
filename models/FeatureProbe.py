"""提供与底座架构无关的压缩 CRM 和直接复频谱点卷积 Probe，不包含训练或推理流程。"""

import torch
from torch import nn


class CRMProbe(nn.Module):
    """用1×1卷积和 Tanh 读出压缩复数比例掩码。

    参数:
        input_channels: 底座特征通道数，必须为正整数。

    输入为 [B,input_channels,F,T] 特征，输出为 [B,2,F,T] 压缩掩码实部与虚部。
    """

    def __init__(self, input_channels: int):
        """保留原 CEProbe 的参数键、初始化顺序及激活函数。"""
        super().__init__()
        if not isinstance(input_channels, int) or isinstance(input_channels, bool) or input_channels <= 0:
            raise ValueError("input_channels 必须为正整数")
        self.input_channels = input_channels
        self.readout = nn.Conv2d(input_channels, 2, kernel_size=1, bias=True)
        self.activation = nn.Tanh()

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        """将底座特征映射为两通道压缩 CRM，不执行掩码解压或波形重建。"""
        return self.activation(self.readout(feature))


class ComplexSpectrumProbe(nn.Module):
    """用多个独立1×1卷积将指定特征直接读出为复频谱实部与虚部。

    参数:
        feature_channels: 任意合法 ModuleDict 特征名称到正整数通道数的映射。
            名称不局限于 CE 或固定层数，不可为空或包含句点。

    输入为名称到 [B,C,F,T] 特征的字典，输出为名称到 [B,2,F,T] RI 张量的字典。
    """

    def __init__(self, feature_channels: dict[str, int]):
        """保留原 ProbeBank 的 heads 参数键、构造顺序和无激活线性读出。"""
        super().__init__()
        if not isinstance(feature_channels, dict) or not feature_channels:
            raise ValueError("feature_channels 必须是非空字典")
        for name, channels in feature_channels.items():
            if not isinstance(name, str) or not name or "." in name:
                raise ValueError(f"Probe 特征名必须为不含句点的非空字符串：{name!r}")
            if not isinstance(channels, int) or isinstance(channels, bool) or channels <= 0:
                raise ValueError(f"Probe {name} 的输入通道数必须为正整数")
        self.feature_channels = dict(feature_channels)
        self.heads = nn.ModuleDict({
            name: nn.Conv2d(channels, 2, kernel_size=1, bias=True)
            for name, channels in feature_channels.items()
        })

    def forward(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """逐特征计算独立 RI 读出，缺失特征或通道数不匹配时明确报错。"""
        if not isinstance(features, dict):
            raise TypeError("Probe 输入特征必须为字典")
        missing = self.heads.keys() - features.keys()
        if missing:
            raise KeyError(f"缺少 Probe 输入特征：{sorted(missing)}")
        outputs = {}
        for name, head in self.heads.items():
            feature = features[name]
            if not isinstance(feature, torch.Tensor) or feature.ndim != 4 or feature.shape[1] != self.feature_channels[name]:
                raise ValueError(f"Probe {name} 的特征必须为 [B, {self.feature_channels[name]}, F, T]")
            outputs[name] = head(feature)
        return outputs
