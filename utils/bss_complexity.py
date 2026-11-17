"""使用 ptflops 统计盲分离网络整体 MACs 和参数量，不包含波形变换及信号恢复。"""

import copy
import math

import torch
from torch import nn


class _SeparationProfileWrapper(nn.Module):
    """固定已知说话人数，将盲分离双参数接口适配为单波形输入。"""

    def __init__(self, model, target_count):
        """保存待统计模型及本次输出目标数。"""
        super().__init__()
        self.model = model
        self.target_count = target_count

    def forward(self, mixture):
        """按模型原始接口完成整条混合波形的前向。"""
        return self.model(mixture, target_count=self.target_count)


class BSSComplexityProfiler:
    """统计一个盲分离模型的整体网络复杂度，输出单行总计。

    参数:
        model: 具有 n_channels、max_sources 和 STFT 配置的盲分离模型。
        n_samples: 输入波形采样点数，默认对应 16 kHz 下的一秒音频。
        batch_size: 混合音频批量，MACs 随批量线性缩放，参数量不变。
        target_count: 本次前向选择的输出路数，不改变固定容量分离头。

    统计边界:
        沿用 DSE 的 ptflops PyTorch 口径，保留其原生网络层计数，
        并由具体模型补齐自定义线性、归一化和注意力计算。
        不计 STFT/iSTFT、CRM 反解、逐点复数运算及末端波束形成。
    """

    def __init__(self, model, n_samples=16000, batch_size=1, target_count=2):
        """校验统计输入，保留原模型的设备、模式、参数和梯度状态。"""
        if not isinstance(model, nn.Module):
            raise TypeError("model 必须是 torch.nn.Module 实例")
        for name, value in (("n_samples", n_samples), ("batch_size", batch_size),
                            ("target_count", target_count)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} 必须为正整数")
        for name in ("n_channels", "max_sources", "stft_length", "stft_shift", "sample_rate"):
            if type(getattr(model, name, None)) is not int or getattr(model, name) < 1:
                raise ValueError(f"模型必须提供正整数 {name}")
        if target_count > model.max_sources:
            raise ValueError("target_count 不能超过模型 max_sources")
        if n_samples <= model.stft_length // 2:
            raise ValueError("n_samples 必须大于 STFT 反射填充长度")
        self.model = model
        self.n_samples = n_samples
        self.batch_size = batch_size
        self.target_count = target_count

    def _custom_modules_hooks(self):
        """由具体模型提供 ptflops 未识别的叶子模块完整计数。"""
        return {}

    def _additional_macs_hooks(self):
        """由具体模型补充函数运算，保留该模块子层的原生计数。"""
        return {}

    def profile(self):
        """在 CPU 副本上完成整网统计，返回批量总 MACs 和完整参数量。"""
        try:
            from ptflops import get_model_complexity_info
        except ImportError as error:
            raise ImportError("复杂度统计需要安装 ptflops") from error

        model = copy.deepcopy(self.model).cpu().float().eval()
        wrapper = _SeparationProfileWrapper(model, self.target_count)
        extra_macs = [0]
        handles = []
        additional_hooks = self._additional_macs_hooks()

        def count_additional(module, inputs, output):
            """独立累加函数运算，避免替换父模块后遗漏其子层计数。"""
            extra_macs[0] += int(additional_hooks[type(module)](module, inputs, output))

        def create_input(input_res):
            """使用有限的零波形，避免未初始化输入干扰模型的数值校验。"""
            return torch.zeros((1, *input_res), dtype=torch.float32)

        try:
            for module in model.modules():
                if type(module) in additional_hooks:
                    handles.append(module.register_forward_hook(count_additional))
            with torch.no_grad(), torch.random.fork_rng(devices=[]):
                macs, _ = get_model_complexity_info(
                    wrapper, (model.n_channels, self.n_samples),
                    input_constructor=create_input,
                    custom_modules_hooks=self._custom_modules_hooks(),
                    as_strings=False, print_per_layer_stat=False, verbose=False,
                    backend="pytorch", backend_specific_config={"count_functional": False},
                )
            if macs is None or not math.isfinite(macs) or macs <= 0:
                raise RuntimeError("ptflops 未返回有效的整网 MACs")
            total_macs = int(round((macs + extra_macs[0]) * self.batch_size))
            total_params = sum(parameter.numel() for parameter in self.model.parameters())
            return {"total_macs": total_macs, "total_params": total_params}
        finally:
            for handle in handles:
                handle.remove()

    def print_report(self):
        """打印与 DSE 同单位的整体复杂度表，返回未作单位换算的计数。"""
        stats = self.profile()
        duration = self.n_samples / self.model.sample_rate
        print(f"Total Complexity (ptflops) · {type(self.model).__name__}")
        print(f"Input: [{self.batch_size}, {self.model.n_channels}, {self.n_samples}] "
              f"| duration={duration:.3f} s | target_count={self.target_count} "
              f"| max_sources={self.model.max_sources}")
        print(f"{'Module':24s} | {'MACs (G)':>10s} | {'Params (M)':>10s}")
        print(f"{'-' * 24}-+-{'-' * 10}-+-{'-' * 10}")
        print(f"{'Total':24s} | {stats['total_macs'] / 1e9:10.3f} | "
              f"{stats['total_params'] / 1e6:10.3f}\n")
        return stats
