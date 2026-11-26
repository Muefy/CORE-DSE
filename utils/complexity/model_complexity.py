"""统一 DSE 网络层的 MACs 口径，补充归一化、SiLU 和自定义函数运算。

归一化与追加运算在 ptflops 汇总之外累计，避免父模块覆盖或共享路径重复计数。
"""

import math

import torch
from torch import nn


def _zero_macs_hook(module, inputs, output):
    """由外部累计器接管该层计算量，保留 ptflops 的参数识别。"""
    del module, inputs, output


def _normalization_macs(module, inputs, output):
    """与 BSS 一致，按是否使用仿射参数统计 LN 和 GN。"""
    del output
    affine = getattr(module, "affine", getattr(module, "elementwise_affine", False))
    return int(inputs[0].numel() * (2 if affine else 1))


def _activation_macs(module, inputs, output):
    """沿用 BSS 的逐元素计数约定统计 SiLU。"""
    del module, inputs
    return int(output.numel())


def linear_group_macs(module, inputs, output):
    """按实际调用统计分组全频线性映射及其偏置。"""
    del inputs
    return int(output.numel() * (module.in_features + int(module.bias is not None)))


def profile_module_macs(
    module,
    input_res,
    *,
    custom_modules_hooks=None,
    additional_macs_hooks=None,
    **kwargs,
):
    """在统计副本上补齐实际调用的网络运算，返回 MACs 和唯一可训练参数量。"""
    try:
        from ptflops import get_model_complexity_info
    except ImportError as error:
        raise ImportError("复杂度统计需要安装 ptflops") from error

    hooks = dict(custom_modules_hooks or {})
    additional = dict(additional_macs_hooks or {})
    for child in module.modules():
        if isinstance(child, (nn.LayerNorm, nn.GroupNorm)):
            hooks[type(child)] = _zero_macs_hook
            additional[type(child)] = _normalization_macs
        elif isinstance(child, nn.SiLU):
            hooks[type(child)] = _zero_macs_hook
            additional[type(child)] = _activation_macs

    extra_macs = 0
    handles = []

    def count_additional(child, inputs, output):
        """在模块树之外按每次前向累加，避免共享层被重复汇总。"""
        nonlocal extra_macs
        extra_macs += int(additional[type(child)](child, inputs, output))

    kwargs.setdefault("as_strings", False)
    kwargs.setdefault("print_per_layer_stat", False)
    kwargs.setdefault("verbose", False)
    kwargs.setdefault("backend", "pytorch")
    kwargs.setdefault("backend_specific_config", {"count_functional": False})
    try:
        for child in module.modules():
            if type(child) in additional:
                handles.append(child.register_forward_hook(count_additional))
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            macs, _ = get_model_complexity_info(
                module, input_res, custom_modules_hooks=hooks, **kwargs
            )
        if macs is None or not math.isfinite(macs):
            raise RuntimeError("ptflops 未返回有效的模块 MACs")
        params = sum(p.numel() for p in module.parameters() if p.requires_grad)
        return int(round(macs + extra_macs)), params
    finally:
        for handle in handles:
            handle.remove()
