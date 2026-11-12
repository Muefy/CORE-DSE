"""为模型复杂度自检提供通用计数和表格排版。"""

import copy

import torch
from torch import nn


def profile_module(
    module: nn.Module,
    input_res: tuple[int, ...],
    batch_size: int,
    custom_modules_hooks: dict | None = None,
) -> tuple[int, int]:
    """使用 ptflops 测量模块，并按批量大小换算 MACs。"""
    try:
        from ptflops import get_model_complexity_info
    except ImportError as error:
        raise ImportError("复杂度统计需要安装 ptflops") from error

    profiled_module = copy.deepcopy(module).cpu().eval()
    hooks = {} if custom_modules_hooks is None else custom_modules_hooks
    with torch.no_grad():
        macs, params = get_model_complexity_info(
            profiled_module,
            input_res,
            custom_modules_hooks=hooks,
            as_strings=False,
            print_per_layer_stat=False,
            verbose=False,
            backend_specific_config={"count_functional": False},
        )
    return int(macs * batch_size), int(params)


def count_trainable_parameters(module: nn.Module) -> int:
    """返回模块去重后的可训练参数量。"""
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


_COUNT_COLUMNS = (("MACs (G)", 10), ("Params (M)", 10))


def _print_table(title, columns, rows):
    """统一左对齐行名、右对齐统计值。"""
    widths = [
        max(minimum, len(heading), *(len(row[index]) for row in rows))
        for index, (heading, minimum) in enumerate(columns)
    ]

    def format_row(row):
        """按列宽补齐一行。"""
        label, *values = row
        return " | ".join([
            label.ljust(widths[0]),
            *(value.rjust(width) for value, width in zip(values, widths[1:])),
        ])

    header = format_row([heading for heading, _ in columns])
    rule = "-+-".join("-" * width for width in widths)
    print("\n".join([title, header, rule, *(format_row(row) for row in rows), ""]))


def _format_count(value, scale):
    """按指定单位保留三位小数，缺失统计显示为 N/A。"""
    return "N/A" if value is None else f"{value / scale:.3f}"


def _format_share(value, total):
    """按未舍入的统计值计算占比。"""
    return "N/A" if value is None or not total else f"{value / total:.1%}"


def print_complexity_table(title, stats, rows, *, total_key):
    """打印各模块的 MACs、参数量及其相对于指定小计或总计的占比。"""
    total_macs = stats[f"{total_key}_macs"]
    total_params = stats[f"{total_key}_params"]
    formatted = []
    for label, key in rows:
        macs = stats.get(f"{key}_macs")
        params = stats.get(f"{key}_params")
        if macs is None and params is None:
            raise KeyError(f"缺少模块 {key} 的复杂度统计")
        formatted.append((
            label,
            _format_count(macs, 1e9),
            _format_count(params, 1e6),
            _format_share(macs, total_macs),
            _format_share(params, total_params),
        ))
    columns = (
        ("Module", 24),
        *_COUNT_COLUMNS,
        ("MACs (%)", 10),
        ("Params (%)", 10),
    )
    _print_table(title, columns, formatted)


def print_complexity_comparison(title, methods):
    """用相同列宽比较不同统计方法的 MACs 和参数量。"""
    rows = [
        (label, _format_count(macs, 1e9), _format_count(params, 1e6))
        for label, macs, params in methods
    ]
    columns = (("Method", 24), *_COUNT_COLUMNS)
    _print_table(title, columns, rows)
