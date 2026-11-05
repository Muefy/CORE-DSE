"""校验监督目标数量及数据集目标数量表，区分监督目标与场景说话人。"""

from collections.abc import Mapping
from numbers import Integral


def _positive_integer(value, field):
    """校验监督数量为正整数，拒绝布尔值、空值和小数。"""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{field} 必须为正整数，当前为 {value!r}")
    return int(value)


def get_target_count(mapping, required=True):
    """读取规范的 target_count，允许明确声明不需要此字段的调用方缺省。"""
    if not isinstance(mapping, Mapping):
        raise TypeError("监督数量必须从字典或映射中读取")
    if "target_count" not in mapping:
        if required:
            raise ValueError("必须提供正整数 target_count")
        return None
    return _positive_integer(mapping["target_count"], "target_count")


def get_dataset_target_counts(dataset):
    """读取与完整样本表等长的规范 target_counts，并逐项检查正整数。"""
    raw = getattr(dataset, "target_counts", None)
    if isinstance(raw, (str, bytes, Mapping)):
        raise ValueError("Dataset 必须提供 target_counts 列表")
    try:
        values = list(raw)
    except TypeError as error:
        raise ValueError("Dataset 必须提供 target_counts 列表") from error
    if len(values) != len(dataset):
        raise ValueError("Dataset 的 target_counts 必须与完整样本表等长")
    return [_positive_integer(value, f"target_counts[{index}]")
            for index, value in enumerate(values)]
