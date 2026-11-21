"""按有限批量执行推理，隔离单条异常并在显存不足时缩小批次。"""

from collections import defaultdict

import torch


def isolated_batches(items, calculate, batch_size):
    """保持输入顺序执行批次，失败时二分，最终逐条返回结果或异常。"""
    values = list(items)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("评估批量必须为正整数")

    def run(batch):
        """递归隔离无法共同计算的输入，保留其他样本的成功结果。"""
        try:
            result = list(calculate(batch))
            if len(result) != len(batch):
                raise RuntimeError("批量推理返回数量与输入不一致")
            return result
        except Exception as error:
            error.__traceback__ = None
            if isinstance(error, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
            if len(batch) == 1:
                return [error]
            middle = len(batch) // 2
            return run(batch[:middle]) + run(batch[middle:])

    return [result for start in range(0, len(values), batch_size)
            for result in run(values[start:start + batch_size])]


def equal_length_batches(waveforms, calculate, batch_size):
    """仅合并严格等长的波形，避免补零改变无长度掩码的模型分数。"""
    groups, results = defaultdict(list), [None] * len(waveforms)
    for index, waveform in enumerate(waveforms):
        groups[len(waveform)].append((index, waveform))
    for entries in groups.values():
        values = isolated_batches([waveform for _, waveform in entries], calculate, batch_size)
        for (index, _), value in zip(entries, values):
            results[index] = value
    return results
