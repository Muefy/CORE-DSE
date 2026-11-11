"""封装分布式统计、主进程文件操作及验证前的状态同步。"""

import torch
import torch.distributed as dist


def distributed_active():
    """判断当前进程是否已加入分布式进程组。"""
    return dist.is_available() and dist.is_initialized()


def gather_objects(value):
    """收集各 rank 的普通 Python 状态或无计算图指标。"""
    if not distributed_active():
        return [value]
    results = [None] * dist.get_world_size()
    dist.all_gather_object(results, value)
    return results


def rank_zero_call(function):
    """仅主 rank 执行文件操作，并向所有 rank 传播返回值或错误。"""
    result = [None]
    if not distributed_active() or dist.get_rank() == 0:
        try:
            result[0] = {"value": function(), "error": None}
        except Exception as error:
            result[0] = {"value": None, "error": f"{type(error).__name__}: {error}"}
    if distributed_active():
        dist.broadcast_object_list(result, src=0)
    if result[0]["error"]:
        raise RuntimeError(result[0]["error"])
    return result[0]["value"]


def require_finite(value, device, context):
    """在反向传播前共同检查有限值，避免单个 rank 提前退出造成等待。"""
    invalid = torch.tensor(int(not bool(torch.isfinite(value).all())), device=device)
    if distributed_active():
        dist.all_reduce(invalid, op=dist.ReduceOp.MAX)
    if invalid.item():
        raise FloatingPointError(f"存在非有限值：{context}")


def synchronize_buffers(module):
    """在不等长验证开始前一次性同步主 rank 的模型缓冲区。"""
    if distributed_active():
        for buffer in module.buffers():
            dist.broadcast(buffer, src=0)
