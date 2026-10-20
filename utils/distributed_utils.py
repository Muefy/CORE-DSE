"""提供分布式进程初始化、状态查询和跨进程数值归约工具。"""

import os

import torch
import torch.distributed as dist


def init_distributed_mode(args):
    """读取启动器的进程环境变量并初始化 NCCL 进程组。"""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ['WORLD_SIZE'])
        args.gpu = int(os.environ['LOCAL_RANK'])
    elif 'SLURM_PROCID' in os.environ:
        args.rank = int(os.environ['SLURM_PROCID'])
        args.gpu = args.rank % torch.cuda.device_count()
    else:
        print('Not using distributed mode')
        args.distributed = False
        return

    args.distributed = True

    torch.cuda.set_device(args.gpu)
    args.dist_backend = 'nccl'
    print('| distributed init (rank {}): {}'.format(
        args.rank, args.dist_url), flush=True)
    dist.init_process_group(backend=args.dist_backend, init_method=args.dist_url,
                            world_size=args.world_size, rank=args.rank)
    dist.barrier()


def cleanup():
    """销毁已创建的分布式进程组。"""
    dist.destroy_process_group()


def is_dist_avail_and_initialized():
    """检查分布式通信是否可用且进程组已经初始化。"""
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True


def get_world_size():
    """返回分布式进程数，未初始化时返回 1。"""
    if not is_dist_avail_and_initialized():
        return 1
    return dist.get_world_size()


def get_rank():
    """返回当前进程编号，未初始化时返回 0。"""
    if not is_dist_avail_and_initialized():
        return 0
    return dist.get_rank()


def is_main_process():
    """判断当前进程是否为主进程。"""
    return get_rank() == 0


def reduce_value(value, average=True):
    """跨进程求和，并按需计算平均值。"""
    world_size = get_world_size()
    if world_size < 2:
        return value

    with torch.no_grad():
        dist.all_reduce(value)
        if average:
            value /= world_size

        return value
