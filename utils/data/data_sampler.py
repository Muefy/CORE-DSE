"""按监督目标数和 global batch size 规划训练抽样，支持跨 epoch 覆盖和无补齐验证切分。"""

import hashlib
import random
from collections import defaultdict
from math import gcd
from numbers import Integral

from torch.utils.data import Sampler

from utils.data.data_contract import get_dataset_target_counts


def _integer(value, field, minimum=1):
    """拒绝被 int() 静默截断的采样参数，保持批量和分布式坐标含义明确。"""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{field} 必须为不小于 {minimum} 的整数")
    return int(value)


class GlobalBatchSampler(Sampler):
    """生成各 rank 的micro-batch，同一步的global batch size 始终具有相同监督目标数。"""

    def __init__(
        self,
        dataset,
        global_batch_size,
        micro_batch_size,
        rank=0,
        world_size=1,
        samples_per_epoch=10000,
        seed=10,
        *,
        cover_all_samples=False,
    ):
        """验证 batch 可整除性，并按固定目标数量配额规划每轮更新数。"""
        self.dataset = dataset
        self.global_batch_size = _integer(global_batch_size, "global_batch_size")
        self.micro_batch_size = _integer(micro_batch_size, "micro_batch_size")
        self.rank = _integer(rank, "rank", minimum=0)
        self.world_size = _integer(world_size, "world_size")
        self.seed = _integer(seed, "seed", minimum=0)
        self.epoch = 0
        if min(self.global_batch_size, self.micro_batch_size, self.world_size) <= 0:
            raise ValueError("global_batch_size、micro_batch_size 和 world_size 必须为正数")
        if not 0 <= self.rank < self.world_size:
            raise ValueError("rank 超出 world_size 范围")
        divisor = self.micro_batch_size * self.world_size
        if self.global_batch_size % divisor:
            raise ValueError("global_batch_size 必须能被 world_size × micro_batch_size 整除")
        self.accumulation_steps = self.global_batch_size // divisor
        self.selected_count = len(dataset) if samples_per_epoch is None else _integer(samples_per_epoch, "samples_per_epoch")
        if not 0 < self.selected_count <= len(dataset):
            raise ValueError(f"每轮抽样数必须处于 [1,{len(dataset)}]，当前为 {self.selected_count}")
        counts = get_dataset_target_counts(dataset)
        self.groups = defaultdict(list)
        for index, count in enumerate(counts):
            if int(count) != count or int(count) <= 0:
                raise ValueError(f"第 {index} 条样本的监督目标数不合法：{count}")
            self.groups[int(count)].append(index)
        if cover_all_samples and len(self.groups) != 1:
            raise ValueError("跨 epoch 覆盖采样要求所有训练样本的监督目标数一致")
        self.cover_all_samples = cover_all_samples
        self.random_rule_version = 2 if cover_all_samples else 1
        # 固定目标数量配额避免每轮随机分组的尾数改变optimizer step总数。
        self.quotas = {
            count: self.selected_count * len(indices) // len(dataset)
            for count, indices in self.groups.items()
        }
        remaining = self.selected_count - sum(self.quotas.values())
        order = sorted(
            self.groups,
            key=lambda count: (-(self.selected_count * len(self.groups[count]) % len(dataset)), count),
        )
        for count in order[:remaining]:
            self.quotas[count] += 1
        self.updates_per_epoch = sum(quota // self.global_batch_size for quota in self.quotas.values())
        self.dropped_count = self.selected_count - self.updates_per_epoch * self.global_batch_size
        if self.updates_per_epoch == 0:
            raise ValueError("按监督目标数分组后没有完整global batch size，请增加样本数或减小 batch")
        self._batches = []
        self.set_epoch(0)

    def _coverage_indices(self, group):
        """从完整训练集的随机排列中循环取本轮索引。"""
        size = len(group)
        used = self.updates_per_epoch * self.global_batch_size
        # 只有 epoch 起点与整组覆盖边界重合时才重排，以免遗漏尾部样本。
        epochs_per_shuffle = size // gcd(size, used)
        cycle, offset = divmod(max(0, self.epoch - 1), epochs_per_shuffle)
        token = f"{self.seed}:{cycle}:global_batch_coverage_v2".encode("utf-8")
        seed = int.from_bytes(hashlib.blake2b(token, digest_size=8).digest(), "little")
        order = random.Random(seed).sample(group, size)
        start = (offset * used) % size
        stop = start + used
        return order[start:stop] + order[:max(0, stop - size)]

    def set_epoch(self, epoch):
        """使用独立随机流重建global batch，再切分为各 rank 的累积micro-batch。"""
        self.epoch = _integer(epoch, "epoch", minimum=0)
        token = f"{self.seed}:{self.epoch}:global_batch_v1".encode("utf-8")
        stream_seed = int.from_bytes(hashlib.blake2b(token, digest_size=8).digest(), "little")
        rng = random.Random(stream_seed)
        global_batches = []
        for count in sorted(self.groups):
            if self.cover_all_samples:
                indices = self._coverage_indices(self.groups[count])
            else:
                indices = rng.sample(self.groups[count], self.quotas[count])
            stop = len(indices) - len(indices) % self.global_batch_size
            global_batches.extend(
                indices[start:start + self.global_batch_size]
                for start in range(0, stop, self.global_batch_size)
            )
        rng.shuffle(global_batches)
        self._batches = []
        for batch in global_batches:
            for accumulation in range(self.accumulation_steps):
                start = (accumulation * self.world_size + self.rank) * self.micro_batch_size
                self._batches.append(batch[start:start + self.micro_batch_size])
        if hasattr(self.dataset, "set_epoch"):
            self.dataset.set_epoch(self.epoch)

    def state_dict(self):
        """保存可重建本轮数据计划的种子、epoch 与规则版本。"""
        return {"seed": self.seed, "epoch": self.epoch, "random_rule_version": self.random_rule_version}

    def load_state_dict(self, state):
        """校验采样随机规则后恢复本轮数据计划。"""
        if state.get("seed") != self.seed or state.get("random_rule_version") != self.random_rule_version:
            raise ValueError("采样器的 seed 或随机规则与断点不一致")
        self.set_epoch(state["epoch"])

    def __iter__(self):
        """逐个返回当前 rank 应读取的micro-batch索引。"""
        return iter(self._batches)

    def __len__(self):
        """返回micro-step 数，optimizer step 数另由 updates_per_epoch 提供。"""
        return len(self._batches)


class ValidationSampler(Sampler):
    """将验证集无重复且不补齐地分配到各 rank，允许部分 rank 没有样本。"""

    def __init__(self, dataset, rank=0, world_size=1):
        """校验分布式坐标并保留验证数据集引用。"""
        self.dataset = dataset
        self.rank = _integer(rank, "rank", minimum=0)
        self.world_size = _integer(world_size, "world_size")
        if self.world_size <= 0 or not 0 <= self.rank < self.world_size:
            raise ValueError("验证 sampler 的 rank 或 world_size 不合法")

    def __iter__(self):
        """返回本 rank 的稳定步进索引，避免补齐造成重复样本。"""
        return iter(range(self.rank, len(self.dataset), self.world_size))

    def __len__(self):
        """返回当前 rank 的真实样本数。"""
        return len(range(self.rank, len(self.dataset), self.world_size))


class ValidationBatchSampler(Sampler):
    """按监督目标数形成validation batch，各组分别切分 rank 且不补齐或丢弃。"""

    def __init__(self, dataset, batch_size, rank=0, world_size=1):
        """在每个目标数量组内无重复分配样本，允许某些 rank 没有任何batch。"""
        self.dataset = dataset
        self.batch_size = _integer(batch_size, "batch_size")
        self.rank = _integer(rank, "rank", minimum=0)
        self.world_size = _integer(world_size, "world_size")
        if self.batch_size <= 0 or self.world_size <= 0 or not 0 <= self.rank < self.world_size:
            raise ValueError("验证 batch_size、rank 或 world_size 不合法")
        counts = get_dataset_target_counts(dataset)
        groups = defaultdict(list)
        for index, count in enumerate(counts):
            if int(count) != count or int(count) <= 0:
                raise ValueError(f"第 {index} 条样本的监督目标数不合法：{count}")
            groups[int(count)].append(index)
        self._batches = []
        for count in sorted(groups):
            indices = groups[count][self.rank::self.world_size]
            self._batches.extend(
                indices[start:start + self.batch_size]
                for start in range(0, len(indices), self.batch_size)
            )
        self.sample_count = sum(len(batch) for batch in self._batches)

    def __iter__(self):
        """逐批返回本 rank 的验证索引，保留每组的末尾不足batch。"""
        return iter(self._batches)

    def __len__(self):
        """返回验证micro-step 数，真实样本数由 sample_count 提供。"""
        return len(self._batches)
