# Copyright (c) NXAI GmbH and its affiliates 2024
# Author: Maximilian Beck
# Licensed under the Apache License, Version 2.0
# Adapted from xlstm/experiments/lr_scheduler.py
# Source: https://github.com/NX-AI/xlstm

import math
from abc import abstractmethod
from torch.optim import lr_scheduler


class BaseLRScheduler(lr_scheduler._LRScheduler):
    """
    自定义学习率调度器的基类，继承自 PyTorch 的 _LRScheduler。
    提供了两个抽象方法 get_lr 和 reinitialize，必须在子类中实现。
    """

    def __init__(self, optimizer, last_epoch=-1):
        # 调用父类构造函数，初始化优化器和训练的轮次(last_epoch)
        super().__init__(optimizer, last_epoch)

    @abstractmethod
    def get_lr(self):
        """
        抽象方法：返回每个参数组的当前学习率。
        所有子类必须实现该方法。
        """
        raise NotImplementedError

    @abstractmethod
    def reinitialize(self, **kwargs) -> None:
        """
        抽象方法：重新初始化学习率调度器。
        例如：在重新开始训练时重置 warmup/decay 参数。
        """
        raise NotImplementedError


class LinearWarmupCosineAnnealingLR(BaseLRScheduler):
    """
    学习率调度器：线性预热 (Linear Warmup) + 余弦退火 (Cosine Annealing)

    调度逻辑：
    1. 前 warmup_steps：学习率从 0 线性增加到 max_lr。
    2. warmup_steps ~ decay_until_step：学习率按余弦函数从 max_lr 衰减到 min_lr。
    3. decay_until_step 之后：学习率固定为 min_lr。
    """

    def __init__(self, optimizer, warmup_steps, decay_until_step, max_lr, min_lr, last_epoch=-1):
        self.optimizer = optimizer  # 训练使用的优化器
        self.warmup_steps = warmup_steps  # 线性预热步数
        self.decay_until_step = decay_until_step  # 余弦退火结束的步数
        self.min_lr = min_lr  # 最小学习率
        self.max_lr = max_lr  # 最大学习率
        # 调用父类构造函数，完成基础初始化
        super().__init__(optimizer, last_epoch)

    @staticmethod
    def compute_lr(step, warmup_steps, decay_until_step, max_lr, min_lr):
        """
        静态方法：根据 step 计算当前学习率。

        参数：
        - step: 当前训练步数
        - warmup_steps: 预热步数
        - decay_until_step: 余弦退火结束步数
        - max_lr: 最大学习率
        - min_lr: 最小学习率
        """
        # (1) 线性预热阶段：学习率从 0 -> max_lr
        if step < warmup_steps:
            return max_lr * step / warmup_steps

        # (2) 超过退火步数：学习率固定为 min_lr
        if step > decay_until_step:
            return min_lr

        # (3) 余弦退火阶段：学习率从 max_lr 余弦衰减到 min_lr
        if warmup_steps <= step < decay_until_step:
            decay_ratio = (step - warmup_steps) / (decay_until_step - warmup_steps)
            assert 0.0 <= decay_ratio <= 1.0  # 退火比例必须在 [0,1]
            # 余弦公式：0.5 * (1 + cos(pi * t))，t ∈ [0,1]
            coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
            return min_lr + coeff * (max_lr - min_lr)

        # 默认返回 min_lr
        else:
            return min_lr

    def get_lr(self):
        """
        返回当前步数对应的学习率（对每个参数组都一样）。
        由 PyTorch 的优化器在每次 step() 时调用。
        """
        step = self.last_epoch  # last_epoch 表示当前迭代步数
        # 对于优化器中的每个参数组，返回计算好的学习率
        return (
            self.compute_lr(step, self.warmup_steps, self.decay_until_step, self.max_lr, self.min_lr)
            for _ in self.optimizer.param_groups
        )
