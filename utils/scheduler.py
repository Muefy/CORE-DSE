"""提供线性预热与余弦退火学习率调度器。"""

# Copyright (c) NXAI GmbH and its affiliates 2024
# Author: Maximilian Beck
# Licensed under the Apache License, Version 2.0
# Adapted from xlstm/experiments/lr_scheduler.py
# Source: https://github.com/NX-AI/xlstm

import math
from abc import abstractmethod
from torch.optim import lr_scheduler


class BaseLRScheduler(lr_scheduler._LRScheduler):
    """定义学习率查询与调度参数重新初始化接口。"""

    def __init__(self, optimizer, last_epoch=-1):
        super().__init__(optimizer, last_epoch)

    @abstractmethod
    def get_lr(self):
        """返回各参数组的当前学习率，由子类实现。"""
        raise NotImplementedError

    @abstractmethod
    def reinitialize(self, **kwargs) -> None:
        """重新设置调度参数，由子类实现。"""
        raise NotImplementedError


class LinearWarmupCosineAnnealingLR(BaseLRScheduler):
    """先线性预热到 max_lr，再余弦衰减至 min_lr，之后保持不变。"""

    def __init__(self, optimizer, warmup_steps, decay_until_step, max_lr, min_lr, last_epoch=-1):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.decay_until_step = decay_until_step
        self.min_lr = min_lr
        self.max_lr = max_lr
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
        if step < warmup_steps:
            return max_lr * step / warmup_steps

        if step > decay_until_step:
            return min_lr

        if warmup_steps <= step < decay_until_step:
            decay_ratio = (step - warmup_steps) / (decay_until_step - warmup_steps)
            assert 0.0 <= decay_ratio <= 1.0
            coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
            return min_lr + coeff * (max_lr - min_lr)

        else:
            return min_lr

    def get_lr(self):
        """返回当前训练步对应的各参数组学习率。"""
        step = self.last_epoch  # 调度器按训练步更新，last_epoch 在此表示步数。
        return (
            self.compute_lr(step, self.warmup_steps, self.decay_until_step, self.max_lr, self.min_lr)
            for _ in self.optimizer.param_groups
        )
