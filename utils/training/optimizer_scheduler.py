"""根据真实optimizer step 数配置优化器、预热余弦及 Plateau 调度。"""

import math

import torch


def create_optimizer(parameters, settings):
    """显式选择 Adam 或 AdamW 并校验构造参数。"""
    settings = dict(settings)
    name = settings.pop("type")
    if name not in {"Adam", "AdamW"}:
        raise ValueError(f"不支持的优化器：{name}")
    return getattr(torch.optim, name)(parameters, **settings)


class OptimizerScheduler:
    """按真实更新数管理学习率，并保存可恢复的调度定义与进度。"""

    def __init__(self, optimizer, settings, total_updates):
        """根据总optimizer step数初始化调度及首个更新的学习率。"""
        self.optimizer = optimizer
        self.settings = dict(settings)
        self.total_updates = int(total_updates)
        self.completed_updates = 0
        self.name = self.settings["type"]
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]
        self.min_lr = float(self.settings["min_lr"])
        self.plateau = None
        if self.total_updates < 1 or not 0 <= self.min_lr <= min(self.base_lrs):
            raise ValueError("更新总数或最低学习率无效")
        if self.name == "warmup_cosine":
            ratio = float(self.settings["warmup_ratio"])
            if not 0 <= ratio < 1:
                raise ValueError("warmup_ratio 必须位于 [0,1)")
            self.warmup_updates = min(
                self.total_updates - 1, max(1, int(self.total_updates * ratio))
            ) if ratio else 0
            self._apply_next_lr()
        elif self.name == "plateau":
            options = {key: value for key, value in settings.items()
                       if key not in {"type", "warmup_ratio", "min_lr"}}
            self.plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", min_lr=self.min_lr, **options
            )
        else:
            raise ValueError(f"不支持的学习率调度：{self.name}")

    def _apply_next_lr(self):
        """设置下一次optimizer step所用学习率，末次更新到达最低值。"""
        update = min(self.completed_updates + 1, self.total_updates)
        for group, peak in zip(self.optimizer.param_groups, self.base_lrs):
            if self.warmup_updates and update <= self.warmup_updates:
                value = peak * update / self.warmup_updates
            elif self.total_updates == 1:
                value = peak
            else:
                if self.warmup_updates:
                    progress = (update - self.warmup_updates) / (self.total_updates - self.warmup_updates)
                else:
                    progress = (update - 1) / (self.total_updates - 1)
                value = self.min_lr + (peak - self.min_lr) * (1 + math.cos(math.pi * progress)) / 2
            group["lr"] = value

    def step_update(self):
        """在一次优化器更新完成后推进更新计数。"""
        self.completed_updates += 1
        if self.name == "warmup_cosine":
            self._apply_next_lr()

    def step_epoch(self, validation_loss):
        """仅在完整验证结束后推进 Plateau 调度。"""
        if self.plateau is not None:
            self.plateau.step(validation_loss)

    def state_dict(self):
        """保存调度定义、初始学习率及已完成更新数。"""
        return {
            "settings": self.settings, "total_updates": self.total_updates,
            "completed_updates": self.completed_updates, "base_lrs": self.base_lrs,
            "plateau": self.plateau.state_dict() if self.plateau is not None else None,
        }

    def load_state_dict(self, state):
        """校验原调度定义并恢复当前学习率进度。"""
        if state["settings"] != self.settings or state["total_updates"] != self.total_updates:
            raise ValueError("调度定义已改变，请新建实验")
        self.completed_updates = state["completed_updates"]
        self.base_lrs = state["base_lrs"]
        if self.plateau is not None:
            self.plateau.load_state_dict(state["plateau"])
        else:
            self._apply_next_lr()
