"""根据真实optimizer step 数配置优化器、预热余弦及 Plateau 调度。"""

import math

import torch


def create_optimizer(parameters, settings):
    """显式选择 Adam 或 AdamW 并校验构造参数。"""
    settings = dict(settings)
    name = settings.pop("type")
    if name not in {"Adam", "AdamW"}:
        raise ValueError(f"不支持的优化器：{name}")
    for key in ("lr", "eps", "weight_decay"):
        value = settings.get(key, {"weight_decay": 0.0, "eps": 1e-8}.get(key))
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (key != "weight_decay" and value == 0):
            raise ValueError(f"optimizer.{key} 必须是有效有限数值")
    for key in ("amsgrad", "maximize", "capturable", "differentiable", "foreach", "fused"):
        if key in settings and type(settings[key]) is not bool and not (key in {"foreach", "fused"} and settings[key] is None):
            raise ValueError(f"optimizer.{key} 必须为布尔值或该参数允许的None")
    betas = settings.get("betas", (0.9, 0.999))
    if len(betas) != 2 or any(type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value < 1 for value in betas):
        raise ValueError("optimizer.betas 必须包含两个[0,1)有限数值")
    return getattr(torch.optim, name)(parameters, **settings)


class OptimizerScheduler:
    """按真实更新数管理学习率，并保存可恢复的调度定义与进度。"""

    def __init__(self, optimizer, settings, total_updates):
        """根据总optimizer step数初始化调度及首个更新的学习率。"""
        self.optimizer = optimizer
        self.settings = dict(settings)
        if type(total_updates) is not int or total_updates < 1:
            raise ValueError("total_updates 必须为正整数")
        self.total_updates = total_updates
        self.completed_updates = 0
        self.name = self.settings["type"]
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]
        if type(self.settings["min_lr"]) not in (int, float):
            raise ValueError("min_lr 必须为有限实数")
        self.min_lr = float(self.settings["min_lr"])
        self.plateau = None
        if not math.isfinite(self.min_lr) or not 0 <= self.min_lr <= min(self.base_lrs):
            raise ValueError("更新总数或最低学习率无效")
        if self.name == "warmup_cosine":
            if type(self.settings["warmup_ratio"]) not in (int, float):
                raise ValueError("warmup_ratio 必须为有限实数")
            ratio = float(self.settings["warmup_ratio"])
            if not 0 <= ratio < 1:
                raise ValueError("warmup_ratio 必须位于 [0,1)")
            self.warmup_updates = min(
                self.total_updates - 1, max(1, int(self.total_updates * ratio))
            ) if ratio else 0
            self._apply_next_lr()
        elif self.name == "plateau":
            for key, default in (("factor", 0.1), ("threshold", 1e-4), ("eps", 1e-8)):
                value = settings.get(key, default)
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"scheduler.{key} 必须为非负有限实数")
            for key in ("patience", "cooldown"):
                if type(settings.get(key, 0)) is not int or settings.get(key, 0) < 0:
                    raise ValueError(f"scheduler.{key} 必须为非负整数")
            options = {key: value for key, value in settings.items()
                       if key not in {"type", "min_lr"}}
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
