"""按指定逐对源损失求解排列不变匹配，并返回对齐后的预测波形。"""

import itertools

import torch
from torch import nn


def match_sources(prediction, reference, loss_function):
    """为单条mixture的 [S,T] 波形寻找平均损失最小的源排列。"""
    if prediction.shape != reference.shape or prediction.ndim != 2:
        raise ValueError("PIT 的单条预测和参考必须均为 [S,T] 且形状一致")
    source_count = reference.shape[0]
    if not 1 <= source_count <= 5:
        raise ValueError("首版 PIT 支持每条mixture 1～5 个已知监督源")
    costs = torch.stack([
        torch.stack([
            loss_function(prediction[p:p + 1], reference[r:r + 1]).mean()
            for r in range(source_count)
        ]) for p in range(source_count)
    ])
    if not torch.isfinite(costs).all():
        raise ValueError("PIT 的逐对源损失包含 NaN 或 Inf")
    permutations = torch.tensor(
        list(itertools.permutations(range(source_count))), device=prediction.device,
    )
    reference_indices = torch.arange(source_count, device=prediction.device)
    permutation_costs = costs[permutations, reference_indices].mean(dim=-1)
    best = permutation_costs.detach().argmin()
    permutation = permutations[best]
    return permutation_costs[best], prediction[permutation], permutation


class PITLoss(nn.Module):
    """将标量单路损失包装为batch级排列不变分离损失。"""

    def __init__(self, loss_function, reduction="mean"):
        """指定参与排列匹配的损失及batch归约方式。"""
        super().__init__()
        if reduction not in {"none", "mean", "sum"}:
            raise ValueError("reduction 必须为 none、mean 或 sum")
        self.loss_function = loss_function
        self.reduction = reduction

    def forward(self, prediction, reference, return_est=False):
        """计算 [B,S,T] 波形的 PIT，可一并返回对齐预测。"""
        if prediction.shape != reference.shape or prediction.ndim != 3:
            raise ValueError("PITLoss 输入必须均为 [B,S,T] 且形状一致")
        results = [match_sources(pred, ref, self.loss_function)
                   for pred, ref in zip(prediction, reference)]
        values = torch.stack([result[0] for result in results])
        loss = values if self.reduction == "none" else (
            values.mean() if self.reduction == "mean" else values.sum()
        )
        if return_est:
            return loss, torch.stack([result[1] for result in results])
        return loss
