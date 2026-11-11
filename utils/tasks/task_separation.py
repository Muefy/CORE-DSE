"""适配固定或已知变目标数的盲分离模型，并使用当前损失执行 PIT。"""

import inspect

import torch

from utils.data.data_contract import get_target_count
from utils.losses.loss_pit import match_targets
from .task_base import TaskBase


class SeparationTask(TaskBase):
    """管理多路波形输出和按损失确定的排列不变匹配。"""

    def __init__(self, model, loss=None):
        """检查模型是否显式接受可按关键字传入的已知监督目标数。"""
        super().__init__(model, loss)
        try:
            parameter = inspect.signature(model.forward).parameters.get("target_count")
        except (TypeError, ValueError) as error:
            raise ValueError("无法读取模型 forward 签名，请提供具有明确 Python 接口的模型适配器") from error
        if parameter is not None and parameter.kind not in {
            inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY,
        }:
            raise ValueError(
                "模型 forward 的 target_count 必须是支持关键字传入的显式参数，"
                "不支持仅限位置参数或可变参数"
            )
        self.accepts_target_count = parameter is not None

    def forward(self, batch):
        """必要时传入当前batch的已知目标数，保留实际输出供严格校验。"""
        mixture = self._validate_batch_audio(batch)
        target_count = get_target_count(batch) if self.accepts_target_count or batch.get("target_count") is not None else None
        if self.accepts_target_count:
            return self._as_waveforms(self.model(mixture, target_count=target_count))
        return self._as_waveforms(self.model(mixture))

    def objective(self, prediction, batch):
        """按有效片段匹配各目标，返回逐mixture损失及同一排列的完整预测。"""
        reference, lengths = self._check_prediction(prediction, batch)
        losses, aligned = [], []
        for index, length in enumerate(lengths):
            try:
                loss, _, permutation = match_targets(
                    prediction[index, :, :length], reference[index, :, :length],
                    self.loss_function,
                )
            except (RuntimeError, ValueError) as error:
                raise ValueError(f"PIT 匹配失败：{batch['sample_id'][index]}：{error}") from error
            losses.append(loss)
            aligned.append(prediction[index, permutation])
        return torch.stack(losses), torch.stack(aligned)
