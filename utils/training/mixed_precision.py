"""提供供训练循环显式调用的 FP32 与 CUDA BF16 自动混合精度上下文。"""

import torch


class TrainingPrecision:
    """校验训练设备与精度，并为每次模型前向创建独立的 autocast 上下文。"""

    def __init__(self, device: str | torch.device, precision: str = "fp32"):
        """指定模型所在设备及精度，默认 FP32。"""
        if precision not in ("fp32", "bf16-mixed"):
            raise ValueError("训练精度必须为 fp32 或 bf16-mixed")
        self.device = torch.device(device)
        self.precision = precision
        if precision == "bf16-mixed":
            if self.device.type != "cuda":
                raise ValueError("bf16-mixed 需要 CUDA 设备")
            if torch.version.cuda is None or not torch.cuda.is_available():
                raise RuntimeError("当前运行环境无法使用 CUDA")
            if self.device.index is not None and self.device.index >= torch.cuda.device_count():
                raise ValueError(f"CUDA 设备不存在：{self.device}")
            # NVIDIA GPU 从计算能力 8.0 起支持原生 BF16。
            if torch.cuda.get_device_capability(self.device)[0] < 8:
                raise RuntimeError(f"{self.device} 不支持原生 CUDA BF16")

    def autocast(self) -> torch.autocast:
        """创建前向上下文，退出后可将预测转换为 FP32 再计算波形损失。"""
        return torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.precision == "bf16-mixed",
        )
