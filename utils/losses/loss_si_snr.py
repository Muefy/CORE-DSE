"""提供标准零均值负 SI-SNR，与旧 HybridLoss 中的时域项分开管理。"""

from .loss_si_sdr import SISDRLoss


class SISNRLoss(SISDRLoss):
    """计算零均值参考投影定义下的标准负 SI-SNR。"""

    def __init__(self, eps=1e-8, reduction="mean"):
        """配置数值稳定项及逐条或均值输出。"""
        super().__init__(eps=eps, zero_mean=True, reduction=reduction)
