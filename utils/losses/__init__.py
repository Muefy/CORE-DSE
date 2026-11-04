"""汇集可由训练入口直接导入的独立损失函数。"""

from .loss_hybrid_legacy import HybridLoss
from .loss_si_snr import SISNRLoss
from .loss_si_sdr import SISDRLoss
from .loss_stft import STFTLoss
from .loss_multi_resolution_stft import MultiResolutionSTFTLoss
from .loss_pit import PITLoss

__all__ = ["HybridLoss", "SISNRLoss", "SISDRLoss", "STFTLoss",
           "MultiResolutionSTFTLoss", "PITLoss"]
