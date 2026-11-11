"""从 evaluation 的显式共享资源读取权重并计算 NISQA 五维分数，不请求网络或用户缓存。"""

import copy
from pathlib import Path

import numpy as np
import torch

from utils.evaluation.nisqa_model import _NISQADIM, _get_librosa_melspec, _segment_specs


class LocalNISQA:
    """复用官方 nisqa.tar 对应的固定模型，输出五个有明确顺序的质量维度。"""

    def __init__(self, checkpoint_path, device="cpu"):
        """从指定本地文件加载官方参数，缺少资源或格式不兼容时立即失败。"""
        path = Path(checkpoint_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"NISQA 共享权重不存在：{path}")
        self.device = torch.device(device)
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("NISQA 评估设备只支持 cpu 或 cuda")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("NISQA 所选 CUDA 评估设备不可用")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or not {"args", "model_state_dict"} <= checkpoint.keys():
            raise ValueError("NISQA 权重必须包含官方 args 与 model_state_dict")
        self.args = copy.deepcopy(checkpoint["args"])
        # 模型构造包含随机初始化，加载前隔离该随机流，避免改变调用方状态。
        with torch.random.fork_rng(devices=[]):
            self.model = _NISQADIM(self.args)
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.model.to(self.device).eval()

    def __call__(self, audio, sample_rate):
        """按 TorchMetrics 1.8.2 特征定义评估单条完整音频，不截断或分段平均。"""
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 1 or audio.size == 0 or not np.isfinite(audio).all():
            raise ValueError("NISQA 需要非空、有限的单通道波形")
        spectrum = _get_librosa_melspec(audio[None, :], sample_rate, self.args)
        segments, windows = _segment_specs(torch.from_numpy(spectrum), self.args)
        with torch.inference_mode():
            score = self.model(segments.to(self.device), windows.expand(1).to(self.device))
        return score[0].detach().cpu().numpy()
