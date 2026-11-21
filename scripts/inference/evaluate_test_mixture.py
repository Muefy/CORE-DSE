"""按合成记录或显式多 ASR、批量配置补跑已发布测试集的混合评估。"""

import json
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from data.runtime.synthesis_args import DEFAULT_MIXTURE_EVAL_MIN_FREE_VRAM_GIB
from utils.evaluation.mixture_evaluation import evaluate_test_mixture


args = {
    "dataset_root": None,  # 已发布的新格式合成数据集根目录。
    "min_free_vram_gib": None,  # None 沿用合成配置，单位为 GiB。
    "resource_root": None,  # None 沿用合成配置，未设时使用项目共享评估权重。
    "asr": None,  # None 沿用合成配置；可用 models 列表选择 whisper、qwen。
    "metric_batch_size": None,  # None 沿用合成配置的神经指标分块大小。
}


def main(dataset_root=None, *, min_free_vram_gib=None, resource_root=None, asr=None, metric_batch_size=None):
    """从合成记录获取测试集音频规格并独立启动评估。"""
    if dataset_root is None:
        raise ValueError("请在 args 中指定 dataset_root")
    root = Path(dataset_root).expanduser().resolve()
    record = json.loads((root / "generation_info.json").read_text(encoding="utf-8"))
    if record.get("status") != "completed" or "test" not in record.get("completed_counts", {}):
        raise ValueError(f"数据集尚未完成合成，或缺少 test 划分：{root}")
    settings = record["args"]
    channels = len(record["arrays"]["test"]["microphone_positions_m"])
    threshold = min_free_vram_gib
    if threshold is None:
        threshold = settings.get("mixture_eval_min_free_vram_gib", DEFAULT_MIXTURE_EVAL_MIN_FREE_VRAM_GIB)
    resources = resource_root or settings.get("mixture_eval_resource_root") or CODE_ROOT / "utils" / "evaluation" / "pretrained"
    result = evaluate_test_mixture(root, sample_rate=settings["sample_rate"], num_channels=channels,
                                   resource_root=resources, min_free_vram_gib=threshold,
                                   asr=settings.get("mixture_eval_asr") if asr is None else asr,
                                   metric_batch_size=settings.get("mixture_eval_metric_batch_size", 8)
                                   if metric_batch_size is None else metric_batch_size)
    if result["status"] == "failed":
        raise RuntimeError(result["error"])
    return result


if __name__ == "__main__":
    main(**args)
