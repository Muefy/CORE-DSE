"""复用分离实验的音频和配对，按 ASR 列表补算百分数指标及逐模型转录。"""

import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from utils.evaluation.supplemental_evaluation import supplement_evaluation


args = {
    "dataset_dir": (
        "/data/ssd1/yifei.yang/EXP_Results/SimMC/Easy_2D_ArrayA/"
        "FTJNF_2026-11-17-17h39m40s/inference/best_model_epoch_250_outputs/Easy_2D_ArrayA"
    ),  # 包含 run.json 和 model_output 的已完成测试集目录。
    "resource_root": str(CODE_ROOT / "utils/evaluation/pretrained"),  # 补评本地权重目录。
    "device": "cpu",  # 指标计算设备，可设为 cpu 或 cuda。
    "cpu_threads": 4,  # 指标计算使用的 CPU 线程数。
    "checkpoint_samples": 10,  # 每计算多少条混合样本保存一次补评进度。
    "limit": None,  # 正整数只试算前若干条并返回状态，None 执行全量补评。
    "include_cer": False,  # 是否同时补算字符错误率。
    "metric_batch_size": 8,  # 每个评估批次最多处理的样本数。
    "asr": {
        "models": ["whisper", "qwen"],  # 启用的 ASR：Whisper Turbo、Qwen3-ASR-0.6B。
        "batch_size": 8,  # 单次 ASR 前向最多处理的波形路数。
        "max_batch_seconds": 80.0,  # ASR 批次音频总时长上限，超长单条独立处理。
        "python_executable": None,  # None 使用独立 ASR 环境的默认解释器。
    },
}


def main():
    """按 args 指定的结果目录和设备运行补评。"""
    return supplement_evaluation(**args)


if __name__ == "__main__":
    result = main()
    if result["status"] == "failed":
        raise SystemExit(1)
