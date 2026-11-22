"""对已有 DSE 输出运行 PASE 后处理，并按两种参考评估同一份增强音频。"""

import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from utils.inference.postfilter_runner import run_postfilters


args = {
    "audio_dirs": [
        "/data/ssd1/yifei.yang/EXP_Results/SimMC/Hard_3D_ArrayA/"
        "SpatialNet_CORE_layerwise_2026-11-16-04h32m15s/inference/"
        "best_model_epoch_245_doa_separation_outputs/Hard_3D_ArrayA/model_output/audio",
    ],  # 各源测试集的 model_output/audio 目录。
    "models": ["unipase_ft"],  # 还可选择 unipase_official、stupase_ft、stupase_official。
    "model_root": "/data/ssd1/yifei.yang/EXP_Results/SimMC/DSE_Postfilters",  # PASE 推理包。
    "devices": ["cuda:4"],  # 每个设备一个进程，也可单独使用 cpu。
    "cpu_threads": 4,  # 每个进程使用的 CPU 线程数。
    "limit": None,  # 全量处理；正整数试跑前若干条混合样本并保留每条的全部输出路数。
}


def main():
    """按 args 顺序处理每份测试集及所选模型。"""
    return run_postfilters(**args)


if __name__ == "__main__":
    main()
