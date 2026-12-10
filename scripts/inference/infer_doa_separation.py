"""对逐 DOA 分离和 DSE 实验逐方向推理，使用冻结模型和全长音频完成评估。"""

import sys
from pathlib import Path

# 项目入口位于 scripts 下，冻结入口直接位于实验 codes 目录。
ENTRY_PATH = Path(__file__).resolve()
IS_FROZEN = ENTRY_PATH.parent.name == "codes"
CODE_ROOT = ENTRY_PATH.parent if IS_FROZEN else ENTRY_PATH.parents[2]
CONFIG_DIR = CODE_ROOT / ("configs" if IS_FROZEN else "configs/inference")
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from utils.inference.inference_launcher import inference_entry_main


Model = None  # FROZEN_MODEL_IMPORT
EXPECTED_TASK = "doa_separation"

args = {
    "config_path": str(CONFIG_DIR / "cfg_infer.yaml"),  # 完整推理配置路径。
}


def main(config_path=None, overrides=None, replace_sections=None, *, use_sample_ids=False):
    """读取推理配置并按训练任务调度冻结模型。"""
    return inference_entry_main(
        __file__, Model, EXPECTED_TASK,
        args["config_path"] if config_path is None else config_path,
        overrides=overrides, replace_sections=replace_sections, use_sample_ids=use_sample_ids,
    )


if __name__ == "__main__":
    result = main()
    if result.get("status") != "completed":
        raise SystemExit(result.get("error") or "推理或评估失败")
