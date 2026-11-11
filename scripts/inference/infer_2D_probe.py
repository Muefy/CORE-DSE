"""从冻结实验显式绑定底座与 Probe，执行2D完整波形推理和原位评估。"""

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
Probe = None  # FROZEN_PROBE_IMPORT
EXPECTED_TASK = "extraction_2d"

args = {
    "config_path": str(CONFIG_DIR / "cfg_infer.yaml"),  # 完整推理配置路径。
}


def main(config_path=None, overrides=None, replace_sections=None):
    """加载完整 YAML 与覆盖参数，使用本实验冻结的底座和 Probe。"""
    return inference_entry_main(__file__, Model, EXPECTED_TASK,
        args["config_path"] if config_path is None else config_path,
        overrides=overrides, replace_sections=replace_sections, probe_class=Probe)


if __name__ == "__main__":
    result = main()
    if result.get("status") != "completed":
        raise SystemExit(result.get("error") or "推理或评估失败")
