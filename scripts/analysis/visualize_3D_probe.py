"""读取 SpatialNet Probe 专用配置，使用冻结3D模型现场绘制所选样本。"""

import json
import sys
from pathlib import Path

# 项目入口位于 scripts 下，冻结入口直接位于实验 codes 目录。
ENTRY_PATH = Path(__file__).resolve()
IS_FROZEN = ENTRY_PATH.parent.name == "codes"
CODE_ROOT = ENTRY_PATH.parent if IS_FROZEN else ENTRY_PATH.parents[2]
CONFIG_DIR = CODE_ROOT / ("configs" if IS_FROZEN else "configs/analysis")
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from utils.visualization.probe_visualization import visualization_entry_main


Model = None  # FROZEN_MODEL_IMPORT
Probe = None  # FROZEN_PROBE_IMPORT

args = {
    "config_path": str(
        CODE_ROOT / json.loads((CODE_ROOT / "experiment_info.json").read_text(encoding="utf-8"))["visualization"]["config"]
        if IS_FROZEN else CONFIG_DIR / "cfg_visualize_spatialnet_probe.yaml"
    ),  # 项目使用 SpatialNet 配置，冻结入口沿用登记的配置文件。
}


def main(config_path=None, overrides=None, replace_sections=None):
    """只处理字符串 sample_ids 指定的样本，覆盖该批样本并保留其他结果。"""
    return visualization_entry_main(__file__, Model, Probe, "extraction_3d",
        args["config_path"] if config_path is None else config_path,
        overrides=overrides, replace_sections=replace_sections)


if __name__ == "__main__":
    result = main()
    if result.get("status") != "completed":
        raise SystemExit(result.get("error") or "可视化失败")
