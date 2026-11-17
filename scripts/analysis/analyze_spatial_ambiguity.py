"""固定目标源和模型指向，测量水平场景的干扰方位响应。"""

import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from utils.analysis.spatial_response import analysis_entry_main


args = {
    "config_path": str(CODE_ROOT / "configs/analysis/cfg_spatial_ambiguity.yaml"),  # 实验配置路径。
}


def main(config_path=None, overrides=None):
    """读取分析配置并执行空间模糊响应实验。"""
    return analysis_entry_main(
        "ambiguity", args["config_path"] if config_path is None else config_path, overrides,
    )


if __name__ == "__main__":
    result = main()
    if result["status"] != "completed":
        raise SystemExit(result["error"])
