"""测量固定模型指向下的单源波束响应。"""

import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from utils.analysis.spatial_response import analysis_entry_main


args = {
    "config_path": str(CODE_ROOT / "configs/analysis/cfg_beam_response.yaml"),  # 实验配置路径。
}


def main(config_path=None, overrides=None):
    """读取分析配置并执行波束响应实验。"""
    return analysis_entry_main(
        "beam", args["config_path"] if config_path is None else config_path, overrides,
    )


if __name__ == "__main__":
    result = main()
    if result["status"] != "completed":
        raise SystemExit(result["error"])
