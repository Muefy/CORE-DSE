"""生成受控扫角语音及阵列、传播条件和参考音频清单。"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if sys.path[:1] != [str(PROJECT_ROOT)]:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.runtime.spatial_scan_synthesis import generate_spatial_scan


args = {
    "config_path": PROJECT_ROOT / "configs" / "data" / "cfg_synthesis_spatial_scan.yaml",  # 扫角配置路径
}


def main(config_path=None):
    """读取扫角配置并生成一套独立测试数据。"""
    result = generate_spatial_scan(args["config_path"] if config_path is None else config_path)
    print(f"空间响应测试集已生成：{result / 'test' / 'test.csv'}", flush=True)
    return result


if __name__ == "__main__":
    main()
