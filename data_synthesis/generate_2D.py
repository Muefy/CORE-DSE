"""生成带注册语音和词级标注的二维数据，所有说话人与点噪声位于阵列水平面。

默认保存干声和早期混响两套目标，主 CSV 使用早期混响目标。
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_synthesis.output.synthesis_snapshot import verify_entry_snapshot
from data_synthesis.runtime.synthesis_args import load_synthesis_config
from data_synthesis.runtime.synthesis_runner import run_generation, run_prepared
from data_synthesis.scene.scene_normal import sample_scene


DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "cfg_synthesis_2D.yaml"


def main(config_path=None, *, output_root=None):
    """校验配置并运行本入口绑定的冻结合成流程。"""
    entry_path = Path(__file__).resolve()
    verify_entry_snapshot(entry_path)
    prepared_result = run_prepared(entry_path, sample_scene, scenario="normal")
    if prepared_result is not None:
        return prepared_result

    frozen = PROJECT_ROOT.name == "codes"
    if frozen:
        snapshot_config = PROJECT_ROOT / "config.yaml"
        if config_path is not None and Path(config_path).expanduser().resolve() != snapshot_config:
            raise ValueError("冻结入口只读取所属 codes/config.yaml，可另行指定输出目录")
        config_path = snapshot_config
    elif config_path is None:
        config_path = DEFAULT_CONFIG
    config = load_synthesis_config(config_path, "normal", output_root=output_root, frozen=frozen)
    return run_generation(config, entry_path=entry_path)


if __name__ == "__main__":
    main()
