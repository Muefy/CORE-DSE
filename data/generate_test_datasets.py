"""从独立 YAML 串行合成测试集，并完成或等待各测试集的混合指标评估。"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.runtime.test_synthesis import run_test_datasets


args = {
    "config_path": PROJECT_ROOT / "configs/data/cfg_synthesis_test.yaml",  # 独立测试集完整配置。
    "state_dir": None,  # None 在实验调度目录新建带时间戳的批次记录。
    "dry_run": False,  # True 仅校验六项配置，不创建目录或合成音频。
    "pending_poll_seconds": 60.0,  # 全部合成后，等待显存满足条件的补评间隔。
}


def main(config_path=None, state_dir=None, dry_run=False, pending_poll_seconds=60.0):
    """执行独立测试集批次，所有波形仍由通用冻结入口生成。"""
    return run_test_datasets(
        args["config_path"] if config_path is None else config_path,
        state_dir=state_dir, dry_run=dry_run, pending_poll_seconds=pending_poll_seconds,
    )


if __name__ == "__main__":
    main(**args)
