"""统一预检独立 YAML 队列，按顺序完成每批测试集的合成与混合指标评估。"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.runtime.test_synthesis import run_test_dataset_batches, run_test_datasets


args = {
    "config_path": None,  # 单配置兼容入口；使用时须将 config_paths 设为 None。
    "config_paths": [
        PROJECT_ROOT / "configs/data/cfg_synthesis_test_rt60.yaml",  # 先完成四档混响时间测试。
        PROJECT_ROOT / "configs/data/cfg_synthesis_test_sir.yaml",  # 再完成四档说话人能量比测试。
    ],  # 按列表顺序执行，各批评估结束后才开始下一批。
    "state_dir": None,  # 批次状态父目录；None 在实验调度目录新建时间戳目录。
    "dry_run": False,  # True 仅校验各项配置，不创建目录或合成音频。
    "pending_poll_seconds": 60.0,  # 全部合成后，等待显存满足条件的补评间隔。
}


def main(config_path=None, state_dir=None, dry_run=False, pending_poll_seconds=60.0, config_paths=None):
    """兼容单配置调用，或按多配置队列统一预检并顺序合成评估。"""
    if config_path is not None:
        if config_paths is not None:
            raise ValueError("config_path 和 config_paths 只能配置一项")
        return run_test_datasets(config_path, state_dir=state_dir, dry_run=dry_run,
                                 pending_poll_seconds=pending_poll_seconds)
    return run_test_dataset_batches(
        args["config_paths"] if config_paths is None else config_paths,
        state_dir=state_dir, dry_run=dry_run, pending_poll_seconds=pending_poll_seconds,
    )


if __name__ == "__main__":
    main(**args)
