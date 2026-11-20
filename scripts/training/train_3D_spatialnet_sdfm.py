"""训练 Hard_3D_ArrayC 四麦对照组的 SpatialNet_SDFM。"""

import sys
from pathlib import Path

# 普通入口和冻结入口位于不同目录。
_ENTRY_PATH = Path(__file__).resolve()
CODE_ROOT = _ENTRY_PATH.parent if _ENTRY_PATH.parent.name == "codes" else _ENTRY_PATH.parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from models.dse.SpatialNet_SDFM import SpatialNetSDFM as Model
from utils.training.array_c_comparison import Dataset, Loss, Task, launch_array_c, run_array_c
from utils.training.training_config import configuration_path

args = {
    "config_path": configuration_path(__file__, "configs/training/cfg_train_3D_spatialnet_sdfm.yaml"),  # 完整训练配置。
}


def run(rank, config, world_size, port):
    """创建 SpatialNet_SDFM 的训练进程。"""
    return run_array_c(rank, config, world_size, port, Model, __file__)


def main(config_path=None, overrides=None, replace_sections=None):
    """读取完整配置和覆盖项，启动四麦 SDFM 模型训练。"""
    return launch_array_c(
        run, Model, args["config_path"] if config_path is None else config_path,
        overrides=overrides, replace_sections=replace_sections,
    )


if __name__ == "__main__":
    main()
