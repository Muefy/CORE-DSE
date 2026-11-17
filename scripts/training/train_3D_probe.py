"""显式组装底座与冻结 Probe 两阶段训练，支持同实验完整 epoch 恢复。"""

import sys
from pathlib import Path

# 项目入口位于 scripts/training，冻结入口位于实验的 codes 目录。
_ENTRY_PATH = Path(__file__).resolve()
CODE_ROOT = _ENTRY_PATH.parent if _ENTRY_PATH.parent.name == "codes" else _ENTRY_PATH.parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from utils.data.dataloader_extraction import ExtractionDataset as Dataset
from utils.losses.loss_hybrid import HybridLoss as Loss
from utils.losses.loss_probe import ProbeLoss
from utils.tasks.task_extraction import ExtractionTask as Task
from utils.tasks.task_probe import ProbeTask
from utils.training.training_config import configuration_path
from utils.training.probe_training_config import load_probe_training_config
from utils.training.probe_workflow import run_probe_stages
from utils.training.training_launcher import launch_training

from models.dse.SpatialNet_CORE_layerwise_probe import CORE as Model
from models.dse.FeatureProbe import ComplexSpectrumProbe as Probe

args = {
    "config_path": configuration_path(__file__, "configs/training/cfg_train_3D_probe.yaml"),  # 两阶段完整配置，直接在VS Code运行。
}


def run(rank, config, world_size, port):
    """将显式绑定的组件交给两阶段编排器，底座完成后仅训练Probe。"""
    components = {"Model": Model, "Probe": Probe, "Dataset": Dataset, "Loss": Loss,
                  "Task": Task, "ProbeLoss": ProbeLoss, "ProbeTask": ProbeTask}
    return run_probe_stages(rank, config, world_size, port, components, __file__)


def main(config_path=None, overrides=None, replace_sections=None):
    """读取一份完整YAML，覆盖参数后冻结并执行选定链路。"""
    config = load_probe_training_config(
        args["config_path"] if config_path is None else config_path,
        Model, Dataset, Loss, Probe, ProbeLoss, "extraction_3d",
        overrides=overrides, replace_sections=replace_sections,
    )
    return launch_training(run, config)


if __name__ == "__main__":
    main()
