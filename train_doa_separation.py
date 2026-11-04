"""启动doa_separation 训练入口，配置由顶部 args 字典指定。"""

from models.SpatialNet_CORE import CORE as Model
from utils.data.dataloader_separation import SeparationDataset as Dataset
from utils.losses.loss_hybrid_legacy import HybridLoss as Loss
from utils.tasks.task_doa_separation import DOASeparationTask as Task
from utils.training.training_config import configuration_path
from utils.training.training_launcher import launch_training

args = {
    "config_path": configuration_path(__file__, "configs/experiments/cfg_train_doa_separation.yaml"),  # 实验配置路径。
}


if __name__ == "__main__":
    launch_training(args["config_path"], Model, Dataset, Loss, Task, __file__, "doa_separation")
