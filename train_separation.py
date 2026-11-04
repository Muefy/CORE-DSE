"""提供待绑定实际模型的separation 训练入口，配置由顶部 args 字典指定。"""

Model = None  # 接入时直接导入真实模型，并修改对应配置的 network 和 network_config。
from utils.data.dataloader_separation import SeparationDataset as Dataset
from utils.losses.loss_si_sdr import SISDRLoss as Loss
from utils.tasks.task_separation import SeparationTask as Task
from utils.training.training_config import configuration_path
from utils.training.training_launcher import launch_training

args = {
    "config_path": configuration_path(__file__, "configs/experiments/cfg_train_separation.yaml"),  # 实验配置路径。
}


if __name__ == "__main__":
    launch_training(args["config_path"], Model, Dataset, Loss, Task, __file__, "separation")
