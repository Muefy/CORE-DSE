"""通过 args 在固定 GPU 组内串行训练和自动评估，默认预览 SpatialNet K6 Probe 任务。

POSIX 交互终端通过伪终端转发基础训练和 Probe 的 Rich 实时表格；重定向或管道降级为周期文本。
在 tmux 中直接运行队列且不套 tee；worker.log 独立保存去控制序列的可读日志，退出或取消时恢复光标。
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.training.training_queue import run_training_queue


args = {
    "gpu_ids": [0],  # 父进程可见设备中的 GPU 编号，该组内任务依次执行。
    "state_dir": "/data/ssd1/yifei.yang/EXP_Results/schedules/queue_training",  # 独立调度状态目录，每次尝试的可读日志保存到其 worker.log。
    "dry_run": True,  # True 只校验和显示，False 才启动训练。
    "jobs": [  # 普通训练和 Probe 均复用各自完整 YAML，只填写该任务的参数差异。
        {
            "name": "spatialnet_layerwise_probe_k6",  # 当前调度目录内稳定且唯一的任务名。
            "entry": "scripts/training/train_3D_probe.py",  # 同一入口可复用完整配置执行其他K深度。
            "config_path": "configs/training/cfg_train_3D_probe.yaml",  # SpatialNet两阶段完整配置。
            "overrides": {
                "network": "SpatialNet_CORE_layerwise_probe_K6",  # 自定义实验名前缀，不参与模型选择。
                "network_config": {
                    "doa_injection_depth": 6,  # K<6 时可通过 probe.train_on_partial_doa 开启第二阶段。
                    "layer_condition_fusion_mode": "zero_condition",  # 其他K可选择条件置零或remove。
                },
            },  # 添加其他对照时复制此项，修改name、network及K或处理方式。
            "replace_sections": {},  # 需要时整体替换损失或优化参数节。
        },
    ],
}


def main():
    """运行当前 args 中声明的串行训练队列。"""
    state = run_training_queue(args)
    if state.get("status") == "failed":
        raise RuntimeError("训练队列失败，后续任务未启动；请查看调度目录的状态与日志")
    return state


if __name__ == "__main__":
    main()
