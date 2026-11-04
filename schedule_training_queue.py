"""在固定 GPU 组中按顺序训练多项任务，默认只校验任务定义与资源配置。"""

from utils.training.training_queue import run_training_queue


args = {
    "gpu_ids": [0],  # 父进程可见设备中的 GPU 编号，该组内任务依次执行。
    "state_dir": "../../EXP_Results/schedules/queue_training",  # 独立调度状态与每次尝试的日志目录。
    "dry_run": True,  # True 只校验和显示，False 才启动训练。
    "jobs": [  # 每项任务复用完整 YAML，只填写该任务的参数差异。
        {
            "name": "jnf_baseline",  # 当前调度目录内稳定且唯一的任务名。
            "entry": "train_2D.py",  # 显式组装训练组件的入口脚本。
            "config_path": "configs/cfg_train_2D.yaml",  # 可由多项任务共同使用的完整配置。
            "overrides": {},  # 深度合并的任务参数，如 {"runtime": {"seed": 11}}。
            "replace_sections": {},  # 整节替换的参数，如 {"loss": {}}。
        },
        {
            "name": "jnf_seed11",  # 复用同一配置的第二项实验。
            "entry": "train_2D.py",  # 也可换成另一份具有相同 main 接口的入口。
            "config_path": "configs/cfg_train_2D.yaml",  # 无需复制一份 YAML。
            "overrides": {"network": "JNF_CORE_seed11", "runtime": {"seed": 11}},  # 只写实验差异。
            "replace_sections": {},  # 更换模型或损失类型时可整节替换参数。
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
