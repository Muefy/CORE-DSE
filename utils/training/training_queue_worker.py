"""在独立进程中只执行训练并核验终轮断点，自动评估由退出后的队列父进程管理。"""

import importlib
import inspect
import json
import os
import sys
import time
import traceback
from pathlib import Path


def _publish_result(path, result):
    """以原子替换发布隔离尝试的结束结果。"""
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _wait_for_children():
    """训练入口返回后等待它创建的所有子进程退出，才允许下个任务启动。"""
    import psutil

    process = psutil.Process()
    while True:
        children = []
        for child in process.children(recursive=True):
            try:
                command = " ".join(child.cmdline())
                controller = any(
                    marker in command for marker in (
                        "from multiprocessing.resource_tracker import main",
                        "from multiprocessing.forkserver import main",
                    )
                )
                if child.is_running() and child.status() != psutil.STATUS_ZOMBIE and not controller:
                    children.append(child)
            except psutil.NoSuchProcess:
                continue
        if not children:
            return
        time.sleep(0.1)


def _terminate_children():
    """入口异常时终止当前隔离进程的子孙，防止留下无人监控的训练进程。"""
    import psutil

    children = psutil.Process().children(recursive=True)
    for child in children:
        try:
            child.terminate()
        except psutil.Error:
            continue
    _, alive = psutil.wait_procs(children, timeout=3)
    for child in alive:
        try:
            child.kill()
        except psutil.Error:
            continue
    psutil.wait_procs(alive, timeout=3)


def run_worker(spec_path):
    """读取内部协议并调用新入口或兼容旧冻结入口，完成后核对断点。"""
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    result = {"ok": False, "experiment_dir": spec.get("experiment_dir"), "error": None}
    try:
        entry = Path(spec["entry"]).resolve()
        sys.path.insert(0, str(entry.parent))
        for name in list(sys.modules):
            if name == "utils" or name.startswith("utils.") or name == "models" or name.startswith("models."):
                del sys.modules[name]
        # 此处之前只加载标准库；CUDA_VISIBLE_DEVICES 已由父调度进程设置。
        os.environ["CORE_DSE_QUEUE_EVENT_FILE"] = spec["event_file"]
        os.environ["CORE_DSE_AUTO_EVALUATION_MANAGED"] = "1"
        module = importlib.import_module(entry.stem)
        if Path(module.__file__).resolve() != entry:
            raise RuntimeError(f"训练入口导入位置不符：{module.__file__}，预期 {entry}")
        main = getattr(module, "main", None)
        if not callable(main):
            raise ValueError(f"训练入口没有可调用 main：{entry}")
        signature = inspect.signature(main)
        if "config_path" in signature.parameters:
            main(config_path=spec["config_path"], overrides=None, replace_sections=None)
        elif not signature.parameters and isinstance(getattr(module, "args", None), dict):
            module.args["config_path"] = spec["config_path"]
            main()
        else:
            raise ValueError("入口 main 需支持 config_path/overrides/replace_sections，或旧版无参 main 与 args")
        _wait_for_children()
        event_path = Path(spec["event_file"])
        if event_path.is_file():
            event = json.loads(event_path.read_text(encoding="utf-8"))
            directory = Path(event["experiment_dir"]).resolve()
            if spec.get("experiment_dir") and directory != Path(spec["experiment_dir"]).resolve():
                raise ValueError("续训入口报告的实验目录与已保存目录不一致")
        elif spec.get("experiment_dir"):
            # 旧冻结入口尚无事件协议，只能复用调度器已明确定位的原实验。
            directory = Path(spec["experiment_dir"]).resolve()
        else:
            raise ValueError("新训练入口没有报告实验目录，不能确认任务完成")
        import torch
        import yaml

        saved_config = yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8"))
        target_epochs = int(saved_config["trainer"]["epochs"])
        if target_epochs != int(spec["target_epochs"]):
            raise ValueError("实验保存的目标 epochs 与调度任务不一致")
        progress = torch.load(directory / "checkpoints" / "progress.tar", map_location="cpu", weights_only=False)
        if not isinstance(progress, dict) or not {"model", "optimizer", "scheduler", "history", "epoch"} <= set(progress):
            raise ValueError("训练进程没有保存完整 epoch 断点")
        if int(progress["epoch"]) < target_epochs:
            raise ValueError(f"训练尚未完成：epoch={progress['epoch']}，目标={target_epochs}")
        result.update(ok=True, experiment_dir=str(directory), epoch=int(progress["epoch"]), target_epochs=target_epochs,
                      execution_device=progress.get("execution_device"))
    except BaseException as error:
        result["error"] = f"{type(error).__name__}: {error}"
        traceback.print_exc()
        _terminate_children()
    _publish_result(spec["result_file"], result)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(run_worker(sys.argv[1]))
