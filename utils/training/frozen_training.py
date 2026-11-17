"""先保存实验配置和源码，再从冻结目录启动独立训练进程。"""

import copy
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import psutil
import yaml

from utils.training.automatic_evaluation import MANAGED_ENV, run_automatic_evaluation, stop_owned_processes
from utils.training.experiment_snapshot import (
    create_experiment, freeze_experiment, report_queue_experiment, validate_resume_code,
)
from utils.training.probe_training_config import probe_stage2_enabled
from utils.training.training_config import format_yaml_sections


def run_frozen_training(worker, config):
    """将已展开参数交给冻结入口，并在训练树退出后执行可选评估。"""
    entry = Path(worker.__globals__["__file__"]).resolve()
    code_root = Path(__file__).resolve().parents[2]
    if code_root.name == "codes":
        validate_resume_code(code_root.parent, code_root)
    resume = bool(config["runtime"]["resume_path"])
    directory = create_experiment(config, entry, worker.__globals__["Model"], resume=resume)
    if resume:
        validate_resume_code(directory, directory / "codes")
        information = json.loads((directory / "codes" / "experiment_info.json").read_text(encoding="utf-8"))
        frozen_entry = directory / "codes" / information["entry"]
    else:
        component_names = ("Model", "Dataset", "Loss", "Task", "Probe", "ProbeLoss", "ProbeTask") if config.get("workflow_kind") else ("Model", "Dataset", "Loss", "Task")
        freeze_experiment(
            directory, config, entry, worker.__globals__["Model"], code_root,
            {name: f"{worker.__globals__[name].__module__}.{worker.__globals__[name].__qualname__}"
             for name in component_names}, probe_class=worker.__globals__.get("Probe"),
        )
        frozen_entry = directory / "codes" / entry.name
    report_queue_experiment(directory)
    codes = directory / "codes"
    managed = os.environ.get(MANAGED_ENV) == "1"
    with tempfile.TemporaryDirectory(prefix="core_frozen_training_") as temporary:
        folder = Path(temporary)
        config_path, result_path = folder / "config.yaml", folder / "result.json"
        event_path = folder / "event.json"
        config_path.write_text(format_yaml_sections(yaml.safe_dump(config, allow_unicode=True, sort_keys=False)), encoding="utf-8")
        if resume:
            # 已完成阶段的旧冻结入口可能不再报告实验目录。
            event_path.write_text(json.dumps({"experiment_dir": str(directory)}, ensure_ascii=False), encoding="utf-8")
        target_epochs = config["trainer"]["epochs"]
        if probe_stage2_enabled(config):
            target_epochs += config["probe"]["epochs"]
        specification = {
            "entry": str(frozen_entry), "config_path": str(config_path),
            "event_file": str(event_path), "result_file": str(result_path),
            "target_epochs": target_epochs, "experiment_dir": str(directory),
        }
        spec_path = folder / "worker.json"
        spec_path.write_text(json.dumps(specification, ensure_ascii=False), encoding="utf-8")
        environment = dict(os.environ)
        environment.update({
            MANAGED_ENV: "1", "CORE_DSE_PREPARED_EXPERIMENT": str(directory),
            "PYTHONHASHSEED": str(config["runtime"]["seed"]),
            "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(codes),
        })
        identities = {}
        process = subprocess.Popen(
            [sys.executable, "-B", str(codes / "utils" / "training" / "training_queue_worker.py"), str(spec_path)],
            cwd=str(codes), env=environment,
        )
        try:
            while True:
                try:
                    parent = psutil.Process(process.pid)
                    for child in [parent, *parent.children(recursive=True)]:
                        identity = {"pid": child.pid, "create_time": child.create_time()}
                        identities[(child.pid, identity["create_time"])] = identity
                except psutil.NoSuchProcess:
                    pass
                if process.poll() is not None:
                    break
                time.sleep(0.1)
            if not result_path.is_file():
                raise RuntimeError(f"冻结训练没有发布结束结果，退出码={process.returncode}")
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if process.returncode or not result["ok"]:
                raise RuntimeError(result.get("error") or f"冻结训练失败：{process.returncode}")
        except BaseException as error:
            with (directory / "logs" / "train.log").open("a", encoding="utf-8") as stream:
                stream.write(f"{datetime.now().astimezone().isoformat()} ERROR 冻结训练失败：{type(error).__name__}: {error}\n")
            stop_owned_processes({"processes": list(identities.values())})
            process.wait(timeout=10)
            raise
    evaluation = {"status": "managed" if managed else "disabled"}
    if not managed:
        evaluation = run_automatic_evaluation(directory, enabled=config["runtime"]["auto_evaluate"])
    return {"training_status": "completed", "experiment_dir": str(directory),
            "automatic_evaluation": copy.deepcopy(evaluation)}
