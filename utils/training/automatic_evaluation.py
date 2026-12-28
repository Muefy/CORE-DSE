"""完成训练后沿用训练设备、GPU 组和参考类型评估 model，支持已完成预测恢复。"""

import copy
import hashlib
import json
import os
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from utils.data.metadata_cache import target_annotation_sha256
from utils.training.atomic_io import replace_file, read_json
from utils.training.training_config import training_target_type

import psutil
import yaml


MANAGED_ENV = "CORE_DSE_AUTO_EVALUATION_MANAGED"


def capture_execution_device(config, use_cuda):
    """不加载 Torch，记录本次实际使用的设备及父进程可见 GPU 映射。"""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not use_cuda:
        return {"device": "cpu", "gpu_ids": [], "cuda_visible_devices": visible, "device_tokens": []}
    indices = list(config["runtime"]["gpu_ids"])
    if not indices or any(type(index) is not int or index < 0 for index in indices) or len(set(indices)) != len(indices):
        raise ValueError("实际训练 gpu_ids 必须是非空、无重复的非负整数列表")
    devices = None if visible is None else [token.strip() for token in visible.split(",") if token.strip()]
    if devices is not None and (not devices or "-1" in devices or max(indices) >= len(devices)):
        raise ValueError(f"实际训练 GPU 编号超出父进程可见设备：{visible!r}")
    tokens = [str(index) for index in indices] if devices is None else [devices[index] for index in indices]
    if len(set(tokens)) != len(tokens):
        raise ValueError("实际训练 GPU 映射不能包含重复设备")
    return {"device": "cuda", "gpu_ids": indices, "cuda_visible_devices": visible, "device_tokens": tokens}


def automatic_evaluation_enabled(config):
    """读取完整配置中显式声明的自动评估开关。"""
    return config["runtime"]["auto_evaluate"] is True


def _timestamp():
    """返回带时区的阶段记录时间。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _read_json(path):
    """读取完整发布的实验元信息。"""
    return read_json(path)


def _atomic_json(path, payload):
    """原子更新实验元信息，保留与自动评估无关的记录。"""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        replace_file(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def process_identity_alive(identity):
    """核对 PID 和创建时间，防止误认被系统复用的进程编号。"""
    try:
        process = psutil.Process(int(identity["pid"]))
        return (abs(process.create_time() - float(identity["create_time"])) <= 0.001
                and process.is_running() and process.status() != psutil.STATUS_ZOMBIE)
    except psutil.AccessDenied as error:
        raise RuntimeError(f"无法核验自动评估进程身份：{identity}") from error
    except (KeyError, TypeError, ValueError, psutil.NoSuchProcess, psutil.ZombieProcess):
        return False


@contextmanager
def _automatic_lock(path):
    """对同一实验独占自动评估，进程崩溃后由操作系统释放锁。"""
    with Path(path).open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("同一实验已有自动评估调度器运行") from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def load_completed_training(experiment_dir, target_epochs=None):
    """只读核验终轮完整断点，未完成时返回 None，不初始化模型或 Dataset。"""
    directory = Path(experiment_dir).expanduser().resolve()
    config_path, progress_path = directory / "config.yaml", directory / "checkpoints" / "progress.tar"
    if not config_path.is_file():
        return None
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if config.get("workflow_kind") in {"jnf_probe", "spatial_probe"}:
        from utils.training.probe_workflow import inspect_probe_workflow
        result = inspect_probe_workflow(directory)
        if target_epochs is not None and int(target_epochs) != result["target_epochs"]:
            raise ValueError("Probe workflow 目标长度与任务不一致")
        if result["status"] != "completed":
            return None
        return {**result, "experiment_dir": str(directory)}
    if not progress_path.is_file():
        return None
    epochs = int(config["trainer"]["epochs"])
    if target_epochs is not None and int(target_epochs) != epochs:
        raise ValueError("已记录实验的目标 epochs 与当前任务不一致")
    import torch

    progress = torch.load(progress_path, map_location="cpu", weights_only=False)
    if not isinstance(progress, dict) or not {"model", "optimizer", "scheduler", "history", "epoch"} <= set(progress):
        raise ValueError(f"不是完整 epoch 断点：{progress_path}")
    if int(progress["epoch"]) < epochs:
        return None
    return {"experiment_dir": str(directory), "epoch": int(progress["epoch"]), "target_epochs": epochs,
            "execution_device": copy.deepcopy(progress.get("execution_device")), "config": config,
            "identity": copy.deepcopy(progress.get("identity"))}


def validate_completed_resume(completed, config, code_root, model_class=None, loss_class=None, dataset_class=None, task_class=None, entry_name=None):
    """不实例化 Dataset，核对终轮断点的训练身份、索引内容和源码后跳过训练。"""
    if config.get("workflow_kind") in {"jnf_probe", "spatial_probe"}:
        from utils.training.probe_workflow import validate_probe_resume
        validate_probe_resume(completed["experiment_dir"], config)
        return
    identity = completed.get("identity")
    if not isinstance(identity, dict) or identity.get("schema") != 2:
        raise ValueError("终轮断点缺少有效训练身份，不能直接跳过训练校验")
    directory = Path(completed["experiment_dir"])
    info = _read_json(directory / "codes" / "experiment_info.json")
    components = info["components"]
    def class_name(component, label):
        """将当前类或已冻结类描述用于严格身份比对。"""
        return components[label] if component is None else f"{component.__module__}.{component.__qualname__}"
    expected_model = class_name(model_class, "Model")
    expected_loss = class_name(loss_class, "Loss")
    expected = {
        "model": expected_model, "loss_class": expected_loss, "network_config": config["network_config"],
        "task_class": class_name(task_class, "Task"), "entry": info["entry"] if entry_name is None else entry_name,
        "task": config["task"], "loss": config["loss"], "optimizer": config["optimizer"],
        "scheduler": config["scheduler"],
        **{key: config["runtime"][key] for key in ("seed", "deterministic")},
        **{key: config["trainer"][key] for key in (
            "global_batch_size", "epochs", "samples_per_epoch", "clip_grad_norm",
        )},
    }
    if config["task"] == "localization_3d":
        from utils.data.dataloader_localization import validate_synthesis_metadata

        expected.update(array_geometry=config["array_geometry"], decoder=config["decoder"],
                        metrics=config["metrics"], precision=config["trainer"]["precision"])
        validate_synthesis_metadata(config, info["data_indices"]["synthesis_metadata"])
    for key, value in expected.items():
        if identity.get(key) != value:
            raise ValueError(f"终轮续训身份已改变：{key}，请新建实验")
    for section in ("train_dataset", "validation_dataset"):
        options = config[section]
        rules = {key: value for key, value in options.items() if key != "csv_path"}
        saved = identity.get(section, {})
        if saved.get("class") != class_name(dataset_class, "Dataset"):
            raise ValueError(f"终轮续训Dataset类已改变：{section}")
        index = Path(options["csv_path"])
        if not index.is_file() or saved.get("rules") != rules or saved.get("csv_sha256") != hashlib.sha256(index.read_bytes()).hexdigest():
            raise ValueError(f"终轮续训数据身份已改变或索引不可用：{section}")
        if saved.get("annotations_sha256") != target_annotation_sha256(index, options.get("target_type")):
            raise ValueError(f"终轮续训目标标注身份已改变：{index.parent / 'annotations.jsonl'}")
    from utils.training.experiment_snapshot import validate_resume_code

    validate_resume_code(directory, code_root)


def reconcile_completed_training(experiment_dir):
    """以完整进度修复终轮排名、历史CSV与权重池，避免完成态绕过修复。"""
    config = yaml.safe_load((Path(experiment_dir) / "config.yaml").read_text(encoding="utf-8"))
    if config.get("workflow_kind") in {"jnf_probe", "spatial_probe"}:
        from utils.training.probe_workflow import inspect_probe_workflow
        return inspect_probe_workflow(experiment_dir, repair=True)
    from utils.training.checkpoint_manager import CheckpointManager
    from utils.training.training_logger import TrainingLogger
    manager = CheckpointManager(experiment_dir)
    progress = manager.load_progress()
    logger = TrainingLogger(experiment_dir, tensorboard=config["runtime"]["tensorboard"], resume_epoch=progress["epoch"])
    try:
        logger.restore_history(progress["history"])
    finally:
        logger.close()
    return progress


def _remaining_processes(state):
    """返回已记录身份中仍存活的自动评估进程。"""
    identities = list(state.get("processes", []))
    if state.get("pid") is not None:
        identities.append({"pid": state["pid"], "create_time": state.get("create_time")})
    unique = {(item.get("pid"), item.get("create_time")): item for item in identities}
    return [item for item in unique.values() if process_identity_alive(item)]


def stop_owned_processes(state):
    """清理本次回调确认过身份的评估树，并保留无法结束的身份。"""
    targets = {}
    for identity in _remaining_processes(state):
        try:
            process = psutil.Process(identity["pid"])
            for child in [process, *process.children(recursive=True)]:
                targets[(child.pid, child.create_time())] = child
        except psutil.NoSuchProcess:
            continue
    for process in targets.values():
        try:
            process.terminate()
        except psutil.NoSuchProcess:
            continue
    _, alive = psutil.wait_procs(list(targets.values()), timeout=3)
    for process in alive:
        try:
            process.kill()
        except psutil.NoSuchProcess:
            continue
    _, alive = psutil.wait_procs(alive, timeout=3)
    state["processes"] = [{"pid": item.pid, "create_time": item.create_time()} for item in alive]


def _automatic_dataset_names(directory, information, target_type, run_dir):
    """根据冻结推理使用的命名规则核对所有预期测试集。"""
    from omegaconf import OmegaConf
    from utils.inference.inference_config import read_inference_options
    from utils.inference.inference_launcher import resolve_frozen_test_csv

    codes = Path(directory) / "codes"
    path = (codes / information["inference"]["config"]).resolve()
    if not path.is_relative_to(codes.resolve()) or not path.is_file():
        raise ValueError("冻结推理配置不存在或越界")
    overrides = {"experiment_dir": str(directory)}
    if target_type is not None or information["inference"].get("supports_reference_target_type"):
        overrides["target_type"] = target_type
    options = read_inference_options(path, overrides=overrides)
    legacy_layout = resolve_frozen_test_csv(options, directory, information["inference"], run_dir)
    datasets = OmegaConf.to_container(options.datasets, resolve=True, throw_on_missing=True)
    names = [item["name"] for item in datasets]
    if not names or len(names) != len(set(names)):
        raise ValueError("自动评估需要非空且名称唯一的测试集列表")
    return names, legacy_layout


def _previous_output_state(directory, information, run_dir, target_type):
    """核对自动评估选中的所有测试集及 model 原始预测状态。"""
    if not run_dir:
        return None
    from utils.inference.inference_output import inspect_output_states

    names, legacy_layout = _automatic_dataset_names(directory, information, target_type, run_dir)
    states = inspect_output_states(run_dir, names, ["model"], legacy_layout=legacy_layout)
    if information["inference"].get("supports_localization") and states["all_inferred"]:
        _validate_localization_outputs(directory, information, states)
    return states


def _validate_localization_outputs(directory, information, states):
    """核对冻结入口原本选定的测试集，混音变化时重推，只有标注或门限变化时复评。"""
    from utils.inference.inference_config import load_inference_config
    from utils.inference.inference_data import build_samples, file_sha256, input_identity

    path = directory / "codes" / information["inference"]["config"]
    config, _, _ = load_inference_config(directory, path, "localization_3d")
    for dataset in config["datasets"]:
        output = states["datasets"][dataset["name"]]["model"]
        samples = build_samples(dataset, "localization_3d")
        current = input_identity(dataset, samples, "localization_3d")
        saved = output["input_identity"]
        runtime = {key: config["runtime"][key] for key in ("seed", "deterministic")}
        if (current["input_sha256"] != saved["input_sha256"]
                or output["prediction_definition"]["runtime"] != runtime
                or output.get("fixed_elevation_range_deg") not in (None, config["decoder"]["elevation_range_deg"])):
            states.update(all_inferred=False, inference_status="pending",
                          all_evaluated=False, evaluation_status="pending")
            return
        if not states["all_evaluated"]:
            continue
        metadata = output["metric_metadata"]
        scene = dataset.get("scene_metadata")
        if (metadata["metrics"] != config["metrics"] or metadata["decoder"] != config["decoder"]
                or metadata["csv_sha256"] != current["csv_sha256"] or metadata["scene_metadata"] != scene
                or scene and file_sha256(scene) != metadata.get("scene_sha256")):
            states.update(all_evaluated=False, evaluation_status="pending")


def _evaluated_with_target(output_state, target_type):
    """判断全部模型评估是否已完成且使用训练指定的参考类型。"""
    return output_state is not None and output_state["all_evaluated"] and all(
        outputs["model"].get("evaluation_target_type") == target_type
        for outputs in output_state["datasets"].values()
    )


def run_automatic_evaluation(experiment_dir, on_state=None, enabled=None):
    """沿用训练参考评估 model，复用已完成预测并保留恢复状态。"""
    directory = Path(experiment_dir).expanduser().resolve()
    config = yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8"))
    if enabled is not None and not isinstance(enabled, bool):
        raise ValueError("自动评估 enabled 必须为布尔值或 None")
    selected = automatic_evaluation_enabled(config) if enabled is None else enabled
    if not selected:
        return {"status": "disabled", "run_dir": None, "error": None}
    info_path = directory / "codes" / "experiment_info.json"
    with _automatic_lock(directory / "codes" / ".automatic_evaluation.lock"):
        info = _read_json(info_path)
        previous = copy.deepcopy(info.get("automatic_evaluation", {}))
        if _remaining_processes(previous):
            raise RuntimeError("原自动评估进程仍存活，拒绝重复启动")
        target_type = training_target_type(config)
        previous_run = previous.get("run_dir")
        output_state = None
        if previous.get("status") == "completed":
            inference = info.get("inference")
            legacy_primary = config.get("task") != "localization_3d" and target_type is None and (
                not isinstance(inference, dict) or not inference.get("supports_reference_target_type")
            )
            if not legacy_primary:
                try:
                    output_state = _previous_output_state(directory, info, previous_run, target_type)
                except (OSError, ValueError, KeyError, TypeError):
                    # 由正常评估流程记录无效的恢复状态及其诊断。
                    pass
            if legacy_primary or _evaluated_with_target(output_state, target_type):
                if on_state is not None:
                    on_state(copy.deepcopy(previous))
                return previous
        state = {"status": "running", "attempts": int(previous.get("attempts", 0)) + 1,
                 "started_at": _timestamp(), "finished_at": None, "run_dir": previous.get("run_dir"),
                 "error": None, "pid": None, "create_time": None, "processes": []}

        def publish():
            """保存自动阶段状态，并通知外部队列同步其阶段记录。"""
            current = _read_json(info_path)
            current["automatic_evaluation"] = copy.deepcopy(state)
            _atomic_json(info_path, current)
            if on_state is not None:
                on_state(copy.deepcopy(state))

        def started(identity):
            """持续记录推理根进程与子树身份，支持取消和崩溃后的检查。"""
            state.update({key: copy.deepcopy(identity[key]) for key in ("pid", "create_time", "processes") if key in identity})
            publish()

        def event(details):
            """记录本次结果目录，不把子进程事件提前当作整树成功退出。"""
            state.update({key: details[key] for key in ("inference_status", "evaluation_status", "prediction_run") if key in details})
            if details.get("run_dir"):
                state["run_dir"] = details["run_dir"]
            if details.get("stage") and details["stage"] != state.get("stage"):
                state["stage"] = details["stage"]
                print(f"自动推理评估 stage={state['stage']} run_dir={state['run_dir']}", flush=True)
            if details.get("error"):
                state["error"] = details["error"]
            publish()

        try:
            completed = load_completed_training(directory)
            if completed is None:
                raise ValueError("自动评估只接受已经完成目标 epochs 的完整训练实验")
            validate_completed_resume(completed, completed["config"], directory / "codes")
            reconcile_completed_training(directory)
            context = completed["execution_device"]
            if not isinstance(context, dict) or context.get("device") not in {"cpu", "cuda"}:
                raise ValueError("最终训练断点缺少 execution_device，不能猜测自动评估设备")
            state["execution_device"] = copy.deepcopy(context)
            if not isinstance(info.get("inference"), dict):
                raise ValueError("实验未保存冻结推理入口，不能自动评估")
            publish()
            print(f"训练进程已退出，开始自动推理评估：{directory}；设备={context['device']} "
                  f"GPU组={context.get('device_tokens', [])}", flush=True)
            from utils.inference.inference_launcher import launch_frozen_inference

            tokens = context.get("device_tokens", [])
            target_type = training_target_type(completed["config"])
            runtime = {"device": context["device"], "gpu_ids": list(range(len(tokens)))}
            overrides = {"mode": "infer_evaluate", "experiment_dir": str(directory),
                         "output_names": ["model"], "runtime": runtime}
            if config.get("task") != "localization_3d":
                overrides["target_type"] = target_type
                runtime["metric_device"] = context["device"]
                if context["device"] == "cuda":
                    runtime["metric_workers"] = len(tokens)
            if previous_run:
                if output_state is None:
                    output_state = _previous_output_state(directory, info, previous_run, target_type)
                state["run_dir"] = str(Path(previous_run).resolve())
                if output_state["all_inferred"]:
                    overrides.update(mode="evaluate", prediction_run=previous_run)
            if _evaluated_with_target(output_state, target_type):
                result = {"status": "completed", "run_dir": state["run_dir"], "error": None}
            else:
                result = launch_frozen_inference(
                    directory,
                    overrides=overrides,
                    on_started=started, on_event=event, device_context=context,
                    reuse_completed_predictions=overrides["mode"] == "infer_evaluate",
                )
            state["status"] = "completed" if result.get("status") == "completed" else "eval_failed"
            state["run_dir"] = result.get("run_dir") or state["run_dir"]
            state["error"] = result.get("error")
            if state["status"] == "completed":
                print(f"自动推理评估已完成：{state['run_dir']}", flush=True)
        except (KeyboardInterrupt, SystemExit) as error:
            state.update(status="cancelled", error=f"{type(error).__name__}: {error}")
            stop_owned_processes(state)
            raise
        except Exception as error:
            state.update(status="eval_failed", error=f"{type(error).__name__}: {error}")
            stop_owned_processes(state)
        finally:
            state["processes"] = _remaining_processes(state)
            if not state["processes"]:
                state.update(pid=None, create_time=None)
            state["finished_at"] = _timestamp()
            publish()
        if state["processes"]:
            raise RuntimeError("自动评估子进程尚未退出，禁止启动下一项训练")
        return copy.deepcopy(state)
