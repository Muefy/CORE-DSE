"""共享任务索引并编排底座与冻结 Probe 训练，分离保存策略和训练身份并记录完整进度。"""

import copy
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from utils.data.batch_adapter import collate_batch
from utils.data.data_sampler import GlobalBatchSampler, ValidationBatchSampler
from utils.data.metadata_cache import prepared_csv_sha256, prepared_training_metadata, target_annotation_sha256
from utils.training.atomic_io import read_json
from utils.training.checkpoint_manager import CheckpointManager, load_model_weights
from utils.training.distributed_training import rank_zero_call
from utils.training.experiment_snapshot import _write_json_atomic, record_resume, validate_resume_code
from utils.training.optimizer_scheduler import OptimizerScheduler, create_optimizer
from utils.training.probe_checkpoint_manager import ProbeCheckpointManager, file_sha256, resolve_probe_checkpoint
from utils.training.probe_training_config import WORKFLOW_KINDS, effective_stage_config
from utils.training.probe_training_engine import ProbeTrainingEngine, probe_head_module
from utils.training.random_seed import seed_worker
from utils.training.training_engine import TrainingEngine
from utils.training.training_logger import TrainingLogger
from utils.training.startup_logger import startup_phase, startup_session, startup_span


def is_probe_workflow(config):
    """只识别显式记录的两条 Probe 链，不按 network 名称猜模型。"""
    return config.get("workflow_kind") in WORKFLOW_KINDS


def probe_total_epochs(config):
    """给队列报告完整 workflow 长度，K<6 的消融只运行底座阶段。"""
    enabled = config["workflow_kind"] != "spatial_probe" or config["network_config"].get("doa_injection_depth", 6) == 6
    return config["trainer"]["epochs"] + (config["probe"]["epochs"] if enabled else 0)


def workflow_identity(config, components, index_sha256=None, *, annotations_sha256=None):
    """记录研究语义、实际组件、索引和所选标注身份，允许设备、worker及数据根迁移。"""
    data = {}
    for name in ("train_dataset", "validation_dataset"):
        options = config[name]
        data[name] = {"rules": {key: value for key, value in options.items() if key != "csv_path"},
                      "csv_sha256": index_sha256[name] if index_sha256 is not None else (
                          prepared_csv_sha256(options["csv_path"]) or file_sha256(options["csv_path"]))}
        if options.get("target_type") is not None:
            data[name]["annotations_sha256"] = (
                annotations_sha256[name] if annotations_sha256 is not None
                else target_annotation_sha256(options["csv_path"], options["target_type"])
            )
    definition = {"schema": 1, "workflow_kind": config["workflow_kind"], "components": components,
                  "task": config["task"], "network_config": config["network_config"], "probe": config["probe"],
                  "trainer": {key: value for key, value in config["trainer"].items() if key not in {"exp_path", "micro_batch_size", "validation_batch_size", "checkpoint_interval_ratio"}},
                  "optimizer": config["optimizer"], "scheduler": config["scheduler"], "loss": config["loss"],
                  "runtime": {key: config["runtime"][key] for key in ("seed", "deterministic")}, "data": data}
    return hashlib.sha256(json.dumps(definition, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def _saved_workflow_identity(config, information):
    """从快照的索引及标注指纹重建工作流身份，保留旧快照的索引读取方式。"""
    indices = information.get("data_indices", {})
    splits = (("train_dataset", "train"), ("validation_dataset", "validation"))
    saved_indices = {section: indices[split]["sha256"] for section, split in splits} if {"train", "validation"} <= set(indices) else None
    annotations = {}
    for section, split in splits:
        if config[section].get("target_type") is not None:
            digest = indices.get(split, {}).get("annotations", {}).get("sha256")
            if not digest:
                raise ValueError(f"Probe workflow 快照缺少 {split} 目标标注指纹")
            annotations[section] = digest
    return workflow_identity(config, information["components"], saved_indices, annotations_sha256=annotations)


def _workflow_file(directory):
    """返回实验内唯一阶段控制文件。"""
    return Path(directory) / "checkpoints" / "workflow.json"


def _log(directory, message):
    """只追加阶段转换与异常，不重复各阶段逐轮历史。"""
    path = Path(directory) / "logs" / "workflow.log"
    with path.open("a", encoding="utf-8") as stream:
        stream.write(f"{datetime.now().astimezone().isoformat(timespec='seconds')} {message}\n")


def _initial_state(config, identity):
    """建立不包含模型或虚构优化器的 workflow 控制记录。"""
    return {"schema": 1, "workflow_kind": config["workflow_kind"], "identity": identity, "status": "pending",
            "stage1": {"status": "pending", "best": None}, "stage2": {"status": "pending", "heads": {}},
            "execution_device": None}


def _restore_log(directory, stage, progress):
    """依据已提交进度修复阶段 CSV，不创建模型或 Dataset。"""
    configuration = __import__("yaml").safe_load((Path(directory) / "config.yaml").read_text(encoding="utf-8"))
    logger = TrainingLogger(directory, tensorboard=configuration["runtime"]["tensorboard"], resume_epoch=progress["epoch"], log_dir=Path(directory) / "logs" / stage)
    try:
        logger.restore_history(progress["history"])
    finally:
        logger.close()


def inspect_probe_workflow(experiment_dir, repair=False):
    """读取阶段完成状态；repair 时从完整进度恢复控制记录和各阶段历史。"""
    directory = Path(experiment_dir).expanduser().resolve()
    config = __import__("yaml").safe_load((directory / "config.yaml").read_text(encoding="utf-8"))
    information = read_json(directory / "codes" / "experiment_info.json")
    if not is_probe_workflow(config):
        raise ValueError("不是受支持的 Probe workflow")
    identity = _saved_workflow_identity(config, information)
    location = _workflow_file(directory)
    state = read_json(location) if location.is_file() else _initial_state(config, identity)
    if state.get("identity") != identity or state.get("workflow_kind") != config["workflow_kind"]:
        raise ValueError("Probe workflow 配置、组件或索引身份已改变")
    if repair:
        validate_resume_code(directory, directory / "codes")
    # 已发布的最终控制记录可供 evaluate 只读使用，无须读取权重 Tensor。
    if state["status"] != "completed" or repair:
        first = directory / "checkpoints" / "stage1"
        progress_path = first / "progress.tar"
        if progress_path.is_file():
            manager = CheckpointManager(directory, checkpoint_dir=first)
            progress = manager.load_progress() if repair else torch.load(progress_path, map_location="cpu", weights_only=False)
            if progress["identity"].get("workflow_identity") != identity:
                raise ValueError("阶段一断点不属于当前 workflow")
            state["stage1"]["status"] = "completed" if progress["epoch"] >= config["trainer"]["epochs"] else "running"
            state["execution_device"] = progress.get("execution_device")
            if repair:
                _restore_log(directory, "stage1", progress)
            if state["stage1"]["status"] == "completed":
                best = progress["rankings"]["best"]
                if best is None:
                    raise ValueError("阶段一 LOSS 榜为空，不能猜测 Probe 底座")
                path = first / best["file"]
                artifact = {"file": path.relative_to(directory).as_posix(), "sha256": file_sha256(path),
                            "epoch": best["epoch"], "metric": "loss"}
                if state["stage1"].get("best") and state["stage1"]["best"] != artifact:
                    raise ValueError("阶段二已绑定的 LOSS-best 底座发生变化")
                state["stage1"]["best"] = artifact
        enabled = config["workflow_kind"] != "spatial_probe" or config["network_config"].get("doa_injection_depth", 6) == 6
        if state["stage1"]["status"] == "completed" and not enabled:
            state["stage2"].update(status="skipped", reason="doa_injection_depth<6，仅运行底座消融")
        second = directory / "checkpoints" / "stage2" / "progress.tar"
        if second.is_file():
            manager = ProbeCheckpointManager(directory, config["probe"]["feature_names"])
            progress = manager.load_progress() if repair else torch.load(second, map_location="cpu", weights_only=False)
            if progress["identity"]["workflow_identity"] != identity or progress["base_model"]["sha256"] != state["stage1"]["best"]["sha256"]:
                raise ValueError("阶段二身份或冻结底座与 workflow 不一致")
            state["stage2"]["status"] = "completed" if progress["epoch"] >= config["probe"]["epochs"] else "running"
            state["execution_device"] = progress.get("execution_device")
            if state["stage2"]["status"] == "completed":
                state["stage2"]["heads"] = {name: {**item, "file": f"checkpoints/stage2/{item['file']}"}
                                               for name, item in progress["rankings"]["heads"].items()}
            if repair:
                _restore_log(directory, "stage2", progress)
        state["status"] = "completed" if state["stage1"]["status"] == "completed" and state["stage2"]["status"] in {"completed", "skipped"} else "running"
        if repair:
            _write_json_atomic(location, state)
    best = state["stage1"].get("best")
    heads = state["stage2"].get("heads", {}) if state["stage2"]["status"] == "completed" else {}
    if best:
        base_path = (directory / best["file"]).resolve()
        if not base_path.is_relative_to(directory / "checkpoints") or not base_path.is_file() or file_sha256(base_path) != best["sha256"]:
            raise ValueError("已绑定底座缺失、越界或内容改变")
    return {"workflow_kind": config["workflow_kind"], "status": state["status"],
            "stage1_completed": state["stage1"]["status"] == "completed",
            "stage2_completed": state["stage2"]["status"] in {"completed", "skipped"},
            "base_checkpoint": str(directory / best["file"]) if best else None,
            "base_sha256": best["sha256"] if best else None, "base_epoch": best["epoch"] if best else None,
            "head_checkpoints": {"probe_" + name: str(directory / item["file"]) for name, item in heads.items()},
            "head_metadata": copy.deepcopy(heads), "execution_device": state["execution_device"],
            "epoch": probe_total_epochs(config) if state["status"] == "completed" else 0,
            "target_epochs": probe_total_epochs(config), "config": config, "identity": identity}


def validate_probe_resume(experiment_dir, config, components=None):
    """在实例化训练组件前核对完整 workflow 语义和冻结源码。"""
    directory = Path(experiment_dir).resolve()
    info = read_json(directory / "codes" / "experiment_info.json")
    expected = components or info["components"]
    original = __import__("yaml").safe_load((directory / "config.yaml").read_text(encoding="utf-8"))
    if _saved_workflow_identity(original, info) != workflow_identity(config, expected):
        raise ValueError("Probe 恢复改变了阶段、模型、损失、数据或调度，请新建实验")
    validate_resume_code(directory, directory / "codes")


def resolve_probe_artifacts(experiment_dir, output_names):
    """返回已绑定底座与所选独立 MSE-best 的明确身份，供推理和绘图共用。"""
    directory = Path(experiment_dir).resolve()
    state = inspect_probe_workflow(directory)
    if not state["stage1_completed"]:
        raise ValueError("Probe 底座阶段尚未完成")
    base = resolve_probe_checkpoint(directory, "model")
    heads = {}
    mapping = {"probe_ce": "ce", **{f"probe_layer_{index}": f"layer_{index}" for index in range(1, 7)}}
    for name in output_names:
        if name == "model":
            continue
        if name not in mapping:
            raise ValueError(f"未知 Probe 输出：{name}")
        path = resolve_probe_checkpoint(directory, name)
        item = state["head_metadata"][mapping[name]]
        heads[mapping[name]] = {**item, "file": str(path)}
    return {"workflow_kind": state["workflow_kind"], "base": {"file": str(base), "sha256": state["base_sha256"], "epoch": state["base_epoch"]}, "heads": heads}


def _loaders(config, Dataset, rank, world_size, device):
    """复用统一 Dataset 和全局采样，不新增 Probe 专用数据格式。"""
    train, valid = Dataset(**config["train_dataset"]), Dataset(**config["validation_dataset"])
    trainer, runtime = config["trainer"], config["runtime"]
    sampler = GlobalBatchSampler(train, trainer["global_batch_size"], trainer["micro_batch_size"], rank=rank,
                                 world_size=world_size, samples_per_epoch=trainer["samples_per_epoch"], seed=runtime["seed"],
                                 cover_all_samples=config["task"] == "extraction_2d")
    validation = ValidationBatchSampler(valid, trainer["validation_batch_size"], rank, world_size)
    options = {"num_workers": runtime["num_workers"], "collate_fn": collate_batch, "worker_init_fn": seed_worker,
               "persistent_workers": False, "pin_memory": device.type == "cuda"}
    return (DataLoader(train, batch_sampler=sampler, generator=torch.Generator().manual_seed(runtime["seed"] + 10000 + rank), **options),
            DataLoader(valid, batch_sampler=validation, generator=torch.Generator().manual_seed(runtime["seed"] + 20000 + rank), **options))


def _state_sha256(state):
    """按明确键序和原始 Tensor 字节记录公共初始化内容。"""
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(f"{name}:{value.dtype}:{tuple(value.shape)}".encode())
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def initialize_base(Model, config):
    """Spatial 各 K/模式从规范 K6 复制全部公共键，其他模型保持原构造。"""
    if config["workflow_kind"] != "spatial_probe":
        return Model(**config["network_config"]), None
    reference = copy.deepcopy(config["network_config"])
    reference.update(doa_injection_depth=6, layer_condition_fusion_mode="zero_condition")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config["runtime"]["seed"])
        canonical = Model(**reference)
        initial_checkpoint = config["runtime"].get("init_checkpoint")
        if initial_checkpoint:
            canonical.load_state_dict(load_model_weights(initial_checkpoint), strict=True)
        canonical_state = canonical.state_dict()
        after = torch.get_rng_state()
        model = Model(**config["network_config"])
    current = model.state_dict()
    if any(name not in canonical_state or current[name].shape != canonical_state[name].shape for name in current):
        raise ValueError("Spatial 消融存在规范 K6 未包含或形状不同的公共键")
    common = {name: canonical_state[name] for name in current}
    model.load_state_dict(common, strict=True)
    if any(not torch.equal(model.state_dict()[name], value) for name, value in common.items()):
        raise ValueError("Spatial 规范公共初始化复制失败")
    torch.set_rng_state(after)
    record = {"canonical_depth": 6, "canonical_mode": "zero_condition", "seed": config["runtime"]["seed"],
              "canonical_sha256": _state_sha256(canonical_state), "common_sha256": _state_sha256(common), "common_keys": len(common)}
    if initial_checkpoint:
        record["init_checkpoint"] = {"file": str(Path(initial_checkpoint).expanduser().resolve()),
                                     "sha256": file_sha256(initial_checkpoint)}
    return model, record


def _stage1(rank, config, world_size, device, directory, identity, components, entry_path):
    """显式组装普通底座组件，仅注入阶段目录和独立身份。"""
    Model, Dataset, Loss, Task = (components[name] for name in ("Model", "Dataset", "Loss", "Task"))
    effective = effective_stage_config(config, "stage1")
    loaders = _loaders(effective, Dataset, rank, world_size, device)
    resuming = (directory / "checkpoints" / "stage1" / "progress.tar").is_file()
    with startup_span("模型初始化", rank):
        model, initialization = (Model(**config["network_config"]), None) if resuming else initialize_base(Model, config)
        model = model.to(device)
        if not resuming and config["workflow_kind"] != "spatial_probe" and effective["runtime"]["init_checkpoint"]:
            model.load_state_dict(load_model_weights(effective["runtime"]["init_checkpoint"]), strict=True)
    if initialization is not None:
        def record_initialization():
            """保存规范 K6 初始化身份，不写额外模型副本。"""
            path = directory / "codes" / "experiment_info.json"
            information = read_json(path)
            information["initialization"] = initialization
            _write_json_atomic(path, information)
        rank_zero_call(record_initialization)
    loss = Loss(**effective["loss"]).to(device)
    task = Task(model, loss, dimension=2 if config["task"] == "extraction_2d" else 3).to(device)
    with startup_span("DDP包装", rank):
        wrapped = DistributedDataParallel(task, device_ids=[device.index] if device.type == "cuda" else None) if world_size > 1 else task
    optimizer = create_optimizer(model.parameters(), effective["optimizer"])
    scheduler = OptimizerScheduler(optimizer, effective["scheduler"], effective["trainer"]["epochs"] * loaders[0].batch_sampler.updates_per_epoch)
    from utils.evaluation.validation_metrics import SpeechMetrics
    engine = TrainingEngine(effective, task, wrapped, *loaders, optimizer, scheduler,
                            SpeechMetrics(sample_rate=effective["validation_dataset"]["sample_rate"]), entry_path,
                            rank, world_size, device, stage="stage1", workflow_identity=identity)
    engine.fit()


def _stage2(rank, config, world_size, device, directory, identity, components, state):
    """加载已固定的 LOSS-best，只训练新建读出器并维护独立优化器。"""
    Model, Probe, Dataset = (components[name] for name in ("Model", "Probe", "Dataset"))
    effective = effective_stage_config(config, "stage2")
    with startup_span("底座模型初始化", rank):
        base = Model(**config["network_config"]).to(device)
        base_path = resolve_probe_checkpoint(directory, "model")
        base.load_state_dict(load_model_weights(base_path), strict=True)
    names = config["probe"]["feature_names"]
    crm = config["workflow_kind"] == "jnf_probe"
    with startup_span("Probe模型初始化", rank):
        probe = Probe(input_channels=base.ce_output_dim) if crm else Probe({name: base.probe_feature_channels[name] for name in names})
        probe = probe.to(device)
    loss = components["ProbeLoss"](**effective["loss"]).to(device)
    task = components["ProbeTask"](base, probe, loss, "crm" if crm else "complex_spectrum", names,
                                     dimension=2 if config["task"] == "extraction_2d" else 3,
                                     crm_decode_clip=config["probe"].get("crm_decode_clip", 0.999999)).to(device)
    with startup_span("DDP包装", rank):
        wrapped = DistributedDataParallel(task, device_ids=[device.index] if device.type == "cuda" else None) if world_size > 1 else task
    loaders = _loaders(effective, Dataset, rank, world_size, device)
    optimizers = {name: create_optimizer(probe_head_module(probe, task.kind, name).parameters(), effective["optimizer"]) for name in names}
    schedulers = {name: OptimizerScheduler(value, effective["scheduler"], effective["trainer"]["epochs"] * loaders[0].batch_sampler.updates_per_epoch)
                  for name, value in optimizers.items()}
    ProbeTrainingEngine(directory, effective, task, wrapped, *loaders, optimizers, schedulers,
                        state["base_artifact"], identity, rank, world_size, device).fit()


def run_probe_stages(rank, config, world_size, port, components, entry_path):
    """在实际训练进程内只初始化尚未完成的阶段。"""
    from utils.training.training_launcher import training_process
    directory = Path(os.environ["CORE_DSE_PREPARED_EXPERIMENT"]).resolve()
    names = {name: f"{value.__module__}.{value.__qualname__}" for name, value in components.items()}
    identity = workflow_identity(config, names)
    stage = os.environ.get("CORE_DSE_PROBE_STAGE")
    if stage not in {"stage1", "stage2"}:
        raise ValueError("Probe 实际训练子进程缺少明确阶段协议")
    if rank == 0:
        _log(directory, f"{stage} worker pid={os.getpid()} world_size={world_size}")
    with training_process(rank, config, world_size, port) as device:
        state = rank_zero_call(lambda: inspect_probe_workflow(directory))
        if stage == "stage1":
            if state["stage1_completed"]:
                return
            _stage1(rank, config, world_size, device, directory, identity, components, entry_path)
        else:
            if not state["stage1_completed"]:
                raise ValueError("阶段二不得早于底座完成")
            if state["stage2_completed"]:
                return
            state["base_artifact"] = {"file": str(Path(state["base_checkpoint"]).relative_to(directory)),
                                      "sha256": state["base_sha256"], "epoch": state["base_epoch"]}
            _stage2(rank, config, world_size, device, directory, identity, components, state)


def launch_probe_workflow(worker, config):
    """复用冻结监督进程；已完成 workflow 仅修复进度，不创建训练组件。"""
    from utils.training.frozen_training import run_frozen_training
    from utils.training.training_launcher import _spawn_training
    if not os.environ.get("CORE_DSE_PREPARED_EXPERIMENT"):
        return run_frozen_training(worker, config)
    directory = Path(os.environ["CORE_DSE_PREPARED_EXPERIMENT"]).resolve()
    with startup_session(directory):
        return _launch_probe_stages(worker, config, directory, _spawn_training)


def _launch_probe_stages(worker, config, directory, spawn_training):
    """在同一索引准备上下文中依次启动未完成的 Probe 阶段。"""
    validate_probe_resume(directory, config)
    completed = inspect_probe_workflow(directory, repair=True)
    if config["runtime"]["resume_path"]:
        record_resume(directory, config)
        _log(directory, f"workflow 恢复启动 status={completed['status']}")
    else:
        _log(directory, f"workflow 启动 status={completed['status']}")
    if completed["status"] != "completed":
        runtime = config["runtime"]
        cuda = runtime["device"] == "cuda" or runtime["device"] == "auto" and torch.cuda.is_available()
        world_size = len(runtime["gpu_ids"]) if cuda else runtime["cpu_processes"]
        for stage in ("stage1", "stage2"):
            effective = effective_stage_config(config, stage)
            if effective["trainer"]["global_batch_size"] % (world_size * effective["trainer"]["micro_batch_size"]):
                raise ValueError("Probe global batch size 不能整除 GPU 数与 micro-batch size")
        with prepared_training_metadata(config, directory):
            for stage in ("stage1", "stage2"):
                completed = inspect_probe_workflow(directory, repair=True)
                if completed[stage + "_completed"]:
                    continue
                _log(directory, f"{stage} 开始独立训练子进程")
                previous_stage = os.environ.get("CORE_DSE_PROBE_STAGE")
                os.environ["CORE_DSE_PROBE_STAGE"] = stage
                try:
                    with startup_phase(stage):
                        spawn_training(worker, config, world_size)
                finally:
                    if previous_stage is None:
                        os.environ.pop("CORE_DSE_PROBE_STAGE", None)
                    else:
                        os.environ["CORE_DSE_PROBE_STAGE"] = previous_stage
                completed = inspect_probe_workflow(directory, repair=True)
                _log(directory, f"{stage} 训练树已退出并提交完整进度")
    if completed["status"] != "completed":
        raise RuntimeError("Probe 两阶段尚未完成")
    return {"training_status": "completed", "experiment_dir": str(directory), "execution_device": completed["execution_device"]}
