"""启动冻结推理评估并应用音频保留策略，兼容历史模型、设备和子进程树。"""

import ast
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil
from omegaconf import OmegaConf

from utils.inference.inference_config import (
    absolute_path, read_inference_options, read_json, resolve_auto_test_csv, resolve_metric_runtime,
    supply_legacy_metric_switches, validate_save_audio_count, write_yaml,
)
from utils.inference.inference_progress import consume_progress
from utils.runtime.processes import collect_processes, live_process, process_identity, terminate_processes
from utils.runtime.progress_display import ProgressDisplay


DSE_TASKS = {"extraction_2d", "extraction_3d"}


def map_device_tokens(gpu_ids, visible=None):
    """将父进程可见编号转换为实际 CUDA 设备 token。"""
    if not isinstance(gpu_ids, list) or any(type(item) is not int or item < 0 for item in gpu_ids) or len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("gpu_ids 必须为不重复的非负整数列表")
    if visible is None:
        return [str(item) for item in gpu_ids]
    tokens = [item.strip() for item in visible.split(",") if item.strip()]
    if not tokens or "-1" in tokens or (gpu_ids and max(gpu_ids) >= len(tokens)):
        raise ValueError(f"GPU 分配超出当前 CUDA_VISIBLE_DEVICES：{visible!r}")
    result = [tokens[index] for index in gpu_ids]
    if len(result) != len(set(result)):
        raise ValueError("GPU 映射包含重复设备")
    return result


def _device_options(options, context):
    """在任何 Torch 导入前确定子进程 mask，并保留真实设备来源元数据。"""
    runtime = options["runtime"]
    current = os.environ.get("CUDA_VISIBLE_DEVICES")
    if context is not None:
        if not isinstance(context, dict) or context.get("device") not in {"cpu", "cuda"}:
            raise ValueError("device_context 必须声明 cpu 或 cuda")
        device = context["device"]
        tokens = list(context.get("device_tokens", []))
        if device == "cuda":
            if not tokens or any(not isinstance(item, str) or not item or item == "-1" for item in tokens) or len(tokens) != len(set(tokens)):
                raise ValueError("原训练 GPU token 缺失或不合法")
            if current is not None:
                visible = {item.strip() for item in current.split(",") if item.strip()}
                if any(item not in visible for item in tokens):
                    raise RuntimeError("原训练 GPU 已不在当前父进程可见设备内，禁止切换到其他 GPU")
        else:
            tokens = []
        runtime["device"] = device
    else:
        device = str(runtime.get("device", "auto"))
        ids = OmegaConf.to_container(runtime.get("gpu_ids", []), resolve=True) if OmegaConf.is_config(runtime.get("gpu_ids")) else list(runtime.get("gpu_ids", []))
        tokens = [] if device == "cpu" or device == "auto" and current in {"", "-1"} else map_device_tokens(ids, current)
    runtime["gpu_ids"] = list(range(len(tokens)))
    return tokens, {"device": device, "device_tokens": tokens, "cuda_visible_devices": current,
                    "inherited": context is not None, "training_context": context}


def _metric_options(options, execution):
    """在冻结入口校验前解析评估设备，保持父进程不导入 Torch。"""
    runtime = options["runtime"]
    if "metric_device" not in runtime:
        return
    device, tokens = execution["device"], execution["device_tokens"]
    if device == "auto" and runtime["metric_device"] == "auto" and tokens:
        environment = os.environ.copy()
        environment.update(CUDA_VISIBLE_DEVICES=",".join(tokens), PYTHONDONTWRITEBYTECODE="1")
        command = [sys.executable, "-B", "-c", "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')"]
        probe = subprocess.run(command, env=environment, capture_output=True, text=True, check=True, timeout=30)
        device = probe.stdout.strip()
    elif device == "auto":
        device = "cuda" if tokens else "cpu"
    resolve_metric_runtime(runtime, device, len(tokens))


def _legacy_dns_options(options, code_root):
    """移除旧冻结入口不支持的冗余 DNS 选项，拒绝改变独立设备语义。"""
    runtime = options["runtime"]
    if "metric_dns_device" not in runtime:
        return
    source = Path(code_root) / "utils" / "inference" / "inference_config.py"
    if source.is_file() and any(isinstance(node, ast.Constant) and node.value == "metric_dns_device"
                                for node in ast.walk(ast.parse(source.read_text(encoding="utf-8")))):
        return
    enabled = options.get("metrics", {}).get("non_intrusive", {}).get("dnsmos", False)
    if options.get("mode") != "infer" and enabled and runtime["metric_dns_device"] not in (None, runtime["metric_device"]):
        raise ValueError("此冻结入口不支持独立指定 DNSMOS 设备；启用 DNSMOS 时须将 metric_dns_device 与 metric_device 设为相同设备")
    runtime.pop("metric_dns_device")


def _frozen_entry(experiment, kind="inference"):
    """只定位已记录且校验通过的冻结推理代码，不扫描或猜测模型。"""
    info = read_json(experiment / "codes" / "experiment_info.json")
    inference = info.get(kind)
    if not isinstance(inference, dict) or not inference.get("entry"):
        raise ValueError("实验没有冻结推理入口；本入口仅适用于已保存推理工具的新实验")
    code_root = (experiment / "codes").resolve()
    training_checksums, inference_checksums = info.get("code_sha256"), inference.get("code_sha256")
    if (not isinstance(training_checksums, dict) or not training_checksums
            or not isinstance(inference_checksums, dict) or not inference_checksums
            or inference["entry"] not in inference_checksums):
        raise ValueError("冻结推理信息缺少完整的 code_sha256 校验表")
    if any(training_checksums[key] != value for key, value in inference_checksums.items() if key in training_checksums):
        raise ValueError("训练与推理冻结校验表存在冲突")
    checksums = {**training_checksums, **inference_checksums}
    for section in ("inference", "visualization"):
        extra = info.get(section)
        if not extra:
            continue
        declared = extra.get("code_sha256")
        if not isinstance(declared, dict) or not declared or extra.get("entry") not in declared:
            raise ValueError(f"冻结 {section} 缺少非空源码清单或入口")
        if any(checksums[key] != value for key, value in declared.items() if key in checksums):
            raise ValueError("冻结源码校验表存在冲突")
        checksums.update(declared)
    for relative, checksum in checksums.items():
        if (not isinstance(relative, str) or Path(relative).is_absolute() or ".." in Path(relative).parts
                or not isinstance(checksum, str) or len(checksum) != 64
                or any(character not in "0123456789abcdef" for character in checksum)):
            raise ValueError("冻结推理校验表包含非法路径或 SHA256")
        path = (code_root / relative).resolve()
        if not path.is_relative_to(code_root) or not path.is_file():
            raise FileNotFoundError(f"冻结推理源码不存在或越界：{relative}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"冻结推理源码 SHA256 不一致：{relative}")
    actual_python = {path.relative_to(code_root).as_posix() for path in code_root.rglob("*.py") if path.is_file()}
    declared_python = {relative for relative in checksums if Path(relative).suffix == ".py"}
    if actual_python != declared_python:
        raise ValueError(f"冻结源码清单与实际 .py 不一致，未记录={sorted(actual_python-declared_python)}，缺失={sorted(declared_python-actual_python)}")
    entry = (code_root / inference["entry"]).resolve()
    if not entry.is_relative_to(code_root) or not entry.is_file():
        raise FileNotFoundError(f"冻结推理入口不存在或越界：{entry}")
    # 静态核对本地导入闭包，避免删掉一项校验记录后仍执行未记录的 helper。
    for relative in checksums:
        path = code_root / relative
        if path.suffix != ".py":
            continue
        package = list(Path(relative).parts[:-1])
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                prefix = package[:len(package) - node.level + 1] if node.level else []
                module = ".".join(prefix + ([node.module] if node.module else []))
                names = [module, *[f"{module}.{alias.name}" for alias in node.names]]
            for name in names:
                if not name:
                    continue
                candidate = code_root.joinpath(*name.split("."))
                for dependency in (candidate.with_suffix(".py"), candidate / "__init__.py"):
                    if dependency.is_file() and dependency.relative_to(code_root).as_posix() not in checksums:
                        raise ValueError(f"冻结校验表缺少本地依赖：{dependency.relative_to(code_root)}")
    return entry, inference


def _uses_output_suffix(directory, inference):
    """从校验过的冻结源码识别测试集命名及输出目录规则。"""
    relative = Path("utils/inference/inference_output.py")
    codes = (directory / "codes").resolve()
    path = (codes / relative).resolve()
    checksum = inference.get("code_sha256", {}).get(relative.as_posix())
    if not path.is_relative_to(codes) or not checksum:
        raise ValueError("冻结推理输出模块不存在或未记录")
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != checksum:
        raise ValueError("冻结推理输出模块的 SHA256 不一致")
    syntax = ast.parse(source, filename=str(path))
    # 自动数据集命名与输出后缀在同一版本引入。
    return any(isinstance(node, ast.FunctionDef) and node.name == "output_directory" for node in syntax.body)


def resolve_frozen_test_csv(options, experiment, inference, prediction_run=None):
    """与冻结入口对齐测试集名称，并识别早期启动器生成的兼容目录。"""
    legacy_layout = not _uses_output_suffix(experiment, inference)
    resolve_auto_test_csv(options, experiment, preserve_test_name=legacy_layout)
    if legacy_layout and prediction_run:
        root = absolute_path(prediction_run, experiment)
        datasets = options.get("datasets")
        if (OmegaConf.is_list(datasets) and not (root / "test" / "run.json").is_file()
                and any(OmegaConf.is_dict(dataset) and dataset.get("name") == "test" for dataset in datasets)):
            candidate = OmegaConf.create(OmegaConf.to_container(options, resolve=False))
            resolve_auto_test_csv(candidate, experiment)
            # 仅已有清单的运行沿用当时新启动器预先解析的名称。
            for dataset, resolved in zip(datasets, candidate["datasets"]):
                if OmegaConf.is_dict(dataset) and dataset.get("name") == "test":
                    name = resolved.get("name")
                    if name and (root / name / "model" / "outputs.csv").is_file():
                        dataset["name"] = name
    return legacy_layout


def _monitor_process(process, identity, known, event_file, result, on_started, on_event,
                     progress_file=None, display=None):
    """监控冻结入口的生命周期与独立显示流，异常时先清理子进程。"""
    previous_event = None
    progress_offset = 0
    try:
        while True:
            exited = process.poll() is not None
            living = collect_processes(identity, known)
            if on_started:
                on_started({**identity, "processes": living})
            if Path(event_file).is_file():
                event = read_json(event_file)
                if event != previous_event:
                    result.update({key: event.get(key) for key in result if key in event})
                    if on_event:
                        on_event(event)
                    elif progress_file is None or not Path(progress_file).is_file():
                        print(f"inference status={event.get('status')} stage={event.get('stage', event.get('status'))} run_dir={event.get('run_dir')}", flush=True)
                    previous_event = event
            if progress_file is not None:
                progress_offset = consume_progress(progress_file, progress_offset, display)
            if exited:
                return
            time.sleep(0.1)
    except BaseException:
        collect_processes(identity, known)
        terminate_processes(list(known.values()))
        raise


def _only_control_processes(identities):
    """仅识别 multiprocessing 的标准资源跟踪或 forkserver 控制进程。"""
    for identity in identities:
        process = live_process(identity)
        if process is None:
            continue
        command = " ".join(process.cmdline())
        if not any(marker in command for marker in ("from multiprocessing.resource_tracker import main", "from multiprocessing.forkserver import main")):
            return False
    return bool(identities)


def _retain_completed_audio(run_dir, options, limit, *, legacy_layout=False):
    """在冻结流程成功退出后应用保留策略，完整指标及输入记录保持不变。"""
    from utils.inference.inference_output import retain_prediction_audio, write_json

    run = Path(run_dir).resolve()
    for dataset in options["datasets"]:
        folder = run / dataset["name"]
        path = folder / "run.json"
        info = read_json(path)
        for output in options["output_names"]:
            state = info["outputs"][output]
            if state.get("status") != "completed" or (options.get("mode") != "infer"
                    and state.get("evaluation_status") != "completed"):
                raise ValueError(f"输出尚未完成，不能裁剪音频：{folder}/{output}")
            samples = [{**sample, "target_count": state.get("prediction_counts", {}).get(sample["sample_id"])}
                       for sample in state["input_identity"]["samples"]]
            state["audio_retention"] = retain_prediction_audio(folder, output, samples, limit, legacy_layout=legacy_layout)
            directory = output if legacy_layout else f"{output}_output"
            state["manifest_sha256"] = hashlib.sha256((folder / directory / "outputs.csv").read_bytes()).hexdigest()
        write_json(path, info)
        config_path = folder / "config.yaml"
        if config_path.is_file():
            saved = OmegaConf.load(config_path)
            for output in options["output_names"]:
                if "outputs" in saved:
                    saved["outputs"][output]["save_audio_count"] = limit
                else:
                    saved["save_audio_count"] = limit
            write_yaml(config_path, OmegaConf.to_container(saved, resolve=False))


def _frozen_count_parameter(experiment):
    """只读冻结 forward 声明，恢复分离模型是否接受显式目标数量。"""
    information = read_json(Path(experiment) / "codes/experiment_info.json")
    module, _, name = information["model_class"].rpartition(".")
    source = Path(experiment) / "codes" / (module.replace(".", "/") + ".py")
    tree = ast.parse(source.read_text(encoding="utf-8"))
    for declaration in tree.body:
        if isinstance(declaration, ast.ClassDef) and declaration.name == name:
            forward = next((item for item in declaration.body
                            if isinstance(item, ast.FunctionDef) and item.name == "forward"), None)
            if forward is None:
                raise ValueError("冻结分离模型未直接声明 forward，无法安全推断目标数量接口")
            positional = list(forward.args.args)
            defaults = [None] * (len(positional) - len(forward.args.defaults)) + list(forward.args.defaults)
            for argument, default in zip(positional + list(forward.args.kwonlyargs),
                                         defaults + list(forward.args.kw_defaults)):
                if argument.arg == "target_count":
                    return {"required": default is None}
            return None
    raise ValueError("冻结源码缺少记录中的分离模型类")


def _coordinator_git_revision(entry):
    """读取实际推理协调器所在工作区的 Git 提交。"""
    root = Path(entry).resolve().parents[2]
    if not (root / ".git").exists():
        return None
    try:
        result = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=root, timeout=3,
                                check=True, capture_output=True, text=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def _launch_frozen_tool(experiment_dir, config_path=None, overrides=None, replace_sections=None,
                        on_started=None, on_event=None, device_context=None, tool="inference", reuse_completed_predictions=False,
                        dse_doa_entry=None, use_sample_ids=False):
    """独立执行冻结推理并返回状态；中断时清理整棵子进程树后重新抛出。"""
    result = {"status": "failed", "run_dir": None, "error": None}
    process, known, identity = None, {}, None
    display = ProgressDisplay() if tool == "inference" else None
    try:
        experiment = absolute_path(experiment_dir, Path.cwd())
        entry, inference = _frozen_entry(experiment, kind=tool)
        localization = inference.get("supports_localization", False)
        supports_flac = inference.get("supports_flac_output", False)
        if (tool == "inference" and not localization and dse_doa_entry is None
                and not (supports_flac and inference.get("supports_parallel_metrics")
                         and inference.get("supports_zero_based_audio_names"))):
            current_entry = Path(__file__).resolve().parents[2] / "scripts/inference" / inference["entry"]
            if not current_entry.is_file():
                raise ValueError("当前项目缺少兼容的推理入口，无法发布零基命名的 FLAC 或使用新版评估协调器")
            dse_doa_entry = current_entry
        path = Path(config_path).expanduser().resolve() if config_path is not None else experiment / "codes" / inference["config"]
        options = read_inference_options(path, overrides, replace_sections)
        if (tool == "inference" and config_path is None and not supports_flac
                and options.get("save_audio_count") == 100
                and "save_audio_count" not in (overrides or {}) and "save_audio_count" not in (replace_sections or {})):
            # 沿用旧快照作为缺省配置时，以当前全量保留缺省值替换旧缺省值。
            options["save_audio_count"] = None
        legacy_retention = (tool == "inference" and not localization and dse_doa_entry is None
                            and not inference.get("supports_audio_retention"))
        audio_limit = validate_save_audio_count(options.get("save_audio_count")) if tool == "inference" else None
        if legacy_retention:
            options.pop("save_audio_count", None)
        if type(reuse_completed_predictions) is not bool:
            raise ValueError("reuse_completed_predictions 必须为布尔值")
        if reuse_completed_predictions and (tool != "inference" or options.get("mode") != "infer_evaluate" or list(options.get("output_names", [])) != ["model"]):
            raise ValueError("自动原始输出复用只适用于 infer_evaluate 且 output_names=[model]")
        options["experiment_dir"] = str(experiment)
        if dse_doa_entry is not None:
            worker_output = "model_output" if _uses_output_suffix(experiment, inference) else "model"
            resolve_auto_test_csv(options, experiment)
            entry = dse_doa_entry
        elif localization:
            resolve_auto_test_csv(options, experiment)
        elif tool == "inference":
            resolve_frozen_test_csv(options, experiment, inference, options.get("prediction_run"))
            if not inference.get("supports_multi_asr"):
                text_enabled = any(options.get("metrics", {}).get("text", {}).get(key, False)
                                   for key in ("wer", "cer"))
                if "asr" in options and text_enabled and options.get("mode") != "infer":
                    raise ValueError("此冻结入口不支持多 ASR，请使用所属旧配置，或在新评估流程中评估已有音频")
                options.pop("asr", None)
                options.get("runtime", {}).pop("metric_batch_size", None)
            unavailable = supply_legacy_metric_switches(
                options, supports_speech_metrics=inference.get("supports_speech_metrics", False),
                supports_cer=inference.get("supports_cer", False),
            )
            if unavailable:
                print(f"[评估] 历史冻结入口使用原有指标，需单独补评 {', '.join(unavailable)}", flush=True)
            if not inference.get("supports_reference_target_type"):
                if options.get("target_type") is not None and options.get("mode") != "infer":
                    raise ValueError("此实验的冻结推理入口早于 target_type 参考选择功能")
                options.pop("target_type", None)
        if localization and options.get("mode") == "evaluate":
            # 复评直接读取 NPZ，包含更换网格时的 CPU 重解码。
            options["runtime"]["device"], options["runtime"]["gpu_ids"] = "cpu", []
            device_context = None
        tokens, execution = _device_options(options, device_context)
        _metric_options(options, execution)
        if tool == "inference" and dse_doa_entry is None:
            _legacy_dns_options(options, experiment / "codes")
        with tempfile.TemporaryDirectory(prefix="core_dse_inference_") as temporary:
            folder = Path(temporary)
            effective = folder / "config.yaml"
            write_yaml(effective, OmegaConf.to_container(options, resolve=False))
            spec = {"experiment_dir": str(experiment), "config_path": str(effective),
                    "event_file": str(folder / "event.json"), "result_file": str(folder / "result.json"),
                    "execution_device": execution, "reuse_completed_predictions": reuse_completed_predictions}
            if dse_doa_entry is not None:
                spec["dse_worker_output"] = worker_output
                if use_sample_ids:
                    spec["use_sample_ids"] = True
                revision = _coordinator_git_revision(dse_doa_entry)
                if revision is not None:
                    spec["coordinator_git_revision"] = revision
                training_task = read_json(experiment / "codes/experiment_info.json").get("task")
                if training_task is None:
                    import yaml

                    training_task = yaml.safe_load((experiment / "config.yaml").read_text(encoding="utf-8"))["task"]
                if training_task == "separation":
                    spec["frozen_count_parameter"] = _frozen_count_parameter(experiment)
            if display is not None:
                spec["progress_file"] = str(folder / "progress.jsonl")
            spec_path = folder / "job.json"
            spec_path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
            environment = os.environ.copy()
            environment.update(CUDA_VISIBLE_DEVICES=",".join(tokens), PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1",
                               CORE_DSE_INFERENCE_JOB=str(spec_path))
            for key in ("CORE_DSE_INFERENCE_PARTITION", "CORE_DSE_INFERENCE_EVENT_FILE"):
                environment.pop(key, None)
            log_path = folder / "launch.log"
            with log_path.open("w", encoding="utf-8") as log:
                process = subprocess.Popen([sys.executable, "-B", str(entry)], cwd=entry.parent,
                                           env=environment, stdout=log, stderr=subprocess.STDOUT, close_fds=True)
                identity = process_identity(psutil.Process(process.pid))
                _monitor_process(process, identity, known, spec["event_file"], result, on_started, on_event,
                                 spec.get("progress_file"), display)
            living = collect_processes(identity, known)
            if living:
                controllers = _only_control_processes(living)
                terminate_processes(living)
                if not controllers:
                    raise RuntimeError("冻结推理入口结束时仍残留子进程，已清理")
            if Path(spec["result_file"]).is_file():
                result = read_json(spec["result_file"])
            else:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
                raise RuntimeError(f"冻结入口退出码={process.returncode}，没有完整运行结果：\n{tail}")
            if process.returncode != 0 and result.get("status") == "completed":
                raise RuntimeError(f"冻结入口异常退出，退出码={process.returncode}")
            if legacy_retention and result.get("status") == "completed":
                _retain_completed_audio(result["run_dir"], options, audio_limit,
                                        legacy_layout=not _uses_output_suffix(experiment, inference))
            if tool == "inference" and not localization and result.get("status") == "completed":
                from utils.evaluation.evaluation_output import normalize_nisqa_reports

                for dataset in options["datasets"]:
                    directory = Path(result["run_dir"]) / dataset["name"]
                    normalize_nisqa_reports(directory)
                    from utils.evaluation.report_migration import migrate_reports

                    if options.get("mode") != "infer":
                        migrate_reports(directory, OmegaConf.to_container(options["metrics"], resolve=True), dry_run=False)
    except KeyboardInterrupt:
        if identity is not None:
            collect_processes(identity, known)
        terminate_processes(list(known.values()))
        result.update(status="cancelled", error="用户中断推理")
        if on_event:
            on_event(result)
        raise
    except Exception as error:
        if identity is not None:
            collect_processes(identity, known)
        terminate_processes(list(known.values()))
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
    finally:
        if display is not None:
            display.close()
    if on_event:
        on_event(result)
    elif display is not None and result["status"] == "completed":
        display.message(f"推理评估已完成：{result['run_dir']}")
    return result


def launch_frozen_inference(experiment_dir, config_path=None, overrides=None, replace_sections=None,
                            on_started=None, on_event=None, device_context=None, reuse_completed_predictions=False):
    """独立执行冻结推理，保留自动评估和队列使用的进程与事件协议。"""
    return _launch_frozen_tool(experiment_dir, config_path, overrides, replace_sections,
                              on_started, on_event, device_context, tool="inference", reuse_completed_predictions=reuse_completed_predictions)


def launch_frozen_visualization(experiment_dir, config_path=None, overrides=None, replace_sections=None):
    """仅按用户手动调用执行冻结可视化，与训练自动流程分离。"""
    return _launch_frozen_tool(experiment_dir, config_path, overrides, replace_sections, tool="visualization")


def inference_entry_main(entry_path, model_class, expected_task, config_path, overrides=None, replace_sections=None,
                         probe_class=None, *, use_sample_ids=False):
    """按实验任务启动冻结入口，或用当前协调器调度历史 DSE 模型及新版评估。"""
    entry = Path(entry_path).resolve()
    frozen = entry.parent.name == "codes" and (entry.parent / "experiment_info.json").is_file()
    job_file = os.environ.get("CORE_DSE_INFERENCE_JOB")
    job = read_json(job_file) if job_file else {}
    if frozen:
        recorded_entry, _ = _frozen_entry(entry.parent.parent)
        if recorded_entry != entry:
            raise ValueError("直接运行的入口不是本实验记录的冻结入口")
        from utils.inference.inference_engine import execute_frozen_inference

        return execute_frozen_inference(entry, model_class, expected_task, job.get("config_path", config_path),
                                        overrides=overrides, replace_sections=replace_sections, job=job, probe_class=probe_class)
    if "dse_worker_output" in job:
        from utils.inference.inference_engine import execute_frozen_inference

        recorded_entry, _ = _frozen_entry(Path(job["experiment_dir"]))
        return execute_frozen_inference(recorded_entry, None, expected_task, job["config_path"], job=job)
    try:
        options = read_inference_options(config_path, overrides, replace_sections)
        experiment = OmegaConf.select(options, "experiment_dir")
        if not experiment:
            raise ValueError("项目推理入口必须在 cfg_infer.yaml 中填写 experiment_dir")
        experiment = absolute_path(experiment, entry.parents[2])
        saved_task = OmegaConf.load(experiment / "config.yaml").get("task")
        extraction_to_doa = expected_task == "doa_separation" and saved_task in DSE_TASKS
        if saved_task != expected_task and not extraction_to_doa:
            raise ValueError(f"项目推理入口任务 {expected_task} 与目标实验 {saved_task} 不一致")
        if extraction_to_doa or use_sample_ids:
            return _launch_frozen_tool(experiment, config_path, overrides, replace_sections,
                                       dse_doa_entry=entry, use_sample_ids=use_sample_ids)
        information = read_json(experiment / "codes" / "experiment_info.json")
        if expected_task == "localization_3d":
            return launch_frozen_inference(experiment, config_path, overrides, replace_sections)
        if not information.get("inference", {}).get("supports_parallel_metrics"):
            return _launch_frozen_tool(experiment, config_path, overrides, replace_sections, dse_doa_entry=entry)
        if saved_task in DSE_TASKS:
            needs_current_metrics = ("asr" in options or "metric_batch_size" in options.get("runtime", {}))
            if needs_current_metrics and not information.get("inference", {}).get("supports_multi_asr"):
                return _launch_frozen_tool(experiment, config_path, overrides, replace_sections, dse_doa_entry=entry)
        return launch_frozen_inference(experiment, config_path, overrides, replace_sections)
    except Exception as error:
        return {"status": "failed", "run_dir": None, "error": f"{type(error).__name__}: {error}"}
