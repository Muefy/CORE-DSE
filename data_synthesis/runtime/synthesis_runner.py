"""先冻结再由快照子进程执行合成，隔离声学重试并管理进程及完整输出。"""

import copy
import hashlib
import json
import multiprocessing
import os
import secrets
import signal
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

from threadpoolctl import threadpool_limits
from tqdm import tqdm

from data_synthesis.acoustics.rir_rendering import AcousticSamplingError, render_rir
from data_synthesis.audio.audio_plan import plan_audio
from data_synthesis.audio.waveform_preparation import prepare_waveforms
from data_synthesis.mixing.mixture_builder import build_mixture
from data_synthesis.output.dataset_writer import append_metadata, atomic_json, json_value, publish_manifest, write_audio_sample
from data_synthesis.output.synthesis_snapshot import create_snapshot, file_sha256, verify_snapshot
from data_synthesis.runtime.random_seed import RANDOM_RULE_VERSION, make_rng, stage_seed
from data_synthesis.runtime.synthesis_args import resolve_split
from data_synthesis.scene.array_geometry import SceneSamplingError, get_array_positions


_WORKER = {}


def _verify_code_imports(code_root):
    """拒绝在冻结任务中混入原工作区或其他目录的合成模块。"""
    code_root = Path(code_root).resolve()
    for name, module in list(sys.modules.items()):
        if name.startswith("data_synthesis.") and getattr(module, "__file__", None):
            path = Path(module.__file__).resolve()
            if not path.is_relative_to(code_root):
                raise RuntimeError(f"实际合成模块不来自冻结代码：{name} -> {path}")


def _initialize_worker(context):
    """初始化只读任务上下文并限制数值库线程，避免进程与线程过度竞争。"""
    global _WORKER
    _WORKER = dict(context)
    verify_snapshot(context["code_root"])
    _verify_code_imports(context["code_root"])
    _WORKER["thread_limit"] = threadpool_limits(limits=int(context["config"]["threads_per_worker"]))
    import pyroomacoustics as pra
    _WORKER["previous_pra_threads"] = pra.constants.get("num_threads")
    pra.constants.set("num_threads", int(context["config"]["threads_per_worker"]))


def _process_sample(index):
    """固定来源及人数，仅对场景/RIR的可行性错误进行有界重试。"""
    context = _WORKER
    config = copy.deepcopy(context["config"])
    split, seed = config["split"], config["seed"]
    audio_plan = plan_audio(context["indexes"], config, index)
    speaker_audio, noise = prepare_waveforms(audio_plan, config)
    speaker_count = int(audio_plan["num_speakers"])
    config["num_speakers"] = speaker_count
    noise_type_rng = make_rng(seed, split, index, "noise_field")
    noise_type = "diffuse" if noise_type_rng.rand() < config["diffuse_probability"] else "point"
    failures, started = [], time.monotonic()
    for retry in range(config["sample_max_retries"]):
        try:
            scene = context["scene_sampler"](
                config, make_rng(seed, split, index, "scene_geometry", retry=retry), speaker_count,
                context["array_positions"], noise_type == "point",
            )
            rir, acoustic_metadata = render_rir(scene, config, make_rng(seed, split, index, "room_response", retry=retry))
        except (SceneSamplingError, AcousticSamplingError) as error:
            failures.append({"retry": retry, "type": type(error).__name__, "reason": str(error)})
            continue
        result = build_mixture(
            speaker_audio, noise, rir, scene, config, make_rng(seed, split, index, "mixture_levels"),
            context["array_positions"], noise_type=noise_type,
        )
        row, decoded_stats = write_audio_sample(
            context["root"], split, audio_plan["sample_id"], result["mixture"], result["targets"],
            scene["speaker_doas_deg"], config,
        )
        detail = {
            "split": split, "sample_id": audio_plan["sample_id"], "audio_plan": audio_plan,
            "target_type": config["target_type"], "noise_type": noise_type,
            "scene": scene, "acoustics": acoustic_metadata, "mixing": result["metadata"],
            "written_audio": decoded_stats, "retry": retry, "scene_failures": failures,
            "random_seeds": {stage: stage_seed(seed, split, index, stage,
                                              retry=retry if stage in ("scene_geometry", "room_response") else 0)
                             for stage in ("noise_field", "scene_geometry", "room_response", "mixture_levels")},
            "elapsed_seconds": time.monotonic() - started,
        }
        return {"row": row, "detail": json_value(detail)}
    raise RuntimeError(f"{split}/{audio_plan['sample_id']} 场景重试耗尽，原始音频未更换：{failures}")


def _iter_results(context):
    """限制在途任务数量，传播 worker 故障并结束剩余进程。"""
    count, workers = context["config"]["num_samples"], context["config"]["num_workers"]
    if workers == 1:
        previous = dict(_WORKER)
        try:
            _initialize_worker(context)
            for index in range(count):
                yield _process_sample(index)
        finally:
            import pyroomacoustics as pra
            if "previous_pra_threads" in _WORKER:
                pra.constants.set("num_threads", _WORKER["previous_pra_threads"])
            controller = _WORKER.get("thread_limit")
            if controller:
                controller.restore_original_limits()
            _WORKER.clear()
            _WORKER.update(previous)
        return
    executor = ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
        initializer=_initialize_worker, initargs=(context,),
    )
    pending, next_index = set(), 0
    try:
        for index in range(min(count, workers * 2)):
            pending.add(executor.submit(_process_sample, index))
            next_index += 1
        while pending:
            completed, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                yield future.result()
                if next_index < count:
                    pending.add(executor.submit(_process_sample, next_index))
                    next_index += 1
    except BaseException:
        for future in pending:
            future.cancel()
        processes = list((getattr(executor, "_processes", None) or {}).values())
        for process in processes:
            if process.is_alive():
                process.terminate()
        deadline = time.monotonic() + 10
        for process in processes:
            process.join(timeout=max(0.0, deadline - time.monotonic()))
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)


def _run_prepared_generation(config, indexes, scene_sampler, root, information):
    """仅在已认证的快照子进程内逐划分生成，不覆盖或接续既有输出。"""
    code_root = root / "codes"
    _verify_code_imports(code_root)
    information["status"] = "running"
    info_path = root / "generation_info.json"
    atomic_json(info_path, information)
    try:
        with (root / "synthesis_metadata.jsonl").open("x", encoding="utf-8", newline="\n") as details:
            for split in config["splits"]:
                effective = resolve_split(config, split)
                # 测试集可覆盖阵列参数，因此按最终 split 参数取得坐标。
                positions = get_array_positions(effective)
                (root / split).mkdir()
                context = {"config": effective, "indexes": indexes, "scene_sampler": scene_sampler,
                           "array_positions": positions, "root": str(root), "code_root": str(code_root)}
                print(f"[{split}] 数量={effective['num_samples']}，通道={len(positions)}，目标={effective['target_type']}，进程={effective['num_workers']}", flush=True)
                rows = []
                iterator = _iter_results(context)
                try:
                    for result in tqdm(iterator, total=effective["num_samples"], desc=f"Generating {split}", mininterval=2):
                        append_metadata(details, result["detail"])
                        rows.append(result["row"])
                finally:
                    iterator.close()
                details.flush()
                publish_manifest(root, split, rows, effective["num_samples"])
                information["completed_counts"][split] = len(rows)
                atomic_json(info_path, information)
        information["status"] = "completed"
    except BaseException as error:
        information["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        information["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        information["finished_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_json(info_path, information)
    print(f"合成完成：{root}", flush=True)
    return str(root)


def run_prepared(entry_path, scene_sampler):
    """接收启动器持有的内部上下文；普通main调用返回None且不复用输出目录。"""
    supplied_root = os.environ.get("CORE_DSE_PREPARED_ROOT")
    token = os.environ.get("CORE_DSE_PREPARED_TOKEN")
    if supplied_root is None and token is None:
        return None
    if not supplied_root or not token:
        raise ValueError("冻结启动上下文缺少根目录或owned token")
    root = Path(supplied_root).resolve()
    entry_path = Path(entry_path).resolve()
    code_root = root / "codes"
    if not entry_path.is_relative_to(code_root):
        raise ValueError("内部prepared入口不属于指定冻结目录")
    information = verify_snapshot(code_root, entry_path.relative_to(code_root).as_posix())
    prepared = information.get("prepared_context")
    if information.get("status") != "prepared" or not isinstance(prepared, dict):
        raise FileExistsError("内部上下文已消费或目录不是新建prepared任务，拒绝覆盖")
    digest = hashlib.sha256(token.encode("ascii")).hexdigest()
    if not secrets.compare_digest(digest, str(prepared.get("token_sha256", ""))):
        raise ValueError("内部prepared token不匹配")
    context_path = code_root / ".prepared_context.json"
    if not context_path.resolve().is_relative_to(code_root.resolve()):
        raise ValueError("prepared上下文路径超出冻结目录")
    if file_sha256(context_path) != prepared.get("sha256"):
        raise ValueError("prepared上下文校验失败")
    with context_path.open("r", encoding="utf-8") as stream:
        context = json.load(stream)
    config = context["config"]
    if (Path(config["save_root"]).resolve() != root
            or config["scenario"] != entry_path.stem.removeprefix("generate_")
            or config["scenario"] != information["scenario"]
            or {key: value for key, value in config.items() if key != "scenario"} != information["args"]):
        raise ValueError("prepared参数与冻结任务记录不一致")
    _verify_code_imports(code_root)
    os.environ.pop("CORE_DSE_PREPARED_ROOT", None)
    os.environ.pop("CORE_DSE_PREPARED_TOKEN", None)
    information["execution"] = {
        "mode": "frozen_subprocess", "code_root": str(code_root),
        "prepared_context_sha256": prepared["sha256"],
    }
    information.pop("prepared_context")
    # 该文件仅供本次启动交接，消费后不留下重复的永久参数JSON。
    context_path.unlink()
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _interrupt_handler)
    return _run_prepared_generation(config, context["indexes"], scene_sampler, root, information)


def _interrupt_handler(signum, frame):
    """将启动器发出的中断转换为可触发worker清理的KeyboardInterrupt。"""
    raise KeyboardInterrupt()


def _stop_subprocess(process):
    """中断本次拥有的进程组，超时后仅终止该生成子进程及其后代。"""
    if process.poll() is not None:
        return
    try:
        if os.name == "nt":
            process.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(process.pid, signal.SIGINT)
        process.wait(timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        if process.poll() is None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], check=False,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)


def run_generation(config, indexes, scene_sampler, array_positions, entry_path, run_args=None):
    """独占创建目录并冻结代码，由新进程从codes执行实际生成。"""
    root = Path(config["save_root"]).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=False)
    final_args = {key: copy.deepcopy(value) for key, value in config.items() if key != "scenario"}
    information = {
        "schema_version": 2, "random_rule_version": RANDOM_RULE_VERSION,
        "status": "preparing", "started_utc": datetime.now(timezone.utc).isoformat(),
        "args": final_args, "scenario": config["scenario"], "input_identity": indexes["identity"],
        "audio_rule": "split_sample_audio_stream_v2", "completed_counts": {},
        "angle_convention": {"azimuth_deg": "[0,360), +Y=0, +X=90", "elevation_deg": "[-90,90], +Z positive"},
        "level_rule": "mixture_mic0_rms_then_joint_peak_limit",
    }
    info_path = root / "generation_info.json"
    process = None
    try:
        atomic_json(info_path, information)
        information.update(create_snapshot(root, entry_path, final_args))
        context_path = root / "codes" / ".prepared_context.json"
        atomic_json(context_path, {"config": config, "indexes": indexes})
        token = secrets.token_hex(32)
        information["prepared_context"] = {
            "sha256": file_sha256(context_path),
            "token_sha256": hashlib.sha256(token.encode("ascii")).hexdigest(),
        }
        information["status"] = "prepared"
        atomic_json(info_path, information)
        environment = dict(os.environ, CORE_DSE_PREPARED_ROOT=str(root), CORE_DSE_PREPARED_TOKEN=token,
                           PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
        options = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        process = subprocess.Popen([sys.executable, "-B", str(root / "codes" / "reproduce.py")],
                                   cwd=root / "codes", env=environment, **options)
        result = process.wait()
        with info_path.open("r", encoding="utf-8") as stream:
            information = json.load(stream)
        if result != 0 or information.get("status") != "completed":
            raise RuntimeError(f"冻结合成子进程失败：exit={result}，状态={information.get('status')}，"
                               f"详情={information.get('error')}")
    except BaseException as error:
        if process is not None:
            _stop_subprocess(process)
        if info_path.is_file():
            with info_path.open("r", encoding="utf-8") as stream:
                information = json.load(stream)
        if information.get("status") not in ("failed", "interrupted"):
            information["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            information["error"] = {"type": type(error).__name__, "message": str(error)}
            information["finished_utc"] = datetime.now(timezone.utc).isoformat()
            atomic_json(info_path, information)
        raise
    return str(root)
