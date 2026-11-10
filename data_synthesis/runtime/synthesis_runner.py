"""从冻结快照准备素材并合成，管理声学重试、进程和标注发布。"""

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
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

from threadpoolctl import threadpool_limits
from tqdm import tqdm

from data_synthesis.acoustics.rir_rendering import AcousticSamplingError, render_rir
from data_synthesis.audio.audio_plan import plan_audio
from data_synthesis.audio.corpus_index import prepare_indexes
from data_synthesis.audio.waveform_preparation import prepare_waveforms, read_enrollment_waveform
from data_synthesis.mixing.mixture_builder import build_mixture
from data_synthesis.mixing.target_signal import first_significant_index, selected_target_types
from data_synthesis.output.dataset_writer import (
    append_metadata, atomic_json, json_value, publish_manifest, validate_words,
    write_audio_sample, write_enrollment_sample, write_jsonl_manifest,
)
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


def _sample_annotation(audio_plan, rir, config):
    """核验各麦到达的完整词区间，并生成参考麦坐标下的标注。"""
    speakers, frames = [], audio_plan["frames"]
    early_length = round(config["early_ms"] * config["sample_rate"] / 1000)
    for slot, record in enumerate(audio_plan["speaker_audio"]):
        words, transcript = record["words"], record["transcript"]
        label = f"{config['split']}/{audio_plan['sample_id']} 说话人 {record['speaker_id']}"
        validate_words(words, transcript, frames, label)
        delays = [first_significant_index(response, config["significant_threshold"]) for response in rir[:, slot]]
        mic0 = delays[0]
        if words[-1]["end_sample"] + max(delays) > frames:
            raise AcousticSamplingError(f"{label} 的末词到达区间超出混合长度")
        if ("early_reb" in selected_target_types(config["target_type"])
                and config["scenario"] != "harder" and mic0 >= early_length):
            raise AcousticSamplingError(f"{label} 的参考麦首达超出共同早期窗口")
        speakers.append({
            "speaker_index": slot, "speaker_id": record["speaker_id"], "enrollment_id": record["enrollment_id"],
            "transcript": transcript, "words": [
                {"word": word["word"], "start_sample": word["start_sample"] + mic0,
                 "end_sample": word["end_sample"] + mic0}
                for word in words
            ],
        })
    return {"sample_id": audio_plan["sample_id"], "speakers": speakers}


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
            annotation = _sample_annotation(audio_plan, rir, config) if config["annotated"] else None
        except (SceneSamplingError, AcousticSamplingError) as error:
            failures.append({"retry": retry, "type": type(error).__name__, "reason": str(error)})
            continue
        result = build_mixture(
            speaker_audio, noise, rir, scene, config, make_rng(seed, split, index, "mixture_levels"),
            context["array_positions"], noise_type=noise_type,
        )
        row, decoded_stats, target_paths = write_audio_sample(
            context["root"], split, audio_plan["sample_id"], result["mixture"], result["targets"],
            scene["speaker_doas_deg"], config,
        )
        if annotation is not None:
            annotation["target_paths_by_type"] = target_paths
        detail = {
            "split": split, "sample_id": audio_plan["sample_id"], "audio_plan": audio_plan,
            "target_type": result["metadata"]["target_type"], "target_paths_by_type": target_paths,
            "noise_type": noise_type,
            "scene": scene, "acoustics": acoustic_metadata, "mixing": result["metadata"],
            "written_audio": decoded_stats, "retry": retry, "scene_failures": failures,
            "random_seeds": {stage: stage_seed(seed, split, index, stage,
                                              retry=retry if stage in ("scene_geometry", "room_response") else 0)
                             for stage in ("noise_field", "scene_geometry", "room_response", "mixture_levels")},
            "elapsed_seconds": time.monotonic() - started,
        }
        return {"row": row, "detail": json_value(detail), "annotation": annotation}
    raise RuntimeError(f"{split}/{audio_plan['sample_id']} 场景重试耗尽，原始音频未更换：{failures}")


def _iter_results(context):
    """限制在途任务数量，按样本编号产出并及时传播 worker 故障。"""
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
    pending, ready = {}, {}
    next_index = next_output = 0
    try:
        for index in range(min(count, workers * 2)):
            pending[executor.submit(_process_sample, index)] = index
            next_index += 1
        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                ready[pending.pop(future)] = future.result()
            while next_output in ready:
                yield ready.pop(next_output)
                next_output += 1
                if next_index < count:
                    pending[executor.submit(_process_sample, next_index)] = next_index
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


def _write_enrollment_pool(split_root, records, config):
    """写出当前划分的注册池，返回用于校验混合引用的身份索引。"""
    owners = {}
    with write_jsonl_manifest(split_root / "enrollment.jsonl") as stream:
        for record in records:
            enrollment_id = record["enrollment_id"]
            if enrollment_id in owners:
                raise ValueError(f"重复注册标识：{enrollment_id}")
            waveform = read_enrollment_waveform(record, config["sample_rate"])
            row = write_enrollment_sample(split_root, record, waveform, config)
            append_metadata(stream, row)
            owners[enrollment_id] = row["speaker_id"]
    return owners


def _run_prepared_generation(config, scene_sampler, root, information, expected_identity):
    """在已认证的快照进程中预检外部素材，再逐划分生成。"""
    code_root = root / "codes"
    _verify_code_imports(code_root)
    information["status"] = "indexing"
    info_path = root / "generation_info.json"
    atomic_json(info_path, information)
    try:
        indexes = prepare_indexes(config)
        if expected_identity is not None and indexes["identity"] != expected_identity:
            raise ValueError("复现输入与快照记录的语料、对齐索引或注册池身份不一致")
        information["input_identity"] = indexes["identity"]
        information["status"] = "running"
        atomic_json(info_path, information)
        with (root / "synthesis_metadata.jsonl").open("x", encoding="utf-8", newline="\n") as details:
            for split in config["splits"]:
                effective = resolve_split(config, split)
                # 测试集可覆盖阵列参数，因此按最终 split 参数取得坐标。
                positions = get_array_positions(effective)
                split_root = root / split
                split_root.mkdir()
                split_indexes = {name: {split: indexes[name][split]} for name in ("speech", "noise")}
                annotation_context = nullcontext()
                if config["annotated"]:
                    records = indexes["enrollment"][split]
                    owners = _write_enrollment_pool(split_root, records, effective)
                    annotation_context = write_jsonl_manifest(split_root / "annotations.jsonl")
                context = {"config": effective, "indexes": split_indexes, "scene_sampler": scene_sampler,
                           "array_positions": positions, "root": str(root), "code_root": str(code_root)}
                print(f"[{split}] 数量={effective['num_samples']}，通道={len(positions)}，目标={effective['target_type']}，进程={effective['num_workers']}", flush=True)
                rows = []
                with annotation_context as annotations:
                    iterator = _iter_results(context)
                    try:
                        for result in tqdm(iterator, total=effective["num_samples"], desc=f"Generating {split}", mininterval=2):
                            if annotations is not None:
                                annotation = result["annotation"]
                                for speaker in annotation["speakers"]:
                                    if owners.get(speaker["enrollment_id"]) != speaker["speaker_id"]:
                                        raise ValueError(f"注册与目标身份不一致：{split}/{annotation['sample_id']}")
                                append_metadata(annotations, annotation)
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


def run_prepared(entry_path, scene_sampler, *, scenario):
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
            or config["scenario"] != scenario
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
    return _run_prepared_generation(config, scene_sampler, root, information, context["expected_identity"])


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


def run_generation(config, *, entry_path):
    """独占创建目录并冻结入口、阵列定义和配置，再启动实际合成。"""
    entry_path = Path(entry_path).resolve()
    expected_identity = None
    if config["annotated"] and entry_path.parents[1].name == "codes":
        code_root = entry_path.parents[1]
        source_info = verify_snapshot(code_root, entry_path.relative_to(code_root).as_posix())
        expected_identity = source_info.get("input_identity")
        if not expected_identity:
            raise ValueError("原快照没有可用于复现校验的外部素材身份")
    arrays = {}
    for split in config["splits"]:
        effective = resolve_split(config, split)
        arrays[split] = {"array_id": effective["array_id"], "microphone_positions_m": get_array_positions(effective)}
    root = Path(config["save_root"]).expanduser().resolve()
    if root.is_relative_to(Path(config["noise_root"]).resolve()):
        raise ValueError("输出目录不能位于递归扫描的原始噪声库内")
    root.mkdir(parents=True, exist_ok=False)
    final_args = {key: copy.deepcopy(value) for key, value in config.items() if key != "scenario"}
    information = {
        "schema_version": 3, "random_rule_version": RANDOM_RULE_VERSION,
        "status": "preparing", "started_utc": datetime.now(timezone.utc).isoformat(),
        "args": final_args, "scenario": config["scenario"], "arrays": arrays,
        "audio_rule": "word_safe_enrollment_v1" if config["annotated"] else "split_sample_audio_stream_v2",
        "completed_counts": {},
        "angle_convention": {"azimuth_deg": "[0,360), +Y=0, +X=90", "elevation_deg": "[-90,90], +Z positive"},
        "level_rule": "mixture_mic0_rms_then_joint_peak_limit",
    }
    if config["annotated"]:
        information["annotation_timebase"] = {
            "unit": "sample", "interval": "[start_sample,end_sample)", "enrollment": "enrollment_wav",
            "dry": "exact_mic0_delay", "early_reb": "nominal_mic0_first_significant_arrival",
        }
    info_path = root / "generation_info.json"
    process = None
    try:
        atomic_json(info_path, information)
        information.update(create_snapshot(root, entry_path, config))
        context_path = root / "codes" / ".prepared_context.json"
        atomic_json(context_path, {"config": config, "expected_identity": expected_identity})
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
