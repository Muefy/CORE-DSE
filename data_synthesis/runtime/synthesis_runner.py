"""执行固定来源的离线合成，隔离声学重试并管理多进程、进度和完整输出。"""

import copy
import multiprocessing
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
from data_synthesis.output.synthesis_snapshot import create_snapshot
from data_synthesis.runtime.random_seed import RANDOM_RULE_VERSION, make_rng, stage_seed
from data_synthesis.runtime.synthesis_args import resolve_split
from data_synthesis.scene.array_geometry import SceneSamplingError, get_array_positions


_WORKER = {}


def _initialize_worker(context):
    """初始化只读任务上下文并限制数值库线程，避免进程与线程过度竞争。"""
    global _WORKER
    _WORKER = dict(context)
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


def run_generation(config, indexes, scene_sampler, array_positions, entry_path, run_args=None):
    """创建全新数据集、冻结源码，逐 split 合成并发布可训练清单。"""
    root = Path(config["save_root"]).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=False)
    final_args = {key: copy.deepcopy(value) for key, value in config.items() if key != "scenario"}
    information = {
        "schema_version": 2, "random_rule_version": RANDOM_RULE_VERSION,
        "status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
        "args": final_args, "scenario": config["scenario"], "input_identity": indexes["identity"],
        "audio_rule": "split_sample_audio_stream_v2", "completed_counts": {},
        "angle_convention": {"azimuth_deg": "[0,360), +Y=0, +X=90", "elevation_deg": "[-90,90], +Z positive"},
        "level_rule": "mixture_mic0_rms_then_joint_peak_limit",
    }
    info_path = root / "generation_info.json"
    atomic_json(info_path, information)
    try:
        information.update(create_snapshot(root, entry_path, final_args))
        atomic_json(info_path, information)
        with (root / "synthesis_metadata.jsonl").open("x", encoding="utf-8", newline="\n") as details:
            for split in config["splits"]:
                effective = resolve_split(config, split)
                # 测试集可覆盖阵列参数，因此按最终 split 参数取得坐标。
                positions = get_array_positions(effective)
                (root / split).mkdir()
                context = {"config": effective, "indexes": indexes, "scene_sampler": scene_sampler,
                           "array_positions": positions, "root": str(root)}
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
