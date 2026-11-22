"""从冻结快照准备素材并合成，管理声学重试、进程和标注发布。"""

import copy
import hashlib
import json
import math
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

from data.acoustics.rir_rendering import AcousticSamplingError, render_rir
from data.audio.aligned_audio import plan_aligned_speech
from data.audio.audio_plan import _plan_noise_audio, _segment, plan_audio
from data.audio.corpus_index import prepare_indexes
from data.audio.waveform_preparation import prepare_waveforms, read_enrollment_waveform, read_speech_waveform
from data.mixing.mixture_builder import UnusableRenderedAudioError, build_mixture
from data.mixing.target_signal import first_significant_index
from data.output.audio_paths import sample_number
from data.output.dataset_writer import (
    QuantizedSilenceError, append_metadata, atomic_json, json_value, validate_words,
    write_audio_sample, write_enrollment_sample, write_jsonl_manifest, write_split_manifest,
)
from data.output.synthesis_snapshot import create_snapshot, file_sha256, verify_data_imports, verify_snapshot
from data.runtime.random_seed import RANDOM_RULE_VERSION, make_rng, stage_seed
from data.runtime.synthesis_args import resolve_split
from data.scene.array_geometry import SceneSamplingError, get_array_positions


_WORKER = {}
_TIMING_STAGES = ("audio_plan_and_read", "scene_and_rir", "convolution_and_mixing", "wav_write", "wav_readback")


class _StateWriter:
    """主进程定期原子发布阶段和计数，完成数与清单登记数分别记录。"""

    def __init__(self, path, information, interval=2.0):
        self.path, self.information = Path(path), information
        self.interval, self.last_write = interval, float("-inf")

    def __call__(self, progress=None, *, force=False):
        now = time.perf_counter()
        if not force and now - self.last_write < self.interval:
            return
        information = self.information
        information["heartbeat_utc"] = datetime.now(timezone.utc).isoformat()
        if progress is not None:
            elapsed = max(0.0, now - progress.started)
            rate = progress.completed / elapsed if elapsed > 0 else 0.0
            information["progress"] = {
                "phase": information.get("active_phase", progress.label), "split": information.get("current_split"),
                "status": information["status"], "total": progress.total,
                "completed": progress.completed, "written": progress.written if progress.ordered else None,
                "last_written_sample_id": sample_number(progress.written, progress.total)
                if progress.ordered and progress.written else None,
                "elapsed_seconds": elapsed, "samples_per_second": rate,
                "eta_seconds": max(0, progress.total - progress.completed) / rate
                if progress.total is not None and rate > 0 else None,
            }
        elif "progress" in information:
            information["progress"]["status"] = information["status"]
        atomic_json(self.path, information)
        self.last_write = now


class _Progress:
    """在主进程显示阶段计数，重定向时按固定间隔输出文本。"""

    def __init__(self, label, total=None, *, ordered=False, on_update=None):
        """开始一个阶段并记下进度计时起点。"""
        self.label, self.total, self.ordered = label, total, ordered
        self.on_update = on_update
        self.completed = self.written = 0
        self.started = time.perf_counter()
        self.last_report = self.started
        self.bar = tqdm(total=total, desc=label, mininterval=2, unit="条", dynamic_ncols=True) if sys.stderr.isatty() else None
        self.refresh(force=True)

    def set_completed(self, count):
        """按确认完成数刷新，允许完成数先于清单写入数。"""
        delta = count - self.completed
        self.completed = count
        if self.bar is not None:
            self.bar.update(delta)
        self.refresh()

    def refresh(self, *, force=False):
        """定期报告速度与剩余时间，即使暂时没有新结果。"""
        now = time.perf_counter()
        if self.on_update is not None:
            self.on_update(self, force=force)
        interval = 2 if self.bar is not None else 10
        if not force and now - self.last_report < interval:
            return
        self.last_report = now
        if self.bar is not None:
            if self.ordered:
                self.bar.set_postfix_str(f"清单 {self.written}", refresh=False)
            self.bar.refresh()
            return
        elapsed = now - self.started
        rate = self.completed / elapsed if elapsed > 0 else 0
        count = f"{self.completed}/{self.total}" if self.total is not None else str(self.completed)
        fields = [f"[{self.label}] 完成 {count}"]
        if self.ordered:
            fields.append(f"清单 {self.written}")
        if rate > 0:
            fields.append(f"{rate:.2f} 条/s")
            if self.total is not None:
                fields.append(f"预计剩余 {max(0, self.total - self.completed) / rate:.0f} s")
        print("，".join(fields), flush=True)

    def close(self):
        """输出当前最终计数并关闭动态行。"""
        self.refresh(force=True)
        if self.bar is not None:
            self.bar.close()


def _initialize_worker(context):
    """初始化只读任务上下文并限制数值库线程，避免进程与线程过度竞争。"""
    global _WORKER
    _WORKER = dict(context)
    verify_snapshot(context["code_root"])
    verify_data_imports(context["code_root"])
    _WORKER["thread_limit"] = threadpool_limits(limits=int(context["config"]["threads_per_worker"]))
    import pyroomacoustics as pra
    _WORKER["previous_pra_threads"] = pra.constants.get("num_threads")
    pra.constants.set("num_threads", int(context["config"]["threads_per_worker"]))


class _SpeechArrivalError(AcousticSamplingError):
    """固定场景中末词保护不足，应重选该说话人而不是重复同一几何渲染。"""

    def __init__(self, message, speaker_index, delay):
        super().__init__(message)
        self.speaker_index, self.delay = speaker_index, delay


def _sample_annotation(audio_plan, rir, config, *, direct_arrivals=None):
    """核验各麦上的完整词区间，并记录干声与直达声的词时间修正。"""
    speakers, frames = [], audio_plan["frames"]
    kinds = config["target_type"]
    for slot, record in enumerate(audio_plan["speaker_audio"]):
        words, transcript = record["words"], record["transcript"]
        label = f"{config['split']}/{audio_plan['sample_id']} 说话人 {record['speaker_id']}"
        validate_words(words, transcript, frames, label)
        delays = [first_significant_index(response, config["significant_threshold"]) for response in rir[:, slot]]
        mic0 = delays[0]
        last_arrival = max(delays)
        if direct_arrivals is not None:
            direct_mic0 = round(direct_arrivals[0][slot])
            if "direct" in kinds:
                last_arrival = max(last_arrival, math.ceil(max(row[slot] for row in direct_arrivals)))
            if "dry" in kinds:
                last_arrival = max(last_arrival, direct_mic0)
            if words[0]["start_sample"] + direct_mic0 < 0:
                raise ValueError(f"{label} 的物理到达时基首词早于共同裁剪起点")
        if words[-1]["end_sample"] + last_arrival > frames:
            raise _SpeechArrivalError(f"{label} 的末词到达区间超出混合长度", slot, last_arrival)
        speaker = {
            "speaker_index": slot, "speaker_id": record["speaker_id"], "enrollment_id": record["enrollment_id"],
            "transcript": transcript, "words": [
                {"word": word["word"], "start_sample": word["start_sample"] + mic0,
                 "end_sample": word["end_sample"] + mic0}
                for word in words
            ],
        }
        if direct_arrivals is not None:
            for kind in ("direct", "dry"):
                if kind in kinds:
                    speaker[f"{kind}_word_offset_samples"] = direct_mic0 - mic0
        speakers.append(speaker)
    return {"sample_id": audio_plan["sample_id"], "speakers": speakers}


def _mix_with_retries(speaker_audio, noise, rir, scene, config, index, array_positions, noise_type, *,
                      direct_rirs=None, dry_arrivals=None):
    """扩散失败仅重试其专用随机流，每次从相同的电平随机流开始。"""
    failures = []
    attempts = config.get("diffuse_max_retries", 10) if noise_type == "diffuse" else 1
    for retry in range(attempts):
        try:
            result = build_mixture(
                speaker_audio, noise, rir, scene, config,
                make_rng(config["seed"], config["split"], index, "mixture_levels"), array_positions,
                noise_type=noise_type, direct_rirs=direct_rirs, dry_arrivals=dry_arrivals,
                diffuse_rng=make_rng(config["seed"], config["split"], index, "diffuse_noise", retry=retry)
                if noise_type == "diffuse" else None,
            )
        except AcousticSamplingError as error:
            if noise_type != "diffuse":
                raise
            failures.append({"retry": retry, "type": type(error).__name__, "reason": str(error)})
        else:
            return result, retry, failures
    raise RuntimeError(f"扩散噪声重试耗尽：{failures}")


def _replace_speaker(context, audio_plan, speaker_audio, config, index, slot, *, delay=None):
    """在同一说话人的专用随机流内推进，不改变其他素材、场景或电平设置。"""
    previous = audio_plan["speaker_audio"][slot]
    speaker_id = previous["speaker_id"]
    speech_index = context["indexes"]["speech"][config["split"]]
    candidate_config = dict(config)
    if delay is not None:
        # 多留一个采样点，避免毫秒换算在边界处向下舍入。
        candidate_config["target_tail_guard_ms"] = max(
            config["target_tail_guard_ms"], (delay + 1) * 1000.0 / config["sample_rate"],
        )
    candidate_config["target_tail_guard_ms"] = max(
        candidate_config["target_tail_guard_ms"], previous.get("tail_guard_samples", 0) * 1000.0 / config["sample_rate"],
    )
    record = plan_aligned_speech(
        speech_index["files"][speaker_id], speech_index["word_timestamps"], speaker_id, slot,
        speech_index["enrollment_ids"][speaker_id], candidate_config, index, audio_plan["frames"], _segment,
        retry_start=int(previous.get("speech_retry", 0)) + 1,
    )
    waveform = read_speech_waveform(record, config["sample_rate"], audio_plan["frames"])
    audio_plan["speaker_audio"][slot] = record
    speaker_audio[slot] = waveform


def _process_sample(index):
    """对素材、声学及输出采用独立的有界重试，固定说话人与场景。"""
    context = _WORKER
    config = dict(context["config"])
    split, seed = config["split"], config["seed"]
    timings = dict.fromkeys(_TIMING_STAGES, 0.0)
    started = time.perf_counter()
    audio_plan = plan_audio(context["indexes"], config, index)
    speaker_audio, noise = prepare_waveforms(audio_plan, config)
    timings["audio_plan_and_read"] = time.perf_counter() - started
    speaker_count = int(audio_plan["num_speakers"])
    config["num_speakers"] = speaker_count
    noise_type_rng = make_rng(seed, split, index, "noise_field")
    noise_type = "diffuse" if noise_type_rng.rand() < config["diffuse_probability"] else "point"
    started = time.perf_counter()
    try:
        scene = context["scene_sampler"](
            config, make_rng(seed, split, index, "room_parameters"), make_rng(seed, split, index, "scene_geometry"),
            speaker_count, context["array_positions"], noise_type == "point",
        )
    except SceneSamplingError as error:
        raise RuntimeError(f"场景采样失败：{error}") from error
    include_direct = "direct" in config["target_type"]
    include_dry = "dry" in config["target_type"]
    failures = []
    for retry in range(config["sample_max_retries"]):
        try:
            rendered = render_rir(
                scene, config, make_rng(seed, split, index, "room_response", retry=retry),
                include_direct=include_direct,
            )
        except AcousticSamplingError as error:
            failures.append({"retry": retry, "type": type(error).__name__, "reason": str(error)})
            continue
        break
    else:
        raise RuntimeError(f"同一场景的声学重试耗尽：{failures}")
    rir, acoustic_metadata = rendered[:2]
    direct_rirs = rendered[2] if include_direct else None
    direct_arrivals = acoustic_metadata["direct_arrival_samples_after_trim"] if include_direct or include_dry else None
    dry_arrivals = direct_arrivals[0][:speaker_count] if include_dry else None
    timings["scene_and_rir"] = time.perf_counter() - started
    output_failures, diffuse_failures = [], []
    for output_retry in range(config.get("output_max_retries", 10)):
        try:
            annotation = _sample_annotation(audio_plan, rir, config, direct_arrivals=direct_arrivals)
            started = time.perf_counter()
            try:
                result, diffuse_retry, current_failures = _mix_with_retries(
                    speaker_audio, noise, rir, scene, config, index, context["array_positions"], noise_type,
                    direct_rirs=direct_rirs, dry_arrivals=dry_arrivals,
                )
                diffuse_failures.extend({**failure, "output_retry": output_retry} for failure in current_failures)
            finally:
                timings["convolution_and_mixing"] += time.perf_counter() - started
            row, decoded_stats, target_paths = write_audio_sample(
                context["root"], split, audio_plan["sample_id"], result["mixture"], result["targets"],
                scene["speaker_doas_deg"], config, timings=timings,
            )
        except (_SpeechArrivalError, QuantizedSilenceError, UnusableRenderedAudioError) as error:
            slot = error.speaker_index
            noise_failure = isinstance(error, UnusableRenderedAudioError) and error.source_kind == "noise"
            output_failures.append({
                "retry": output_retry, "type": type(error).__name__, "reason": str(error),
                "speaker_index": slot, "source_kind": "noise" if noise_failure else "speech" if slot is not None else "mixture",
                "rejected_audio": copy.deepcopy(audio_plan["noise_audio"] if noise_failure
                                                else audio_plan["speaker_audio"][slot]) if slot is not None or noise_failure else None,
            })
            if slot is None and not noise_failure:
                raise RuntimeError("混合在所选 WAV 编码下全静音，请提高 rms_dbfs 或选择更高精度 wav_subtype") from error
            if output_retry + 1 == config.get("output_max_retries", 10):
                raise RuntimeError(f"输出质量重试耗尽，请检查素材、电平和 WAV 编码：{output_failures}") from error
            started = time.perf_counter()
            if noise_failure:
                audio_plan["noise_audio"] = _plan_noise_audio(
                    context["indexes"]["noise"][split], config, index, audio_plan["frames"],
                    retry_start=int(audio_plan["noise_audio"].get("noise_retry", 0)) + 1,
                )
                _, noise = prepare_waveforms(audio_plan, config)
            else:
                _replace_speaker(context, audio_plan, speaker_audio, config, index, slot, delay=getattr(error, "delay", None))
            timings["audio_plan_and_read"] += time.perf_counter() - started
        else:
            break
    annotation["target_paths_by_type"] = target_paths
    stages = ["noise_field", "room_parameters", "scene_geometry", "room_response", "mixture_levels"]
    if noise_type == "diffuse":
        stages.append("diffuse_noise")
    detail = {
        "split": split, "sample_id": audio_plan["sample_id"], "audio_plan": audio_plan,
        "target_type": result["metadata"]["target_type"], "target_paths_by_type": target_paths,
        "noise_type": noise_type,
        "scene": scene, "acoustics": acoustic_metadata, "mixing": result["metadata"],
        "written_audio": decoded_stats, "retry": retry, "acoustic_failures": failures,
        "diffuse_retry": diffuse_retry, "diffuse_failures": diffuse_failures,
        "output_retry": output_retry, "output_failures": output_failures,
        "random_seeds": {stage: stage_seed(seed, split, index, stage,
                                          retry=retry if stage == "room_response" else diffuse_retry if stage == "diffuse_noise" else 0)
                         for stage in stages},
    }
    return {"row": row, "detail": json_value(detail), "annotation": annotation, "timings": timings}


def _iter_results(context, on_completed, heartbeat):
    """完成即计数并补充任务，限制在途和待写总数，再按编号产出。"""
    count, workers = context["config"]["num_samples"], context["config"]["num_workers"]
    split = context["config"]["split"]
    if workers == 1:
        previous = dict(_WORKER)
        try:
            _initialize_worker(context)
            for index in range(count):
                try:
                    result = _process_sample(index)
                except Exception as error:
                    raise RuntimeError(f"{split}/{sample_number(index + 1, count)} 合成失败：{error}") from error
                on_completed(result)
                yield result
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
        while next_output < count:
            while next_index < count and len(pending) < 2 * workers and len(pending) + len(ready) < 4 * workers:
                pending[executor.submit(_process_sample, next_index)] = next_index
                next_index += 1
            if next_output in ready:
                yield ready.pop(next_output)
                next_output += 1
                continue
            completed, _ = wait(pending, timeout=2, return_when=FIRST_COMPLETED)
            failure = None
            for future in completed:
                index = pending.pop(future)
                try:
                    result = future.result()
                except Exception as error:
                    if failure is None or index < failure[0]:
                        failure = (index, error)
                else:
                    ready[index] = result
                    on_completed(result)
            if failure is not None:
                index, error = failure
                raise RuntimeError(f"{split}/{sample_number(index + 1, count)} 合成失败：{error}") from error
            heartbeat()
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
            if process.is_alive():
                process.kill()
                process.join(timeout=1)
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)


def _write_enrollment_pool(split_root, records, config, progress):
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
            progress.set_completed(len(owners))
    return owners


def _run_prepared_generation(config, scene_sampler, root, information, expected_identity):
    """在已认证的快照进程中预检外部素材，再逐划分生成。"""
    code_root = root / "codes"
    verify_data_imports(code_root)
    information["status"] = "indexing"
    timing = information["timings"] = {"splits": {}}
    info_path = root / "generation_info.json"
    state_writer = _StateWriter(info_path, information)
    state_writer(force=True)
    index_progress = None

    def report_index(label, count, total=None):
        """切换索引子阶段，按已扫描条数更新终端。"""
        nonlocal index_progress
        information["active_phase"] = label
        if index_progress is None or index_progress.label != label:
            if index_progress is not None:
                index_progress.close()
            index_progress = _Progress(label, total, on_update=state_writer)
        index_progress.set_completed(count)

    try:
        started = time.perf_counter()
        try:
            indexes = prepare_indexes(config, progress=report_index)
        finally:
            timing["indexing_wall_seconds"] = time.perf_counter() - started
            if index_progress is not None:
                index_progress.close()
        timing["corpus_cache"] = indexes.get("cache_statistics", {})
        if expected_identity is not None and indexes["identity"] != expected_identity:
            raise ValueError("复现输入与快照记录的语料、词级时间戳或注册池身份不一致")
        information["input_identity"] = indexes["identity"]
        information["status"] = "running"
        state_writer(force=True)
        with (root / "synthesis_metadata.jsonl").open("x", encoding="utf-8", newline="\n") as details:
            for split in config["splits"]:
                _generate_split(config, scene_sampler, root, indexes, split, details, information, state_writer=state_writer)
                state_writer(force=True)
        information["status"] = "completed"
        information.pop("active_phase", None)
        information.pop("current_split", None)
    except BaseException as error:
        information["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        information["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        information["finished_utc"] = datetime.now(timezone.utc).isoformat()
        state_writer(force=True)
    print(f"合成完成：{root}", flush=True)
    return str(root)


def _generate_split(config, scene_sampler, root, indexes, split, details, information, *, state_writer=None):
    """写出注册池，核验并发布样本与标注，清理空暂存目录。"""
    effective = resolve_split(config, split)
    positions = get_array_positions(effective)
    split_root = root / split
    split_root.mkdir()
    stats = information["timings"]["splits"][split] = {}
    records = indexes["enrollment"][split]
    information["current_split"] = split
    information["active_phase"] = f"{split} 注册池写入"
    progress = _Progress(information["active_phase"], len(records), on_update=state_writer)
    try:
        owners = _write_enrollment_pool(split_root, records, effective, progress)
    finally:
        stats["enrollment_wall_seconds"] = time.perf_counter() - progress.started
        stats["enrollment_written"] = progress.completed
        progress.close()
    split_indexes = {name: {split: indexes[name][split]} for name in ("speech", "noise")}
    context = {"config": effective, "indexes": split_indexes, "scene_sampler": scene_sampler,
               "array_positions": positions, "root": str(root), "code_root": str(root / "codes")}
    count = effective["num_samples"]
    print(f"[{split}] 数量={count}，通道={len(positions)}，目标={effective['target_type']}，进程={effective['num_workers']}", flush=True)
    information["active_phase"] = f"{split} 样本生成"
    progress = _Progress(information["active_phase"], count, ordered=True, on_update=state_writer)
    stage_totals = stats["worker_stage_seconds_sum"] = dict.fromkeys(_TIMING_STAGES, 0.0)

    def on_completed(result):
        """累计已核验样本的 worker 耗时和完成计数。"""
        for stage, elapsed in result["timings"].items():
            stage_totals[stage] += elapsed
        progress.set_completed(progress.completed + 1)

    try:
        with (write_split_manifest(root, split, count) as append_row,
              write_jsonl_manifest(split_root / "annotations.jsonl") as annotations):
            iterator = _iter_results(context, on_completed, progress.refresh)
            try:
                for result in iterator:
                    annotation = result["annotation"]
                    for speaker in annotation["speakers"]:
                        if owners.get(speaker["enrollment_id"]) != speaker["speaker_id"]:
                            raise ValueError(f"注册与目标身份不一致：{split}/{annotation['sample_id']}")
                    append_metadata(annotations, annotation)
                    detail = result["detail"]
                    append_metadata(details, detail)
                    append_row(result["row"], detail["target_paths_by_type"])
                    progress.written += 1
                    progress.refresh()
            finally:
                iterator.close()
            details.flush()
            information["active_phase"] = f"{split} 清单发布"
    finally:
        elapsed = time.perf_counter() - progress.started
        stats.update(generation_wall_seconds=elapsed, samples_completed=progress.completed,
                     manifest_rows_written=progress.written,
                     samples_per_second=progress.completed / elapsed if elapsed > 0 else 0.0)
        progress.close()
    try:
        (split_root / ".staging").rmdir()
    except FileNotFoundError:
        pass
    information["completed_counts"][split] = progress.written
    if state_writer is not None:
        state_writer(progress, force=True)
    print(f"[{split}] 已校验并发布清单，共 {progress.written} 条", flush=True)


def _evaluate_completed_test(root, config, information):
    """发布后按所选 ASR 和批量参数评估混合，保留音频供失败时补评。"""
    try:
        from utils.evaluation.mixture_evaluation import evaluate_test_mixture

        result = evaluate_test_mixture(
            root, sample_rate=config["sample_rate"],
            num_channels=len(information["arrays"]["test"]["microphone_positions_m"]),
            min_free_vram_gib=config["mixture_eval_min_free_vram_gib"],
            resource_root=config["mixture_eval_resource_root"],
            asr=config.get("mixture_eval_asr"),
            metric_batch_size=config.get("mixture_eval_metric_batch_size", 8),
            metric_cpu_workers=config.get("mixture_eval_metric_cpu_workers", 32),
            metric_prefetch_batches=config.get("mixture_eval_metric_prefetch_batches", 2),
        )
    except Exception as error:
        directory = root / "test" / "metrics"
        directory.mkdir(exist_ok=True)
        state_path = directory / "run.json"
        result = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
        if not state_path.is_file():
            atomic_json(state_path, result)
    if result["status"] == "failed":
        print(f"[test] 混合评估失败：{result.get('error')}，记录见 {root / 'test' / 'metrics' / 'run.json'}",
              flush=True)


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
    if Path(config["save_root"]).resolve() != root or config != information["args"]:
        raise ValueError("prepared参数与冻结任务记录不一致")
    verify_data_imports(code_root)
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
    generated = _run_prepared_generation(config, scene_sampler, root, information, context["expected_identity"])
    if "test" in config["splits"] and config["mixture_eval_enabled"]:
        _evaluate_completed_test(root, config, information)
    return generated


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
    if entry_path.parents[1].name == "codes":
        code_root = entry_path.parents[1]
        source_info = verify_snapshot(code_root, entry_path.relative_to(code_root).as_posix())
        expected_identity = source_info.get("input_identity")
        if not expected_identity:
            raise ValueError("原快照没有可用于复现校验的外部素材身份")
    arrays = {}
    for split in config["splits"]:
        effective = resolve_split(config, split)
        arrays[split] = {"array_id": effective["array_id"], "microphone_positions_m": get_array_positions(effective)}
    root = Path(config["save_root"])
    if root.resolve().is_relative_to(Path(config["noise_root"]).resolve()):
        raise ValueError("输出目录不能位于递归扫描的原始噪声库内")
    root.mkdir(parents=True, exist_ok=False)
    information = {
        "schema_version": 8, "random_rule_version": RANDOM_RULE_VERSION,
        "status": "preparing", "started_utc": datetime.now(timezone.utc).isoformat(),
        "args": copy.deepcopy(config), "dimension": config["dimension"], "arrays": arrays,
        "audio_rule": "word_safe_content_checked_v2",
        "completed_counts": {},
        "angle_convention": {"azimuth_deg": "[0,360), +Y=0, +X=90", "elevation_deg": "[-90,90], +Z positive"},
        "level_rule": "mixture_mic0_rms_then_joint_peak_limit",
        "annotation_timebase": {
            "unit": "sample", "interval": "[start_sample,end_sample)", "enrollment": "enrollment_wav",
            "dry": "rounded_mic0_direct_arrival_with_dry_word_offset_samples",
            "early_reb": "nominal_mic0_first_significant_arrival",
            "direct": "rounded_mic0_direct_arrival_with_direct_word_offset_samples",
        },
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
        if information.get("status") not in ("failed", "interrupted", "completed"):
            information["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            information["error"] = {"type": type(error).__name__, "message": str(error)}
            information["finished_utc"] = datetime.now(timezone.utc).isoformat()
            atomic_json(info_path, information)
        raise
    return str(root)
