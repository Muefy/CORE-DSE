"""读取 WAV 或 FLAC 预测，分片运行后处理并发布 FLAC 增强音频和参考报告。"""

import csv
import hashlib
import json
import multiprocessing as mp
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
from filelock import FileLock

from utils.inference.inference_data import file_sha256, json_sha256, waveform_sha256
from utils.inference.inference_output import (
    PREDICTION_AUDIO_FORMATS, PREDICTION_FIELDS, read_predictions, require_full_prediction_audio,
    validate_predictions, write_csv, write_json, write_pcm16_flac,
)
from utils.inference.postfilter_evaluation import evaluate_postfilter, migrated_postfilter_compatible, prepare_postfilter_evaluation
from utils.inference.postfilter_models import load_postfilter, resolve_model_files


_enhance = None


def _read_source(audio_dir, limit):
    """按显式限额选择已保存的混合样本，拒绝将裁剪清单误作完整测试集。"""
    if audio_dir.name != "audio" or audio_dir.parent.name != "model_output":
        raise ValueError(f"应指定已有的 model_output/audio 目录：{audio_dir}")
    state = json.loads((audio_dir.parents[1] / "run.json").read_text(encoding="utf-8"))["outputs"]["model"]
    if limit is None:
        require_full_prediction_audio(state, "全量后处理")
    retention = state.get("audio_retention", {})
    saved, total = retention.get("saved_samples"), retention.get("total_samples")
    if limit is not None and saved is not None and total is not None and saved < total and limit > saved:
        raise ValueError(f"源结果仅保留 {saved}/{total} 条样本音频，后处理 limit 不能超过 {saved}；"
                         "全量后处理请重新执行 infer_evaluate 并设置 save_audio_count: null")
    path = audio_dir.parent / "outputs.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if len(reader.fieldnames or []) != len(PREDICTION_FIELDS) or set(reader.fieldnames) != set(PREDICTION_FIELDS):
            raise ValueError(f"源预测表头不符合规范：{path}")
        rows = list(reader)
    selected = set(list(dict.fromkeys(row["sample_id"] for row in rows))[:limit])
    rows = [row for row in rows if row["sample_id"] in selected]
    stems = set()
    for row in rows:
        name = Path(row["prediction_path"].replace("\\", "/")).name
        audio_path = (audio_dir / name).resolve()
        if (audio_path.parent != audio_dir or audio_path.name != name
                or audio_path.suffix.lower() not in PREDICTION_AUDIO_FORMATS or audio_path.stem in stems):
            raise ValueError(f"源预测文件名重复或路径无效：{row['prediction_path']}")
        if int(row["sample_rate"]) != 16000:
            raise ValueError(f"后处理要求 16 kHz 单声道：{audio_path}")
        stems.add(audio_path.stem)
        row["prediction_path"] = str(audio_path)
    return path, rows, selected


def _init_worker(model_root, model_name, device, cpu_threads):
    """在独立进程里将一个后处理模型加载到指定设备。"""
    global _enhance
    _enhance = load_postfilter(model_root, model_name, device, cpu_threads=cpu_threads)


def _enhance_samples(samples, folder, seed):
    """处理一组混合样本的全部输出路，回读 PCM16 FLAC 后记录校验值。"""
    import torch

    rows = []
    for entries in samples:
        for source in entries:
            path = Path(source["prediction_path"])
            waveform, sample_rate = sf.read(path, dtype="float32")
            if (waveform.shape != (source["num_samples"],) or sample_rate != 16000
                    or waveform_sha256(waveform) != source["waveform_sha256"]):
                raise ValueError(f"源音频在预检后发生变化：{path}")
            # 生成式模型按预测槽位播种，避免设备分片影响随机数顺序。
            slot = f"{seed}:{source['sample_id']}:{source['prediction_index']}"
            torch.manual_seed(int.from_bytes(hashlib.sha256(slot.encode()).digest()[:8], "little"))
            enhanced = _enhance(waveform)
            if enhanced.shape != waveform.shape or not np.isfinite(enhanced).all():
                raise ValueError(f"增强音频出现非法样本或长度改变：{path}")
            destination = folder / path.with_suffix(".flac").name
            write_pcm16_flac(destination, enhanced, sample_rate)
            decoded, rate = sf.read(destination, dtype="float32")
            if decoded.shape != waveform.shape or rate != sample_rate:
                raise ValueError(f"增强音频回读失败：{destination}")
            rows.append({
                **source, "prediction_path": str(Path("audio") / destination.name),
                "waveform_sha256": waveform_sha256(decoded),
                "output_peak": float(np.max(np.abs(enhanced))),
                "clipped_samples": int(np.count_nonzero((enhanced > 32767 / 32768) | (enhanced < -1))),
            })
    return len(samples), rows


def _generate_audio(indexed, samples, output, model_root, model_name, devices, cpu_threads, seed, log):
    """按混合样本轮转分配设备，核对全部增强预测后原子发布目录。"""
    context = mp.get_context("spawn")
    units = list(indexed.values())
    with tempfile.TemporaryDirectory(prefix=".audio-", dir=output.parent) as temporary:
        staged = Path(temporary) / "model_output"
        audio = staged / "audio"
        audio.mkdir(parents=True)
        rows = []
        with ExitStack() as stack:
            pools = [
                stack.enter_context(ProcessPoolExecutor(
                    max_workers=1, mp_context=context, initializer=_init_worker,
                    initargs=(model_root, model_name, device, cpu_threads),
                ))
                for device in devices
            ]
            futures = []
            for index, pool in enumerate(pools):
                shard = units[index::len(pools)]
                futures.extend(pool.submit(_enhance_samples, shard[start:start + 5], audio, seed)
                               for start in range(0, len(shard), 5))
            completed = 0
            try:
                for future in as_completed(futures):
                    size, batch = future.result()
                    rows.extend(batch)
                    completed += size
                    if completed == len(units) or completed // 25 != (completed - size) // 25:
                        log(f"推理进度 {completed}/{len(units)} 条混合样本，已增强 {len(rows)} 路")
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
        # 清单使用相对路径，随完整目录一起发布后可直接读取。
        order = {sample_id: index for index, sample_id in enumerate(indexed)}
        rows.sort(key=lambda row: (order[row["sample_id"]], row["prediction_index"]))
        write_csv(staged / "outputs.csv", rows, PREDICTION_FIELDS)
        predictions = read_predictions(staged / "outputs.csv", samples)
        os.replace(staged, output)
        for entries in predictions.values():
            for row in entries:
                row["prediction_path"] = str(output / "audio" / Path(row["prediction_path"]).name)
    return predictions


def _run_model(output, model, model_root, signature, source, manifest, indexed, plan, devices, cpu_threads, limit):
    """维护一个模型结果的身份、日志和可重试阶段。"""
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / "run.json"
    audio_output = output / "model_output"
    sample_list = plan["samples_by_reference"][plan["source_target_type"]]
    seed = int(plan["config"].get("runtime", {}).get("seed", 10))
    identity = {
        "version": 1, "model": model, **signature, "seed": seed, "limit": limit,
        "source_dir": str(source), "source_manifest_sha256": file_sha256(manifest),
        "evaluation_fingerprint": plan["fingerprint"],
    }
    log_path = output / "run.log"
    lock_path = output / ".runner.lock"
    if any(path.is_symlink() for path in (output, state_path, audio_output, log_path, lock_path)):
        raise ValueError(f"后处理输出路径不得为符号链接：{output}")

    def log(message):
        """同时记录终端和独立模型日志。"""
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        line = f"{now} [{source.parent.name}/{model}] {message}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    with FileLock(str(lock_path), timeout=0):
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state.get("identity") != identity:
                previous = state.get("identity", {})
                same_inputs = {key: value for key, value in previous.items() if key != "evaluation_fingerprint"} == {
                    key: value for key, value in identity.items() if key != "evaluation_fingerprint"}
                if not same_inputs or not migrated_postfilter_compatible(plan, output, state):
                    raise ValueError(f"已有结果的源清单、权重或评估配置不同：{output}")
                # 已验证的历史分数继续使用原计算身份，不将报表变换伪装成重新评分。
                plan = {**plan, "fingerprint": previous["evaluation_fingerprint"]}
        else:
            if audio_output.exists() or (output / "evaluations").exists():
                raise ValueError(f"已有结果缺少运行身份：{output}")
            state = {
                "identity": identity, "inference_status": "pending", "evaluations": {},
                "source_target_type": plan["source_target_type"],
                "sample_count": len(indexed), "prediction_count": sum(map(len, indexed.values())),
            }
        state.update(status="running", devices=list(devices), cpu_threads=cpu_threads)
        state.pop("error", None)
        write_json(state_path, state)
        phase = "inference"
        try:
            log(f"设备 {', '.join(devices)}，共 {state['sample_count']} 条混合样本、{state['prediction_count']} 路")
            audio_manifest = audio_output / "outputs.csv"
            if audio_output.exists():
                digest = file_sha256(audio_manifest)
                if state.get("manifest_sha256", digest) != digest:
                    raise ValueError(f"增强音频清单在发布后发生变化：{audio_manifest}")
                predictions = read_predictions(audio_manifest, sample_list)
                if {key: [Path(row["prediction_path"]).stem for row in rows] for key, rows in predictions.items()} != {
                        key: [Path(row["prediction_path"]).stem for row in rows] for key, rows in indexed.items()}:
                    raise ValueError(f"增强音频文件名或槽位与源清单不符：{audio_manifest}")
                log("校验通过，复用已发布的增强音频")
            else:
                predictions = _generate_audio(indexed, sample_list, audio_output, model_root, model, devices,
                                              cpu_threads, seed, log)
            state.update(inference_status="completed", manifest_sha256=file_sha256(audio_manifest))
            write_json(state_path, state)
            phase = "evaluation"

            progress = {}

            def on_progress(reference, completed, total):
                """记录各参考的评分进度。"""
                previous = progress.get(reference, -1)
                if completed != previous and (completed in (0, total) or completed // 25 != previous // 25):
                    progress[reference] = completed
                    log(f"{reference} 评估 {completed}/{total} 条混合样本")

            def on_published(reference, metadata):
                """每完成一套报告就持久化对应阶段状态。"""
                state["evaluations"][reference] = metadata
                write_json(state_path, state)
                log(f"{reference} 评估报告已发布")

            state["evaluations"] = evaluate_postfilter(
                plan, predictions, output, devices=devices, cpu_threads=cpu_threads,
                on_progress=on_progress, on_published=on_published,
            )
            state.update(status="completed")
            state.pop("failed_stage", None)
            write_json(state_path, state)
            log("推理及两套评估已完成")
        except BaseException as error:
            if phase == "inference":
                state["inference_status"] = "failed"
            state.update(status="failed", failed_stage=phase, error=f"{type(error).__name__}: {error}")
            write_json(state_path, state)
            log(f"{phase} 失败：{state['error']}")
            raise
    return output


def run_postfilters(audio_dirs, models, model_root, devices, cpu_threads=4, limit=None):
    """按实验和模型给定顺序运行，同一份增强结果分别使用两种参考评分。"""
    if not audio_dirs or not models or not devices or cpu_threads < 1 or limit is not None and limit < 1:
        raise ValueError("请提供源音频、模型及设备，线程数和可选样本限额应为正整数")
    if len(set(devices)) != len(devices) or "cpu" in devices and len(devices) != 1:
        raise ValueError("请提供不同的 CUDA 设备，或单独使用 CPU")
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    model_root = Path(model_root).expanduser().resolve()
    digests = {}
    versions = {}
    code_digests = {}
    local_code = {path.name: file_sha256(path) for path in
                  (Path(__file__), Path(__file__).with_name("postfilter_models.py"))}
    for model in dict.fromkeys(models):
        files = resolve_model_files(model_root, model)
        bundle = files["dewavlm_ckpt_path"].parents[1]
        if bundle not in code_digests:
            vendor = {path.relative_to(bundle).as_posix(): file_sha256(path)
                      for path in bundle.rglob("*.py") if path.is_file()}
            code_digests[bundle] = json_sha256({"runner": local_code, "model_package": vendor})
        weights = {}
        for name, path in files.items():
            if path not in digests:
                digests[path] = file_sha256(path)
            weights[name] = {"path": str(path), "sha256": digests[path]}
        versions[model] = {"weights": weights, "inference_code_sha256": code_digests[bundle]}
    results = []
    failed = []
    for raw in dict.fromkeys(audio_dirs):
        audio_dir = Path(raw).expanduser().resolve()
        manifest, rows, sample_ids = _read_source(audio_dir, limit)
        source = audio_dir.parents[1]
        plan = prepare_postfilter_evaluation(source, sample_ids=sample_ids if limit is not None else None)
        sample_list = plan["samples_by_reference"][plan["source_target_type"]]
        indexed = validate_predictions(rows, sample_list)
        output_root = source / "postfilter_output"
        if output_root.is_symlink():
            raise ValueError(f"后处理根目录不得为符号链接：{output_root}")
        if limit is not None:
            output_root = output_root / f"smoke_{limit}"
            if output_root.is_symlink():
                raise ValueError(f"试跑目录不得为符号链接：{output_root}")
        for model, signature in versions.items():
            destination = output_root / model
            try:
                results.append(_run_model(destination, model, model_root, signature, source, manifest, indexed,
                                          plan, tuple(devices), cpu_threads, limit))
            except Exception as error:
                failed.append(f"{destination}：{error}")
                print(f"后处理未完成：{failed[-1]}", flush=True)
    if failed:
        raise RuntimeError("部分后处理未完成\n" + "\n".join(failed))
    return results
