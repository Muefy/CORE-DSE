"""核验提取或分离的完整音频与既有配对，选择性补评并保留其他指标及输出分支。"""

import csv
import copy
import json
import os
import shutil
import sys
import tempfile
from collections import Counter
from contextlib import ExitStack, nullcontext
from pathlib import Path

import torch
import yaml
from threadpoolctl import threadpool_limits

from utils.evaluation.evaluation_engine import MAPPING_FIELDS, prepare_speaker_references, read_prediction_audio
from utils.evaluation.evaluation_output import (
    METRIC_FIELDS, ordered_metric_rows, read_metric_rows, rebuild_summary, split_transcript_rows, write_transcripts,
    text_metric_identity, text_metric_name,
)
from utils.evaluation.metric_suite import DEFAULT_METRICS, MetricSuite
from utils.inference.inference_config import read_json
from utils.inference.inference_data import build_samples, file_sha256, input_identity, json_sha256, read_sample, waveform_sha256
from utils.inference.inference_output import output_directory, read_predictions, require_full_prediction_audio, write_csv, write_json
from utils.training.automatic_evaluation import _automatic_lock


_SCORES = {"SpkSim", "WER", "UTMOS", "SIR", "SAR"}
_SWITCHES = {"spksim", "wer", "utmos", "sir", "sar"}
_MATCHING_BY_TASK = {"separation": "si_sdr", "doa_separation": "fixed",
                     "extraction_2d": "fixed", "extraction_3d": "fixed"}
_OUTPUT = output_directory("model")
_METRICS = Path(_OUTPUT) / "metrics.csv"
_TRANSCRIPTS = Path(_OUTPUT) / "transcripts.csv"
_REPORTS = (_METRICS, Path("summary.csv"), Path("summary.txt"), Path("overall.txt"), _TRANSCRIPTS, Path("run.json"))


def _snapshot(directory):
    """记录补评依赖的清单与报告版本，提交前核对是否被其他任务更新。"""
    paths = [*_REPORTS, Path("config.yaml"), Path(_OUTPUT) / "outputs.csv", Path(_OUTPUT) / "target_mapping.csv"]
    info = read_json(directory / "run.json")
    paths.extend(Path(output_directory(name)) / "metrics.csv" for name, state in info.get("outputs", {}).items()
                 if name != "model" and state.get("evaluation_status") == "completed")
    return {str(path): None if path == _TRANSCRIPTS and not (directory / path).exists() else file_sha256(directory / path)
            for path in paths}


def _load_run(directory, snapshot):
    """从已完成的 model 输出恢复测试配置，验证混合、目标和 PCM16 预测。"""
    info = read_json(directory / "run.json")
    if info.get("schema") != 1 or info.get("dataset") != directory.name or "model" not in info.get("outputs", {}):
        raise ValueError("补评目录必须包含已发布的主模型测试集结果")
    state = info["outputs"]["model"]
    require_full_prediction_audio(state, "补评")
    definition = state["prediction_definition"]
    task = definition["task"]
    if task not in _MATCHING_BY_TASK or any(
        state.get(field) != "completed" for field in ("inference_status", "evaluation_status")
    ):
        raise ValueError("补评需要已完成推理和评估的提取或分离输出")
    if state["manifest_sha256"] != snapshot[f"{_OUTPUT}/outputs.csv"]:
        raise ValueError("历史预测清单 SHA256 与已发布的 run.json 不一致")
    saved = yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8"))["outputs"]["model"]
    dataset, = saved["datasets"]
    if dataset["name"] != directory.name:
        raise ValueError("补评目录名与测试配置不一致")
    target_type = state["evaluation_target_type"]
    samples = build_samples(dataset, task, for_evaluation=True, target_type=target_type)
    identity = input_identity(dataset, samples, task, definition["count_conditioned"])
    if identity["input_sha256"] != state["input_identity"]["input_sha256"]:
        raise ValueError("当前混合或查询条件与历史预测输入不一致")
    by_id = {sample["sample_id"]: sample for sample in samples}
    annotations = {item["sample_id"]: item for item in state["annotations"]}
    evaluated = {item["sample_id"]: item for item in state["evaluation_samples"]}
    if set(by_id) != set(annotations) or set(by_id) != set(evaluated):
        raise ValueError("当前测试集与旧评估的样本覆盖不一致")
    for sample_id, sample in by_id.items():
        prior = annotations[sample_id]
        identities = sample["target_identities"]
        if (not identities or [item["waveform_sha256"] for item in identities] !=
                [item["waveform_sha256"] for item in prior["audio_files"]]
                or any(sample[key] != prior[key] for key in ("target_paths", "target_indices", "num_speakers"))
                or any(sample[key] != evaluated[sample_id][key] for key in ("target_count", "num_speakers"))):
            raise ValueError(f"当前评估参考与历史标注不一致：{sample_id}")
    indexed = read_predictions(directory / _OUTPUT / "outputs.csv", samples)
    return info, state, dataset, samples, indexed


def _read_pairs(path, samples, indexed, task, annotations=None):
    """核验历史配对，按参考说话人顺序返回原始预测记录。"""
    matching = _MATCHING_BY_TASK[task]
    by_id = {sample["sample_id"]: sample for sample in samples}
    annotations = ({item["sample_id"]: item for item in annotations}
                   if isinstance(annotations, list) else annotations or {})
    pairs = {sample_id: {} for sample_id in by_id}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if len(reader.fieldnames or ()) != len(MAPPING_FIELDS) or set(reader.fieldnames) != set(MAPPING_FIELDS):
            raise ValueError("历史匹配清单表头不完整")
        for row in reader:
            sample_id = row["sample_id"]
            target_index = int(row["target_index"])
            prediction_index = int(row["prediction_index"])
            sample = by_id.get(sample_id)
            count = sample["target_count"] if sample is not None else 0
            if (row["matching"] != matching or int(row["target_count"]) != count
                    or not (0 <= target_index < count and 0 <= prediction_index < count)
                    or (matching == "fixed" and target_index != prediction_index)
                    or target_index in pairs[sample_id]):
                raise ValueError(f"历史 {matching} 配对无效：{sample_id}")
            prediction = indexed[sample_id][prediction_index]
            prior_targets = annotations.get(sample_id, {}).get("target_paths", sample["target_paths"])
            if (len(prior_targets) != count
                    or row["prediction_path"] != prediction.get("recorded_prediction_path", prediction["prediction_path"])
                    or row["target_path"] != prior_targets[target_index]):
                raise ValueError(f"匹配记录与历史预测、当前参考不一致：{sample_id}")
            if matching == "fixed" and json.loads(row["speaker_doa_deg"]) != sample["speaker_doas_deg"][target_index]:
                raise ValueError(f"历史固定配对方向与当前标注不一致：{sample_id}/{target_index}")
            pairs[sample_id][target_index] = prediction
    ordered = {}
    for sample_id, matches in pairs.items():
        count = by_id[sample_id]["target_count"]
        if (set(matches) != set(range(count))
                or {row["prediction_index"] for row in matches.values()} != set(range(count))):
            raise ValueError(f"匹配记录未形成完整排列：{sample_id}")
        ordered[sample_id] = [matches[index] for index in range(count)]
    return ordered


def _score_sample(dataset, sample, predictions, suite, task, prepared=None):
    """按既有排列计算额外指标，保留原始输出槽位作为逐目标元数据。"""
    if prepared is None:
        mixture, targets = (None, None) if sample.get("supplemental_reference_only") else read_sample(sample, dataset)
        prediction = read_prediction_audio(predictions, sample)
    else:
        mixture, targets, prediction = prepared
    if any(waveform_sha256(waveform) != row["waveform_sha256"] for waveform, row in zip(prediction, predictions)):
        raise ValueError(f"预测波形在预检后发生变化：{sample['sample_id']}")
    if sample.get("supplemental_reference_only"):
        rows = suite.evaluate_speech_output(prediction, sample["sample_rate"], sample.get("speaker_references", []))
    else:
        rows = suite.evaluate(
            prediction, targets, mixture, sample["sample_rate"], task,
            mixture_channel=dataset["target_channel"], speaker_references=sample.get("speaker_references", []),
        )
    return [{"sample_id": sample["sample_id"], "prediction_index": predictions[row["target_index"]]["prediction_index"],
             **row} for row in rows]


def _score_batch(dataset, samples, pairs, suite, task, batch_size):
    """复用已保存的源配对，分块预计算神经指标并按原始顺序评分。"""
    rows = []
    for offset in range(0, len(samples), batch_size):
        chunk = samples[offset:offset + batch_size]
        prepared, requests = [], []
        for sample in chunk:
            mixture, targets = (None, None) if sample.get("supplemental_reference_only") else read_sample(sample, dataset)
            predictions = pairs[sample["sample_id"]]
            prediction = read_prediction_audio(predictions, sample)
            if any(waveform_sha256(waveform) != row["waveform_sha256"]
                   for waveform, row in zip(prediction, predictions)):
                raise ValueError(f"预测波形在预检后发生变化：{sample['sample_id']}")
            prepared.append((mixture, targets, prediction))
            references = sample.get("speaker_references", [])
            requests.extend((waveform, sample["sample_rate"], [references[index]] if references else [])
                            for index, waveform in enumerate(prediction))
        try:
            paired_requests = [(waveform, None if audio[1] is None else audio[1][index], sample["sample_rate"])
                               for sample, audio in zip(chunk, prepared)
                               for index, waveform in enumerate(audio[2])]
            scene_requests = [(waveform, sample["sample_rate"])
                              for sample, audio in zip(chunk, prepared) for waveform in audio[2]]
            ticket = suite.prepare_cpu_batch(paired_requests, scene_requests)
            suite.prepare_batch(requests)
            suite.activate_cpu_batch(ticket)
            for sample, audio in zip(chunk, prepared):
                rows.extend(_score_sample(dataset, sample, pairs[sample["sample_id"]], suite, task, prepared=audio))
        finally:
            suite.clear_batch()
    return rows


def _verify_batch(rows, samples, pairs, *, score_names=_SCORES):
    """检查临时批次完整覆盖各指标、原始输出槽位和成功的转录。"""
    expected = {(sample["sample_id"], index, row["prediction_index"], metric)
                for sample in samples for index, row in enumerate(pairs[sample["sample_id"]]) for metric in score_names}
    observed = {(row["sample_id"], row["target_index"], row["prediction_index"], row["metric"]) for row in rows}
    if len(rows) != len(expected) or observed != expected:
        raise ValueError("补评批次存在缺失、重复或错配的逐目标指标")
    text_groups = {}
    for row in rows:
        identity = text_metric_identity(row["metric"])
        if identity is not None and row["status"] == "ok":
            text_groups.setdefault((row["sample_id"], row["target_index"], identity[1]), []).append(row)
    for identity, entries in text_groups.items():
        if not any(isinstance(row.get("reference_transcript"), str) and row["reference_transcript"].strip()
                   and isinstance(row.get("asr_transcript"), str) for row in entries):
            raise ValueError(f"补评成功的文本指标缺少配对转录：{identity}")


def _original_summary(path, score_names):
    """按分组读取历史指标汇总，忽略此次更新的指标和显示顺序。"""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return sorted(({key: value for key, value in row.items()
                        if key not in {"total_edits", "reference_chars"} or value}
                       for row in csv.DictReader(stream)
                       if not (row["output_name"] == "model" and row["metric"] in score_names)),
                      key=lambda row: (row["output_name"], row["target_count"], row["num_speakers"], row["metric"]))


def _publish(directory, info, old_rows, new_rows, metadata, snapshot, *, score_names=_SCORES):
    """暂存指标、转录与汇总，校验后替换报告并支持失败恢复。"""
    with tempfile.TemporaryDirectory(prefix=".supplement_publish_", dir=directory) as temporary:
        buffer = Path(temporary)
        staging, backup = buffer / "staging", buffer / "backup"
        (staging / _OUTPUT).mkdir(parents=True)
        for name, state in info["outputs"].items():
            if name != "model" and state.get("evaluation_status") == "completed":
                relative = Path(output_directory(name)) / "metrics.csv"
                (staging / relative).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(directory / relative, staging / relative)
        original = [row for row in old_rows if row["metric"] not in score_names]
        added, transcripts = split_transcript_rows(new_rows)
        expected_text = {(row["sample_id"], int(row["target_index"]), identity[1] or "legacy_whisper_large_v3")
                         for row in added if row["status"] == "ok"
                         and (identity := text_metric_identity(row["metric"])) is not None}
        transcript_key = lambda row: (row["sample_id"], int(row["target_index"]), row.get("asr_model") or "legacy_whisper_large_v3")
        if {transcript_key(row) for row in transcripts} != expected_text:
            raise ValueError("补评转录与各 ASR 模型的有效目标不一致")
        if (directory / _TRANSCRIPTS).is_file():
            with (directory / _TRANSCRIPTS).open(encoding="utf-8-sig", newline="") as stream:
                transcripts = [row for row in csv.DictReader(stream) if transcript_key(row) not in expected_text] + transcripts
        write_transcripts(staging / _TRANSCRIPTS, transcripts)
        merged = ordered_metric_rows([*original, *added])
        write_csv(staging / _METRICS, merged, METRIC_FIELDS)
        reread = read_metric_rows(staging / _METRICS)
        key = lambda row: (row["sample_id"], row["target_index"], row["metric"])
        if (len({key(row) for row in reread}) != len(merged)
                or sorted(original, key=key) != sorted((row for row in reread if row["metric"] not in score_names), key=key)):
            raise ValueError("合并校验失败，历史指标存在重复或被改写")
        state = info["outputs"]["model"]
        supplemented = {
            **metadata,
            "transcripts": {"path": _TRANSCRIPTS.as_posix(), "rows": len(transcripts),
                            "sha256": file_sha256(staging / _TRANSCRIPTS)},
        }
        previous = state.get("supplemental_evaluation")
        if previous and previous != supplemented:
            state.setdefault("supplemental_evaluation_history", []).append(previous)
        state["supplemental_evaluation"] = supplemented
        rebuild_summary(staging, info["dataset"], info["outputs"])
        if _original_summary(directory / "summary.csv", score_names) != _original_summary(staging / "summary.csv", score_names):
            raise ValueError("合并校验失败，原有指标的汇总有变化")
        write_json(staging / "run.json", info)
        # 所有报告生成后核验磁盘版本，避免覆盖其他评估进程的结果。
        if _snapshot(directory) != snapshot:
            raise RuntimeError("补评期间历史结果发生变化，请核对后重新运行")
        for relative in _REPORTS:
            if snapshot[str(relative)] is not None:
                (backup / relative).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(directory / relative, backup / relative)
        published = []
        try:
            for relative in _REPORTS:
                os.replace(staging / relative, directory / relative)
                published.append(relative)
        except BaseException:
            for relative in reversed(published):
                if snapshot[str(relative)] is None:
                    (directory / relative).unlink(missing_ok=True)
                else:
                    os.replace(backup / relative, directory / relative)
            raise


def supplement_evaluation(dataset_dir, resource_root, device="cpu", cpu_threads=4, checkpoint_samples=10, limit=None,
                          include_cer=False, asr=None, metric_batch_size=8, selected_metrics=None,
                          dataset_override=None):
    """按所选指标补评提取或分离结果，支持核验后的数据路径替换及分批续算。"""
    from utils.evaluation.asr_config import normalize_asr_config
    from utils.evaluation.supplemental_inputs import load_supplemental_run

    for label, value in (("cpu_threads", cpu_threads), ("checkpoint_samples", checkpoint_samples),
                         ("metric_batch_size", metric_batch_size)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{label} 必须为正整数")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit 必须为正整数或 None")
    if type(include_cer) is not bool:
        raise ValueError("include_cer 必须为布尔值")
    if selected_metrics is not None and (
            not isinstance(selected_metrics, (list, tuple)) or not selected_metrics
            or any(not isinstance(name, str) or name not in _SWITCHES | {"cer"} for name in selected_metrics)
            or len(set(selected_metrics)) != len(selected_metrics)):
        raise ValueError("selected_metrics 必须是 spksim、wer、cer、utmos、sir、sar 组成的非空无重复列表或 None")
    selected = set(_SWITCHES if selected_metrics is None else selected_metrics)
    if include_cer and "wer" not in selected:
        raise ValueError("include_cer 需要同时选中 wer")
    asr = normalize_asr_config(asr)
    if include_cer:
        selected.add("cer")
    labels = {"spksim": "SpkSim", "utmos": "UTMOS", "sir": "SIR", "sar": "SAR"}
    score_names = {labels[name] for name in selected & labels.keys()}
    score_names.update(text_metric_name(kind, model) for kind in selected & {"wer", "cer"} for model in asr["models"])
    metrics = {group: {name: name in selected for name in switches}
               for group, switches in DEFAULT_METRICS.items()}
    enabled = {name for switches in metrics.values() for name, flag in switches.items() if flag}
    if enabled != selected:
        raise RuntimeError(f"缺少补评指标实现：{sorted(selected - enabled)}")
    directory = Path(dataset_dir).expanduser().resolve(strict=True)
    cache_root = directory / ".supplemental_evaluation"
    if limit is None:
        cache_root.mkdir(exist_ok=True)
    lock = _automatic_lock(cache_root / ".lock") if limit is None else nullcontext()
    with lock, threadpool_limits(limits=cpu_threads), torch.inference_mode(), ExitStack() as cleanup:
        torch.set_num_threads(cpu_threads)
        snapshot = _snapshot(directory)
        print(f"[补评] 核验预测、参考和历史配对 {directory}", flush=True)
        info, state, dataset, samples, indexed = load_supplemental_run(directory, snapshot, dataset_override, metrics)
        task = state["prediction_definition"]["task"]
        pairs = _read_pairs(directory / _OUTPUT / "target_mapping.csv", samples, indexed, task,
                            annotations=state["annotations"])
        old_rows = read_metric_rows(directory / _METRICS)
        expected_pairs = {(sample_id, index, row["prediction_index"])
                          for sample_id, rows in pairs.items() for index, row in enumerate(rows)}
        if {(row["sample_id"], row["target_index"], row["prediction_index"]) for row in old_rows} != expected_pairs:
            raise ValueError("历史逐目标结果与已保存的配对不一致")
        work = samples if limit is None else samples[:limit]
        suite = MetricSuite(metrics, resource_root, device, has_targets=True,
                           has_multiple_targets=any(sample["target_count"] > 1 for sample in work),
                           has_enrollment=True, has_transcript=True, cpu_threads=cpu_threads,
                           asr=asr, metric_batch_size=metric_batch_size, asr_languages=(dataset.get("language", "en"),))
        cleanup.callback(suite.close)
        metadata = {
            "manifest_sha256": state["manifest_sha256"],
            "mapping_sha256": snapshot[f"{_OUTPUT}/target_mapping.csv"],
            "references_sha256": json_sha256([sample.get("speaker_references", []) for sample in work]),
            "annotation_sha256": json_sha256(state["annotations"]),
            "reference_inputs": state.get("supplemental_reference_inputs"),
            "metric_metadata": suite.metadata(),
        }
        # 以实际资源、实现和参考的内容身份隔离可续算缓存。
        version = {str(path.name): file_sha256(path) for path in Path(__file__).parent.glob("*.py")}
        fingerprint = json_sha256({"metadata": metadata, "version": version, "batch_size": checkpoint_samples})
        cache = cache_root / fingerprint
        if limit is None:
            cache.mkdir(exist_ok=True)
        new_rows = []
        for offset in range(0, len(work), checkpoint_samples):
            batch = work[offset:offset + checkpoint_samples]
            path = cache / f"{offset:06d}.json"
            loaded = limit is None and path.is_file()
            rows = read_json(path) if loaded else []
            loaded = loaded and all(row["status"] == "ok" for row in rows)
            if not loaded:
                rows = _score_batch(dataset, batch, pairs, suite, task, metric_batch_size)
            _verify_batch(rows, batch, pairs, score_names=score_names)
            failed = next((row for row in rows if row["status"] != "ok"), None)
            if failed is not None:
                error = (f"{failed['sample_id']} 目标 {failed['target_index']} 的 {failed['metric']} "
                         f"状态为 {failed['status']}，原因：{failed['reason']}")
                print(f"[补评] {error}", file=sys.stderr, flush=True)
                return {"status": "failed", "samples": offset, "error": error}
            if limit is None and not loaded:
                write_json(path, rows)
            new_rows.extend(rows)
            status = "已恢复" if loaded else "已计算"
            print(f"[补评] {status} {offset + len(batch)}/{len(work)} 条混合", flush=True)
        counts = Counter((row["metric"], row["status"]) for row in new_rows)
        result = {"status": "checked" if limit is not None else "completed", "samples": len(work),
                  "metrics": {name: {status: count for (metric, status), count in counts.items() if metric == name}
                              for name in sorted(score_names)}}
        if limit is None:
            metadata["result"] = result
            metadata["implementations_sha256"] = version
            _publish(directory, info, old_rows, new_rows, metadata, snapshot, score_names=score_names)
            from utils.evaluation.report_migration import migrate_reports

            policy = copy.deepcopy(state.get("report_policy_metrics", state.get("metric_metadata", {}).get("metrics", DEFAULT_METRICS)))
            for group, switches in metrics.items():
                for name, enabled in switches.items():
                    if enabled:
                        policy.setdefault(group, {})[name] = True
            migrate_reports(directory, policy, dry_run=False)
            print(f"[补评] 汇总已更新 {directory / 'overall.txt'}", flush=True)
        print(f"[补评] 指标状态 {result['metrics']}", flush=True)
        return result
