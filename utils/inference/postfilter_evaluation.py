"""预检后处理参考与实际保留音频范围，复用逐卡评分并分别发布完整报告。"""

import csv
import os
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path

import yaml

from utils.data.data_contract import read_metadata, read_reference_types
from utils.evaluation.evaluation_engine import prepare_speaker_references
from utils.evaluation.evaluation_output import (
    evaluation_heading, read_metric_rows, rebuild_summary, text_metric_identity, text_metric_name,
    with_evaluation_headings, write_transcripts,
)
from utils.evaluation.evaluation_workers import evaluation_workers
from utils.evaluation.metric_suite import DEFAULT_METRICS, DNSMOS_NAMES, SIGNAL_NAMES
from utils.inference.inference_config import TASK_ENTRIES, read_json
from utils.inference.inference_data import annotation_identity, build_samples, file_sha256, input_identity, json_sha256
from utils.inference.inference_launcher import map_device_tokens
from utils.inference.inference_output import require_full_prediction_audio, write_json


_CODE_ROOT = Path(__file__).resolve().parents[2]
_REPORTS = ("target_mapping.csv", "metrics.csv", "summary.csv", "summary.txt", "overall.txt")
_OPTIONAL_REPORTS = ("transcripts.csv", "run.log")


def _source_metrics(saved, state):
    """沿用已运行的指标开关，兼容仅保存推理配置的源结果。"""
    enabled = state.get("metric_metadata", {}).get("metrics", saved["metrics"])
    known = {key: {} for key in DEFAULT_METRICS}
    for group, switches in enabled.items():
        for name, flag in switches.items():
            if type(flag) is not bool:
                raise ValueError(f"源指标开关必须是布尔值：{group}.{name}")
            if name in DEFAULT_METRICS.get(group, {}):
                known[group][name] = flag
            elif flag:
                raise ValueError(f"后处理评分不支持源结果已启用的指标：{group}.{name}")
    policy = state.get("report_policy_metrics", {})
    return {group: {name: known[group].get(name, defaults[name]) and policy.get(group, {}).get(name, True)
                    for name in defaults}
            for group, defaults in DEFAULT_METRICS.items()}


def _verify_source_inputs(dataset, samples, state, task, *, full):
    """逐样本核对源混合、目标方向和计数条件，支持路径迁移和小样本试跑。"""
    definition = state["prediction_definition"]
    prior = {record["sample_id"]: record for record in state["input_identity"]["samples"]}
    current = input_identity(dataset, samples, task, definition["count_conditioned"])["samples"]
    if full and {sample["sample_id"] for sample in current} != set(prior):
        raise ValueError("当前测试集与源推理的样本覆盖不一致")
    for sample in current:
        sample_id = sample["sample_id"]
        record = prior.get(sample_id)
        if record is not None and task == "separation" and dataset.get("target_count") is None:
            sample["query_target_count"] = record["query_target_count"]
        if sample != record:
            raise ValueError(f"当前混合内容或模型查询与源推理不一致：{sample_id}")


def _verify_source_targets(samples, state):
    """按目标槽位验证和源评分相同参考类型的波形身份。"""
    prior = {item["sample_id"]: item for item in state.get("annotations", ())}
    for sample in annotation_identity(samples):
        sample_id = sample["sample_id"]
        record = prior.get(sample_id)
        if (record is None or any(sample[key] != record[key] for key in ("target_indices", "speaker_doas_deg", "num_speakers"))
                or [audio["waveform_sha256"] for audio in sample["audio_files"]]
                != [audio["waveform_sha256"] for audio in record["audio_files"]]):
            raise ValueError(f"当前同类型参考与源评估标注不一致：{sample_id}")


def prepare_postfilter_evaluation(source_dir, sample_ids=None):
    """校验源预测身份及音频覆盖，允许显式选择仍有音频的小样本评分。"""
    source = Path(source_dir).expanduser().resolve(strict=True)
    info = read_json(source / "run.json")
    if info.get("schema") != 1 or info.get("dataset") != source.name:
        raise ValueError(f"测试集目录不符合 CORE_DSE 推理结果规范：{source}")
    state = info.get("outputs", {}).get("model", {})
    if state.get("inference_status") != "completed":
        raise ValueError(f"源模型的推理尚未发布：{source}")
    sample_ids = None if sample_ids is None else tuple(sample_ids)
    if sample_ids is None:
        require_full_prediction_audio(state, "全量后处理评估")
    elif state.get("audio_retention"):
        with (source / "model_output" / "outputs.csv").open(encoding="utf-8-sig", newline="") as stream:
            available = {row["sample_id"] for row in csv.DictReader(stream)}
        if not set(sample_ids) <= available:
            raise ValueError("所选后处理样本包含未保留的音频；请重新推理并设置 save_audio_count: null")
    manifest_sha256 = file_sha256(source / "model_output" / "outputs.csv")
    if manifest_sha256 != state.get("manifest_sha256"):
        raise ValueError(f"源预测清单和运行记录的 SHA256 不一致：{source}")
    task = state["prediction_definition"]["task"]
    if task not in TASK_ENTRIES:
        raise ValueError(f"后处理评分不支持源任务：{task}")
    config_path = source / "config.yaml"
    saved = yaml.safe_load(config_path.read_text(encoding="utf-8"))["outputs"]["model"]
    dataset, = (item for item in saved["datasets"] if item["name"] == source.name)
    source_target_type = state.get("evaluation_target_type", saved.get("target_type"))
    if dataset["sample_rate"] != 16000:
        raise ValueError("后处理评分需要 16 kHz 的源结果")
    reference_types = read_reference_types(dataset["csv_path"], sample_ids)
    if source_target_type is not None and source_target_type not in reference_types:
        raise ValueError(f"测试集缺少源参考类型：{source_target_type}")
    metrics = _source_metrics(saved, state)
    samples_by_reference = {}
    for target_type in reference_types:
        samples = build_samples(dataset, task, for_evaluation=True, sample_ids=sample_ids, target_type=target_type)
        if not samples or any(len(sample["target_paths"]) != sample["target_count"] for sample in samples):
            raise ValueError(f"{target_type} 参考为空或未覆盖所有目标")
        _verify_source_inputs(dataset, samples, state, task, full=sample_ids is None)
        prepare_speaker_references(dataset, samples, metrics)
        samples_by_reference[target_type] = samples
    if source_target_type is None:
        primary = read_metadata(dataset["csv_path"], task, target_count=dataset.get("target_count"))
        primary_paths = {sample["sample_id"]: [str(path) for path in sample["target_paths"]] for sample in primary}
        source_target_type = next((
            kind for kind, samples in samples_by_reference.items()
            if all(sample["target_paths"] == primary_paths[sample["sample_id"]] for sample in samples)
        ), None)
        if source_target_type is None:
            raise ValueError("主 CSV 的参考路径与各参考标注均不一致")
    if state.get("evaluation_status") == "completed":
        _verify_source_targets(samples_by_reference[source_target_type], state)
    resource_root = saved["resources"]["root"] or (_CODE_ROOT / "utils" / "evaluation" / "pretrained")
    config = {"metrics": metrics, "resources": {"root": str(Path(resource_root).expanduser().resolve())},
              "asr": saved.get("asr") or {"models": ["whisper"], "batch_size": 4, "max_batch_seconds": 40.0},
              "runtime": {"metric_workers": saved["runtime"].get("metric_workers", 4),
                          "metric_cpu_workers": saved["runtime"].get("metric_cpu_workers", 32),
                          "metric_prefetch_batches": saved["runtime"].get("metric_prefetch_batches", 2),
                          "metric_batch_size": saved["runtime"].get("metric_batch_size", 8),
                          "seed": saved["runtime"].get("seed", 10)}}
    code = {path.name: file_sha256(path) for path in (_CODE_ROOT / "utils" / "evaluation").glob("*.py")}
    code[Path(__file__).name] = file_sha256(__file__)
    fingerprint = json_sha256({
        "task": task, "source_config_sha256": file_sha256(config_path), "manifest_sha256": manifest_sha256,
        "config": config, "code": code, "source_metric_metadata": state.get("metric_metadata"),
        "annotations": {reference: annotation_identity(samples) for reference, samples in samples_by_reference.items()},
        "speaker_references": {reference: [sample.get("speaker_references", ()) for sample in samples]
                               for reference, samples in samples_by_reference.items()},
    })
    return {"dataset": dataset, "task": task, "source_target_type": source_target_type, "config": config,
            "samples_by_reference": samples_by_reference, "fingerprint": fingerprint,
            "source_metric_parameters": state.get("metric_metadata", {}).get("parameters", {}),
            "asr_explicit": bool(saved.get("asr"))}


def _runtime(config, devices, cpu_threads):
    """给每个进程分配一个 CUDA 设备，DNSMOS 与纯 CPU 评分沿用本地执行。"""
    if type(cpu_threads) is not int or cpu_threads < 1:
        raise ValueError("cpu_threads 必须是正整数")
    devices = tuple(devices)
    if devices == ("cpu",):
        worker_count = min(config["runtime"]["metric_workers"], cpu_threads)
        return {**config["runtime"], "metric_device": "cpu", "metric_dns_device": "cpu", "metric_workers": worker_count}, ()
    if not devices or any(not device.startswith("cuda:") or not device[5:].isdigit() for device in devices):
        raise ValueError("评估设备须为一个 cpu 或多个 cuda:N")
    tokens = map_device_tokens([int(device[5:]) for device in devices], os.environ.get("CUDA_VISIBLE_DEVICES"))
    return {**config["runtime"], "metric_device": "cuda", "metric_dns_device": "cpu", "metric_workers": len(tokens)}, tuple(tokens)


def _metric_names(metrics, asr_models=None):
    """从已启用的评分项展开实际逐目标报告的指标名称。"""
    labels = {**SIGNAL_NAMES, "pesq": "WB-PESQ", "spksim": "SpkSim",
              "dnsmos": tuple(f"DNSMOS_{key}" for key in DNSMOS_NAMES),
              "nisqa": "NISQA"}
    result = set()
    for switches in metrics.values():
        for name, enabled in switches.items():
            if enabled:
                if name in {"wer", "cer"}:
                    result.update(text_metric_name(name, model) for model in asr_models or ("whisper",))
                    continue
                label = labels.get(name, name.upper())
                result.update((label,) if isinstance(label, str) else label)
    return result


def _read_csv(path):
    """读取已落盘的 UTF-8 报告，包括带 BOM 的公共 CSV 格式。"""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _verify_reports(folder, samples, indexed, metrics, task, *, asr_models=None, reported_metrics=None):
    """核验每份配对和指标覆盖预测槽位、参考和转录，再纳入总体汇总。"""
    by_id = {sample["sample_id"]: sample for sample in samples}
    expected = {(key, index) for key, sample in by_id.items() for index in range(sample["target_count"])}
    matched = {}
    matching = "si_sdr" if task == "separation" else "fixed"
    for row in _read_csv(folder / "target_mapping.csv"):
        sample_id, target, prediction = row["sample_id"], int(row["target_index"]), int(row["prediction_index"])
        key = sample_id, target
        if key not in expected or (sample_id, prediction) not in expected or key in matched:
            raise ValueError(f"后处理配对包含无效或重复的目标、预测槽位：{key}")
        sample = by_id[sample_id]
        if (row["matching"] != matching or int(row["target_count"]) != sample["target_count"]
                or row["target_path"] != sample["target_paths"][target]
                or row["prediction_path"] != indexed[sample_id][prediction]["prediction_path"]
                or matching == "fixed" and target != prediction):
            raise ValueError(f"后处理配对与当前参考或预测不一致：{key}")
        matched[key] = prediction
    if set(matched) != expected or {(key[0], prediction) for key, prediction in matched.items()} != expected:
        raise ValueError("后处理配对未覆盖每个样本的全部目标与预测")
    rows = read_metric_rows(folder / "metrics.csv")
    names = set(reported_metrics) if reported_metrics is not None else _metric_names(metrics, asr_models)
    expected_scores = {(sample_id, target, name) for sample_id, target in expected for name in names}
    actual_scores = {(row["sample_id"], row["target_index"], row["metric"]) for row in rows}
    if len(rows) != len(expected_scores) or actual_scores != expected_scores or any(
            row["prediction_index"] != matched[(row["sample_id"], row["target_index"])] for row in rows):
        raise ValueError("后处理指标未覆盖全部启用指标或引用错误的预测槽位")
    text_scores = {(row["sample_id"], row["target_index"], identity[1] or "whisper_large") for row in rows
                   if row["status"] == "ok" and (identity := text_metric_identity(row["metric"])) is not None}
    transcript_path = folder / "transcripts.csv"
    transcripts = _read_csv(transcript_path) if transcript_path.is_file() else []
    def transcript_key(row):
        """按实际 ASR 模型关联转录，同一模型的 WER 和 CER 共用文本。"""
        model = row.get("asr_model") or "whisper_large"
        if model == "legacy_whisper_large_v3":
            model = "whisper_large"
        return row["sample_id"], int(row["target_index"]), model

    if len(transcripts) != len(text_scores) or {transcript_key(row) for row in transcripts} != text_scores or any(
            int(row["prediction_index"]) != matched[(row["sample_id"], int(row["target_index"]))] for row in transcripts):
        raise ValueError("后处理转录与有效 WER/CER 的目标及预测槽位不一致")
    return {"samples": len(samples), "predictions": len(matched), "metric_rows": len(rows),
            "transcript_rows": len(transcripts), "metric_status_counts": dict(Counter(row["status"] for row in rows)),
            "metric_failed_counts": dict(Counter(row["metric"] for row in rows if row["status"] == "failed"))}


def _read_published(folder, identity):
    """核验已发布报告的配置、增强清单和报告文件身份，避免复用旧结果。"""
    if folder.is_symlink() or (folder / "run.json").is_symlink():
        raise ValueError(f"后处理评估结果不能使用符号链接：{folder}")
    state = read_json(folder / "run.json")
    if state.get("status") != "completed" or any(state.get(key) != value for key, value in identity.items()):
        raise ValueError(f"已有后处理评估与当前配置或音频清单不一致：{folder}")
    reports = state.get("report_sha256", {})
    if not set(_REPORTS) <= reports.keys() <= {*_REPORTS, *_OPTIONAL_REPORTS} or any(
            (folder / name).is_symlink() or not (folder / name).is_file() or file_sha256(folder / name) != digest
            for name, digest in reports.items()):
        raise ValueError(f"已有后处理评估报告不完整或校验失败：{folder}")
    return state


def postfilter_overall_text(directory, states, source_target_type, reference_types):
    """合并各参考自己的标题和指标，标明源评估使用的参考。"""
    sections = []
    for reference in reference_types:
        if reference in states:
            child = directory / "evaluations" / reference
            heading = evaluation_heading(states[reference], child / "target_mapping.csv")
            overall = (child / "overall.txt").read_text(encoding="utf-8")
            section = with_evaluation_headings(overall, {"model": heading}, overall=True).strip()
            if reference == source_target_type:
                section = section.replace(heading, heading + " 与源评估同参考", 1)
            sections.append(section)
    return "\n\n".join(sections) + "\n" if sections else ""


def _write_overall(directory, states, source_target_type, reference_types):
    """按参考顺序原子发布已完成的总体报告。"""
    content = postfilter_overall_text(directory, states, source_target_type, reference_types)
    if content:
        with tempfile.TemporaryDirectory(prefix=".overall_", dir=directory) as temporary_dir:
            temporary = Path(temporary_dir) / "overall.txt"
            temporary.write_text(content, encoding="utf-8")
            temporary.replace(directory / "overall.txt")


def migrated_postfilter_compatible(plan, output, state):
    """核验迁移报告的原计算条件，允许纯报表或调度代码变更后继续复用完成态。"""
    references = tuple(plan["samples_by_reference"])
    if (state.get("inference_status") != "completed"
            or set(state.get("evaluations", {})) != set(references)):
        return False
    manifest_sha256 = file_sha256(Path(output) / "model_output/outputs.csv")
    for reference in references:
        identity = {"schema": 1, "reference_type": reference,
                    "plan_fingerprint": state["identity"]["evaluation_fingerprint"],
                    "manifest_sha256": manifest_sha256}
        try:
            published = _read_published(Path(output) / "evaluations" / reference, identity)
        except (OSError, ValueError):
            return False
        if published.get("report_migration", {}).get("scoring_contract") != 1:
            return False
        if published.get("annotation_sha256") != json_sha256(annotation_identity(plan["samples_by_reference"][reference])):
            return False
        if published.get("metric_metadata", {}).get("parameters", {}) != plan["source_metric_parameters"]:
            return False
        names = published.get("reported_metrics", ())
        asr_models = {identity[1] or "whisper_large" for name in names
                      if (identity := text_metric_identity(name)) is not None}
        requested = set(plan["config"].get("asr", {}).get("models", ()))
        if plan.get("asr_explicit") and any(plan["config"]["metrics"].get("text", {}).values()) and not requested <= asr_models:
            return False
        if set(names) != _metric_names(plan["config"]["metrics"], asr_models=asr_models):
            return False
    return True


def evaluate_postfilter(plan, indexed, output_dir, *, devices, cpu_threads, on_progress=None, on_published=None):
    """为已核验的增强清单评分，按参考独立保存指标并复用完整的已有阶段。"""
    output = Path(output_dir).resolve(strict=True)
    manifest = output / "model_output" / "outputs.csv"
    if manifest.is_symlink():
        raise ValueError(f"增强预测清单不能使用符号链接：{manifest}")
    manifest_sha256 = file_sha256(manifest)
    dataset, task = plan["dataset"], plan["task"]
    reference_types = tuple(plan["samples_by_reference"])
    datasets = [(dataset, samples) for samples in plan["samples_by_reference"].values()]
    for _, samples in datasets:
        if {sample["sample_id"] for sample in samples} != set(indexed) or any(
                sample["target_count"] != len(indexed[sample["sample_id"]]) for sample in samples):
            raise ValueError("增强预测与后处理要求的样本和目标数量不一致")
    if any(not Path(row["prediction_path"]).is_relative_to(output / "model_output" / "audio")
           for rows in indexed.values() for row in rows):
        raise ValueError("增强预测必须全部来自当前模型的 audio 目录")
    root = output / "evaluations"
    if root.is_symlink() or any((root / reference).is_symlink() for reference in reference_types):
        raise ValueError(f"后处理评估目录不能使用符号链接：{root}")
    root.mkdir(exist_ok=True)
    runtime, tokens = _runtime(plan["config"], devices, cpu_threads)
    config = {**plan["config"], "runtime": runtime}
    identities = {reference: {"schema": 1, "reference_type": reference, "plan_fingerprint": plan["fingerprint"],
                              "manifest_sha256": manifest_sha256} for reference in reference_types}
    states = {reference: _read_published(root / reference, identities[reference])
              for reference in reference_types if (root / reference).exists()}
    _write_overall(output, states, plan["source_target_type"], reference_types)
    for reference, state in states.items():
        if on_published is not None:
            on_published(reference, state)
    pending = [reference for reference in reference_types if reference not in states]
    if not pending:
        return states
    with evaluation_workers(_CODE_ROOT, config, datasets, device_tokens=tokens) as workers:
        for reference in pending:
            samples = plan["samples_by_reference"][reference]

            def progress(count):
                """把当前参考完成的混合数交给入口汇报。"""
                if on_progress is not None:
                    on_progress(reference, count, len(samples))

            with tempfile.TemporaryDirectory(prefix=f".{reference}_", dir=root) as temporary:
                staged = Path(temporary) / reference
                folder = staged / "model_output"
                folder.mkdir(parents=True)
                annotations = workers.evaluate(staged, "model", task, dataset, samples, indexed, on_progress=progress)
                if any(config["metrics"]["text"].values()) and not (folder / "transcripts.csv").exists():
                    write_transcripts(folder / "transcripts.csv", [])
                totals = _verify_reports(folder, samples, indexed, config["metrics"], task,
                                         asr_models=config.get("asr", {}).get("models", ["whisper"]))
                rebuild_summary(staged, dataset["name"], {"model": {
                    "evaluation_status": "completed", "evaluation_samples": samples,
                    "evaluation_target_type": reference,
                }})
                for path in folder.iterdir():
                    path.rename(staged / path.name)
                folder.rmdir()
                reports = {name: file_sha256(staged / name) for name in (*_REPORTS, *_OPTIONAL_REPORTS)
                           if (staged / name).is_file()}
                if file_sha256(manifest) != manifest_sha256:
                    raise RuntimeError("增强预测清单在评分期间发生变化")
                state = {**identities[reference], **totals, "status": "completed", "metric_metadata": workers.metadata,
                         "annotation_sha256": json_sha256(annotations), "report_sha256": reports,
                         "finished_at": datetime.now().astimezone().isoformat(timespec="seconds")}
                write_json(staged / "run.json", state)
                staged.rename(root / reference)
            workers.release_branch()
            states[reference] = state
            _write_overall(output, states, plan["source_target_type"], reference_types)
            if on_published is not None:
                on_published(reference, state)
    return states
