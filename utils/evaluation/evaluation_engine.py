"""有界预读评估波形，重叠 CPU 指标与 GPU 神经评分，并原位发布完整结果。"""

import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import soundfile as sf

from utils.evaluation.asr_config import normalize_asr_language
from utils.evaluation.evaluation_output import METRIC_FIELDS, ordered_metric_rows, split_transcript_rows, write_transcripts
from utils.inference.inference_config import read_json
from utils.inference.inference_data import annotation_identity, audio_identity, file_sha256, json_sha256, read_sample
from utils.inference.inference_output import output_directory, read_predictions, require_full_prediction_audio, write_csv

MAPPING_FIELDS = ("sample_id", "target_index", "prediction_index", "target_count", "target_path",
                  "prediction_path", "speaker_doa_deg", "matching")


def resolve_prediction_run(path):
    """只接受新格式 weight_outputs 根目录，不追踪任何历史或自引用链。"""
    root = Path(path).expanduser().resolve()
    if not root.is_dir() or not root.name.endswith("_outputs") or (root / "run.json").exists():
        raise ValueError("prediction_run 必须是无根级 run.json 的 <底座权重stem>_outputs 目录")
    return root


def prepare_evaluation(config, datasets, definitions, identities, expected_root):
    """按所选测试集和分支检查完整输入、权重及原始输出内容身份。"""
    if config["mode"] != "evaluate":
        return {}
    root = resolve_prediction_run(config["prediction_run"])
    if root != Path(expected_root).resolve():
        raise ValueError("prediction_run 不属于当前实验所选底座权重")
    result = {}
    for dataset, samples in datasets:
        name = dataset["name"]
        info = read_json(root / name / "run.json")
        if info.get("schema") != 1 or not isinstance(info.get("outputs"), dict):
            raise ValueError("测试集推理记录不符合当前规范")
        result[name] = {}
        for output in config["output_names"]:
            state = info["outputs"].get(output, {})
            require_full_prediction_audio(state, f"评估 {name}/{output}")
            if state.get("inference_status") != "completed" or state.get("prediction_definition") != definitions[output]:
                raise ValueError(f"已有输出 {name}/{output} 没有完整发布或其预测定义已改变")
            current = identities[name]
            if definitions[output]["count_conditioned"] and dataset.get("target_count") is None:
                prior = {item["sample_id"]: item for item in state.get("input_identity", {}).get("samples", [])}
                for item in current["samples"]:
                    if item["sample_id"] in prior:
                        item["query_target_count"] = prior[item["sample_id"]]["query_target_count"]
                current["input_sha256"] = json_sha256({"task": definitions[output]["task"], "samples": current["samples"]})
            if state.get("input_identity", {}).get("input_sha256") != current["input_sha256"]:
                raise ValueError(f"已有输出 {name}/{output} 的实际混合或模型查询已改变")
            manifest = root / name / output_directory(output) / "outputs.csv"
            if not manifest.is_file() or file_sha256(manifest) != state.get("manifest_sha256"):
                raise ValueError(f"已有原始输出清单缺失或已改变：{manifest}")
            if definitions[output]["task"] == "localization_3d":
                from utils.inference.localization_output import read_localization_predictions

                if state.get("fixed_elevation_range_deg") not in (None, config["decoder"]["elevation_range_deg"]):
                    raise ValueError(f"{name} 更换角度搜索范围需要推理时开启 output.save_raw_predictions")
                result[name][output] = read_localization_predictions(manifest, samples)
            else:
                result[name][output] = read_predictions(manifest, samples)
    return result


def metric_suite_options(config, datasets):
    """根据所有待评估样本选择各进程使用的同一套指标依赖。"""
    has_targets = any(sample["target_paths"] for _, samples in datasets for sample in samples)
    has_multiple = any(len(sample["target_paths"]) > 1 for _, samples in datasets for sample in samples)
    references = [reference for _, samples in datasets for sample in samples
                  for reference in sample.get("speaker_references", [])]
    return {"metrics": config["metrics"], "resource_root": config["resources"]["root"],
            "device": config["runtime"]["metric_device"], "dns_device": config["runtime"].get("metric_dns_device"),
            "asr": config.get("asr"), "metric_batch_size": config["runtime"].get("metric_batch_size", 8),
            "metric_cpu_workers": config["runtime"].get("metric_cpu_workers", 32),
            "metric_prefetch_batches": config["runtime"].get("metric_prefetch_batches", 2),
            "has_targets": has_targets,
            "has_multiple_targets": has_multiple,
            "has_enrollment": any(reference["enrollment"] for reference in references),
            "has_transcript": any(reference["transcript"] for reference in references),
            "asr_languages": sorted({reference.get("language", "en") for reference in references if reference["transcript"]})}


def prepare_speaker_references(dataset, samples, metrics):
    """按主 CSV 的原始说话人索引读取评分转录与注册语音身份。"""
    use_enrollment = metrics.get("speaker", {}).get("spksim", False)
    use_transcript = any(metrics.get("text", {}).get(name, False) for name in ("wer", "cer"))
    if not (use_enrollment or use_transcript):
        return
    from utils.data.dataloader_annotations import _audio_path, _integer, _read_jsonl

    root = Path(dataset["csv_path"]).resolve().parent
    annotations_path, enrollments_path = root / "annotations.jsonl", root / "enrollment.jsonl"
    annotations = _read_jsonl(annotations_path, "sample_id") if annotations_path.is_file() else {}
    enrollments = _read_jsonl(enrollments_path, "enrollment_id") if use_enrollment and enrollments_path.is_file() else {}
    enrollment_identities = {}
    language = normalize_asr_language(dataset.get("language", "en"))
    for sample in samples:
        if language != "en":
            sample["language"] = language
        sample_id = sample["sample_id"]
        annotation = annotations.get(sample_id, {})
        speakers = {}
        for row in annotation.get("speakers", []):
            index = _integer(row.get("speaker_index"), f"{sample_id}.speaker_index")
            if index in speakers:
                raise ValueError(f"说话人目标索引重复：{sample_id}/{index}")
            speakers[index] = row
        references = []
        for index in sample["target_indices"]:
            row = speakers.get(index, {})
            speaker_id = row.get("speaker_id")
            transcript = row.get("transcript") if use_transcript else None
            if transcript is not None and not isinstance(transcript, str):
                raise ValueError(f"说话人参考转录必须为字符串：{sample_id}/{index}")
            enrollment_id = row.get("enrollment_id") if use_enrollment else None
            entry = enrollments.get(enrollment_id)
            enrollment = None
            if entry is not None:
                if not speaker_id or entry.get("speaker_id") != speaker_id:
                    raise ValueError(f"注册语音与目标说话人不一致：{sample_id}/{index}")
                if enrollment_id not in enrollment_identities:
                    path = _audio_path(entry.get("enrollment_path"), root, enrollment_id)
                    identity = audio_identity(path, 0)
                    if (identity["channels"] != 1 or identity["sample_rate"] != entry.get("sample_rate")
                            or identity["num_samples"] != entry.get("num_samples")):
                        raise ValueError(f"注册语音与清单声明不一致：{path}")
                    enrollment_identities[enrollment_id] = {
                        "enrollment_path": str(path), "enrollment_id": enrollment_id,
                        **{key: identity[key] for key in ("sample_rate", "num_samples", "waveform_sha256")},
                    }
                enrollment = enrollment_identities[enrollment_id]
            reference = {"speaker_index": index, "speaker_id": speaker_id,
                         "transcript": transcript, "enrollment": enrollment}
            if language != "en":
                reference["language"] = language
            references.append(reference)
        sample["speaker_references"] = references


def create_metric_suite(config, datasets):
    """为单进程评估初始化可复用的模型和依赖。"""
    from utils.evaluation.metric_suite import MetricSuite

    return MetricSuite(**metric_suite_options(config, datasets))


def read_prediction_audio(rows, sample):
    """读取已经核验的 PCM16 原始输出，保持 prediction_index 原始槽位顺序。"""
    prediction = np.stack([sf.read(row["prediction_path"], dtype="float32")[0] for row in rows])
    if prediction.shape != (len(rows), sample["num_samples"]) or not np.isfinite(prediction).all():
        raise ValueError(f"原始预测的形状或数值错误：{sample['sample_id']}")
    return prediction


def _prepare_sample(task, dataset, sample, rows):
    """只读取和配对一次原始输出，供批量预计算及逐目标评分共同使用。"""
    rows = sorted(rows, key=lambda row: row["prediction_index"])
    count = len(rows)
    if [row["prediction_index"] for row in rows] != list(range(count)):
        raise ValueError(f"原始输出槽位不完整：{sample['sample_id']}")
    if sample["target_count"] is None:
        sample["target_count"] = count
    if sample["target_count"] != count:
        raise ValueError(f"预测与当前目标数量不一致：{sample['sample_id']}")
    mixture, targets = read_sample(sample, dataset)
    prediction = read_prediction_audio(rows, sample)
    permutation = list(range(count))
    matching = "fixed" if task != "separation" else "unmatched"
    if task == "separation" and targets is not None:
        from utils.evaluation.metric_suite import match_predictions

        prediction, permutation = match_predictions(prediction, targets)
        matching = "si_sdr"
    return rows, mixture, targets, prediction, permutation, matching


def evaluate_sample(task, dataset, sample, rows, suite, *, prepared=None):
    """评估一条 mixture，保留原始输出槽位并返回当前参考的配对和指标。"""
    rows, mixture, targets, prediction, permutation, matching = (
        _prepare_sample(task, dataset, sample, rows) if prepared is None else prepared
    )
    count = len(rows)
    directions = sample.get("speaker_doas_deg", [])
    if directions and len(directions) != count:
        raise ValueError(f"当前目标方向数量与原始输出不一致：{sample['sample_id']}")
    mapping, metrics = [], []
    for target_index, prediction_index in enumerate(permutation):
        mapping.append({"sample_id": sample["sample_id"], "target_index": target_index,
                        "prediction_index": prediction_index, "target_count": count,
                        "target_path": sample["target_paths"][target_index] if targets is not None else "",
                        "prediction_path": rows[prediction_index]["prediction_path"],
                        "speaker_doa_deg": json.dumps(directions[target_index]) if directions else "",
                        "matching": matching})
    options = {"mixture_channel": dataset["target_channel"]}
    if "speaker_references" in sample and matching != "unmatched":
        options["speaker_references"] = sample["speaker_references"]
    for record in suite.evaluate(prediction, targets, mixture, sample["sample_rate"], task, **options):
        target_index = int(record["target_index"])
        if not 0 <= target_index < count:
            raise ValueError("指标记录引用不存在的目标")
        metrics.append({"sample_id": sample["sample_id"], "prediction_index": permutation[target_index], **record})
    return mapping, metrics


def _prepare_mixture_sample(dataset, sample):
    """读取一次混合及全部参考类型，保持原有文件内容校验。"""
    mixture, _ = read_sample(sample, dataset, load_targets=False)
    targets_by_type = {}
    for kind, paths in sample["target_paths_by_type"].items():
        targets = []
        for path in paths:
            audio, rate = sf.read(path, dtype="float32", always_2d=True)
            if (rate != sample["sample_rate"] or audio.shape != (sample["num_samples"], 1)
                    or not np.isfinite(audio).all() or not np.any(audio)):
                raise ValueError(f"{kind} 参考采样率、形状或波形无效：{path}")
            targets.append(audio[:, 0])
        targets_by_type[kind] = np.stack(targets)
    return mixture, targets_by_type


def evaluate_mixture_sample(dataset, sample, suite, *, prepared=None):
    """一次读取 Mic 0，再按实际参考类型逐路评分并共用场景结果。"""
    mixture, targets_by_type = _prepare_mixture_sample(dataset, sample) if prepared is None else prepared
    paired, scene, speaker = suite.evaluate_mixture(
        mixture[dataset["target_channel"]], targets_by_type, sample["sample_rate"], sample["speaker_references"],
    )

    def annotate(rows):
        """为同一条混合的各项结果增加样本身份。"""
        return [{"sample_id": sample["sample_id"], "prediction_index": 0, **row} for row in rows]

    return {"paired": {kind: annotate(rows) for kind, rows in paired.items()},
            "scene": annotate(scene), "speaker": annotate(speaker)}


def _prepare_evaluation_batch(task, dataset, items, suite):
    """读取一个有限样本块，并先提交其 CPU 工作以重叠下一步 GPU 评分。"""
    started = time.perf_counter()
    prepared, requests, pairs, scenes = [], [], [], []
    for sample, rows in items:
        try:
            if rows is None:
                values = _prepare_mixture_sample(dataset, sample)
                waveform = values[0][dataset["target_channel"]]
                requests.append((waveform, sample["sample_rate"], sample["speaker_references"]))
                scenes.append((waveform, sample["sample_rate"]))
                pairs.extend((waveform, target, sample["sample_rate"])
                             for targets in values[1].values() for target in targets)
            else:
                values = _prepare_sample(task, dataset, sample, rows)
                references = sample.get("speaker_references", []) if values[-1] != "unmatched" else []
                for index, waveform in enumerate(values[3]):
                    requests.append((waveform, sample["sample_rate"], [references[index]] if references else []))
                    scenes.append((waveform, sample["sample_rate"]))
                    if values[2] is not None:
                        pairs.append((waveform, values[2][index], sample["sample_rate"]))
            prepared.append((sample, rows, values))
        except Exception as error:
            raise RuntimeError(f"sample_id={sample['sample_id']} 读取或配对失败：{error}") from error
    reading = suite._timings.setdefault("read_audio", {"seconds": 0.0, "groups": 0, "waveforms": 0})
    reading["seconds"] += time.perf_counter() - started
    reading["groups"] += 1
    reading["waveforms"] += len(items)
    return prepared, requests, suite.prepare_cpu_batch(pairs, scenes)


def _evaluate_prepared_batch(task, dataset, prepared, requests, ticket, suite):
    """激活对应 CPU 票据并按原顺序发布已经预读的整块结果。"""
    try:
        suite.prepare_batch(requests)
        suite.activate_cpu_batch(ticket)
        for sample, rows, values in prepared:
            if rows is None:
                result = evaluate_mixture_sample(dataset, sample, suite, prepared=values)
            else:
                mapping, metrics = evaluate_sample(task, dataset, sample, rows, suite, prepared=values)
                result = {"mapping": mapping, "metrics": metrics}
            yield {"sample_id": sample["sample_id"], "target_count": sample["target_count"], **result}
    finally:
        suite.clear_batch()


def evaluate_batch(task, dataset, items, suite):
    """保持单块调用兼容，同时复用 CPU 进程池与同块神经指标预计算。"""
    yield from _evaluate_prepared_batch(task, dataset, *_prepare_evaluation_batch(task, dataset, items, suite), suite)


def evaluate_batches(task, dataset, items, suite):
    """最多预读指定块数，CPU 评分与 GPU 预热交叠且输出顺序保持不变。"""
    chunks = iter(items[start:start + suite.metric_batch_size] for start in range(0, len(items), suite.metric_batch_size))
    pending = deque()
    started = time.perf_counter()
    try:
        for _ in range(suite.metric_prefetch_batches):
            block = next(chunks, None)
            if block is None:
                break
            pending.append(_prepare_evaluation_batch(task, dataset, block, suite))
        while pending:
            work = pending.popleft()
            yield from _evaluate_prepared_batch(task, dataset, *work, suite)
            block = next(chunks, None)
            if block is not None:
                pending.append(_prepare_evaluation_batch(task, dataset, block, suite))
    finally:
        entry = suite._timings.setdefault("evaluation_wall", {"seconds": 0.0, "groups": 0})
        entry["seconds"] += time.perf_counter() - started
        entry["groups"] += 1


def write_evaluation(dataset_dir, output_name, mapping, metrics):
    """由评估主进程发布配对、指标、转录和失败诊断。"""
    directory = Path(dataset_dir)
    folder = directory / output_directory(output_name)
    mapping_path, metrics_path = folder / "target_mapping.csv", folder / "metrics.csv"
    transcript_path = folder / "transcripts.csv"
    metrics, transcripts = split_transcript_rows(ordered_metric_rows(metrics))
    try:
        write_csv(mapping_path, mapping, MAPPING_FIELDS)
        write_csv(metrics_path, metrics, METRIC_FIELDS)
        if transcripts or transcript_path.is_file():
            write_transcripts(transcript_path, transcripts)
    finally:
        for path in (mapping_path, metrics_path, transcript_path):
            path.with_name(path.name + ".tmp").unlink(missing_ok=True)
    failures = [
        f"metric_failed output={output_name} sample_id={row['sample_id']} target={row['target_index']} "
        f"metric={row['metric']} reason={row['reason']}\n"
        for row in metrics if row["status"] == "failed"
    ]
    if failures:
        with (directory / "run.log").open("a", encoding="utf-8") as log:
            log.writelines(failures)


def evaluate_output(dataset_dir, output_name, task, dataset, samples, indexed, suite, on_sample=None):
    """串行计算一个输出分支的指标并保留原始预测。"""
    mapping, metrics = [], []
    annotations = annotation_identity(samples)
    position = 0
    items = [(sample, indexed[sample["sample_id"]]) for sample in samples]
    for record in evaluate_batches(task, dataset, items, suite):
        mapping.extend(record["mapping"])
        metrics.extend(record["metrics"])
        position += 1
        if on_sample is not None:
            on_sample()
        else:
            print(f"stage=evaluate output={output_name} dataset={dataset['name']} mixture={position}/{len(samples)} sample_id={record['sample_id']}", flush=True)
    write_evaluation(dataset_dir, output_name, mapping, metrics)
    return annotations
