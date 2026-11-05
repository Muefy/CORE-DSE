"""从完整原始预测重新匹配目标并评估，永不重写推理清单或复用旧 PIT。"""

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from utils.evaluation.evaluation_output import METRIC_FIELDS, summarize_metrics, write_summary
from utils.inference.inference_config import read_json
from utils.inference.inference_data import annotation_identity, file_sha256, json_sha256, read_sample
from utils.inference.inference_output import read_predictions, write_csv


MAPPING_FIELDS = ("sample_id", "target_index", "prediction_index", "target_count", "target_path",
                  "prediction_path", "speaker_doa_deg", "matching")


def resolve_prediction_run(path):
    """沿复评记录定位原始推理 run，拒绝循环引用和未完整发布的预测。"""
    current, visited = Path(path).resolve(), set()
    while current not in visited:
        visited.add(current)
        info = read_json(current / "run.json")
        if info.get("schema") != 1 or info.get("inference_status") != "completed":
            raise ValueError("prediction_run 没有完整发布的原始推理结果")
        origin = info.get("prediction_run")
        if not origin:
            return current, info
        current = Path(origin).resolve()
    raise ValueError("prediction_run 存在循环引用")


def prepare_evaluation(config, datasets, definition, identities):
    """严格核验原始预测、权重和模型输入身份，允许只调整当前评估标注。"""
    if config["mode"] != "evaluate":
        return {}, None
    origin, info = resolve_prediction_run(config["prediction_run"])
    if info.get("prediction_definition") != definition:
        raise ValueError("已有预测的任务、权重或预测运行定义与当前实验不一致")
    indexed = {}
    for dataset, samples in datasets:
        name = dataset["name"]
        saved = info.get("datasets", {}).get(name)
        current_identity = identities[name]
        if isinstance(saved, dict) and definition["count_conditioned"] and dataset.get("target_count") is None:
            # 补标签不重新调用模型，沿用原调用的数量条件，而非把新标签当成新查询。
            prior = {item["sample_id"]: item for item in saved.get("input_identity", {}).get("samples", [])}
            for item in current_identity["samples"]:
                if item["sample_id"] in prior:
                    item["query_target_count"] = prior[item["sample_id"]]["query_target_count"]
            current_identity["input_sha256"] = json_sha256({"task": definition["task"], "samples": current_identity["samples"]})
        if not isinstance(saved, dict) or saved.get("input_identity", {}).get("input_sha256") != current_identity["input_sha256"]:
            raise ValueError(f"已有预测的实际混合或模型查询已改变：{name}")
        manifest = origin / name / "predictions.csv"
        if not manifest.is_file() or file_sha256(manifest) != saved.get("manifest_sha256"):
            raise ValueError(f"原始预测清单缺失或内容已改变：{manifest}")
        indexed[name] = read_predictions(manifest, samples)
        for sample in samples:
            sample["prediction_count"] = indexed[name][sample["sample_id"]][0]["prediction_count"]
            if sample["target_count"] is None:
                sample["target_count"] = sample["prediction_count"]
    return indexed, str(origin)


def create_metric_suite(config, datasets):
    """只在评估阶段初始化实际适用的依赖，不让资源失败抹掉已完成推理。"""
    from utils.evaluation.metric_suite import MetricSuite

    has_targets = any(sample["target_paths"] for _, samples in datasets for sample in samples)
    has_multiple = any(len(sample["target_paths"]) > 1 for _, samples in datasets for sample in samples)
    return MetricSuite(config["metrics"], config["resources"]["root"],
                       device=config["runtime"]["metric_device"],
                       has_targets=has_targets, has_multiple_targets=has_multiple)


def read_prediction_audio(rows, sample):
    """读取已经核验的单通道 PCM16 原始输出，不改变输出槽位顺序。"""
    prediction = np.stack([sf.read(row["prediction_path"], dtype="float32")[0] for row in rows])
    if prediction.shape != (len(rows), sample["num_samples"]) or not np.isfinite(prediction).all():
        raise ValueError(f"原始预测的形状或数值错误：{sample['sample_id']}")
    return prediction


def finalize_evaluation(run, task, prediction_records, suite):
    """每次基于当前目标重匹配原始预测，分别保存目标映射和逐目标指标。"""
    run = Path(run)
    summaries, annotations = [], {}
    for dataset, samples, indexed in prediction_records:
        mapping, metrics = [], []
        annotations[dataset["name"]] = annotation_identity(samples)
        for position, sample in enumerate(samples, 1):
            rows = sorted(indexed[sample["sample_id"]], key=lambda row: row["prediction_index"])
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
            directions = sample.get("speaker_doas_deg", [])
            if directions and len(directions) != count:
                raise ValueError(f"当前目标方向数量与原始输出不一致：{sample['sample_id']}")
            for target_index, prediction_index in enumerate(permutation):
                mapping.append({
                    "sample_id": sample["sample_id"], "target_index": target_index,
                    "prediction_index": prediction_index, "target_count": count,
                    "target_path": sample["target_paths"][target_index] if targets is not None else "",
                    "prediction_path": rows[prediction_index]["prediction_path"],
                    "speaker_doa_deg": json.dumps(directions[target_index]) if directions else "",
                    "matching": matching,
                })
            for record in suite.evaluate(prediction, targets, mixture, sample["sample_rate"], task,
                                         mixture_channel=dataset["target_channel"]):
                target_index = int(record["target_index"])
                if not 0 <= target_index < count:
                    raise ValueError("指标记录引用了不存在的目标")
                row = {"sample_id": sample["sample_id"], "prediction_index": permutation[target_index], **record}
                metrics.append(row)
                if row["status"] == "failed":
                    with (run / "run.log").open("a", encoding="utf-8") as log:
                        log.write(f"metric_failed dataset={dataset['name']} sample_id={sample['sample_id']} target={target_index} metric={row['metric']} reason={row['reason']}\n")
            print(f"stage=evaluate dataset={dataset['name']} mixture={position}/{len(samples)} sample_id={sample['sample_id']}", flush=True)
        folder = run / dataset["name"]
        folder.mkdir(parents=True, exist_ok=True)
        write_csv(folder / "target_mapping.csv", mapping, MAPPING_FIELDS)
        write_csv(folder / "metrics.csv", metrics, METRIC_FIELDS)
        summaries.extend(summarize_metrics(dataset["name"], samples, metrics))
    write_summary(run, summaries)
    return annotations
