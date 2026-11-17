"""按测试集和独立输出目录原位评估波形，报告进度并保留原始预测。"""

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from utils.evaluation.evaluation_output import METRIC_FIELDS
from utils.inference.inference_config import read_json
from utils.inference.inference_data import annotation_identity, file_sha256, json_sha256, read_sample
from utils.inference.inference_output import output_directory, read_predictions, write_csv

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
            result[name][output] = read_predictions(manifest, samples)
    return result


def metric_suite_options(config, datasets):
    """根据所有待评估样本选择各进程使用的同一套指标依赖。"""
    has_targets = any(sample["target_paths"] for _, samples in datasets for sample in samples)
    has_multiple = any(len(sample["target_paths"]) > 1 for _, samples in datasets for sample in samples)
    return {"metrics": config["metrics"], "resource_root": config["resources"]["root"],
            "device": config["runtime"]["metric_device"], "has_targets": has_targets,
            "has_multiple_targets": has_multiple}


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


def evaluate_sample(task, dataset, sample, rows, suite):
    """评估一条 mixture，保留原始输出槽位并返回当前参考的配对和指标。"""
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
    for record in suite.evaluate(prediction, targets, mixture, sample["sample_rate"], task,
                                 mixture_channel=dataset["target_channel"]):
        target_index = int(record["target_index"])
        if not 0 <= target_index < count:
            raise ValueError("指标记录引用不存在的目标")
        metrics.append({"sample_id": sample["sample_id"], "prediction_index": permutation[target_index], **record})
    return mapping, metrics


def write_evaluation(dataset_dir, output_name, mapping, metrics):
    """由评估主进程发布配对、指标和失败诊断。"""
    directory = Path(dataset_dir)
    folder = directory / output_directory(output_name)
    mapping_path, metrics_path = folder / "target_mapping.csv", folder / "metrics.csv"
    try:
        write_csv(mapping_path, mapping, MAPPING_FIELDS)
        write_csv(metrics_path, metrics, METRIC_FIELDS)
    finally:
        for path in (mapping_path, metrics_path):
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
    for position, sample in enumerate(samples, 1):
        sample_mapping, sample_metrics = evaluate_sample(task, dataset, sample, indexed[sample["sample_id"]], suite)
        mapping.extend(sample_mapping)
        metrics.extend(sample_metrics)
        if on_sample is not None:
            on_sample()
        else:
            print(f"stage=evaluate output={output_name} dataset={dataset['name']} mixture={position}/{len(samples)} sample_id={sample['sample_id']}", flush=True)
    write_evaluation(dataset_dir, output_name, mapping, metrics)
    return annotations
