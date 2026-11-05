"""检查已有预测、读取 PCM16、固定源匹配并统一执行离线评估与结果保存。"""

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from utils.evaluation.evaluation_output import METRIC_FIELDS, summarize_metrics, write_summary
from utils.inference.inference_config import absolute_path
from utils.inference.inference_data import read_sample
from utils.inference.inference_output import PREDICTION_FIELDS, read_predictions, write_csv


def prepare_evaluation(config, datasets):
    """逐项确认已有 PCM16 预测与本轮测试清单完全对应，不跳过缺失样本。"""
    if config["mode"] != "evaluate":
        return {}
    run = Path(config["prediction_run"])
    predictions = {}
    for dataset, samples in datasets:
        indexed = read_predictions(run / dataset["name"] / "predictions.csv")
        if set(indexed) != {sample["uid"] for sample in samples}:
            raise ValueError(f"已有预测与 dataset={dataset['name']} 的 mixture 清单不一致")
        for sample in samples:
            rows = indexed[sample["uid"]]
            if sample["target_count"] is None:
                sample["target_count"] = len(rows)
            if len(rows) != sample["target_count"]:
                raise ValueError(f"已有预测源数不一致：{sample['uid']}")
            for row in rows:
                path = absolute_path(row["prediction_path"], run)
                if not path.is_file():
                    raise FileNotFoundError(f"已有预测不存在：{path}")
                info = sf.info(path)
                if info.samplerate != sample["sample_rate"] or info.frames != sample["num_samples"] or info.channels != 1 or info.subtype != "PCM_16":
                    raise ValueError(f"已有预测采样率、长度、通道或 PCM16 格式不符：{path}")
                row["prediction_path"] = str(path)
        predictions[dataset["name"]] = indexed
    return predictions


def create_metric_suite(config):
    """仅在实际评估模式下初始化指标套件，不为 infer 加载学习型资源。"""
    if config["mode"] == "infer":
        return None
    from utils.evaluation.metric_suite import MetricSuite

    return MetricSuite(config["metrics"], config["resources"]["root"], device=config["runtime"]["metric_device"])


def read_prediction_audio(rows, sample):
    """读取已保存的 PCM16 预测，保留量化后的数值并检查完整源数与长度。"""
    prediction = np.stack([sf.read(row["prediction_path"], dtype="float32")[0] for row in rows])
    if prediction.shape != (sample["target_count"], sample["num_samples"]) or not np.isfinite(prediction).all():
        raise ValueError(f"PCM16 预测形状或数值错误：{sample['uid']}")
    return prediction


def finalize_evaluation(run, task, prediction_records, suite):
    """全部推理 worker 退出后，统一读取 PCM16、匹配源顺序并执行公共指标。"""
    summaries = []
    for dataset, samples, indexed in prediction_records:
        predictions, metrics = [], []
        for position, sample in enumerate(samples, 1):
            rows = sorted(indexed[sample["uid"]], key=lambda row: int(row["target_index"]))
            count = len(rows)
            if sample["target_count"] is None:
                sample["target_count"] = count
            if count != sample["target_count"] or [int(row["target_index"]) for row in rows] != list(range(count)):
                raise ValueError(f"worker 的预测源数不完整：{sample['uid']}")
            mixture, references = read_sample(sample, dataset)
            prediction = read_prediction_audio(rows, sample)
            if task == "separation" and references is not None and not all(row.get("matching") == "si_sdr" for row in rows):
                from utils.evaluation.metric_suite import match_predictions

                prediction, permutation = match_predictions(prediction, references)
                rows = [rows[int(index)] for index in permutation]
                original_order = [int(row["prediction_target_index"]) for row in rows]
                for target, row in enumerate(rows):
                    row.update(target_index=target, permutation=json.dumps(original_order), matching="si_sdr")
            for target, row in enumerate(rows):
                row.update(target_index=target, target_count=count,
                           reference_path=sample["reference_paths"][target] if references is not None else "")
            predictions.extend(rows)
            if suite is not None:
                for row in suite.evaluate(prediction, references, mixture, sample["sample_rate"], task,
                                          reference_channel=dataset["reference_channel"]):
                    metrics.append({"uid": sample["uid"], **row})
                    if row["status"] == "failed":
                        with (run / "run.log").open("a", encoding="utf-8") as log:
                            log.write(f"metric_failed dataset={dataset['name']} uid={sample['uid']} target={row['target_index']} metric={row['metric']} reason={row['reason']}\n")
            print(f"stage={'evaluate' if suite else 'index'} dataset={dataset['name']} mixture={position}/{len(samples)} uid={sample['uid']}", flush=True)
        predictions.sort(key=lambda row: (row["uid"], int(row["target_index"])))
        metrics.sort(key=lambda row: (row["uid"], row["target_index"], row["metric"]))
        write_csv(run / dataset["name"] / "predictions.csv", predictions, PREDICTION_FIELDS)
        write_csv(run / dataset["name"] / "metrics.csv", metrics, METRIC_FIELDS)
        summaries.extend(summarize_metrics(dataset["name"], samples, metrics))
    write_summary(run, summaries)
