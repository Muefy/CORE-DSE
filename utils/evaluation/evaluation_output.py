"""保存逐目标评估记录，先在混合内平均目标，再按混合等权汇总。"""

import math
from collections import defaultdict
from pathlib import Path

from utils.data.data_contract import get_target_count
from utils.inference.inference_output import write_csv


METRIC_FIELDS = ("sample_id", "target_index", "prediction_index", "metric", "value", "status", "reason")
SUMMARY_FIELDS = ("dataset", "output_name", "target_count", "num_speakers", "metric", "mean", "total_mixtures", "successful_mixtures", "failed_mixtures", "not_applicable_mixtures", "valid_targets", "failed_targets", "not_applicable_targets")


def _summarize_group(dataset_name, samples, rows, target_count="all", num_speakers="all"):
    """每个 metric 先平均 mixture 内全部目标，再按 mixture 等权平均。"""
    by_metric = defaultdict(lambda: defaultdict(list))
    counts = {sample["sample_id"]: get_target_count(sample) for sample in samples}
    if len(counts) != len(samples):
        raise ValueError("指标汇总样本包含重复 sample_id")
    for row in rows:
        if row["sample_id"] not in counts:
            raise ValueError(f"指标引用未知 sample_id：{row['sample_id']}")
        by_metric[row["metric"]][row["sample_id"]].append(row)
    summary = []
    for metric, mixtures in sorted(by_metric.items()):
        values, failed, inapplicable = [], 0, 0
        target_counts = {"ok": 0, "failed": 0, "not_applicable": 0}
        for sample_id, count in counts.items():
            entries = mixtures.get(sample_id, [])
            if len(entries) != count or sorted(row["target_index"] for row in entries) != list(range(count)):
                raise ValueError(f"metric={metric} 的逐目标记录不完整：{sample_id}")
            for row in entries:
                if row["status"] not in target_counts:
                    raise ValueError(f"未知指标状态：{row['status']}")
                target_counts[row["status"]] += 1
            if any(row["status"] == "failed" for row in entries):
                failed += 1
            elif any(row["status"] != "ok" for row in entries):
                inapplicable += 1
            else:
                numbers = [float(row["value"]) for row in entries]
                if not all(math.isfinite(number) for number in numbers):
                    raise ValueError("ok 指标必须为有限数值")
                values.append(sum(numbers) / count)
        summary.append({"dataset": dataset_name, "target_count": target_count, "num_speakers": num_speakers, "metric": metric, "mean": sum(values) / len(values) if values else None,
                        "total_mixtures": len(samples), "successful_mixtures": len(values), "failed_mixtures": failed,
                        "not_applicable_mixtures": inapplicable, "valid_targets": target_counts["ok"],
                        "failed_targets": target_counts["failed"], "not_applicable_targets": target_counts["not_applicable"]})
    return summary


def summarize_metrics(dataset_name, samples, rows):
    """分别按全部混合、监督目标数量和实际场景人数生成等权汇总。"""
    summary = _summarize_group(dataset_name, samples, rows)
    for count in sorted({sample["target_count"] for sample in samples}):
        subset = [sample for sample in samples if sample["target_count"] == count]
        ids = {sample["sample_id"] for sample in subset}
        summary.extend(_summarize_group(dataset_name, subset, [row for row in rows if row["sample_id"] in ids], count))
    for count in sorted({sample.get("num_speakers") for sample in samples}, key=lambda value: -1 if value is None else value):
        subset = [sample for sample in samples if sample.get("num_speakers") == count]
        ids = {sample["sample_id"] for sample in subset}
        summary.extend(_summarize_group(dataset_name, subset, [row for row in rows if row["sample_id"] in ids],
                                       num_speakers="unknown" if count is None else count))
    return summary


def write_summary(run_dir, rows):
    """同时保存可筛选 CSV 与可直接阅读的文本摘要。"""
    directory = Path(run_dir)
    write_csv(directory / "summary.csv", rows, SUMMARY_FIELDS)
    lines = []
    for row in rows:
        value = "N/A" if row["mean"] is None else f"{row['mean']:.6f}"
        lines.append(f"{row['dataset']} | output={row['output_name']} targets={row['target_count']} speakers={row['num_speakers']} | {row['metric']}: {value} | mixture ok={row['successful_mixtures']}/{row['total_mixtures']} failed={row['failed_mixtures']} not_applicable={row['not_applicable_mixtures']}")
    (directory / "summary.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def rebuild_summary(dataset_dir, dataset_name, output_states):
    """按所有保留分支的当前已完成评估重建摘要，不把输出变体当作目标 S。"""
    import csv

    directory, summaries = Path(dataset_dir), []
    for name, state in output_states.items():
        if state.get("evaluation_status") != "completed":
            continue
        samples = state.get("evaluation_samples", [])
        path = directory / name / "metrics.csv"
        if not path.is_file() or not samples:
            raise ValueError(f"已完成分支 {name} 缺少指标或样本声明")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            row["target_index"] = int(row["target_index"])
            row["prediction_index"] = int(row["prediction_index"])
            row["value"] = None if row["value"] == "" else float(row["value"])
        summaries.extend({"output_name": name, **row} for row in summarize_metrics(dataset_name, samples, rows))
    write_summary(directory, summaries)
