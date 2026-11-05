"""保存逐目标评估记录，先在混合内平均目标，再按混合等权汇总。"""

import math
from collections import defaultdict
from pathlib import Path

from utils.data.data_contract import get_target_count
from utils.inference.inference_output import write_csv


METRIC_FIELDS = ("uid", "target_index", "metric", "value", "status", "reason")
SUMMARY_FIELDS = ("dataset", "target_count", "metric", "mean", "total_mixtures", "successful_mixtures", "failed_mixtures", "not_applicable_mixtures", "valid_targets", "failed_targets", "not_applicable_targets")


def _summarize_group(dataset_name, samples, rows, target_count):
    """每个 metric 先平均 mixture 内全部源，再按 mixture 等权平均。"""
    by_metric = defaultdict(lambda: defaultdict(list))
    counts = {sample["uid"]: get_target_count(sample) for sample in samples}
    if len(counts) != len(samples):
        raise ValueError("指标汇总样本包含重复 uid")
    for row in rows:
        if row["uid"] not in counts:
            raise ValueError(f"指标引用未知 uid：{row['uid']}")
        by_metric[row["metric"]][row["uid"]].append(row)
    summary = []
    for metric, mixtures in sorted(by_metric.items()):
        values, failed, inapplicable = [], 0, 0
        target_counts = {"ok": 0, "failed": 0, "not_applicable": 0}
        for uid, count in counts.items():
            entries = mixtures.get(uid, [])
            if len(entries) != count or sorted(row["target_index"] for row in entries) != list(range(count)):
                raise ValueError(f"metric={metric} 的逐目标记录不完整：{uid}")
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
        summary.append({"dataset": dataset_name, "target_count": target_count, "metric": metric, "mean": sum(values) / len(values) if values else None,
                        "total_mixtures": len(samples), "successful_mixtures": len(values), "failed_mixtures": failed,
                        "not_applicable_mixtures": inapplicable, "valid_targets": target_counts["ok"],
                        "failed_targets": target_counts["failed"], "not_applicable_targets": target_counts["not_applicable"]})
    return summary


def summarize_metrics(dataset_name, samples, rows):
    """同时生成全部混合及各监督目标数量分组的等权汇总。"""
    summary = _summarize_group(dataset_name, samples, rows, "all")
    for count in sorted({sample["target_count"] for sample in samples}):
        subset = [sample for sample in samples if sample["target_count"] == count]
        ids = {sample["uid"] for sample in subset}
        summary.extend(_summarize_group(dataset_name, subset, [row for row in rows if row["uid"] in ids], count))
    return summary


def write_summary(run_dir, rows):
    """同时保存可筛选 CSV 与可直接阅读的文本摘要。"""
    directory = Path(run_dir)
    write_csv(directory / "summary.csv", rows, SUMMARY_FIELDS)
    lines = []
    for row in rows:
        value = "N/A" if row["mean"] is None else f"{row['mean']:.6f}"
        lines.append(f"{row['dataset']} | targets={row['target_count']} | {row['metric']}: {value} | mixture ok={row['successful_mixtures']}/{row['total_mixtures']} failed={row['failed_mixtures']} not_applicable={row['not_applicable_mixtures']}")
    (directory / "summary.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
