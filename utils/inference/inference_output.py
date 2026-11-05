"""保存逐源预测索引与通用 JSON、CSV 记录，供独立推理和评估流程共用。"""

import csv
import json
from collections import defaultdict
from pathlib import Path


PREDICTION_FIELDS = ("uid", "source_index", "prediction_source_index", "source_count", "mixture_path", "reference_path", "prediction_path", "sample_rate", "num_samples", "doa", "permutation", "matching")


def write_json(path, payload):
    """原子发布运行或进程记录，避免读取到半份 JSON。"""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows, fields):
    """使用明确列序写入 UTF-8 CSV，保留逐源错误诊断。"""
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_predictions(path):
    """读取已有 run 的逐源预测索引，拒绝重复源或不完整字段。"""
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(PREDICTION_FIELDS) <= set(reader.fieldnames or []):
            raise ValueError(f"预测索引缺少必需字段：{path}")
        rows = list(reader)
    grouped = defaultdict(list)
    known = set()
    for row in rows:
        key = row["uid"], int(row["source_index"])
        if key in known:
            raise ValueError(f"预测索引包含重复源：{key}")
        known.add(key)
        grouped[row["uid"]].append(row)
    for uid, entries in grouped.items():
        entries.sort(key=lambda item: int(item["source_index"]))
        count = int(entries[0]["source_count"])
        if [int(row["source_index"]) for row in entries] != list(range(count)) or any(int(row["source_count"]) != count for row in entries):
            raise ValueError(f"预测索引的源数或源顺序不完整：{uid}")
    return dict(grouped)
