"""保存规范的逐目标预测索引，并校验目标数量、排列和音频声明。"""

import csv
import json
from collections import defaultdict
from pathlib import Path


PREDICTION_FIELDS = ("uid", "target_index", "prediction_target_index", "target_count", "mixture_path", "reference_path", "prediction_path", "sample_rate", "num_samples", "doa", "permutation", "matching")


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
    """读取逐目标预测索引，拒绝重复目标、不完整排列及互相矛盾的声明。"""
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or not set(PREDICTION_FIELDS) <= set(fields):
            raise ValueError(f"预测索引缺少必需字段：{path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"预测索引没有有效记录：{path}")
    grouped = defaultdict(list)
    known = set()
    for row in rows:
        if not row["uid"] or not row["prediction_path"]:
            raise ValueError("预测索引的 uid 和 prediction_path 不能为空")
        for field in ("target_index", "prediction_target_index", "target_count", "sample_rate", "num_samples"):
            try:
                value = int(row[field])
            except (ValueError, TypeError) as error:
                raise ValueError(f"预测索引的 {field} 必须为整数") from error
            if value < (0 if field.endswith("index") else 1):
                raise ValueError(f"预测索引的 {field} 超出有效范围")
            row[field] = value
        key = row["uid"], row["target_index"]
        if key in known:
            raise ValueError(f"预测索引包含重复目标：{key}")
        known.add(key)
        grouped[row["uid"]].append(row)
    for uid, entries in grouped.items():
        entries.sort(key=lambda item: int(item["target_index"]))
        count = int(entries[0]["target_count"])
        if [int(row["target_index"]) for row in entries] != list(range(count)) or any(int(row["target_count"]) != count for row in entries):
            raise ValueError(f"预测索引的目标数或目标顺序不完整：{uid}")
        order = [row["prediction_target_index"] for row in entries]
        if sorted(order) != list(range(count)):
            raise ValueError(f"预测索引的原始输出顺序不是完整排列：{uid}")
        for row in entries:
            if any(row[field] != entries[0][field] for field in ("sample_rate", "num_samples", "mixture_path", "matching")):
                raise ValueError(f"同一混合的预测索引声明不一致：{uid}")
            try:
                permutation = json.loads(row["permutation"])
            except (ValueError, TypeError) as error:
                raise ValueError(f"预测索引的 permutation 不是有效 JSON：{uid}") from error
            if (not isinstance(permutation, list) or any(type(index) is not int for index in permutation)
                    or permutation != order):
                raise ValueError(f"预测索引的 permutation 与目标顺序不一致：{uid}")
    return dict(grouped)
