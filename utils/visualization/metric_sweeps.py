"""从 CORE_DSE 的评估报告读取指标并生成控制变量对比图。"""

import csv
from functools import cache
import json
import math
from pathlib import Path

from utils.evaluation.evaluation_output import read_metric_rows, summarize_metrics
from utils.inference.inference_output import output_directory
from utils.visualization.metric_sweep_plot import render_metric_sweep


DEFAULT_METRICS = {
    "pesq": {"metric": "WB-PESQ", "label": "WB-PESQ", "scale": 1},
    "estoi": {"metric": "ESTOI", "label": "ESTOI (%)", "scale": 100},
    "si_sdr": {"metric": "SI-SDR", "label": "SI-SDR (dB)", "scale": 1},
    "wer": {"metric": "WER (%, Whisper)", "label": "WER (%)", "scale": 1},
    "utmos": {"metric": "UTMOS", "label": "UTMOS", "scale": 1},
    "srmr": {"metric": "SRMR", "label": "SRMR", "scale": 1},
}


def _read_rows(path):
    """读取带表头的项目评估 CSV。"""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _component(name):
    """校验用于结果路径的单级目录名或文件名。"""
    if not isinstance(name, str) or not name.strip() or name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError(f"名称必须为单级路径：{name!r}")
    return name


def _summary_rows(rows, dataset, output_name, metric, **scope):
    """按数据集、分支和评估口径选择总体指标行。"""
    return [row for row in rows if row["metric"] == metric and row["dataset"] == dataset
            and row["output_name"] == output_name and row["target_count"] == row["num_speakers"] == "all"
            and all(row[key] == value for key, value in scope.items())]


def _report_value(rows, sources):
    """读出唯一有效汇总值，并保留报告路径与样本覆盖。"""
    if len(rows) != 1:
        raise ValueError(f"需要唯一指标行，找到 {len(rows)} 行：{', '.join(map(str, sources))}")
    row = rows[0]
    value = math.nan if row["mean"] in (None, "") else float(row["mean"])
    successful = int(row["successful_mixtures"])
    total = int(row["total_mixtures"])
    if not math.isfinite(value) or not 0 < successful <= total:
        raise ValueError(f"没有有效汇总值：{', '.join(map(str, sources))}")
    return value, [str(path) for path in sources], {"successful_mixtures": successful, "total_mixtures": total}


def _matched_rows(folder, output_name, speaker_index):
    """按评估记录中的原说话人索引，定位每条音频的预测配对。"""
    run_path = folder / "run.json"
    output = json.loads(run_path.read_text(encoding="utf-8-sig"))["outputs"][output_name]
    if output["evaluation_status"] != "completed":
        raise ValueError(f"输出 {output_name} 的评估尚未完成：{run_path}")
    branch = folder / output_directory(output_name)
    mapping_path = branch / "target_mapping.csv"
    metric_path = branch / "metrics.csv"
    expected = {}
    for row in output["annotations"]:
        indices = row["target_indices"]
        if speaker_index in indices:
            target = indices.index(speaker_index)
            key = (row["sample_id"], target)
            if key in expected or indices.count(speaker_index) != 1:
                raise ValueError(f"说话人索引重复：{run_path}，样本 {key[0]}")
            expected[key] = Path(row["target_paths"][target])
    if not expected:
        raise ValueError(f"评估记录没有说话人 {speaker_index}：{run_path}")

    pairs = {}
    for row in _read_rows(mapping_path):
        key = (row["sample_id"], int(row["target_index"]))
        if key in expected:
            if key in pairs or Path(row["target_path"]) != expected[key]:
                raise ValueError(f"目标配对重复或与评估记录不符：{mapping_path}，样本 {key[0]}")
            pairs[key] = int(row["prediction_index"])
    if pairs.keys() != expected.keys():
        raise ValueError(f"目标配对清单不完整：{mapping_path}")

    selected = [dict(row, target_index=0) for row in read_metric_rows(metric_path)
                if pairs.get((row["sample_id"], row["target_index"])) == row["prediction_index"]]
    samples = [{"sample_id": sample_id, "target_count": 1} for sample_id, _ in expected]
    return samples, selected, (run_path, mapping_path, metric_path)


def _point_value(series, dataset, metric, read_rows, matched_rows):
    """按曲线配置读取全量、指定说话人或混合音频基线的指标。"""
    folder = Path(series["root"]).expanduser().resolve() / dataset
    kind = series.get("kind", "summary")
    if kind == "mixture":
        reports = folder / "test/metrics"
        reference = _component(series.get("reference_type", "early_reb"))
        reference_path = reports / reference / "summary.csv"
        if reference_path.is_file():
            rows = _summary_rows(read_rows(reference_path), dataset, reference, metric,
                                 speaker_scope=series.get("speaker_scope", "speaker_0"))
            if rows:
                return _report_value(rows, (reference_path,))
        shared_path = reports / "shared/summary.csv"
        if shared_path.is_file():
            rows = _summary_rows(read_rows(shared_path), dataset, "shared", metric,
                                 scope="non_intrusive", speaker_scope="")
            if rows:
                return _report_value(rows, (shared_path,))
        raise ValueError(f"缺少指定参考或无参考指标行，已查找 {reference_path} 和 {shared_path}")

    output_name = _component(series.get("output_name", "model"))
    if kind == "summary":
        path = folder / "summary.csv"
        return _report_value(_summary_rows(read_rows(path), dataset, output_name, metric), (path,))
    if kind == "matched_speaker":
        speaker_index = series.get("speaker_index", 0)
        if type(speaker_index) is not int or speaker_index < 0:
            raise ValueError("speaker_index 必须是从 0 开始的整数")
        samples, rows, sources = matched_rows(folder, output_name, speaker_index)
        summary = summarize_metrics(dataset, samples, [row for row in rows if row["metric"] == metric])
        overall = [row for row in summary if row["target_count"] == row["num_speakers"] == "all"]
        return _report_value(overall, sources)
    raise ValueError(f"未知曲线来源 {kind!r}，可选 summary、matched_speaker、mixture")


def _chart(sweep, metric, series, read_rows, matched_rows):
    """预检并对齐一张图的横轴、曲线、指标单位与来源。"""
    if not sweep["points"]:
        raise ValueError(f"扫参组缺少横轴点：{sweep['name']}")
    x, datasets = map(list, zip(*sweep["points"], strict=True))
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in x):
        raise ValueError(f"横轴必须为有限数值：{sweep['name']}")
    for dataset in datasets:
        _component(dataset)
    name, label = metric["metric"], metric["label"]
    scale = float(metric.get("scale", 1))
    if not math.isfinite(scale):
        raise ValueError(f"指标比例必须为有限数值：{name}")
    values, source_files, coverage = {}, {}, {}
    for line in series:
        key = line["label"]
        values[key], source_files[key], coverage[key] = [], [], []
        for dataset in datasets:
            if dataset in line.get("missing_datasets", ()):
                value, sources, counts = None, None, None
            else:
                try:
                    raw_value, sources, counts = _point_value(line, dataset, name, read_rows, matched_rows)
                    value = raw_value * scale
                    if not math.isfinite(value):
                        raise ValueError("缩放后的指标非有限数值")
                except (OSError, KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"曲线 {key}，测试集 {dataset}，指标 {name}：{error}") from error
            values[key].append(value)
            source_files[key].append(sources)
            coverage[key].append(counts)
    if not any(value is not None for entries in values.values() for value in entries):
        raise ValueError(f"扫参组 {sweep['name']} 的 {name} 没有可绘制点")
    return {"x": x, "test_sets": datasets, "metric": name, "units": label, "values": values,
            "legend_labels": list(values), "source_files": source_files, "coverage": coverage}


def plot_metric_sweeps(options):
    """读取与校验全部请求的指标后出图，返回生成的 PNG 路径。"""
    output_dir = options["output_dir"]
    series, sweeps = options["series"], options["sweeps"]
    if not output_dir or not series or not sweeps:
        raise ValueError("请填写 output_dir、series 和 sweeps")
    labels = [line["label"] for line in series]
    if any(not isinstance(label, str) or not label.strip() for label in labels) or len(set(labels)) != len(labels):
        raise ValueError("曲线显示名称必须非空且唯一")
    metrics = {**DEFAULT_METRICS, **options.get("metrics", {})}
    style = options.get("style", {})
    output_dir = Path(output_dir).expanduser().resolve()
    read_rows, matched_rows = cache(_read_rows), cache(_matched_rows)
    charts = {}
    for sweep in sweeps:
        group = _component(sweep["name"])
        if not sweep["metrics"]:
            raise ValueError(f"扫参组缺少指标：{group}")
        for metric_key in sweep["metrics"]:
            path = output_dir / group / f"{_component(metric_key)}_vs_{group}.png"
            if path in charts:
                raise ValueError(f"图件输出路径重复：{path}")
            if metric_key not in metrics:
                raise ValueError(f"扫参组 {group} 使用未知指标 {metric_key!r}")
            metric = metrics[metric_key]
            metadata = _chart(sweep, metric, series, read_rows, matched_rows)
            charts[path] = (sweep, metric, metadata)

    for path, (sweep, metric, metadata) in charts.items():
        label = metric.get("title", metric["label"])
        title = f"{label} vs. {sweep.get('label', sweep['x_label'])}"
        render_metric_sweep(path, x_label=sweep["x_label"], title=title,
                            conditions=sweep.get("conditions", ""), note=sweep.get("note", ""),
                            series=series, metadata=metadata, style=style)
    return list(charts)
