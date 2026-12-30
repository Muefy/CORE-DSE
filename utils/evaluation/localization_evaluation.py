"""由已有逐帧定位结果生成逐样本、总体和场景分组报告，不依赖目标参考语音。"""

import csv
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from utils.data.data_contract import parse_integer, parse_speaker_directions
from utils.evaluation.localization_metrics import LocalizationMetrics
from utils.inference.inference_data import file_sha256
from utils.inference.inference_output import output_directory, write_csv, write_json
from utils.inference.localization_decoder import build_localization_decoder, to_array_doa


def _scene_conditions(dataset, keys):
    """仅读取所评划分的可用 SimMC 声学条件，实录数据可省略合成记录。"""
    if not dataset.get("scene_metadata"):
        return {}
    split = Path(dataset["csv_path"]).parent.name
    conditions = {}
    split_prefix = f'{{"split": "{split}"'.encode()
    with Path(dataset["scene_metadata"]).open("rb") as stream:
        for line in stream:
            # 生成器把划分写在每行开头，跳过其他划分的大段音频计划。
            if line.startswith(b'{"split": "') and not line.startswith(split_prefix):
                continue
            item = json.loads(line)
            key = item["sample_id"]
            if item["split"] != split or key not in keys:
                continue
            if key in conditions:
                raise ValueError(f"{split} 合成记录中存在重复样本：{key}")
            scene, mixing = item["scene"], item.get("mixing", {})
            conditions[key] = (scene, mixing.get("achieved_snr_db"), mixing.get("achieved_sir_db"))
    return conditions


def _annotations(dataset, indexed, slots):
    """保留用于分组的有符号参考和目标编号，匹配时才折叠俯仰。"""
    annotations = {}
    with Path(dataset["csv_path"]).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["sample_id"].strip()
            if not row.get("speaker_doas_deg"):
                raise ValueError(f"{key} 缺少 speaker_doas_deg，无标注录音请使用 mode: infer")
            count = parse_integer(row["num_speakers"], "num_speakers", 1) if row.get("num_speakers") else None
            directions = parse_speaker_directions(row["speaker_doas_deg"], count)
            if len(directions) > slots:
                raise ValueError(f"{key} 真实人数超过模型槽位数 {slots}")
            target = parse_integer(row["target_index"], "target_index") if row.get("target_index") else None
            if target is not None and target >= len(directions):
                raise ValueError(f"{key} 目标编号超出标注人数")
            annotations[key] = (directions, target)
    if annotations.keys() != indexed.keys():
        raise ValueError("定位标注与推理清单的样本编号不一致")
    return annotations


def _conditions(key, directions, target, scene_info):
    """以折叠角间距衡量方向分离难度，分组时保留目标俯仰角的符号。"""
    angles = np.asarray(directions)
    minimum = None
    if len(angles) > 1:
        az, el = np.deg2rad(angles.T)
        el = np.abs(el)
        vectors = np.stack((np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)))
        cosine = (vectors.T @ vectors)[np.triu_indices(len(angles), k=1)]
        minimum = float(np.rad2deg(np.arccos(cosine.max().clip(-1, 1))))
    scene, snr, sir = scene_info or ({}, None, None)
    if "speaker_doas_deg" in scene:
        original = np.asarray(scene["speaker_doas_deg"])
        if original.shape != angles.shape:
            raise ValueError(f"{key} 合成记录与索引的人数不一致")
        delta = (original - angles + 180) % 360 - 180
        if not np.allclose(delta, 0, atol=.001, rtol=0):
            raise ValueError(f"{key} 合成记录与索引的参考方向不一致")
    distances = scene.get("speaker_distances_m")
    return {
        "num_speakers": len(directions), "min_folded_separation_deg": minimum,
        "target_elevation_deg": directions[target][1] if target is not None else None,
        "target_distance_m": distances[target] if target is not None and distances else None,
        "rt60_requested_s": scene.get("rt60_requested_s"), "snr_db": snr,
        "target_sir_db": sir[target] if target is not None and sir else None,
    }


def _groups(conditions):
    """按场景人数及各自独立的左闭右开区间分组，缺省条件不进入相应统计。"""
    boundaries = {
        "min_folded_separation_deg": [10, 20, 40], "target_elevation_deg": [-30, 0, 30],
        "target_distance_m": [1, 2, 3], "rt60_requested_s": [0.3, 0.6, 0.9],
        "snr_db": [0, 5, 10, 15], "target_sir_db": [-5, 0, 5],
    }
    yield "num_speakers", str(conditions["num_speakers"])
    for field, edges in boundaries.items():
        value = conditions[field]
        if value is not None:
            index = bisect_right(edges, value)
            lo = edges[index - 1] if index else "-inf"
            hi = edges[index] if index < len(edges) else "inf"
            yield field, f"[{lo}, {hi})"


def evaluate_localization(directory, dataset, samples, indexed, config, train, on_sample, *, checkpoint=None):
    """按需从原始预测重解码，否则直接复用已保存的角度与残差，汇总全部声源帧。"""
    folder = directory / output_directory("model")
    options, settings = config["metrics"], config["decoder"]
    slots = train["network_config"]["max_sources"]
    annotations = _annotations(dataset, indexed, slots)
    conditions = _scene_conditions(dataset, indexed)
    metrics, groups, rows = LocalizationMetrics(**options), {}, []
    counts = defaultdict(Counter)
    decoder = None
    for sample in samples:
        key = sample["sample_id"]
        with np.load(folder / indexed[key]["prediction_path"], allow_pickle=False) as data:
            if key != str(data["sample_id"]) or train["network_config"]["head"] != str(data["head"]):
                raise ValueError(f"{key} 的定位文件与样本或输出头不匹配")
            if not np.array_equal(data["elevation_range_deg"], settings["elevation_range_deg"]):
                if "raw_predictions" not in data:
                    raise ValueError(f"{key} 更换角度搜索范围需要推理时开启 output.save_raw_predictions")
                if decoder is None:
                    decoder = build_localization_decoder({**train, "decoder": settings})
                angles, active, _, _ = decoder(torch.from_numpy(data["raw_predictions"])[None])
                located = to_array_doa(angles)
            else:
                located = torch.from_numpy(np.stack((data["azimuth_deg"], data["elevation_deg"]), -1))[None]
                residual = data["matching_residual"]
                active = torch.from_numpy((residual <= settings["presence_mse"]) & (residual < data["empty_residual"]))[None]
        directions, target = annotations[key]
        count = len(directions)
        truth = torch.zeros(1, slots, 2, dtype=torch.float64)
        truth[0, :count] = torch.tensor(directions, dtype=torch.float64)
        truth[..., 1].abs_()
        row = metrics.update(located, active, truth, torch.tensor([count]))
        # NPZ 只保存有效定位帧。按真实人数分组的直方图即人数混淆矩阵的各行。
        histogram = torch.bincount(active.sum(-1).flatten(), minlength=slots + 1)
        distribution = {f"predicted_count_{i}_frames": n for i, n in enumerate(histogram.tolist())}
        counts["all"].update(distribution)
        values = _conditions(key, directions, target, conditions.get(key))
        for field, group in _groups(values):
            counts[field, group].update(distribution, num_samples=1)
            bins = groups.setdefault(field, {})
            if group not in bins:
                bins[group] = LocalizationMetrics(**options)
            bins[group].merge(row)
        rows.append({"sample_id": key, "speaker_doas_deg": json.dumps(directions), "target_index": target,
                     **values, **{k: v for k, v in row.items() if k not in {"totals", "errors_deg"}}, **distribution})
        on_sample()

    overall = {**metrics.compute(), **counts["all"]}
    grouped = {field: {group: {**accumulator.compute(), **counts[field, group]} for group, accumulator in bins.items()}
               for field, bins in groups.items()}
    metadata = {"num_samples": len(rows), "decoder": settings, "metrics": options,
                "csv_sha256": file_sha256(dataset["csv_path"]), "scene_metadata": dataset.get("scene_metadata")}
    if metadata["scene_metadata"]:
        metadata["scene_sha256"] = file_sha256(metadata["scene_metadata"])
    write_csv(folder / "metrics.csv", rows, list(rows[0]))
    write_json(folder / "summary.json", {**metadata, "overall": overall, "groups": grouped})
    head = train["network_config"]["head"]
    model = f"{train['network']} ({head})" if train.get("network") else head
    write_localization_summary(directory, dataset["name"], len(rows), overall, grouped,
                               model=model, checkpoint=checkpoint)
    metadata["report_sha256"] = {
        str(path.relative_to(directory).as_posix()): file_sha256(path)
        for path in (folder / "metrics.csv", folder / "summary.json", directory / "overall.txt", directory / "summary.csv")
    }
    return metadata


def _format_score(value, spec, unit=""):
    """按指定精度和单位展示数值，无预测或无配对时保留缺失状态。"""
    return "N/A" if value is None else f"{value:{spec}}{unit}"


def _localization_report(name, count, model, checkpoint, scores, speakers):
    """分类展示计数、角度误差、联合命中率、人数分组和统计规模。"""
    rule = "=" * 76
    lines = [rule, "3D Sound Source Localization".center(len(rule)), rule, f"{'Dataset':<29}{name}"]
    if model:
        lines.append(f"{'Model':<29}{model}")
    if checkpoint:
        lines.append(f"{'Checkpoint':<29}{Path(checkpoint).name}")
    lines.append(f"{'Samples':<29}{count}")

    def section(title):
        """统一分节标题和分隔线宽度。"""
        lines.extend(["", title, "-" * len(rule)])

    def field(label, key, spec=".3f", unit=""):
        """同列对齐统计值，百分比仅在文本摘要中换算。"""
        lines.append(f"{label:<29}{_format_score(scores[key], spec, unit):>12}")

    section("1. Source Detection & Counting")
    field("Avg. Ground-truth Count", "avg_true_count")
    field("Avg. Predicted Count", "avg_predicted_count")
    field("Count MAE", "count_mae")
    field("Count Accuracy", "count_accuracy", ".2%")
    field("Underestimation Rate", "count_underestimation_rate", ".2%")
    field("Overestimation Rate", "count_overestimation_rate", ".2%")

    section("2. Localization Accuracy")
    field("MAE", "mae_unthresholded_deg", ".2f", "°")
    field("Azimuth MAE", "azimuth_mae_unthresholded_deg", ".2f", "°")
    field("Elevation MAE", "elevation_mae_unthresholded_deg", ".2f", "°")
    field("P95", "p95_deg", ".2f", "°")
    field("Error > 30°", "error_gt_30deg", ".2%")

    section("3. Joint Detection & Localization")
    lines.append(f"{'Tolerance':<14}{'Precision':>12}{'Recall':>12}{'F1':>12}")
    for angle in (5, 10):
        if f"f1_{angle}deg" in scores:
            values = [_format_score(scores[f"{metric}_{angle}deg"], ".2%") for metric in ("precision", "recall", "f1")]
            lines.append(f"{str(angle) + '°':<14}" + "".join(f"{value:>12}" for value in values))

    section("4. Performance by Number of Speakers")
    lines.append(f"{'Spk.':>5}{'Samples':>10}{'Count Acc.':>13}{'Count MAE':>12}{'MAE':>11}{'F1@5°':>11}{'Err>30°':>11}")
    for number, group in sorted(speakers.items(), key=lambda item: int(item[0])):
        lines.append(
            f"{number:>5}{group['num_samples']:>10}{_format_score(group['count_accuracy'], '.2%'):>13}"
            f"{_format_score(group['count_mae'], '.3f'):>12}{_format_score(group['mae_unthresholded_deg'], '.2f', '°'):>11}"
            f"{_format_score(group['f1_5deg'], '.2%'):>11}{_format_score(group['error_gt_30deg'], '.2%'):>11}"
        )

    section("5. Statistics")
    field("Valid Frames", "valid_frames", "d")
    field("Ground-truth Source Frames", "source_frames", "d")
    field("Predicted Source Frames", "predicted_frames", "d")
    field("Matched Pairs", "matched_pairs", "d")
    lines.extend([rule, "每个有效帧以登记人数为真值，未使用逐帧 VAD。俯仰角折叠至上半球。",
                  "角误差统计不限角度的一对一配对，方位角取最短环绕差。各容差独立匹配。"])
    return "\n".join(lines) + "\n"


def write_localization_summary(directory, name, count=0, overall=None, grouped=None, *, model=None, checkpoint=None):
    """CSV 保留所有指标，文本仅展示核心指标，纯推理不沿用旧评估结果。"""
    fields = ("dataset", "group_by", "group", "metric", "value")
    entries = []
    if overall is None:
        write_csv(directory / "summary.csv", [], fields)
        (directory / "overall.txt").write_text(f"{name}  仅定位，未执行评估。\n", encoding="utf-8")
        return
    for field, groups in {"all": {"all": overall}, **grouped}.items():
        for group, scores in groups.items():
            entries.extend({"dataset": name, "group_by": field, "group": group, "metric": metric, "value": value}
                           for metric, value in scores.items())
    write_csv(directory / "summary.csv", entries, fields)
    report = _localization_report(name, count, model, checkpoint, overall, grouped["num_speakers"])
    (directory / "overall.txt").write_text(report, encoding="utf-8")
