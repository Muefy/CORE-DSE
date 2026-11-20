"""汇总 Array C Hard 对照的总体指标和目标方位 ±15° 干扰子集。"""

import csv
import sys
from pathlib import Path

import yaml


CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from utils.data.data_contract import parse_integer, parse_speaker_directions
from utils.evaluation.evaluation_output import read_metric_rows, summarize_metrics
from utils.inference.inference_config import read_json
from utils.inference.inference_data import file_sha256
from utils.inference.inference_output import output_directory, write_csv


args = {
    "test_csv": None,  # 同一套 Array C Hard 的 test/test.csv。
    "core_dataset_dir": None,  # 标准 SpatialNet CORE 已完成评估的测试集目录，内含 run.json。
    "sdfm_dataset_dir": None,  # SpatialNet SDFM 已完成评估的测试集目录，内含 run.json。
    "output_csv": None,  # 可选的对照报告路径，None 时仅打印。
}


def read_comparison_cohort(test_csv):
    """从完整的说话人标注定位查询与相距至多 15 度的干扰者。"""
    cohort = {}
    with test_csv.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            sample_id = row["sample_id"].strip()
            if not sample_id or sample_id in cohort:
                raise ValueError(f"测试清单的 sample_id 为空或重复：{sample_id!r}")
            count = parse_integer(row["num_speakers"], "num_speakers", minimum=1)
            directions = parse_speaker_directions(row["speaker_doas_deg"], count)
            index = parse_integer(row["target_index"], "target_index")
            if index >= count:
                raise ValueError(f"目标索引超出说话人数量：{sample_id}")
            azimuth = directions[index][0]
            nearby = any(
                abs((other[0] - azimuth + 180.0) % 360.0 - 180.0) <= 15.0 + 1e-9
                for other_index, other in enumerate(directions) if other_index != index
            )
            cohort[sample_id] = (index, directions[index], count, nearby)
    if not cohort:
        raise ValueError("测试清单没有样本")
    return cohort


def read_completed_metrics(directory, cohort, test_sha256, model_class):
    """核对推理输入、参考身份与逐目标指标属于同一份测试清单。"""
    state = read_json(directory / "run.json")["outputs"]["model"]
    definition, identity = state["prediction_definition"], state["input_identity"]
    config = yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8"))["outputs"]["model"]
    if (state["evaluation_status"] != "completed" or state.get("evaluation_target_type") != "early_reb"
            or definition["task"] != "extraction_3d" or definition["model_class"] != model_class
            or definition["network_config"]["n_channels"] != 4 or identity["csv_sha256"] != test_sha256
            or config["datasets"][0]["target_channel"] != 0):
        raise ValueError(f"评估任务、模型、参考类型或测试清单不符：{directory}")
    annotations = state["annotations"]
    if len(annotations) != len(cohort) or {sample["sample_id"] for sample in annotations} != cohort.keys():
        raise ValueError(f"评估样本与清单不完全一致：{directory}")
    reference_hashes = {}
    for sample in annotations:
        sample_id = sample["sample_id"]
        index, direction, count, _ = cohort[sample_id]
        if (sample["target_indices"] != [index] or sample["speaker_doas_deg"] != [direction]
                or sample["num_speakers"] != count or len(sample["audio_files"]) != 1):
            raise ValueError(f"评估参考与单人监督不一致：{sample_id}")
        reference_hashes[sample_id] = sample["audio_files"][0]["waveform_sha256"]
    metrics = read_metric_rows(directory / output_directory("model") / "metrics.csv")
    if {row["sample_id"] for row in metrics} != cohort.keys() or any(row["prediction_index"] != 0 for row in metrics):
        raise ValueError(f"评估指标未覆盖完整测试清单：{directory}")
    metadata = state["metric_metadata"]
    protocol = {key: metadata[key] for key in ("metrics", "parameters", "implementations", "dependencies")}
    protocol["resource_sha256"] = {key: resource["sha256"] for key, resource in metadata["resources"].items()}
    protocol["speech_metric_sha256"] = {key: model["sha256"] for key, model in metadata["speech_metrics"].items()}
    return (identity["input_sha256"], reference_hashes, protocol), metrics


def main(overrides=None):
    """汇总两模型在完全配对的测试样本及近方位子集上的指标。"""
    options = {**args, **(overrides or {})}
    paths = ("test_csv", "core_dataset_dir", "sdfm_dataset_dir")
    if any(not options[key] for key in paths):
        raise ValueError("请指定测试 CSV 和两个模型已完成评估的测试集目录")
    test_csv, core_path, sdfm_path = (Path(options[key]).expanduser().resolve() for key in paths)
    cohort = read_comparison_cohort(test_csv)
    digest = file_sha256(test_csv)
    core_identity, core_rows = read_completed_metrics(core_path, cohort, digest, "models.dse.SpatialNet_CORE.CORE")
    sdfm_identity, sdfm_rows = read_completed_metrics(sdfm_path, cohort, digest, "models.dse.SpatialNet_SDFM.SpatialNetSDFM")
    if core_identity != sdfm_identity or {row["metric"] for row in core_rows} != {row["metric"] for row in sdfm_rows}:
        raise ValueError("两个模型的混合音频、参考音频或评估指标不一致")
    core_valid = {(row["sample_id"], row["metric"]) for row in core_rows if row["status"] == "ok"}
    sdfm_valid = {(row["sample_id"], row["metric"]) for row in sdfm_rows if row["status"] == "ok"}
    common_valid = core_valid & sdfm_valid

    report = []
    summary_fields = ("metric", "mean", "total_mixtures", "successful_mixtures",
                      "failed_mixtures", "not_applicable_mixtures")
    fields = ("model", "cohort", *summary_fields, "paired_mean", "paired_mixtures")
    for group, identifiers in (
        ("all", set(cohort)),
        ("interferer_within_15deg_azimuth", {key for key, row in cohort.items() if row[3]}),
    ):
        print(f"{group}  {len(identifiers)} 条")
        if not identifiers:
            continue
        samples = [{"sample_id": key, "target_count": 1, "num_speakers": row[2]}
                   for key, row in cohort.items() if key in identifiers]
        for name, result in (("SpatialNet_CORE", core_rows), ("SpatialNet_SDFM", sdfm_rows)):
            rows = [row for row in result if row["sample_id"] in identifiers]
            for summary in summarize_metrics(group, samples, rows):
                if summary["target_count"] == "all" and summary["num_speakers"] == "all":
                    metric = summary["metric"]
                    matched_samples = [sample for sample in samples if (sample["sample_id"], metric) in common_valid]
                    matched_rows = [row for row in rows if row["metric"] == metric
                                    and (row["sample_id"], metric) in common_valid]
                    paired_mean = summarize_metrics(group, matched_samples, matched_rows)[0]["mean"] if matched_rows else None
                    item = {"model": name, "cohort": group, **{key: summary[key] for key in summary_fields},
                            "paired_mean": paired_mean, "paired_mixtures": len(matched_samples)}
                    report.append(item)
                    value = "N/A" if paired_mean is None else f"{paired_mean:.4f}"
                    print(f"  {name}  {metric}  {value}  (配对 {len(matched_samples)}/{len(identifiers)})")
    if options["output_csv"]:
        write_csv(Path(options["output_csv"]).expanduser().resolve(), report, fields)
    return report


if __name__ == "__main__":
    main()
