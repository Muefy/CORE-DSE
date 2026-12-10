"""统一评估指标与文本标题，并保存模型及混合音频报告。"""

import csv
import hashlib
import json
import math
import os
import re
from collections import defaultdict
from numbers import Integral
from pathlib import Path, PurePosixPath

from data.output.audio_paths import REFERENCE_TYPES
from utils.data.data_contract import get_target_count
from utils.inference.inference_output import output_directory, write_csv, write_json


_EDIT_COUNT_FIELDS = ("substitutions", "deletions", "insertions")
WER_COUNT_FIELDS = (*_EDIT_COUNT_FIELDS, "reference_words")
_TEXT_COUNT_FIELDS = (*WER_COUNT_FIELDS, "reference_chars")
_REFERENCE_COUNTS = {"wer": "reference_words", "cer": "reference_chars"}
METRIC_FIELDS = ("sample_id", "target_index", "prediction_index", "metric", "value", "status", "reason",
                 *_TEXT_COUNT_FIELDS)
TRANSCRIPT_FIELDS = (
    "sample_id", "target_index", "prediction_index", "asr_model", "speaker_index", "speaker_id",
    "reference_transcript", "asr_transcript",
)
_TRANSCRIPT_ONLY_FIELDS = TRANSCRIPT_FIELDS[3:]
SUMMARY_FIELDS = ("dataset", "output_name", "target_count", "num_speakers", "metric", "mean", "total_mixtures", "successful_mixtures", "failed_mixtures", "not_applicable_mixtures", "valid_targets", "failed_targets", "not_applicable_targets")
CHINESE_SUMMARY_FIELDS = (*SUMMARY_FIELDS, "total_edits", "reference_chars")
METRIC_ORDER = (
    "PESQ", "ESTOI", "SDR", "SDRi", "SI-SDR", "SI-SDRi", "SpkSim", "WER", "CER", "SAR", "SIR",
    "DNSMOS_OVRL", "DNSMOS_SIG", "DNSMOS_BAK", "DNSMOS_P808_MOS", "UTMOS",
    "NISQA",
    "SRMR",
)
_METRIC_RANKS = {name.casefold(): index for index, name in enumerate(METRIC_ORDER)}
_METRIC_RANKS.update({"wb-pesq": 0, "nb-pesq": 0})
_DECIBEL_METRICS = {"SDR", "SDRi", "SI-SDR", "SI-SDRi", "SAR", "SIR"}
_ASR_LABELS = {"whisper_large": "whisper_large", "whisper": "Whisper", "qwen": "Qwen"}
_NISQA_DETAIL_METRICS = frozenset({
    "NISQA_NOISINESS", "NISQA_DISCONTINUITY", "NISQA_COLORATION", "NISQA_LOUDNESS",
})
_NISQA_DETAIL_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])(?:" + "|".join(sorted(_NISQA_DETAIL_METRICS)) + r")(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_NISQA_MOS_PATTERN = re.compile(r"(?<![A-Za-z0-9_])NISQA_MOS(?![A-Za-z0-9_])", re.IGNORECASE)
_MIXTURE_EXCLUDED_METRIC = re.compile(
    r"(?:SDRi?(?:\s*\(\s*dB\s*\))?|CER(?:\s*\(\s*%(?:\s*,\s*(?:whisper_large|Whisper|Qwen))?\s*\))?)",
    re.IGNORECASE,
)
_MIXTURE_EXCLUDED_LINE = re.compile(
    r"(?<![A-Za-z0-9_-])" + _MIXTURE_EXCLUDED_METRIC.pattern + r"(?=\s*:)", re.IGNORECASE,
)
_EVALUATION_HEADING = re.compile(r"\[(?:" + "|".join((*REFERENCE_TYPES, "unknown"))
                                 + r") \| speaker_(?:0|all)\](?: 与源评估同参考)?")
_OUTPUT_LABEL = re.compile(r"\| output=(\S+) ")
_SPEAKER_DIRECTORY = re.compile(r"speaker_(\d+)")


def _is_nisqa_detail(metric):
    """只识别四项不再报告的 NISQA 细分指标，保留其他未知指标。"""
    return str(metric).strip().upper() in _NISQA_DETAIL_METRICS


def _canonical_metric_row(row):
    """将历史 NISQA_MOS 统一命名为 NISQA，保留原始数值及其余字段。"""
    return {**row, "metric": "NISQA"} if str(row["metric"]).strip().upper() == "NISQA_MOS" else row


def text_metric_name(kind, model):
    """为指定识别器构造以百分数记录的 WER 或 CER 名称。"""
    kind, model = str(kind).casefold(), str(model).casefold()
    if kind not in _REFERENCE_COUNTS or model not in _ASR_LABELS:
        raise ValueError(f"未知文本指标或 ASR 模型：{kind}/{model}")
    return f"{kind.upper()} (%, {_ASR_LABELS[model]})"


def text_metric_identity(metric):
    """解析文本指标的基础种类、模型和数值尺度，保留历史比例口径。"""
    name = str(metric).strip()
    if name.casefold() in _REFERENCE_COUNTS:
        return name.casefold(), None, 1.0
    match = re.fullmatch(r"(WER|CER)\s*\(\s*%\s*,\s*(whisper_large|Whisper|Qwen)\s*\)", name, re.IGNORECASE)
    return None if match is None else (match[1].casefold(), match[2].casefold(), 100.0)


def _metric_sort_key(metric):
    """按公共指标及 Whisper、Qwen 的固定顺序排列文本评估。"""
    name = str(metric).casefold()
    text = text_metric_identity(metric)
    if text is not None:
        return _METRIC_RANKS[text[0]], {None: -1, "whisper_large": 0, "whisper": 1, "qwen": 2}[text[1]], name
    return _METRIC_RANKS.get(name, len(METRIC_ORDER)), 0, name


def ordered_metric_rows(rows):
    """保留样本顺序，并按目标索引及公共指标顺序排列逐目标结果。"""
    samples = defaultdict(list)
    for row in rows:
        if _is_nisqa_detail(row["metric"]):
            continue
        samples[row["sample_id"]].append(_canonical_metric_row(row))
    return [
        row for entries in samples.values()
        for row in sorted(entries, key=lambda row: (int(row["target_index"]), _metric_sort_key(row["metric"])))
    ]


def split_transcript_rows(rows):
    """从成功文本指标提取逐模型转录，WER 与 CER 共用一份文本。"""
    metrics, transcripts = [], []
    seen = {}
    for row in rows:
        identity = text_metric_identity(row["metric"])
        if identity is None:
            metrics.append(row)
            continue
        metrics.append({field: value for field, value in row.items() if field not in _TRANSCRIPT_ONLY_FIELDS})
        if row["status"] != "ok" or not ("reference_transcript" in row or "asr_transcript" in row):
            continue
        if any(not isinstance(row.get(name), str) for name in ("reference_transcript", "asr_transcript")):
            raise ValueError(f"{row['metric']} 原始转录字段不完整：{row['sample_id']}，目标 {row['target_index']}")
        transcript = {field: row.get(field) for field in TRANSCRIPT_FIELDS}
        model = identity[1] or "whisper_large"
        if row.get("asr_model") not in (None, model, "legacy_whisper_large_v3" if model == "whisper_large" else model):
            raise ValueError(f"文本指标的模型标识不一致：{row['metric']}/{row['asr_model']}")
        transcript["asr_model"] = model
        key = row["sample_id"], int(row["target_index"]), model
        if key in seen:
            if seen[key] != transcript:
                raise ValueError(f"同一目标与 ASR 模型的转录不一致：{key}")
            continue
        seen[key] = transcript
        transcripts.append(transcript)
    return metrics, transcripts


def write_transcripts(path, transcripts):
    """核对样本、目标及识别器组合唯一，并兼容旧转录的模型标识。"""
    rows = [{**row, "asr_model": ("whisper_large" if row.get("asr_model") in (None, "", "legacy_whisper_large_v3")
                                else row["asr_model"])} for row in transcripts]
    targets = {(row["sample_id"], int(row["target_index"]), row["asr_model"]) for row in rows}
    if len(targets) != len(rows):
        raise ValueError("逐目标转录包含重复的 sample_id、target_index 和 asr_model")
    write_csv(path, rows, TRANSCRIPT_FIELDS)


def read_metric_rows(path):
    """读取逐目标指标及可选 WER、CER 计数，兼容缺省计数列的旧 CSV。"""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["target_index"] = int(row["target_index"])
        row["prediction_index"] = int(row["prediction_index"])
        row["value"] = None if row["value"] == "" else float(row["value"])
        for field in _TEXT_COUNT_FIELDS:
            raw_count = row.get(field)
            row[field] = None if raw_count in (None, "") else int(raw_count)
    return rows


def _ordered_summary_rows(rows):
    """保留各统计分组的出现顺序，并在组内按指标顺序稳定排列。"""
    groups = defaultdict(list)
    for row in rows:
        if _is_nisqa_detail(row["metric"]):
            continue
        key = tuple(str(row[name]) for name in ("dataset", "output_name", "target_count", "num_speakers"))
        groups[key].append(_canonical_metric_row(row))
    result = []
    for group in groups.values():
        result.extend(sorted(group, key=lambda row: _metric_sort_key(row["metric"])))
    return result


def _format_metric_value(value, precision, scale=1.0):
    """按指定精度显示有效指标，缺失及非有限结果明确标为 N/A。"""
    if value is None or not math.isfinite(float(value)):
        return "N/A"
    return f"{float(value) * scale:.{precision}f}"


def _overall_metric_label(metric):
    """给总体指标补充百分比或分贝单位，未知指标沿用原名称。"""
    if str(metric).upper() in {"PESQ", "WB-PESQ", "NB-PESQ"}:
        return str(metric).upper(), 1.0
    text = text_metric_identity(metric)
    if text is not None and text[1] is not None:
        return text_metric_name(text[0], text[1]), 1.0
    rank = _METRIC_RANKS.get(str(metric).casefold())
    name = str(metric) if rank is None else METRIC_ORDER[rank]
    if name in {"ESTOI", "WER", "CER"}:
        return f"{name}(%)", 100.0
    return (f"{name}(dB)" if name in _DECIBEL_METRICS else name), 1.0


def _text_error_counts(row, reference_field):
    """校验编辑次数与对应参考长度，返回语料级汇总的分子和分母。"""
    counts = [row.get(field) for field in (*_EDIT_COUNT_FIELDS, reference_field)]
    if any(isinstance(value, bool) or not isinstance(value, Integral) or value < 0 for value in counts) or counts[-1] == 0:
        raise ValueError(
            f"有效 {row['metric']} 缺少合法编辑次数或正参考计数：{row['sample_id']}，目标 {row['target_index']}"
        )
    return sum(counts[:-1]), counts[-1]


def _summarize_group(dataset_name, samples, rows, target_count="all", num_speakers="all"):
    """中文 CER 纳入每个成功目标，其余指标沿用完整混合汇总。"""
    by_metric = defaultdict(lambda: defaultdict(list))
    counts = {sample["sample_id"]: get_target_count(sample) for sample in samples}
    if len(counts) != len(samples):
        raise ValueError("指标汇总样本包含重复 sample_id")
    chinese = {sample["sample_id"] for sample in samples if sample.get("language") == "zh"}
    for row in rows:
        if row["sample_id"] not in counts:
            raise ValueError(f"指标引用未知 sample_id：{row['sample_id']}")
        by_metric[row["metric"]][row["sample_id"]].append(row)
    summary = []
    for metric, mixtures in sorted(by_metric.items()):
        numerator, denominator = 0, 0
        successful, failed, inapplicable = 0, 0, 0
        text = text_metric_identity(metric)
        reference_field = None if text is None else _REFERENCE_COUNTS[text[0]]
        scale = 1.0 if text is None else text[2]
        chinese_cer = reference_field == "reference_chars" and bool(chinese)
        target_counts = {"ok": 0, "failed": 0, "not_applicable": 0}
        for sample_id, count in counts.items():
            entries = mixtures.get(sample_id, [])
            if len(entries) != count or sorted(row["target_index"] for row in entries) != list(range(count)):
                raise ValueError(f"metric={metric} 的逐目标记录不完整：{sample_id}")
            for row in entries:
                if row["status"] not in target_counts:
                    raise ValueError(f"未知指标状态：{row['status']}")
                target_counts[row["status"]] += 1
            valid_entries = [row for row in entries if row["status"] == "ok"]
            if not all(math.isfinite(float(row["value"])) for row in valid_entries):
                raise ValueError("ok 指标必须为有限数值")
            if any(row["status"] == "failed" for row in entries):
                failed += 1
            elif len(valid_entries) != count:
                inapplicable += 1
            else:
                successful += 1
            complete = len(valid_entries) == count
            if reference_field is not None and (complete or chinese_cer and sample_id in chinese):
                for row in valid_entries:
                    errors, reference_length = _text_error_counts(row, reference_field)
                    numerator += errors
                    denominator += reference_length
            elif reference_field is None and complete:
                numerator += sum(float(row["value"]) for row in entries) / count
                denominator += 1
        summary.append({"dataset": dataset_name, "target_count": target_count, "num_speakers": num_speakers, "metric": metric, "mean": scale * numerator / denominator if denominator else None,
                        "total_mixtures": len(samples), "successful_mixtures": successful, "failed_mixtures": failed,
                        "not_applicable_mixtures": inapplicable, "valid_targets": target_counts["ok"],
                        "failed_targets": target_counts["failed"], "not_applicable_targets": target_counts["not_applicable"],
                        **({"total_edits": numerator, "reference_chars": denominator} if chinese_cer else {})})
    return summary


def summarize_metrics(dataset_name, samples, rows):
    """分别按全部混合、监督目标数量和实际场景人数汇总指标。"""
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


def _target_parts(path):
    """从保存的参考路径提取目录名，兼容两种路径分隔符。"""
    return PurePosixPath(str(path).replace("\\", "/")).parts[:-1]


def evaluation_heading(state, mapping_path):
    """用实际参考类型和原始说话人索引生成一行评估标题。"""
    mapping_path = Path(mapping_path)
    rows = []
    if mapping_path.is_file():
        with mapping_path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    target_paths = [_target_parts(row.get("target_path", "")) for row in rows]
    annotations = state.get("annotations") or state.get("evaluation_samples") or ()
    reference = state.get("evaluation_target_type") or state.get("reference_type")
    if reference not in REFERENCE_TYPES:
        paths = target_paths or [_target_parts(path) for item in annotations for path in item.get("target_paths", ())]
        kinds = {next((kind for parent, kind in zip(parts, parts[1:])
                       if parent in {"reference", "targets"} and kind in REFERENCE_TYPES), None) for parts in paths}
        reference = next(iter(kinds)) if len(kinds) == 1 and None not in kinds else "unknown"

    original_indices = {item["sample_id"]: item["target_indices"] for item in annotations if "target_indices" in item}
    task = state.get("prediction_definition", {}).get("task")
    fixed_task = task in {"extraction_2d", "extraction_3d", "doa_separation", "enhancement"}
    first_speaker_only = bool(rows)
    for row, parts in zip(rows, target_paths):
        fixed = row.get("matching") == "fixed" or (not row.get("matching") and fixed_task)
        if not (fixed and parts and row.get("target_count") == "1"):
            first_speaker_only = False
            break
        indices = original_indices.get(row.get("sample_id"))
        if indices is None:
            indices = [int(match[1]) for part in parts if (match := _SPEAKER_DIRECTORY.fullmatch(part))]
        if list(indices) != [0]:
            first_speaker_only = False
            break
    if not rows and fixed_task and annotations:
        first_speaker_only = all(item.get("target_indices") == [0] and item.get("target_paths") for item in annotations)
    scope = "speaker_0" if first_speaker_only else "speaker_all"
    return f"[{reference} | {scope}]"


def model_evaluation_headings(directory, output_states):
    """读取已完成模型分支的标题，兼容原有输出目录命名。"""
    directory = Path(directory)
    headings = {}
    for name, state in output_states.items():
        if state.get("evaluation_status") == "completed":
            mapping = directory / output_directory(name) / "target_mapping.csv"
            if not mapping.is_file():
                mapping = directory / name / "target_mapping.csv"
            headings[name] = evaluation_heading(state, mapping)
    return headings


def with_evaluation_headings(content, headings, *, overall=False):
    """插入或替换评估标题，保留文本指标行及其换行方式。"""
    if not headings:
        return content
    bom = "\ufeff" if content.startswith("\ufeff") else ""
    content = content.removeprefix(bom) if bom else content
    default = headings.get("model", next(iter(headings.values())))
    heading = None
    updated = []
    for line in content.splitlines(keepends=True):
        text = line.rstrip("\r\n")
        if _EVALUATION_HEADING.fullmatch(text):
            continue
        if text.strip():
            match = None if overall else _OUTPUT_LABEL.search(text)
            expected = headings.get(match[1], default) if match else default
            if expected != heading:
                updated.append(expected + ("\r\n" if line.endswith("\r\n") else "\n"))
                heading = expected
        updated.append(line)
    return bom + "".join(updated)


def write_summary(run_dir, rows, *, headings=None):
    """保存原精度 CSV、四位完整摘要和两位模型总体指标。"""
    directory = Path(run_dir)
    rows = _ordered_summary_rows(rows)
    fields = CHINESE_SUMMARY_FIELDS if any("reference_chars" in row for row in rows) else SUMMARY_FIELDS
    write_csv(directory / "summary.csv", rows, fields)
    lines, overall = [], []
    for row in rows:
        value = _format_metric_value(row["mean"], 4)
        lines.append(f"{row['dataset']} | output={row['output_name']} targets={row['target_count']} speakers={row['num_speakers']} | {row['metric']}: {value}")
        if row["output_name"] == "model" and str(row["target_count"]) == "all" and str(row["num_speakers"]) == "all":
            label, scale = _overall_metric_label(row["metric"])
            overall.append(f"{label}: {_format_metric_value(row['mean'], 2, scale)}")
    for filename, content in (("summary.txt", lines), ("overall.txt", overall)):
        text = "\n".join(content) + ("\n" if content else "")
        (directory / filename).write_text(with_evaluation_headings(text, headings, overall=filename == "overall.txt"),
                                          encoding="utf-8")


def rebuild_summary(dataset_dir, dataset_name, output_states):
    """按所有保留分支的当前已完成评估重建摘要，不把输出变体当作目标 S。"""
    directory, summaries = Path(dataset_dir), []
    for name, state in output_states.items():
        if state.get("evaluation_status") != "completed":
            continue
        samples = state.get("evaluation_samples", [])
        path = directory / output_directory(name) / "metrics.csv"
        if not path.is_file() or not samples:
            raise ValueError(f"已完成分支 {name} 缺少指标或样本声明")
        rows = read_metric_rows(path)
        summaries.extend({"output_name": name, **row} for row in summarize_metrics(dataset_name, samples, rows))
    write_summary(directory, summaries, headings=model_evaluation_headings(directory, output_states))


def write_mixture_reports(directory, dataset_name, samples, paired, scene, speaker, transcripts):
    """保持原目录，按参考类型及 speaker_all/speaker_0 生成完整混合报告。"""
    directory = Path(directory)
    shared = directory / "metrics" / "shared"
    shared.mkdir(parents=True, exist_ok=True)
    scene, speaker = ordered_metric_rows(scene), ordered_metric_rows(speaker)
    write_csv(shared / "scene_metrics.csv", scene, METRIC_FIELDS)
    write_csv(shared / "speaker_metrics.csv", speaker, METRIC_FIELDS)
    write_transcripts(shared / "transcripts.csv", transcripts)
    base_fields = CHINESE_SUMMARY_FIELDS if any(sample.get("language") == "zh" for sample in samples) else SUMMARY_FIELDS
    fields = (*base_fields, "scope", "speaker_scope")
    sections, shared_rows = [], []

    def summary(entries, source, output, scope, speaker_scope):
        """维持原混合平均与文本微平均规则，补充报告分组标签。"""
        return _ordered_summary_rows([
            {"output_name": output, "scope": scope, "speaker_scope": speaker_scope, **row}
            for row in summarize_metrics(dataset_name, source, entries)
        ]) if entries else []

    speaker_summaries = {}
    for speaker_scope in ("speaker_all", "speaker_0"):
        source = samples if speaker_scope == "speaker_all" else [dict(sample, target_count=1) for sample in samples]
        selected = speaker if speaker_scope == "speaker_all" else [row for row in speaker if int(row["target_index"]) == 0]
        speaker_summaries[speaker_scope] = summary(selected, source, "shared", "speaker_reference", speaker_scope)
        shared_rows.extend(speaker_summaries[speaker_scope])
    for kind, entries in paired.items():
        folder = directory / "metrics" / kind
        folder.mkdir(parents=True, exist_ok=True)
        entries = ordered_metric_rows(entries)
        write_csv(folder / "metrics.csv", entries, METRIC_FIELDS)
        rows = []
        for speaker_scope in ("speaker_all", "speaker_0"):
            source = samples if speaker_scope == "speaker_all" else [dict(sample, target_count=1) for sample in samples]
            selected = entries if speaker_scope == "speaker_all" else [row for row in entries if int(row["target_index"]) == 0]
            combined = [*summary(selected, source, kind, "waveform_reference", speaker_scope),
                        *[dict(row, output_name=kind) for row in speaker_summaries[speaker_scope]]]
            combined = _ordered_summary_rows(combined)
            rows.extend(combined)
            sections.append((f"{kind} | {speaker_scope}", combined))
        write_csv(folder / "summary.csv", rows, fields)
    scene_samples = [dict(sample, target_count=1) for sample in samples]
    scene_summary = summary(scene, scene_samples, "shared", "non_intrusive", "")
    shared_rows.extend(scene_summary)
    write_csv(shared / "summary.csv", shared_rows, fields)
    sections.append(("non_intrusive", scene_summary))
    detail, overall = [], []
    for heading, rows in sections:
        detail.append(f"[{heading}]")
        overall.append(f"[{heading}]")
        for row in rows:
            detail.append(f"targets={row['target_count']} speakers={row['num_speakers']} | "
                          f"{row['metric']}: {_format_metric_value(row['mean'], 4)}")
            if str(row["target_count"]) == str(row["num_speakers"]) == "all":
                label, scale = _overall_metric_label(row["metric"])
                overall.append(f"{label}: {_format_metric_value(row['mean'], 2, scale)}")
        detail.append("")
        overall.append("")
    (directory / "summary.txt").write_text("\n".join(detail).rstrip() + "\n", encoding="utf-8")
    (directory / "overall.txt").write_text("\n".join(overall).rstrip() + "\n", encoding="utf-8")


def normalize_nisqa_reports(dataset_dir, *, mixture=False):
    """统一 NISQA 名称，按需移除混合报告的 SDR、SDRi、CER，并同步报告校验值。"""
    if type(mixture) is not bool:
        raise ValueError("mixture 必须为布尔值")
    directory = Path(dataset_dir).expanduser().absolute()
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"NISQA 报告目录必须是实际存在的目录：{directory}")
    directory = directory.resolve()
    csv_names = {"metrics.csv", "scene_metrics.csv", "speaker_metrics.csv", "summary.csv"}
    text_names = {"summary.txt", "overall.txt"}
    changed = []
    for path in sorted(directory.rglob("*")):
        if path.name not in csv_names | text_names or not path.is_file():
            continue
        if path.is_symlink() or not path.resolve().is_relative_to(directory):
            raise ValueError(f"报告文件不能越过指定目录或使用符号链接：{path}")
        if path.name in csv_names:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                fields = reader.fieldnames or []
                if "metric" not in fields:
                    continue
                if len(fields) != len(set(fields)):
                    raise ValueError(f"报告 CSV 包含重复表头：{path}")
                rows = list(reader)
            kept = [_canonical_metric_row(row) for row in rows
                    if not _is_nisqa_detail(row["metric"])
                    and not (mixture and _MIXTURE_EXCLUDED_METRIC.fullmatch(str(row["metric"]).strip()))]
            if kept == rows:
                continue
            write_csv(path, kept, fields)
        else:
            original = path.read_bytes()
            kept = []
            for line in original.splitlines(keepends=True):
                text = line.decode("utf-8")
                if (_NISQA_DETAIL_PATTERN.search(text)
                        or mixture and _MIXTURE_EXCLUDED_LINE.search(text)):
                    continue
                kept.append(_NISQA_MOS_PATTERN.sub("NISQA", text).encode("utf-8"))
            kept = b"".join(kept)
            if kept == original:
                continue
            temporary = path.with_name(path.name + ".tmp")
            temporary.write_bytes(kept)
            os.replace(temporary, path)
        changed.append(path.relative_to(directory).as_posix())

    state_path = directory / "metrics" / "run.json"
    if changed and state_path.is_file():
        if state_path.is_symlink() or not state_path.resolve().is_relative_to(directory):
            raise ValueError("mixture 报告状态不能越过指定目录或使用符号链接")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        reports = state.get("reports")
        updated = False
        if isinstance(reports, dict):
            for name in changed:
                if name in reports:
                    reports[name] = hashlib.sha256((directory / name).read_bytes()).hexdigest()
                    updated = True
        if updated:
            write_json(state_path, state)
            changed.append(state_path.relative_to(directory).as_posix())
    return {"status": "completed", "directory": str(directory), "changed_files": changed}
