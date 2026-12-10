"""按当前指标策略离线整理既有评估报告，不读取音频、不运行评分模型。"""

import copy
import csv
import hashlib
import io
import json
import os
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path

from utils.data.data_contract import parse_json_list
from utils.evaluation.evaluation_output import (
    METRIC_FIELDS, TRANSCRIPT_FIELDS, evaluation_heading, model_evaluation_headings,
    ordered_metric_rows, read_metric_rows, summarize_metrics, text_metric_identity, text_metric_name,
    with_evaluation_headings, write_mixture_reports, write_summary,
)


_VERSION = 1
_PRUNED = {"audio", "mixture", "reference", "enrollment", "codes", "source", "checkpoints",
           ".cache", ".git", "__pycache__", "train", "valid", "validation"}
_LABELS = {
    "pesq": ("perceptual", "pesq"), "wb-pesq": ("perceptual", "pesq"),
    "nb-pesq": ("perceptual", "pesq"), "estoi": ("perceptual", "estoi"),
    "sdr": ("signal", "sdr"), "sdri": ("signal", "sdri"),
    "si-sdr": ("signal", "si_sdr"), "si-sdri": ("signal", "si_sdri"),
    "spksim": ("speaker", "spksim"), "sir": ("separation", "sir"),
    "sar": ("separation", "sar"), "utmos": ("non_intrusive", "utmos"),
    "nisqa": ("non_intrusive", "nisqa"), "nisqa_mos": ("non_intrusive", "nisqa"),
    "srmr": ("non_intrusive", "srmr"),
}
for _name in ("OVRL", "SIG", "BAK", "P808_MOS"):
    _LABELS["dnsmos_" + _name.casefold()] = ("non_intrusive", "dnsmos")


def _read(path):
    """读取已发布的 JSON 状态。"""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha(value):
    """计算报告字节内容的摘要。"""
    return hashlib.sha256(value).hexdigest()


def _json_bytes(value):
    """生成与公共 JSON 发布方式一致的严格 UTF-8 字节。"""
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")


def _csv_rows(path):
    """读取文本字段，保留转录及路径的原始内容。"""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _csv_bytes(rows, fields):
    """按公共表头编码 CSV，不改变转录文本。"""
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
    writer.writeheader()
    writer.writerows(rows)
    return b"\xef\xbb\xbf" + stream.getvalue().encode("utf-8")


def _policy_hash(metrics):
    """只对报告策略建立身份，不混入评分模型或运行设备。"""
    payload = {"version": _VERSION, "metrics": metrics, "text_scale": "percent",
               "legacy_asr": "whisper_large", "speaker_scopes": ["speaker_all", "speaker_0"]}
    return _sha(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode())


def _known_model(value):
    """从明确模型名称识别旧 Large、Turbo 或 Qwen，不根据文件名猜测。"""
    value = str(value).strip().casefold()
    if value in {"openai/whisper-large-v3", "whisper-large-v3", "legacy_whisper_large_v3", "whisper_large"}:
        return "whisper_large"
    if value in {"openai/whisper-large-v3-turbo", "whisper-large-v3-turbo", "whisper"}:
        return "whisper"
    if value in {"qwen/qwen3-asr-0.6b", "qwen3-asr-0.6b", "qwen"}:
        return "qwen"
    return None


def _metadata_models(value):
    """递归查找评估元数据中明确记载的 ASR 模型。"""
    models = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"model", "asr_model"} and isinstance(item, str):
                model = _known_model(item)
                if model:
                    models.add(model)
            if isinstance(item, (dict, list, tuple)):
                models.update(_metadata_models(item))
    elif isinstance(value, (list, tuple)):
        for item in value:
            models.update(_metadata_models(item))
    return models


def _legacy_model(state):
    """只使用明确且唯一的评估模型来源解释裸 WER/CER。"""
    primary = state.get("metric_metadata", {}).get("speech_metrics", {}).get("asr", {})
    models = _metadata_models(primary)
    if not models:
        models = _metadata_models(state.get("metric_metadata", {}))
    if not models:
        models = _metadata_models(state.get("supplemental_evaluation", {}).get("metric_metadata", {}))
    if len(models) == 1:
        return next(iter(models))
    return None


def _metric_kind(metric):
    """将报告名称映射回 YAML 指标开关。"""
    text = text_metric_identity(metric)
    return ("text", text[0]) if text is not None else _LABELS.get(str(metric).casefold())


def _convert_rows(rows, metrics, state):
    """过滤关闭指标并依据编辑次数统一旧 ASR 百分数，其他分数保持原值。"""
    result, removed, models = [], Counter(), set()
    legacy = _legacy_model(state)
    for source in rows:
        row = dict(source)
        kind = _metric_kind(row["metric"])
        if kind is None or not metrics.get(kind[0], {}).get(kind[1], False):
            removed[row["metric"]] += 1
            continue
        text = text_metric_identity(row["metric"])
        if text is not None:
            name, model, scale = text
            model = model or legacy
            if model is None:
                raise ValueError(f"裸 {row['metric']} 缺少唯一 ASR 来源，不能推断模型")
            row["metric"] = text_metric_name(name, model)
            models.add(model)
            if scale == 1.0 and row["status"] == "ok":
                denominator = row.get("reference_words" if name == "wer" else "reference_chars")
                counts = [row.get(key) for key in ("substitutions", "deletions", "insertions")]
                if not isinstance(denominator, int) or denominator < 1 or any(not isinstance(value, int) or value < 0 for value in counts):
                    raise ValueError(f"旧 {name.upper()} 缺少合法编辑次数：{row['sample_id']}")
                row["value"] = 100.0 * sum(counts) / denominator
        elif row["metric"].casefold() == "nisqa_mos":
            row["metric"] = "NISQA"
        result.append({field: row.get(field) for field in METRIC_FIELDS})
    return ordered_metric_rows(result), dict(removed), models


def _convert_transcripts(path, rows, state):
    """规范转录模型标识，保留文本并只关联仍有成功文本指标的目标。"""
    if not path.is_file():
        return None
    valid = {(row["sample_id"], row["target_index"], text_metric_identity(row["metric"])[1])
             for row in rows if row["status"] == "ok" and text_metric_identity(row["metric"]) is not None}
    if not valid:
        return []
    legacy = _legacy_model(state)
    transcripts, seen = [], set()
    for raw in _csv_rows(path):
        row = {field: raw.get(field) for field in TRANSCRIPT_FIELDS}
        model = _known_model(row.get("asr_model")) if row.get("asr_model") else legacy
        if model is None:
            candidates = {key[2] for key in valid if key[:2] == (row["sample_id"], int(row["target_index"]))}
            if len(candidates) == 1:
                model = next(iter(candidates))
        if model is None:
            raise ValueError(f"转录缺少唯一模型来源：{path}/{row['sample_id']}")
        key = row["sample_id"], int(row["target_index"]), model
        if key not in valid:
            continue
        if key in seen:
            raise ValueError(f"转录模型键重复：{key}")
        seen.add(key)
        row["asr_model"] = model
        transcripts.append(row)
    return transcripts


def _samples(state, rows, directory=None):
    """从已有样本声明恢复汇总，不加载音频。"""
    identities = state.get("evaluation_samples")
    if not identities and directory is not None:
        model_root = Path(directory).parent.parent
        location = model_root / "run.json"
        if location.is_file():
            source = _read(location).get("identity", {}).get("source_dir")
            if source and (Path(source) / "run.json").is_file():
                identities = _read(Path(source) / "run.json").get("outputs", {}).get("model", {}).get("evaluation_samples")
    order, targets = [], {}
    for row in rows:
        key = row["sample_id"]
        if key not in targets:
            order.append(key)
            targets[key] = set()
        targets[key].add(int(row["target_index"]))
    prior = {item["sample_id"]: item for item in identities or ()}
    result = []
    for key in order:
        count = len(targets[key])
        if targets[key] != set(range(count)):
            raise ValueError(f"样本目标索引不完整：{key}")
        sample = prior.get(key, {})
        result.append({"sample_id": key, "target_count": count,
                       "num_speakers": sample.get("num_speakers", count),
                       **({"language": sample["language"]} if "language" in sample else {})})
    return result


def _expected_missing(metrics, rows, groups=None):
    """报告当前已启用却没有历史记录的指标，不触发补算。"""
    seen = {_metric_kind(row["metric"]) for row in rows}
    return [f"{group}.{name}" for group, flags in metrics.items() for name, enabled in flags.items()
            if enabled and (groups is None or group in groups) and (group, name) not in seen]


def _copy_reports(stage):
    """收集暂存报告字节，忽略暂存目录本身。"""
    return {path.relative_to(stage).as_posix(): path.read_bytes() for path in stage.rglob("*") if path.is_file()}


def _model_plan(directory, info, metrics):
    """整理普通模型及探针报告，完整样本信息来自历史运行记录。"""
    payload, changes, all_rows = {}, {}, []
    for output, state in info["outputs"].items():
        if state.get("evaluation_status") != "completed":
            continue
        relative = f"{output}_output/metrics.csv"
        path = directory / relative
        if not path.is_file():
            relative = f"{output}/metrics.csv"
            path = directory / relative
        if not path.is_file():
            raise ValueError(f"已完成输出缺少指标：{path}")
        rows, removed, _ = _convert_rows(read_metric_rows(path), metrics, state)
        all_rows.extend(rows)
        payload[relative] = _csv_bytes(rows, METRIC_FIELDS)
        transcripts = _convert_transcripts(path.with_name("transcripts.csv"), rows, state)
        if transcripts is not None:
            target = str(Path(relative).with_name("transcripts.csv"))
            payload[target] = _csv_bytes(transcripts, TRANSCRIPT_FIELDS)
            supplemental = state.get("supplemental_evaluation", {}).get("transcripts")
            if isinstance(supplemental, dict):
                supplemental.update(rows=len(transcripts), sha256=_sha(payload[target]))
        state["reported_metrics"] = sorted({row["metric"] for row in rows})
        state["report_policy_metrics"] = copy.deepcopy(metrics)
        changes[output] = {"removed": removed, "missing": _expected_missing(metrics, rows), "rows": len(rows)}
    summaries = []
    for output, state in info["outputs"].items():
        if output not in changes:
            continue
        relative = f"{output}_output/metrics.csv"
        if relative not in payload:
            relative = f"{output}/metrics.csv"
        with tempfile.TemporaryDirectory(prefix="core_report_rows_") as temporary:
            path = Path(temporary) / "metrics.csv"
            path.write_bytes(payload[relative])
            rows = read_metric_rows(path)
        source = _samples(state, rows)
        summaries.extend({"output_name": output, **row} for row in summarize_metrics(info["dataset"], source, rows))
    with tempfile.TemporaryDirectory(prefix="core_report_summary_") as temporary:
        stage = Path(temporary)
        write_summary(stage, summaries, headings=model_evaluation_headings(directory, info["outputs"]))
        payload.update(_copy_reports(stage))
    return payload, changes


def _mixture_plan(directory, info, metrics):
    """根据原逐目标指标建立两套说话人统计，目录结构保持原样。"""
    paired, all_rows, changes = {}, [], {}
    for folder in sorted((directory / "metrics").iterdir()):
        path = folder / "metrics.csv"
        if folder.name == "shared" or not path.is_file():
            continue
        rows, removed, _ = _convert_rows(read_metric_rows(path), metrics, info)
        paired[folder.name] = rows
        all_rows.extend(rows)
        changes[folder.name] = {"removed": removed,
                                "missing": _expected_missing(metrics, rows, {"signal", "perceptual", "separation"}),
                                "rows": len(rows)}
    shared = directory / "metrics/shared"
    scene, removed_scene, _ = _convert_rows(read_metric_rows(shared / "scene_metrics.csv"), metrics, info)
    speaker, removed_speaker, _ = _convert_rows(read_metric_rows(shared / "speaker_metrics.csv"), metrics, info)
    transcripts = _convert_transcripts(shared / "transcripts.csv", speaker, info) or []
    all_rows.extend(scene)
    all_rows.extend(speaker)
    skipped = set(info.get("skipped_no_reference", []))
    samples = [{"sample_id": row["sample_id"],
                "target_count": len(parse_json_list(row["target_paths"], "target_paths")),
                "num_speakers": int(row["num_speakers"]), "language": info.get("language", "en")}
               for row in _csv_rows(directory / "test.csv") if row["sample_id"] not in skipped]
    with tempfile.TemporaryDirectory(prefix="core_mixture_reports_") as temporary:
        stage = Path(temporary)
        write_mixture_reports(stage, info.get("dataset", directory.parent.name), samples, paired, scene, speaker, transcripts)
        payload = _copy_reports(stage)
    info["reports"] = {name: _sha(content) for name, content in payload.items()}
    info["reported_metrics"] = sorted({row["metric"] for row in all_rows})
    info["report_policy_metrics"] = copy.deepcopy(metrics)
    changes["shared"] = {"removed": {**removed_scene, **removed_speaker},
                           "missing": _expected_missing(metrics, all_rows),
                           "scene_rows": len(scene), "speaker_rows": len(speaker)}
    return payload, changes


def _postfilter_plan(directory, info, metrics):
    """整理后处理参考报告，保留原计算指纹并刷新报告计数。"""
    rows, removed, _ = _convert_rows(read_metric_rows(directory / "metrics.csv"), metrics, info)
    samples = _samples(info, rows, directory)
    transcripts = _convert_transcripts(directory / "transcripts.csv", rows, info)
    payload = {"metrics.csv": _csv_bytes(rows, METRIC_FIELDS)}
    if transcripts is not None:
        payload["transcripts.csv"] = _csv_bytes(transcripts, TRANSCRIPT_FIELDS)
    with tempfile.TemporaryDirectory(prefix="core_postfilter_reports_") as temporary:
        stage = Path(temporary)
        original_summary = _csv_rows(directory / "summary.csv") if (directory / "summary.csv").is_file() else []
        name = original_summary[0]["dataset"] if original_summary else info.get("dataset", directory.name)
        heading = evaluation_heading(info, directory / "target_mapping.csv")
        write_summary(stage, [{"output_name": "model", **row} for row in summarize_metrics(name, samples, rows)],
                      headings={"model": heading})
        payload.update(_copy_reports(stage))
    reports = dict(info.get("report_sha256", {}))
    for name, content in payload.items():
        reports[name] = _sha(content)
    info.update(report_sha256=reports, metric_rows=len(rows), transcript_rows=len(transcripts or []),
                metric_status_counts=dict(Counter(row["status"] for row in rows)),
                metric_failed_counts=dict(Counter(row["metric"] for row in rows if row["status"] == "failed")),
                reported_metrics=sorted({row["metric"] for row in rows}))
    info["report_policy_metrics"] = copy.deepcopy(metrics)
    return payload, {"reference": {"removed": removed, "missing": _expected_missing(metrics, rows), "rows": len(rows)}}


def discover_report_roots(roots, exclusions=()):
    """查找报告根目录，跳过音频、权重、冻结源码和显式排除的目录。"""
    if isinstance(roots, (str, Path)):
        roots = [roots]
    excluded = [Path(path).expanduser().resolve() for path in exclusions]
    result = []
    for root in roots:
        root = Path(root).expanduser().resolve()
        for folder, dirs, files in os.walk(root, followlinks=False):
            path = Path(folder)
            if any(path == item or path.is_relative_to(item) for item in excluded):
                dirs[:] = []
                continue
            dirs[:] = [name for name in dirs if name not in _PRUNED and not (path / name).is_symlink()]
            if "run.json" not in files:
                continue
            try:
                info = _read(path / "run.json")
            except (OSError, ValueError):
                continue
            if isinstance(info.get("outputs"), dict) or "report_sha256" in info:
                result.append(path)
            elif path.name == "metrics" and isinstance(info.get("reports"), dict):
                result.append(path.parent)
    return sorted(set(result))


def _publish(directory, payload, original):
    """核对读取时的内容后原子发布；异常时恢复本次已经改写的报告。"""
    for name, before in original.items():
        path = directory / name
        current = path.read_bytes() if path.is_file() else None
        if current != before:
            raise RuntimeError(f"报告整理期间文件被其他程序修改：{path}")
    changed = []
    try:
        for name, content in payload.items():
            if original[name] == content:
                continue
            path = directory / name
            if path.is_symlink() or not path.resolve().is_relative_to(directory):
                raise ValueError(f"报告路径不能越过指定目录：{path}")
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + ".report_migration.tmp")
            temporary.write_bytes(content)
            os.replace(temporary, path)
            changed.append(name)
    except BaseException:
        for name in reversed(changed):
            path = directory / name
            before = original[name]
            if before is None:
                path.unlink()
            else:
                temporary = path.with_name(path.name + ".report_migration.tmp")
                temporary.write_bytes(before)
                os.replace(temporary, path)
        raise
    return changed


def _sync_postfilter_parent(directory, info):
    """同步后处理模型根中的参考状态副本和合并总体报告。"""
    model = directory.parent.parent
    path, overall_path = model / "run.json", model / "overall.txt"
    if not path.is_file():
        return False
    original = {"run.json": path.read_bytes(),
                "overall.txt": overall_path.read_bytes() if overall_path.is_file() else None}
    state = json.loads(original["run.json"])
    if not isinstance(state.get("evaluations"), dict):
        return False
    from utils.inference.postfilter_evaluation import postfilter_overall_text

    payload = {}
    if state["evaluations"].get(directory.name) != info:
        state["evaluations"][directory.name] = info
        payload["run.json"] = _json_bytes(state)
    evaluations = state["evaluations"]
    overall = postfilter_overall_text(model, evaluations, state.get("source_target_type"), evaluations)
    if overall:
        payload["overall.txt"] = overall.encode("utf-8")
    return bool(_publish(model, payload, original))


def refresh_evaluation_headings(directory, *, dry_run=True):
    """只整理已完成模型或后处理参考的标题与校验值，保留现有指标及策略。"""
    directory = Path(directory).expanduser().resolve(strict=True)
    if type(dry_run) is not bool:
        raise ValueError("dry_run 必须为布尔值")
    report = {"directory": str(directory), "status": "unchanged", "changed_files": []}
    if (directory / "metrics/run.json").is_file() or (directory / "test/metrics/run.json").is_file():
        return report

    state_path = directory / "run.json"
    original = {"run.json": state_path.read_bytes()}
    state = json.loads(original["run.json"])
    outputs = state.get("outputs")
    postfilter = "report_sha256" in state
    if isinstance(outputs, dict):
        if any(item.get("status") == "running" for item in outputs.values()):
            return {**report, "status": "deferred"}
        headings = model_evaluation_headings(directory, outputs)
    elif postfilter and state.get("status") == "completed":
        headings = {"model": evaluation_heading(state, directory / "target_mapping.csv")}
    else:
        return {**report, "status": "deferred"}
    if not headings:
        return report

    payload = {}
    for name in ("summary.txt", "overall.txt"):
        path = directory / name
        original[name] = path.read_bytes()
        text = with_evaluation_headings(original[name].decode("utf-8"), headings, overall=name == "overall.txt")
        content = text.encode("utf-8")
        if content != original[name]:
            payload[name] = content
    migration_hashes = state.get("report_migration", {}).get("reports", {})
    report_hashes = state.get("report_sha256", {})
    for name, content in payload.items():
        digest = _sha(content)
        for hashes in (migration_hashes, report_hashes):
            if name in hashes and hashes[name] != digest:
                hashes[name] = digest
                report["metadata_updated"] = True
    if report.get("metadata_updated"):
        payload["run.json"] = _json_bytes(state)
    report["headings"] = headings
    if dry_run:
        return {**report, "status": "dry_run" if payload else "unchanged", "changed_files": list(payload)}
    report["changed_files"] = _publish(directory, payload, original)
    report["synchronized_parent"] = postfilter and _sync_postfilter_parent(directory, state)
    if report["changed_files"] or report["synchronized_parent"]:
        report["status"] = "completed"
    return report


def migrate_reports(directory, metrics, *, dry_run=True):
    """离线整理一个报告根；默认仅预检，返回变化清单和未补算的缺失指标。"""
    directory = Path(directory).expanduser().resolve(strict=True)
    if type(dry_run) is not bool:
        raise ValueError("dry_run 必须为布尔值")
    if (directory / "test/metrics/run.json").is_file():
        directory /= "test"
    mixture = (directory / "metrics/run.json").is_file()
    state_path = directory / ("metrics/run.json" if mixture else "run.json")
    state_bytes = state_path.read_bytes()
    info = json.loads(state_bytes)
    if mixture:
        complete = info.get("status") == "completed"
    elif isinstance(info.get("outputs"), dict):
        complete = all(state.get("status") == "completed" for state in info["outputs"].values())
    else:
        complete = info.get("status") == "completed"
    if not complete:
        return {"status": "deferred", "directory": str(directory), "reason": "运行结果尚未全部完成"}
    policy = _policy_hash(metrics)
    migration = info.get("report_migration", {})
    if migration.get("policy_sha256") == policy and migration.get("reports") and all(
            (directory / name).is_file() and _sha((directory / name).read_bytes()) == digest
            for name, digest in migration["reports"].items()):
        synchronized = not dry_run and "report_sha256" in info and _sync_postfilter_parent(directory, info)
        return {"status": "completed" if synchronized else "unchanged", "directory": str(directory),
                "changes": migration.get("changes", {}), "synchronized_parent": bool(synchronized)}
    original_info = copy.deepcopy(info)
    # 记录读取报告前的版本，发布前拒绝覆盖其他任务的新结果。
    baseline = {}
    names = {"run.json", "metrics.csv", "scene_metrics.csv", "speaker_metrics.csv",
             "summary.csv", "summary.txt", "overall.txt", "transcripts.csv"}
    for folder, dirs, files in os.walk(directory, followlinks=False):
        dirs[:] = [name for name in dirs if name not in _PRUNED]
        for name in files:
            if name in names:
                path = Path(folder) / name
                if path.is_symlink():
                    raise ValueError(f"报告迁移不接受符号链接：{path}")
                baseline[path.relative_to(directory).as_posix()] = path.read_bytes()
    baseline[state_path.relative_to(directory).as_posix()] = state_bytes
    if mixture:
        payload, changes = _mixture_plan(directory, info, metrics)
    elif isinstance(info.get("outputs"), dict):
        payload, changes = _model_plan(directory, info, metrics)
    elif "report_sha256" in info:
        payload, changes = _postfilter_plan(directory, info, metrics)
    else:
        raise ValueError(f"不支持的评估报告格式：{state_path}")
    report = {"status": "dry_run" if dry_run else "completed", "directory": str(directory),
              "changes": changes, "files": sorted(payload)}
    if dry_run:
        return report
    info["report_migration"] = {"version": _VERSION, "policy_sha256": policy,
                                "scoring_contract": 1,
                                "performed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                                "previous_state_sha256": _sha(_json_bytes(original_info)),
                                "reports": {name: _sha(content) for name, content in payload.items()},
                                "changes": changes}
    relative_state = str(state_path.relative_to(directory))
    payload[relative_state] = _json_bytes(info)
    original = {**baseline, **{name: baseline.get(name) for name in payload}}
    report["changed_files"] = _publish(directory, payload, original)
    if "report_sha256" in info:
        _sync_postfilter_parent(directory, info)
    return report
