"""无损迁移 SimMC 历史推理音频的格式和编号，同步清单及评估引用。"""

import csv
import hashlib
import io
import json
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

from utils.inference.inference_data import json_sha256, waveform_sha256
from utils.inference.inference_output import (
    PREDICTION_FIELDS, PREDICTION_NAMING, write_json, write_pcm16_flac,
)
from utils.runtime.results_maintenance import path_dependencies, runtime_dependencies


DEFAULT_SIM_MC = Path("/data/ssd1/yifei.yang/EXP_Results/SimMC")
_STAGE_NAME = ".flac-migration-stage"
_EXCLUDED = {"audio", "codes", "checkpoints", "DSE_Postfilters", "postfilter_output", _STAGE_NAME}
_WAVE_FORMATS = {".wav": "WAV", ".flac": "FLAC"}
_NUMBERED_OUTPUT = re.compile(r"(.+)_(est|target)_(\d+)")


def _checked_path(path, parent):
    """范围内只接受实体路径，拒绝经符号链接跳到其他目录。"""
    path = Path(path).absolute()
    if not path.is_relative_to(parent) or path.resolve() != path:
        raise ValueError(f"迁移路径越界或包含符号链接：{path}")
    return path


def _digest(content):
    """计算记录字节的 SHA256。"""
    return hashlib.sha256(content).hexdigest()


def _json_bytes(value):
    """保持与运行记录相同的 JSON 发布格式。"""
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")


def _csv_rows(content):
    """保留 CSV 文本值，避免转换路径时改写数值及行顺序。"""
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""))
    fields = reader.fieldnames or []
    rows = list(reader)
    if not fields or len(fields) != len(set(fields)) or any(set(row) != set(fields) for row in rows):
        raise ValueError("CSV 缺少完整且唯一的字段")
    return fields, rows


def _csv_bytes(fields, rows):
    """输出项目原有的 UTF-8 BOM CSV 格式。"""
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def _slot(row):
    """以测试样本和模型输出槽区分预测，保留评估的目标配对。"""
    return row["sample_id"], int(row["prediction_index"])


def _named_audio(path, folder):
    """用已登记的文件名定位历史音频，兼容旧服务器绝对路径。"""
    name = Path(path.replace("\\", "/")).name
    if Path(name).suffix.lower() not in _WAVE_FORMATS or name.startswith("."):
        raise ValueError(f"非法预测音频路径：{path}")
    return _checked_path(folder / name, folder)


def _indexed(rows):
    """建立唯一预测槽索引并检查基本字段。"""
    indexed = {}
    for row in rows:
        key = _slot(row)
        if not key[0] or key in indexed or not 0 <= key[1] < int(row["prediction_count"]):
            raise ValueError(f"重复或非法预测槽位：{key}")
        indexed[key] = row
    return indexed


def _check_slots(indexed, counts):
    """用历史预测数量核对每个样本的全部输出槽。"""
    if any(int(indexed[key]["prediction_count"]) != counts.get(key[0]) for key in indexed):
        raise ValueError("预测槽位与历史说话人数量不符")


def _zero_based_name(path, row, already_zero_based):
    """沿用历史文件记录的说话人顺序，独立于模型原始输出槽位。"""
    match = _NUMBERED_OUTPUT.fullmatch(path.stem)
    if match is not None:
        sample_stem, prefix, number = match.groups()
        if already_zero_based and prefix != "est":
            raise ValueError(f"已声明零基编号的音频格式不符：{path}")
        speaker = int(number) - (0 if already_zero_based else 1)
        if speaker < 0:
            raise ValueError(f"音频编号与记录的命名规则不符：{path}")
        return f"{sample_stem}_est_{speaker:02d}.flac"
    if (not already_zero_based and path.stem.endswith("_enhanced")
            and int(row["prediction_count"]) == 1 and int(row["prediction_index"]) == 0):
        return f"{path.stem.removesuffix('_enhanced')}_est_00.flac"
    raise ValueError(f"不能确定历史预测的说话人编号：{path}")


def _rebase_annotations(state, reference_mapper, csv_hashes):
    """只更新已校验改名的参考路径和输入 CSV 的字节摘要。"""
    annotations = state.get("annotations")
    if reference_mapper is not None and annotations:
        old_hash = json_sha256(annotations)
        for sample in annotations:
            sample["target_paths"] = [reference_mapper(path) for path in sample["target_paths"]]
            for audio in sample.get("audio_files", ()):
                audio["path"] = reference_mapper(audio["path"])
        supplemental = state.get("supplemental_evaluation", {})
        if supplemental.get("annotation_sha256") == old_hash:
            supplemental["annotation_sha256"] = json_sha256(annotations)
    inputs = state.get("input_identity", {})
    hashes = csv_hashes.get(inputs.get("csv_path"))
    if hashes and inputs.get("csv_sha256") == hashes[0]:
        inputs["csv_sha256"] = hashes[1]


def _plan_output(folder, state, mapping_paths, changes, writes, removals, restore=None, *,
                 zero_based=False, inherited_zero_based=False, reference_mapper=None):
    """生成全量输出、映射和运行记录的新字节，准备常规转码或恢复缺失路。"""
    audio_dir, manifest = folder / "audio", folder / "outputs.csv"
    original = manifest.read_bytes()
    fields, old_rows = _csv_rows(original)
    old_digest = _digest(original)
    if (not old_rows or set(fields) != set(PREDICTION_FIELDS)
            or state.get("manifest_sha256") != old_digest or state.get("inference_status") != "completed"):
        raise ValueError(f"推理未完成或原清单不符合运行记录：{manifest}")
    old_slots = _indexed(old_rows)
    old_paths = {_named_audio(row["prediction_path"], audio_dir) for row in old_rows}
    if len(old_paths) != len(old_rows) or old_paths != set(audio_dir.iterdir()) or not all(
            path.is_file() for path in old_paths):
        raise ValueError(f"磁盘音频与清单不符：{audio_dir}")
    mapping_data = {}
    for path in mapping_paths:
        content = path.read_bytes()
        mapping_fields, rows = _csv_rows(content)
        pairs = {_slot(row): _named_audio(row["prediction_path"], audio_dir) for row in rows}
        if len(pairs) != len(rows) or any(key not in pairs or pairs[key].name != _named_audio(
                row["prediction_path"], audio_dir).name for key, row in old_slots.items()):
            raise ValueError(f"历史目标配对与预测槽不符：{path}")
        mapping_data[path] = content, mapping_fields, rows, pairs

    source_paths = {key: _named_audio(row["prediction_path"], audio_dir) for key, row in old_slots.items()}
    indexed = dict(old_slots)
    restored = set()
    restored_sha = None
    if restore is not None:
        restore = Path(restore).expanduser().resolve(strict=True)
        if restore == manifest:
            raise ValueError("恢复预测必须来自独立暂存清单")
        content = restore.read_bytes()
        restore_fields, restore_rows = _csv_rows(content)
        if set(restore_fields) != set(PREDICTION_FIELDS):
            raise ValueError(f"恢复清单表头不符合规范：{restore}")
        counts = state["prediction_counts"]
        available = _indexed(restore_rows)
        expected = {(sample_id, index) for sample_id, count in counts.items() for index in range(count)}
        if set(old_slots) | set(available) != expected:
            raise ValueError("恢复后预测没有覆盖原全量预测槽位")
        _check_slots(old_slots, counts)
        _check_slots(available, counts)
        restored = expected - old_slots.keys()
        if not restored:
            raise ValueError("此结果的预测音频已完整，无需恢复")
        samples = {sample["sample_id"]: sample for sample in state["input_identity"]["samples"]}
        for key in restored:
            row = available[key]
            sample = samples[key[0]]
            if any(int(row[name]) != sample[name] for name in ("sample_rate", "num_samples")):
                raise ValueError(f"恢复音频的采样率或长度与历史输入不同：{key}")
            staged_path = Path(row["prediction_path"])
            staged_path = staged_path if staged_path.is_absolute() else restore.parent / staged_path
            stage_audio = restore.parent / "audio"
            source_paths[key] = _checked_path(staged_path, stage_audio)
            indexed[key] = row
        if not mapping_data:
            raise ValueError("恢复音频需要历史目标配对记录")
        # 维持历史评估样本及预测槽顺序。
        indexed = {(sample_id, index): indexed[sample_id, index]
                   for sample_id, count in counts.items() for index in range(count)}
        restored_sha = _digest(content)

    filenames, used = {}, set()
    new_rows = []
    primary_pairs = next(iter(mapping_data.values()))[3] if mapping_data else {}
    already_zero_based = inherited_zero_based or state.get("prediction_naming") == PREDICTION_NAMING
    for key, row in indexed.items():
        source = source_paths[key]
        old_name = primary_pairs[key] if key in restored else source
        name = _zero_based_name(old_name, row, already_zero_based) if zero_based else old_name.with_suffix(".flac").name
        destination = audio_dir / name
        _checked_path(destination, audio_dir)
        if destination != source:
            if destination.exists() and destination not in old_paths:
                raise FileExistsError(f"FLAC 已存在，拒绝覆盖：{destination}")
            writes[destination] = source, row
            if key in old_slots:
                removals.append(source)
        if destination in used:
            raise ValueError(f"多个输出槽生成同一个文件：{destination}")
        used.add(destination)
        filenames[key] = destination
        # 后处理旧清单使用相对路径，随结果目录移动仍能使用。
        stored = destination.relative_to(folder) if "identity" in state else destination
        new_rows.append({**row, "prediction_path": str(stored)})

    updated_manifest = _csv_bytes(fields, new_rows)
    mapping_digests = {}
    if updated_manifest != original:
        changes[manifest] = original, updated_manifest
        state["manifest_sha256"] = _digest(updated_manifest)
        marker = state.setdefault("audio_format_migration", {})
        marker.setdefault("manifest_sha256_before", old_digest)
        marker.update(format="flac", updated_at=datetime.now().astimezone().isoformat(timespec="seconds"))
        if restored:
            marker["restored_audio_files"] = len(restored)
            marker["restored_manifest_sha256"] = restored_sha
            retention = state["audio_retention"]
            ids = list(dict.fromkeys(key[0] for key in indexed))
            if len(ids) != retention["total_samples"] or len(indexed) != retention["total_audio_files"]:
                raise ValueError("恢复数量与历史全量音频记录不符")
            retention.update(limit=None, saved_samples=len(ids), saved_audio_files=len(indexed), sample_ids=ids)
    if zero_based:
        state["prediction_naming"] = PREDICTION_NAMING
    for path, (content, mapping_fields, rows, _) in mapping_data.items():
        for row in rows:
            key = _slot(row)
            if key in filenames:
                row["prediction_path"] = str(filenames[key])
            elif not state.get("audio_retention"):
                raise ValueError(f"已发布映射包含不存在的预测：{key}")
            elif zero_based:
                prior = Path(row["prediction_path"])
                slot = {**row, "prediction_count": state["prediction_counts"][key[0]]}
                row["prediction_path"] = str(prior.with_name(_zero_based_name(prior, slot, already_zero_based)))
            if reference_mapper is not None and row.get("target_path"):
                row["target_path"] = reference_mapper(row["target_path"])
        updated = _csv_bytes(mapping_fields, rows)
        if updated != content:
            changes[path] = content, updated
            mapping_digests[path] = _digest(content), _digest(updated)
    return len(indexed), len(restored), mapping_digests, (old_digest, state["manifest_sha256"])


def _change_json(path, before, state, changes):
    """仅在结构内容实际变化时登记可变运行记录。"""
    if state != json.loads(before):
        changes[path] = before, _json_bytes(state)


def _plan_run(directory, restore, *, zero_based=False, reference_mapper=None, csv_hashes=None):
    """规划主输出及依赖的后处理结果，将全部相关记录归入同一次发布。"""
    run_path = directory / "run.json"
    original = run_path.read_bytes()
    state = json.loads(original)
    outputs = state.get("outputs", {})
    if state.get("schema") != 1 or not outputs or ("model" not in outputs and restore is not None):
        raise ValueError(f"缺少独立测试推理报告：{directory}")
    changes, writes, removals = {}, {}, []
    files = restored = 0
    manifest_digests = None
    source_zero_based = outputs.get("model", {}).get("prediction_naming") == PREDICTION_NAMING
    for output, model_state in outputs.items():
        folder = directory / f"{output}_output"
        if not (folder / "outputs.csv").is_file():
            raise ValueError(f"缺少预测清单：{folder}")
        mapping = folder / "target_mapping.csv"
        total, added, digests, hashes = _plan_output(
            folder, model_state, [mapping] if mapping.is_file() else [], changes, writes, removals,
            restore if output == "model" else None,
            zero_based=zero_based, reference_mapper=reference_mapper,
        )
        _rebase_annotations(model_state, reference_mapper, csv_hashes or {})
        supplemental = model_state.get("supplemental_evaluation")
        if supplemental and supplemental.get("manifest_sha256") == hashes[0]:
            supplemental["manifest_sha256"] = hashes[1]
            if mapping in digests and supplemental.get("mapping_sha256") == digests[mapping][0]:
                supplemental["mapping_sha256"] = digests[mapping][1]
        if output == "model":
            manifest_digests = hashes
        files += total
        restored += added
    _change_json(run_path, original, state, changes)
    postfilter = directory / "postfilter_output"
    if postfilter.is_dir():
        for path in sorted(postfilter.glob("*/run.json")):
            if path.parent.name.startswith("."):
                continue
            prior = path.read_bytes()
            record = json.loads(prior)
            identity = record["identity"]
            source_before, source_after = manifest_digests
            if (Path(identity["source_dir"]).resolve() != directory or identity["source_manifest_sha256"] != source_before
                    or record["status"] != "completed"):
                raise ValueError(f"后处理不属于当前已完成的源输出：{path}")
            refs = {}
            for label, previous in record["evaluations"].items():
                ref = _checked_path(path.parent / "evaluations" / label, directory)
                ref_path = ref / "run.json"
                ref_original = ref_path.read_bytes()
                ref_state = json.loads(ref_original)
                if ref_state != previous:
                    raise ValueError(f"后处理评估的父子运行记录不一致：{ref_path}")
                refs[label] = ref_path, ref_original, ref_state, ref / "target_mapping.csv"
            total, _, digests, hashes = _plan_output(
                path.parent / "model_output", record, [item[3] for item in refs.values()], changes, writes, removals,
                zero_based=zero_based, inherited_zero_based=source_zero_based, reference_mapper=reference_mapper,
            )
            for label, (ref_path, ref_original, ref_state, mapping) in refs.items():
                if ref_state["manifest_sha256"] != hashes[0]:
                    raise ValueError(f"后处理评估未引用当前增强音频：{ref_path}")
                ref_state["manifest_sha256"] = hashes[1]
                if mapping in digests:
                    before, after = digests[mapping]
                    if ref_state["report_sha256"]["target_mapping.csv"] != before:
                        raise ValueError(f"后处理映射的报告校验失败：{mapping}")
                    ref_state["report_sha256"]["target_mapping.csv"] = after
                _change_json(ref_path, ref_original, ref_state, changes)
                record["evaluations"][label] = ref_state
            if source_before != source_after:
                identity["source_manifest_sha256"] = source_after
                record.setdefault("audio_format_migration", {"format": "flac"}).setdefault(
                    "source_manifest_sha256_before", source_before)
            _change_json(path, prior, record, changes)
            files += total
    for path in [*writes, *removals, *changes]:
        _checked_path(path, directory)
    return changes, writes, removals, files, restored


def _prepare_flac(task):
    """无损写入标准 FLAC，核对输入波形摘要及逐点解码一致性。"""
    destination, (source, row) = task
    info = sf.info(source)
    pcm, rate = sf.read(source, dtype="int16")
    if (info.format != _WAVE_FORMATS[source.suffix.lower()] or info.subtype != "PCM_16" or info.channels != 1
            or rate != int(row["sample_rate"]) or pcm.shape != (int(row["num_samples"]),)
            or waveform_sha256(pcm.astype(np.float32) / np.float32(32768)) != row["waveform_sha256"]):
        raise ValueError(f"源预测音频与清单内容不一致：{source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if info.format == "FLAC":
        if source.stat().st_dev == destination.parent.stat().st_dev:
            os.link(source, destination)
            return
        shutil.copy2(source, destination)
    else:
        write_pcm16_flac(destination, pcm, rate)
    decoded, saved_rate = sf.read(destination, dtype="int16")
    if saved_rate != rate or not np.array_equal(pcm, decoded):
        raise ValueError(f"FLAC 解码与原始 PCM 采样不一致：{destination}")


def _rollback_or_finish(directory, stage):
    """根据持久阶段恢复发布中断，仅删除本次登记的文件。"""
    journal = stage / "journal.json"
    if not journal.is_file():
        # 仅准备阶段尚未改动正式结果，可以重做。
        shutil.rmtree(stage)
        return
    state = json.loads(journal.read_bytes())
    if state.get("directory") != str(directory):
        raise ValueError(f"迁移恢复记录与目录不一致：{stage}")
    commit = state["status"] == "published"
    for relative, hashes in state["changes"].items():
        target = _checked_path(directory / relative, directory)
        actual = _digest(target.read_bytes())
        if actual not in hashes or commit and actual != hashes[1]:
            raise RuntimeError(f"迁移期间运行记录已被其他操作更改：{target}")
        if not commit and actual == hashes[1]:
            backup = _checked_path(stage / "backup" / relative, stage)
            temporary = stage / "recover.tmp"
            shutil.copy2(backup, temporary)
            os.replace(temporary, target)
    displaced = state.get("displaced", False)
    if commit and not displaced:
        for relative in state["removals"]:
            _checked_path(directory / relative, directory).unlink(missing_ok=True)
    if not commit:
        for relative in state["writes"]:
            target = _checked_path(directory / relative, directory)
            staged = _checked_path(stage / "files" / relative, stage)
            if target.is_file() and target.samefile(staged):
                target.unlink()
        if displaced:
            for relative in state["removals"]:
                target = _checked_path(directory / relative, directory)
                original = _checked_path(stage / "original_audio" / relative, stage)
                if not target.exists():
                    os.link(original, target)
                elif not target.samefile(original):
                    raise RuntimeError(f"恢复期间源音频位置被占用：{target}")
    shutil.rmtree(stage)


def _publish(directory, stage, changes, writes, removals, workers):
    """先落盘校验，再发布文件与清单，最后清除有完整 FLAC 的旧 WAV。"""
    stage.mkdir()
    staged_writes = [(stage / "files" / target.relative_to(directory), data) for target, data in writes.items()]
    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for _ in executor.map(_prepare_flac, staged_writes):
                pass
        if path_dependencies(directory, runtime_dependencies()):
            raise RuntimeError(f"准备期间推理结果开始被其他活动进程使用：{directory}")
        for path, (old, new) in changes.items():
            if path.read_bytes() != old:
                raise RuntimeError(f"准备期间推理结果已被其他进程更新：{path}")
            relative = path.relative_to(directory)
            for location, content in ((stage / "backup" / relative, old), (stage / "new" / relative, new)):
                location.parent.mkdir(parents=True, exist_ok=True)
                location.write_bytes(content)
        # 全量移出旧音频后才发布，避免 02→01 与 01→00 的名称重叠。
        displaced = not set(writes).isdisjoint(removals)
        if displaced:
            for path in removals:
                original = stage / "original_audio" / path.relative_to(directory)
                original.parent.mkdir(parents=True, exist_ok=True)
                os.link(path, original)
        journal = {
            "directory": str(directory), "status": "publishing",
            "changes": {str(path.relative_to(directory)): [_digest(old), _digest(new)]
                        for path, (old, new) in changes.items()},
            "writes": [str(path.relative_to(directory)) for path in writes],
            "removals": [str(path.relative_to(directory)) for path in removals],
            "displaced": displaced,
        }
        write_json(stage / "journal.json", journal)
        if displaced:
            for path in removals:
                path.unlink()
        for target in writes:
            os.link(stage / "files" / target.relative_to(directory), target)
        for path in changes:
            os.replace(stage / "new" / path.relative_to(directory), path)
        write_json(stage / "journal.json", {**journal, "status": "published"})
    finally:
        _rollback_or_finish(directory, stage)


def migrate_prediction_run(directory, *, root=DEFAULT_SIM_MC, dry_run=True, restore=None, workers=8,
                           zero_based=False, reference_mapper=None, csv_hashes=None):
    """迁移一组测试结果，按需加入单独重推理暂存的缺失预测。"""
    root = Path(root).expanduser().resolve(strict=True)
    directory = _checked_path(Path(directory).expanduser(), root)
    if (not directory.is_dir() or "inference" not in directory.relative_to(root).parts
            or path_dependencies(directory, runtime_dependencies())):
        raise ValueError(f"推理结果不在维护范围内或当前正在被使用：{directory}")
    if type(dry_run) is not bool or type(zero_based) is not bool or type(workers) is not int or workers < 1:
        raise ValueError("dry_run 和 zero_based 须为布尔值，workers 须为正整数")
    options = {"zero_based": zero_based, "reference_mapper": reference_mapper, "csv_hashes": csv_hashes}
    if dry_run:
        return _migrate(directory, dry_run, restore, workers, **options)
    # Linux 目录锁无需写入额外锁文件，同一结果目录不能并发迁移。
    import fcntl

    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _migrate(directory, dry_run, restore, workers, **options)
    finally:
        os.close(descriptor)


def _migrate(directory, dry_run, restore, workers, **options):
    """在锁内处理上一轮事务和本次产物。"""
    stage = _checked_path(directory / _STAGE_NAME, directory)
    if stage.exists():
        if dry_run:
            raise RuntimeError(f"检测到尚未恢复的迁移事务：{stage}")
        _rollback_or_finish(directory, stage)
    changes, writes, removals, files, restored = _plan_run(directory, restore, **options)
    converted = sum(source.suffix.lower() == ".wav" for source, _ in writes.values())
    result = {"directory": str(directory), "audio_files": files, "converted": converted,
              "renamed": len(removals),
              "restored": restored, "updated_records": len(changes)}
    if not dry_run and (changes or writes or removals):
        _publish(directory, stage, changes, writes, removals, workers)
    return result


def migrate_sim_mc(root=DEFAULT_SIM_MC, *, dry_run=True, restore=None, workers=8, exclude=()):
    """预检并按测试结果目录迁移 SimMC 输出，跳过显式排除的结果。"""
    root = Path(root).expanduser().resolve(strict=True)
    skipped = {Path(item).expanduser().resolve() for item in exclude}
    restore = {Path(folder).expanduser().resolve(): path for folder, path in (restore or {}).items()}
    directories = []
    for folder, subdirs, names in os.walk(root, followlinks=False):
        path = Path(folder)
        subdirs[:] = [name for name in subdirs if name not in _EXCLUDED
                      and not name.startswith(".") and not (path / name).is_symlink()]
        if "run.json" in names and "inference" in path.relative_to(root).parts and path not in skipped:
            state = json.loads((path / "run.json").read_bytes())
            if isinstance(state.get("outputs"), dict):
                directories.append(path)
    if unknown := restore.keys() - set(directories):
        raise ValueError(f"恢复结果超出迁移范围：{sorted(map(str, unknown))}")
    # 对全部目录先校验，再执行逐目录发布。
    plans = []
    for path in sorted(directories):
        if not dry_run and (path / _STAGE_NAME).is_dir():
            # 执行阶段由目录锁保护上一轮中断事务的恢复。
            continue
        plans.append(migrate_prediction_run(path, root=root, dry_run=True,
                                            restore=restore.get(path), workers=workers))
    if dry_run:
        return plans
    result = []
    for path in sorted(directories):
        record = migrate_prediction_run(path, root=root, dry_run=False, restore=restore.get(path), workers=workers)
        result.append(record)
        print(f"[FLAC 迁移] {path} 转码 {record['converted']} 路，恢复 {record['restored']} 路", flush=True)
    return result
