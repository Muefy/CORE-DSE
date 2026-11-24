"""预检和迁移 SimMC 参考音频路号，同步数据索引和评估清单。"""

import csv
import gzip
import json
import os
import re
import shutil
import stat
from collections import Counter
from datetime import datetime
from pathlib import Path

from utils.runtime.results_maintenance import file_digest, path_dependencies, runtime_dependencies


DATASET_ROOT = Path("/data/ssd1/yifei.yang/Datasets/SimMC")
_SPLITS = ("train", "valid", "test")
_REFERENCE = re.compile(
    r"reference/(?P<kind>early_reb|direct|dry)/speaker_(?P<speaker>[0-9]{2})/"
    r"(?P<sample>[0-9]+)_ref_(?P<number>[0-9]{2})\.wav"
)


def _reference_names(value):
    """通过父目录的说话人槽位区分旧名称和目标名称。"""
    match = _REFERENCE.fullmatch(value)
    if match is None:
        raise ValueError(f"不支持的参考音频路径：{value}")
    speaker = int(match["speaker"])
    if int(match["number"]) not in (speaker, speaker + 1):
        raise ValueError(f"文件名与说话人槽位不符：{value}")
    prefix = value[:match.start("number")]
    return f"{prefix}{speaker + 1:02d}.wav", f"{prefix}{speaker:02d}.wav"


def migrated_reference_path(path, datasets, *, root=DATASET_ROOT, require_published=False):
    """按已知数据集及划分映射完整参考路径，保留其他历史布局。"""
    source = Path(path)
    root = Path(root)
    if not source.is_absolute() or not source.is_relative_to(root):
        return path
    relative = source.relative_to(root)
    if len(relative.parts) != 6:
        return path
    dataset, split, *audio = relative.parts
    allowed = datasets.get(dataset, ()) if isinstance(datasets, dict) else (_SPLITS if dataset in datasets else ())
    value = "/".join(audio)
    if split not in allowed or not _REFERENCE.fullmatch(value):
        return path
    _, zero = _reference_names(value)
    result = root / dataset / split / zero
    if require_published and (not result.is_file() or result.is_symlink()):
        raise FileNotFoundError(f"迁移后的参考音频不存在：{result}")
    return str(result) if isinstance(path, str) else result


def _write_state(path, value):
    """原子发布阶段状态，供恢复程序确认上次操作进度。"""
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    _sync_directory(path.parent)


def _sync_directory(path):
    """同步目录项，确保持久状态对应的改名已经落盘。"""
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _select_splits(dataset, splits):
    """选择明确存在的划分，避免把旧 targets 布局纳入改名。"""
    available = tuple(split for split in _SPLITS if (dataset / split / "reference").is_dir())
    selected = available if splits is None else tuple(splits)
    if not selected or len(set(selected)) != len(selected) or set(selected) - set(available):
        raise ValueError(f"所选划分没有现代参考音频目录：{dataset} {selected}")
    return selected


def _audio_inventory(dataset, splits):
    """扫描指定划分，验证来源、绕行路径及同名冲突。"""
    entries, counts = {}, Counter()
    for split in splits:
        reference = dataset / split / "reference"
        if reference != reference.resolve():
            raise ValueError(f"参考目录含符号链接：{reference}")
        selected = {}
        for kind in sorted(reference.iterdir()):
            if kind.is_symlink() or not kind.is_dir():
                raise ValueError(f"参考类型目录无效：{kind}")
            for speaker in sorted(kind.iterdir()):
                if speaker.is_symlink() or not speaker.is_dir():
                    raise ValueError(f"说话人目录无效：{speaker}")
                prefix = speaker.relative_to(reference.parent).as_posix()
                with os.scandir(speaker) as sources:
                    for source in sources:
                        value = f"{prefix}/{source.name}"
                        _, new = _reference_names(value)
                        if new in selected:
                            raise FileExistsError(f"旧名与新名同时存在：{reference.parent / new}")
                        info = source.stat(follow_symlinks=False)
                        if not stat.S_ISREG(info.st_mode):
                            raise ValueError(f"参考音频不是普通文件：{source.path}")
                        selected[new] = (value, info.st_ino, info.st_size)
                        counts["existing" if value == new else "renamed"] += 1
        if not selected:
            raise ValueError(f"未找到参考音频：{reference}")
        entries[split] = selected
    return entries, counts


def _rename_targets(paths, expected_kind, sample_id, inventory, seen):
    """逐路核对样本、参考类型、说话人及对应源文件，返回零基路径。"""
    output = []
    for slot, value in enumerate(paths):
        match = _REFERENCE.fullmatch(value)
        if (match is None or match["sample"] != sample_id or int(match["speaker"]) != slot
                or expected_kind is not None and match["kind"] != expected_kind):
            raise ValueError(f"参考路径与样本或槽位不符：{sample_id}/{slot} {value}")
        _, new = _reference_names(value)
        if new not in inventory or inventory[new][0] != value:
            raise ValueError(f"索引和磁盘参考音频不一致：{value}")
        output.append(new)
        if seen is not None:
            seen.add(new)
    return output


def _stage_index(source, target, inventory):
    """流式更新主 CSV 目标列表，保留混合路径、DOA 和索引值。"""
    rows = 0
    with source.open(encoding="utf-8-sig", newline="") as original, target.open(
            "w", encoding="utf-8", newline="") as staged:
        reader = csv.DictReader(original)
        if not reader.fieldnames or not {"sample_id", "target_paths"} <= set(reader.fieldnames):
            raise ValueError(f"数据索引缺少目标路径列：{source}")
        writer = csv.DictWriter(staged, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            paths = json.loads(row["target_paths"])
            if not isinstance(paths, list) or not paths:
                raise ValueError(f"数据索引没有参考路径：{source} {row['sample_id']}")
            output = _rename_targets(paths, None, row["sample_id"], inventory, None)
            row["target_paths"] = json.dumps(output, ensure_ascii=False, allow_nan=False)
            writer.writerow(row)
            rows += 1
    return rows


def _stage_annotations(source, target, inventories, split=None):
    """流式更新标注或合成记录，逐个划分核对所有参考均已覆盖。"""
    covered = {key: set() for key in inventories}
    rows = 0
    with source.open(encoding="utf-8", newline="") as original, target.open(
            "w", encoding="utf-8", newline="") as staged:
        for line in original:
            row = json.loads(line)
            name = split or row["split"]
            if name in inventories:
                references = row["target_paths_by_type"]
                if not isinstance(references, dict) or not references:
                    raise ValueError(f"标注缺少参考类型：{source} {row['sample_id']}")
                for kind, paths in references.items():
                    if not isinstance(paths, list) or not paths:
                        raise ValueError(f"标注没有参考路径：{source} {row['sample_id']} {kind}")
                    references[kind] = _rename_targets(paths, kind, row["sample_id"], inventories[name], covered[name])
                line = json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                rows += 1
            staged.write(line)
    for name, seen in covered.items():
        if seen != inventories[name].keys():
            raise ValueError(f"标注和磁盘参考音频覆盖不同：{source} {name}")
    return rows


def _stage_report(source, target, metadata):
    """刷新已完成混合评估使用的索引哈希，保留分数和报告哈希。"""
    record = json.loads(source.read_bytes())
    if record.get("status") != "completed" or not isinstance(record.get("manifests"), dict):
        raise ValueError(f"测试指标记录未完成或缺少索引清单：{source}")
    names = ("test.csv", "annotations.jsonl")
    for name in names:
        original, updated = metadata[f"test/{name}"]["sha256"]
        if record["manifests"].get(name) != original:
            raise ValueError(f"测试指标索引摘要与本轮数据不一致：{source} {name}")
        record["manifests"][name] = updated
    target.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _stage_metadata(dataset, journal, inventories):
    """在改动正式文件前备份并完整构造替换索引和运行记录。"""
    metadata = {}

    def stage(relative, transform, *values):
        """制作一份新内容及其备份，记录用于并发检查的哈希。"""
        source = dataset / relative
        if source.is_symlink() or not source.is_file():
            raise FileNotFoundError(f"数据记录无效：{source}")
        staged = journal / "new" / relative
        backup = journal / "original" / relative
        for path in (staged, backup):
            path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, backup)
        rows = transform(backup, staged, *values)
        shutil.copystat(source, staged)
        for path in (staged, backup):
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
            _sync_directory(path.parent)
        metadata[relative] = {"sha256": [file_digest(backup), file_digest(staged)], "rows": rows}

    for split, inventory in inventories.items():
        stage(f"{split}/{split}.csv", _stage_index, inventory)
        stage(f"{split}/annotations.jsonl", _stage_annotations, {split: inventory}, split)
        if metadata[f"{split}/{split}.csv"]["rows"] != metadata[f"{split}/annotations.jsonl"]["rows"]:
            raise ValueError(f"主索引与标注的样本数不同：{dataset / split}")
    stage("synthesis_metadata.jsonl", _stage_annotations, inventories)
    if metadata["synthesis_metadata.jsonl"]["rows"] != sum(
            metadata[f"{split}/{split}.csv"]["rows"] for split in inventories):
        raise ValueError(f"合成记录与主索引的样本数不同：{dataset}")
    if "test" in inventories and (dataset / "test/metrics/run.json").is_file():
        stage("test/metrics/run.json", _stage_report, metadata)
    return metadata


def _stage_audio_manifest(journal, inventories):
    """记录预期文件身份，恢复后按原 inode 核对改名完整性。"""
    path = journal / "audio.tsv.gz"
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=1) as stream:
        for split, inventory in inventories.items():
            for new, (old, inode, size) in inventory.items():
                if old != new:
                    stream.write(f"{split}/{old}\t{split}/{new}\t{inode}\t{size}\n")
    with path.open("rb") as stream:
        os.fsync(stream.fileno())


def _check_live(dataset):
    """检查正在使用数据集的本机进程，避开已知活动依赖。"""
    blockers = path_dependencies(dataset, runtime_dependencies())
    if blockers:
        detail = [(item["pid"], item["path"]) for item in blockers[:8]]
        raise RuntimeError(f"数据集仍在被进程使用：{dataset} {detail}")


def _identity(path):
    """仅识别任务中的普通音频文件。"""
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"迁移路径不是普通文件：{path}")
    return info.st_ino, info.st_size


def _move_audio(dataset, journal, manifest_sha256, reverse=False):
    """按清单完成同目录改名，重复调用时继续未处理的文件。"""
    manifest = journal / "audio.tsv.gz"
    if file_digest(manifest) != manifest_sha256:
        raise ValueError(f"音频改名清单校验失败：{manifest}")
    touched = set()
    with gzip.open(manifest, "rt", encoding="utf-8") as stream:
        for line in stream:
            old, new, inode, size = line.rstrip("\n").split("\t")
            source, target = [dataset / path for path in ((new, old) if reverse else (old, new))]
            identity = int(inode), int(size)
            try:
                source_identity = _identity(source)
            except FileNotFoundError:
                source_identity = None
            if source_identity is None:
                if _identity(target) != identity:
                    raise RuntimeError(f"迁移音频与登记的文件身份不一致：{target}")
            else:
                if source_identity != identity:
                    raise RuntimeError(f"参考音频已更改：{source}")
                try:
                    os.link(source, target)
                except FileExistsError:
                    if _identity(target) != identity:
                        raise FileExistsError(f"迁移目标有冲突：{target}") from None
                source.unlink()
            touched.add(target.parent)
    for folder in touched:
        _sync_directory(folder)


def _verify_original_metadata(dataset, records):
    """开始改名前核对所有正式元数据仍与准备时一致。"""
    for relative, record in records.items():
        if file_digest(dataset / relative) != record["sha256"][0]:
            raise RuntimeError(f"准备期间元数据已发生改变：{dataset / relative}")


def _publish_metadata(dataset, journal, records, reverse=False):
    """校验后原子发布对应版本，支持从部分更新状态继续执行。"""
    for relative, record in records.items():
        target = dataset / relative
        old, new = record["sha256"]
        previous, expected = (new, old) if reverse else (old, new)
        current = file_digest(target)
        if current == expected:
            continue
        if current != previous:
            raise RuntimeError(f"迁移期间元数据已被其他进程更改：{target}")
        staged = journal / ("original" if reverse else "new") / relative
        if file_digest(staged) != expected:
            raise RuntimeError(f"暂存元数据或备份校验失败：{staged}")
        if reverse:
            temporary = journal / "rollback.tmp"
            temporary.unlink(missing_ok=True)
            os.link(staged, temporary)
            staged = temporary
        os.replace(staged, target)
        _sync_directory(target.parent)


def _prepare(dataset, journal, splits):
    """生成可恢复的改名计划、备份和暂存索引。"""
    inventories, counts = _audio_inventory(dataset, splits)
    _stage_audio_manifest(journal, inventories)
    metadata = _stage_metadata(dataset, journal, inventories)
    _verify_original_metadata(dataset, metadata)
    return {"dataset": str(dataset), "splits": list(splits), "status": "prepared",
            "counts": dict(counts), "metadata": metadata, "audio_manifest_sha256": file_digest(journal / "audio.tsv.gz"),
            "started_at": datetime.now().astimezone().isoformat(timespec="seconds")}


def migrate_dataset_references(dataset, journal_root, *, dry_run=True, rollback=False, splits=None, root=DATASET_ROOT):
    """在单个数据集内预检、执行、恢复或回滚零基参考音频迁移。"""
    import fcntl

    root = Path(root).resolve(strict=True)
    dataset = Path(dataset).absolute()
    if dataset.parent != root or dataset != dataset.resolve(strict=True) or not dataset.is_dir():
        raise ValueError(f"数据集必须是指定根内的实体一级目录：{dataset}")
    splits = _select_splits(dataset, splits)
    if dry_run:
        _check_live(dataset)
        _, counts = _audio_inventory(dataset, splits)
        return {"dataset": str(dataset), "splits": list(splits), "status": "dry_run", "counts": dict(counts)}
    journal = Path(journal_root).absolute() / dataset.name
    journal.mkdir(exist_ok=True, parents=True)
    if not journal.is_dir() or journal != journal.resolve() or journal.stat().st_dev != dataset.stat().st_dev:
        raise ValueError(f"事务日志须为同文件系统上的实体目录：{journal}")
    path = journal / "state.json"
    descriptor = os.open(dataset, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _check_live(dataset)
        if path.is_file():
            record = json.loads(path.read_text(encoding="utf-8"))
        else:
            if rollback:
                raise ValueError(f"没有可回滚的事务：{journal}")
            record = _prepare(dataset, journal, splits)
            _write_state(path, record)
        if record["dataset"] != str(dataset) or record["splits"] != list(splits):
            raise ValueError(f"已存在事务的目录或划分与本次不同：{journal}")
        status = record["status"]
        if rollback:
            if status != "rolled_back":
                record["status"] = "rolling_back"
                _write_state(path, record)
                _move_audio(dataset, journal, record["audio_manifest_sha256"], reverse=True)
                _publish_metadata(dataset, journal, record["metadata"], reverse=True)
                record["status"] = "rolled_back"
        elif status != "completed":
            if status not in {"prepared", "publishing"}:
                raise RuntimeError(f"先完成回滚，重新执行时需使用新的事务日志目录：{journal}")
            if status == "prepared":
                _verify_original_metadata(dataset, record["metadata"])
                _check_live(dataset)
                record["status"] = "publishing"
                _write_state(path, record)
            _move_audio(dataset, journal, record["audio_manifest_sha256"])
            _publish_metadata(dataset, journal, record["metadata"])
            record["status"] = "completed"
        record["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        _write_state(path, record)
        return record
    finally:
        os.close(descriptor)
