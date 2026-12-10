"""评估测试混合的 SI-SDR、WER 及神经指标，NISQA 仅报告总体 MOS。"""

import csv
import hashlib
import json
import math
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from filelock import FileLock

from data.runtime.synthesis_args import DEFAULT_MIXTURE_EVAL_MIN_FREE_VRAM_GIB
from utils.inference.inference_data import file_sha256
from utils.inference.inference_output import write_json
from utils.evaluation.asr_config import asr_resource_identity, normalize_asr_config


_METRICS = {
    "perceptual": {"pesq": True, "estoi": True},
    "signal": {"sdr": False, "sdri": False, "si_sdr": True, "si_sdri": False},
    "speaker": {"spksim": True},
    "text": {"wer": True, "cer": False},
    "separation": {"sir": False, "sar": False},
    "non_intrusive": {"dnsmos": True, "utmos": True, "nisqa": True, "srmr": True},
}
_CODE_ROOT = Path(__file__).resolve().parents[2]


def select_mixture_gpus(min_free_vram_gib=DEFAULT_MIXTURE_EVAL_MIN_FREE_VRAM_GIB, *, device_tokens=None):
    """按剩余显存选最多四张当前可见的 CUDA 卡。"""
    if (isinstance(min_free_vram_gib, bool) or not isinstance(min_free_vram_gib, (int, float))
            or not math.isfinite(min_free_vram_gib) or min_free_vram_gib <= 0):
        raise ValueError("混合评估显存门槛须为正数，单位为 GiB")
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    visible = None if mask is None else [token.strip() for token in mask.split(",") if token.strip()]
    if visible == [] or (visible and visible[0] == "-1"):
        return [], "CUDA_VISIBLE_DEVICES 隐藏了所有设备"
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return [], f"无法查询 CUDA 设备：{type(error).__name__}: {error}"
    devices = []
    for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
        if len(row) != 3:
            continue
        index, uuid, free = (value.strip() for value in row)
        if index.isdecimal() and uuid.startswith("GPU-") and free.isdecimal():
            devices.append((int(index), uuid, int(free)))
    if visible is not None:
        allowed = set()
        for token in visible:
            matches = [uuid for index, uuid, _ in devices
                       if token == str(index) or (token.startswith("GPU-") and uuid.startswith(token))]
            # CUDA 在无效编号处停止解析后续可见设备。
            if len(matches) != 1:
                break
            allowed.add(matches[0])
        devices = [device for device in devices if device[1] in allowed]
    if device_tokens is not None:
        devices = [device for device in devices if any(
            token == str(device[0]) or (token.startswith("GPU-") and device[1].startswith(token))
            for token in device_tokens
        )]
    ready = sorted((device for device in devices if device[2] >= 1024 * min_free_vram_gib),
                   key=lambda device: (-device[2], device[0]))[:4]
    return [{"index": index, "uuid": uuid, "free_mib": free} for index, uuid, free in ready], ""


def _referenced_sample_ids(csv_path, kind):
    """筛出清单中明确登记该类参考的混合，保留未登记的跳过记录。"""
    from utils.data.data_contract import parse_json_list
    from utils.data.dataloader_annotations import _read_jsonl

    annotations = _read_jsonl(csv_path.parent / "annotations.jsonl", "sample_id")
    selected, skipped, seen = set(), [], set()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            sample_id = (row.get("sample_id") or "").strip()
            if not sample_id or sample_id in seen:
                raise ValueError(f"测试清单包含空或重复的 sample_id：{sample_id!r}")
            seen.add(sample_id)
            by_type = annotations.get(sample_id, {}).get("target_paths_by_type", {})
            if not isinstance(by_type, dict):
                raise ValueError(f"{sample_id} 的 target_paths_by_type 必须为对象")
            values = by_type.get(kind)
            if values is not None and parse_json_list(values, f"{sample_id}.{kind}"):
                selected.add(sample_id)
            else:
                skipped.append(sample_id)
    return selected, skipped


def _prepare_samples(dataset, metrics, reference_type=None, skip_unreferenced=False):
    """从新格式测试标注取得全部可用参考，核对场景及说话人槽位。"""
    from utils.data.data_contract import read_metadata, read_reference_types
    from utils.evaluation.evaluation_engine import prepare_speaker_references
    from utils.inference.inference_data import build_samples

    csv_path = Path(dataset["csv_path"])
    kinds = (reference_type,) if reference_type else read_reference_types(csv_path)
    selected, skipped = (None, [])
    if skip_unreferenced:
        selected, skipped = _referenced_sample_ids(csv_path, reference_type)
        if not selected:
            return kinds, [], skipped
    samples = build_samples(dataset, "doa_separation", for_evaluation=True,
                            sample_ids=selected, target_type=kinds[0])
    if not samples:
        raise ValueError("测试 CSV 须包含非空样本")
    for sample in samples:
        sample["target_paths_by_type"] = {kinds[0]: sample["target_paths"]}
    for kind in kinds[1:]:
        related = read_metadata(csv_path, "doa_separation", target_type=kind)
        if len(related) != len(samples):
            raise ValueError(f"{kind} 的参考样本数与测试清单不一致")
        for sample, other in zip(samples, related):
            if sample["sample_id"] != other["sample_id"] or sample["target_indices"] != other["target_indices"]:
                raise ValueError(f"{kind} 的参考样本或说话人槽位与默认参考不一致")
            sample["target_paths_by_type"][kind] = [str(path) for path in other["target_paths"]]
    prepare_speaker_references(dataset, samples, metrics)
    return kinds, samples, skipped


def _write_reports(stage, dataset, kinds, samples, records):
    """复用完整逐目标记录，生成双说话人范围和单份无参考报告。"""
    from utils.evaluation.evaluation_output import split_transcript_rows, write_mixture_reports

    paired = {kind: [row for record in records for row in record["paired"][kind]] for kind in kinds}
    scene = [row for record in records for row in record["scene"]]
    speaker, transcripts = split_transcript_rows([row for record in records for row in record["speaker"]])
    write_mixture_reports(stage, dataset["name"], samples, paired, scene, speaker, transcripts)


def _publish_reports(test_root, stage):
    """发布经过集中校验的报告文件，返回可供再次运行核对的内容摘要。"""
    files = sorted(path for path in stage.rglob("*") if path.is_file())
    reports = {}
    for path in files:
        relative = path.relative_to(stage)
        destination = test_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        reports[relative.as_posix()] = file_sha256(path)
        os.replace(path, destination)
    return reports


def evaluate_test_mixture(dataset_root, *, sample_rate, num_channels, resource_root,
                          min_free_vram_gib=DEFAULT_MIXTURE_EVAL_MIN_FREE_VRAM_GIB,
                          asr=None, metric_batch_size=8, metric_cpu_workers=32, metric_prefetch_batches=2):
    """用当前可见 GPU 评估测试混合，GPU 不足时保留可单独重试的等待状态。"""
    dataset_root = Path(dataset_root).expanduser().resolve()
    return evaluate_mixture_split(
        dataset_root / "test", dataset_name=dataset_root.name, sample_rate=sample_rate,
        num_channels=num_channels, resource_root=resource_root, min_free_vram_gib=min_free_vram_gib,
        asr=asr, metric_batch_size=metric_batch_size, metric_cpu_workers=metric_cpu_workers,
        metric_prefetch_batches=metric_prefetch_batches,
    )


def evaluate_mixture_split(test_root, *, dataset_name, sample_rate, num_channels, resource_root,
                           min_free_vram_gib=DEFAULT_MIXTURE_EVAL_MIN_FREE_VRAM_GIB,
                           asr=None, metric_batch_size=8, metric_cpu_workers=32, metric_prefetch_batches=2,
                           reference_type=None, skip_unreferenced=False, language="en", device_tokens=None):
    """从测试划分直接评估混音，可限定参考类型并启用普通话识别。"""
    from utils.data.data_contract import REFERENCE_TYPES

    test_root = Path(test_root).expanduser().resolve()
    if reference_type is not None and reference_type not in REFERENCE_TYPES:
        raise ValueError(f"未知参考类型：{reference_type!r}")
    if skip_unreferenced and reference_type is None:
        raise ValueError("跳过缺参考样本时须显式指定参考类型")
    if language not in {"en", "zh"}:
        raise ValueError(f"未知识别语言：{language!r}")
    csv_path = test_root / "test.csv"
    if not csv_path.is_file() or not (test_root / "annotations.jsonl").is_file():
        raise FileNotFoundError(f"测试集尚未发布 CSV 或标注：{test_root}")
    evaluation = test_root / "metrics"
    evaluation.mkdir(exist_ok=True)
    lock_root = Path(tempfile.gettempdir()) / "core_dse_metric_locks"
    lock_root.mkdir(exist_ok=True)
    lock_identity = test_root.parent if reference_type is None and test_root.name == "test" else test_root
    lock_name = hashlib.sha256(str(lock_identity).encode("utf-8")).hexdigest() + ".lock"
    # 临时区锁文件固定保留，避免删除锁 inode 时产生并发竞争。
    with FileLock(str(lock_root / lock_name), timeout=0):
        return _evaluate_test_mixture(
            dataset_name, evaluation, sample_rate, num_channels, resource_root, min_free_vram_gib,
            asr, metric_batch_size, metric_cpu_workers, metric_prefetch_batches,
            reference_type, skip_unreferenced, language, device_tokens,
        )


def _evaluate_test_mixture(dataset_name, evaluation, sample_rate, num_channels, resource_root,
                           min_free_vram_gib, asr, metric_batch_size, metric_cpu_workers, metric_prefetch_batches,
                           reference_type, skip_unreferenced, language, device_tokens):
    """执行一个独占评估任务，写出独立的进度、结果和错误状态。"""
    test_root, state_path = evaluation.parent, evaluation / "run.json"
    csv_path = test_root / "test.csv"
    manifests = (csv_path, test_root / "annotations.jsonl", test_root / "enrollment.jsonl")
    dataset = {"name": dataset_name, "csv_path": str(csv_path), "target_channel": 0, "language": language,
               "sample_rate": int(sample_rate), "num_channels": int(num_channels), "dimension": 3,
               "target_count": None}
    now = datetime.now(timezone.utc).isoformat()
    identity = {path.name: file_sha256(path) for path in manifests if path.is_file()}
    resources = str(Path(resource_root).expanduser().resolve())
    metrics = {**_METRICS, "text": {"wer": language == "en", "cer": language == "zh"}}
    inputs = {"manifests": identity, "resource_root": resources, "metrics": metrics,
              "sample_rate": dataset["sample_rate"], "num_channels": dataset["num_channels"],
              "asr": normalize_asr_config(asr), "metric_batch_size": metric_batch_size,
              "asr_resources": asr_resource_identity(asr, language=language), "evaluator_version": 2}
    if reference_type is not None or skip_unreferenced or language != "en":
        inputs.update(language=language, reference_type=reference_type, skip_unreferenced=skip_unreferenced,
                      evaluator_version=3)
    if type(metric_batch_size) is not int or metric_batch_size < 1:
        raise ValueError("metric_batch_size 必须为正整数")
    if state_path.is_file():
        prior = json.loads(state_path.read_text(encoding="utf-8"))
        reports = prior.get("reports", {})
        if (prior.get("status") == "completed" and all(prior.get(key) == value for key, value in inputs.items())
                and reports and all((test_root / name).is_file() and file_sha256(test_root / name) == sha
                                    for name, sha in reports.items())):
            return prior
    state = {"schema": 1, "status": "pending", "dataset": dataset["name"], "mixture_channel": 0,
             "started_utc": now, "min_free_vram_gib": min_free_vram_gib, **inputs}

    def log(message):
        """同步更新当前状态与任务日志。"""
        write_json(state_path, state)
        message = f"[{dataset['name']} 混合评估] {message}"
        print(message, flush=True)
        with (evaluation / "run.log").open("a", encoding="utf-8") as stream:
            stream.write(f"{datetime.now(timezone.utc).isoformat()} {message}\n")

    try:
        kinds, samples, skipped = _prepare_samples(dataset, metrics, reference_type, skip_unreferenced)
        state.update(reference_types=list(kinds), samples=len(samples), completed_samples=0,
                     targets=sum(sample["target_count"] for sample in samples),
                     skipped_no_reference=skipped)
        if not samples:
            state.update(status="completed", finished_utc=datetime.now(timezone.utc).isoformat())
            log("混合清单没有可用于本次评估的参考")
            return state
        devices, explanation = select_mixture_gpus(min_free_vram_gib, device_tokens=device_tokens)
        if not devices:
            state["reason"] = explanation or f"可见 GPU 均未达到 {min_free_vram_gib:g} GiB 剩余显存"
            log(f"等待单独补跑。{state['reason']}")
            return state
        state.update(status="running", devices=devices)
        log("开始评估测试混合，GPU " + ", ".join(str(device["index"]) for device in devices))
        config = {"resources": {"root": resources}, "metrics": metrics, "asr": inputs["asr"],
                  "runtime": {"metric_device": "cuda", "metric_dns_device": "cpu", "metric_workers": len(devices),
                              "metric_batch_size": metric_batch_size, "metric_cpu_workers": metric_cpu_workers,
                              "metric_prefetch_batches": metric_prefetch_batches}}

        def progress(count):
            """每十秒或全部评分结束时发布计算进度。"""
            nonlocal last_report
            current = datetime.now(timezone.utc)
            if count == state["completed_samples"]:
                return
            if count == len(samples) or (current - last_report).total_seconds() >= 10:
                state["completed_samples"] = count
                last_report = current
                log(f"已评估 {count}/{len(samples)} 条混合")

        from utils.evaluation.evaluation_workers import evaluation_workers

        tokens = [device["uuid"] for device in devices]
        last_report = datetime.now(timezone.utc)
        with evaluation_workers(_CODE_ROOT, config, [(dataset, samples)], device_tokens=tokens) as pool:
            state["metric_metadata"] = pool.metadata
            records = pool.evaluate_mixtures(dataset, samples, progress)
        if any(file_sha256(test_root / name) != sha for name, sha in identity.items()):
            raise RuntimeError("测试清单在评估期间发生变化")
        with tempfile.TemporaryDirectory(prefix=".mixture_reports_", dir=test_root) as directory:
            stage = Path(directory)
            _write_reports(stage, dataset, kinds, samples, records)
            state["reports"] = _publish_reports(test_root, stage)
        state.update(status="completed", finished_utc=datetime.now(timezone.utc).isoformat())
        log(f"已发布 {len(samples)} 条混合的评分")
    except (KeyboardInterrupt, Exception) as error:
        state.update(status="failed", error=f"{type(error).__name__}: {error}",
                     finished_utc=datetime.now(timezone.utc).isoformat())
        log(f"评估未完成，可单独重试。{state['error']}")
        if isinstance(error, KeyboardInterrupt):
            raise
    return state
