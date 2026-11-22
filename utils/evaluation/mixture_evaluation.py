"""按所选 ASR 计算 WER 并批量评估神经指标，将混合的共享与逐参考结果发布至 metrics。"""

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
    "signal": {"sdr": True, "sdri": False, "si_sdr": True, "si_sdri": False},
    "speaker": {"spksim": True},
    "text": {"wer": True, "cer": False},
    "separation": {"sir": False, "sar": False},
    "non_intrusive": {"dnsmos": True, "utmos": True, "nisqa": True, "srmr": True},
}
_CODE_ROOT = Path(__file__).resolve().parents[2]


def select_mixture_gpus(min_free_vram_gib=DEFAULT_MIXTURE_EVAL_MIN_FREE_VRAM_GIB):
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
    ready = sorted((device for device in devices if device[2] >= 1024 * min_free_vram_gib),
                   key=lambda device: (-device[2], device[0]))[:4]
    return [{"index": index, "uuid": uuid, "free_mib": free} for index, uuid, free in ready], ""


def _prepare_samples(dataset):
    """从新格式测试标注取得全部可用参考，核对场景及说话人槽位。"""
    from utils.data.data_contract import read_metadata, read_reference_types
    from utils.evaluation.evaluation_engine import prepare_speaker_references
    from utils.inference.inference_data import build_samples

    csv_path = Path(dataset["csv_path"])
    kinds = read_reference_types(csv_path)
    samples = build_samples(dataset, "doa_separation", target_type=kinds[0])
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
    prepare_speaker_references(dataset, samples, _METRICS)
    return kinds, samples


def _write_reports(stage, dataset, kinds, samples, records):
    """构建临时报告，保留逐参考、逐场景和逐说话人三种统计口径。"""
    from utils.evaluation.evaluation_output import (
        METRIC_FIELDS, SUMMARY_FIELDS, _format_metric_value, _ordered_summary_rows, _overall_metric_label,
        ordered_metric_rows, split_transcript_rows, summarize_metrics, write_transcripts,
    )
    from utils.inference.inference_output import write_csv

    def summarize(name, scope, entries, source):
        """复用统一聚合，并记录每组共享指标的评价单位。"""
        return [{"output_name": name, "scope": scope, **row}
                for row in summarize_metrics(dataset["name"], source, entries)]

    evaluation = stage / "metrics"
    tables = []
    for kind in kinds:
        folder = evaluation / kind
        folder.mkdir(parents=True)
        rows = ordered_metric_rows([row for record in records for row in record["paired"][kind]])
        write_csv(folder / "metrics.csv", rows, METRIC_FIELDS)
        summary = _ordered_summary_rows(summarize(kind, "reference", rows, samples))
        write_csv(folder / "summary.csv", summary, (*SUMMARY_FIELDS, "scope"))
        tables.append((kind, summary))
    shared = evaluation / "shared"
    shared.mkdir(parents=True)
    scene = ordered_metric_rows([row for record in records for row in record["scene"]])
    speaker, transcripts = split_transcript_rows(ordered_metric_rows([row for record in records for row in record["speaker"]]))
    write_csv(shared / "scene_metrics.csv", scene, METRIC_FIELDS)
    write_csv(shared / "speaker_metrics.csv", speaker, METRIC_FIELDS)
    write_transcripts(shared / "transcripts.csv", transcripts)
    scene_samples = [{"sample_id": sample["sample_id"], "target_count": 1,
                      "num_speakers": sample["num_speakers"]} for sample in samples]
    shared_summary = _ordered_summary_rows([*summarize("shared", "speaker", speaker, samples),
                                           *summarize("shared", "scene", scene, scene_samples)])
    write_csv(shared / "summary.csv", shared_summary, (*SUMMARY_FIELDS, "scope"))
    tables.append(("shared", shared_summary))
    detail, overall = [], []
    for name, summary in tables:
        detail.append(f"[{name}]")
        overall.append(f"[{name}]")
        for row in summary:
            value = _format_metric_value(row["mean"], 4)
            detail.append(f"{row['scope']} | targets={row['target_count']} speakers={row['num_speakers']} | {row['metric']}: {value}")
            if row["target_count"] == row["num_speakers"] == "all":
                label, scale = _overall_metric_label(row["metric"])
                overall.append(f"{label}: {_format_metric_value(row['mean'], 2, scale)}")
        detail.append("")
        overall.append("")
    (stage / "summary.txt").write_text("\n".join(detail).rstrip() + "\n", encoding="utf-8")
    (stage / "overall.txt").write_text("\n".join(overall).rstrip() + "\n", encoding="utf-8")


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
                          asr=None, metric_batch_size=8):
    """用当前可见 GPU 评估测试混合，GPU 不足时保留可单独重试的等待状态。"""
    dataset_root = Path(dataset_root).expanduser().resolve()
    test_root = dataset_root / "test"
    csv_path = test_root / "test.csv"
    if not csv_path.is_file() or not (test_root / "annotations.jsonl").is_file():
        raise FileNotFoundError(f"测试集尚未发布 CSV 或标注：{test_root}")
    evaluation = test_root / "metrics"
    evaluation.mkdir(exist_ok=True)
    lock_root = Path(tempfile.gettempdir()) / "core_dse_metric_locks"
    lock_root.mkdir(exist_ok=True)
    lock_name = hashlib.sha256(str(dataset_root).encode("utf-8")).hexdigest() + ".lock"
    # 临时区锁文件固定保留，避免删除锁 inode 时产生并发竞争。
    with FileLock(str(lock_root / lock_name), timeout=0):
        return _evaluate_test_mixture(dataset_root, evaluation, sample_rate, num_channels,
                                      resource_root, min_free_vram_gib, asr, metric_batch_size)


def _evaluate_test_mixture(dataset_root, evaluation, sample_rate, num_channels, resource_root,
                           min_free_vram_gib, asr=None, metric_batch_size=8):
    """执行一个独占评估任务，写出独立的进度、结果和错误状态。"""
    test_root, state_path = evaluation.parent, evaluation / "run.json"
    csv_path = test_root / "test.csv"
    manifests = (csv_path, test_root / "annotations.jsonl", test_root / "enrollment.jsonl")
    dataset = {"name": dataset_root.name, "csv_path": str(csv_path), "target_channel": 0,
               "sample_rate": int(sample_rate), "num_channels": int(num_channels), "dimension": 3,
               "target_count": None}
    now = datetime.now(timezone.utc).isoformat()
    identity = {path.name: file_sha256(path) for path in manifests if path.is_file()}
    resources = str(Path(resource_root).expanduser().resolve())
    inputs = {"manifests": identity, "resource_root": resources, "metrics": _METRICS,
              "sample_rate": dataset["sample_rate"], "num_channels": dataset["num_channels"],
              "asr": normalize_asr_config(asr), "metric_batch_size": metric_batch_size,
              "asr_resources": asr_resource_identity(asr), "evaluator_version": 2}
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
        devices, explanation = select_mixture_gpus(min_free_vram_gib)
        if not devices:
            state["reason"] = explanation or f"可见 GPU 均未达到 {min_free_vram_gib:g} GiB 剩余显存"
            log(f"等待单独补跑。{state['reason']}")
            return state
        state.update(status="running", devices=devices)
        log("正在准备测试清单，GPU " + ", ".join(str(device["index"]) for device in devices))
        kinds, samples = _prepare_samples(dataset)
        state.update(reference_types=list(kinds), samples=len(samples), completed_samples=0)
        write_json(state_path, state)
        config = {"resources": {"root": resources}, "metrics": _METRICS, "asr": inputs["asr"],
                  "runtime": {"metric_device": "cuda", "metric_dns_device": "cpu", "metric_workers": len(devices),
                              "metric_batch_size": metric_batch_size}}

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
