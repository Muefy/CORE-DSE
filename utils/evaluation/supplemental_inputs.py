"""以原始预测身份和明确的标注证明恢复历史补评输入，不替换旧混合或参考身份。"""

import copy
import csv
import json
from pathlib import Path

from utils.evaluation.evaluation_engine import prepare_speaker_references
from utils.inference.inference_config import read_json
from utils.inference.inference_data import audio_identity, file_sha256
from utils.inference.inference_output import PREDICTION_FIELDS, require_full_prediction_audio, validate_predictions


def _jsonl(path, key):
    """读取唯一标注键，拒绝重复记录。"""
    entries = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        identity = entry[key]
        if identity in entries:
            raise ValueError(f"历史补评标注键重复：{path}/{identity}")
        entries[identity] = entry
    return entries


def _numeric_ids(identities):
    """将不同补零长度的数字索引组成严格双射。"""
    result = {}
    for identity in identities:
        if not isinstance(identity, str) or not identity.isdecimal() or int(identity) in result:
            raise ValueError("历史标注恢复只接受无重复的数字样本索引")
        result[int(identity)] = identity
    return result


def _predictions(directory, samples):
    """定位本目录保留音频，逐条核验原 SHA，不重写旧清单中的路径。"""
    path = directory / "model_output/outputs.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or ()) != set(PREDICTION_FIELDS):
            raise ValueError("历史预测清单字段不完整")
        records = list(reader)
    original_paths = {}
    for row in records:
        key = row["sample_id"], int(row["prediction_index"])
        if key in original_paths:
            raise ValueError("历史预测包含重复槽位")
        original_paths[key] = row["prediction_path"]
        local = directory / "model_output/audio" / Path(row["prediction_path"]).name
        if local.is_symlink() or not local.is_file():
            raise FileNotFoundError(f"历史预测音频缺失：{local}")
        row["prediction_path"] = str(local)
    indexed = validate_predictions(records, samples, directory / "model_output")
    for entries in indexed.values():
        for row in entries:
            row["recorded_prediction_path"] = original_paths[row["sample_id"], row["prediction_index"]]
    return indexed


def _proof_transcripts(options, state, samples):
    """用同一历史输入的逐 DOA 记录证明目标及原转录，保持 ASR 模型间文本一致。"""
    path = Path(options["proof_run"]).expanduser().resolve(strict=True)
    source = read_json(path)["outputs"]["model"]
    original = {item["sample_id"]: item for item in state["input_identity"]["samples"]}
    inputs = {item["sample_id"]: item for item in source["input_identity"]["samples"]}
    targets = {item["sample_id"]: item for item in source["annotations"]}
    if set(original) != set(inputs):
        raise ValueError("历史证明运行与本次样本覆盖不同")
    fields = ("sample_rate", "num_samples", "channels", "waveform_sha256")
    annotations = {item["sample_id"]: item for item in state["annotations"]}
    for sample in samples:
        identity = sample["sample_id"]
        prior = annotations[identity]
        if any(original[identity][field] != inputs[identity][field] for field in fields):
            raise ValueError(f"历史证明运行的输入内容不同：{identity}")
        proof = targets[identity]
        for index, speaker in enumerate(prior["target_indices"]):
            slot = proof["target_indices"].index(speaker)
            if (prior["audio_files"][index]["waveform_sha256"] != proof["audio_files"][slot]["waveform_sha256"]
                    or prior["speaker_doas_deg"][index] != proof["speaker_doas_deg"][slot]):
                raise ValueError(f"历史证明运行的目标身份不同：{identity}/{speaker}")
    transcripts = {}
    text_path = Path(options["proof_transcripts"]).expanduser().resolve(strict=True)
    with text_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["sample_id"], int(row["target_index"])
            value = row.get("speaker_id"), row["reference_transcript"]
            if key in transcripts and transcripts[key] != value:
                raise ValueError(f"历史转录的说话人或文本不一致：{key}")
            transcripts[key] = value
    for sample in samples:
        proof = targets[sample["sample_id"]]
        for speaker, reference in zip(sample["target_indices"], sample["speaker_references"]):
            key = sample["sample_id"], proof["target_indices"].index(speaker)
            expected = reference["speaker_id"], reference["transcript"]
            if transcripts.get(key) != expected:
                raise ValueError(f"恢复标注与历史参考转录不一致：{key}")
    return {str(path): file_sha256(path), str(text_path): file_sha256(text_path)}


def _verify_enrollments(root, reference_root, samples):
    """对照保留的旧注册池，验证身份、裁剪参数和实际注册音频。"""
    current = _jsonl(root / "enrollment.jsonl", "enrollment_id")
    previous = _jsonl(reference_root / "enrollment.jsonl", "enrollment_id")
    fields = ("speaker_id", "utterance_id", "start_sample", "num_samples", "sample_rate", "waveform_sha256")
    for identity in {reference["enrollment"]["enrollment_id"]
                     for sample in samples for reference in sample["speaker_references"]}:
        left, right = current[identity], previous[identity]
        if any(left.get(field) != right.get(field) for field in fields):
            raise ValueError(f"新旧注册池的内容身份不同：{identity}")
        path = reference_root / right["enrollment_path"]
        if audio_identity(path, 0)["waveform_sha256"] != right["waveform_sha256"]:
            raise ValueError(f"旧注册池的实际波形不一致：{identity}")


def load_supplemental_run(directory, snapshot, dataset_override, metrics):
    """按显式证明恢复仅依赖输出、文本和注册语音的历史评分输入。"""
    if dataset_override is None:
        from utils.evaluation.supplemental_evaluation import _load_run

        info, state, dataset, samples, indexed = _load_run(directory, snapshot)
        prepare_speaker_references(dataset, samples, metrics)
        return info, state, dataset, samples, indexed
    options = dict(dataset_override)
    allowed = {"annotation_root", "proof_run", "proof_transcripts", "enrollment_reference_root"}
    if "annotation_root" not in options or set(options) - allowed:
        raise ValueError(f"dataset_override 必须包含 annotation_root，并只允许 {sorted(allowed)}")
    if any(enabled for group in ("signal", "perceptual", "separation") for enabled in metrics[group].values()):
        raise ValueError("恢复历史文本标注只支持说话人、文本及无参考指标")
    if ("proof_run" in options) != ("proof_transcripts" in options):
        raise ValueError("proof_run 与 proof_transcripts 必须一起提供")
    root = Path(options["annotation_root"]).expanduser().resolve(strict=True)
    info = read_json(directory / "run.json")
    if info.get("schema") != 1 or info.get("dataset") != directory.name or "model" not in info.get("outputs", {}):
        raise ValueError("历史补评需要已发布的主模型输出")
    state = info["outputs"]["model"]
    import yaml

    saved = yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8"))
    dataset, = copy.deepcopy(saved["outputs"]["model"]["datasets"])
    require_full_prediction_audio(state, "历史补评")
    if any(state.get(key) != "completed" for key in ("inference_status", "evaluation_status")):
        raise ValueError("历史模型推理及评估尚未完成")
    if state["manifest_sha256"] != snapshot["model_output/outputs.csv"]:
        raise ValueError("历史预测清单 SHA256 不一致")
    annotations = _jsonl(root / "annotations.jsonl", "sample_id")
    sources = _numeric_ids(annotations)
    evaluated = {item["sample_id"]: item for item in state["evaluation_samples"]}
    inputs = {item["sample_id"]: item for item in state["input_identity"]["samples"]}
    historical = {item["sample_id"]: item for item in state["annotations"]}
    if set(evaluated) != set(inputs) or set(evaluated) != set(historical) or set(_numeric_ids(evaluated)) != set(sources):
        raise ValueError("历史样本与恢复标注不能组成完整双射")
    samples, original_ids = [], []
    for identity, prior in historical.items():
        entry, audio = evaluated[identity], inputs[identity]
        source_id = sources[int(identity)]
        sample = {"sample_id": source_id, "sample_rate": audio["sample_rate"], "num_samples": audio["num_samples"],
                  "target_count": entry["target_count"], "num_speakers": entry["num_speakers"],
                  "target_indices": prior["target_indices"], "target_paths": prior["target_paths"],
                  "speaker_doas_deg": prior["speaker_doas_deg"], "supplemental_reference_only": True}
        if len(annotations[source_id]["speakers"]) != entry["num_speakers"]:
            raise ValueError(f"恢复标注的说话人数不一致：{identity}")
        samples.append(sample)
        original_ids.append(identity)
    prepare_speaker_references({**dataset, "csv_path": str(root / "test.csv")}, samples,
                               {"speaker": {"spksim": True}, "text": {"wer": True}})
    enrollments = _jsonl(root / "enrollment.jsonl", "enrollment_id")
    for sample in samples:
        for reference in sample["speaker_references"]:
            enrollment = reference["enrollment"]
            if (enrollment is None or not reference["transcript"]
                    or enrollment["waveform_sha256"] != enrollments[enrollment["enrollment_id"]]["waveform_sha256"]):
                raise ValueError(f"恢复标注缺少文本或注册音频的内容身份不一致：{sample['sample_id']}")
    for identity, sample in zip(original_ids, samples):
        source_id = sample["sample_id"]
        if "proof_run" not in options:
            paths = annotations[source_id]["target_paths_by_type"][state["evaluation_target_type"]]
            for speaker, prior in zip(sample["target_indices"], historical[identity]["audio_files"]):
                if audio_identity(root / paths[speaker], 0)["waveform_sha256"] != prior["waveform_sha256"]:
                    raise ValueError(f"保留数据集的历史目标波形不一致：{identity}/{speaker}")
        sample["sample_id"] = identity
    proof = _proof_transcripts(options, state, samples) if "proof_run" in options else {}
    if "enrollment_reference_root" in options:
        _verify_enrollments(root, Path(options["enrollment_reference_root"]).expanduser().resolve(strict=True), samples)
    proof.update({str(root / name): file_sha256(root / name) for name in ("annotations.jsonl", "enrollment.jsonl")})
    state["supplemental_reference_inputs"] = {"annotation_root": str(root), "samples": len(samples),
        "reference_only": True, "proof_sha256": proof,
        "enrollment_reference_root": options.get("enrollment_reference_root")}
    # 评分只读取预测；保留原数据配置和输入 SHA 作为历史来源。
    indexed = _predictions(directory, samples)
    return info, state, dataset, samples, indexed
