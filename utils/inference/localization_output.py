"""三维定位的整条音频推理与逐帧结果存档，所有槽位随同一条混音一次写出。"""

import csv
import os
from pathlib import Path

import numpy as np
import torch

from utils.inference.inference_data import file_sha256
from utils.inference.inference_output import write_csv
from utils.inference.localization_decoder import to_array_doa


FIELDS = ("sample_id", "mixture_path", "sample_rate", "num_samples", "num_frames", "max_sources",
          "head", "prediction_path", "sha256", "save_raw_predictions", "save_spatial_features")


@torch.inference_mode()
def localize_sample(model, decoder, mixture, sample, device, folder, stem, output):
    """将 [C,N] 适配为 [1,N,C]，保留所有有效帧和槽位，不依赖真实人数或方向。"""
    samples = mixture.shape[1]
    pool = model.time_pool
    frames = (1 + samples // model.hop_length) // pool
    if samples <= model.n_fft // 2 or not frames:
        raise ValueError(f"{sample['sample_id']} 录音过短，无法组成一帧定位输出（{samples} 个采样点）")
    features = {}
    handle = None
    if output["save_spatial_features"]:
        def save_features(module, inputs):
            """记录主干输出到当前方向头的输入，保留池化后的完整频带与时间维。"""
            features["spatial_features"] = inputs[0][0].float().cpu().numpy()

        layer = model.frequency_inverse if model.head == "dpipd" else model.projection
        handle = layer.register_forward_pre_hook(save_features)
    try:
        prediction = model(torch.from_numpy(mixture.T).unsqueeze(0).to(device))
    finally:
        if handle is not None:
            handle.remove()
    if prediction.shape[:3] != (1, frames, model.max_sources) or not torch.isfinite(prediction).all():
        raise ValueError(f"{sample['sample_id']} 定位输出的帧数、槽数或数值不合法")
    if output["save_raw_predictions"]:
        features["raw_predictions"] = prediction[0].float().cpu().numpy()
    angles, detected, residual, empty = decoder(prediction)
    if not torch.isfinite(residual).all() or not torch.isfinite(empty).all():
        raise ValueError(f"{sample['sample_id']} 方向匹配残差含非有限值")
    azimuth, elevation = to_array_doa(angles[0]).cpu().numpy().transpose(2, 0, 1)
    # center=True 的 STFT 时标对应窗中心，定位帧取每个完整池化组的中心时刻。
    times = (np.arange(frames) * pool + (pool - 1) / 2) * model.hop_length / model.sample_rate
    path = Path("predictions") / f"{stem}.npz"
    (folder / path.parent).mkdir(parents=True, exist_ok=True)
    np.savez(
        folder / path, sample_id=sample["sample_id"], head=model.head,
        coordinate_system="SimMC +Y to +X, azimuth [0,360), elevation folded [0,90]",
        frame_time_s=times, slot_id=np.arange(model.max_sources),
        azimuth_deg=azimuth, elevation_deg=elevation, detected=detected[0].cpu().numpy(),
        matching_residual=residual[0].cpu().numpy(), empty_residual=empty[0].cpu().numpy(),
        elevation_range_deg=decoder.elevation_range_deg, presence_mse=decoder.presence_mse, **features,
    )
    return {"sample_id": sample["sample_id"], "mixture_path": sample["mixture_path"],
            "sample_rate": model.sample_rate, "num_samples": samples, "num_frames": frames,
            "max_sources": model.max_sources, "head": model.head, "prediction_path": path.as_posix(),
            "sha256": file_sha256(folder / path), **output}


def read_localization_predictions(manifest, samples):
    """核对定位清单与每份 NPZ 的内容身份，拒绝遗漏、重复、越界或被修改的结果。"""
    manifest = Path(manifest)
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"定位清单字段不一致：{manifest}")
        rows = list(reader)
    indexed = {row["sample_id"]: row for row in rows}
    if not rows or len(indexed) != len(rows) or set(indexed) != {item["sample_id"] for item in samples}:
        raise ValueError(f"定位清单与样本编号不一致：{manifest}")
    for sample in samples:
        row = indexed[sample["sample_id"]]
        path = (manifest.parent / row["prediction_path"]).resolve()
        if path.parent != manifest.parent.resolve() / "predictions" or path.suffix != ".npz":
            raise ValueError(f"定位结果路径越界：{path}")
        if (int(row["num_samples"]) != sample["num_samples"] or int(row["sample_rate"]) != sample["sample_rate"]
                or file_sha256(path) != row["sha256"]):
            raise ValueError(f"定位结果与输入或校验值不符：{path}")
    return indexed


def publish_localization(staged, destination, rows, samples):
    """整组预测校验完毕后再发布，跨卡结果按测试索引顺序排列。"""
    order = {item["sample_id"]: index for index, item in enumerate(samples)}
    rows.sort(key=lambda item: order[item["sample_id"]])
    manifest = staged / "outputs.csv"
    write_csv(manifest, rows, FIELDS)
    indexed = read_localization_predictions(manifest, samples)
    backup = staged.with_name(".previous_output")
    if destination.exists():
        if destination.is_symlink() or not (destination / "outputs.csv").is_file():
            raise ValueError(f"拒绝替换非本次模型输出目录：{destination}")
        os.replace(destination, backup)
    try:
        os.replace(staged, destination)
    except OSError:
        if backup.exists():
            os.replace(backup, destination)
        raise
    return indexed
