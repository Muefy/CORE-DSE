"""批量计算音频的 DNSMOS 指标，支持任务分片并输出逐条及平均分数。"""

# Copyright (c) 2024 urgent2024_challenge.
# Licensed under the Apache License, Version 2.0.

from distutils.util import (
    strtobool,
)
from pathlib import Path

import numpy as np
import soundfile as sf
import librosa
import torch
from tqdm import tqdm

from espnet2.enh.layers.dnsmos import (
    DNSMOS_local,
)

METRICS = ("OVRL", "SIG", "BAK", "P808_MOS")
TARGET_FS = 16000


def str2bool(value: str) -> bool:
    """将命令行布尔字符串转换为布尔值。"""
    return bool(strtobool(value))


def dnsmos_metric(model, audio, fs=16000):
    """
    计算 DNSMOS 指标（深度学习 MOS 预测模型）

    Args:
        model (torch.nn.Module): DNSMOS 模型
        audio (np.ndarray): 单通道音频信号 (time,)
        fs (int): 输入音频的采样率

    Returns:
        dnsmos_score (dict): 一个字典，包含 DNSMOS 输出的各类分数，例如
            OVRL_raw, SIG_raw, BAK_raw, OVRL, SIG, BAK, P808_MOS
    """
    if fs != TARGET_FS:
        audio = librosa.resample(audio, orig_sr=fs, target_sr=TARGET_FS)
        fs = TARGET_FS

    with torch.no_grad():
        dnsmos_score = model(audio, fs)

    dnsmos_score = {k: v.item() for k, v in dnsmos_score.items()}

    return dnsmos_score


def main(args):
    """处理当前任务分片的音频，保存 DNSMOS 逐条分数与均值。"""
    data_pairs = []
    with open(args.inf_scp, "r") as f:
        for line in f:
            uid, audio_path = line.strip().split()
            data_pairs.append((uid, audio_path))

    size = len(data_pairs)
    assert 1 <= args.job <= args.nsplits <= size

    # 按任务编号分片，最后一个任务包含剩余样本。
    interval = size // args.nsplits
    start = (args.job - 1) * interval
    end = size if args.job == args.nsplits else start + interval
    data_pairs = data_pairs[start:end]

    print(
        f"[Job {args.job}/{args.nsplits}] Processing ({len(data_pairs)}/{size}) samples",
        flush=True,
    )

    suffix = "" if args.nsplits == args.job == 1 else f".{args.job}"

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    writers = {
        metric: (outdir / f"{metric}{suffix}.scp").open("w") for metric in METRICS
    }

    if not Path(args.primary_model).exists():
        raise ValueError(
            f"The primary model '{args.primary_model}' doesn't exist."
            " You can download the model from https://github.com/microsoft/"
            "DNS-Challenge/tree/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx"
        )
    if not Path(args.p808_model).exists():
        raise ValueError(
            f"The P808 model '{args.p808_model}' doesn't exist."
            " You can download the model from https://github.com/microsoft/"
            "DNS-Challenge/tree/master/DNSMOS/DNSMOS/model_v8.onnx"
        )

    use_gpu = True if "cuda" in args.device else False

    model = DNSMOS_local(
        args.primary_model,
        args.p808_model,
        use_gpu=use_gpu,
        convert_to_torch=args.convert_to_torch,
    )

    ret = []
    for uid, inf_audio in tqdm(data_pairs):
        _, score = process_one_pair((uid, inf_audio), model=model)
        ret.append((uid, score))

        for metric, value in score.items():
            writers[metric].write(f"{uid} {value}\n")

    for metric in METRICS:
        writers[metric].close()

    if args.nsplits == args.job == 1:
        with (outdir / "RESULTS.txt").open("w") as f:
            for metric in METRICS:
                mean_score = np.nanmean([score[metric] for uid, score in ret])
                f.write(f"{metric}: {mean_score:.4f}\n")
        print(
            f"Overall results have been written in {outdir / 'RESULTS.txt'}", flush=True
        )


def process_one_pair(data_pair, model=None):
    """
    处理单个音频文件，计算 DNSMOS 分数
    Args:
        data_pair (tuple): (uid, 音频路径)
        model: DNSMOS 模型
    Returns:
        uid, scores (dict)
    """
    uid, inf_path = data_pair

    inf, fs = sf.read(inf_path, dtype="float32")

    if inf.ndim > 1:
        inf = inf[:, 0]

    scores_all = dnsmos_metric(model, inf, fs=fs)

    scores = {}
    for metric in METRICS:
        scores[metric] = scores_all[metric]

    return uid, scores


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inf_scp",
        type=str,
        required=True,
        help="Path to the scp file containing enhanced signals",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Path to the output directory for writing metrics",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device for running DNSMOS calculation",
    )
    parser.add_argument(
        "--nsplits",
        type=int,
        default=1,
        help="Total number of computing nodes to speed up evaluation",
    )
    parser.add_argument(
        "--job",
        type=int,
        default=1,
        help="Index of the current node (starting from 1)",
    )

    group = parser.add_argument_group("DNSMOS related")
    group.add_argument(
        "--convert_to_torch",
        type=str2bool,
        default=False,
        help="Convert onnx to PyTorch by using onnx2torch",
    )
    group.add_argument(
        "--primary_model",
        type=str,
        default="./DNSMOS/sig_bak_ovr.onnx",
        help="Path to the primary DNSMOS model.",
    )
    group.add_argument(
        "--p808_model",
        type=str,
        default="./DNSMOS/model_v8.onnx",
        help="Path to the p808 model.",
    )
    args = parser.parse_args()

    main(args)
