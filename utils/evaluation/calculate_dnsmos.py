# Copyright (c) 2024 urgent2024_challenge.
# Licensed under the Apache License, Version 2.0.

from distutils.util import (
    strtobool,
)  # 工具函数，用于把字符串转换为布尔值（比如 "true" -> True）
from pathlib import Path  # 更方便的文件/路径操作类

import numpy as np
import soundfile as sf  # 读写音频文件
import librosa  # 常用的音频处理库
import torch
from tqdm import tqdm  # 显示进度条

from espnet2.enh.layers.dnsmos import (
    DNSMOS_local,
)  # DNSMOS 模型的本地封装（ESPnet 提供）

# 需要计算的指标名称
METRICS = ("OVRL", "SIG", "BAK", "P808_MOS")
TARGET_FS = 16000  # 统一的采样率（Hz）


def str2bool(value: str) -> bool:
    """把字符串转成布尔值，比如 'true' -> True, 'false' -> False"""
    return bool(strtobool(value))


################################################################
# 定义 DNSMOS 指标计算函数
################################################################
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
    # 如果采样率不是 16kHz，则统一重采样到 16kHz
    if fs != TARGET_FS:
        audio = librosa.resample(audio, orig_sr=fs, target_sr=TARGET_FS)
        fs = TARGET_FS

    # 禁用梯度计算，加快推理速度并节省显存
    with torch.no_grad():
        dnsmos_score = model(audio, fs)  # 前向推理，得到 DNSMOS 分数

    # 把 tensor 转换为 Python float，存到字典里
    dnsmos_score = {k: v.item() for k, v in dnsmos_score.items()}

    return dnsmos_score


################################################################
# 主程序入口
################################################################
def main(args):
    # 读取 inf.scp 文件，得到增强语音路径 (uid, path) 列表
    data_pairs = []
    with open(args.inf_scp, "r") as f:
        for line in f:
            uid, audio_path = line.strip().split()  # 每行格式: "uid 路径"
            data_pairs.append((uid, audio_path))

    size = len(data_pairs)
    # 确保任务切分参数合理：job ∈ [1, nsplits]，且样本数量足够
    assert 1 <= args.job <= args.nsplits <= size

    # 按照任务总数 nsplits，把样本均匀分配到不同的 job 上
    interval = size // args.nsplits
    start = (args.job - 1) * interval
    end = size if args.job == args.nsplits else start + interval
    data_pairs = data_pairs[start:end]

    print(
        f"[Job {args.job}/{args.nsplits}] Processing ({len(data_pairs)}/{size}) samples",
        flush=True,
    )

    # 如果只有一个任务，就不加后缀，否则在输出文件名加上 .jobID
    suffix = "" if args.nsplits == args.job == 1 else f".{args.job}"

    # 创建输出目录
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    # 为每个指标建立一个写文件（保存每个样本的分数）
    writers = {
        metric: (outdir / f"{metric}{suffix}.scp").open("w") for metric in METRICS
    }

    # 检查模型文件是否存在，否则报错并提示下载地址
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

    # 判断是否使用 GPU
    use_gpu = True if "cuda" in args.device else False

    # 初始化 DNSMOS 模型
    model = DNSMOS_local(
        args.primary_model,
        args.p808_model,
        use_gpu=use_gpu,
        convert_to_torch=args.convert_to_torch,
    )

    # 遍历样本，逐个计算分数
    ret = []
    for uid, inf_audio in tqdm(data_pairs):
        _, score = process_one_pair((uid, inf_audio), model=model)
        ret.append((uid, score))

        # 把每个指标写入对应文件
        for metric, value in score.items():
            writers[metric].write(f"{uid} {value}\n")

    # 关闭文件
    for metric in METRICS:
        writers[metric].close()

    # 如果任务只有 1 个，计算平均分并写到 RESULTS.txt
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

    # 读取音频文件
    inf, fs = sf.read(inf_path, dtype="float32")

    # 如果是多通道，只保留第一个通道
    if inf.ndim > 1:
        inf = inf[:, 0]

    # 计算 DNSMOS 分数
    scores_all = dnsmos_metric(model, inf, fs=fs)

    # 只保留关心的几个指标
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
