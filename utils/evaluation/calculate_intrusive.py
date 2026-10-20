# Copyright (c) 2024 urgent2024_challenge.
# Licensed under the Apache License, Version 2.0.

import logging
from pathlib import Path
import librosa
import numpy as np
import soundfile as sf
from pesq import PesqError, pesq  # PESQ 评价工具
from pystoi import stoi  # STOI/ESTOI 工具
from p_tqdm import p_map  # 并行处理工具，带 tqdm 进度条
from tqdm import tqdm  # 进度条工具

# 定义要计算的语音质量指标
METRICS = (
    "SDR",
    "SISNR",
    "PESQ",
    "ESTOI",
    )


# 定义各种评价指标函数
def estoi_metric(ref, inf, fs=16000):
    """
    计算 Extended Short-Time Objective Intelligibility (ESTOI) 指标

    Args:
        ref (np.ndarray): 参考信号（纯净语音），形状 (time,)
        inf (np.ndarray): 增强信号，形状 (time,)
        fs (int): 采样率 (Hz)，默认为 16kHz
    Returns:
        estoi (float): ESTOI 分数，范围 [0, 1]
    """
    return stoi(ref, inf, fs_sig=fs, extended=True)


def pesq_metric(ref, inf, fs=8000):
    """
    计算 Perceptual Evaluation of Speech Quality (PESQ) 指标

    Args:
        ref (np.ndarray): 参考信号
        inf (np.ndarray): 增强信号
        fs (int): 采样率 (Hz)
    Returns:
        pesq (float): PESQ 分数，范围 [-0.5, 4.5]
    """
    assert ref.shape == inf.shape  # 确保两段语音长度相同

    # 根据采样率选择 PESQ 模式
    if fs == 8000:
        mode = "nb"  # 窄带
    elif fs == 16000:
        mode = "wb"  # 宽带
    elif fs > 16000:
        mode = "wb"
        # 如果采样率更高，则重采样到 16kHz
        ref = librosa.resample(ref, orig_sr=fs, target_sr=16000)
        inf = librosa.resample(inf, orig_sr=fs, target_sr=16000)
        fs = 16000
    else:
        raise ValueError(
            f"采样率必须是 8000 或 >=16000，用于 PESQ 评估，但得到 {fs}"
        )

    pesq_score = pesq(
        fs,
        ref,
        inf,
        mode=mode,
        on_error=PesqError.RETURN_VALUES,  # 出错时返回特殊值
    )

    if pesq_score == PesqError.NO_UTTERANCES_DETECTED:
        logging.warning("[PESQ] 错误：未检测到语音，跳过此样本。")
    else:
        return pesq_score


def sisnr_metric(ref, inf):
    """
    计算 Scale-Invariant Signal-to-Noise Ratio (SI-SNR)。
    """
    # 去均值
    inf = inf - inf.mean()
    ref = ref - ref.mean()

    # 计算投影系数
    a = np.sum(inf * ref) / np.sum(ref ** 2 + 1e-8)
    e_tagt = a * ref  # 投影后的目标分量
    e_res = inf - e_tagt  # 残差分量

    return 10 * np.log10((np.sum(e_tagt ** 2) + 1e-8) / (np.sum(e_res ** 2) + 1e-8))


def sdr_metric(ref, inf):
    """
    计算 Signal-to-Distortion Ratio (SDR)。
    """
    # 去均值
    inf = inf - inf.mean()
    ref = ref - ref.mean()
    e_tagt = ref  # 目标分量直接取参考信号
    e_res = inf - e_tagt  # 误差

    return 10 * np.log10((np.sum(e_tagt ** 2) + 1e-8) / (np.sum(e_res ** 2) + 1e-8))


def process_one_pair(data_pair):
    """
    处理一对 (参考语音, 增强语音)，计算所有指标
    """
    uid, ref_path, inf_path = data_pair

    # 读取音频
    ref, fs = sf.read(ref_path, dtype="float32")
    inf, fs2 = sf.read(inf_path, dtype="float32")

    # 如果是多通道，只保留第一个通道
    if inf.ndim > 1:
        inf = inf[:, 0]

    # 检查采样率和长度
    assert fs == fs2, (fs, fs2)
    assert ref.shape == inf.shape, (ref.shape, inf.shape)

    scores = {}
    for metric in METRICS:
        if metric == "PESQ":
            pesq_score = pesq_metric(ref, inf, fs=fs)
            scores[metric] = pesq_score if pesq_score is not None else np.nan
        elif metric == "ESTOI":
            scores[metric] = estoi_metric(ref, inf, fs=fs)
        elif metric == "SISNR":
            scores[metric] = sisnr_metric(ref, inf)
        elif metric == "SDR":
            scores[metric] = sdr_metric(ref, inf)
        else:
            raise NotImplementedError(metric)

    return uid, scores


# 主函数
def main(args):
    # 读取参考语音路径表
    refs = {}
    with open(args.ref_scp, "r") as f:
        for line in f:
            uid, audio_path = line.strip().split()
            refs[uid] = audio_path  # uid -> 参考语音路径

    # 读取增强语音路径表，形成 (uid, ref, inf) 三元组
    data_pairs = []
    with open(args.inf_scp, "r") as f:
        for line in f:
            uid, audio_path = line.strip().split()
            data_pairs.append((uid, refs[uid], audio_path))

    ret = []

    # 单线程处理
    # for data_pair in tqdm(data_pairs):
    #     tmp = process_one_pair(data_pair)
    #     ret.append(tmp)

    # 多线程处理
    ret = p_map(
        process_one_pair,  # 处理函数
        data_pairs,  # 输入数据
        num_cpus=args.nj,  # 使用 CPU 数量
    )

    # 创建输出目录
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    # 为每个指标准备写文件句柄
    writers = {metric: (outdir / f"{metric}.scp").open("w") for metric in METRICS}

    # 写每个样本的评分
    for uid, score in ret:
        for metric, value in score.items():
            writers[metric].write(f"{uid} {value}\n")

    # 关闭文件句柄
    for metric in METRICS:
        writers[metric].close()

    # 计算整体平均分数，并写入 RESULTS.txt
    with (outdir / "RESULTS.txt").open("w") as f:
        for metric in METRICS:
            mean_score = np.nanmean([score[metric] for uid, score in ret])
            f.write(f"{metric}: {mean_score:.4f}\n")

    # print(f"整体评估结果已写入 {outdir / 'RESULTS.txt'}", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ref_scp",
        type=str,
        required=True,
        help="包含参考语音的 scp 文件路径",
    )
    parser.add_argument(
        "--inf_scp",
        type=str,
        required=True,
        help="包含增强语音的 scp 文件路径",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="用于写入指标的输出目录路径",
    )
    parser.add_argument(
        "--nj",
        type=int,
        default=8,
        help="并行计算单元数量",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=1000,
        help="process_map 中使用的块大小",
    )
    args = parser.parse_args()

    main(args)
