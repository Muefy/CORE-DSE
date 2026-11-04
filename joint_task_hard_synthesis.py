# -*- coding: utf-8 -*-
import os
import csv
import math
import random
import multiprocessing
from pathlib import Path
from itertools import product

import numpy as np
import soundfile as sf
import pyroomacoustics as pra
from scipy import signal
from tqdm import tqdm


CONFIG = {
    # =========================
    # LibriSpeech 数据路径
    # =========================
    "librispeech_root": "/data/ssd1/wentao.hua/DataSet/LibriSpeech",

    "train_clean_100_root": "/data/ssd1/wentao.hua/DataSet/LibriSpeech/train-clean-100",
    "train_clean_360_root": "/data/ssd1/wentao.hua/DataSet/LibriSpeech/train-clean-360",
    "valid_root": "/data/ssd1/wentao.hua/DataSet/LibriSpeech/dev-clean",
    "test_root": "/data/ssd1/wentao.hua/DataSet/LibriSpeech/test-clean",

    "train_clean_100_csv": "/data/ssd1/wentao.hua/DataSet/LibriSpeech/metadata/LibriSpeech/train-clean-100.csv",
    "train_clean_360_csv": "/data/ssd1/wentao.hua/DataSet/LibriSpeech/metadata/LibriSpeech/train-clean-360.csv",
    "valid_csv": "/data/ssd1/wentao.hua/DataSet/LibriSpeech/metadata/LibriSpeech/dev-clean.csv",
    "test_csv": "/data/ssd1/wentao.hua/DataSet/LibriSpeech/metadata/LibriSpeech/test-clean.csv",

    # DNS3 噪声数据路径
    "noise_root": "/data/ssd1/wentao.hua/DataSet/DNS3_Noise",

    # 输出路径
    "save_root": "/data/hdd0/wentao.hua/DataSets/Joint_Task_Hard",

    # 音频参数
    "fs": 16000,
    "duration": 10.0,

    # 合成的数据集数量
    "train_num": 60000,
    "valid_num": 1000,
    "test_num": 1000,

    # =========================
    # 信噪比设置
    # 噪声信噪比:
    #   20log10(||target_full_mic0|| / ||scaled_noise_full_mic0||)
    # 干扰说话人信噪比:
    #   20log10(||target_full_mic0|| / ||scaled_interferer_full_mic0||)
    # =========================
    "noise_snr_range": [-10.0, 5.0],
    "interferer_sir_range": [-5.0, 5.0],

    # =========================
    # 房间与 RIR 参数
    # =========================
    "rt60_range": [0.1, 0.4],
    "room_dim_range": ((3.0, 10.0), (3.0, 10.0), (2.5, 3.0)),
    "min_dist_to_wall": 0.5,
    "src_distance_range": [0.5, 3.0],

    "trim_rir_peak": True,
    "early_rir_ms": 50,

    "max_trials": 25,
    "inner_trials": 25,
    "sample_max_retries": 10,

    # 6 麦克风均匀圆阵，半径 3.6 cm
    "num_mics": 6,
    "array_radius": 0.036,

    # 初始幅度缩放
    "amp": [0.01, 0.51],

    # =========================
    # 说话人数量及其比例(1-4个说话人，数据均匀)
    # 球坐标定义：
    #   phi   : 水平面方位角，沿用原脚本 atan2(dx, dy)
    #   theta : 相对阵列所在平面的俯仰角，theta=0 表示阵列所在平面
    # =========================
    "speaker_count_choices": [1, 2, 3, 4],
    "speaker_count_probs": [0.25, 0.25, 0.25, 0.25],
    "speaker_theta_range_deg": [-45.0, 45.0],
    "speaker_min_angle_sep_deg": 10.0,

    # 10% 样本使用扩散噪声；其余默认使用点源噪声。
    "diffuse_noise_prob": 0.10,
    "sound_speed": 343.0,

    # 并行与随机种子
    "n_jobs": 48,
    "seed": 0,
}


_WORKER_CONTEXT = {}


def read_librispeech_csv(csv_path):
    """
    读取 LibriSpeech metadata csv。
    需要字段:
        speaker_ID, subset, origin_path
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise RuntimeError(f"CSV 不存在: {csv_path}")

    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = ["speaker_ID", "subset", "origin_path"]
        for key in required:
            if key not in reader.fieldnames:
                raise RuntimeError(f"CSV 缺少字段 {key}: {csv_path}")

        for row in reader:
            speaker_id = row["speaker_ID"].strip()
            subset = row["subset"].strip()
            origin_path = row["origin_path"].strip()

            if not speaker_id or not subset or not origin_path:
                continue

            rows.append(
                {
                    "speaker_id": speaker_id,
                    "subset": subset,
                    "origin_path": origin_path,
                }
            )

    return rows


def build_speaker_to_files_from_csv(
    csv_rows,
    librispeech_root,
    expected_subset=None,
):
    """
    只根据 csv 中的 origin_path 构造 speaker -> files 映射。
    不遍历 LibriSpeech 文件夹。
    """
    librispeech_root = Path(librispeech_root)
    speaker_to_files = {}

    for row in csv_rows:
        subset = row["subset"]
        if expected_subset is not None and subset != expected_subset:
            continue

        rel_path = row["origin_path"]
        candidate_paths = [librispeech_root / rel_path]

        # 兼容极少数 csv 中 origin_path 不带 subset 前缀的情况。
        if expected_subset is not None and not rel_path.startswith(expected_subset + "/"):
            candidate_paths.append(librispeech_root / expected_subset / rel_path)

        abs_path = None
        for p in candidate_paths:
            if p.exists():
                abs_path = p
                break

        if abs_path is None:
            continue

        if abs_path.suffix.lower() != ".flac":
            continue

        speaker_id = row["speaker_id"]
        speaker_to_files.setdefault(speaker_id, []).append(str(abs_path))

    for spk in speaker_to_files:
        speaker_to_files[spk].sort()

    return speaker_to_files


def merge_speaker_to_files(dict_list):
    merged = {}
    for d in dict_list:
        for spk, files in d.items():
            merged.setdefault(spk, []).extend(files)

    for spk in merged:
        merged[spk] = sorted(set(merged[spk]))

    return merged


def prepare_train_speaker_index(config):
    rows_100 = read_librispeech_csv(config["train_clean_100_csv"])
    rows_360 = read_librispeech_csv(config["train_clean_360_csv"])

    spk_100 = build_speaker_to_files_from_csv(
        csv_rows=rows_100,
        librispeech_root=config["librispeech_root"],
        expected_subset="train-clean-100",
    )
    spk_360 = build_speaker_to_files_from_csv(
        csv_rows=rows_360,
        librispeech_root=config["librispeech_root"],
        expected_subset="train-clean-360",
    )

    speaker_to_files = merge_speaker_to_files([spk_100, spk_360])
    speaker_ids = sorted(speaker_to_files.keys())
    total_utts = sum(len(v) for v in speaker_to_files.values())

    if len(speaker_ids) < 4:
        raise RuntimeError("训练集有效说话人数不足 4，无法构造最多 4 说话人的样本。")

    print(
        f"[train] speaker数={len(speaker_ids)}, utterance数={total_utts}, "
        f"包含 train-clean-100 + train-clean-360"
    )

    return speaker_ids, speaker_to_files


def prepare_single_split_speaker_index(split_name, csv_path, expected_subset, config):
    rows = read_librispeech_csv(csv_path)
    speaker_to_files = build_speaker_to_files_from_csv(
        csv_rows=rows,
        librispeech_root=config["librispeech_root"],
        expected_subset=expected_subset,
    )

    speaker_ids = sorted(speaker_to_files.keys())
    total_utts = sum(len(v) for v in speaker_to_files.values())

    print(
        f"[{split_name}] speaker数={len(speaker_ids)}, utterance数={total_utts}, "
        f"subset={expected_subset}"
    )

    return speaker_ids, speaker_to_files


def find_noise_files(noise_root):
    noise_root = Path(noise_root)
    if not noise_root.exists():
        raise RuntimeError(f"noise_root 不存在: {noise_root}")

    files = [str(p) for p in noise_root.rglob("*.wav")]
    files.sort()

    if len(files) == 0:
        raise RuntimeError(f"未找到 DNS3 noise wav 文件: {noise_root}")

    print(f"[noise] wav 文件数={len(files)}")
    return files


def read_audio_mono(path, target_fs):
    audio, fs = sf.read(path, dtype="float32")

    if fs != target_fs:
        raise ValueError(f"采样率不匹配: {path}, got {fs}, expected {target_fs}")

    if audio.ndim == 2:
        audio = audio[:, 0]

    audio = audio.astype(np.float32)

    if len(audio) == 0:
        raise ValueError(f"空音频: {path}")

    return audio


def random_crop_or_pad(audio, target_len, rng):
    if len(audio) >= target_len:
        start = rng.randint(0, len(audio) - target_len + 1)
        return audio[start:start + target_len].astype(np.float32)

    pad_len = target_len - len(audio)
    return np.pad(audio, (0, pad_len), mode="constant").astype(np.float32)


def sample_num_speakers(config, rng):
    """
    采样总说话人数量，包括 target 和 interferers。

    概率:
        P(1/2/3/4 speakers) = 1/4 each
    """
    return int(
        rng.choice(
            config["speaker_count_choices"],
            p=config["speaker_count_probs"],
        )
    )


def sample_k_different_speakers(speaker_ids, k, rng):
    """
    从 speaker_ids 中无放回采样 k 个说话人。
    第 0 个作为 target，其余作为 interferers。
    """
    spks = rng.choice(speaker_ids, size=k, replace=False)
    return [str(x) for x in spks]


def sample_same_speaker_concat(speaker_id, speaker_to_files, target_len, rng, fs):
    """
    从同一个 speaker_ID 的多条 utterance 中随机采样并拼接到 target_len。
    超过 target_len 后再随机裁剪连续片段。
    """
    file_list = speaker_to_files[speaker_id]
    if len(file_list) == 0:
        raise RuntimeError(f"speaker {speaker_id} 没有可用音频。")

    pieces = []
    total = 0
    max_piece_trials = 2000
    trials = 0

    while total < target_len and trials < max_piece_trials:
        trials += 1
        path = file_list[rng.randint(0, len(file_list))]
        audio = read_audio_mono(path, fs)

        if len(audio) == 0:
            continue

        pieces.append(audio)
        total += len(audio)

    if total < target_len:
        raise RuntimeError(f"speaker {speaker_id} 无法拼接到目标长度。")

    long_audio = np.concatenate(pieces, axis=0)

    if len(long_audio) == target_len:
        return long_audio.astype(np.float32)

    start = rng.randint(0, len(long_audio) - target_len + 1)
    return long_audio[start:start + target_len].astype(np.float32)


def add_pyreverb(signal_in, rir):
    """
    signal_in: [T]
    rir: [C, L] 或 [1, L]
    return: [C, T]
    """
    signal_in = signal_in[None, :]
    reverb = signal.fftconvolve(signal_in, rir, mode="full")
    reverb = reverb[:, : signal_in.shape[1]]
    return reverb.astype(np.float32)


def get_fixed_array_offsets(config):
    """
    6 麦克风均匀圆阵，半径 3.6 cm。
    坐标单位: meter。
    """
    offsets_mm = np.array(
        [
            [31.177, 18.000, 0.0],
            [31.177, -18.000, 0.0],
            [0.000, -36.000, 0.0],
            [-31.177, -18.000, 0.0],
            [-31.177, 18.000, 0.0],
            [0.000, 36.000, 0.0],
        ],
        dtype=np.float64,
    )
    return offsets_mm / 1000.0


def angular_distance_deg(a, b):
    """
    circular angular distance, unit: degree.
    返回范围 [0, 180]。
    """
    diff = abs((a - b + 180.0) % 360.0 - 180.0)
    return diff


def spherical_to_relative(distance, phi_rad, theta_rad):
    """
    球坐标 -> 相对阵列中心的笛卡尔坐标。

    phi:
        水平面方位角，沿用原脚本定义:
            x = r_xy * sin(phi)
            y = r_xy * cos(phi)

    theta:
        相对阵列所在平面的俯仰角。
        theta = 0 表示 z 与阵列中心相同。
    """
    r_xy = distance * math.cos(theta_rad)

    dx = r_xy * math.sin(phi_rad)
    dy = r_xy * math.cos(phi_rad)
    dz = distance * math.sin(theta_rad)

    return np.array([dx, dy, dz], dtype=np.float64)


def compute_spherical_doa_deg_from_relative(rel):
    """
    rel: [dx, dy, dz]

    return:
        (phi_deg, theta_deg)

    当前脚本主要在采样阶段已经保存 phi/theta；
    这个函数保留用于检查或后续扩展。
    """
    dx, dy, dz = float(rel[0]), float(rel[1]), float(rel[2])
    phi_rad = math.atan2(dx, dy)
    theta_rad = math.atan2(dz, math.sqrt(dx * dx + dy * dy))
    return math.degrees(phi_rad), math.degrees(theta_rad)


def speaker_angle_pair_ok(a, b, min_sep_deg):
    """
    a, b:
        (phi_deg, theta_deg)

    要求：
        方位角 phi 的 circular distance > min_sep_deg
        俯仰角 theta 的 absolute distance > min_sep_deg
    """
    phi_a, theta_a = a
    phi_b, theta_b = b

    phi_ok = angular_distance_deg(phi_a, phi_b) > min_sep_deg
    theta_ok = abs(theta_a - theta_b) > min_sep_deg

    return phi_ok and theta_ok


def sample_speaker_angles_deg(existing_angles, config, rng, max_trials=1000):
    """
    采样一个说话人的球坐标角度。

    说话人:
        phi   in [-180, 180)
        theta in [-45, 45]

    所有 target/interferer 之间满足:
        phi 间距 > 10 deg
        theta 间距 > 10 deg
    """
    theta_min, theta_max = config["speaker_theta_range_deg"]
    min_sep_deg = float(config["speaker_min_angle_sep_deg"])

    for _ in range(max_trials):
        phi_deg = rng.uniform(-180.0, 180.0)
        theta_deg = rng.uniform(theta_min, theta_max)

        candidate = (float(phi_deg), float(theta_deg))

        if all(
            speaker_angle_pair_ok(candidate, old, min_sep_deg)
            for old in existing_angles
        ):
            return candidate

    raise RuntimeError("无法采样满足最小 3D 角度间隔的说话人 DOA。")


def sample_noise_angles_full_space_deg(rng):
    """
    点源噪声在全空间随机分布。

    phi:
        [-180, 180)

    theta:
        [-90, 90]
        这里按 sin(theta) 均匀采样，使方向在球面上更接近均匀分布。
    """
    phi_deg = rng.uniform(-180.0, 180.0)

    u = rng.uniform(-1.0, 1.0)
    theta_rad = math.asin(u)
    theta_deg = math.degrees(theta_rad)

    return float(phi_deg), float(theta_deg)


def sample_room_and_positions(config, rng, num_speakers, include_noise_source):
    """
    采样矩形 ShoeBox 房间、阵列中心位置、动态数量的点源位置。

    source index:
        0: target speaker
        1 ... num_speakers-1: interferer speakers
        num_speakers: point-source noise, only if include_noise_source=True

    如果 include_noise_source=False，则噪声为扩散噪声，不给噪声添加点源位置。
    """
    room_dim_range = config["room_dim_range"]
    rt60_min, rt60_max = config["rt60_range"]
    min_dist_to_wall = float(config["min_dist_to_wall"])
    src_distance_range = config["src_distance_range"]

    mic_offsets = get_fixed_array_offsets(config)

    mic_x_min = float(np.min(mic_offsets[:, 0]))
    mic_x_max = float(np.max(mic_offsets[:, 0]))
    mic_y_min = float(np.min(mic_offsets[:, 1]))
    mic_y_max = float(np.max(mic_offsets[:, 1]))
    mic_z_min = float(np.min(mic_offsets[:, 2]))
    mic_z_max = float(np.max(mic_offsets[:, 2]))

    for _ in range(config["max_trials"]):
        room_dim = np.array(
            [
                rng.uniform(*room_dim_range[0]),
                rng.uniform(*room_dim_range[1]),
                rng.uniform(*room_dim_range[2]),
            ],
            dtype=np.float64,
        )

        # 与原脚本保持一致的 RT60 下界计算。
        volume = float(np.prod(room_dim))
        surface_area = 2.0 * (
            room_dim[0] * room_dim[1]
            + room_dim[0] * room_dim[2]
            + room_dim[1] * room_dim[2]
        )
        rt60_lower = 0.163 * volume / surface_area
        rt60_lower = max(rt60_lower, rt60_min)

        if rt60_lower > rt60_max:
            continue

        rt60 = rng.uniform(rt60_lower, rt60_max)

        for _inner in range(config["inner_trials"]):
            speaker_rels = []
            speaker_distances = []
            speaker_angles_deg = []

            # target + interferers
            for _s in range(num_speakers):
                distance = rng.uniform(*src_distance_range)

                phi_deg, theta_deg = sample_speaker_angles_deg(
                    existing_angles=speaker_angles_deg,
                    config=config,
                    rng=rng,
                )

                rel = spherical_to_relative(
                    distance=distance,
                    phi_rad=math.radians(phi_deg),
                    theta_rad=math.radians(theta_deg),
                )

                speaker_rels.append(rel)
                speaker_distances.append(float(distance))
                speaker_angles_deg.append((float(phi_deg), float(theta_deg)))

            noise_rel = None
            noise_distance = None
            noise_angle_deg = None

            if include_noise_source:
                noise_distance = rng.uniform(*src_distance_range)
                noise_phi_deg, noise_theta_deg = sample_noise_angles_full_space_deg(rng)

                noise_rel = spherical_to_relative(
                    distance=noise_distance,
                    phi_rad=math.radians(noise_phi_deg),
                    theta_rad=math.radians(noise_theta_deg),
                )

                noise_distance = float(noise_distance)
                noise_angle_deg = (float(noise_phi_deg), float(noise_theta_deg))

            rels = list(speaker_rels)
            if include_noise_source:
                rels.append(noise_rel)

            left_margin = max(
                [min_dist_to_wall - mic_x_min]
                + [min_dist_to_wall - rel[0] for rel in rels]
            )
            right_margin = max(
                [min_dist_to_wall + mic_x_max]
                + [min_dist_to_wall + rel[0] for rel in rels]
            )
            back_margin = max(
                [min_dist_to_wall - mic_y_min]
                + [min_dist_to_wall - rel[1] for rel in rels]
            )
            front_margin = max(
                [min_dist_to_wall + mic_y_max]
                + [min_dist_to_wall + rel[1] for rel in rels]
            )
            bottom_margin = max(
                [min_dist_to_wall - mic_z_min]
                + [min_dist_to_wall - rel[2] for rel in rels]
            )
            top_margin = max(
                [min_dist_to_wall + mic_z_max]
                + [min_dist_to_wall + rel[2] for rel in rels]
            )

            if room_dim[0] <= left_margin + right_margin:
                continue
            if room_dim[1] <= back_margin + front_margin:
                continue
            if room_dim[2] <= bottom_margin + top_margin:
                continue

            x_mic = rng.uniform(left_margin, room_dim[0] - right_margin)
            y_mic = rng.uniform(back_margin, room_dim[1] - front_margin)

            # 尽量保留原脚本中阵列高度约 0.8m 到 2.0m 的设定，
            # 同时满足所有 3D 声源和麦克风不出界。
            z_low = max(bottom_margin, 0.8)
            z_high = min(room_dim[2] - top_margin, 2.0)

            if z_high <= z_low:
                continue

            z_mic = rng.uniform(z_low, z_high)
            mic_center = np.array([x_mic, y_mic, z_mic], dtype=np.float64)

            mic_xyz = np.stack(
                [
                    x_mic + mic_offsets[:, 0],
                    y_mic + mic_offsets[:, 1],
                    z_mic + mic_offsets[:, 2],
                ],
                axis=1,
            ).astype(np.float64)  # [6, 3]

            speaker_xyz = np.stack(
                [mic_center + rel for rel in speaker_rels],
                axis=0,
            ).astype(np.float64)  # [num_speakers, 3]

            if include_noise_source:
                noise_xyz = (mic_center + noise_rel)[None, :]
                src_xyz = np.concatenate([speaker_xyz, noise_xyz], axis=0)
            else:
                src_xyz = speaker_xyz

            mic_ok = (
                np.all(mic_xyz[:, 0] > 0.0)
                and np.all(mic_xyz[:, 0] < room_dim[0])
                and np.all(mic_xyz[:, 1] > 0.0)
                and np.all(mic_xyz[:, 1] < room_dim[1])
                and np.all(mic_xyz[:, 2] > 0.0)
                and np.all(mic_xyz[:, 2] < room_dim[2])
            )
            src_ok = (
                np.all(src_xyz[:, 0] > 0.0)
                and np.all(src_xyz[:, 0] < room_dim[0])
                and np.all(src_xyz[:, 1] > 0.0)
                and np.all(src_xyz[:, 1] < room_dim[1])
                and np.all(src_xyz[:, 2] > 0.0)
                and np.all(src_xyz[:, 2] < room_dim[2])
            )

            if not (mic_ok and src_ok):
                continue

            info = {
                "room_shape": "rect",
                "room_dim_x_m": float(room_dim[0]),
                "room_dim_y_m": float(room_dim[1]),
                "room_dim_z_m": float(room_dim[2]),
                "rt60_s": float(rt60),

                "num_speakers": int(num_speakers),

                "target_doa_sph_deg": speaker_angles_deg[0],
                "target_distance_m": speaker_distances[0],

                "interferer_doa_sph_deg": speaker_angles_deg[1:],
                "interferer_distance_m": speaker_distances[1:],
            }

            if include_noise_source:
                info["noise_doa_sph_deg"] = noise_angle_deg
                info["noise_distance_m"] = noise_distance
            else:
                info["noise_doa_sph_deg"] = None
                info["noise_distance_m"] = None

            return room_dim, rt60, mic_xyz, src_xyz, info

    raise RuntimeError("房间和声源位置采样失败。")


def get_rir(config, rng, num_speakers, include_noise_source):
    """
    生成 RIR。

    如果 include_noise_source=True:
        rir shape: [6, num_speakers + 1, L]
        最后一个 source 是点源噪声。

    如果 include_noise_source=False:
        rir shape: [6, num_speakers, L]
        噪声后续用扩散声场相干矩阵生成，不走噪声 RIR。
    """
    fs = int(config["fs"])
    num_mics = int(config["num_mics"])
    num_sources = int(num_speakers) + int(include_noise_source)

    for _ in range(config["max_trials"]):
        try:
            room_dim, rt60, mic_xyz, src_xyz, info = sample_room_and_positions(
                config=config,
                rng=rng,
                num_speakers=num_speakers,
                include_noise_source=include_noise_source,
            )

            e_absorption, max_order = pra.inverse_sabine(
                rt60,
                room_dim.tolist(),
            )

            room = pra.ShoeBox(
                room_dim.tolist(),
                fs=fs,
                materials=pra.Material(e_absorption),
                max_order=max_order,
            )

            mic_coordinates_xyz = np.ascontiguousarray(
                mic_xyz.T,
                dtype=np.float64,
            )  # [3, 6]

            mic_array = pra.MicrophoneArray(mic_coordinates_xyz, fs)
            room.add_microphone_array(mic_array)

            for s in range(num_sources):
                room.add_source(src_xyz[s])

            room.compute_rir()
            ret = room.rir

            if len(ret) != num_mics:
                continue
            if any(len(ret[m]) != num_sources for m in range(num_mics)):
                continue

            min_len = min(
                len(ret[m][s])
                for m, s in product(range(num_mics), range(num_sources))
            )

            if min_len <= 8:
                continue

            for m, s in product(range(num_mics), range(num_sources)):
                ret[m][s] = ret[m][s][:min_len]

            rir = np.array(ret, dtype=np.float32)  # [6, num_sources, L]

            if config["trim_rir_peak"]:
                max_index = np.argmax(np.abs(rir), axis=-1).min()
                rir = rir[:, :, max_index:]

            if rir.shape[-1] <= 8:
                continue

            return rir.astype(np.float32), info

        except Exception:
            continue

    raise RuntimeError("RIR 生成失败，请检查房间参数配置。")


def make_diffuse_noise_multichannel(noise, config, rng, eps=1e-8):
    """
    使用扩散声场相干矩阵，把单通道 noise 生成 num_mics 通道扩散噪声。

    理论相干函数：
        Gamma_ij(f) = sinc(2 * f * d_ij / c)

    注意 np.sinc(x) = sin(pi*x) / (pi*x)，因此这里的写法对应：
        sin(2*pi*f*d/c) / (2*pi*f*d/c)
    """
    fs = int(config["fs"])
    num_mics = int(config["num_mics"])
    c = float(config.get("sound_speed", 343.0))

    mic_offsets = get_fixed_array_offsets(config).astype(np.float64)

    # 麦克风间距矩阵 [C, C]
    mic_diff = mic_offsets[:, None, :] - mic_offsets[None, :, :]
    mic_dist = np.linalg.norm(mic_diff, axis=-1)

    nperseg = 512
    noverlap = 384

    freqs, times, Z0 = signal.stft(
        noise.astype(np.float64),
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap,
        boundary="zeros",
        padded=True,
    )

    # 用原始噪声 STFT 幅度谱，给每个通道随机相位，
    # 得到近似不相关的多通道噪声基底。
    mag = np.abs(Z0)
    phase = rng.uniform(
        0.0,
        2.0 * math.pi,
        size=(num_mics, len(freqs), len(times)),
    )

    Z_uncorr = mag[None, :, :] * np.exp(1j * phase)
    Z_diffuse = np.zeros_like(Z_uncorr, dtype=np.complex128)

    for fi, freq in enumerate(freqs):
        gamma = np.sinc(2.0 * freq * mic_dist / c)

        # 数值对称化，避免极小误差造成特征分解不稳定。
        gamma = 0.5 * (gamma + gamma.T)

        # 扩散声场相干矩阵理论上半正定；
        # 数值上可能有微小负特征值，直接截断到 0。
        vals, vecs = np.linalg.eigh(gamma)
        vals = np.maximum(vals, 0.0)

        sqrt_gamma = vecs @ np.diag(np.sqrt(vals + eps))
        Z_diffuse[:, fi, :] = sqrt_gamma @ Z_uncorr[:, fi, :]

    channels = []

    for m in range(num_mics):
        _, x = signal.istft(
            Z_diffuse[m],
            fs=fs,
            nperseg=nperseg,
            noverlap=noverlap,
            input_onesided=True,
        )

        if len(x) < len(noise):
            x = np.pad(x, (0, len(noise) - len(x)), mode="constant")
        else:
            x = x[: len(noise)]

        channels.append(x)

    diffuse = np.stack(channels, axis=0).astype(np.float32)

    # 让 mic0 的 RMS 大致等于原始单通道 noise 的 RMS。
    in_rms = np.sqrt(np.mean(noise.astype(np.float64) ** 2) + eps)
    out_rms = np.sqrt(np.mean(diffuse[0].astype(np.float64) ** 2) + eps)
    diffuse = diffuse * float(in_rms / out_rms)

    return diffuse.astype(np.float32)


def make_joint_task_mixture(
    target,
    interferers,
    noise,
    rir,
    config,
    rng,
    noise_type,
    eps=1e-8,
):
    """
    构造联合任务样本:
        input: 6 通道 mixture
        target: mic0 上目标说话人的 50 ms early reverberant speech

    source index:
        0: target
        1 ... num_speakers-1: interferers
        num_speakers: point noise, only if noise_type == "point"

    SIR / SNR 均使用目标说话人完整混响参考通道 mic0 计算。

    返回:
        mixture: [6, T]
        clean_target: [T]
        mix_info:
            noise_snr_db
            interferer_sir_db
    """
    fs = int(config["fs"])
    early_len = int(config["early_rir_ms"] * fs / 1000)

    num_speakers = 1 + len(interferers)

    rir_e = rir[:, :, :early_len]

    # 完整混响
    target_full = add_pyreverb(target, rir[:, 0])  # [6, T]

    interferer_full_list = []
    for i, interferer in enumerate(interferers):
        src_idx = i + 1
        interferer_full = add_pyreverb(interferer, rir[:, src_idx])
        interferer_full_list.append(interferer_full)

    if noise_type == "point":
        noise_src_idx = num_speakers
        noise_full = add_pyreverb(noise, rir[:, noise_src_idx])
    elif noise_type == "diffuse":
        noise_full = make_diffuse_noise_multichannel(
            noise=noise,
            config=config,
            rng=rng,
        )
    else:
        raise ValueError(f"未知 noise_type: {noise_type}")

    # 目标输出: mic0 上 50ms early reverberant target
    target_early_ref = add_pyreverb(target, rir_e[0, [0]])[0]  # [T]

    amp = rng.uniform(config["amp"][0], config["amp"][1])

    target_ref_peak = np.max(np.abs(target_full[0])) + eps

    target_full = amp * target_full / target_ref_peak
    target_early_ref = amp * target_early_ref / target_ref_peak

    interferer_full_list = [
        amp * x / target_ref_peak
        for x in interferer_full_list
    ]

    noise_full = amp * noise_full / target_ref_peak

    target_energy = np.sum(target_full[0] ** 2) + eps

    interferer_sir_db_list = []
    interferer_scaled_list = []

    for interferer_full in interferer_full_list:
        interferer_energy = np.sum(interferer_full[0] ** 2) + eps

        interferer_sir_db = rng.uniform(
            config["interferer_sir_range"][0],
            config["interferer_sir_range"][1],
        )

        alpha_interferer = (
            np.sqrt(target_energy / interferer_energy)
            * (10.0 ** (-interferer_sir_db / 20.0))
        )

        interferer_scaled_list.append(alpha_interferer * interferer_full)
        interferer_sir_db_list.append(float(interferer_sir_db))

    noise_energy = np.sum(noise_full[0] ** 2) + eps

    noise_snr_db = rng.uniform(
        config["noise_snr_range"][0],
        config["noise_snr_range"][1],
    )

    alpha_noise = (
        np.sqrt(target_energy / noise_energy)
        * (10.0 ** (-noise_snr_db / 20.0))
    )

    noise_full_scaled = alpha_noise * noise_full

    mixture = target_full.copy()

    for interferer_scaled in interferer_scaled_list:
        mixture = mixture + interferer_scaled

    mixture = mixture + noise_full_scaled

    clean_target = target_early_ref

    # 整体防削波归一化，mixture 和 clean_target 使用同一个缩放。
    max_abs = max(
        float(np.max(np.abs(mixture))),
        float(np.max(np.abs(clean_target))),
        eps,
    )

    if max_abs > 1.0:
        mixture = mixture / max_abs
        clean_target = clean_target / max_abs

    mix_info = {
        "noise_snr_db": float(noise_snr_db),
        "interferer_sir_db": interferer_sir_db_list,
    }

    return (
        mixture.astype(np.float32),
        clean_target.astype(np.float32),
        mix_info,
    )


def init_worker(
    split_name,
    save_noisy_dir,
    save_clean_dir,
    speaker_ids,
    speaker_to_files,
    noise_files,
    config,
):
    global _WORKER_CONTEXT

    _WORKER_CONTEXT = {
        "split_name": split_name,
        "save_noisy_dir": save_noisy_dir,
        "save_clean_dir": save_clean_dir,
        "speaker_ids": speaker_ids,
        "speaker_to_files": speaker_to_files,
        "noise_files": noise_files,
        "config": config,
    }


def process_one_sample(task):
    idx, file_name = task

    ctx = _WORKER_CONTEXT

    split_name = ctx["split_name"]
    save_noisy_dir = ctx["save_noisy_dir"]
    save_clean_dir = ctx["save_clean_dir"]
    speaker_ids = ctx["speaker_ids"]
    speaker_to_files = ctx["speaker_to_files"]
    noise_files = ctx["noise_files"]
    config = ctx["config"]

    base_seed = int(config["seed"])
    split_hash = sum(ord(ch) for ch in split_name) * 1000003

    fs = int(config["fs"])
    target_len = int(config["duration"] * fs)

    last_error = None

    for retry in range(config["sample_max_retries"]):
        sample_seed = base_seed + split_hash + idx * 1009 + retry * 9176

        rng = np.random.RandomState(sample_seed)
        random.seed(sample_seed)
        np.random.seed(sample_seed)

        try:
            num_speakers = sample_num_speakers(config, rng)

            sampled_spks = sample_k_different_speakers(
                np.array(speaker_ids),
                num_speakers,
                rng,
            )

            target_spk = sampled_spks[0]
            interferer_spks = sampled_spks[1:]

            target = sample_same_speaker_concat(
                speaker_id=target_spk,
                speaker_to_files=speaker_to_files,
                target_len=target_len,
                rng=rng,
                fs=fs,
            )

            interferers = []
            for spk in interferer_spks:
                interferer = sample_same_speaker_concat(
                    speaker_id=spk,
                    speaker_to_files=speaker_to_files,
                    target_len=target_len,
                    rng=rng,
                    fs=fs,
                )
                interferers.append(interferer)

            noise_path = noise_files[rng.randint(0, len(noise_files))]
            noise = read_audio_mono(noise_path, fs)
            noise = random_crop_or_pad(noise, target_len, rng)

            noise_type = (
                "diffuse"
                if rng.rand() < float(config["diffuse_noise_prob"])
                else "point"
            )

            rir, info = get_rir(
                config=config,
                rng=rng,
                num_speakers=num_speakers,
                include_noise_source=(noise_type == "point"),
            )

            mixture, clean_target, mix_info = make_joint_task_mixture(
                target=target,
                interferers=interferers,
                noise=noise,
                rir=rir,
                config=config,
                rng=rng,
                noise_type=noise_type,
            )

            noisy_path = Path(save_noisy_dir) / file_name
            clean_path = Path(save_clean_dir) / file_name

            # mixture: [6, T] -> write [T, 6]
            sf.write(str(noisy_path), mixture.T, fs)
            sf.write(str(clean_path), clean_target, fs)

            return {
                "filename": file_name,

                "num_speakers": num_speakers,

                "target_speaker_id": target_spk,
                "target_doa_sph_deg": info["target_doa_sph_deg"],
                "target_distance_m": info["target_distance_m"],

                "interferer_speaker_ids": interferer_spks,
                "interferer_doa_sph_deg": info["interferer_doa_sph_deg"],
                "interferer_distance_m": info["interferer_distance_m"],
                "interferer_sir_db": mix_info["interferer_sir_db"],

                "noise_type": noise_type,
                "noise_doa_sph_deg": info["noise_doa_sph_deg"],
                "noise_distance_m": info["noise_distance_m"],
                "noise_snr_db": mix_info["noise_snr_db"],

                "room_shape": info["room_shape"],
                "room_dim_x_m": info["room_dim_x_m"],
                "room_dim_y_m": info["room_dim_y_m"],
                "room_dim_z_m": info["room_dim_z_m"],
                "rt60_s": info["rt60_s"],
            }

        except Exception as e:
            last_error = e
            continue

    raise RuntimeError(
        f"{split_name}/{file_name} 生成失败，"
        f"已重试 {config['sample_max_retries']} 次。最后错误: {last_error}"
    )


def build_tasks(num_samples, name_width):
    tasks = []
    for idx in range(num_samples):
        file_name = f"{idx + 1:0{name_width}d}.wav"
        tasks.append((idx, file_name))
    return tasks


def fmt_float(x, ndigits=4):
    if x is None:
        return "nan"
    try:
        xf = float(x)
        if math.isnan(xf):
            return "nan"
        return f"{xf:.{ndigits}f}"
    except Exception:
        return "nan"


def fmt_id_tuple(xs):
    if xs is None or len(xs) == 0:
        return "()"
    return "(" + ",".join(str(x) for x in xs) + ")"


def fmt_float_tuple(xs, ndigits=4):
    if xs is None or len(xs) == 0:
        return "()"
    return "(" + ",".join(fmt_float(x, ndigits) for x in xs) + ")"


def fmt_angle_pair(pair, ndigits=4):
    if pair is None:
        return "(nan,nan)"

    phi, theta = pair
    return f"({fmt_float(phi, ndigits)},{fmt_float(theta, ndigits)})"


def fmt_angle_pair_tuple(pairs, ndigits=4):
    if pairs is None or len(pairs) == 0:
        return "()"
    return "(" + ",".join(fmt_angle_pair(p, ndigits) for p in pairs) + ")"


def save_split_csv(split_root, split_name, results):
    csv_path = Path(split_root) / f"{split_name}.csv"

    fieldnames = [
        "filename",

        "num_speakers",

        "target_speaker_id",
        "target_doa_sph_deg",
        "target_distance_m",

        "interferer_speaker_ids",
        "interferer_doa_sph_deg",
        "interferer_distance_m",
        "interferer_sir_db",

        "noise_type",
        "noise_doa_sph_deg",
        "noise_distance_m",
        "noise_snr_db",

        "room_shape",
        "room_dim_x_m",
        "room_dim_y_m",
        "room_dim_z_m",
        "rt60_s",
    ]

    results = sorted(results, key=lambda x: x["filename"])

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for item in results:
            row = {
                "filename": item["filename"],

                "num_speakers": item["num_speakers"],

                "target_speaker_id": item["target_speaker_id"],
                "target_doa_sph_deg": fmt_angle_pair(item["target_doa_sph_deg"]),
                "target_distance_m": fmt_float(item["target_distance_m"]),

                "interferer_speaker_ids": fmt_id_tuple(
                    item["interferer_speaker_ids"]
                ),
                "interferer_doa_sph_deg": fmt_angle_pair_tuple(
                    item["interferer_doa_sph_deg"]
                ),
                "interferer_distance_m": fmt_float_tuple(
                    item["interferer_distance_m"]
                ),
                "interferer_sir_db": fmt_float_tuple(
                    item["interferer_sir_db"]
                ),

                "noise_type": item["noise_type"],
                "noise_doa_sph_deg": fmt_angle_pair(item["noise_doa_sph_deg"]),
                "noise_distance_m": fmt_float(item["noise_distance_m"]),
                "noise_snr_db": fmt_float(item["noise_snr_db"]),

                "room_shape": item["room_shape"],
                "room_dim_x_m": fmt_float(item["room_dim_x_m"]),
                "room_dim_y_m": fmt_float(item["room_dim_y_m"]),
                "room_dim_z_m": fmt_float(item["room_dim_z_m"]),
                "rt60_s": fmt_float(item["rt60_s"]),
            }
            writer.writerow(row)

    print(f"[{split_name}] CSV 已保存: {csv_path}")


def generate_split(
    split_name,
    num_samples,
    name_width,
    save_root,
    speaker_ids,
    speaker_to_files,
    noise_files,
    config,
):
    split_root = Path(save_root) / split_name
    save_noisy_dir = split_root / "noisy"
    save_clean_dir = split_root / "clean"

    os.makedirs(save_noisy_dir, exist_ok=True)
    os.makedirs(save_clean_dir, exist_ok=True)

    tasks = build_tasks(num_samples=num_samples, name_width=name_width)

    print(
        f"\n开始生成 {split_name}: "
        f"{num_samples} 条, 进程数={config['n_jobs']}"
    )
    print(f"[{split_name}] noisy -> {save_noisy_dir}")
    print(f"[{split_name}] clean -> {save_clean_dir}")

    with multiprocessing.Pool(
        processes=config["n_jobs"],
        initializer=init_worker,
        initargs=(
            split_name,
            str(save_noisy_dir),
            str(save_clean_dir),
            speaker_ids,
            speaker_to_files,
            noise_files,
            config,
        ),
    ) as pool:
        iterator = pool.imap_unordered(process_one_sample, tasks, chunksize=20)
        results = list(
            tqdm(
                iterator,
                total=len(tasks),
                desc=f"Generating {split_name}",
                mininterval=2.0,
                maxinterval=10.0,
                smoothing=0.1,
            )
        )

    print(f"[{split_name}] 音频生成完成: {split_root}")
    save_split_csv(split_root=split_root, split_name=split_name, results=results)


def main():
    os.makedirs(CONFIG["save_root"], exist_ok=True)

    print("准备 DNS3 noise 文件列表...")
    noise_files = find_noise_files(CONFIG["noise_root"])

    print("\n准备训练集 LibriSpeech 索引...")
    train_speaker_ids, train_speaker_to_files = prepare_train_speaker_index(CONFIG)

    print("\n准备验证集 LibriSpeech 索引...")
    valid_speaker_ids, valid_speaker_to_files = prepare_single_split_speaker_index(
        split_name="valid",
        csv_path=CONFIG["valid_csv"],
        expected_subset="dev-clean",
        config=CONFIG,
    )

    print("\n准备测试集 LibriSpeech 索引...")
    test_speaker_ids, test_speaker_to_files = prepare_single_split_speaker_index(
        split_name="test",
        csv_path=CONFIG["test_csv"],
        expected_subset="test-clean",
        config=CONFIG,
    )

    generate_split(
        split_name="train",
        num_samples=CONFIG["train_num"],
        name_width=6,
        save_root=CONFIG["save_root"],
        speaker_ids=train_speaker_ids,
        speaker_to_files=train_speaker_to_files,
        noise_files=noise_files,
        config=CONFIG,
    )

    generate_split(
        split_name="valid",
        num_samples=CONFIG["valid_num"],
        name_width=4,
        save_root=CONFIG["save_root"],
        speaker_ids=valid_speaker_ids,
        speaker_to_files=valid_speaker_to_files,
        noise_files=noise_files,
        config=CONFIG,
    )

    generate_split(
        split_name="test",
        num_samples=CONFIG["test_num"],
        name_width=4,
        save_root=CONFIG["save_root"],
        speaker_ids=test_speaker_ids,
        speaker_to_files=test_speaker_to_files,
        noise_files=noise_files,
        config=CONFIG,
    )

    print("\n困难版联合任务数据集合成完成。")


if __name__ == "__main__":
    main()
