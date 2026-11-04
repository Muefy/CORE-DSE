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

    # =========================
    # DNS3 noise 数据路径
    # =========================
    "noise_root": "/data/ssd1/wentao.hua/DataSet/DNS3_Noise",

    # =========================
    # 输出路径
    # =========================
    "save_root": "/data/ssd1/wentao.hua/DataSet/Joint_Task_Normal",

    # =========================
    # 基本音频参数
    # =========================
    "fs": 16000,
    "duration": 10.0,

    # =========================
    # 数据集数量
    # =========================
    "train_num": 60000,
    "valid_num": 1000,
    "test_num": 1000,

    # =========================
    # SNR / SIR
    # noise_snr_db:
    #   20log10(||target_full_mic0|| / ||scaled_noise_full_mic0||)
    # interferer_sir_db:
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

    # =========================
    # 6 麦克风均匀圆阵，半径 3.6 cm
    # =========================
    "num_mics": 6,
    "array_radius": 0.036,

    # =========================
    # 初始幅度缩放
    # =========================
    "amp": [0.01, 0.51],

    # =========================
    # 并行与随机种子
    # =========================
    "n_jobs": 64,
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

    if len(speaker_ids) < 2:
        raise RuntimeError("训练集有效说话人数不足 2，无法构造任务A数据。")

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

    if len(speaker_ids) < 2:
        raise RuntimeError(f"{split_name} 有效说话人数不足 2，无法构造任务A数据。")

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


def sample_two_different_speakers(speaker_ids, rng):
    spk1, spk2 = rng.choice(speaker_ids, size=2, replace=False)
    return str(spk1), str(spk2)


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


def compute_doa_deg_from_relative_xy(dx, dy):
    """
    沿用当前多通道分离脚本中的 DOA 定义:
        doa = atan2(dx, dy)
    """
    doa_rad = math.atan2(float(dx), float(dy))
    doa_deg = math.degrees(doa_rad)
    return doa_deg


def angular_distance_deg(a, b):
    """
    circular angular distance, unit: degree.
    返回范围 [0, 180]。
    """
    diff = abs((a - b + 180.0) % 360.0 - 180.0)
    return diff


def sample_phi_with_min_distance(target_phi, min_sep_deg, rng, max_trials=1000):
    target_deg = math.degrees(target_phi)

    for _ in range(max_trials):
        phi = rng.uniform(-math.pi, math.pi)
        deg = math.degrees(phi)
        if angular_distance_deg(target_deg, deg) >= min_sep_deg:
            return phi

    raise RuntimeError("无法采样满足最小角度间隔的干扰说话人 DOA。")


def sample_room_and_positions(config, rng):
    """
    采样矩形 ShoeBox 房间、阵列中心位置、3 个点源位置。
    三个声源分别为:
        source 0: target speaker
        source 1: interferer speaker
        source 2: noise source

    所有声源和阵列中心在同一水平面 z=z_mic。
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

    for _ in range(config["max_trials"]):
        room_dim = np.array(
            [
                rng.uniform(*room_dim_range[0]),
                rng.uniform(*room_dim_range[1]),
                rng.uniform(*room_dim_range[2]),
            ],
            dtype=np.float64,
        )

        # 与当前多通道分离脚本保持一致的 RT60 下界计算。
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
            target_distance = rng.uniform(*src_distance_range)
            interferer_distance = rng.uniform(*src_distance_range)
            noise_distance = rng.uniform(*src_distance_range)

            target_phi = rng.uniform(-math.pi, math.pi)
            interferer_phi = sample_phi_with_min_distance(
                target_phi=target_phi,
                min_sep_deg=30.0,
                rng=rng,
            )
            noise_phi = rng.uniform(-math.pi, math.pi)

            target_rel = np.array(
                [
                    target_distance * math.sin(target_phi),
                    target_distance * math.cos(target_phi),
                ],
                dtype=np.float64,
            )
            interferer_rel = np.array(
                [
                    interferer_distance * math.sin(interferer_phi),
                    interferer_distance * math.cos(interferer_phi),
                ],
                dtype=np.float64,
            )
            noise_rel = np.array(
                [
                    noise_distance * math.sin(noise_phi),
                    noise_distance * math.cos(noise_phi),
                ],
                dtype=np.float64,
            )

            rels = [target_rel, interferer_rel, noise_rel]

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

            if room_dim[0] <= left_margin + right_margin:
                continue
            if room_dim[1] <= back_margin + front_margin:
                continue

            z_low = max(min_dist_to_wall, 0.8)
            z_high = min(room_dim[2] - min_dist_to_wall, 2.0)
            if z_high <= z_low:
                continue

            x_mic = rng.uniform(left_margin, room_dim[0] - right_margin)
            y_mic = rng.uniform(back_margin, room_dim[1] - front_margin)
            z_mic = rng.uniform(z_low, z_high)

            target_pos = np.array(
                [x_mic + target_rel[0], y_mic + target_rel[1], z_mic],
                dtype=np.float64,
            )
            interferer_pos = np.array(
                [x_mic + interferer_rel[0], y_mic + interferer_rel[1], z_mic],
                dtype=np.float64,
            )
            noise_pos = np.array(
                [x_mic + noise_rel[0], y_mic + noise_rel[1], z_mic],
                dtype=np.float64,
            )

            mic_xyz = np.stack(
                [
                    x_mic + mic_offsets[:, 0],
                    y_mic + mic_offsets[:, 1],
                    z_mic + mic_offsets[:, 2],
                ],
                axis=1,
            ).astype(np.float64)  # [6, 3]

            src_xyz = np.stack(
                [target_pos, interferer_pos, noise_pos],
                axis=0,
            ).astype(np.float64)  # [3, 3]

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

            target_doa_deg = compute_doa_deg_from_relative_xy(
                target_rel[0],
                target_rel[1],
            )
            interferer_doa_deg = compute_doa_deg_from_relative_xy(
                interferer_rel[0],
                interferer_rel[1],
            )
            noise_doa_deg = compute_doa_deg_from_relative_xy(
                noise_rel[0],
                noise_rel[1],
            )

            if angular_distance_deg(target_doa_deg, interferer_doa_deg) < 30.0:
                continue

            info = {
                "room_shape": "rect",
                "room_dim_x_m": float(room_dim[0]),
                "room_dim_y_m": float(room_dim[1]),
                "room_dim_z_m": float(room_dim[2]),
                "rt60_s": float(rt60),

                "target_doa_deg": float(target_doa_deg),
                "target_distance_m": float(target_distance),

                "interferer_doa_deg": float(interferer_doa_deg),
                "interferer_distance_m": float(interferer_distance),

                "noise_doa_deg": float(noise_doa_deg),
                "noise_distance_m": float(noise_distance),
            }

            return room_dim, rt60, mic_xyz, src_xyz, info

    raise RuntimeError("房间和声源位置采样失败。")


def get_rir(config, rng):
    """
    生成 [6, 3, L] RIR。
    source 0: target speaker
    source 1: interferer speaker
    source 2: point-source noise
    """
    fs = int(config["fs"])
    num_mics = int(config["num_mics"])
    num_sources = 3

    for _ in range(config["max_trials"]):
        try:
            room_dim, rt60, mic_xyz, src_xyz, info = sample_room_and_positions(
                config=config,
                rng=rng,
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

            rir = np.array(ret, dtype=np.float32)  # [6, 3, L]

            if config["trim_rir_peak"]:
                max_index = np.argmax(np.abs(rir), axis=-1).min()
                rir = rir[:, :, max_index:]

            if rir.shape[-1] <= 8:
                continue

            return rir.astype(np.float32), info

        except Exception:
            continue

    raise RuntimeError("RIR 生成失败，请检查房间参数配置。")


def make_joint_task_mixture(target, interferer, noise, rir, config, rng, eps=1e-8):
    """
    构造任务A样本:
        input: 6 通道 mixture
        target: mic0 上目标说话人的 50 ms early reverberant speech

    SIR / SNR 均使用目标说话人完整混响参考通道 mic0 计算。
    """
    fs = int(config["fs"])
    early_len = int(config["early_rir_ms"] * fs / 1000)
    rir_e = rir[:, :, :early_len]

    # 完整混响
    target_full = add_pyreverb(target, rir[:, 0])          # [6, T]
    interferer_full = add_pyreverb(interferer, rir[:, 1])  # [6, T]
    noise_full = add_pyreverb(noise, rir[:, 2])            # [6, T]

    # 目标输出: mic0 上 50ms early reverberant target
    target_early_ref = add_pyreverb(target, rir_e[0, [0]])[0]  # [T]

    amp = rng.uniform(config["amp"][0], config["amp"][1])

    target_ref_peak = np.max(np.abs(target_full[0])) + eps

    target_full = amp * target_full / target_ref_peak
    interferer_full = amp * interferer_full / target_ref_peak
    noise_full = amp * noise_full / target_ref_peak
    target_early_ref = amp * target_early_ref / target_ref_peak

    target_energy = np.sum(target_full[0] ** 2) + eps
    interferer_energy = np.sum(interferer_full[0] ** 2) + eps
    noise_energy = np.sum(noise_full[0] ** 2) + eps

    interferer_sir_db = rng.uniform(
        config["interferer_sir_range"][0],
        config["interferer_sir_range"][1],
    )
    noise_snr_db = rng.uniform(
        config["noise_snr_range"][0],
        config["noise_snr_range"][1],
    )

    alpha_interferer = (
        np.sqrt(target_energy / interferer_energy)
        * (10.0 ** (-interferer_sir_db / 20.0))
    )
    alpha_noise = (
        np.sqrt(target_energy / noise_energy)
        * (10.0 ** (-noise_snr_db / 20.0))
    )

    interferer_full_scaled = alpha_interferer * interferer_full
    noise_full_scaled = alpha_noise * noise_full

    mixture = target_full + interferer_full_scaled + noise_full_scaled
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

    return (
        mixture.astype(np.float32),
        clean_target.astype(np.float32),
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
            target_spk, interferer_spk = sample_two_different_speakers(
                np.array(speaker_ids),
                rng,
            )

            target = sample_same_speaker_concat(
                speaker_id=target_spk,
                speaker_to_files=speaker_to_files,
                target_len=target_len,
                rng=rng,
                fs=fs,
            )
            interferer = sample_same_speaker_concat(
                speaker_id=interferer_spk,
                speaker_to_files=speaker_to_files,
                target_len=target_len,
                rng=rng,
                fs=fs,
            )

            noise_path = noise_files[rng.randint(0, len(noise_files))]
            noise = read_audio_mono(noise_path, fs)
            noise = random_crop_or_pad(noise, target_len, rng)

            rir, info = get_rir(config, rng)

            mixture, clean_target = make_joint_task_mixture(
                target=target,
                interferer=interferer,
                noise=noise,
                rir=rir,
                config=config,
                rng=rng,
            )

            noisy_path = Path(save_noisy_dir) / file_name
            clean_path = Path(save_clean_dir) / file_name

            # mixture: [6, T] -> write [T, 6]
            sf.write(str(noisy_path), mixture.T, fs)
            sf.write(str(clean_path), clean_target, fs)

            return {
                "filename": file_name,

                "target_doa_deg": info["target_doa_deg"],
                "target_distance_m": info["target_distance_m"],

                "interferer_doa_deg": info["interferer_doa_deg"],
                "interferer_distance_m": info["interferer_distance_m"],

                "noise_doa_deg": info["noise_doa_deg"],
                "noise_distance_m": info["noise_distance_m"],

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


def save_split_csv(split_root, split_name, results):
    csv_path = Path(split_root) / f"{split_name}.csv"

    fieldnames = [
        "filename",
        "target_doa_deg",
        "target_distance_m",
        "interferer_doa_deg",
        "interferer_distance_m",
        "noise_doa_deg",
        "noise_distance_m",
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
                "target_doa_deg": f"{item['target_doa_deg']:.4f}",
                "target_distance_m": f"{item['target_distance_m']:.4f}",
                "interferer_doa_deg": f"{item['interferer_doa_deg']:.4f}",
                "interferer_distance_m": f"{item['interferer_distance_m']:.4f}",
                "noise_doa_deg": f"{item['noise_doa_deg']:.4f}",
                "noise_distance_m": f"{item['noise_distance_m']:.4f}",
                "room_shape": item["room_shape"],
                "room_dim_x_m": f"{item['room_dim_x_m']:.4f}",
                "room_dim_y_m": f"{item['room_dim_y_m']:.4f}",
                "room_dim_z_m": f"{item['room_dim_z_m']:.4f}",
                "rt60_s": f"{item['rt60_s']:.4f}",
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

    print("\n任务A数据集合成完成。")


if __name__ == "__main__":
    main()
