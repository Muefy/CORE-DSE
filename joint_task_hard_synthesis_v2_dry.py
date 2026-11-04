# -*- coding: utf-8 -*-
# Joint_Task_Harder_v2 compact synthesis script.
# v2 array: 8-channel rectangular array, Mic_0 is the reference channel.
# Device-origin coordinates are recentered to the array geometric center.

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
CONFIG = {'librispeech_root': '/data/ssd1/wentao.hua/DataSet/LibriSpeech', 
          'train_clean_100_root': '/data/ssd1/wentao.hua/DataSet/LibriSpeech/train-clean-100', 
          'train_clean_360_root': '/data/ssd1/wentao.hua/DataSet/LibriSpeech/train-clean-360', 
          'valid_root': '/data/ssd1/wentao.hua/DataSet/LibriSpeech/dev-clean', 
          'test_root': '/data/ssd1/wentao.hua/DataSet/LibriSpeech/test-clean',
          'train_clean_100_csv': '/data/ssd1/wentao.hua/DataSet/LibriSpeech/metadata/LibriSpeech/train-clean-100.csv',
          'train_clean_360_csv': '/data/ssd1/wentao.hua/DataSet/LibriSpeech/metadata/LibriSpeech/train-clean-360.csv',
          'valid_csv': '/data/ssd1/wentao.hua/DataSet/LibriSpeech/metadata/LibriSpeech/dev-clean.csv',
          'test_csv': '/data/ssd1/wentao.hua/DataSet/LibriSpeech/metadata/LibriSpeech/test-clean.csv', 
          'noise_root': '/data/ssd1/wentao.hua/DataSet/DNS3_Noise', 
          
          'save_root': '/data/hdd0/wentao.hua/DataSets/Joint_Task_Harder_v2_Dry', 
          
          'fs': 16000, 'duration': 10.0, 'wav_subtype': 'PCM_16', 
          'train_num': 100000, 'valid_num': 1000, 'test_num': 1000, 
          'noise_snr_range': [-15.0, 5.0], 'interferer_sir_range': [-10.0, 10.0], 
          'room_type_choices': ['small', 'medium', 'large'], 'room_type_probs': [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
          'room_configs': {'small': {'length_range': [3.0, 6.0], 'width_range': [3.0, 5.0], 
                                     'height_range': [2.4, 3.5], 'rt60_range': [0.1, 0.35]}, 
                           'medium': {'length_range': [5.0, 10.0], 'width_range': [4.0, 8.0], 
                                      'height_range': [2.5, 4.0], 'rt60_range': [0.25, 0.65]}, 
                           'large': {'length_range': [8.0, 15.0], 'width_range': [6.0, 10.0], 
                                     'height_range': [3.0, 6.0], 'rt60_range': [0.45, 1.0]}}, 
          'min_dist_to_wall': 0.5, 'src_distance_range': [0.5, 5.0], 'large_room_hybrid_max_order': 3, 
          'trim_rir_peak': True, 'rir_significant_rel_threshold': 0.0001, 'early_rir_ms': 50, 
          'max_trials': 25, 'inner_trials': 25, 'source_direction_max_trials': 2000,
          'sample_max_retries': 10, 'num_mics': 8, 'level_mode': 'peak_normalized', 'amp': [0.01, 0.51], 
          'v2_source_rms_dbfs_range': [-24.0, -18.0], 'v2_quiet_prob_near': 0.05, 'v2_quiet_prob_far': 0.6, 
          'v2_quiet_atten_db_range': [6.0, 20.0], 'v2_sensor_noise_enabled': True, 
          'v2_sensor_noise_rms_dbfs_range': [-72.0, -60.0], 'speaker_count_choices': [1, 2, 3, 4, 5],
          'speaker_count_probs': [0.05, 0.25, 0.25, 0.25, 0.2], 'speaker_theta_range_deg': [-90.0, 90.0],
          'speaker_min_angle_sep_deg': 5.0, 'diffuse_noise_prob': 0.1, 'sound_speed': 343.0, 'n_jobs': 24, 'seed': 0}
_WORKER_CONTEXT = {}

def read_librispeech_csv(csv_path):
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise RuntimeError(f'CSV 不存在: {csv_path}')
    rows = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        required = ['speaker_ID', 'subset', 'origin_path']
        for key in required:
            if key not in reader.fieldnames:
                raise RuntimeError(f'CSV 缺少字段 {key}: {csv_path}')
        for row in reader:
            speaker_id = row['speaker_ID'].strip()
            subset = row['subset'].strip()
            origin_path = row['origin_path'].strip()
            if not speaker_id or not subset or (not origin_path):
                continue
            rows.append({'speaker_id': speaker_id, 'subset': subset, 'origin_path': origin_path})
    return rows

def build_speaker_to_files_from_csv(csv_rows, librispeech_root, expected_subset=None):
    librispeech_root = Path(librispeech_root)
    speaker_to_files = {}
    for row in csv_rows:
        subset = row['subset']
        if expected_subset is not None and subset != expected_subset:
            continue
        rel_path = row['origin_path']
        candidate_paths = [librispeech_root / rel_path]
        if expected_subset is not None and (not rel_path.startswith(expected_subset + '/')):
            candidate_paths.append(librispeech_root / expected_subset / rel_path)
        abs_path = None
        for p in candidate_paths:
            if p.exists():
                abs_path = p
                break
        if abs_path is None:
            continue
        if abs_path.suffix.lower() != '.flac':
            continue
        speaker_id = row['speaker_id']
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
    rows_100 = read_librispeech_csv(config['train_clean_100_csv'])
    rows_360 = read_librispeech_csv(config['train_clean_360_csv'])
    spk_100 = build_speaker_to_files_from_csv(csv_rows=rows_100, librispeech_root=config['librispeech_root'], expected_subset='train-clean-100')
    spk_360 = build_speaker_to_files_from_csv(csv_rows=rows_360, librispeech_root=config['librispeech_root'], expected_subset='train-clean-360')
    speaker_to_files = merge_speaker_to_files([spk_100, spk_360])
    speaker_ids = sorted(speaker_to_files.keys())
    total_utts = sum((len(v) for v in speaker_to_files.values()))
    if len(speaker_ids) < 5:
        raise RuntimeError('训练集有效说话人数不足 5，无法构造最多 5 说话人的样本。')
    print(f'[train] speaker数={len(speaker_ids)}, utterance数={total_utts}, 包含 train-clean-100 + train-clean-360')
    return (speaker_ids, speaker_to_files)

def prepare_single_split_speaker_index(split_name, csv_path, expected_subset, config):
    rows = read_librispeech_csv(csv_path)
    speaker_to_files = build_speaker_to_files_from_csv(csv_rows=rows, librispeech_root=config['librispeech_root'], expected_subset=expected_subset)
    speaker_ids = sorted(speaker_to_files.keys())
    total_utts = sum((len(v) for v in speaker_to_files.values()))
    print(f'[{split_name}] speaker数={len(speaker_ids)}, utterance数={total_utts}, subset={expected_subset}')
    return (speaker_ids, speaker_to_files)

def find_noise_files(noise_root):
    noise_root = Path(noise_root)
    if not noise_root.exists():
        raise RuntimeError(f'noise_root 不存在: {noise_root}')
    files = [str(p) for p in noise_root.rglob('*.wav')]
    files.sort()
    if len(files) == 0:
        raise RuntimeError(f'未找到 DNS3 noise wav 文件: {noise_root}')
    print(f'[noise] wav 文件数={len(files)}')
    return files

def read_audio_mono(path, target_fs):
    audio, fs = sf.read(path, dtype='float32')
    if fs != target_fs:
        raise ValueError(f'采样率不匹配: {path}, got {fs}, expected {target_fs}')
    if audio.ndim == 2:
        audio = audio[:, 0]
    audio = audio.astype(np.float32)
    if len(audio) == 0:
        raise ValueError(f'空音频: {path}')
    return audio

def random_crop_or_pad(audio, target_len, rng):
    if len(audio) >= target_len:
        start = rng.randint(0, len(audio) - target_len + 1)
        return audio[start:start + target_len].astype(np.float32)
    pad_len = target_len - len(audio)
    return np.pad(audio, (0, pad_len), mode='constant').astype(np.float32)

def sample_num_speakers(config, rng):
    return int(rng.choice(config['speaker_count_choices'], p=config['speaker_count_probs']))

def sample_k_different_speakers(speaker_ids, k, rng):
    spks = rng.choice(speaker_ids, size=k, replace=False)
    return [str(x) for x in spks]

def sample_same_speaker_concat(speaker_id, speaker_to_files, target_len, rng, fs):
    file_list = speaker_to_files[speaker_id]
    if len(file_list) == 0:
        raise RuntimeError(f'speaker {speaker_id} 没有可用音频。')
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
        raise RuntimeError(f'speaker {speaker_id} 无法拼接到目标长度。')
    long_audio = np.concatenate(pieces, axis=0)
    if len(long_audio) == target_len:
        return long_audio.astype(np.float32)
    start = rng.randint(0, len(long_audio) - target_len + 1)
    return long_audio[start:start + target_len].astype(np.float32)

def add_pyreverb(signal_in, rir):
    signal_in = signal_in[None, :]
    reverb = signal.fftconvolve(signal_in, rir, mode='full')
    reverb = reverb[:, :signal_in.shape[1]]
    return reverb.astype(np.float32)

def get_fixed_array_offsets(config):
    # Centered offsets in mm, channel order: Mic_0 -> Mic_7.
    offsets_mm = np.array([[68.25, 22.75, 0.0], [22.75, 22.75, 0.0], [-22.75, 22.75, 0.0],
                           [-68.25, 22.75, 0.0], [-68.25, -22.75, 0.0], [-22.75, -22.75, 0.0],
                           [22.75, -22.75, 0.0], [68.25, -22.75, 0.0]], dtype=np.float64)
    return offsets_mm / 1000.0

def spherical_to_relative(distance, phi_rad, theta_rad):
    r_xy = distance * math.cos(theta_rad)
    dx = r_xy * math.sin(phi_rad)
    dy = r_xy * math.cos(phi_rad)
    dz = distance * math.sin(theta_rad)
    return np.array([dx, dy, dz], dtype=np.float64)

def doa_deg_to_unit_vector(phi_deg, theta_deg):
    phi_rad = math.radians(float(phi_deg))
    theta_rad = math.radians(float(theta_deg))
    return spherical_to_relative(1.0, phi_rad, theta_rad)

def spherical_angular_distance_deg(a, b):
    ua = doa_deg_to_unit_vector(a[0], a[1])
    ub = doa_deg_to_unit_vector(b[0], b[1])
    dot = float(np.clip(np.dot(ua, ub), -1.0, 1.0))
    return math.degrees(math.acos(dot))

def speaker_angle_pair_ok(a, b, min_sep_deg):
    return spherical_angular_distance_deg(a, b) >= float(min_sep_deg)

def sample_direction_full_sphere_deg(rng):
    phi_deg = float(rng.uniform(-180.0, 180.0))
    u = float(rng.uniform(-1.0, 1.0))
    theta_rad = math.asin(u)
    theta_deg = float(math.degrees(theta_rad))
    unit = spherical_to_relative(distance=1.0, phi_rad=math.radians(phi_deg), theta_rad=theta_rad)
    return (phi_deg, theta_deg, unit)

def max_legal_distance_along_direction(mic_center, unit_direction, room_dim, min_dist_to_wall):
    limits = []
    for axis in range(3):
        u = float(unit_direction[axis])
        c0 = float(mic_center[axis])
        lo = float(min_dist_to_wall)
        hi = float(room_dim[axis] - min_dist_to_wall)
        if u > 1e-12:
            limits.append((hi - c0) / u)
        elif u < -1e-12:
            limits.append((c0 - lo) / -u)
    if len(limits) == 0:
        return float('inf')
    return float(min(limits))

def sample_source_relative_in_room(room_dim, mic_center, config, rng, existing_speaker_angles=None, enforce_speaker_separation=False):
    min_dist = float(config['src_distance_range'][0])
    max_dist = float(config['src_distance_range'][1])
    wall_margin = float(config['min_dist_to_wall'])
    max_trials = int(config.get('source_direction_max_trials', 2000))
    if existing_speaker_angles is None:
        existing_speaker_angles = []
    for _ in range(max_trials):
        phi_deg, theta_deg, unit = sample_direction_full_sphere_deg(rng)
        angle = (phi_deg, theta_deg)
        if enforce_speaker_separation:
            if not all((speaker_angle_pair_ok(angle, old, config['speaker_min_angle_sep_deg']) for old in existing_speaker_angles)):
                continue
        r_room_max = max_legal_distance_along_direction(mic_center=mic_center, unit_direction=unit, room_dim=room_dim, min_dist_to_wall=wall_margin)
        r_upper = min(max_dist, r_room_max)
        if not np.isfinite(r_upper) or r_upper < min_dist:
            continue
        distance = float(rng.uniform(min_dist, r_upper))
        rel = unit * distance
        return (rel.astype(np.float64), distance, angle)
    raise RuntimeError('固定房间和阵列中心下无法采样合法声源方向/距离。')

def sample_room_and_positions(config, rng, num_speakers, include_noise_source):
    room_type = str(rng.choice(config['room_type_choices'], p=config['room_type_probs']))
    room_cfg = config['room_configs'][room_type]
    min_dist_to_wall = float(config['min_dist_to_wall'])
    mic_offsets = get_fixed_array_offsets(config)
    mic_x_min = float(np.min(mic_offsets[:, 0]))
    mic_x_max = float(np.max(mic_offsets[:, 0]))
    mic_y_min = float(np.min(mic_offsets[:, 1]))
    mic_y_max = float(np.max(mic_offsets[:, 1]))
    mic_z_min = float(np.min(mic_offsets[:, 2]))
    mic_z_max = float(np.max(mic_offsets[:, 2]))
    for _ in range(config['max_trials']):
        length = float(rng.uniform(*room_cfg['length_range']))
        width = float(rng.uniform(*room_cfg['width_range']))
        height = float(rng.uniform(*room_cfg['height_range']))
        if rng.rand() < 0.5:
            room_x, room_y = (length, width)
        else:
            room_x, room_y = (width, length)
        room_dim = np.array([room_x, room_y, height], dtype=np.float64)
        volume = float(np.prod(room_dim))
        surface_area = 2.0 * (room_dim[0] * room_dim[1] + room_dim[0] * room_dim[2] + room_dim[1] * room_dim[2])
        rt60_min, rt60_max = room_cfg['rt60_range']
        rt60_lower = max(0.163 * volume / surface_area, float(rt60_min))
        if rt60_lower > float(rt60_max):
            continue
        rt60 = float(rng.uniform(rt60_lower, float(rt60_max)))
        x_low = min_dist_to_wall - mic_x_min
        x_high = room_dim[0] - min_dist_to_wall - mic_x_max
        y_low = min_dist_to_wall - mic_y_min
        y_high = room_dim[1] - min_dist_to_wall - mic_y_max
        z_low = max(min_dist_to_wall - mic_z_min, 0.8)
        z_high = min(room_dim[2] - min_dist_to_wall - mic_z_max, 2.0)
        if x_high <= x_low or y_high <= y_low or z_high <= z_low:
            continue
        mic_center = np.array([rng.uniform(x_low, x_high), rng.uniform(y_low, y_high), rng.uniform(z_low, z_high)], dtype=np.float64)
        mic_xyz = (mic_center[None, :] + mic_offsets).astype(np.float64)
        speaker_rels = []
        speaker_distances = []
        speaker_angles_deg = []
        try:
            for _s in range(num_speakers):
                rel, distance, angle = sample_source_relative_in_room(room_dim=room_dim, mic_center=mic_center, config=config, rng=rng, existing_speaker_angles=speaker_angles_deg, enforce_speaker_separation=True)
                speaker_rels.append(rel)
                speaker_distances.append(distance)
                speaker_angles_deg.append(angle)
            noise_rel = None
            noise_distance = None
            noise_angle_deg = None
            if include_noise_source:
                noise_rel, noise_distance, noise_angle_deg = sample_source_relative_in_room(room_dim=room_dim, mic_center=mic_center, config=config, rng=rng, existing_speaker_angles=None, enforce_speaker_separation=False)
        except RuntimeError:
            continue
        speaker_xyz = np.stack([mic_center + rel for rel in speaker_rels], axis=0).astype(np.float64)
        if include_noise_source:
            noise_xyz = (mic_center + noise_rel)[None, :]
            src_xyz = np.concatenate([speaker_xyz, noise_xyz], axis=0)
        else:
            src_xyz = speaker_xyz
        mic_ok = np.all(mic_xyz[:, 0] >= min_dist_to_wall) and np.all(mic_xyz[:, 0] <= room_dim[0] - min_dist_to_wall) and np.all(mic_xyz[:, 1] >= min_dist_to_wall) and np.all(mic_xyz[:, 1] <= room_dim[1] - min_dist_to_wall) and np.all(mic_xyz[:, 2] >= min_dist_to_wall) and np.all(mic_xyz[:, 2] <= room_dim[2] - min_dist_to_wall)
        src_ok = np.all(src_xyz[:, 0] >= min_dist_to_wall) and np.all(src_xyz[:, 0] <= room_dim[0] - min_dist_to_wall) and np.all(src_xyz[:, 1] >= min_dist_to_wall) and np.all(src_xyz[:, 1] <= room_dim[1] - min_dist_to_wall) and np.all(src_xyz[:, 2] >= min_dist_to_wall) and np.all(src_xyz[:, 2] <= room_dim[2] - min_dist_to_wall)
        if not (mic_ok and src_ok):
            continue
        info = {'room_shape': 'rect', 'room_type': room_type, 'room_dim_x_m': float(room_dim[0]), 'room_dim_y_m': float(room_dim[1]), 'room_dim_z_m': float(room_dim[2]), 'rt60_s': rt60, 'num_speakers': int(num_speakers), 'target_doa_sph_deg': speaker_angles_deg[0], 'target_distance_m': speaker_distances[0], 'interferer_doa_sph_deg': speaker_angles_deg[1:], 'interferer_distance_m': speaker_distances[1:]}
        if include_noise_source:
            info['noise_doa_sph_deg'] = noise_angle_deg
            info['noise_distance_m'] = noise_distance
        else:
            info['noise_doa_sph_deg'] = None
            info['noise_distance_m'] = None
        return (room_dim, rt60, mic_xyz, src_xyz, info)
    raise RuntimeError('房间和声源位置采样失败。')

def first_significant_rir_index(h, rel_threshold=0.0001):
    h = np.asarray(h)
    peak = float(np.max(np.abs(h)))
    if peak <= 0.0:
        return 0
    threshold = peak * float(rel_threshold)
    idx = np.flatnonzero(np.abs(h) >= threshold)
    if len(idx) == 0:
        return int(np.argmax(np.abs(h)))
    return int(idx[0])

def get_rir(config, rng, num_speakers, include_noise_source):
    fs = int(config['fs'])
    num_mics = int(config['num_mics'])
    num_sources = int(num_speakers) + int(include_noise_source)
    last_error = None
    for _ in range(config['max_trials']):
        try:
            room_dim, rt60, mic_xyz, src_xyz, info = sample_room_and_positions(config=config, rng=rng, num_speakers=num_speakers, include_noise_source=include_noise_source)
            e_absorption, sabine_max_order = pra.inverse_sabine(rt60, room_dim.tolist())
            room_type = info['room_type']
            if room_type == 'large':
                rir_mode = 'hybrid'
                used_max_order = int(config['large_room_hybrid_max_order'])
                room = pra.ShoeBox(room_dim.tolist(), fs=fs, materials=pra.Material(e_absorption), max_order=used_max_order, ray_tracing=True, air_absorption=True)
            else:
                rir_mode = 'ism'
                used_max_order = int(sabine_max_order)
                room = pra.ShoeBox(room_dim.tolist(), fs=fs, materials=pra.Material(e_absorption), max_order=used_max_order)
            mic_coordinates_xyz = np.ascontiguousarray(mic_xyz.T, dtype=np.float64)
            mic_array = pra.MicrophoneArray(mic_coordinates_xyz, fs)
            room.add_microphone_array(mic_array)
            for s in range(num_sources):
                room.add_source(src_xyz[s])
            if room_type == 'large':
                room.set_ray_tracing()
            room.compute_rir()
            ret = room.rir
            if len(ret) != num_mics:
                continue
            if any((len(ret[m]) != num_sources for m in range(num_mics))):
                continue
            lengths = [len(ret[m][s]) for m, s in product(range(num_mics), range(num_sources))]
            max_len = max(lengths)
            if max_len <= 8:
                continue
            rir = np.zeros((num_mics, num_sources, max_len), dtype=np.float32)
            for m, s in product(range(num_mics), range(num_sources)):
                h = np.asarray(ret[m][s], dtype=np.float32)
                rir[m, s, :len(h)] = h
            if config['trim_rir_peak']:
                rel_threshold = float(config.get('rir_significant_rel_threshold', 0.0001))
                start_indices = [first_significant_rir_index(rir[m, s], rel_threshold=rel_threshold) for m, s in product(range(num_mics), range(num_sources))]
                global_start = min(start_indices)
                rir = rir[:, :, global_start:]
            if rir.shape[-1] <= 8:
                continue
            info['rir_mode'] = rir_mode
            info['rir_max_order'] = int(used_max_order)
            info['rir_length_samples'] = int(rir.shape[-1])
            return (rir.astype(np.float32), info)
        except Exception as e:
            last_error = e
            continue
    raise RuntimeError(f'RIR 生成失败，请检查房间参数配置。 最后错误: {last_error}')

def make_diffuse_noise_multichannel(noise, config, rng, eps=1e-08):
    fs = int(config['fs'])
    num_mics = int(config['num_mics'])
    c = float(config.get('sound_speed', 343.0))
    mic_offsets = get_fixed_array_offsets(config).astype(np.float64)
    mic_diff = mic_offsets[:, None, :] - mic_offsets[None, :, :]
    mic_dist = np.linalg.norm(mic_diff, axis=-1)
    nperseg = 512
    noverlap = 384
    freqs, times, Z0 = signal.stft(noise.astype(np.float64), fs=fs, nperseg=nperseg, noverlap=noverlap, boundary='zeros', padded=True)
    mag = np.abs(Z0)
    phase = rng.uniform(0.0, 2.0 * math.pi, size=(num_mics, len(freqs), len(times)))
    Z_uncorr = mag[None, :, :] * np.exp(1j * phase)
    Z_diffuse = np.zeros_like(Z_uncorr, dtype=np.complex128)
    for fi, freq in enumerate(freqs):
        gamma = np.sinc(2.0 * freq * mic_dist / c)
        gamma = 0.5 * (gamma + gamma.T)
        vals, vecs = np.linalg.eigh(gamma)
        vals = np.maximum(vals, 0.0)
        sqrt_gamma = vecs @ np.diag(np.sqrt(vals + eps))
        Z_diffuse[:, fi, :] = sqrt_gamma @ Z_uncorr[:, fi, :]
    channels = []
    for m in range(num_mics):
        _, x = signal.istft(Z_diffuse[m], fs=fs, nperseg=nperseg, noverlap=noverlap, input_onesided=True)
        if len(x) < len(noise):
            x = np.pad(x, (0, len(noise) - len(x)), mode='constant')
        else:
            x = x[:len(noise)]
        channels.append(x)
    diffuse = np.stack(channels, axis=0).astype(np.float32)
    in_rms = np.sqrt(np.mean(noise.astype(np.float64) ** 2) + eps)
    out_rms = np.sqrt(np.mean(diffuse[0].astype(np.float64) ** 2) + eps)
    diffuse = diffuse * float(in_rms / out_rms)
    return diffuse.astype(np.float32)

def _rms(x, eps=1e-12):
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x * x) + eps))

def _rms_dbfs(x, eps=1e-12):
    return float(20.0 * math.log10(_rms(x, eps=eps) + eps))

def normalize_audio_to_rms_dbfs(audio, target_dbfs, eps=1e-12):
    audio = np.asarray(audio, dtype=np.float32)
    current = _rms(audio, eps=eps)
    if current <= eps:
        raise RuntimeError('输入语音 RMS 过低，无法执行 v2 source-level normalization。')
    target_rms = 10.0 ** (float(target_dbfs) / 20.0)
    return (audio * (target_rms / current)).astype(np.float32)

def sample_v2_target_extra_atten_db(target_distance_m, config, rng):
    d0, d1 = config['src_distance_range']
    d = float(np.clip(target_distance_m, d0, d1))
    if d1 <= d0:
        progress = 1.0
    else:
        progress = (d - d0) / (d1 - d0)
    p_near = float(config['v2_quiet_prob_near'])
    p_far = float(config['v2_quiet_prob_far'])
    p_quiet = p_near + progress * (p_far - p_near)
    if rng.rand() >= p_quiet:
        return 0.0
    lo, hi = config['v2_quiet_atten_db_range']
    return float(rng.uniform(lo, hi))

def make_target_early_rir(rir_target_mic0, config):
    fs = int(config['fs'])
    early_len = int(config['early_rir_ms'] * fs / 1000)
    rel_threshold = float(config.get('rir_significant_rel_threshold', 0.0001))
    h = np.asarray(rir_target_mic0, dtype=np.float32)
    direct_idx = first_significant_rir_index(h, rel_threshold=rel_threshold)
    h_early = np.zeros_like(h, dtype=np.float32)
    end = min(len(h), direct_idx + early_len)
    h_early[direct_idx:end] = h[direct_idx:end]
    return h_early

def make_sensor_noise(shape, target_rms_dbfs, rng, eps=1e-12):
    x = rng.standard_normal(shape).astype(np.float32)
    target_rms = 10.0 ** (float(target_rms_dbfs) / 20.0)
    for ch in range(x.shape[0]):
        rms = _rms(x[ch], eps=eps)
        x[ch] *= float(target_rms / max(rms, eps))
    return x.astype(np.float32)

def make_joint_task_mixture(target, interferers, noise, rir, config, rng, noise_type, target_distance_m, eps=1e-08):
    num_speakers = 1 + len(interferers)
    level_mode = str(config['level_mode'])
    target_proc = np.asarray(target, dtype=np.float32)
    interferer_proc_list = [np.asarray(x, dtype=np.float32) for x in interferers]
    target_source_rms_dbfs = float('nan')
    target_extra_atten_db = 0.0
    if level_mode == 'distance_aware':
        source_lo, source_hi = config['v2_source_rms_dbfs_range']
        target_source_rms_dbfs = float(rng.uniform(source_lo, source_hi))
        target_proc = normalize_audio_to_rms_dbfs(target_proc, target_source_rms_dbfs)
        target_extra_atten_db = sample_v2_target_extra_atten_db(target_distance_m=target_distance_m, config=config, rng=rng)
        target_proc = (target_proc * 10.0 ** (-target_extra_atten_db / 20.0)).astype(np.float32)
        normalized_interferers = []
        for interferer in interferer_proc_list:
            src_level = float(rng.uniform(source_lo, source_hi))
            normalized_interferers.append(normalize_audio_to_rms_dbfs(interferer, src_level))
        interferer_proc_list = normalized_interferers
    elif level_mode != 'peak_normalized':
        raise ValueError(f'未知 level_mode: {level_mode}')
    target_full = add_pyreverb(target_proc, rir[:, 0])
    interferer_full_list = []
    for i, interferer in enumerate(interferer_proc_list):
        src_idx = i + 1
        interferer_full = add_pyreverb(interferer, rir[:, src_idx])
        interferer_full_list.append(interferer_full)
    if noise_type == 'point':
        noise_src_idx = num_speakers
        noise_full = add_pyreverb(noise, rir[:, noise_src_idx])
    elif noise_type == 'diffuse':
        noise_full = make_diffuse_noise_multichannel(noise=noise, config=config, rng=rng)
    else:
        raise ValueError(f'未知 noise_type: {noise_type}')
    delay = first_significant_rir_index(rir[0, 0], config['rir_significant_rel_threshold'])
    target_early_ref = np.pad(target_proc, (delay, 0))[:len(target_proc)]
    if level_mode == 'peak_normalized':
        amp = float(rng.uniform(config['amp'][0], config['amp'][1]))
        target_ref_peak = float(np.max(np.abs(target_full[0]))) + eps
        target_full = amp * target_full / target_ref_peak
        target_early_ref = amp * target_early_ref / target_ref_peak
        interferer_full_list = [amp * x / target_ref_peak for x in interferer_full_list]
        noise_full = amp * noise_full / target_ref_peak
    target_energy = np.sum(target_full[0] ** 2) + eps
    interferer_sir_db_list = []
    interferer_scaled_list = []
    for interferer_full in interferer_full_list:
        interferer_energy = np.sum(interferer_full[0] ** 2) + eps
        interferer_sir_db = float(rng.uniform(config['interferer_sir_range'][0], config['interferer_sir_range'][1]))
        alpha_interferer = np.sqrt(target_energy / interferer_energy) * 10.0 ** (-interferer_sir_db / 20.0)
        interferer_scaled_list.append(alpha_interferer * interferer_full)
        interferer_sir_db_list.append(interferer_sir_db)
    noise_energy = np.sum(noise_full[0] ** 2) + eps
    noise_snr_db = float(rng.uniform(config['noise_snr_range'][0], config['noise_snr_range'][1]))
    alpha_noise = np.sqrt(target_energy / noise_energy) * 10.0 ** (-noise_snr_db / 20.0)
    noise_full_scaled = alpha_noise * noise_full
    mixture = target_full.copy()
    for interferer_scaled in interferer_scaled_list:
        mixture = mixture + interferer_scaled
    mixture = mixture + noise_full_scaled
    sensor_noise_rms_dbfs_pre_clip = float('nan')
    if level_mode == 'distance_aware' and bool(config.get('v2_sensor_noise_enabled', False)):
        sensor_lo, sensor_hi = config['v2_sensor_noise_rms_dbfs_range']
        sensor_noise_rms_dbfs_pre_clip = float(rng.uniform(sensor_lo, sensor_hi))
        sensor_noise = make_sensor_noise(shape=mixture.shape, target_rms_dbfs=sensor_noise_rms_dbfs_pre_clip, rng=rng)
        mixture = mixture + sensor_noise
    clean_target = target_early_ref
    max_abs = max(float(np.max(np.abs(mixture))), float(np.max(np.abs(clean_target))), eps)
    final_scale = 1.0
    if max_abs > 1.0:
        final_scale = 1.0 / max_abs
        mixture = mixture * final_scale
        clean_target = clean_target * final_scale
        target_full = target_full * final_scale
    mix_info = {'level_mode': level_mode, 'noise_snr_db': noise_snr_db, 'interferer_sir_db': interferer_sir_db_list, 'target_source_rms_dbfs': target_source_rms_dbfs, 'target_extra_atten_db': float(target_extra_atten_db), 'target_received_rms_dbfs': _rms_dbfs(target_full[0]), 'sensor_noise_rms_dbfs_pre_clip': sensor_noise_rms_dbfs_pre_clip, 'final_scale': float(final_scale)}
    return (mixture.astype(np.float32), clean_target.astype(np.float32), mix_info)

def init_worker(split_name, save_noisy_dir, save_clean_dir, speaker_ids, speaker_to_files, noise_files, config):
    global _WORKER_CONTEXT
    _WORKER_CONTEXT = {'split_name': split_name, 'save_noisy_dir': save_noisy_dir, 'save_clean_dir': save_clean_dir, 'speaker_ids': speaker_ids, 'speaker_to_files': speaker_to_files, 'noise_files': noise_files, 'config': config}

def process_one_sample(task):
    idx, file_name = task
    ctx = _WORKER_CONTEXT
    split_name = ctx['split_name']
    save_noisy_dir = ctx['save_noisy_dir']
    save_clean_dir = ctx['save_clean_dir']
    speaker_ids = ctx['speaker_ids']
    speaker_to_files = ctx['speaker_to_files']
    noise_files = ctx['noise_files']
    config = ctx['config']
    base_seed = int(config['seed'])
    split_hash = sum((ord(ch) for ch in split_name)) * 1000003
    fs = int(config['fs'])
    target_len = int(config['duration'] * fs)
    last_error = None
    for retry in range(config['sample_max_retries']):
        sample_seed = base_seed + split_hash + idx * 1009 + retry * 9176
        rng = np.random.RandomState(sample_seed)
        random.seed(sample_seed)
        np.random.seed(sample_seed)
        try:
            num_speakers = sample_num_speakers(config, rng)
            sampled_spks = sample_k_different_speakers(np.array(speaker_ids), num_speakers, rng)
            target_spk = sampled_spks[0]
            interferer_spks = sampled_spks[1:]
            target = sample_same_speaker_concat(speaker_id=target_spk, speaker_to_files=speaker_to_files, target_len=target_len, rng=rng, fs=fs)
            interferers = []
            for spk in interferer_spks:
                interferer = sample_same_speaker_concat(speaker_id=spk, speaker_to_files=speaker_to_files, target_len=target_len, rng=rng, fs=fs)
                interferers.append(interferer)
            noise_path = noise_files[rng.randint(0, len(noise_files))]
            noise = read_audio_mono(noise_path, fs)
            noise = random_crop_or_pad(noise, target_len, rng)
            noise_type = 'diffuse' if rng.rand() < float(config['diffuse_noise_prob']) else 'point'
            rir, info = get_rir(config=config, rng=rng, num_speakers=num_speakers, include_noise_source=noise_type == 'point')
            mixture, clean_target, mix_info = make_joint_task_mixture(target=target, interferers=interferers, noise=noise, rir=rir, config=config, rng=rng, noise_type=noise_type, target_distance_m=info['target_distance_m'])
            noisy_path = Path(save_noisy_dir) / file_name
            clean_path = Path(save_clean_dir) / file_name
            wav_subtype = config.get('wav_subtype', 'PCM_16')
            sf.write(str(noisy_path), mixture.T, fs, subtype=wav_subtype)
            sf.write(str(clean_path), clean_target, fs, subtype=wav_subtype)
            return {'filename': file_name, 'num_speakers': num_speakers, 'target_speaker_id': target_spk, 'target_doa_sph_deg': info['target_doa_sph_deg'], 'target_distance_m': info['target_distance_m'], 'interferer_speaker_ids': interferer_spks, 'interferer_doa_sph_deg': info['interferer_doa_sph_deg'], 'interferer_distance_m': info['interferer_distance_m'], 'interferer_sir_db': mix_info['interferer_sir_db'], 'noise_type': noise_type, 'noise_doa_sph_deg': info['noise_doa_sph_deg'], 'noise_distance_m': info['noise_distance_m'], 'noise_snr_db': mix_info['noise_snr_db'], 'room_shape': info['room_shape'], 'room_type': info['room_type'], 'room_dim_x_m': info['room_dim_x_m'], 'room_dim_y_m': info['room_dim_y_m'], 'room_dim_z_m': info['room_dim_z_m'], 'rt60_s': info['rt60_s'], 'rir_mode': info['rir_mode'], 'rir_max_order': info['rir_max_order'], 'rir_length_samples': info['rir_length_samples'], 'level_mode': mix_info['level_mode'], 'target_source_rms_dbfs': mix_info['target_source_rms_dbfs'], 'target_extra_atten_db': mix_info['target_extra_atten_db'], 'target_received_rms_dbfs': mix_info['target_received_rms_dbfs'], 'sensor_noise_rms_dbfs_pre_clip': mix_info['sensor_noise_rms_dbfs_pre_clip'], 'final_scale': mix_info['final_scale']}
        except Exception as e:
            last_error = e
            continue
    raise RuntimeError(f"{split_name}/{file_name} 生成失败，已重试 {config['sample_max_retries']} 次。最后错误: {last_error}")

def build_tasks(num_samples, name_width):
    tasks = []
    for idx in range(num_samples):
        file_name = f'{idx + 1:0{name_width}d}.wav'
        tasks.append((idx, file_name))
    return tasks

def fmt_float(x, ndigits=4):
    if x is None:
        return 'nan'
    try:
        xf = float(x)
        if math.isnan(xf):
            return 'nan'
        return f'{xf:.{ndigits}f}'
    except Exception:
        return 'nan'

def fmt_id_tuple(xs):
    if xs is None or len(xs) == 0:
        return '()'
    return '(' + ','.join((str(x) for x in xs)) + ')'

def fmt_float_tuple(xs, ndigits=4):
    if xs is None or len(xs) == 0:
        return '()'
    return '(' + ','.join((fmt_float(x, ndigits) for x in xs)) + ')'

def fmt_angle_pair(pair, ndigits=4):
    if pair is None:
        return '(nan,nan)'
    phi, theta = pair
    return f'({fmt_float(phi, ndigits)},{fmt_float(theta, ndigits)})'

def fmt_angle_pair_tuple(pairs, ndigits=4):
    if pairs is None or len(pairs) == 0:
        return '()'
    return '(' + ','.join((fmt_angle_pair(p, ndigits) for p in pairs)) + ')'

def save_split_csv(split_root, split_name, results):
    csv_path = Path(split_root) / f'{split_name}.csv'
    fieldnames = ['filename', 'num_speakers', 'target_speaker_id', 'target_doa_sph_deg', 'target_distance_m', 'interferer_speaker_ids', 'interferer_doa_sph_deg', 'interferer_distance_m', 'interferer_sir_db', 'noise_type', 'noise_doa_sph_deg', 'noise_distance_m', 'noise_snr_db', 'room_shape', 'room_type', 'room_dim_x_m', 'room_dim_y_m', 'room_dim_z_m', 'rt60_s', 'rir_mode', 'rir_max_order', 'rir_length_samples', 'level_mode', 'target_source_rms_dbfs', 'target_extra_atten_db', 'target_received_rms_dbfs', 'sensor_noise_rms_dbfs_pre_clip', 'final_scale']
    results = sorted(results, key=lambda x: x['filename'])
    with open(csv_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in results:
            row = {'filename': item['filename'], 'num_speakers': item['num_speakers'], 'target_speaker_id': item['target_speaker_id'], 'target_doa_sph_deg': fmt_angle_pair(item['target_doa_sph_deg']), 'target_distance_m': fmt_float(item['target_distance_m']), 'interferer_speaker_ids': fmt_id_tuple(item['interferer_speaker_ids']), 'interferer_doa_sph_deg': fmt_angle_pair_tuple(item['interferer_doa_sph_deg']), 'interferer_distance_m': fmt_float_tuple(item['interferer_distance_m']), 'interferer_sir_db': fmt_float_tuple(item['interferer_sir_db']), 'noise_type': item['noise_type'], 'noise_doa_sph_deg': fmt_angle_pair(item['noise_doa_sph_deg']), 'noise_distance_m': fmt_float(item['noise_distance_m']), 'noise_snr_db': fmt_float(item['noise_snr_db']), 'room_shape': item['room_shape'], 'room_type': item['room_type'], 'room_dim_x_m': fmt_float(item['room_dim_x_m']), 'room_dim_y_m': fmt_float(item['room_dim_y_m']), 'room_dim_z_m': fmt_float(item['room_dim_z_m']), 'rt60_s': fmt_float(item['rt60_s']), 'rir_mode': item['rir_mode'], 'rir_max_order': item['rir_max_order'], 'rir_length_samples': item['rir_length_samples'], 'level_mode': item['level_mode'], 'target_source_rms_dbfs': fmt_float(item['target_source_rms_dbfs']), 'target_extra_atten_db': fmt_float(item['target_extra_atten_db']), 'target_received_rms_dbfs': fmt_float(item['target_received_rms_dbfs']), 'sensor_noise_rms_dbfs_pre_clip': fmt_float(item['sensor_noise_rms_dbfs_pre_clip']), 'final_scale': fmt_float(item['final_scale'], ndigits=6)}
            writer.writerow(row)
    print(f'[{split_name}] CSV 已保存: {csv_path}')

def generate_split(split_name, num_samples, name_width, save_root, speaker_ids, speaker_to_files, noise_files, config):
    split_root = Path(save_root) / split_name
    save_noisy_dir = split_root / 'noisy'
    save_clean_dir = split_root / 'clean'
    os.makedirs(save_noisy_dir, exist_ok=True)
    os.makedirs(save_clean_dir, exist_ok=True)
    tasks = build_tasks(num_samples=num_samples, name_width=name_width)
    print(f"\n开始生成 {split_name}: {num_samples} 条, 进程数={config['n_jobs']}")
    print(f'[{split_name}] noisy -> {save_noisy_dir}')
    print(f'[{split_name}] clean -> {save_clean_dir}')
    with multiprocessing.Pool(processes=config['n_jobs'], initializer=init_worker, initargs=(split_name, str(save_noisy_dir), str(save_clean_dir), speaker_ids, speaker_to_files, noise_files, config)) as pool:
        iterator = pool.imap_unordered(process_one_sample, tasks, chunksize=20)
        results = list(tqdm(iterator, total=len(tasks), desc=f'Generating {split_name}', mininterval=2.0, maxinterval=10.0, smoothing=0.1))
    print(f'[{split_name}] 音频生成完成: {split_root}')
    save_split_csv(split_root=split_root, split_name=split_name, results=results)

def main():
    os.makedirs(CONFIG['save_root'], exist_ok=True)
    print('准备 DNS3 noise 文件列表...')
    noise_files = find_noise_files(CONFIG['noise_root'])
    print('\n准备训练集 LibriSpeech 索引...')
    train_speaker_ids, train_speaker_to_files = prepare_train_speaker_index(CONFIG)
    print('\n准备验证集 LibriSpeech 索引...')
    valid_speaker_ids, valid_speaker_to_files = prepare_single_split_speaker_index(split_name='valid', csv_path=CONFIG['valid_csv'], expected_subset='dev-clean', config=CONFIG)
    print('\n准备测试集 LibriSpeech 索引...')
    test_speaker_ids, test_speaker_to_files = prepare_single_split_speaker_index(split_name='test', csv_path=CONFIG['test_csv'], expected_subset='test-clean', config=CONFIG)
    generate_split(split_name='train', num_samples=CONFIG['train_num'], name_width=6, save_root=CONFIG['save_root'], speaker_ids=train_speaker_ids, speaker_to_files=train_speaker_to_files, noise_files=noise_files, config=CONFIG)
    generate_split(split_name='valid', num_samples=CONFIG['valid_num'], name_width=4, save_root=CONFIG['save_root'], speaker_ids=valid_speaker_ids, speaker_to_files=valid_speaker_to_files, noise_files=noise_files, config=CONFIG)
    generate_split(split_name='test', num_samples=CONFIG['test_num'], name_width=4, save_root=CONFIG['save_root'], speaker_ids=test_speaker_ids, speaker_to_files=test_speaker_to_files, noise_files=noise_files, config=CONFIG)
    print('\n困难版联合任务数据集合成完成。')
if __name__ == '__main__':
    main()
