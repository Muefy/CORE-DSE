import argparse
import logging
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from p_tqdm import p_map
from torchmetrics.functional.audio.pesq import (
    perceptual_evaluation_speech_quality,
)
from torchmetrics.functional.audio.sdr import (
    scale_invariant_signal_distortion_ratio,
    signal_distortion_ratio,
)
from torchmetrics.functional.audio.stoi import (
    short_time_objective_intelligibility,
)


METRICS = (
    "PESQ",
    "STOI",
    "ESTOI",
    "SDR",
    "SDRi",
    "SISDR",
    "SISDRi",
)


def read_scp(path):
    entries = {}
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                uid, audio_path = line.split(maxsplit=1)
            except ValueError as exc:
                raise ValueError(f"Invalid scp line {line_no} in {path}: {line}") from exc
            entries[uid] = audio_path
    return entries


def first_channel(audio):
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio[:, 0]
    return audio


def to_tensor(audio):
    return torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))


def tensor_to_float(value):
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().item())
    return float(value)


def pesq_mode_and_audio(ref, inf, fs):
    assert ref.shape == inf.shape, (ref.shape, inf.shape)
    if fs == 8000:
        return "nb", fs, ref, inf
    if fs == 16000:
        return "wb", fs, ref, inf
    if fs > 16000:
        ref = librosa.resample(ref, orig_sr=fs, target_sr=16000)
        inf = librosa.resample(inf, orig_sr=fs, target_sr=16000)
        return "wb", 16000, ref, inf
    raise ValueError(f"PESQ sample rate must be 8000 or >= 16000, got {fs}")


def pesq_metric(ref, inf, fs):
    mode, fs, ref, inf = pesq_mode_and_audio(ref, inf, fs)
    try:
        score = perceptual_evaluation_speech_quality(
            to_tensor(inf),
            to_tensor(ref),
            fs,
            mode,
        )
    except Exception as exc:
        logging.warning("[PESQ] failed, returning nan: %s", exc)
        return np.nan
    return tensor_to_float(score)


def stoi_metric(ref, inf, fs, extended=False):
    try:
        score = short_time_objective_intelligibility(
            to_tensor(inf),
            to_tensor(ref),
            fs,
            extended=extended,
        )
    except Exception as exc:
        metric_name = "ESTOI" if extended else "STOI"
        logging.warning("[%s] failed, returning nan: %s", metric_name, exc)
        return np.nan
    return tensor_to_float(score)


def sdr_metric(ref, inf):
    try:
        score = signal_distortion_ratio(
            to_tensor(inf),
            to_tensor(ref),
            zero_mean=True,
            load_diag=1e-8,
        )
    except Exception as exc:
        logging.warning("[SDR] failed, returning nan: %s", exc)
        return np.nan
    return tensor_to_float(score)


def sisdr_metric(ref, inf):
    try:
        score = scale_invariant_signal_distortion_ratio(
            to_tensor(inf),
            to_tensor(ref),
            zero_mean=True,
        )
    except Exception as exc:
        logging.warning("[SISDR] failed, returning nan: %s", exc)
        return np.nan
    return tensor_to_float(score)


def read_audio(path):
    audio, fs = sf.read(path, dtype="float32")
    return first_channel(audio), fs


def check_pair(uid, ref, inf, noisy, fs, fs_inf, fs_noisy):
    assert fs == fs_inf, (uid, fs, fs_inf)
    assert fs == fs_noisy, (uid, fs, fs_noisy)
    assert ref.shape == inf.shape, (uid, ref.shape, inf.shape)
    assert ref.shape == noisy.shape, (uid, ref.shape, noisy.shape)


def process_one_pair(data_pair):
    uid, ref_path, inf_path, noisy_path = data_pair

    ref, fs = read_audio(ref_path)
    inf, fs_inf = read_audio(inf_path)
    noisy, fs_noisy = read_audio(noisy_path)
    check_pair(uid, ref, inf, noisy, fs, fs_inf, fs_noisy)

    enhanced_sdr = sdr_metric(ref, inf)
    noisy_sdr = sdr_metric(ref, noisy)
    enhanced_sisdr = sisdr_metric(ref, inf)
    noisy_sisdr = sisdr_metric(ref, noisy)

    scores = {
        "PESQ": pesq_metric(ref, inf, fs),
        "STOI": stoi_metric(ref, inf, fs, extended=False),
        "ESTOI": stoi_metric(ref, inf, fs, extended=True),
        "SDR": enhanced_sdr,
        "SDRi": enhanced_sdr - noisy_sdr,
        "SISDR": enhanced_sisdr,
        "SISDRi": enhanced_sisdr - noisy_sisdr,
    }
    return uid, scores


def infer_noisy_path(inf_path):
    path = Path(inf_path)
    candidates = []

    parts = list(path.parts)
    for index, part in enumerate(parts):
        lower = part.lower()
        if lower == "enhanced":
            candidate_parts = parts.copy()
            candidate_parts[index] = "noisy"
            candidates.append(Path(*candidate_parts))

    name_candidates = [
        path.name.replace("_enhanced", "_noisy"),
        path.name.replace("enhanced", "noisy"),
    ]
    for name in name_candidates:
        if name != path.name:
            candidates.append(path.with_name(name))

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return None


def resolve_noisy_scp(inf_scp, noisy_scp):
    if noisy_scp:
        return noisy_scp
    candidate = Path(inf_scp).with_name("noisy.scp")
    if candidate.exists():
        return str(candidate)
    return None


def build_data_pairs(ref_scp, inf_scp, noisy_scp):
    refs = read_scp(ref_scp)
    infs = read_scp(inf_scp)
    noisys = read_scp(noisy_scp) if noisy_scp else None

    data_pairs = []
    for uid, inf_path in infs.items():
        if uid not in refs:
            raise KeyError(f"{uid} exists in inf_scp but not in ref_scp")

        if noisys is not None:
            if uid not in noisys:
                raise KeyError(f"{uid} exists in inf_scp but not in noisy_scp")
            noisy_path = noisys[uid]
        else:
            noisy_path = infer_noisy_path(inf_path)
            if noisy_path is None:
                raise ValueError(
                    "SDRi/SISDRi require noisy audio. Pass --noisy_scp or place "
                    "noisy.scp next to inf_scp."
                )

        data_pairs.append((uid, refs[uid], inf_path, noisy_path))
    return data_pairs


def write_results(ret, output_dir):
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    writers = {metric: (outdir / f"{metric}.scp").open("w") for metric in METRICS}
    try:
        for uid, score in ret:
            for metric in METRICS:
                writers[metric].write(f"{uid} {score[metric]}\n")
    finally:
        for writer in writers.values():
            writer.close()

    with (outdir / "RESULTS.txt").open("w") as f:
        for metric in METRICS:
            mean_score = np.nanmean([score[metric] for uid, score in ret])
            f.write(f"{metric}: {mean_score:.4f}\n")

    print(f"Overall evaluation results written to {outdir / 'RESULTS.txt'}", flush=True)


def main(args):
    noisy_scp = resolve_noisy_scp(args.inf_scp, args.noisy_scp)
    data_pairs = build_data_pairs(args.ref_scp, args.inf_scp, noisy_scp)

    if args.nj == 1:
        ret = [process_one_pair(data_pair) for data_pair in data_pairs]
    else:
        ret = p_map(
            process_one_pair,
            data_pairs,
            num_cpus=args.nj,
        )

    write_results(ret, args.output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ref_scp",
        type=str,
        required=True,
        help="scp file containing reference clean speech paths",
    )
    parser.add_argument(
        "--inf_scp",
        type=str,
        required=True,
        help="scp file containing enhanced speech paths",
    )
    parser.add_argument(
        "--noisy_scp",
        type=str,
        default=None,
        help="scp file containing noisy speech paths for SDRi and SISDRi",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="output directory for metric scp files and RESULTS.txt",
    )
    parser.add_argument(
        "--nj",
        type=int,
        default=8,
        help="number of parallel workers",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=1000,
        help="kept for CLI compatibility with calculate_intrusive.py",
    )
    args = parser.parse_args()

    main(args)
