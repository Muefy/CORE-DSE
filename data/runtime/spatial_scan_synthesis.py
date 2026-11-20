"""合成单源与双源扫角数据，使用统一时基和整套共同电平。"""

import hashlib
import math
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml
from tqdm import tqdm

from data.acoustics.plane_wave import fractional_delay, plane_wave_delays
from data.acoustics.rir_rendering import render_rir
from data.mixing.level_control import energy, matching_gain, sample_value
from data.mixing.target_signal import convolve_audio, finite_array, make_targets
from data.output.audio_paths import REFERENCE_TYPES, sample_number
from data.output.dataset_writer import (
    append_metadata,
    atomic_json,
    write_audio_sample,
    write_jsonl_manifest,
    write_split_manifest,
)
from data.runtime.random_seed import make_rng
from data.scene.array_geometry import direction_to_unit, get_array_positions


def _number(value, name):
    """读取有限标量，拒绝范围及布尔设置。"""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} 必须为数值")
    return sample_value(value, name, None)


def _integer(value, name, minimum):
    """读取有下限的整数配置。"""
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} 必须是至少为 {minimum} 的整数")
    return value


def _path(base, value, name):
    """按配置所在目录解析显式给出的路径。"""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"请填写 {name}")
    return (base / Path(value).expanduser()).resolve()


def _millidegrees(value, name):
    """将角度转为千分之一度，和标准 CSV 的精度保持一致。"""
    degrees = _number(value, name)
    result = round(degrees * 1000)
    if not math.isclose(degrees, result / 1000, rel_tol=0, abs_tol=1.0e-10):
        raise ValueError(f"{name} 最多保留三位小数")
    return result


def _direction(value):
    """核验方位和俯仰后返回一对以度为单位的角度。"""
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("target_doa_deg 必须是 [方位角, 俯仰角]")
    azimuth, elevation = (_millidegrees(angle, "target_doa_deg") for angle in value)
    if not 0 <= azimuth < 360000 or not -90000 <= elevation <= 90000:
        raise ValueError("方位角须在 [0,360)，俯仰角须在 [-90,90]")
    return [azimuth / 1000, elevation / 1000]


def _angle_grid(scan, target_doa):
    """生成升序角度轴，双源实验纳入目标同向点。"""
    axis = scan.get("axis", "azimuth")
    if axis not in ("azimuth", "elevation"):
        raise ValueError("scan.axis 必须为 azimuth 或 elevation")
    azimuth = axis == "azimuth"
    lower, upper = (0, 359000) if azimuth else (-90000, 90000)
    start, stop = scan.get("start_deg"), scan.get("stop_deg")
    start = lower if start is None else _millidegrees(start, "scan.start_deg")
    stop = upper if stop is None else _millidegrees(stop, "scan.stop_deg")
    step = _millidegrees(scan.get("step_deg", 1.0), "scan.step_deg")
    fixed = _millidegrees(scan.get("fixed_angle_deg", 0.0), "scan.fixed_angle_deg")
    valid_span = 0 <= start <= stop < 360000 if azimuth else -90000 <= start <= stop <= 90000
    if not valid_span or step < 1:
        raise ValueError("扫描范围不合法，扫描间隔须至少为 0.001°")
    valid_fixed = -90000 <= fixed <= 90000 if azimuth else 0 <= fixed < 360000
    if not valid_fixed:
        raise ValueError("扫描时固定的另一角度超出范围")
    grid = range(start, stop + 1, step)
    values = list(grid)
    if target_doa is not None:
        if not azimuth or fixed != 0 or target_doa[1] != 0:
            raise ValueError("双源扫角只支持水平面，目标和干扰俯仰角均须为 0°")
        target_azimuth = round(target_doa[0] * 1000)
        if not start <= target_azimuth <= stop:
            raise ValueError("干扰扫描范围必须包含目标角度")
        if target_azimuth not in grid:
            values.append(target_azimuth)
            values.sort()
    return axis, fixed / 1000, [value / 1000 for value in values]


def _read_material(base, spec, name, sample_rate, frames):
    """读取指定 WAV 窗口与通道，并记录实际选段的内容身份。"""
    path = _path(base, spec.get("path"), f"materials.{name}.path")
    channel = _integer(spec.get("channel", 0), f"materials.{name}.channel", 0)
    start_seconds = _number(spec.get("start_seconds", 0.0), f"materials.{name}.start_seconds")
    if start_seconds < 0:
        raise ValueError(f"{name} 的起始时间不能为负")
    start = round(start_seconds * sample_rate)
    with sf.SoundFile(path) as source:
        if source.format not in ("WAV", "WAVEX", "RF64"):
            raise ValueError(f"素材须为 WAV：{path}")
        if source.samplerate != sample_rate or channel >= source.channels:
            raise ValueError(f"素材采样率或通道与配置不符：{path}")
        if start + frames > len(source):
            raise ValueError(f"素材没有足够长度覆盖所选区间：{path}")
        source.seek(start)
        waveform = source.read(frames, dtype="float32", always_2d=True)[:, channel]
    if waveform.shape != (frames,):
        raise ValueError(f"素材实际读取长度与配置不符：{path}")
    energy(waveform, name)
    encoded = np.ascontiguousarray(waveform, dtype="<f4")
    info = {"path": str(path), "channel": channel, "start_sample": start, "num_samples": frames,
            "waveform_sha256": hashlib.sha256(encoded.tobytes()).hexdigest()}
    return waveform, info


def _room_geometry(room, positions):
    """核验共享房间、阵列中心及两源径向距离。"""
    dimensions = finite_array(room["dimensions_m"], "room.dimensions_m", 1)
    center = finite_array(room["array_center_m"], "room.array_center_m", 1)
    distance = _number(room["source_distance_m"], "room.source_distance_m")
    if dimensions.shape != (3,) or center.shape != (3,) or distance <= 0:
        raise ValueError("房间和阵列中心须为三维坐标，声源径向距离须为正")
    microphones = center + positions
    if np.any(center <= 0) or np.any(center >= dimensions):
        raise ValueError("阵列中心必须在房间内")
    if np.any(microphones <= 0) or np.any(microphones >= dimensions):
        raise ValueError("全部麦克风必须在房间内")
    return dimensions, center, microphones, distance


def _source_renderer(config, writer_config, positions, speed, seed):
    """构造使用共享阵列坐标、时基和电平约定的单源渲染器。"""
    if config["propagation"] == "plane_wave":
        def render(waveform, direction):
            """以 Mic 0 为相对时延原点渲染平面波。"""
            delays = plane_wave_delays(positions, direction, speed)
            observation = fractional_delay(waveform, delays, writer_config["sample_rate"])
            return observation, waveform, {"tdoa_seconds": delays}
        return render

    room = config["room"]
    dimensions, center, microphones, distance = _room_geometry(room, positions)
    rt60 = _number(room["rt60_seconds"], "room.rt60_seconds")
    settings = {
        **writer_config,
        "sound_speed": speed,
        "early_ms": _number(room.get("early_ms", 50.0), "room.early_ms"),
        "significant_threshold": _number(room.get("significant_threshold", 0.0001), "room.significant_threshold"),
        "hybrid_max_order": _integer(room.get("hybrid_max_order", 3), "room.hybrid_max_order", 0),
    }
    common_scene = {"room_dimensions": dimensions, "microphone_positions_m": microphones,
                    "noise_position_m": None, "rt60_requested_s": rt60, "rir_mode": room.get("rir_mode", "ism")}
    reference_type, = settings["target_type"]

    def render(waveform, direction):
        """按统一房间原点卷积一个声源并获取 Mic 0 参考。"""
        source = center + distance * direction_to_unit(*direction)
        scene = {**common_scene, "speaker_positions_m": [source]}
        rng = make_rng(seed, "test", 0, "spatial_scan_rir")
        kwargs = {"trim_to_first_arrival": False}
        direct_rir = None
        if reference_type == "direct":
            rir, info, direct_rirs = render_rir(scene, settings, rng, include_direct=True, **kwargs)
            direct_rir = direct_rirs[0]
        else:
            rir, info = render_rir(scene, settings, rng, **kwargs)
        observation = convolve_audio(waveform, rir[:, 0])
        mic0_arrival = info["direct_arrival_samples_after_trim"][0][0]
        dry_delay = round(mic0_arrival) if reference_type == "dry" else None
        targets, reference_delay = make_targets(
            waveform, rir[0, 0], settings, direct_rir=direct_rir, dry_delay_samples=dry_delay,
        )
        if reference_type == "direct":
            reference_delay = mic0_arrival
        elif reference_type == "dry":
            reference_delay = dry_delay
        return observation, targets[reference_type], {
            "source_position_m": source,
            "reference_delay_samples": reference_delay,
            "backend": info,
        }
    return render


def _stage_scan(temporary, values, axis, fixed, target_doa, sir_db, dry_sources, render):
    """逐角度保存未统一限幅的波形，保留固定目标和逐点信干比。"""
    target, interferer = dry_sources
    fixed_source = None if target_doa is None else render(target, target_doa)
    peak, points = 0.0, []
    for index, value in enumerate(tqdm(values, desc="渲染空间扫角", unit="角"), 1):
        direction = [value, fixed] if axis == "azimuth" else [fixed, value]
        scanned, scanned_ref, scanned_info = render(target if fixed_source is None else interferer, direction)
        directions = [direction]
        mixture, references, source_info = scanned, [scanned_ref], [scanned_info]
        interferer_gain, actual_sir = None, None
        if fixed_source is not None:
            wanted, wanted_ref, wanted_info = fixed_source
            interferer_gain = matching_gain(wanted[0], scanned[0], sir_db, "干扰 Mic 0")
            scaled_interferer = scanned * interferer_gain
            actual_sir = 10 * (math.log10(energy(wanted[0])) - math.log10(energy(scaled_interferer[0])))
            directions = [target_doa, direction]
            mixture = wanted + scaled_interferer
            references, source_info = [wanted_ref, scanned_ref * interferer_gain], [wanted_info, scanned_info]
        waveform = np.vstack((mixture, references)).astype(np.float32)
        if not np.isfinite(waveform).all():
            raise ValueError(f"未限幅的扫角信号包含非有限值：{value:g}°")
        peak = max(peak, float(np.max(np.abs(waveform))))
        sample_id = sample_number(index, len(values))
        np.save(temporary / f"{sample_id}.npy", waveform, allow_pickle=False)
        points.append({"sample_id": sample_id, "scan_value_deg": value, "speaker_doas_deg": directions,
                       "measured_sir_db": actual_sir, "interferer_gain": interferer_gain, "sources": source_info})
    if peak <= 0:
        raise ValueError("扫角波形全静音")
    return peak, points


def _write_scan(temporary, writer_config, channels, points, gain):
    """把统一缩放后的音频写入标准测试目录及六列清单。"""
    split = temporary / "test"
    split.mkdir()
    with write_split_manifest(temporary, "test", len(points)) as append_row, \
            write_jsonl_manifest(split / "annotations.jsonl") as annotations:
        for point in tqdm(points, desc="写入空间扫角", unit="角"):
            sid = point["sample_id"]
            staged_waveform = temporary / f"{sid}.npy"
            waveform = np.load(staged_waveform, allow_pickle=False) * gain
            directions = point["speaker_doas_deg"]
            reference_type, = writer_config["target_type"]
            targets = {reference_type: waveform[channels:]}
            row, stats, paths = write_audio_sample(temporary, "test", sid, waveform[:channels],
                                                    targets, directions, writer_config)
            append_row(row, paths)
            append_metadata(annotations, {"sample_id": sid, "target_paths_by_type": paths, "audio": stats})
            staged_waveform.unlink()
    (split / ".staging").rmdir()
    return split


def generate_spatial_scan(config_path):
    """读取配置，生成并发布一套可供空间响应推理加载的数据。"""
    config_path = Path(config_path).expanduser().resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict):
        raise ValueError("空间扫角配置必须为 YAML 映射")
    mode, propagation = config.get("mode", "beam"), config.get("propagation", "room")
    if mode not in ("beam", "ambiguity") or propagation not in ("room", "plane_wave"):
        raise ValueError("mode 须为 beam 或 ambiguity，propagation 须为 room 或 plane_wave")
    config["propagation"] = propagation
    reference_type = config.get("reference_type")
    if reference_type is None:
        reference_type = "early_reb" if propagation == "room" else "direct"
    if reference_type not in REFERENCE_TYPES or (propagation == "plane_wave" and reference_type == "early_reb"):
        raise ValueError("reference_type 须为 early_reb、direct 或 dry，平面波使用 direct 或 dry")
    output = _path(config_path.parent, config.get("output_root"), "output_root")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"扫角输出目录已存在：{output}")
    sample_rate = _integer(config.get("sample_rate", 16000), "sample_rate", 1)
    duration = _number(config.get("duration_seconds", 10.0), "duration_seconds")
    frames = round(duration * sample_rate)
    peak_limit = _number(config.get("peak_limit", 0.9), "peak_limit")
    speed = _number(config.get("sound_speed", 343.0), "sound_speed")
    if frames <= 0 or speed <= 0 or not 0 < peak_limit <= 1:
        raise ValueError("时长、声速或峰值上限不合法")
    seed = _integer(config.get("seed", 10), "seed", 0)
    subtype = config.get("wav_subtype", "PCM_16")
    if subtype not in ("PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"):
        raise ValueError(f"不支持的扫角 WAV 编码：{subtype!r}")
    writer_config = {"sample_rate": sample_rate, "peak_limit": peak_limit,
                     "target_type": [reference_type], "wav_subtype": subtype}
    array = config.get("array", {"array_id": "A"})
    positions = get_array_positions(array)
    target_doa = _direction(config.get("target_doa_deg", [60.0, 0.0])) if mode == "ambiguity" else None
    sir_db = _number(config.get("sir_db", 0.0), "sir_db") if mode == "ambiguity" else None
    axis, fixed, values = _angle_grid(config.get("scan", {}), target_doa)
    materials = config.get("materials", {})
    target, target_info = _read_material(config_path.parent, materials.get("target", {}), "target", sample_rate, frames)
    interferer, interferer_info = None, None
    if target_doa is not None:
        interferer, interferer_info = _read_material(config_path.parent, materials.get("interferer", {}),
                                                    "interferer", sample_rate, frames)
    render = _source_renderer(config, writer_config, positions, speed, seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as folder:
        temporary = Path(folder)
        peak, points = _stage_scan(temporary, values, axis, fixed, target_doa, sir_db, (target, interferer), render)
        gain = min(1.0, peak_limit / peak)
        split = _write_scan(temporary, writer_config, len(positions), points, gain)
        atomic_json(split / "scan.json", {
            "schema": 1, "mode": mode, "propagation": propagation, "axis": axis, "axis_values_deg": values,
            "fixed_angle_deg": fixed, "fixed_source_doa_deg": target_doa, "requested_sir_db": sir_db,
            "angle_convention": {"azimuth_deg": "[0,360), +Y=0, +X=90", "elevation_deg": "[-90,90], +Z positive"},
            "array_id": array["array_id"], "microphone_positions_m": positions, "num_channels": len(positions),
            "reference_channel": 0, "reference_type": reference_type, "sample_rate": sample_rate,
            "num_samples": frames, "wav_subtype": subtype, "sound_speed": speed, "seed": seed,
            "material": {"target": target_info, "interferer": interferer_info},
            "room": config.get("room") if propagation == "room" else None,
            "peak_limit": peak_limit, "peak_before_limiting": peak, "global_gain": gain, "points": points,
        })
        # 先独占创建输出目录，再一次性发布已经校验的测试目录。
        output.mkdir()
        try:
            split.rename(output / "test")
        except OSError:
            if not any(output.iterdir()):
                output.rmdir()
            raise
    return output
