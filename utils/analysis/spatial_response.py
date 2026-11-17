"""组织三类空间响应的输入、扫描点、功率与语音指标和运行产物。"""

import csv
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import soundfile as sf

from data.scene.array_geometry import direction_to_unit, get_array_positions
from utils.data.data_contract import parse_integer, parse_speaker_directions
from utils.evaluation.evaluation_output import METRIC_FIELDS
from utils.inference.inference_config import METRIC_GROUPS, absolute_path, read_inference_options, read_json, write_yaml
from utils.inference.inference_data import audio_identity, build_samples, file_sha256, read_sample
from utils.inference.inference_output import write_csv, write_json
from utils.runtime.progress_display import ProgressDisplay, phase_fields


TITLES = {"beam": "广义波束响应", "spectrum": "导向扫描", "ambiguity": "空间模糊响应"}
FREQUENCY_FIELDS = ("input_frequency_power", "output_frequency_power", "frequency_gain_db")
ANGLE_FIELDS = (
    "scan_azimuth_deg", "scan_elevation_deg", "query_azimuth_deg", "query_elevation_deg",
    "target_azimuth_deg", "target_elevation_deg", "interferer_azimuth_deg", "interferer_elevation_deg",
)
POWER_FIELDS = ("input_power", "output_power", "gain_db", "matched_input_power", "matched_output_power", "matched_gain_db")
RESPONSE_FIELDS = ("point_index", "sample_id", *ANGLE_FIELDS, *POWER_FIELDS)


def _beam_signal_parameters(signal):
    """读取所选信号的参数块，兼容已有的平铺信号配置。"""
    from utils.analysis.spatial_signals import SIGNAL_KINDS

    if not isinstance(signal, dict):
        raise ValueError("signal 必须为配置映射")
    kind = signal.get("kind")
    if kind == "dataset":
        return {}
    if kind not in SIGNAL_KINDS:
        raise ValueError(f"未知的 signal.kind：{kind!r}")
    if not any(name in signal for name in SIGNAL_KINDS):
        return signal
    parameters = signal.get(kind)
    if not isinstance(parameters, dict):
        raise ValueError(f"signal.{kind} 必须为所选信号的参数映射")
    return parameters


def _load_config(mode, config_path, overrides):
    """读取分析配置，补齐公共指标开关并解析路径。"""
    from omegaconf import OmegaConf

    path = Path(config_path).expanduser().resolve()
    config = OmegaConf.to_container(read_inference_options(path, overrides), resolve=True, throw_on_missing=True)
    config["mode"] = mode
    if not config.get("experiment_dir"):
        raise ValueError("请填写 experiment_dir")
    config["experiment_dir"] = str(absolute_path(config["experiment_dir"], path.parent))
    shared = {"checkpoint": {"metric": "loss", "rank": 1, "file": None},
              "runtime": {"device": "auto", "gpu_ids": [0], "cpu_threads": 4, "metric_device": "cpu",
                          "seed": 10, "deterministic": False},
              "resources": {"root": None}}
    for key, defaults in shared.items():
        config[key] = {**defaults, **config.get(key, {})}
    checkpoint = config["checkpoint"]
    if (checkpoint["metric"] not in {"loss", "pesq", "si_sdr"}
            or type(checkpoint["rank"]) is not int or checkpoint["rank"] < 1
            or (checkpoint["file"] is not None and (not isinstance(checkpoint["file"], str) or not checkpoint["file"].strip()))):
        raise ValueError("checkpoint.metric、checkpoint.rank 或 checkpoint.file 无效")
    runtime = config["runtime"]
    if runtime["device"] not in {"auto", "cpu", "cuda"} or runtime["metric_device"] not in {"cpu", "cuda"}:
        raise ValueError("推理或语音质量指标的设备设置无效")
    if type(runtime["cpu_threads"]) is not int or runtime["cpu_threads"] < 1:
        raise ValueError("runtime.cpu_threads 必须是正整数")
    if not isinstance(runtime["gpu_ids"], list) or any(type(index) is not int or index < 0 for index in runtime["gpu_ids"]):
        raise ValueError("runtime.gpu_ids 必须是非负整数设备编号列表")
    if type(runtime["seed"]) is not int or runtime["seed"] < 0 or type(runtime["deterministic"]) is not bool:
        raise ValueError("runtime.seed 必须为非负整数，runtime.deterministic 必须为布尔值")

    requested = config.get("metrics", {})
    if set(requested) - set(METRIC_GROUPS):
        raise ValueError("metrics 包含未知指标类别")
    for group, switches in requested.items():
        if set(switches) - METRIC_GROUPS[group] or any(type(enabled) is not bool for enabled in switches.values()):
            raise ValueError(f"metrics.{group} 包含未知指标或非布尔开关")
    config["metrics"] = {
        group: {name: requested.get(group, {}).get(name, False) for name in sorted(names)}
        for group, names in METRIC_GROUPS.items()
    }
    source = config.setdefault("input", {})
    signal = config.setdefault("signal", {"kind": "dataset"})
    parameters = _beam_signal_parameters(signal) if mode == "beam" else {}
    if mode != "beam" or signal["kind"] == "dataset":
        if not source.get("csv_path"):
            raise ValueError("当前分析需要填写 input.csv_path")
        source["csv_path"] = str(absolute_path(source["csv_path"], path.parent))
        if not Path(source["csv_path"]).is_file():
            raise FileNotFoundError(f"测试索引不存在：{source['csv_path']}")
    if mode == "spectrum" and (not isinstance(source.get("sample_id"), str) or not source["sample_id"].strip()):
        raise ValueError("input.sample_id 必须为非空字符串，保留前导零")
    if parameters.get("wav_path") is not None:
        parameters["wav_path"] = str(absolute_path(parameters["wav_path"], path.parent))
    if config["resources"]["root"] is not None:
        config["resources"]["root"] = str(absolute_path(config["resources"]["root"], path.parent))
    if type(config.get("save_wav", False)) is not bool:
        raise ValueError("save_wav 必须为布尔值")
    return config


def analysis_entry_main(mode, config_path, overrides=None):
    """从项目入口启动独立的冻结实验分析进程。"""
    from utils.analysis.spatial_inference import run_frozen_analysis

    try:
        return run_frozen_analysis(_load_config(mode, config_path, overrides))
    except Exception as error:
        return {"status": "failed", "run_dir": None, "error": f"{type(error).__name__}: {error}"}


def _axis_values(spec, name):
    """把固定角或等步长区间展开为合法的方位或俯仰序列。"""
    bounds = (0, 360) if name == "azimuth" else (-90, 90)
    limits = spec if isinstance(spec, list) else [spec]
    if (len(limits) not in (1, 3)
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in limits)):
        raise ValueError(f"scan.{name} 需要一个固定角或 [起点, 终点, 步长]")
    angles = limits[:2] if len(limits) == 3 else limits
    if any(not bounds[0] <= angle <= bounds[1] for angle in angles) or (name == "azimuth" and 360 in angles):
        raise ValueError(f"scan.{name} 超出方向范围")
    if len(limits) == 1:
        return [float(limits[0])]
    start, end, step = limits
    if step <= 0 or end < start:
        raise ValueError(f"scan.{name} 要求正步长和升序区间")
    count = math.floor((end - start) / step + 1e-9) + 1
    values = [round(start + index * step, 10) for index in range(count)]
    if len(set(values)) != count:
        raise ValueError(f"scan.{name} 步长低于角度精度")
    return values


def _direction(value):
    """读取以度为单位的 [方位, 俯仰]。"""
    return tuple(parse_speaker_directions([value], speaker_count=1)[0])


def _scan_grid(scan, dimension, *, physical=False):
    """保持方位为快轴，为联合扫描保留可重塑的网格形状。"""
    azimuths = _axis_values(scan.get("azimuth", [0, 359, 1]), "azimuth")
    elevations = _axis_values(scan.get("elevation", 0), "elevation")
    if dimension == 2 and (len(elevations) > 1 or (not physical and elevations != [0.0])):
        raise ValueError("二维模型只扫描方位，模型查询俯仰必须为零")
    grid = (len(elevations), len(azimuths)) if len(azimuths) > 1 and len(elevations) > 1 else None
    if physical and grid:
        raise ValueError("波束响应一次只扫描一个物理角度轴")
    axis = "elevation" if len(elevations) > 1 and len(azimuths) == 1 else "azimuth"
    return [(azimuth, elevation) for elevation in elevations for azimuth in azimuths], axis, grid


def _source_directions(path):
    """读取标准索引中按源排列的方向，保留单目标读取器裁出的干扰方向。"""
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"sample_id", "speaker_doas_deg", "target_index", "num_speakers"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"测试索引缺少 CORE_DSE 方向列：{path}")
        return {
            row["sample_id"].strip(): (
                [tuple(pair) for pair in parse_speaker_directions(row["speaker_doas_deg"])],
                parse_integer(row["target_index"], "target_index") if row["target_index"].strip() else 0,
            )
            for row in reader
        }


def _make_point(sample, scan, query, target, others=()):
    """创建一个扫描点并分别保留查询角和物理方向。"""
    return {"sample": sample, "scan": scan, "query": query, "target": target,
            "interferer": others[0] if others else (None, None)}


def _dataset_scan(config, dataset, model):
    """从项目格式的索引和扫描清单建立语音实验的扫描点。"""
    mode, path = config["mode"], Path(dataset["csv_path"])
    source = config["input"]
    manifest_path = path.with_name("scan.json")
    manifest = read_json(manifest_path) if manifest_path.is_file() else None
    if mode != "spectrum":
        if manifest is None or manifest.get("schema") != 1 or manifest.get("mode") != mode:
            raise ValueError(f"{TITLES[mode]}需要对应合成模式的 scan.json：{manifest_path}")
    if manifest is not None and manifest.get("schema") == 1:
        if (manifest["sample_rate"] != model["sample_rate"] or manifest["num_channels"] != model["num_channels"]):
            raise ValueError("扫描集采样率或通道数与模型不一致")
        dataset["target_channel"] = manifest["reference_channel"]

    full_directions = _source_directions(path)
    samples = build_samples(
        dataset, model["task"], for_evaluation=True,
        sample_ids=[source["sample_id"]] if mode == "spectrum" else None,
        target_type=source.get("target_type"),
    )
    identity = {"csv_path": str(path), "csv_sha256": file_sha256(path),
                "target_type": source.get("target_type") or (manifest or {}).get("reference_type"),
                "audio": [{"sample_id": sample["sample_id"], "mixture": sample["mixture_identity"],
                           "references": sample["target_identities"]} for sample in samples]}
    if manifest is not None:
        identity.update(scan_manifest=manifest, scan_manifest_sha256=file_sha256(manifest_path))
    if mode == "spectrum":
        sample, = samples
        directions, target_index = full_directions[sample["sample_id"]]
        others = [pair for index, pair in enumerate(directions) if index != target_index]
        queries, axis, grid = _scan_grid(config["scan"], model["dimension"])
        points = [_make_point(sample, query, query, directions[target_index], others) for query in queries]
        return points, axis, grid, directions, None, identity

    axis = manifest["axis"]
    if axis not in {"azimuth", "elevation"}:
        raise ValueError(f"未知的扫描集角度轴：{axis}")
    if axis == "elevation" and (mode == "ambiguity" or model["dimension"] == 2):
        raise ValueError("俯仰扫描集仅支持三维广义波束响应")
    coordinate = 0 if axis == "azimuth" else 1
    declared = {point["sample_id"]: point for point in manifest["points"]}
    if (len(declared) != len(manifest["points"]) or set(declared) != {sample["sample_id"] for sample in samples}):
        raise ValueError("scan.json 中的扫描点必须与测试索引一一对应")
    query = _direction(config["query_doa_deg"]) if mode == "beam" else _direction(manifest["fixed_source_doa_deg"])
    points = []
    for sample in samples:
        sample_id = sample["sample_id"]
        directions, target_index = full_directions[sample_id]
        required_count = 2 if mode == "ambiguity" else 1
        if (len(directions) != required_count or sample["num_speakers"] != required_count
                or target_index != 0 or not sample["target_paths"]):
            raise ValueError(f"扫描点的源数、目标编号或目标参考无效：{sample_id}")
        declaration = declared[sample_id]
        if ([list(pair) for pair in directions] != declaration["speaker_doas_deg"]
                or directions[-1][coordinate] != declaration["scan_value_deg"]):
            raise ValueError(f"scan.json 与测试索引的物理方向不一致：{sample_id}")
        if mode == "ambiguity" and (directions[0] != query or any(pair[1] != 0 for pair in directions)):
            raise ValueError("模糊响应要求目标方向固定，目标与干扰均在水平面")
        points.append(_make_point(sample, directions[-1], query, directions[0], directions[1:]))
    points.sort(key=lambda point: point["scan"][coordinate])
    values = [point["scan"][coordinate] for point in points]
    if len(set(values)) != len(points) or len({point["scan"][1 - coordinate] for point in points}) != 1:
        raise ValueError("扫描集应每点只改变同一角度轴，且角度不可重复")
    if mode == "ambiguity" and query[0] not in values:
        raise ValueError("双源扫描集缺少目标与干扰同向点")
    return points, axis, None, (), query, identity


def _ideal_scan(config, model):
    """生成理想激励及单轴物理扫描点，不在扫描点之间改变源波形。"""
    from utils.analysis.spatial_signals import make_probe

    directions, axis, _ = _scan_grid(config["scan"], model["dimension"], physical=True)
    query = _direction(config["query_doa_deg"])
    positions = get_array_positions(config["array"])
    if len(positions) != model["num_channels"]:
        raise ValueError("理想激励阵列通道数与模型不一致")
    signal = {**_beam_signal_parameters(config["signal"]), "kind": config["signal"]["kind"]}
    probe = make_probe(signal, model["sample_rate"])
    identity = {"microphone_positions_m": positions.tolist(), "signal": signal}
    if signal.get("wav_path"):
        identity["source_audio"] = audio_identity(signal["wav_path"])
    return [_make_point(None, direction, query, direction) for direction in directions], axis, query, positions, probe, identity


def _coordinates(point):
    """按结果表字段顺序展开扫描、查询、目标和干扰方向。"""
    return dict(zip(ANGLE_FIELDS, (*point["scan"], *point["query"], *point["target"], *point["interferer"])))


def _publication_dir(experiment, model, mode):
    """分配本轮独立目录，避免复用其他角度或检查点的结果。"""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{stamp}_{uuid4().hex[:8]}"
    directory = Path(experiment) / "analysis" / Path(model["checkpoint"]["file"]).stem / mode / run_id
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def _save_results(directory, records, metric_rows, meter, axis, grid, comparison):
    """保存可按 point_index 对齐的角度表、长表指标和逐频数组。"""
    write_csv(directory / "response.csv", ({key: record.get(key) for key in RESPONSE_FIELDS}
                                           for record in records), RESPONSE_FIELDS)
    write_csv(directory / "metrics.csv", metric_rows, ("point_index", *METRIC_FIELDS))
    values = {key: np.stack([record[key] for record in records]) for key in FREQUENCY_FIELDS}
    angles = {key: np.asarray([record[key] for record in records], dtype=np.float64) for key in ANGLE_FIELDS}
    powers = {key: np.asarray([record[key] for record in records], dtype=np.float64)
              for key in POWER_FIELDS if key in records[0]}
    output_db = 10 * np.log10(values["output_frequency_power"] + 1e-12)
    np.savez_compressed(
        directory / "response.npz", frequencies_hz=meter.frequencies_hz,
        point_index=np.asarray([record["point_index"] for record in records]),
        sample_id=np.asarray([record["sample_id"] for record in records]),
        scan_axis=axis, grid_shape=np.asarray(grid or (), dtype=np.int64),
        normalized_output_spectrum_db=output_db - output_db.max(), **angles, **powers, **values,
        **{f"comparison_{key}": value for key, value in (comparison or {}).items()},
    )


def execute(config, inference):
    """逐角执行冻结模型，使用浮点输出统计响应并发布图表。"""
    from data.acoustics.plane_wave import plane_wave_delays
    from utils.analysis.spatial_metrics import ResponseMeter
    from utils.visualization.spatial_response_plots import plot_responses

    model, mode = inference.metadata, config["mode"]
    dataset = {"csv_path": config["input"].get("csv_path"), "sample_rate": model["sample_rate"],
               "num_channels": model["num_channels"], "dimension": model["dimension"],
               "target_channel": model["target_channel"], "target_count": 1}
    reference_channel = config.get("reference_channel")
    if reference_channel is None:
        reference_channel = model.get("reference_channel", model["target_channel"])
    if type(reference_channel) is not int or not 0 <= reference_channel < model["num_channels"]:
        raise ValueError("reference_channel 超出输入通道范围")

    probe, grid, truth = None, None, ()
    if mode == "beam" and config["signal"]["kind"] != "dataset":
        points, axis, query, positions, probe, identity = _ideal_scan(config, model)
    else:
        points, axis, grid, truth, query, identity = _dataset_scan(config, dataset, model)
    if not points:
        raise ValueError("没有可分析的扫描点")
    if model["dimension"] == 2 and query is not None and query[1] != 0.0:
        raise ValueError("二维模型的查询俯仰角必须为零")
    margin = config.get("analysis_margin_seconds")
    if margin is None and probe is not None:
        margin = _beam_signal_parameters(config["signal"]).get("analysis_margin_seconds")
    if margin is None:
        margin = 0.25 if probe is not None and probe.kind != "lfm" else 0.0
    meter = ResponseMeter(model["sample_rate"], model["stft_length"], model["stft_shift"], margin)
    compare_index = None
    if probe is not None:
        query_unit = direction_to_unit(*query)
        compare_index = max(range(len(points)), key=lambda index: direction_to_unit(*points[index]["scan"]) @ query_unit)

    directory = _publication_dir(config["experiment_dir"], model, mode)
    run = {"status": "running", "mode": mode, "model": model, "input": identity,
           "point_count": len(points), "analysis_margin_seconds": margin, "reference_channel": reference_channel}
    write_yaml(directory / "config.yaml", config)
    write_json(directory / "run.json", run)
    if config.get("save_wav", False):
        (directory / "wav").mkdir()

    records, metrics, comparison = [], [], None
    use_metrics = probe is None and any(any(group.values()) for group in config["metrics"].values())
    display, started = ProgressDisplay(), time.perf_counter()
    try:
        title = f"{TITLES[mode]}推理与评估"
        display.show(title, phase_fields(0, len(points), 0, progress_label="扫描进度", bar=True), force=True)
        if mode == "spectrum":
            fixed_mixture, fixed_reference = read_sample(points[0]["sample"], dataset)
        for index, point in enumerate(points):
            sample, delay = point["sample"], 0.0
            if probe is not None:
                delays = plane_wave_delays(positions, point["scan"], config.get("sound_speed", 343.0))
                mixture, reference, delay = probe.render(delays), None, delays[reference_channel]
            elif mode == "spectrum":
                mixture, reference = fixed_mixture, fixed_reference
            else:
                mixture, reference = read_sample(sample, dataset)
            prediction = inference.predict(mixture, point["query"])
            sample_id = sample["sample_id"] if sample else "ideal"
            powers = meter.measure(mixture[reference_channel], prediction, probe, delay)
            record = {"point_index": index, "sample_id": sample_id, **_coordinates(point), **powers}
            if index == compare_index:
                comparison = {**meter.spectrogram_comparison(mixture[reference_channel], prediction),
                              "scan_doa_deg": point["scan"]}
            if use_metrics:
                rows = inference.metrics(prediction, None if reference is None else reference[0],
                                         mixture, model["sample_rate"], reference_channel)
                record["quality"] = {row["metric"]: row["value"] for row in rows if row["status"] == "ok"}
                metrics.extend({**{key: row.get(key) for key in METRIC_FIELDS},
                                "point_index": index, "sample_id": sample_id, "prediction_index": 0}
                               for row in rows)
            records.append(record)
            if config.get("save_wav", False):
                sf.write(directory / "wav" / f"{index:05d}.wav", prediction, model["sample_rate"], subtype="FLOAT")
            display.show(title, phase_fields(index + 1, len(points), time.perf_counter() - started,
                                             progress_label="扫描进度", bar=True), force=index + 1 == len(points))

        display.show(f"{TITLES[mode]}保存结果", {"扫描点数": len(points)}, force=True)
        _save_results(directory, records, metrics, meter, axis, grid, comparison)
        plot_responses(directory / "plots", records, meter.frequencies_hz, mode, grid_shape=grid, axis=axis,
                       truth_doas=truth, query_doa=query, comparison=comparison, style=config.get("style"))
        write_json(directory / "run.json", {**run, "status": "completed"})
    except BaseException as error:
        status = "cancelled" if isinstance(error, KeyboardInterrupt) else "failed"
        write_json(directory / "run.json", {**run, "status": status, "error": str(error)})
        raise
    finally:
        display.close()
    display.message(f"{TITLES[mode]}结果：{directory}")
    return {"status": "completed", "run_dir": str(directory), "error": None}
