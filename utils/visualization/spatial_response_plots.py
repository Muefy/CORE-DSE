"""绘制空间响应曲线、角频热图、方位俯仰网格和输入输出语谱图。"""

import re
from pathlib import Path

import numpy as np

from utils.analysis.spatial_metrics import power_db
from utils.visualization.plotting_common import plt, save_figure


DEFAULT_STYLE = {"dpi": 200, "output_formats": ["png"]}
MODE_LABELS = {
    "beam": ("Beam response", "Source"),
    "spectrum": ("Steering scan", "Query"),
    "ambiguity": ("Spatial ambiguity response", "Interferer"),
}
POWER_LABELS = {
    "output_power": "Output power",
    "gain_db": "Power gain (dB)",
    "matched_output_power": "Matched output power",
    "matched_gain_db": "Matched power gain (dB)",
}


def _save(figure, output_dir, name, style):
    """保存单幅图并回收画布。"""
    try:
        return save_figure(figure, Path(output_dir) / name, style)
    finally:
        plt.close(figure)


def _quality_values(record):
    """读取可绘制的数值质量指标，跳过元数据和空值。"""
    excluded = {
        "scan_index", "point_index", "index", "sample_id", "target_index", "num_speakers",
        "input_power", "matched_input_power", "reference_channel", *POWER_LABELS,
    }
    values = {
        key: value for key, value in record.items()
        if key not in excluded and not key.endswith(("_deg", "_seconds"))
        and isinstance(value, (int, float, np.number)) and not isinstance(value, bool)
    }
    return {**values, **record.get("quality", {})}


def _metric_curves(records):
    """收集已计算的功率和可用质量指标，每个扫描点对应一个值。"""
    for key in POWER_LABELS:
        values = np.array([record.get(key, np.nan) for record in records], dtype=np.float64)
        if np.isfinite(values).any():
            yield key, values, POWER_LABELS[key]
    quality = [_quality_values(record) for record in records]
    for key in dict.fromkeys(key for row in quality for key in row):
        values = np.array([row.get(key, np.nan) for row in quality], dtype=np.float64)
        if np.isfinite(values).any():
            yield key, values, key


def _markers(truth_doas, query_doa):
    """标注真实声源位置及固定给模型的查询方向。"""
    markers = []
    for index, doa in enumerate(truth_doas, start=1):
        label = "True source" if len(truth_doas) == 1 else f"True source {index}"
        markers.append((doa, label, "#b95622"))
    if query_doa is not None:
        markers.append((query_doa, "Fixed query", "#35826b"))
    return markers


def _draw_lines(axes, angles, markers, component, *, polar=False):
    """在线图、极坐标图和角频热图上标注方向。"""
    for doa, label, color in markers:
        angle = float(doa[component])
        if component == 0:
            angle %= 360.0
        if polar or angles[0] <= angle <= angles[-1]:
            axes.axvline(np.deg2rad(angle) if polar else angle, ls="--", lw=1.1, color=color, label=label)
    if axes.get_legend_handles_labels()[1]:
        axes.legend(loc="best", fontsize="small")


def _plot_curve(output_dir, name, label, title, angles, values, axis, axis_label, markers, style):
    """保存一维直角和极坐标响应。"""
    paths = []
    component = 0 if axis == "azimuth" else 1
    figure, axes = plt.subplots(figsize=(7.4, 4.1), constrained_layout=True)
    axes.plot(angles, values, color="#2f5d92", marker="o" if len(angles) < 6 else None)
    axes.set(xlabel=axis_label, ylabel=label, title=title)
    axes.grid(alpha=0.25)
    _draw_lines(axes, angles, markers, component)
    paths.extend(_save(figure, output_dir, name, style))

    figure, axes = plt.subplots(figsize=(5.6, 5.4), subplot_kw={"projection": "polar"}, constrained_layout=True)
    radial = power_db(values) if name in {"output_power", "matched_output_power"} else values
    radial_label = label + " (dB)" if name in {"output_power", "matched_output_power"} else label
    theta = np.deg2rad(angles)
    if axis == "azimuth":
        axes.set_theta_zero_location("N")
        axes.set_theta_direction(-1)
        intervals = np.diff(np.r_[angles, angles[0] + 360.0])
        if len(angles) >= 3 and np.allclose(intervals, intervals[0]):
            theta = np.r_[theta, theta[0] + 2.0 * np.pi]
            radial = np.r_[radial, radial[0]]
    else:
        axes.set_thetamin(-90)
        axes.set_thetamax(90)
    axes.plot(theta, radial, color="#2f5d92", marker="o" if len(angles) < 6 else None)
    axes.set_title(f"{title}\n{radial_label}")
    _draw_lines(axes, angles, markers, component, polar=True)
    paths.extend(_save(figure, output_dir, f"{name}_polar", style))
    return paths


def _plot_grid(output_dir, name, label, title, azimuths, elevations, values, indices, source, markers, style):
    """按原方位、俯仰坐标绘制一项二维角度网格响应。"""
    figure, axes = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    image = axes.pcolormesh(azimuths, elevations, values[indices], shading="auto", cmap="viridis")
    figure.colorbar(image, ax=axes, label=label)
    axes.set(xlabel=f"{source} azimuth (deg)", ylabel=f"{source} elevation (deg)", title=title)
    for doa, marker_label, color in markers:
        azimuth, elevation = float(doa[0]) % 360.0, float(doa[1])
        if azimuths[0] <= azimuth <= azimuths[-1] and elevations[0] <= elevation <= elevations[-1]:
            axes.scatter(azimuth, elevation, s=46, color=color, edgecolors="white", label=marker_label)
    if axes.get_legend_handles_labels()[1]:
        axes.legend(loc="best", fontsize="small")
    return _save(figure, output_dir, f"{name}_azimuth_elevation", style)


def _plot_frequency_maps(output_dir, records, frequencies, angles, axis, axis_label, title, markers, style, peak_db):
    """保存扫描角与频率对应的线性功率、归一化对数功率和增益。"""
    output = np.stack([record["output_frequency_power"] for record in records], axis=-1)
    gain = np.stack([record["frequency_gain_db"] for record in records], axis=-1)
    output_db = power_db(output)
    maps = (
        ("output_spectrum_linear", "Output STFT power", output, "viridis"),
        ("output_spectrum_normalized_db", "Output STFT power (dB re. peak)", output_db - peak_db, "viridis"),
        ("output_spectrum_gain_db", "Output / input STFT power gain (dB)", gain, "RdBu_r"),
    )
    paths = []
    for name, label, matrix, cmap in maps:
        figure, axes = plt.subplots(figsize=(7.6, 4.5), constrained_layout=True)
        limits = {}
        if name == "output_spectrum_gain_db":
            bound = max(1.0, np.max(np.abs(matrix)))
            limits = {"vmin": -bound, "vmax": bound}
        image = axes.pcolormesh(angles, frequencies / 1000.0, matrix, cmap=cmap, shading="auto", **limits)
        figure.colorbar(image, ax=axes, label=label)
        axes.set(xlabel=axis_label, ylabel="Frequency (kHz)", title=title)
        _draw_lines(axes, angles, markers, 0 if axis == "azimuth" else 1)
        paths.extend(_save(figure, output_dir, name, style))
    return paths


def _plot_comparison(output_dir, frequencies, comparison, title, style):
    """用共享坐标和强度参考对比所选扫描点的输入、输出语谱图。"""
    input_db = power_db(comparison["input_stft_power"])
    output_db = power_db(comparison["output_stft_power"])
    peak = max(np.max(input_db), np.max(output_db))
    times = np.asarray(comparison["times_seconds"])
    direction = comparison.get("scan_doa_deg")
    if direction is not None:
        title += f" ({float(direction[0]):g}° az, {float(direction[1]):g}° el)"
    figure, axes = plt.subplots(2, 1, figsize=(8, 6.3), sharex=True, sharey=True, constrained_layout=True)
    figure.suptitle(title)
    for panel, matrix, label in zip(axes, (input_db, output_db), ("Reference microphone", "Model output")):
        image = panel.pcolormesh(times, frequencies / 1000.0, matrix - peak, shading="auto",
                                 cmap="magma", vmin=-75.0, vmax=0.0)
        panel.set(ylabel="Frequency (kHz)", title=label)
    axes[-1].set_xlabel("Time (s)")
    figure.colorbar(image, ax=axes, label="STFT power (dB re. shared peak)")
    return _save(figure, output_dir, "input_output_spectrogram", style)


def plot_responses(output_dir, records, frequencies_hz, scan_mode, *, grid_shape=None, comparison=None,
                   axis="azimuth", truth_doas=(), query_doa=None, style=None):
    """依据扫描坐标保存一维响应或二维角度网格，并生成角频图与语谱对照。"""
    if not records or axis not in {"azimuth", "elevation"}:
        raise ValueError("绘制空间响应需要扫描记录及有效扫描坐标轴")
    if scan_mode not in MODE_LABELS:
        raise ValueError(f"未知空间响应模式：{scan_mode}")
    style = {**DEFAULT_STYLE, **(style or {})}
    title, source = MODE_LABELS[scan_mode]
    frequencies = np.asarray(frequencies_hz, dtype=np.float64)
    markers = _markers(truth_doas, query_doa)
    peak_db = power_db(max(np.max(row["output_frequency_power"]) for row in records))
    paths = []
    if grid_shape is not None:
        azimuths = np.unique([row["scan_azimuth_deg"] for row in records])
        elevations = np.unique([row["scan_elevation_deg"] for row in records])
        coordinates = {(row["scan_azimuth_deg"], row["scan_elevation_deg"]): i for i, row in enumerate(records)}
        if len(coordinates) != len(records) or len(azimuths) * len(elevations) != len(records):
            raise ValueError("二维角度网格必须覆盖无重复的所有方位和俯仰组合")
        indices = np.array([[coordinates[(az, el)] for az in azimuths] for el in elevations])
        for key, values, label in _metric_curves(records):
            name = re.sub(r"[^a-zA-Z0-9_-]+", "_", key)
            paths.extend(_plot_grid(output_dir, name, label, title, azimuths, elevations,
                                    values, indices, source, markers, style))
        direction = (comparison or {}).get("scan_doa_deg")
        elevation_index = np.argmin(np.abs(elevations - (float(direction[1]) if direction is not None else 0.0)))
        records = [records[index] for index in indices[elevation_index]]
        title = f"{title} at elevation {elevations[elevation_index]:g}°"
        axis = "azimuth"
    else:
        records = sorted(records, key=lambda row: row[f"scan_{axis}_deg"])
        angles = np.asarray([row[f"scan_{axis}_deg"] for row in records])
        for key, values, label in _metric_curves(records):
            name = re.sub(r"[^a-zA-Z0-9_-]+", "_", key)
            paths.extend(_plot_curve(output_dir, name, label, title, angles, values, axis,
                                     f"{source} {axis} (deg)", markers, style))
    angles = np.asarray([row[f"scan_{axis}_deg"] for row in records])
    paths.extend(_plot_frequency_maps(output_dir, records, frequencies, angles, axis,
                                      f"{source} {axis} (deg)", title, markers, style, peak_db))
    if comparison is not None:
        paths.extend(_plot_comparison(output_dir, frequencies, comparison, "Input and output spectrograms", style))
    return paths
