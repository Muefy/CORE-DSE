"""统一现场 Probe 图的时频坐标、原有配色、逐头 gate 和图片保存规则。"""

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import torch


PAPER_PALETTE_COLORS = ("#162236", "#355A82", "#729BCA", "#A9CDDA", "#A9D1AF", "#F1DDA3")
COMPARISON_STYLE = {"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 7.5, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white"}


def resolve_cmap(name):
    """保留原 Matplotlib 候选配色及论文主色渐变。"""
    return LinearSegmentedColormap.from_list("core_paper_palette", PAPER_PALETTE_COLORS, N=256) if name == "paper_palette" else matplotlib.colormaps[name]


def save_figure(figure, stem, style, comparison=False, *, padding_inches=None):
    """按各图样式保存，可裁剪留白并兼容旧 JNF 合图的固定格式。"""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    if comparison:
        padding_inches = style["comparison_padding_inches"]
    options = {"bbox_inches": "tight", "pad_inches": padding_inches} if padding_inches is not None else {}
    for suffix in (["png", "pdf"] if comparison else style["output_formats"]):
        path = stem.with_suffix("." + suffix)
        figure.savefig(path, dpi=style["dpi"], facecolor="white", **options)
        paths.append(str(path))
    return paths


def plot_matrix(matrix, stem, model, length, cmap, limits, style):
    """按来源脚本的固定3:2画布绘制有限的时频热力图。"""
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("绘图矩阵必须为有限 [F,T]")
    size = style["figure_size_inches"]
    scale = min(size[0] / 15, size[1] / 10)
    with plt.rc_context({"font.size": 20, "pdf.fonttype": 42, "ps.fonttype": 42}):
        figure, axis = plt.subplots(figsize=size, constrained_layout=True)
        try:
            extent = (0, length / model.sample_rate, 0, model.sample_rate / 2000)
            axis.imshow(matrix, origin="lower", aspect="auto", extent=extent, cmap=resolve_cmap(cmap), vmin=limits[0], vmax=limits[1], interpolation="nearest")
            axis.set_xlabel("Time (s)", fontsize=36*scale, labelpad=14*scale)
            axis.set_ylabel("Frequency (kHz)", fontsize=36*scale, labelpad=14*scale)
            axis.tick_params(labelsize=30*scale, width=1.8*scale, length=10*scale, pad=8*scale)
            for spine in axis.spines.values():
                spine.set_linewidth(1.2*scale)
            return save_figure(figure, stem, style)
        finally:
            plt.close(figure)


def waveform_stft(waveform, model):
    """使用底座原分析窗对重建波形计算复频谱，不读取旧图片或张量文件。"""
    spectrum = torch.stft(waveform, n_fft=model.stft_length, hop_length=model.stft_shift,
        window=model.window, center=True, onesided=True, return_complex=True)
    value = spectrum[0].detach().cpu().numpy()
    if not np.isfinite(value).all():
        raise ValueError("现场 STFT 含非有限值")
    return value


def plot_gates(captures, directory, model, length, style):
    """动态绘制实际存在的所有 Block 与 head，不构造虚假的 gate 或 logits。"""
    images, shapes, arrays = [], {}, {}
    for name, record in captures.get("gates", {}).items():
        value = record["gates"].detach().cpu().numpy()
        if value.ndim != 4 or value.shape[0] != 1 or not np.isfinite(value).all() or value.min() < 0 or value.max() > 1:
            raise ValueError(f"gate 不是有限 [1,H,F,T] sigmoid 输出：{name}")
        gate = value[0]
        arrays[name], shapes[name] = gate, list(value.shape)
        prefix = name.replace(".", "__")
        images.extend(plot_matrix(gate.mean(axis=0), Path(directory) / (prefix + "_mean"), model, length, style["gate_cmap"], (0, 1), style))
        for index, head in enumerate(gate):
            images.extend(plot_matrix(head, Path(directory) / f"{prefix}_head_{index}", model, length, style["gate_cmap"], (0, 1), style))
    return images, shapes, arrays


def plot_overview(matrices, directory, model, length, style):
    """保留来源 SpatialNet 共用色阶的双列重建语谱图总览。"""
    rows = math.ceil(len(matrices) / 2)
    with plt.rc_context({"font.family": "serif", "pdf.fonttype": 42, "ps.fonttype": 42}):
        figure, axes = plt.subplots(rows, 2, figsize=(10, 2.6*rows), sharex=True, sharey=True, squeeze=False, constrained_layout=True)
        try:
            for axis, (name, matrix) in zip(axes.flat, matrices.items()):
                image = axis.imshow(matrix, origin="lower", aspect="auto", extent=(0, length/model.sample_rate, 0, model.sample_rate/2000), cmap=resolve_cmap(style["spectrogram_cmap"]), vmin=style["spectrogram_db_range"][0], vmax=style["spectrogram_db_range"][1], interpolation="nearest")
                axis.set_title(name)
                axis.set_xlabel("Time (s)")
                axis.set_ylabel("Frequency (kHz)")
            for axis in list(axes.flat)[len(matrices):]:
                axis.set_visible(False)
            figure.colorbar(image, ax=list(axes.flat)[:len(matrices)], label="Magnitude (dB re. shared reference)", shrink=.7)
            return save_figure(figure, Path(directory) / "reconstruction_overview", style)
        finally:
            plt.close(figure)


def plot_grid(matrices, stem, model, length, style, *, cmap, limits, columns=2, unit_label=None):
    """在共用时频坐标及色阶下绘制多个面板，支持只绘一个面板。"""
    if not matrices:
        return []
    if type(columns) is not int or columns < 1:
        raise ValueError("时频网格列数必须是正整数")
    columns = min(columns, len(matrices))
    rows = math.ceil(len(matrices) / columns)
    color_map = resolve_cmap(cmap)
    extent = (0, length / model.sample_rate, 0, model.sample_rate / 2000)
    with plt.rc_context({"font.family": "serif", "pdf.fonttype": 42, "ps.fonttype": 42}):
        figure, axes = plt.subplots(rows, columns, figsize=style["figure_size_inches"],
                                    sharex=True, sharey=True, squeeze=False, constrained_layout=True)
        try:
            panels = list(axes.flat)
            used = panels[:len(matrices)]
            for axis, (label, matrix) in zip(used, matrices.items(), strict=True):
                matrix = np.asarray(matrix)
                if matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all():
                    raise ValueError(f"绘图矩阵必须为非空且有限的 [F,T]：{label}")
                image = axis.imshow(matrix, origin="lower", aspect="auto", extent=extent,
                                    cmap=color_map, vmin=limits[0], vmax=limits[1], interpolation="nearest")
                axis.set_title(label)
            for axis in panels[len(matrices):]:
                axis.set_visible(False)
            figure.supxlabel("Time (s)")
            figure.supylabel("Frequency (kHz)")
            if unit_label is not None:
                figure.colorbar(image, ax=used, label=unit_label, shrink=0.7)
            return save_figure(figure, stem, style)
        finally:
            plt.close(figure)
