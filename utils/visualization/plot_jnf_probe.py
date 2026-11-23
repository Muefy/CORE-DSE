"""按独立样式绘制 JNF 的 CRM Probe 分图、语谱图总览和论文合图。"""

from __future__ import annotations
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import Colormap
import numpy as np

from utils.visualization.plotting_common import (COMPARISON_STYLE, plot_gates, plot_matrix,
    plot_overview, resolve_cmap, save_figure, waveform_stft)

def _draw_figure(
    matrices: list[np.ndarray],
    limits: list[tuple[float, float]],
    cmaps: list[str | Colormap],
    extent: tuple[float, float, float, float],
    figure_size: tuple[float, float],
) -> plt.Figure:
    """绘制单栏尺寸的 3×2 合图，无 gate 时仅使用五个面板。"""
    if len(matrices) not in {5, 6} or len(limits) != len(matrices) or len(cmaps) != len(matrices):
        raise ValueError("合图应包含五个或六个面板，且色阶、配色数量与面板一致")
    figure, axes = plt.subplots(
        2,
        3,
        figsize=figure_size,
        sharex=True,
        sharey=True,
    )
    figure.subplots_adjust(
        left=0.135,
        right=0.990,
        bottom=0.175,
        top=0.985,
        wspace=0.08,
        hspace=0.10,
    )
    panel_labels = ("(a)", "(b)", "(c)", "(d)", "(e)", "(f)")
    flat_axes = list(axes.flat)
    for index, (axis, matrix, limit, cmap) in enumerate(
        zip(flat_axes[:len(matrices)], matrices, limits, cmaps, strict=True)
    ):
        axis.imshow(
            matrix,
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap=cmap,
            vmin=limit[0],
            vmax=limit[1],
            interpolation="nearest",
            rasterized=True,
        )
        axis.set_xticks(np.linspace(extent[0], extent[1], 3))
        axis.set_yticks(np.linspace(extent[2], extent[3], 3))
        axis.tick_params(direction="out", width=0.5, length=2.0, pad=1.2)
        # 端点刻度向坐标轴内部对齐，避免紧凑多面板中的相邻标签拼接或裁切。
        x_tick_labels = axis.get_xticklabels()
        if x_tick_labels:
            x_tick_labels[0].set_horizontalalignment("left")
            x_tick_labels[-1].set_horizontalalignment("right")
        y_tick_labels = axis.get_yticklabels()
        if y_tick_labels:
            y_tick_labels[0].set_verticalalignment("bottom")
            y_tick_labels[-1].set_verticalalignment("top")
        for spine in axis.spines.values():
            spine.set_linewidth(0.5)
        axis.text(
            0.035,
            0.955,
            panel_labels[index],
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=7.5,
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 0.45},
            zorder=3,
        )
        if index < 3:
            axis.tick_params(labelbottom=False)
        if index % 3 != 0:
            axis.tick_params(labelleft=False)
    for axis in flat_axes[len(matrices):]:
        axis.set_axis_off()
    figure.text(0.565, 0.075, "Time (s)", ha="center", va="center", fontsize=8.5)
    figure.text(
        0.065,
        0.585,
        "Frequency (kHz)",
        ha="center",
        va="center",
        rotation="vertical",
        fontsize=8.5,
    )
    return figure


def _split_styles(config):
    """解析新版独立样式，旧配置沿用固定的合图格式与裁剪规则。"""
    if "individual" in config:
        individual, paper = config["individual"], config["paper"]
        return individual["plots"], individual["style"], paper["style"] if paper["enabled"] else None
    options, common = config["plots"], config["style"]
    paper = None
    if options["comparison"]:
        paper = {name: common[name] for name in (
            "dpi", "spectrogram_cmap", "spectrogram_db_range", "mask_percentile", "feature_cmaps",
            "gate_branches", "gate_head_index",
        )}
        paper.update(output_formats=["png", "pdf"], figure_size_inches=common["comparison_figure_size"],
                     padding_inches=common["comparison_padding_inches"])
    return options, common, paper


def _shared_spectrum_db(spectrum, reference, db_range):
    """把时频幅值变换到以共同峰值为零点的指定色阶。"""
    lower = db_range[0]
    ratio = np.abs(spectrum) / max(reference, 1e-8)
    return np.clip(20 * np.log10(np.maximum(ratio, 10 ** (lower / 20))), lower, 0)


def _plot_paper(model, spectra, masks, captured, root, style):
    """用独立论文样式生成五面板或六面板 JNF 合图。"""
    if not {"model", "probe_ce"} <= masks.keys():
        raise ValueError("JNF 对比合图必须同时捕获 model 与 probe_ce 掩码")
    gates = {name: record["gates"][0].detach().cpu().numpy() for name, record in captured.get("gates", {}).items()}
    selected = style["gate_branches"]
    branches = list(gates) if selected is None else ([selected] if isinstance(selected, str) else list(selected))
    if any(name not in gates for name in branches):
        raise ValueError("JNF 合图指定了不存在的 gate")
    shared = max(float(np.abs(spectra[name]).max()) for name in ("mixture", "target", "model"))
    db_range = style["spectrogram_db_range"]
    matrices = [_shared_spectrum_db(spectra[name], shared, db_range) for name in ("mixture", "target", "model")]
    mask_limit = max(float(np.percentile(np.concatenate([masks[name].ravel() for name in ("model", "probe_ce")]),
                                         style["mask_percentile"])), 1e-8)
    extent = (0, (matrices[0].shape[1] - 1) * model.stft_shift / model.sample_rate, 0, model.sample_rate / 2000)
    images = []
    for branch in branches or [None]:
        panels, limits = list(matrices), [tuple(db_range)] * 3
        if branch is not None:
            gate = gates[branch]
            head = style["gate_head_index"]
            if head is not None and not 0 <= head < len(gate):
                raise ValueError("合图 gate head 越界")
            panels.append(gate.mean(axis=0) if head is None else gate[head])
            limits.append((0, 1))
        panels.extend([masks["probe_ce"], masks["model"]])
        limits.extend([(0, mask_limit)] * 2)
        label = "no_gate" if branch is None else branch.replace(".", "__")
        for cmap in style["feature_cmaps"]:
            cmaps = [style["spectrogram_cmap"]] * 3 + [resolve_cmap(cmap)] * (len(panels) - 3)
            with plt.rc_context(COMPARISON_STYLE):
                figure = _draw_figure(panels, limits, cmaps, extent, tuple(style["figure_size_inches"]))
                try:
                    images.extend(save_figure(figure, root / (label + "_" + cmap), style,
                                              padding_inches=style["padding_inches"]))
                finally:
                    plt.close(figure)
    return images


def plot_jnf_sample(model, mixture, target, outputs, captures, directory, config):
    """绘制JNF独立图与原5/6面板论文合图，返回图片与尺度元数据。"""
    root = Path(directory)
    options, style, paper = _split_styles(config)
    length = mixture.shape[-1]
    spectra = {"mixture": waveform_stft(mixture[:, 0], model), "target": waveform_stft(target, model)}
    spectra.update({name: waveform_stft(value, model) for name, value in outputs.items()})
    images, gate_shapes, masks = [], {}, {}
    for name, captured in captures.items():
        if options["gates"]:
            files, shapes, _ = plot_gates(captured, root / "gates" / name, model, length, style)
            images.extend(files)
            gate_shapes[name] = shapes
        masked = captured.get("masks", {})
        if "complex_mask" in masked:
            mask = np.abs(masked["complex_mask"][0].detach().cpu().numpy())
            masks[name] = mask
            if options["masks"]:
                limit = max(float(np.percentile(mask, style["mask_percentile"])), 1e-8)
                images.extend(plot_matrix(mask, root / "masks" / name / "complex_mask_magnitude", model, length, style["gate_cmap"], (0, limit), style))
                if name == "probe_ce":
                    compressed = masked["compressed_mask"][0].detach().cpu().numpy()
                    percentile = style["mask_percentile"] if "individual" in config else 99.0
                    limit = max(float(np.percentile(np.abs(compressed), percentile)), 1e-8)
                    for part, value in zip(("real", "imag"), compressed):
                        images.extend(plot_matrix(value, root / "masks" / name / ("compressed_crm_" + part), model, length, "coolwarm", (-limit, limit), style))
    db_range = style["spectrogram_db_range"]
    if options["spectrograms"]:
        for name, spectrum in spectra.items():
            matrix = 20*np.log10(np.maximum(np.abs(spectrum), 1e-8))
            matrix -= matrix.max()
            images.extend(plot_matrix(matrix, root / "spectrograms" / name, model, length, style["spectrogram_cmap"], db_range, style))
    reference = max(float(np.abs(value).max()) for value in spectra.values())
    if options["overview"]:
        overview = {name: _shared_spectrum_db(value, reference, db_range) for name, value in spectra.items()}
        images.extend(plot_overview(overview, root / "overview", model, length, style))
    if paper is not None:
        if not {"model", "probe_ce"} <= set(outputs):
            raise ValueError("JNF对比合图必须同时选择 model 与 probe_ce")
        images.extend(_plot_paper(model, spectra, masks, captures["model"], root / "comparison", paper))
    return {"images": images, "gate_shapes": gate_shapes, "mask_shapes": {name:list(value.shape) for name,value in masks.items()}, "spectrogram_reference": reference}
