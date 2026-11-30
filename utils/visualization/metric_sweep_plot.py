"""绘制扫参折线图并将曲线数据与报告来源随 PNG 保存。"""

import json
import math
from pathlib import Path

from matplotlib import patheffects, rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox


_COLORS = ("#0072B2", "#D55E00", "#009E73", "#64748B", "#CC79A7", "#E69F00", "#56B4E9")
_MARKERS = ("o", "D", "s", "^", "v", "P", "X")
_LINESTYLES = ("-", "--", "-.", ":")
_MARKER_SIZE = 6.2
_PLOT_STYLE = {
    "font.family": "DejaVu Sans",
    "axes.linewidth": 0.75,
    "axes.labelcolor": "#1F2937",
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "xtick.color": "#475569",
    "ytick.color": "#475569",
}


def _layout(figure, axis, title, conditions, note):
    """根据标题、说明和图例的实际尺寸分配画布空间。"""
    left, right = 0.12, 0.955
    pixels_per_pt = figure.dpi / 72
    title_artist = figure.text(left, 1, title, va="top", fontsize=18, weight="bold", color="#111827")
    subtitle = figure.text(left, 1, conditions, va="top", fontsize=9.2, color="#475569")
    footer = figure.text(left, 0, note, va="bottom", fontsize=8, color="#64748B")
    handles, labels = axis.get_legend_handles_labels()
    for columns in range(min(4, len(labels)), 0, -1):
        legend = figure.legend(
            handles, labels, ncols=columns, loc="upper left", frameon=False,
            borderaxespad=0, handlelength=2.55, columnspacing=1.35,
            fontsize=9, labelcolor="#334155",
        )
        renderer = figure.canvas.get_renderer()
        legend_box = legend.get_window_extent(renderer)
        if legend_box.width <= figure.bbox.width * (right - left) or columns == 1:
            break
        legend.remove()

    text = [title_artist, *([subtitle] if conditions else []), *([footer] if note else [])]
    text_boxes = {artist: artist.get_window_extent(renderer) for artist in text}
    required_width = max(legend_box.width, *(box.width for box in text_boxes.values())) / (right - left)
    header_height = sum(text_boxes[artist].height + 5 * pixels_per_pt for artist in text if artist is not footer)
    bottom = 52 * pixels_per_pt + (text_boxes[footer].height if note else 0)
    required_height = (header_height + legend_box.height + 20 * pixels_per_pt + bottom
                       + 0.48 * figure.bbox.height)
    figure.set_size_inches(
        max(figure.bbox.width, required_width) / figure.dpi,
        max(figure.bbox.height, required_height) / figure.dpi,
    )
    height = figure.bbox.height
    top = height - 12 * pixels_per_pt
    for artist in text:
        if artist is footer:
            continue
        artist.set_position((left, top / height))
        top -= text_boxes[artist].height + 5 * pixels_per_pt
    legend.set_bbox_to_anchor((left, top / height))
    top -= legend_box.height + 8 * pixels_per_pt
    footer.set_position((left, 12 * pixels_per_pt / height))
    figure.subplots_adjust(left=left, right=right, top=top / height, bottom=bottom / height)


def _annotate_points(figure, axis, coordinates, values, colors, font_size):
    """在画框内放置可避开标记和其他数值的标签。"""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    bounds = axis.get_window_extent(renderer)
    pixels_per_pt = figure.dpi / 72
    radius = (_MARKER_SIZE / 2 + 1.0) * pixels_per_pt
    occupied = []
    for line in values.values():
        for x, y in zip(coordinates, line):
            if y is not None:
                px, py = axis.transData.transform((x, y))
                occupied.append(Bbox.from_extents(px - radius, py - radius, px + radius, py + radius))

    for index, x in enumerate(coordinates):
        points = sorted((line[index], label) for label, line in values.items() if line[index] is not None)
        side = -1 if index == len(coordinates) - 1 else 1
        offsets = [(9 * side, 0), (-9 * side, 0), (0, 8), (0, -8)]
        for height in (8, 8 + font_size, 8 + 2 * font_size):
            offsets.extend((dx, dy) for dy in (height, -height) for dx in (9 * side, -9 * side, 0))
        for rank, (value, label) in enumerate(points):
            if rank == len(points) - 1:
                preferred = (0, 8)
            elif rank == 0:
                preferred = (0, -8)
            else:
                preferred = (9 * side, 0)
            for dx, dy in (preferred, *offsets):
                annotation = axis.annotate(
                    f"{value:.2f}", (x, value), xytext=(dx, dy), textcoords="offset points",
                    ha="left" if dx > 0 else "right" if dx < 0 else "center",
                    va="bottom" if dy > 0 else "top" if dy < 0 else "center",
                    fontsize=font_size, color=colors[label], zorder=5,
                    path_effects=[patheffects.withStroke(linewidth=2.4, foreground="white")],
                )
                box = annotation.get_window_extent(renderer).padded(pixels_per_pt)
                if (bounds.contains(box.x0, box.y0) and bounds.contains(box.x1, box.y1)
                        and all(not box.overlaps(other) for other in occupied)):
                    occupied.append(box)
                    break
                annotation.remove()


def render_metric_sweep(path, *, x_label, title, conditions, note, series, metadata, style):
    """将对齐的数值和缺测点绘成 PNG，并附上可复现的元数据。"""
    path = Path(path)
    coordinates = metadata["x"]
    values = metadata["values"]
    description = json.dumps(metadata, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    with rc_context(_PLOT_STYLE):
        figure = Figure(figsize=style.get("figure_size_inches", (9.7, 5.65)), dpi=style.get("dpi", 300))
        FigureCanvasAgg(figure)
        try:
            axis = figure.add_subplot()
            colors = {}
            for index, config in enumerate(series):
                name = config["label"]
                line, = axis.plot(
                    coordinates, [math.nan if value is None else value for value in values[name]],
                    color=config.get("color") or _COLORS[index % len(_COLORS)],
                    marker=config.get("marker", _MARKERS[index % len(_MARKERS)]),
                    linestyle=config.get("linestyle", _LINESTYLES[index % len(_LINESTYLES)]),
                    linewidth=2.2, markersize=_MARKER_SIZE, markeredgecolor="white",
                    markeredgewidth=0.7, label=name, zorder=3,
                )
                colors[name] = line.get_color()
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="#E2E8F0", linewidth=0.85)
            for edge in ("top", "right"):
                axis.spines[edge].set_visible(False)
            for edge in ("left", "bottom"):
                axis.spines[edge].set_color("#94A3B8")
            axis.tick_params(which="major", length=4, width=0.75)
            axis.set_xticks(coordinates)
            axis.set_xlabel(x_label, labelpad=9)
            axis.set_ylabel(metadata["units"], labelpad=12)
            axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
            axis.margins(x=0.10, y=0.25)
            _layout(figure, axis, title, conditions, note)
            if style.get("annotate_points", True):
                _annotate_points(figure, axis, coordinates, values, colors, style.get("annotation_font_pt", 14))
            path.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(path, facecolor="white", metadata={"Title": title, "Description": description})
        finally:
            figure.clear()
