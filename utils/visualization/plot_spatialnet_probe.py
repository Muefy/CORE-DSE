"""按原SpatialNet面板绘制gate、重建语谱图与复谱误差，不把Probe读出解释为原生掩码。"""

from pathlib import Path
import numpy as np
from utils.visualization.plotting_common import plot_gates, plot_matrix, plot_overview, waveform_stft


def plot_spatialnet_sample(model, mixture, target, outputs, captures, directory, config):
    """使用含噪和目标的共同峰值绘制全部所选输出及原生逐头gate。"""
    root, style, options = Path(directory), config["style"], config["plots"]
    length = mixture.shape[-1]
    spectra = {"mixture": waveform_stft(mixture[:, 0], model), "target": waveform_stft(target, model)}
    spectra.update({name: waveform_stft(value, model) for name, value in outputs.items()})
    reference = max(float(np.abs(spectra["mixture"]).max()), float(np.abs(spectra["target"]).max()), np.finfo(np.float32).tiny)
    floor = reference * 1e-8
    magnitude_db = {name:20*np.log10(np.maximum(np.abs(value), floor)/reference) for name,value in spectra.items()}
    images, gate_shapes = [], {}
    if options["gates"]:
        captured = next(iter(captures.values()))
        files, gate_shapes, _ = plot_gates(captured, root / "gates", model, length, style)
        images.extend(files)
    if options["spectrograms"]:
        for name, matrix in magnitude_db.items():
            images.extend(plot_matrix(matrix, root / "spectrograms" / name, model, length, style["spectrogram_cmap"], style["spectrogram_db_range"], style))
    if options["complex_errors"]:
        for name in outputs:
            error = 20*np.log10(np.maximum(np.abs(spectra[name]-spectra["target"]), floor)/reference)
            images.extend(plot_matrix(error, root / "complex_errors" / name, model, length, style["error_cmap"], style["error_db_range"], style))
    if options["overview"]:
        images.extend(plot_overview(magnitude_db, root / "overview", model, length, style))
    return {"images":images,"gate_shapes":gate_shapes,"spectrogram_reference":reference,
        "interpretation":"原生gate是潜在特征调制；监督Probe重建反映目标信息可解码性，不代表原生目标掩码，也不单独证明TF-GCA因果贡献。"}
