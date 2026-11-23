"""绘制 SpatialNet 的原生门控、重建语谱图与复谱误差，兼容旧版单图配置。"""

import re
from pathlib import Path

import numpy as np

from utils.visualization.plotting_common import plot_gates, plot_grid, plot_matrix, plot_overview, waveform_stft


_FE_GATE = re.compile(r"spatial_net\.layers\.(\d+)\.condition_fusion_block\.tf_gca")
_CE_GATE = re.compile(r"(spectral_ce_branch|spatial_ce_branch|signal_dix_module|spatial_dix_module)\.blocks\.(\d+)\.tf_gca")
_INTERPRETATION = "原生gate是潜在特征调制；监督Probe重建反映目标信息可解码性，不代表原生目标掩码，也不单独证明TF-GCA因果贡献。"


def _signal_label(name):
    """将输入、目标和已选读出名称转为合图标题。"""
    labels = {"mixture": "Reference microphone", "target": "Target reference", "model": "Model", "probe_ce": "CE Probe"}
    if name.startswith("probe_layer_") and name.removeprefix("probe_layer_").isdigit():
        return f"FE Layer {name.removeprefix('probe_layer_')} Probe"
    return labels.get(name, name)


def _gate_label(name, network_config):
    """根据实际捕获键和冻结配置标注已知的方向条件，不猜测未知层。"""
    match = _CE_GATE.fullmatch(name)
    if match:
        branch, index = match.groups()
        signal = "Spectral" if branch in {"spectral_ce_branch", "signal_dix_module"} else "IPD"
        return f"CE {signal} Block {int(index) + 1}", None
    match = _FE_GATE.fullmatch(name)
    if not match:
        return name, None
    index = int(match[1])
    label = f"FE Layer {index + 1}"
    if "doa_injection_depth" not in network_config:
        return label, None
    depth = network_config["doa_injection_depth"]
    if depth is None:
        depth = network_config.get("spatialnet_num_layers")
    if type(depth) is not int or depth < 0:
        return label, None
    if index < depth:
        return f"{label} (true DOA)", "true_doa"
    if network_config.get("layer_condition_fusion_mode") == "zero_condition":
        return f"{label} (zero condition)", "zero_condition"
    return label, None


def _captured_gates(captures, network_config):
    """读取共享前向实际返回的有限 sigmoid 门控，不补齐缺失块。"""
    tensors = captures.get("model")
    if tensors is None:
        tensors = next(iter(captures.values()), {})
    gates = []
    for key, record in tensors.get("gates", {}).items():
        value = record["gates"].detach().cpu().numpy()
        if value.ndim != 4 or value.shape[0] != 1 or not value.size or not np.isfinite(value).all() or value.min() < 0 or value.max() > 1:
            raise ValueError(f"gate 不是有限 [1,H,F,T] sigmoid 输出：{key}")
        label, condition = _gate_label(key, network_config)
        gates.append((key, label, condition, value[0]))
    return gates


def _relative_db(magnitude, reference):
    """按混合与目标共享参考计算 dB，对静音保持有限。"""
    values = np.asarray(magnitude, dtype=np.float64)
    return 20 * np.log10(np.maximum(values / reference, 1e-8))


def _plot_spatialnet_v2(model, mixture, target, outputs, captures, directory, config, network_config):
    """按独立样式发布门控、复谱误差及两类总览。"""
    root, length = Path(directory), mixture.shape[-1]
    individual = config["individual"]
    options, style = individual["plots"], individual["style"]
    reconstruction, gate_overview = (config["overview"][name] for name in ("reconstruction", "gate_means"))
    images, gate_shapes, gate_labels, gate_conditions = [], {}, {}, {}
    means = {}
    if options["gates"] or gate_overview["enabled"]:
        for key, label, condition, gate in _captured_gates(captures, network_config):
            gate_shapes[key] = [1, *gate.shape]
            gate_labels[key] = label
            if condition is not None:
                gate_conditions[key] = condition
            mean = gate.mean(axis=0)
            means[label] = mean
            if options["gates"]:
                prefix = key.replace(".", "__")
                heads = {f"{label} | Head {index}": matrix for index, matrix in enumerate(gate, 1)}
                images.extend(plot_grid(heads, root / "gates" / f"{prefix}_heads", model, length, style,
                                        cmap=style["gate_cmap"], limits=(0, 1), columns=2, unit_label="Sigmoid gate"))
                images.extend(plot_grid({f"{label} | Mean": mean}, root / "gates" / f"{prefix}_mean",
                                        model, length, style, cmap=style["gate_cmap"], limits=(0, 1), columns=1,
                                        unit_label="Sigmoid gate"))

    reference = None
    if options["spectrograms"] or options["complex_errors"] or reconstruction["enabled"]:
        spectra = {"mixture": waveform_stft(mixture[:, 0], model), "target": waveform_stft(target, model)}
        spectra.update({name: waveform_stft(value, model) for name, value in outputs.items()})
        reference = max(float(np.abs(spectra["mixture"]).max()), float(np.abs(spectra["target"]).max()),
                        float(np.finfo(np.float32).tiny))
        magnitude = {name: _relative_db(np.abs(value), reference) for name, value in spectra.items()}
        if options["spectrograms"]:
            for name, matrix in magnitude.items():
                images.extend(plot_matrix(matrix, root / "spectrograms" / name, model, length, style,
                                          style["spectrogram_cmap"], style["spectrogram_db_range"]))
        if options["complex_errors"]:
            errors = {_signal_label(name): _relative_db(np.abs(spectra[name] - spectra["target"]), reference)
                      for name in outputs}
            images.extend(plot_grid(errors, root / "complex_errors" / "complex_error_comparison", model, length, style,
                                    cmap=style["error_cmap"], limits=style["error_db_range"], columns=2,
                                    unit_label="Complex error magnitude (dB re. shared reference)"))
        if reconstruction["enabled"]:
            overview_style = reconstruction["style"]
            panels = {_signal_label(name): matrix for name, matrix in magnitude.items()}
            images.extend(plot_grid(panels, root / "overview" / "reconstruction_overview", model, length, overview_style,
                                    cmap=overview_style["spectrogram_cmap"], limits=overview_style["spectrogram_db_range"],
                                    columns=overview_style["columns"], unit_label="Magnitude (dB re. shared reference)"))
    if gate_overview["enabled"] and means:
        overview_style = gate_overview["style"]
        images.extend(plot_grid(means, root / "overview" / "gate_means_overview", model, length, overview_style,
                                cmap=overview_style["gate_cmap"], limits=(0, 1), columns=overview_style["columns"],
                                unit_label="Mean sigmoid gate"))
    return {"images": images, "gate_shapes": gate_shapes, "gate_labels": gate_labels, "gate_conditions": gate_conditions,
            "spectrogram_reference": reference, "interpretation": _INTERPRETATION}


def _plot_spatialnet_v1(model, mixture, target, outputs, captures, directory, config):
    """显式指定旧配置时沿用原逐头、逐谱及误差图。"""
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
        "interpretation": _INTERPRETATION}


def plot_spatialnet_sample(model, mixture, target, outputs, captures, directory, config, network_config=None):
    """绘制所选 SpatialNet 重建和门控，按配置结构选择新版或旧版样式。"""
    if "individual" in config:
        return _plot_spatialnet_v2(model, mixture, target, outputs, captures, directory, config, network_config or {})
    return _plot_spatialnet_v1(model, mixture, target, outputs, captures, directory, config)
