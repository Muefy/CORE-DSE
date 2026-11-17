"""校验单份两阶段 Probe 配置，沿用普通训练字段并展开阶段二的有效参数。"""

import copy
import inspect
import tempfile
from pathlib import Path

import yaml
from omegaconf import OmegaConf

from utils.training.training_config import apply_config_overrides, load_training_config, validate_constructor


WORKFLOW_KINDS = {"jnf_probe", "spatial_probe"}


def probe_stage2_enabled(config):
    """读取当前配置是否运行 Probe 第二阶段，缺省沿用旧实验的规则。"""
    kind = config.get("workflow_kind")
    if kind != "spatial_probe":
        return kind == "jnf_probe"
    partial = config["probe"].get("train_on_partial_doa", False)
    if type(partial) is not bool:
        raise ValueError("probe.train_on_partial_doa 必须为布尔值")
    return config["network_config"].get("doa_injection_depth", 6) == 6 or partial


def effective_stage_config(config, stage):
    """从完整 Probe 配置派生阶段参数，不修改共享原始配置。"""
    if stage not in {"stage1", "stage2"}:
        raise ValueError("Probe 阶段必须是 stage1 或 stage2")
    result = {key: copy.deepcopy(value) for key, value in config.items() if key not in {"probe", "workflow_kind"}}
    if stage == "stage2":
        options = config["probe"]
        result["trainer"].update(epochs=options["epochs"], clip_grad_norm=options["clip_grad_norm"])
        for key in ("optimizer", "scheduler", "loss"):
            result[key] = copy.deepcopy(options[key])
        result["runtime"]["init_checkpoint"] = None
    return result


def load_probe_training_config(path, model_class, dataset_class, loss_class, probe_class,
                               probe_loss_class, expected_task,
                               overrides=None, replace_sections=None):
    """从覆盖后的 YAML 读取工作流，保留根参数作为 stage1 并校验两阶段组件。"""
    raw = apply_config_overrides(OmegaConf.load(Path(path)), overrides, replace_sections)
    workflow_kind = raw.get("workflow_kind")
    if not isinstance(workflow_kind, str) or workflow_kind not in WORKFLOW_KINDS:
        raise ValueError("Probe YAML 必须显式填写 workflow_kind: jnf_probe 或 spatial_probe")
    workflow_task = {"jnf_probe": "extraction_2d", "spatial_probe": "extraction_3d"}[workflow_kind]
    if workflow_task != expected_task:
        raise ValueError(f"YAML workflow_kind={workflow_kind!r} 要求任务 {workflow_task}，与入口 {expected_task} 不一致")
    if "task" in raw and raw["task"] != expected_task:
        raise ValueError("Probe 配置 task 与入口绑定任务不一致")
    raw["task"] = expected_task
    loaded = OmegaConf.to_container(raw, resolve=True, throw_on_missing=True)
    if not isinstance(loaded.get("probe"), dict):
        raise ValueError("Probe 配置必须提供 probe 参数节")
    probe = loaded["probe"]
    required = {"epochs", "optimizer", "scheduler", "clip_grad_norm", "loss", "feature_names"}
    allowed = required | ({"crm_decode_clip"} if workflow_kind == "jnf_probe" else {"train_on_partial_doa"})
    if set(probe) - allowed or required - set(probe):
        raise ValueError(f"probe 参数不完整或存在未知项：{set(probe) ^ required}")
    if type(probe["epochs"]) is not int or probe["epochs"] < 1:
        raise ValueError("probe.epochs 必须为正整数")
    for name in ("optimizer", "scheduler", "loss"):
        if not isinstance(probe[name], dict):
            raise ValueError(f"probe.{name} 必须为参数映射")
    names = probe["feature_names"]
    expected = ["ce"] if workflow_kind == "jnf_probe" else ["ce", *(f"layer_{index}" for index in range(1, 7))]
    if names != expected:
        raise ValueError(f"本入口 probe.feature_names 必须为 {expected}")
    if workflow_kind == "jnf_probe":
        value = probe.setdefault("crm_decode_clip", 0.999999)
        if type(value) not in (int, float) or not 0 < value < 1:
            raise ValueError("probe.crm_decode_clip 必须在 (0,1) 内")
    else:
        if loaded["network_config"].get("spatialnet_num_layers", 6) != 6:
            raise ValueError("三维 Probe 工作流要求 SpatialNet 主干为六层")
        probe_stage2_enabled(loaded)
        depth = loaded["network_config"].setdefault("doa_injection_depth", 6)
        if type(depth) is not int or not 0 <= depth <= 6:
            raise ValueError("doa_injection_depth 必须为 0～6 的整数")
        mode = loaded["network_config"].setdefault("layer_condition_fusion_mode", "zero_condition")
        if mode not in {"zero_condition", "remove"}:
            raise ValueError("layer_condition_fusion_mode 必须为 zero_condition 或 remove")
    expected_loss = "crm" if workflow_kind == "jnf_probe" else "complex_spectrum"
    if probe["loss"].get("kind") != expected_loss:
        raise ValueError(f"本 Probe 入口要求原生 {expected_loss} MSE")
    validate_constructor(probe_loss_class, probe["loss"], "Probe 损失")
    signature = inspect.signature(model_class)
    if "spectral_input_type" in signature.parameters:
        loaded["network_config"].setdefault("spectral_input_type", signature.parameters["spectral_input_type"].default)
    # 临时单文件只用于复用普通校验；用户始终维护一份完整 YAML。
    with tempfile.TemporaryDirectory(prefix="core_probe_config_") as folder:
        temporary = Path(folder) / "config.yaml"
        normal = effective_stage_config(loaded, "stage1")
        temporary.write_text(yaml.safe_dump(normal, allow_unicode=True, sort_keys=False), encoding="utf-8")
        checked = load_training_config(temporary, model_class, dataset_class, loss_class, expected_task)
        checked["probe"], checked["workflow_kind"] = copy.deepcopy(probe), workflow_kind
        stage2 = effective_stage_config(checked, "stage2")
        temporary.write_text(yaml.safe_dump(stage2, allow_unicode=True, sort_keys=False), encoding="utf-8")
        validated = load_training_config(temporary, model_class, dataset_class, probe_loss_class, expected_task)
        checked["probe"].update({key: copy.deepcopy(validated[key]) for key in ("optimizer", "scheduler", "loss")})
        checked["probe"]["clip_grad_norm"] = validated["trainer"]["clip_grad_norm"]
    if probe_class is None:
        raise ValueError("Probe 入口尚未显式导入实际读出器")
    return checked
