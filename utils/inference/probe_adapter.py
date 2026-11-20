"""将显式绑定的特征 Probe 转为波形输出，严格区分 CRM 解码与直接复频谱重建。"""

from pathlib import Path

import torch
from torch import nn

from utils.inference.inference_data import file_sha256
from utils.inference.inference_config import absolute_path, read_json


def head_name(output_name):
    """把输出变体名称映射为 Probe 内部特征名，不改变目标数量 S。"""
    if output_name == "probe_ce":
        return "ce"
    if output_name.startswith("probe_layer_") and output_name.removeprefix("probe_layer_") in {str(i) for i in range(1, 7)}:
        return output_name.removeprefix("probe_")
    if output_name == "model":
        return None
    raise ValueError(f"未知输出变体：{output_name}")


class ProbeWaveformAdapter(nn.Module):
    """绑定已恢复的底座与 Probe，按输出名称返回同一条混合的完整波形。

    参数:
        model: 入口显式导入并严格恢复的 CORE 底座。
        probe: CRMProbe 或 ComplexSpectrumProbe，普通模型路径可以为 None。
        workflow_kind: normal、jnf_probe 或 spatial_probe。
        decode_clip: 仅 CRMProbe 使用的压缩掩码解码裁剪值。

    输入 mixture 为 [B,C,T]，directions 为 [B] 或 [B,2]；每个输出变体均为
    [B,T] 波形。输出变体名称不是监督目标维度 S。
    """

    def __init__(self, model, probe=None, workflow_kind="normal", decode_clip=0.999999):
        """保存组件与原 Probe 数值规则，不修改底座接口和模型源码。"""
        super().__init__()
        self.model, self.probe = model, probe
        self.workflow_kind = workflow_kind
        self.decode_clip = float(decode_clip)
        if not 0 < self.decode_clip < 1:
            raise ValueError("CRM Probe decode_clip 必须位于 (0,1)")

    def forward_outputs(self, mixture, directions, output_names, capture=False):
        """执行所选输出；SpatialNet 多个读出器共用一次底座特征前向。"""
        if not output_names or len(output_names) != len(set(output_names)):
            raise ValueError("output_names 必须为非空、无重复列表")
        selected = [head_name(name) for name in output_names if name != "model"]
        if selected and self.probe is None:
            raise ValueError("请求 Probe 输出却没有绑定已完成的 Probe")
        outputs, captures = {}, {}
        if self.workflow_kind == "spatial_probe" and selected:
            if not getattr(self.model, "probe_feature_channels", {}):
                raise ValueError("当前 SpatialNet 配置没有可观测的六层 Probe 特征")
            input_scale = None
            if hasattr(self.model, "forward_with_probe_features"):
                waveform, features, input_scale = self.model.forward_with_probe_features(mixture, directions)
            else:
                waveform, features = self.model.forward_with_features(mixture, directions)
            if "model" in output_names:
                outputs["model"] = waveform
            raw = self.probe(features)
            for name in output_names:
                if name != "model":
                    ri = raw[head_name(name)]
                    if input_scale is not None:
                        ri = ri * input_scale
                    outputs[name] = self.model._get_istft(torch.complex(ri[:, 0], ri[:, 1]), mixture.shape[-1])
        else:
            if "model" in output_names:
                outputs["model"] = self.model(mixture, directions)
                if capture and hasattr(self.model, "get_captures"):
                    captures["model"] = self.model.get_captures()
            if selected:
                if self.workflow_kind != "jnf_probe" or selected != ["ce"]:
                    raise ValueError("当前工作流不支持指定的 Probe 输出")
                feature = self.model.extract_ce_feature(mixture, directions)
                compressed = self.probe(feature)
                mask = self.model._get_complex_masks_from_stacked(compressed.clamp(-self.decode_clip, self.decode_clip))
                outputs["probe_ce"] = self.model._get_istft(self.model._get_stft(mixture)[:, 0] * mask, mixture.shape[-1])
                if capture:
                    captures["probe_ce"] = {**self.model.get_captures(), "masks": {
                        "compressed_mask": compressed.detach().cpu(), "complex_mask": mask.detach().cpu()}}
        if capture and self.workflow_kind == "spatial_probe":
            shared = self.model.get_captures()
            captures.update({name: shared for name in output_names})
        for name, waveform in outputs.items():
            if waveform.shape != (mixture.shape[0], mixture.shape[-1]) or not torch.isfinite(waveform).all():
                raise ValueError(f"输出 {name} 波形形状或数值不合法")
        return (outputs, captures) if capture else outputs


def load_probe_adapter(model_class, probe_class, train, artifacts, output_names, device):
    """严格恢复底座和唯一最佳 Probe，检查 head、维度、SHA256 与底座绑定。"""
    base = artifacts["base"]
    if file_sha256(base["file"]) != base["sha256"]:
        raise ValueError("底座权重 SHA256 已改变")
    model = model_class(**train["network_config"]).to(device)
    payload = torch.load(base["file"], map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    names = [head_name(name) for name in output_names if name != "model"]
    kind = artifacts["workflow_kind"]
    probe = None
    if names:
        if probe_class is None:
            raise ValueError("冻结入口没有显式绑定 Probe 类")
        channels = {"ce": int(model.ce_output_dim)} if kind == "jnf_probe" else dict(model.probe_feature_channels)
        if any(name not in channels for name in names):
            raise ValueError("所选 Probe 特征不属于当前底座")
        probe = probe_class(channels["ce"]) if kind == "jnf_probe" else probe_class({name: channels[name] for name in names})
        for name in names:
            identity = artifacts["heads"][name]
            actual_class = f"{probe_class.__module__}.{probe_class.__qualname__}"
            if identity["head_name"] != name or identity.get("head_class") != actual_class or int(identity["input_dim"]) != channels[name] or file_sha256(identity["file"]) != identity["sha256"]:
                raise ValueError(f"Probe {name} 的身份、输入维度或 SHA256 不符")
            payload = torch.load(identity["file"], map_location="cpu", weights_only=False)
            metadata = payload["metadata"]
            if metadata.get("base_checkpoint_sha256") != base["sha256"] or metadata.get("head_name") != name or metadata.get("head_class") != actual_class or metadata.get("input_dim") != channels[name] or metadata.get("artifact_kind") != "probe_head":
                raise ValueError(f"Probe {name} 没有绑定所选 LOSS-best 底座")
            target = probe if kind == "jnf_probe" else probe.heads[name]
            target.load_state_dict(payload["model"], strict=True)
        probe.to(device).eval()
    return ProbeWaveformAdapter(model, probe, kind, train.get("probe", {}).get("crm_decode_clip", 0.999999))


def branch_artifacts(artifacts, output_name):
    """返回一个输出变体实际依赖的底座与 head，不混入其他 Probe 身份。"""
    name = head_name(output_name)
    return {"workflow_kind": artifacts["workflow_kind"], "base": artifacts["base"],
            "heads": {} if name is None else {name: artifacts["heads"][name]}}


def resolve_artifacts(experiment, train, config):
    """解析底座与唯一最佳 Probe；复评只读已有身份和文件 SHA，不创建增强模型。"""
    experiment = Path(experiment).resolve()
    kind = train.get("workflow_kind", "normal")
    if config["mode"] == "evaluate":
        from utils.evaluation.evaluation_engine import resolve_prediction_run

        root = resolve_prediction_run(config["prediction_run"])
        if root.parent != experiment / "inference":
            raise ValueError("prediction_run 不属于当前实验")
        artifacts = None
        for dataset in config["datasets"]:
            info = read_json(root / dataset["name"] / "run.json")
            if info.get("experiment_dir") != str(experiment):
                raise ValueError("已有测试集的实验身份不一致")
            for output in config["output_names"]:
                saved = info.get("outputs", {}).get(output, {}).get("artifacts")
                if not isinstance(saved, dict):
                    raise ValueError(f"输出 {output} 缺少产物身份")
                if artifacts is None:
                    artifacts = {"workflow_kind": saved["workflow_kind"], "base": saved["base"], "heads": {}}
                if saved["base"] != artifacts["base"] or saved["workflow_kind"] != kind:
                    raise ValueError("所选输出没有绑定同一底座")
                artifacts["heads"].update(saved.get("heads", {}))
        for item in [artifacts["base"], *artifacts["heads"].values()]:
            if not Path(item["file"]).is_file() or file_sha256(item["file"]) != item["sha256"]:
                raise ValueError("原始底座或 Probe 权重内容已改变")
        if kind in {"jnf_probe", "spatial_probe"}:
            from utils.training.probe_checkpoint_manager import resolve_probe_checkpoint

            for output in config["output_names"]:
                if output != "model" and Path(resolve_probe_checkpoint(experiment, output)).resolve() != Path(artifacts["heads"][head_name(output)]["file"]).resolve():
                    raise ValueError("已有输出没有使用当前唯一 Probe best")
        elif config["checkpoint"]["file"] is not None and absolute_path(config["checkpoint"]["file"], experiment / "checkpoints") != Path(artifacts["base"]["file"]):
            raise ValueError("复评不得替换原始底座")
        return artifacts
    if kind in {"jnf_probe", "spatial_probe"}:
        from utils.training.probe_workflow import resolve_probe_artifacts

        return resolve_probe_artifacts(experiment, config["output_names"])
    from utils.training.checkpoint_manager import resolve_checkpoint

    selected = config["checkpoint"]["file"]
    checkpoint = absolute_path(selected, experiment / "checkpoints") if selected else resolve_checkpoint(experiment, config["checkpoint"]["metric"], config["checkpoint"]["rank"])
    return {"workflow_kind": kind, "base": {"file": str(checkpoint), "sha256": file_sha256(checkpoint)}, "heads": {}}
