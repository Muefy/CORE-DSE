"""在隔离进程中恢复冻结模型，为空间扫描提供波形和可配置批量评估器。"""

import json
import os
import runpy
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path


class SpatialInference:
    """为同一次扫描复用已恢复模型和按参考可用性创建的评估器。"""

    def __init__(self, model, device, metadata, config, resource_root, audio_configuration):
        """保留模型、运行参数及实验身份，按需加载语音评估依赖。"""
        self.model = model
        self.device = device
        self.metadata = metadata
        self.config = config
        self.resource_root = resource_root
        self.audio_configuration = audio_configuration
        self._metric_suites = {}

    def predict(self, mixture, doa_deg):
        """对 [C,T] 的完整波形执行一次方向查询，返回单路 [T] 波形。"""
        import numpy as np

        from utils.inference.inference_engine import _forward
        from utils.tasks.task_base import validate_audio_length

        mixture = np.asarray(mixture, dtype=np.float32, order="C")
        if mixture.ndim != 2 or mixture.shape[0] != self.metadata["num_channels"]:
            raise ValueError(f"扫描输入必须有 {self.metadata['num_channels']} 个通道，实际形状为 {mixture.shape}")
        if not np.isfinite(mixture).all():
            raise ValueError("扫描输入含有 NaN 或 Inf")
        validate_audio_length(mixture.shape[-1], self.audio_configuration, context="空间扫描输入")
        azimuth, elevation = map(float, doa_deg)
        if not np.isfinite(azimuth) or not -90.0 <= elevation <= 90.0:
            raise ValueError(f"模型查询 DOA 无效：{doa_deg!r}")
        if self.metadata["dimension"] == 2:
            if elevation != 0.0:
                raise ValueError("二维模型查询的俯仰角必须为零")
            direction = [azimuth]
        else:
            direction = [azimuth, elevation]
        sample = {
            "sample_id": "spatial_response",
            "target_count": 1,
            "num_samples": mixture.shape[-1],
            "query_doas_deg": [direction],
        }
        return _forward(self.model, mixture, sample, self.metadata["task"], self.device)[0]

    def metrics(self, prediction, reference, mixture, sample_rate, reference_channel):
        """用统一语音评估器计算一条单目标结果并保留指标状态。"""
        import numpy as np

        from utils.evaluation.metric_suite import MetricSuite

        has_targets = reference is not None
        if has_targets not in self._metric_suites:
            import inspect

            options = {}
            parameters = inspect.signature(MetricSuite).parameters
            options.update({name: False for name in ("has_enrollment", "has_transcript") if name in parameters})
            if "asr" in parameters:
                options.update(asr=self.config.get("asr"),
                               metric_batch_size=self.config["runtime"].get("metric_batch_size", 8))
            elif self.config.get("asr") is not None:
                raise ValueError("此冻结空间评估器不支持多 ASR，请使用具有相应能力的新实验")
            self._metric_suites[has_targets] = MetricSuite(
                metrics=self.config["metrics"],
                resource_root=self.resource_root,
                device=self.config["runtime"]["metric_device"],
                has_targets=has_targets,
                has_multiple_targets=False,
                **options,
            )
        target = None if reference is None else np.asarray(reference, dtype=np.float32)[None, :]
        return self._metric_suites[has_targets].evaluate(
            np.asarray(prediction, dtype=np.float32)[None, :],
            target,
            np.asarray(mixture, dtype=np.float32),
            sample_rate,
            self.metadata["task"],
            mixture_channel=reference_channel,
        )

    def close(self):
        """释放空间扫描复用的评估器和持久 ASR 子进程。"""
        for suite in self._metric_suites.values():
            close = getattr(suite, "close", None)
            if close is not None:
                close()


def _resolve_resource_root(config, information):
    """优先读取显式目录，迁移实验时可复用当前项目提供的评估权重。"""
    from utils.inference.inference_config import absolute_path

    resource_root = config["resources"].get("root")
    if resource_root is not None:
        return absolute_path(resource_root, config["experiment_dir"])
    resource_root = information["inference"].get("resource_root")
    if resource_root is not None:
        recorded = absolute_path(resource_root, config["experiment_dir"])
        if recorded.is_dir():
            return recorded
    return Path(__file__).resolve().parents[2] / "utils" / "evaluation" / "pretrained"


def _restore_inference(config, information, entry):
    """从冻结入口提取绑定类并严格加载与该实验匹配的底座。"""
    import torch
    import yaml

    from utils.inference.inference_engine import _devices, _seed_runtime
    from utils.inference.probe_adapter import load_probe_adapter, resolve_artifacts
    from utils.tasks.task_base import validate_audio_configuration

    experiment = Path(config["experiment_dir"])
    train = yaml.safe_load((experiment / "config.yaml").read_text(encoding="utf-8"))
    task = train.get("task")
    if task not in {"extraction_2d", "extraction_3d"}:
        raise ValueError(f"空间扫描要求二维或三维单目标提取实验，实际任务为 {task!r}")
    # 以非主模块名执行入口，只读取其中绑定的类，不触发全量推理。
    bindings = runpy.run_path(str(entry), run_name="_spatial_frozen_entry")
    model_class = bindings.get("Model")
    if model_class is None or bindings.get("EXPECTED_TASK") != task:
        raise ValueError("冻结推理入口没有绑定与训练任务匹配的模型")
    model_identity = f"{model_class.__module__}.{model_class.__qualname__}"
    if information.get("model_class") != model_identity:
        raise ValueError("冻结入口模型类与冻结实验记录不一致")
    module_path = Path(sys.modules[model_class.__module__].__file__).resolve()
    if not module_path.is_relative_to(experiment / "codes"):
        raise ValueError(f"模型类未从实验冻结源码加载：{module_path}")

    runtime = config["runtime"]
    resolved = _devices({"mode": "infer_evaluate", "runtime": runtime})[0]
    device = torch.device("cuda:0" if resolved["device"] == "cuda" else "cpu")
    if getattr(model_class, "required_device", device.type) != device.type:
        raise RuntimeError("冻结模型要求的设备与空间扫描设备不符")
    check_dependencies = getattr(sys.modules[model_class.__module__], "validate_official_dependencies", None)
    if check_dependencies is not None:
        check_dependencies()
    torch.set_num_threads(runtime["cpu_threads"])
    _seed_runtime(runtime, runtime["seed"])
    if device.type == "cuda":
        torch.cuda.set_device(device)

    artifact_config = {"mode": "infer", "checkpoint": config["checkpoint"], "output_names": ["model"]}
    if train.get("workflow_kind") in {"jnf_probe", "spatial_probe"} and config["checkpoint"] != {
        "metric": "loss", "rank": 1, "file": None,
    }:
        raise ValueError("Probe 实验的底座沿用已完成阶段一的 LOSS-best 权重")
    artifacts = resolve_artifacts(experiment, train, artifact_config)
    checkpoint = artifacts["base"]
    network = train["network_config"]
    if artifacts["workflow_kind"] in {"jnf_probe", "spatial_probe"}:
        model = load_probe_adapter(model_class, bindings.get("Probe"), train, artifacts, ["model"], device).model
    else:
        model = model_class(**network).to(device)
        payload = torch.load(checkpoint["file"], map_location="cpu", weights_only=False)
        identity = payload.get("metadata", {})
        if identity.get("task", task) != task or identity.get("model_class", model_identity) != model_identity:
            raise ValueError("所选权重的任务或模型类与冻结入口不一致")
        model.load_state_dict(payload["model"], strict=True)
        del payload
        model.eval()

    validation_data = train.get("validation_dataset", {})
    audio_configuration = validate_audio_configuration(model)
    spectrum = next(iter(audio_configuration["stft"]), {})
    target_channel = int(validation_data.get("target_channel", 0))
    reference_channel = int(getattr(model, "reference_channel", getattr(model, "ref_channel",
                                network.get("reference_channel", network.get("ref_channel", target_channel)))))
    channels = int(network.get("n_channels", validation_data.get("num_channels", getattr(model, "n_channels", 6))))
    if not 0 <= target_channel < channels or not 0 <= reference_channel < channels:
        raise ValueError("训练快照记录的参考通道超出模型通道数")
    metadata = {
        "task": task,
        "dimension": 2 if task == "extraction_2d" else 3,
        "model_class": model_identity,
        "checkpoint": checkpoint,
        "sample_rate": int(validation_data.get("sample_rate", 16000)),
        "num_channels": channels,
        "target_channel": target_channel,
        "reference_channel": reference_channel,
        "stft_length": spectrum.get("n_fft", 512),
        "stft_shift": spectrum.get("hop_length", 256),
        "device": str(device),
        "device_token": resolved["token"] if device.type == "cuda" else None,
    }
    return SpatialInference(model, device, metadata, config, _resolve_resource_root(config, information), audio_configuration)


def _run_job(job_path):
    """按已验证的冻结根加载模型，并运行当前项目中的分析流程。"""
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    config, snapshot = job["config"], job["snapshot"]
    project = Path(__file__).resolve().parents[2]
    frozen = Path(config["experiment_dir"]) / "codes"
    # 优先加载实验模型和它的冻结依赖，项目目录只提供新增分析模块。
    sys.path[:0] = [str(frozen), str(project)]
    inference = None
    try:
        from utils.inference.inference_config import read_json
        from utils.inference.inference_data import file_sha256

        info_path = frozen / "experiment_info.json"
        entry = frozen / snapshot["entry"]
        if file_sha256(info_path) != snapshot["experiment_info_sha256"] or file_sha256(entry) != snapshot["entry_sha256"]:
            raise ValueError("验证后的冻结实验身份或入口内容已改变")
        inference = _restore_inference(config, read_json(info_path), entry)
        inference.metadata["snapshot"] = snapshot
        from utils.analysis.spatial_response import execute

        result = execute(config, inference)
    except Exception as error:
        traceback.print_exc()
        result = {"status": "failed", "run_dir": None, "error": f"{type(error).__name__}: {error}"}
    finally:
        if inference is not None:
            inference.close()
    Path(job["result_file"]).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result.get("status") == "completed"


def run_frozen_analysis(config):
    """校验实验快照并隔离运行分析，返回状态及结果目录。"""
    from utils.inference.inference_data import file_sha256
    from utils.inference.inference_launcher import _device_options, _frozen_entry

    try:
        experiment = Path(config["experiment_dir"]).expanduser().resolve()
        runtime = dict(config["runtime"])
        if runtime["device"] not in {"auto", "cpu", "cuda"} or runtime["metric_device"] not in {"cpu", "cuda"}:
            raise ValueError("runtime.device 或 runtime.metric_device 无效")
        if type(runtime["seed"]) is not int or type(runtime["deterministic"]) is not bool:
            raise ValueError("runtime.seed 必须为整数且 runtime.deterministic 必须为布尔值")
        entry, _ = _frozen_entry(experiment)
        config = {**config, "experiment_dir": str(experiment), "runtime": runtime}
        # 单分析进程只使用一张卡，逻辑编号映射到父进程实际可见设备。
        runtime["gpu_ids"] = runtime["gpu_ids"][:1]
        tokens, _ = _device_options(config, None)
        snapshot = {
            "entry": entry.relative_to(experiment / "codes").as_posix(),
            "entry_sha256": file_sha256(entry),
            "experiment_info_sha256": file_sha256(experiment / "codes" / "experiment_info.json"),
        }
        environment = os.environ.copy()
        environment.update(CUDA_VISIBLE_DEVICES=",".join(tokens), PYTHONIOENCODING="utf-8")
        for key in ("CORE_DSE_INFERENCE_JOB", "CORE_DSE_INFERENCE_PARTITION", "CORE_DSE_INFERENCE_EVENT_FILE"):
            environment.pop(key, None)
        with tempfile.TemporaryDirectory(prefix="core_dse_spatial_") as directory:
            folder = Path(directory)
            job_path = folder / "job.json"
            result_file = folder / "result.json"
            job = {"config": config, "snapshot": snapshot, "result_file": str(result_file)}
            job_path.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
            with subprocess.Popen(
                [sys.executable, "-I", "-B", "-X", "utf8", str(Path(__file__).resolve()), str(job_path)],
                cwd=experiment / "codes",
                env=environment,
            ) as process:
                try:
                    exit_code = process.wait()
                except KeyboardInterrupt:
                    if process.poll() is None:
                        process.terminate()
                    raise
            if not result_file.is_file():
                raise RuntimeError(f"冻结空间分析进程结束但未返回结果，退出码为 {exit_code}")
            result = json.loads(result_file.read_text(encoding="utf-8"))
            if exit_code != 0 and result["status"] == "completed":
                raise RuntimeError(f"冻结空间分析进程异常退出，退出码为 {exit_code}")
            return result
    except Exception as error:
        return {"status": "failed", "run_dir": None, "error": f"{type(error).__name__}: {error}"}


if __name__ == "__main__":
    raise SystemExit(0 if _run_job(sys.argv[1]) else 1)
