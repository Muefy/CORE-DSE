"""评估已发布的 RealMC 混音，或复用逐方向模型入口评估提取音频。"""

import os
import sys
from pathlib import Path

from omegaconf import OmegaConf

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from utils.evaluation.mixture_evaluation import evaluate_mixture_split
from utils.inference.inference_config import read_inference_options
from utils.inference.inference_launcher import map_device_tokens


args = {
    "config_path": str(CODE_ROOT / "configs/inference/cfg_evaluate_realmc.yaml"),  # 实录评测配置路径。
}


def main(config_path=None, overrides=None, replace_sections=None):
    """按实录配置运行混音评分或逐方向推理和评估。"""
    path = args["config_path"] if config_path is None else config_path
    options = read_inference_options(path, overrides, replace_sections)
    if options.get("mode") != "mixture":
        from scripts.inference.infer_doa_separation import main as infer

        return infer(path, overrides=overrides, replace_sections=replace_sections, use_sample_ids=True)

    config = OmegaConf.to_container(options, resolve=True, throw_on_missing=True)
    runtime = config["runtime"]
    devices = map_device_tokens(runtime["gpu_ids"], os.environ.get("CUDA_VISIBLE_DEVICES"))
    resources = config["resources"]["root"] or CODE_ROOT / "utils/evaluation/pretrained"
    datasets = config["datasets"]
    if not devices or not datasets:
        raise ValueError("实录混音评估需要指定 datasets 和至少一张 GPU")
    results = {}
    for dataset in datasets:
        csv_path = dataset.get("csv_path")
        num_channels = dataset.get("num_channels")
        if not csv_path or type(num_channels) is not int or num_channels < 1:
            raise ValueError("实录混音评估须显式指定 csv_path 和正整数 num_channels")
        root = Path(dataset.get("root") or CODE_ROOT).expanduser()
        csv_path = (root / Path(csv_path).expanduser()).resolve()
        if csv_path.name != "test.csv":
            raise ValueError(f"实录混音评估需要测试划分根目录的 test.csv：{csv_path}")
        name = dataset.get("name") or csv_path.parent.name
        if name == "auto":
            name = csv_path.parent.name
        if name in results:
            raise ValueError(f"重复的实录评测名称：{name!r}")
        if dataset.get("target_channel", 0) != 0:
            raise ValueError("实录混音基线使用 Mic 0")
        results[name] = evaluate_mixture_split(
            csv_path.parent, dataset_name=name, sample_rate=dataset["sample_rate"],
            num_channels=num_channels, resource_root=resources, reference_type="early_reb",
            skip_unreferenced=True, language=dataset.get("language", "zh"), asr=config["asr"],
            metric_batch_size=runtime.get("metric_batch_size", 8),
            metric_cpu_workers=runtime.get("metric_cpu_workers", 32),
            metric_prefetch_batches=runtime.get("metric_prefetch_batches", 2), device_tokens=devices,
        )
    status = next((value["status"] for value in results.values() if value["status"] != "completed"), "completed")
    return {"status": status, "datasets": results}


if __name__ == "__main__":
    result = main()
    if result["status"] != "completed":
        raise SystemExit(result.get("error") or f"实录评估状态：{result['status']}，详情见 metrics/run.json")
