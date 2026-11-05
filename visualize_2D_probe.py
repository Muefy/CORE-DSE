"""使用冻结2D底座与 Probe 现场捕获并绘制选定样本，不保存中间张量或音频。"""

from pathlib import Path

from utils.visualization.probe_visualization import visualization_entry_main


Model = None  # FROZEN_MODEL_IMPORT
Probe = None  # FROZEN_PROBE_IMPORT

args = {
    "config_path": str(Path(__file__).resolve().parent / "configs" / "cfg_visualize_probe.yaml"),  # 独立可视化配置路径。
}


def main(config_path=None, overrides=None, replace_sections=None):
    """只处理字符串 sample_ids 指定的样本，覆盖该批样本并保留其他结果。"""
    return visualization_entry_main(__file__, Model, Probe, "extraction_2d",
        args["config_path"] if config_path is None else config_path,
        overrides=overrides, replace_sections=replace_sections)


if __name__ == "__main__":
    result = main()
    if result.get("status") != "completed":
        raise SystemExit(result.get("error") or "可视化失败")
