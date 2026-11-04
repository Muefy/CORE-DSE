"""显式组织二维 DOA 目标提取的推理入口，从实验冻结源码执行全长推理与评估。"""

from pathlib import Path

from utils.inference.inference_launcher import inference_entry_main


Model = None  # FROZEN_MODEL_IMPORT
EXPECTED_TASK = "extraction_2d"

args = {
    "config_path": str(Path(__file__).resolve().parent / "configs" / "cfg_infer.yaml"),  # 完整推理配置路径。
}


def main(config_path=None, overrides=None, replace_sections=None):
    """读取独立配置及任务差异，项目入口启动冻结入口，冻结入口执行公共流程。"""
    return inference_entry_main(
        __file__, Model, EXPECTED_TASK,
        args["config_path"] if config_path is None else config_path,
        overrides=overrides, replace_sections=replace_sections,
    )


if __name__ == "__main__":
    result = main()
    if result.get("status") != "completed":
        raise SystemExit(result.get("error") or "推理或评估失败")
