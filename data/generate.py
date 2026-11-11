"""从统一 YAML 生成二维或三维多麦语音数据及注册、逐词标注。"""

import sys
from importlib.util import find_spec
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if PROJECT_ROOT.name == "codes":
    sys.dont_write_bytecode = True
if sys.path[:1] != [str(PROJECT_ROOT)]:
    sys.path.insert(0, str(PROJECT_ROOT))

# 导入前检查命名空间，避免加载环境中其他同名包。
try:
    _data_spec = find_spec("data")
except ValueError as error:
    raise RuntimeError("无法确认 data 命名空间的来源") from error
_data_paths = getattr(_data_spec, "submodule_search_locations", None) or ()
if (getattr(_data_spec, "origin", None) is not None
        or {Path(path).resolve() for path in _data_paths} != {PROJECT_ROOT / "data"}):
    raise RuntimeError(f"data 命名空间应仅来自 {PROJECT_ROOT / 'data'}，请检查同名包或 PYTHONPATH")

from data.output.synthesis_snapshot import verify_entry_snapshot
from data.runtime.synthesis_args import load_synthesis_config
from data.runtime.synthesis_runner import run_generation, run_prepared
from data.scene.scene_sampling import sample_scene


args = {
    "config_path": PROJECT_ROOT / "configs" / "data" / "cfg_synthesis_easy.yaml",  # 可改为 cfg_synthesis_hard.yaml
}


def main(config_path=None, *, output_root=None):
    """加载数据集配置并从校验后的冻结源码启动合成。"""
    entry_path = Path(__file__).resolve()
    verify_entry_snapshot(entry_path)
    prepared_result = run_prepared(entry_path, sample_scene)
    if prepared_result is not None:
        return prepared_result

    frozen = PROJECT_ROOT.name == "codes"
    if frozen:
        snapshot_config = PROJECT_ROOT / "config.yaml"
        if config_path is not None and Path(config_path).expanduser().resolve() != snapshot_config:
            raise ValueError("冻结入口只读取所属 codes/config.yaml，可另行指定输出目录")
        config_path = snapshot_config
    elif config_path is None:
        config_path = args["config_path"]
    config = load_synthesis_config(config_path, output_root=output_root, frozen=frozen)
    return run_generation(config, entry_path=entry_path)


if __name__ == "__main__":
    main()
