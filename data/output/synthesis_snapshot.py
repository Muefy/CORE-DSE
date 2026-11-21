"""冻结合成与混合评估代码及参数，校验完整快照后提供复现入口。"""

import ast
import hashlib
import importlib.metadata
import inspect
import json
import platform
import shutil
import sys
from importlib.util import find_spec
from pathlib import Path

import yaml

from data.output.dataset_writer import json_value
from data.runtime.synthesis_args import dataset_suffix


PACKAGES = ("numpy", "scipy", "soundfile", "pyroomacoustics", "tqdm", "threadpoolctl", "PyYAML")
EVALUATION_PACKAGES = ("torch", "torchaudio", "torchmetrics", "psutil", "filelock", "omegaconf",
                       "pesq", "pystoi", "gammatone", "librosa", "transformers", "safetensors",
                       "onnxruntime", "onnxruntime-gpu")


def file_sha256(path):
    """分块计算文件校验值，避免把较大后端文件整体读入内存。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_snapshot(code_root, expected_entry=None):
    """校验快照入口、完整代码清单、路径范围及每个文件的SHA256。"""
    code_root = Path(code_root).resolve()
    info_path = code_root.parent / "generation_info.json"
    with info_path.open("r", encoding="utf-8") as stream:
        information = json.load(stream)
    hashes, entry = information.get("code_sha256"), information.get("entry")
    if not isinstance(hashes, dict) or not hashes or not isinstance(entry, str):
        raise ValueError("快照缺少非空完整code_sha256或有效入口")
    if entry not in {"data/generate.py", "data/generate_dataset.py"}:
        raise ValueError("快照入口路径不在允许的合成入口范围")
    if expected_entry is not None and entry != str(expected_entry).replace("\\", "/"):
        raise ValueError("实际复现入口与快照记录不一致")
    if any(code_root.rglob("*.pyc")):
        raise ValueError("冻结代码目录包含未校验的 Python 字节码")
    actual = {path.relative_to(code_root).as_posix() for path in code_root.rglob("*.py")}
    required = actual | {"requirements.txt", "config.yaml"}
    if set(hashes) != required or entry not in hashes or "reproduce.py" not in hashes:
        raise ValueError("快照代码清单不完整或含未登记的Python代码")
    for relative, expected in hashes.items():
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts or path.as_posix() != relative:
            raise ValueError(f"快照校验路径不规范：{relative}")
        resolved = (code_root / path).resolve()
        if not resolved.is_relative_to(code_root) or not resolved.is_file():
            raise ValueError(f"快照文件缺失或超出代码目录：{relative}")
        if (not isinstance(expected, str) or len(expected) != 64
                or any(char not in "0123456789abcdef" for char in expected)):
            raise ValueError(f"快照校验值无效：{relative}")
        if file_sha256(resolved) != expected:
            raise ValueError(f"快照源码校验失败：{relative}")
    return information


def verify_data_imports(code_root):
    """检查合成及评估命名空间与已加载模块均来自快照。"""
    code_root = Path(code_root).resolve()
    packages = ("data", "utils")
    for package in packages:
        try:
            spec = find_spec(package)
        except ValueError as error:
            raise RuntimeError(f"无法确认 {package} 命名空间的来源") from error
        paths = getattr(spec, "submodule_search_locations", None) or ()
        if (getattr(spec, "origin", None) is not None
                or {Path(path).resolve() for path in paths} != {code_root / package}):
            raise RuntimeError(f"{package} 命名空间应仅来自 {code_root / package}，请检查同名包或 PYTHONPATH")

    for name, module in list(sys.modules.items()):
        if name.partition(".")[0] in packages:
            expected = code_root.joinpath(*name.split("."))
            filename = getattr(module, "__file__", None)
            if filename is not None:
                valid = name not in packages and Path(filename).resolve() == expected.with_suffix(".py")
            else:
                locations = getattr(module, "__path__", None) or ()
                valid = {Path(path).resolve() for path in locations} == {expected}
            if not valid:
                raise RuntimeError(f"已导入的包或模块不来自冻结代码：{name}，请使用独立进程")


def verify_entry_snapshot(entry_path):
    """从冻结入口直接调用main时，在准备音频之前复核其所属快照。"""
    entry_path = Path(entry_path).resolve()
    code_root = entry_path.parents[1]
    if code_root.name == "codes":
        verify_snapshot(code_root, entry_path.relative_to(code_root).as_posix())
        verify_data_imports(code_root)


def environment_information(*, include_evaluation=False):
    """记录合成及已启用评估的软件版本和声学后端。"""
    versions = {}
    packages = (*PACKAGES, *EVALUATION_PACKAGES) if include_evaluation else PACKAGES
    for name in packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    info = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(), "packages": versions}
    import soundfile
    import pyroomacoustics
    info["libsndfile"] = soundfile.__libsndfile_version__
    backend = Path(pyroomacoustics.libroom.__file__)
    info["acoustic_backend"] = {"filename": backend.name, "sha256": file_sha256(backend)}
    return info


def _local_code_files(entry_path, project_root):
    """沿显式本地导入收集合成与评估入口可达的模块。"""
    pending, seen = [Path(entry_path).resolve()], set()
    while pending:
        code_file = pending.pop()
        if code_file in seen:
            continue
        code_file.relative_to(project_root)
        seen.add(code_file)
        tree = ast.parse(code_file.read_text(encoding="utf-8-sig"), filename=str(code_file))
        for node in ast.walk(tree):
            modules = [node.module] if isinstance(node, ast.ImportFrom) else [alias.name for alias in node.names] if isinstance(node, ast.Import) else []
            for module in modules:
                if module and module.startswith(("data.", "utils.")):
                    candidate = project_root.joinpath(*module.split(".")).with_suffix(".py")
                    if candidate.is_file():
                        pending.append(candidate)
    return sorted(seen)


def create_snapshot(root, entry_path, config):
    """复制实际入口和依赖，并冻结有效参数及复现入口。"""
    root, entry_path = Path(root), Path(entry_path).resolve()
    project_root = entry_path.parents[1]
    code_root = root / "codes"
    code_root.mkdir()
    hashes = {}
    for code_file in _local_code_files(entry_path, project_root):
        relative = code_file.relative_to(project_root)
        target = code_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(code_file, target)
        hashes[relative.as_posix()] = file_sha256(target)
    module = ".".join(entry_path.relative_to(project_root).with_suffix("").parts)
    yaml_path = code_root / "config.yaml"
    yaml_path.write_text(yaml.safe_dump(json_value(config), allow_unicode=True, sort_keys=False), encoding="utf-8")
    hashes["config.yaml"] = file_sha256(yaml_path)
    suffix = dataset_suffix(config["dimension"], config["array_id"])
    # 校验器只依赖标准库，在导入任何冻结模块前执行；驱动自身也纳入清单。
    driver = (
        '"""校验冻结代码，并在原数据集旁新建目录复现合成。"""\n\n'
        'import hashlib\nimport json\nimport sys\nfrom importlib.util import find_spec\nfrom pathlib import Path\n\n\n'
        + inspect.getsource(file_sha256) + '\n\n' + inspect.getsource(verify_snapshot)
        + '\n\n' + inspect.getsource(verify_data_imports)
        + '\n\ndef _prepare_imports():\n'
        + '    """在导入冻结模块前校验源码及命名空间。"""\n'
        + '    code_root = Path(__file__).resolve().parent\n'
        + f'    verify_snapshot(code_root, {entry_path.relative_to(project_root).as_posix()!r})\n'
        + '    sys.dont_write_bytecode = True\n'
        + '    if sys.path[:1] != [str(code_root)]:\n'
        + '        sys.path.insert(0, str(code_root))\n'
        + '    verify_data_imports(code_root)\n'
        + '    return code_root\n\n\n'
        + 'def main(output_root=None):\n'
        + '    """检查完整快照后启动实际合成。"""\n'
        + '    code_root = _prepare_imports()\n'
        + f'    from {module} import main as generate\n'
        + '    if output_root is None:\n'
        + f'        base = code_root.parent.name.removesuffix("_tmp").removesuffix({suffix!r})\n'
        + '        output_root = code_root.parent.with_name(base + "_reproduced")\n'
        + '    return generate(config_path=code_root / "config.yaml", output_root=output_root)\n\n\n'
        + 'if __name__ == "__main__":\n    main()\n'
        + 'elif __name__ == "__mp_main__":\n    _prepare_imports()\n'
    )
    (code_root / "reproduce.py").write_text(driver, encoding="utf-8")
    environment = environment_information(
        include_evaluation=config["mixture_eval_enabled"] and "test" in config["splits"],
    )
    requirements = [f"{name}=={version}" for name, version in environment["packages"].items() if version]
    (code_root / "requirements.txt").write_text("\n".join(requirements) + "\n", encoding="utf-8")
    hashes["reproduce.py"] = file_sha256(code_root / "reproduce.py")
    hashes["requirements.txt"] = file_sha256(code_root / "requirements.txt")
    return {"entry": entry_path.relative_to(project_root).as_posix(), "code_sha256": hashes, "environment": environment}
