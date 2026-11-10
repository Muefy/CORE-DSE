"""冻结合成代码与实际参数，校验完整快照后提供独立复现入口。"""

import ast
import hashlib
import importlib.metadata
import io
import inspect
import json
import platform
import pprint
import shutil
import sys
import tokenize
from pathlib import Path

import yaml

from data.output.dataset_writer import json_value


PACKAGES = ("numpy", "scipy", "soundfile", "pyroomacoustics", "tqdm", "threadpoolctl", "PyYAML")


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
    entry_path = Path(entry)
    yaml_entry = entry_path.name in ("generate_2D.py", "generate_3D.py")
    if (entry_path.is_absolute() or ".." in entry_path.parts
            or len(entry_path.parts) != 2 or entry_path.parts[0] != "data"
            or not (yaml_entry or entry_path.name in ("generate_normal.py", "generate_hard.py", "generate_harder.py"))):
        raise ValueError("快照入口路径不在允许的合成入口范围")
    if expected_entry is not None and entry != str(expected_entry).replace("\\", "/"):
        raise ValueError("实际复现入口与快照记录不一致")
    if any(code_root.rglob("*.pyc")):
        raise ValueError("冻结代码目录包含未校验的 Python 字节码")
    actual = {path.relative_to(code_root).as_posix() for path in code_root.rglob("*.py")}
    required = actual | {"requirements.txt", "data/__init__.py"}
    if yaml_entry:
        required.add("config.yaml")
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
    """确认已经导入的 data 根包和源码模块均来自冻结代码目录。"""
    code_root = Path(code_root).resolve()
    for name, module in list(sys.modules.items()):
        if name == "data" or name.startswith("data."):
            filename = getattr(module, "__file__", None)
            if name != "data" and not filename:
                continue
            if not filename or not Path(filename).resolve().is_relative_to(code_root):
                raise RuntimeError(f"已导入的合成包或模块不来自冻结代码：{name}，请使用独立进程")


def verify_entry_snapshot(entry_path):
    """从冻结入口直接调用main时，在准备音频之前复核其所属快照。"""
    entry_path = Path(entry_path).resolve()
    code_root = entry_path.parents[1]
    if code_root.name == "codes":
        verify_snapshot(code_root, entry_path.relative_to(code_root).as_posix())
        verify_data_imports(code_root)


def environment_information():
    """记录实际软件及声学后端，不读取 Git 或复制原始数据。"""
    versions = {}
    for name in PACKAGES:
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
    """沿显式本地导入收集依赖，仅冻结实际入口可达的合成模块。"""
    package_root = project_root / "data"
    pending, seen = [Path(entry_path).resolve(), (package_root / "__init__.py").resolve()], set()
    while pending:
        code_file = pending.pop()
        if code_file in seen:
            continue
        code_file.relative_to(package_root)
        seen.add(code_file)
        tree = ast.parse(code_file.read_text(encoding="utf-8-sig"), filename=str(code_file))
        for node in ast.walk(tree):
            modules = [node.module] if isinstance(node, ast.ImportFrom) else [alias.name for alias in node.names] if isinstance(node, ast.Import) else []
            for module in modules:
                if module and module.startswith("data."):
                    candidate = project_root.joinpath(*module.split(".")).with_suffix(".py")
                    if candidate.is_file():
                        pending.append(candidate)
    return sorted(seen)


def _parameter_comments(entry_path):
    """从实际入口提取 args 行内说明，复现脚本保留参数的中文解释。"""
    code_text = entry_path.read_text(encoding="utf-8-sig")
    comments = {token.start[0]: token.string for token in tokenize.generate_tokens(io.StringIO(code_text).readline)
                if token.type == tokenize.COMMENT}
    descriptions = {}
    for node in ast.walk(ast.parse(code_text)):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    description = comments.get(value.lineno) or comments.get(value.end_lineno)
                    if description:
                        descriptions[key.value] = description
    return descriptions


def _render_args(values, comments, indentation=0):
    """以完整 Python 字典写出冻结参数，为每个可配置项保留行内说明。"""
    lines = ["{"]
    prefix = " " * (indentation + 4)
    for key, value in values.items():
        description = comments.get(key, "# 本次生成的记录参数")
        if isinstance(value, dict):
            nested = _render_args(value, comments, indentation + 4).splitlines()
            lines.append(f"{prefix}{key!r}: {{  {description}")
            lines.extend(nested[1:-1])
            lines.append(" " * (indentation + 4) + "},")
        else:
            rendered = pprint.pformat(value, width=max(45, 105 - len(prefix) - len(key)), sort_dicts=False)
            pieces = rendered.splitlines()
            if len(pieces) == 1:
                lines.append(f"{prefix}{key!r}: {rendered},  {description}")
            else:
                lines.append(f"{prefix}{key!r}: {pieces[0]}  {description}")
                lines.extend(prefix + line for line in pieces[1:-1])
                lines.append(prefix + pieces[-1] + ",")
    lines.append(" " * indentation + "}")
    return "\n".join(lines)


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
    if config.get("annotated"):
        yaml_path = code_root / "config.yaml"
        yaml_path.write_text(yaml.safe_dump(json_value(config), allow_unicode=True, sort_keys=False), encoding="utf-8")
        hashes["config.yaml"] = file_sha256(yaml_path)
        driver_signature = 'def main(output_root=None):\n'
        parameter_source = ""
        launch = (
            '    destination = output_root if output_root is not None else str(code_root.parent) + "_reproduced"\n'
            '    return generate(config_path=code_root / "config.yaml", output_root=destination)\n'
        )
    else:
        run_args = {key: value for key, value in config.items() if key != "scenario"}
        rendered = _render_args(json_value(run_args), _parameter_comments(entry_path))
        driver_signature = 'def main(run_args=None):\n'
        parameter_source = f"args = {rendered}  # 本次生成的完整参数。\n\n"
        launch = (
            '    effective = copy.deepcopy(args if run_args is None else run_args)\n'
            '    if run_args is None and not os.environ.get("CORE_DSE_PREPARED_ROOT"):\n'
            '        effective["save_root"] = str(code_root.parent) + "_reproduced"\n'
            '    return generate(run_args=effective)\n'
        )
    # 校验器只依赖标准库，在导入任何冻结模块前执行；驱动自身也纳入清单。
    driver = (
        '"""校验冻结代码并复现合成；直接运行输出到原数据集同级的_reproduced新目录。"""\n\n'
        'import copy\nimport hashlib\nimport json\nimport os\nimport sys\nfrom pathlib import Path\n\n\n'
        + inspect.getsource(file_sha256) + '\n\n' + inspect.getsource(verify_snapshot)
        + '\n\n' + inspect.getsource(verify_data_imports)
        + '\n\n' + parameter_source + driver_signature
        + '    """先检查完整快照，再使用owned上下文或新目录启动实际合成。"""\n'
        + '    code_root = Path(__file__).resolve().parent\n'
        + f'    verify_snapshot(code_root, {entry_path.relative_to(project_root).as_posix()!r})\n'
        + '    verify_data_imports(code_root)\n'
        + '    sys.path.insert(0, str(code_root))\n'
        + f'    from {module} import main as generate\n'
        + launch + '\n\n'
        + 'if __name__ == "__main__":\n    main()\n'
    )
    (code_root / "reproduce.py").write_text(driver, encoding="utf-8")
    environment = environment_information()
    requirements = [f"{name}=={version}" for name, version in environment["packages"].items() if version]
    (code_root / "requirements.txt").write_text("\n".join(requirements) + "\n", encoding="utf-8")
    hashes["reproduce.py"] = file_sha256(code_root / "reproduce.py")
    hashes["requirements.txt"] = file_sha256(code_root / "requirements.txt")
    return {"entry": entry_path.relative_to(project_root).as_posix(), "code_sha256": hashes, "environment": environment}
