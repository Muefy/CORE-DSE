"""冻结实际合成入口和本地依赖，记录最终参数、源码校验值与软件环境。"""

import ast
import hashlib
import importlib.metadata
import io
import platform
import pprint
import shutil
import sys
import tokenize
from pathlib import Path

from data_synthesis.output.dataset_writer import json_value


PACKAGES = ("numpy", "scipy", "soundfile", "pyroomacoustics", "tqdm", "threadpoolctl")


def file_sha256(path):
    """分块计算文件校验值，避免把较大后端文件整体读入内存。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    pending, seen = [Path(entry_path).resolve()], set()
    while pending:
        code_file = pending.pop()
        if code_file in seen:
            continue
        code_file.relative_to(project_root / "data_synthesis")
        seen.add(code_file)
        tree = ast.parse(code_file.read_text(encoding="utf-8-sig"), filename=str(code_file))
        for node in ast.walk(tree):
            modules = [node.module] if isinstance(node, ast.ImportFrom) else [alias.name for alias in node.names] if isinstance(node, ast.Import) else []
            for module in modules:
                if module and module.startswith("data_synthesis."):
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


def create_snapshot(root, entry_path, run_args):
    """复制精确源码并生成携带实际 args 的复现入口，保持原入口内容不变。"""
    root, entry_path = Path(root), Path(entry_path).resolve()
    project_root = entry_path.parents[1]
    codes = root / "codes"
    codes.mkdir()
    hashes = {}
    for code_file in _local_code_files(entry_path, project_root):
        relative = code_file.relative_to(project_root)
        target = codes / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(code_file, target)
        hashes[relative.as_posix()] = file_sha256(target)
    module = ".".join(entry_path.relative_to(project_root).with_suffix("").parts)
    # 完整参数留在 Python args 中，复现无需额外配置文件。
    rendered = _render_args(json_value(run_args), _parameter_comments(entry_path))
    driver = (
        '"""使用冻结源码和本次实际参数复现合成，运行前将 save_root 改为新目录。"""\n\n'
        f"from {module} import main\n\n"
        f"args = {rendered}  # 本次实际参数；外部数据保持可用，save_root 必须指定新目录。\n\n"
        'if __name__ == "__main__":\n    main(run_args=args)\n'
    )
    (codes / "reproduce.py").write_text(driver, encoding="utf-8")
    environment = environment_information()
    requirements = [f"{name}=={version}" for name, version in environment["packages"].items() if version]
    (codes / "requirements.txt").write_text("\n".join(requirements) + "\n", encoding="utf-8")
    hashes["reproduce.py"] = file_sha256(codes / "reproduce.py")
    hashes["requirements.txt"] = file_sha256(codes / "requirements.txt")
    return {"entry": entry_path.relative_to(project_root).as_posix(), "code_sha256": hashes, "environment": environment}
