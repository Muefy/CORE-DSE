"""定义独立 ASR 环境、两个固定识别器及其批处理配置。"""

import os
import sys
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path


ASR_MODEL_SPECS = {
    "whisper": {"model": "openai/whisper-large-v3-turbo", "label": "Whisper",
                "revision": "41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
                "directory": "whisper-large-v3-turbo"},
    "qwen": {"model": "Qwen/Qwen3-ASR-0.6B", "label": "Qwen",
             "revision": "5eb144179a02acc5e5ba31e748d22b0cf3e303b0",
             "directory": "qwen3-asr-0.6b"},
}
ASR_MANIFEST_SHA256 = {
    "whisper": "3638a386e605a0f87c44f3356cf966d403d194d61b1b4e53645344bf60817cb4",
    "qwen": "b8e141bab41c90fa9253574e9a5cbed10a0a557cde268e54673f3051bb94e834",
}
NORMALIZER_SHA256 = "bf1c507dc8724ca9cf9903640dacfb69dae2f00edee4f21ceba106a7392f26dd"
CHINESE_NORMALIZER = {"name": "zh_cer_v1", "opencc": "opencc-python-reimplemented==0.1.7", "conversion": "t2s",
                      "unicode_version": unicodedata.unidata_version}


def normalize_asr_language(language="en"):
    """校验数据集的转录语言。"""
    if language not in ("en", "zh"):
        raise ValueError("dataset.language 必须为 en 或 zh")
    return language


def default_asr_python():
    """定位独立 ASR 环境，允许服务器通过环境变量显式指定解释器。"""
    supplied = os.environ.get("CORE_DSE_ASR_PYTHON")
    if supplied:
        return str(Path(supplied).expanduser().resolve())
    executable = "python.exe" if os.name == "nt" else "bin/python"
    return str(Path(sys.prefix).parent / "Conda_AALab_asr" / executable)


def normalize_asr_config(options=None):
    """校验识别器列表及每卡批次上限，返回可直接保存的完整配置。"""
    if options is not None and not isinstance(options, Mapping):
        raise ValueError("asr 必须为配置映射")
    supplied = {} if options is None else dict(options)
    unknown = set(supplied) - {"models", "batch_size", "max_batch_seconds", "python_executable"}
    if unknown:
        raise ValueError(f"未知 ASR 配置：{sorted(unknown)}")
    models = supplied.get("models", ["whisper"])
    if (not isinstance(models, Sequence) or isinstance(models, (str, bytes)) or not models
            or any(not isinstance(name, str) or name not in ASR_MODEL_SPECS for name in models)
            or len(set(models)) != len(models)):
        raise ValueError("asr.models 必须是 whisper、qwen 组成的非空无重复列表")
    batch_size = supplied.get("batch_size", 4)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("asr.batch_size 必须为正整数")
    seconds = supplied.get("max_batch_seconds", 40.0)
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 0 < seconds < float("inf"):
        raise ValueError("asr.max_batch_seconds 必须为有限正数")
    interpreter = supplied.get("python_executable")
    if interpreter is None:
        interpreter = default_asr_python()
    if not isinstance(interpreter, str) or not interpreter.strip():
        raise ValueError("asr.python_executable 必须为解释器路径或 null")
    return {"models": list(models), "batch_size": batch_size, "max_batch_seconds": float(seconds),
            "python_executable": str(Path(interpreter).expanduser().resolve())}


def asr_resource_identity(options=None, *, language="en"):
    """不加载模型即可取得所选识别器和公共规范化资源的固定身份。"""
    configuration = normalize_asr_config(options)
    identity = {"models": [{"id": name, **ASR_MODEL_SPECS[name], "manifest_sha256": ASR_MANIFEST_SHA256[name]}
                           for name in configuration["models"]]}
    if normalize_asr_language(language) == "zh":
        return {**identity, "language": language, "normalizer": dict(CHINESE_NORMALIZER)}
    return {**identity, "normalizer_sha256": NORMALIZER_SHA256}
