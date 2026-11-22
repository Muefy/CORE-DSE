"""按参考波形内容和实现版本持久缓存 PESQ 自比较资格，不缓存未知异常。"""

import hashlib
import importlib.metadata
import json
import os
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
from filelock import FileLock, Timeout


CACHE_ROOT = Path("/data/ssd1/yifei.yang/Datasets/SimMC/.cache/pesq_reference")
_RULE = "pesq_reference_self_compare_v1"
_CACHE_WARNING_ISSUED = False


@lru_cache(maxsize=None)
def _version(name):
    """读取算法依赖版本以隔离可能改变结果的实现。"""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def reference_key(reference, sample_rate):
    """对实际参考 FP32 波形、采样率、模式及实现版本生成内容键。"""
    values = np.ascontiguousarray(reference, dtype="<f4")
    identity = {"rule": _RULE, "waveform_sha256": hashlib.sha256(values.tobytes()).hexdigest(),
                "samples": values.size, "sample_rate": int(sample_rate),
                "mode": "nb" if sample_rate == 8000 else "wb",
                "pesq": _version("pesq"), "torchmetrics": _version("torchmetrics"),
                "librosa": _version("librosa") if sample_rate not in (8000, 16000) else None}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()


def _cache_warning(error):
    """缓存不可用时每个进程仅提示一次，评分仍按原算法继续。"""
    global _CACHE_WARNING_ISSUED
    if not _CACHE_WARNING_ISSUED:
        warnings.warn(f"PESQ 参考资格缓存不可用，已回退到本次计算：{error}", RuntimeWarning, stacklevel=2)
        _CACHE_WARNING_ISSUED = True


def cached_reference_status(reference, sample_rate, calculate, root=None):
    """缓存故障时原样计算资格，不将磁盘故障误记为指标失败。"""
    key = reference_key(reference, sample_rate)
    directory = Path(root or CACHE_ROOT) / key[:2]
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        _cache_warning(error)
        eligible, reason = calculate()
        return eligible, reason, False
    path = directory / f"{key}.json"
    # 锁文件保持稳定，避免并发进程锁到不同 inode。
    lock = FileLock(str(directory / f"{key}.lock"), timeout=120)
    try:
        lock.acquire()
    except (OSError, Timeout) as error:
        _cache_warning(error)
        eligible, reason = calculate()
        return eligible, reason, False
    try:
        if path.is_file():
            try:
                stored = json.loads(path.read_text(encoding="utf-8"))
                if stored.get("key") == key and type(stored.get("eligible")) is bool and isinstance(stored.get("reason"), str):
                    return stored["eligible"], stored["reason"], True
            except (OSError, ValueError, TypeError):
                pass
        eligible, reason = calculate()
        payload = {"key": key, "eligible": eligible, "reason": reason}
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            temporary.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            os.replace(temporary, path)
        except OSError as error:
            _cache_warning(error)
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
        return eligible, reason, False
    finally:
        try:
            lock.release()
        except OSError as error:
            _cache_warning(error)
