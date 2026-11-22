"""持久复用素材音频头与派生语料池，缓存状态独立于数据集复现身份。"""

import hashlib
import json
import os
import warnings
from pathlib import Path

from filelock import FileLock


CORPUS_CACHE_VERSION = 1
DEFAULT_CACHE_ROOT = "/data/ssd1/yifei.yang/Datasets/SimMC/.cache"


def content_fingerprint(value):
    """为具有确定字段和值的缓存依赖计算稳定摘要。"""
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def file_fingerprint(path):
    """流式校验索引文件内容，并拒绝哈希过程中发生的修改。"""
    path = Path(path).resolve()
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"建立缓存依赖时文件发生变化：{path}")
    return {"path": str(path), "sha256": digest.hexdigest(),
            "size_bytes": after.st_size, "mtime_ns": after.st_mtime_ns}


def speech_pool_rules():
    """将实际筛选代码版本纳入派生池身份，避免规则变化误用旧结果。"""
    root = Path(__file__).resolve().parents[1]
    names = ("audio/corpus_index.py", "audio/aligned_audio.py", "audio/audio_plan.py",
             "audio/audio_quality.py", "audio/word_timestamps.py", "audio/waveform_preparation.py",
             "runtime/random_seed.py")
    return {name: file_fingerprint(root / name)["sha256"] for name in names}


def _read(path):
    """读取通过版本和完整内容摘要验证的 JSON 缓存。"""
    try:
        envelope = json.loads(path.read_text(encoding="utf-8"))
        payload = envelope["payload"]
        if (envelope["version"] == CORPUS_CACHE_VERSION
                and envelope["sha256"] == content_fingerprint(payload)):
            return payload
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def _write(path, payload):
    """在同目录完成写入和同步后原子发布完整缓存。"""
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    envelope = {"version": CORPUS_CACHE_VERSION, "sha256": content_fingerprint(payload), "payload": payload}
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(envelope, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class CorpusCache(dict):
    """管理一次素材准备的共享音频头索引与按依赖键区分的派生池。

    参数：config 为展开后的合成配置；缓存关闭或不可写时退化为本次进程内缓存。
    """

    def __init__(self, config):
        """初始化缓存位置和命中统计，不提前扫描或打开素材音频。"""
        super().__init__()
        self.enabled = config.get("corpus_cache_enabled", True)
        self.refresh = config.get("corpus_cache_refresh", False)
        self.root = Path(config.get("corpus_cache_root") or DEFAULT_CACHE_ROOT).expanduser().resolve() / "corpus_indexes"
        roots = [str(Path(config[key]).resolve()) for key in ("librispeech_root", "noise_root")]
        self.path = self.root / f"headers_{content_fingerprint(roots)}.json"
        self.lock = None
        self.statistics = {"enabled": self.enabled, "root": str(self.root), "header_hits": 0,
                           "header_reads": 0, "derived_hits": 0, "derived_builds": 0}

    def __enter__(self):
        """独占音频头清单，复用前一任务成功发布的缓存。"""
        if not self.enabled:
            return self
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            self.lock = FileLock(str(self.path) + ".lock")
            self.lock.acquire()
            loaded = None if self.refresh else _read(self.path)
            if isinstance(loaded, dict):
                self.update(loaded)
        except OSError as error:
            if self.lock is not None and self.lock.is_locked:
                self.lock.release()
            self.lock = None
            self.enabled = False
            self.statistics.update(enabled=False, fallback=f"{type(error).__name__}: {error}")
            warnings.warn(f"素材缓存不可用，将重新检查素材：{error}", RuntimeWarning)
        return self

    def __exit__(self, error_type, error, traceback):
        """仅在素材准备成功时发布音频头清单，并始终释放锁。"""
        try:
            if self.enabled and error_type is None:
                try:
                    _write(self.path, dict(self))
                except OSError as failure:
                    self.statistics["write_error"] = f"{type(failure).__name__}: {failure}"
                    warnings.warn(f"音频头缓存未写入，本次合成仍使用已检查索引：{failure}", RuntimeWarning)
        finally:
            if self.lock is not None:
                self.lock.release()

    def header(self, key, stat):
        """仅返回仍与当前文件属性一致的完整基础音频头。"""
        value = self.get(key)
        fields = ("frames", "sample_rate", "channels", "size_bytes", "mtime_ns")
        valid = (isinstance(value, dict) and set(value) == set(fields)
                 and all(type(value[field]) is int for field in fields)
                 and all(value[field] > 0 for field in fields[:4])
                 and value["size_bytes"] == stat.st_size and value["mtime_ns"] == stat.st_mtime_ns)
        self.statistics["header_hits" if valid else "header_reads"] += 1
        return value if valid else None

    def prune_noise(self, root, current):
        """移除完整噪声库扫描中已经删除或改名的基础索引项。"""
        root = Path(root).resolve()
        for key in list(self):
            if Path(key).is_relative_to(root) and key not in current:
                del self[key]

    def derived(self, category, dependencies, build):
        """复用内容与规则一致的派生池，损坏或未命中时原样重新生成。"""
        if not self.enabled:
            self.statistics["derived_builds"] += 1
            return build()
        path = self.root / f"{category}_{content_fingerprint(dependencies)}.json"
        try:
            with FileLock(str(path) + ".lock"):
                payload = None if self.refresh else _read(path)
                if (isinstance(payload, dict) and payload.get("dependencies") == dependencies
                        and isinstance(payload.get("result"), dict)):
                    self.statistics["derived_hits"] += 1
                    return payload["result"]
                self.statistics["derived_builds"] += 1
                result = build()
                try:
                    _write(path, {"dependencies": dependencies, "result": result})
                except OSError as error:
                    self.statistics["write_error"] = f"{type(error).__name__}: {error}"
                return result
        except OSError as error:
            self.statistics["write_error"] = f"{type(error).__name__}: {error}"
            self.statistics["derived_builds"] += 1
            return build()
