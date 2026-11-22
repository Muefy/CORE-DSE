"""在独立单线程 CPU 进程中计算 PESQ、ESTOI 和 DNSMOS，供 GPU 评分流水复用。"""

import hashlib
import multiprocessing
import os
import time
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path

import numpy as np

from utils.evaluation.pesq_reference_cache import cached_reference_status


_DNS_MODELS = {}
_THREAD_LIMIT = None


class CPUScoreError(RuntimeError):
    """携带原 CPU 指标异常文本，保留统一报告中的既有错误说明。"""

    def __init__(self, reason):
        """保存来自子进程的原始异常类型及消息。"""
        super().__init__(reason)
        self.metric_reason = reason


def available_cpu_count():
    """同时考虑进程 affinity 和 cgroup CPU 配额，避免超额启动指标进程。"""
    count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:
        relative = next(line.split(":", 2)[2] for line in Path("/proc/self/cgroup").read_text().splitlines()
                        if line.startswith("0::"))
        folder = Path("/sys/fs/cgroup") / relative.lstrip("/")
        while folder.is_relative_to(Path("/sys/fs/cgroup")):
            limit = folder / "cpu.max"
            if limit.is_file():
                quota, period = limit.read_text().split()
                if quota != "max":
                    count = min(count, max(1, int(quota) // int(period)))
            if folder == Path("/sys/fs/cgroup"):
                break
            folder = folder.parent
    except (OSError, ValueError, StopIteration):
        pass
    return max(1, count)


def waveform_key(waveform, sample_rate):
    """为有界批次的完整波形生成稳定缓存键。"""
    audio = np.ascontiguousarray(waveform, dtype=np.float32)
    return int(sample_rate), audio.size, hashlib.sha256(audio.tobytes()).hexdigest()


def paired_key(estimate, reference, sample_rate):
    """保持预测与参考有序，不将同一混合的不同参考混为一项。"""
    return waveform_key(estimate, sample_rate), waveform_key(reference, sample_rate)


def _initialize_worker():
    """禁止 CPU 子进程使用 CUDA，并将数值库内部线程数固定为一。"""
    global _THREAD_LIMIT
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", BLIS_NUM_THREADS="1",
                      VECLIB_MAXIMUM_THREADS="1")
    from threadpoolctl import threadpool_limits
    _THREAD_LIMIT = threadpool_limits(limits=1)
    # 当前 DNSMOS 后端只解析 torch.device，不创建任何 CUDA 模型或上下文。
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def _entry(calculate):
    """将单项异常作为指标结果返回，不让一个坏样本终止其他评分。"""
    try:
        return {"value": calculate(), "error": None}
    except Exception as error:
        return {"value": None, "error": f"{type(error).__name__}: {error}"}


def _pesq_audio(audio, sample_rate):
    """沿用原 PESQ 的采样率限制和高采样率重采样规则。"""
    if sample_rate in (8000, 16000):
        return audio, sample_rate
    if sample_rate < 16000:
        raise ValueError("PESQ 仅支持8000Hz或不低于16000Hz的输入")
    import librosa
    return librosa.resample(audio, orig_sr=sample_rate, target_sr=16000), 16000


def _pesq(estimate, reference, sample_rate):
    """调用与 TorchMetrics 相同的 PESQ 后端并保留其 FP32 返回精度。"""
    import pesq
    estimate, rate = _pesq_audio(estimate, sample_rate)
    reference, _ = _pesq_audio(reference, sample_rate)
    return float(np.float32(pesq.pesq(rate, reference, estimate, "nb" if rate == 8000 else "wb")))


def _reference_status(reference, sample_rate):
    """只将确定的 PESQ 资格成功或参考不适用状态写入跨任务缓存。"""
    import pesq

    def calculate():
        """用原参考自比较定义检查资格，未知异常继续向上传播。"""
        try:
            value = _pesq(reference, reference, sample_rate)
            if not np.isfinite(value):
                raise RuntimeError("PESQ 参考自比较返回非有限值")
            return True, ""
        except (pesq.BufferTooShortError, pesq.NoUtterancesError) as error:
            return False, f"参考无 PESQ 资格：{type(error).__name__}: {error}"

    return cached_reference_status(reference, sample_rate, calculate)


def calculate_cpu_pair(estimate, reference, sample_rate, metrics):
    """为一个预测参考组合评分，资格检查与正式 PESQ 分开计时。"""
    values, timings = {}, {}
    if metrics.get("pesq"):
        started = time.perf_counter()
        values["eligibility"] = _entry(lambda: _reference_status(reference, sample_rate))
        timings["PESQ_reference"] = time.perf_counter() - started
        status = values["eligibility"]["value"]
        if status is not None and status[0]:
            started = time.perf_counter()
            values["pesq"] = _entry(lambda: _pesq(estimate, reference, sample_rate))
            timings["PESQ"] = time.perf_counter() - started
    if metrics.get("estoi"):
        from pystoi import stoi
        started = time.perf_counter()
        values["estoi"] = _entry(lambda: float(stoi(reference, estimate, sample_rate, extended=True)))
        timings["ESTOI"] = time.perf_counter() - started
    return {"values": values, "timings": timings}


def calculate_cpu_scene(waveform, sample_rate, resource_root):
    """每个 CPU 进程复用自己的 DNSMOS CPU 会话，按完整场景评分。"""
    from utils.evaluation.dnsmos import LocalDNSMOS
    root = str(Path(resource_root).resolve())
    started = time.perf_counter()
    if root not in _DNS_MODELS:
        folder = Path(root) / "dnsmos"
        _DNS_MODELS[root] = LocalDNSMOS(folder / "sig_bak_ovr.onnx", folder / "model_v8.onnx", "cpu", cpu_threads=1)
    values = _entry(lambda: _DNS_MODELS[root](waveform, sample_rate))
    return {"values": {"dnsmos": values}, "timings": {"DNSMOS": time.perf_counter() - started}}


class CPUScorePool:
    """在有限的 CPU 进程预算内执行不依赖神经模型的指标任务。"""

    def __init__(self, workers):
        """保留单进程基准路径，其他情况采用不会继承 CUDA 上下文的 spawn。"""
        if type(workers) is not int or workers < 1:
            raise ValueError("metric_cpu_workers 必须为正整数")
        self.workers = min(workers, available_cpu_count())
        self.executor = None

    def submit(self, function, *args):
        """延迟创建实际使用的 CPU 进程池，没有指标任务时不启动子进程。"""
        if self.workers == 1:
            future = Future()
            try:
                future.set_result(function(*args))
            except BaseException as error:
                future.set_exception(error)
            return future
        if self.executor is None:
            self.executor = ProcessPoolExecutor(max_workers=self.workers,
                mp_context=multiprocessing.get_context("spawn"), initializer=_initialize_worker)
        return self.executor.submit(function, *args)

    def close(self):
        """等待已开始任务退出，取消不再需要的队列任务。"""
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)
            self.executor = None
