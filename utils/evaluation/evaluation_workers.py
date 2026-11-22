"""为各评估进程分摊整轮 CPU 预算，有界流水评分并逐块发布性能统计。"""

import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import psutil
import torch
from threadpoolctl import threadpool_limits

from utils.evaluation.cpu_metrics import available_cpu_count
from utils.evaluation.evaluation_engine import evaluate_batches, metric_suite_options, write_evaluation
from utils.evaluation.metric_suite import MetricSuite
from utils.inference.inference_config import read_json
from utils.inference.inference_data import annotation_identity
from utils.inference.inference_output import write_json
from utils.runtime.processes import collect_processes, process_identity, terminate_processes


WORKER_ENV = "CORE_DSE_EVALUATION_WORKER"


def _run_worker(directory):
    """初始化一次指标模型，逐块处理分片并持续发布性能统计。"""
    suite = None
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        options = read_json(directory / "metrics.json")
        if options["device"] == "cuda":
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError("CUDA 评估进程必须恰好看到指派的一张卡")
            torch.cuda.set_device(0)
        suite = MetricSuite(**options, cpu_threads=1)
        with threadpool_limits(limits=1):
            write_json(directory / "ready.json", suite.metadata())
            write_json(directory / "performance.json", suite.performance())
            sequence = 0
            while not (directory.parent / "stop").is_file():
                job_path = directory / f"job_{sequence}.json"
                if not job_path.is_file():
                    time.sleep(0.02)
                    continue
                job = read_json(job_path)
                records = []
                with (directory / f"count_{sequence}").open("ab", buffering=0) as counter:
                    try:
                        for record in evaluate_batches(job["task"], job["dataset"], job["items"], suite):
                            records.append(record)
                            counter.write(b"\x01")
                            if len(records) % suite.metric_batch_size == 0:
                                write_json(directory / "performance.json", suite.performance())
                    except Exception as error:
                        raise RuntimeError(f"{job['dataset']['name']}/{job['output_name']}：{error}") from error
                write_json(directory / "performance.json", suite.performance())
                write_json(directory / f"result_{sequence}.json", records)
                sequence += 1
    except Exception as error:
        write_json(directory / "error.json", {"error": f"{type(error).__name__}: {error}"})
        raise
    finally:
        if suite is not None:
            suite.close()


class EvaluationWorkers:
    """让固定的评估进程组连续处理各输出分支。"""

    def __init__(self, directory):
        """记录临时控制目录及本次启动的进程身份。"""
        self.directory = directory
        self.log_path = directory / "workers.log"
        self.processes = []
        self.known = {}
        self.sequence = 0
        self.metadata = None

    def start(self, code_root, device_tokens, options):
        """按进程隔离 GPU 可见性，设置单线程计算环境并等待模型加载。"""
        environment = os.environ.copy()
        environment.update(
            PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1",
            OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
            BLIS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
        )
        with self.log_path.open("a", encoding="utf-8") as log:
            budget = min(options.get("metric_cpu_workers", 32), available_cpu_count())
            for rank, token in enumerate(device_tokens):
                folder = self.directory / str(rank)
                folder.mkdir()
                # 整轮预算按当前评估进程分配，ready 中只记录相同的总预算。
                share = max(1, budget // len(device_tokens) + (rank < budget % len(device_tokens)))
                worker_options = {**options, "metric_cpu_workers": share, "metric_cpu_worker_budget": budget}
                write_json(folder / "metrics.json", worker_options)
                child = subprocess.Popen(
                    [sys.executable, "-B", "-m", "utils.evaluation.evaluation_workers"],
                    cwd=code_root, env={**environment, "CUDA_VISIBLE_DEVICES": token, WORKER_ENV: str(folder)},
                    stdout=log, stderr=subprocess.STDOUT, close_fds=True,
                )
                self.processes.append((child, folder))
                try:
                    identity = process_identity(psutil.Process(child.pid))
                    self.known[(identity["pid"], identity["create_time"])] = identity
                except psutil.NoSuchProcess:
                    self._check_processes()
        ready = [folder / "ready.json" for _, folder in self.processes]
        while not all(path.is_file() for path in ready):
            self._check_processes()
            time.sleep(0.05)
        self._check_processes()
        self.metadata = read_json(ready[0])
        if any(read_json(path) != self.metadata for path in ready[1:]):
            raise RuntimeError("评估进程加载的指标环境或权重不一致")
        if options["device"] == "cuda":
            self.metadata["evaluation_workers"] = {"count": len(device_tokens), "device_tokens": list(device_tokens)}

    def _check_processes(self):
        """及时报告真实 worker 异常，避免等待永远不会出现的结果。"""
        for child, folder in self.processes:
            error_path = folder / "error.json"
            if error_path.is_file():
                raise RuntimeError(f"评估进程 {folder.name} 失败：{read_json(error_path)['error']}")
            if child.poll() is not None:
                detail = self.log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
                raise RuntimeError(f"评估进程 {folder.name} 提前退出，退出码={child.returncode}\n{detail}")

    def evaluate(self, dataset_dir, output_name, task, dataset, samples, indexed, on_progress, on_saving=None):
        """分发一个输出分支，按输入顺序合并完整结果后统一发布。"""
        ordered = self._collect(output_name, task, dataset, samples, indexed, on_progress, on_saving)
        mapping = [row for record in ordered for row in record["mapping"]]
        metrics = [row for record in ordered for row in record["metrics"]]
        write_evaluation(dataset_dir, output_name, mapping, metrics)
        return annotation_identity(samples)

    def evaluate_mixtures(self, dataset, samples, on_progress):
        """每条混合只分发一次，返回逐参考和共享评分。"""
        return self._collect("mixture", "doa_separation", dataset, samples, None, on_progress)

    def _collect(self, output_name, task, dataset, samples, indexed, on_progress, on_saving=None):
        """分发工作并按输入顺序回收全部评分。"""
        sequence = self.sequence
        self.sequence += 1
        shards = []
        for rank, (_, folder) in enumerate(self.processes):
            positions = range(rank, len(samples), len(self.processes))
            counter = folder / f"count_{sequence}"
            counter.touch()
            result = folder / f"result_{sequence}.json"
            shards.append((positions, counter, result))
            items = [(samples[index], None if indexed is None else indexed[samples[index]["sample_id"]])
                     for index in positions]
            write_json(folder / f"job_{sequence}.json",
                       {"task": task, "dataset": dataset, "output_name": output_name, "items": items})

        while True:
            self._check_processes()
            on_progress(sum(counter.stat().st_size for _, counter, _ in shards))
            if all(result.is_file() for _, _, result in shards):
                break
            time.sleep(0.05)
        on_progress(len(samples))
        if on_saving is not None:
            on_saving()

        ordered = [None] * len(samples)
        for positions, _, result in shards:
            records = read_json(result)
            if len(records) != len(positions):
                raise RuntimeError(f"评估分片结果数与任务数不一致：{output_name}")
            for index, record in zip(positions, records):
                sample = samples[index]
                count = record["target_count"]
                if sample["sample_id"] != record["sample_id"] or (sample["target_count"] not in (None, count)):
                    raise RuntimeError(f"评估结果与任务不一致：{output_name}/{sample['sample_id']}")
                sample["target_count"] = count
                ordered[index] = record

        performance = {}
        for _, folder in self.processes:
            path = folder / "performance.json"
            for name, values in (read_json(path) if path.is_file() else {}).items():
                total = performance.setdefault(name, {})
                for key, value in values.items():
                    total[key] = max(total.get(key, 0), value) if key == "peak_memory_bytes" else total.get(key, 0) + value
        self.metadata["performance"] = performance
        return ordered

    def release_branch(self):
        """删除已发布分支的临时任务、计数和结果。"""
        sequence = self.sequence - 1
        for _, folder in self.processes:
            for name in (f"job_{sequence}.json", f"count_{sequence}", f"result_{sequence}.json"):
                (folder / name).unlink(missing_ok=True)

    def close(self):
        """通知完成任务的进程退出并确认退出码。"""
        (self.directory / "stop").touch()
        for child, folder in self.processes:
            if child.wait(timeout=30) != 0:
                raise RuntimeError(f"评估进程 {folder.name} 未正常退出，退出码={child.returncode}")

    def terminate(self):
        """清理当前评估创建的进程及其后代。"""
        for identity in list(self.known.values()):
            collect_processes(identity, self.known)
        terminate_processes(list(self.known.values()))
        for child, _ in self.processes:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=5)


@contextmanager
def evaluation_workers(code_root, config, datasets, temporary_root=None, *, device_tokens=()):
    """复用 CPU 进程或按所分配的设备令牌创建 CUDA 进程。"""
    options = metric_suite_options(config, datasets)
    count = min(config["runtime"]["metric_workers"], max(len(samples) for _, samples in datasets),
                options.get("metric_cpu_workers", 32), available_cpu_count())
    if options["device"] == "cuda":
        if isinstance(device_tokens, (str, bytes)) or not device_tokens:
            raise ValueError("CUDA 评估需要已分配的设备令牌序列")
        tokens = tuple(str(token).strip() for token in device_tokens)
        if len(set(tokens)) != len(tokens) or any(token in {"", "-1"} or "," in token for token in tokens):
            raise ValueError("CUDA 评估设备令牌必须非空、唯一且每项只对应一张卡")
        tokens = tokens[:count]
    else:
        count = min(count, options.get("metric_cpu_workers", 32), available_cpu_count())
        tokens = ("",) * count
    with tempfile.TemporaryDirectory(prefix="core_dse_evaluation_", dir=temporary_root) as temporary:
        pool = EvaluationWorkers(Path(temporary))
        try:
            pool.start(code_root, tokens, options)
            yield pool
            pool.close()
        finally:
            pool.terminate()


if __name__ == "__main__":
    _run_worker(Path(os.environ[WORKER_ENV]))
