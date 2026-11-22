"""比较两种 SpatialNet CORE 的原版、布局优化和联合编译，保存数值误差与端到端延迟。"""

import csv
import gc
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from datetime import datetime

import numpy as np
import soundfile as sf
import torch


CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

args = {
    "models": ["standard", "layerwise"],  # 标准前端融合版和六层逐层融合版。
    "device": "auto",  # 优先选择空闲 CUDA 卡，无空闲卡时使用 cuda:0；也可明确指定 cuda:N。
    "audio_path": "/data/hdd0/wentao.hua/DataSets/Joint_Task_Harder_v1/test/noisy/0001.wav",  # 共用真实六通道音频。
    "directions": [52.8774, 3.1582],  # 音频对应的方位角和俯仰角，单位度。
    "durations": [4, 10],  # 正式测速音频长度，单位秒。
    "batch_size": 1,  # 正式测速的混合样本批量。
    "seed": 10,  # 各原版与优化版共享权重的初始化种子。
    "cpu_threads": 4,  # 每个测速进程的 CPU 运算线程数。
    "warmup": 5,  # 每个执行模式编译后额外预热次数。
    "rounds": 4,  # 交替切换模式的正式计时轮数。
    "iterations": 30,  # 每轮、每模式的前向次数。
    "verify_extra_shapes": True,  # 额外核查批量二、非整秒、静音和方向变化。
    "profile": True,  # 正式计时完成后单独统计算子、拷贝与 CUDA 内核次数。
    "rtol": 1.0e-4,  # FP32 波形比较的相对容差。
    "atol": 1.0e-5,  # FP32 波形比较的绝对容差。
    "output_root": "/data/ssd1/yifei.yang/EXP_Results/benchmarks",  # 原始计时及复现记录父目录。
}
MODEL_MODULES = {
    "standard": "SpatialNet_CORE",
    "layerwise": "SpatialNet_CORE_layerwise",
}
MODES = ("original", "layout", "compile")


def _file_hash(path):
    """流式计算源码与输入音频的 SHA-256。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path, payload):
    """通过同目录替换保存阶段状态和完整结果。"""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _gpu_snapshot():
    """保存外部 GPU 进程与负载，说明共享设备的测量条件。"""
    result = {}
    queries = {
        "devices": "index,uuid,name,memory.used,memory.free,utilization.gpu",
        "processes": "gpu_uuid,pid,used_memory",
    }
    for name, fields in queries.items():
        kind = "--query-gpu" if name == "devices" else "--query-compute-apps"
        try:
            run = subprocess.run(["nvidia-smi", f"{kind}={fields}", "--format=csv,noheader"],
                                 text=True, capture_output=True, timeout=15)
            result[name] = run.stdout.strip() if run.returncode == 0 else run.stderr.strip()
        except (OSError, subprocess.TimeoutExpired) as error:
            result[name] = str(error)
    return result


def _select_device(token):
    """选择同一张 CUDA 卡，存在共享负载时保留完整采样记录。"""
    if not torch.cuda.is_available():
        raise RuntimeError("联合编译测速需要 CUDA；CPU 正确性核验由模型普通路径完成")
    if token != "auto":
        device = torch.device(token)
        if device.type != "cuda":
            raise ValueError("正式测速设备必须是 CUDA")
        torch.cuda.set_device(device)
        return device
    snapshot = _gpu_snapshot()
    occupied = {line.split(",")[0].strip() for line in snapshot["processes"].splitlines() if "," in line}
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        if str(properties.uuid) not in occupied:
            torch.cuda.set_device(index)
            return torch.device("cuda", index)
    torch.cuda.set_device(0)
    return torch.device("cuda", 0)


def _weights_hash(state):
    """记录共享初始化权重的参数键、形状和内容身份。"""
    digest = hashlib.sha256()
    for name, value in state.items():
        digest.update(name.encode())
        digest.update(str((tuple(value.shape), value.dtype)).encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _load_pair(name, seed, device):
    """按默认构造参数创建原版和优化版，并严格共享同一份初始化权重。"""
    module_name = MODEL_MODULES[name]
    baseline_module = importlib.import_module(f"models.dse.{module_name}")
    optimized_module = importlib.import_module(f"models.dse.{module_name}_optimized")
    torch.manual_seed(seed)
    baseline = baseline_module.CORE().float().eval()
    state = baseline.state_dict()
    instances = {"original": baseline}
    for mode in ("layout", "compile"):
        optimized = optimized_module.CORE().float().eval()
        optimized.load_state_dict(state, strict=True)
        optimized_state = optimized.state_dict()
        if list(state) != list(optimized_state) or any(
                state[key].shape != optimized_state[key].shape or not torch.equal(state[key], optimized_state[key])
                for key in state):
            raise RuntimeError(f"{name} 优化前后的检查点键、形状或内容不一致")
        instances[mode] = optimized
    information = {
        "parameters": sum(value.numel() for value in baseline.parameters()),
        "state_keys": len(state), "weights_sha256": _weights_hash(state),
        "constructor": str(inspect.signature(baseline_module.CORE)),
        "source": {
            module_name: _file_hash(baseline_module.__file__),
            module_name + "_optimized": _file_hash(optimized_module.__file__),
        },
    }
    for mode, model in instances.items():
        model.to(device)
        if mode != "original":
            model.set_inference_optimization(mode)
    return instances, information


def _error(reference, estimate, rtol, atol):
    """核验波形并记录最大绝对误差和相对均方根误差。"""
    if estimate.shape != reference.shape or not torch.isfinite(estimate).all():
        raise RuntimeError("优化前后的波形长度不一致或输出包含非有限值")
    difference = estimate.double() - reference.double()
    relative = torch.sqrt(difference.square().mean()) / torch.sqrt(reference.double().square().mean()).clamp_min(1.0e-12)
    result = {
        "max_absolute": float(difference.abs().max()),
        "relative_rms": float(relative),
        "allclose": bool(torch.allclose(reference, estimate, rtol=rtol, atol=atol)),
    }
    if not result["allclose"]:
        raise RuntimeError(f"FP32 波形超出容差：{result}")
    return result


def _forward(model, inputs, directions, device):
    """同步并测量完整波形前向，包含 STFT 和波形重建。"""
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    output = model(inputs, directions)
    torch.cuda.synchronize(device)
    return output, (time.perf_counter() - started) * 1000


def _summarize(values):
    """统计原始前向计时的中心值与波动范围。"""
    return {
        "count": len(values), "mean_ms": float(np.mean(values)),
        "median_ms": float(np.median(values)), "p10_ms": float(np.percentile(values, 10)),
        "p90_ms": float(np.percentile(values, 90)),
    }


def _write_tables(directory, report):
    """保存原始延迟、总体比较及可直接阅读的中文报告。"""
    for filename, rows in (("timings.csv", report["timings"]), ("comparison.csv", report["summary"])):
        if rows:
            with (directory / filename).open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    lines = [
        "SpatialNet CORE 端到端推理优化比较",
        f"状态 {report['status']}，设备 {report['device']}，{report['gpu_name']}",
        "默认模型配置，各原版/优化版严格共享同一初始化权重；FP32、eval、inference_mode。",
        "计时包含 STFT/iSTFT，排除模型加载、音频读写和设备传输；编译首调用单独记录。",
        "MAC 理论计算结构和参数量保持对应原模型不变，CUDA 图缓存及编译工作区另计显存。",
        "",
    ]
    for row in report["summary"]:
        lines.append(
            f"{row['model']} / {row['duration_s']}秒 / {row['mode']}："
            f"均值{row['mean_ms']:.3f}ms，中位数{row['median_ms']:.3f}ms，"
            f"较原版中位数耗时减少{row['latency_reduction_percent']:.2f}%，RTF={row['rtf']:.5f}，"
            f"峰值已分配显存{row['peak_allocated_mib']:.1f}MiB。"
        )
    if report.get("error"):
        lines += ["", f"异常 {report['error']}"]
    lines += ["", "GPU 负载见 results.json 的 telemetry，共享负载下绝对延迟可能波动。"]
    (directory / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _extra_checks(instances, waveform, directions, options, device):
    """检查批量二、变化方向、非整秒和静音，避免图重放复用旧值。"""
    cases = [
        ("batch_two", torch.stack((waveform[:, :2048], waveform[:, 1024:3072])),
         torch.cat((directions, directions + directions.new_tensor([[15.0, -5.0]])))),
        ("non_integral", waveform[:, :64013].unsqueeze(0), directions),
        ("silence", torch.zeros_like(waveform[:, :2048]).unsqueeze(0), directions),
    ]
    results = []
    for label, inputs, angles in cases:
        inputs = inputs.to(device)
        reference = instances["original"](inputs, angles).clone()
        for mode in ("layout", "compile"):
            actual = instances[mode](inputs, angles).clone()
            results.append({"case": label, "mode": mode,
                            **_error(reference, actual, options["rtol"], options["atol"])})
    return results


def _profile_instances(instances, inputs, directions, name, directory, device):
    """在独立前向中统计算子和内核，避免分析器干扰正式计时。"""
    summaries = []
    for mode, model in instances.items():
        torch.cuda.synchronize(device)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as profiler:
            output = model(inputs, directions)
            torch.cuda.synchronize(device)
            del output
        rows = [{"operator": item.key, "calls": item.count,
                 "self_cpu_us": item.self_cpu_time_total,
                 "self_device_us": item.self_device_time_total}
                for item in profiler.key_averages()]
        with (directory / f"operators_{name}_{mode}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        summaries.append({
            "model": name, "mode": mode,
            "cuda_kernel_events": sum(event.device_type == torch.autograd.DeviceType.CUDA
                                      for event in profiler.events()),
            "copies": {row["operator"]: row["calls"] for row in rows
                       if row["operator"] in ("aten::contiguous", "aten::clone", "aten::copy_")},
        })
    return summaries


def run_benchmark(options):
    """完成两模型的数值核验、交替测速和原始结果发布。"""
    if (not options["models"] or set(options["models"]) - MODEL_MODULES.keys()
            or any(type(options[key]) is not int or options[key] < 1
                   for key in ("batch_size", "cpu_threads", "warmup", "rounds", "iterations"))
            or options["rtol"] < 0 or options["atol"] < 0):
        raise ValueError("模型名称、计时次数、批量或误差容差配置不合法")
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")
    torch.set_num_threads(options["cpu_threads"])
    torch.manual_seed(options["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = _select_device(options["device"])
    wave, rate = sf.read(options["audio_path"], dtype="float32", always_2d=True)
    if rate != 16000 or wave.shape[1] != 6 or not np.isfinite(wave).all():
        raise ValueError("测速音频需要有限值的六通道 16 kHz WAV")
    if any(duration <= 0 or round(duration * rate) > len(wave) for duration in options["durations"]):
        raise ValueError("音频长度必须为正数且不超过输入 WAV")
    waveform = torch.from_numpy(wave.T.copy())
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    directory = Path(options["output_root"]) / f"spatialnet_core_optimization_{stamp}"
    directory.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running", "settings": options, "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device), "hostname": platform.node(),
        "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "input_sha256": _file_hash(options["audio_path"]), "source_sha256": _file_hash(__file__),
        "models": {}, "first_calls": [], "errors": [], "timings": [], "summary": [], "telemetry": [], "profiles": [],
    }
    path = directory / "results.json"
    print(f"测速结果目录：{directory}", flush=True)
    _write_json(path, report)
    try:
        with torch.inference_mode():
            for name in options["models"]:
                instances, metadata = _load_pair(name, options["seed"], device)
                report["models"][name] = metadata
                direction = torch.tensor([options["directions"]], dtype=torch.float32, device=device)
                directions = direction.repeat(options["batch_size"], 1)
                for duration in options["durations"]:
                    inputs = waveform[:, :round(duration * rate)].unsqueeze(0).repeat(options["batch_size"], 1, 1).to(device)
                    reference = instances["original"](inputs, directions).clone()
                    peaks = {mode: 0.0 for mode in MODES}
                    # 各模式使用独立实例保存编译缓存，冷调用与正式计时分开。
                    for mode in MODES:
                        model = instances[mode]
                        result, elapsed = _forward(model, inputs, directions, device)
                        actual = result.clone()
                        del result
                        report["first_calls"].append({"model": name, "duration_s": duration,
                                                      "mode": mode, "milliseconds": elapsed})
                        report["errors"].append({"model": name, "duration_s": duration, "mode": mode,
                                                 **_error(reference, actual, options["rtol"], options["atol"])})
                        del actual
                        for _ in range(options["warmup"]):
                            result = model(inputs, directions)
                            del result
                        torch.cuda.synchronize(device)
                        print(f"{name} {duration}s {mode} 首调用{elapsed / 1000:.2f}s，数值核验及预热通过", flush=True)
                        _write_json(path, report)
                    orders = (MODES, tuple(reversed(MODES)), ("layout", "original", "compile"),
                              ("compile", "original", "layout"))
                    for round_index in range(options["rounds"]):
                        for mode in orders[round_index % len(orders)]:
                            model = instances[mode]
                            torch.cuda.reset_peak_memory_stats(device)
                            values = []
                            for iteration in range(options["iterations"]):
                                result, elapsed = _forward(model, inputs, directions, device)
                                del result
                                values.append(elapsed)
                                report["timings"].append({
                                    "model": name, "duration_s": duration, "mode": mode,
                                    "round": round_index + 1, "iteration": iteration + 1, "milliseconds": elapsed,
                                })
                            report["telemetry"].append({"model": name, "duration_s": duration,
                                                        "mode": mode, "round": round_index + 1, **_gpu_snapshot()})
                            print(f"{name} {duration}s {mode} 第{round_index + 1}轮 中位数{np.median(values):.3f}ms", flush=True)
                            peaks[mode] = max(peaks[mode], torch.cuda.max_memory_allocated(device) / 1024**2)
                            _write_json(path, report)
                    original = [row["milliseconds"] for row in report["timings"]
                                if row["model"] == name and row["duration_s"] == duration and row["mode"] == "original"]
                    for mode in MODES:
                        values = [row["milliseconds"] for row in report["timings"]
                                  if row["model"] == name and row["duration_s"] == duration and row["mode"] == mode]
                        summary = {"model": name, "duration_s": duration, "mode": mode, **_summarize(values)}
                        summary.update(
                            latency_reduction_percent=100 * (1 - summary["median_ms"] / float(np.median(original))),
                            rtf=summary["mean_ms"] / (duration * 1000 * options["batch_size"]),
                            peak_allocated_mib=peaks[mode],
                        )
                        report["summary"].append(summary)
                    _write_json(path, report)
                    _write_tables(directory, report)
                    del inputs, reference
                if options["profile"]:
                    inputs = waveform[:, :round(options["durations"][0] * rate)].unsqueeze(0)
                    inputs = inputs.repeat(options["batch_size"], 1, 1).to(device)
                    report["profiles"].extend(_profile_instances(instances, inputs, directions, name, directory, device))
                    del inputs
                if options["verify_extra_shapes"]:
                    report["errors"].extend({"model": name, **item} for item in
                                            _extra_checks(instances, waveform, direction, options, device))
                del instances, model
                gc.collect()
                torch.cuda.empty_cache()
        report["status"] = "completed"
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        _write_json(path, report)
        _write_tables(directory, report)
    return directory


def main():
    """从顶部 args 运行两模型端到端速度比较。"""
    return run_benchmark(args)


if __name__ == "__main__":
    main()
