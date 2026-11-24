"""展开独立测试任务并去除单人名称中的 SIR，预检后按批次完成合成评估。"""

import copy
import json
import math
import re
import time
from datetime import datetime
from pathlib import Path

import yaml

from data.generate_dataset import main as generate_dataset
from data.runtime.synthesis_args import _SynthesisYamlLoader, _flatten_grouped_config, _validate_config, max_sampled_speaker_count
from data.scene.array_geometry import get_array_positions
from utils.inference.inference_output import write_json


def _merge_groups(base, overrides):
    """递归合并一项测试的显式覆盖，不改变公共配置。"""
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge_groups(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def prepare_test_jobs(config_path):
    """读取公共分组和有序 tests 列表，得到逐项完整配置及精确输出目录。"""
    path = Path(config_path).expanduser().resolve()
    document = yaml.load(path.read_text(encoding="utf-8-sig"), Loader=_SynthesisYamlLoader)
    if not isinstance(document, dict):
        raise ValueError("独立测试配置必须为 YAML 映射")
    tests = document.pop("tests", None)
    if not isinstance(tests, list) or not tests:
        raise ValueError("tests 必须为非空任务列表")
    if document.get("dataset", {}).get("splits") != ["test"]:
        raise ValueError("独立测试入口仅接受 dataset.splits: [test]")
    jobs, names, roots = [], set(), set()
    for test in tests:
        if not isinstance(test, dict) or set(test) != {"name", "overrides"}:
            raise ValueError("每个 tests 项只接受 name 和 overrides")
        name, overrides = test["name"], test["overrides"]
        if (not isinstance(name, str) or not name or name != name.strip() or name in names
                or any(char in '/\\:*?"<>|' or ord(char) < 32 for char in name)
                or name in {".", ".."} or name.endswith(".")):
            raise ValueError(f"测试特点名称无效或重复：{name!r}")
        if not isinstance(overrides, dict) or "name" in overrides.get("scene", {}):
            raise ValueError("overrides 必须为分组映射，特点名称只在 tests.name 配置")
        names.add(name)
        grouped = _merge_groups(document, overrides)
        if grouped.get("dataset", {}).get("splits") != ["test"]:
            raise ValueError("单项测试不能启用训练集或验证集")
        scene, array = grouped["scene"], grouped["array"]
        array_name = "Custom" if array["array_id"] == "custom" else array["array_id"]
        scene["name"] = f"Test_{scene['dimension']}_Array{array_name}_{name}"
        config = _validate_config(_flatten_grouped_config(grouped), path.parent)
        if max_sampled_speaker_count(config) == 1:
            scene["name"] = re.sub(r"_SIR[^_]+(?=_|$)", "", scene["name"])
            config = _validate_config(_flatten_grouped_config(grouped), path.parent)
        if config["save_root"] in roots:
            raise ValueError(f"测试项产生重复输出目录：{config['save_root']}")
        roots.add(config["save_root"])
        jobs.append({"name": name, "config": config, "grouped": grouped})
    return jobs


def _evaluate_pending(job):
    """只补跑已完成合成的混合评估，不覆盖音频或清单。"""
    from utils.evaluation.mixture_evaluation import evaluate_test_mixture

    config = job["config"]
    return evaluate_test_mixture(
        config["save_root"], sample_rate=config["sample_rate"],
        num_channels=len(get_array_positions(config)), resource_root=config["mixture_eval_resource_root"],
        min_free_vram_gib=config["mixture_eval_min_free_vram_gib"],
        asr=config["mixture_eval_asr"], metric_batch_size=config["mixture_eval_metric_batch_size"],
        metric_cpu_workers=config["mixture_eval_metric_cpu_workers"],
        metric_prefetch_batches=config["mixture_eval_metric_prefetch_batches"],
    )


def run_test_datasets(config_path, *, state_dir=None, dry_run=False, pending_poll_seconds=60.0):
    """预检全部目录后依次合成，评估无卡时留待批次末尾补跑。"""
    jobs = prepare_test_jobs(config_path)
    if type(dry_run) is not bool or not math.isfinite(pending_poll_seconds) or pending_poll_seconds <= 0:
        raise ValueError("dry_run 须为布尔值，pending_poll_seconds 须为正数")
    for job in jobs:
        config = job["config"]
        sir = "N/A" if max_sampled_speaker_count(config) == 1 else config["sir_db"]
        print(f"[独立测试] {Path(config['save_root']).name} | 数量={config['sample_counts']['test']} "
              f"| 人数={config['speaker_count']} | SIR={sir} | SNR={config['snr_db']}", flush=True)
        if Path(config["save_root"]).exists() or Path(config["save_root"]).is_symlink():
            raise FileExistsError(f"测试集目录已存在，拒绝覆盖：{config['save_root']}")
    if dry_run:
        return {"status": "dry_run", "datasets": [job["config"]["save_root"] for job in jobs]}
    if state_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        state_dir = Path("/data/ssd1/yifei.yang/EXP_Results/schedules/test_synthesis") / stamp
    directory = Path(state_dir).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=False)
    state = {"status": "running", "config_path": str(Path(config_path).resolve()), "datasets": []}
    state_path = directory / "state.json"
    write_json(state_path, state)
    pending = []
    try:
        for position, job in enumerate(jobs, 1):
            config_file = directory / f"{position:02d}_{job['name']}.yaml"
            config_file.write_text(yaml.safe_dump(job["grouped"], allow_unicode=True, sort_keys=False), encoding="utf-8")
            record = {"name": job["name"], "root": job["config"]["save_root"], "status": "synthesizing"}
            state["datasets"].append(record)
            write_json(state_path, state)
            print(f"[独立测试] 开始 {position}/{len(jobs)}：{record['root']}", flush=True)
            generate_dataset(config_path=config_file)
            record["status"] = "completed"
            run_file = Path(record["root"]) / "test/metrics/run.json"
            if job["config"]["mixture_eval_enabled"]:
                evaluation = json.loads(run_file.read_text()) if run_file.is_file() else {"status": "pending"}
                record["evaluation"] = evaluation.get("status")
                if record["evaluation"] == "pending":
                    pending.append((job, record))
                elif record["evaluation"] != "completed":
                    record["evaluation_error"] = evaluation.get("error")
            write_json(state_path, state)
        while pending:
            state["status"] = "waiting_for_evaluation"
            write_json(state_path, state)
            for job, record in list(pending):
                evaluation = _evaluate_pending(job)
                record["evaluation"] = evaluation["status"]
                if evaluation["status"] != "pending":
                    pending.remove((job, record))
                    if evaluation["status"] == "failed":
                        record["evaluation_error"] = evaluation.get("error")
                write_json(state_path, state)
            if pending:
                print(f"[独立测试] {len(pending)} 项等待评估 GPU，{pending_poll_seconds:g} 秒后重试", flush=True)
                time.sleep(pending_poll_seconds)
        failed = [record for record in state["datasets"] if record.get("evaluation_error")]
        if failed:
            raise RuntimeError(f"音频合成已完成，{len(failed)} 项混合评估失败，详情见 {state_path}")
        state["status"] = "completed"
    except BaseException as error:
        state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                     error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(state_path, state)
    return state


def run_test_dataset_batches(config_paths, *, state_dir=None, dry_run=False, pending_poll_seconds=60.0):
    """统一预检所有配置及目录，前一批合成和评估完成后才启动下一批。"""
    if not isinstance(config_paths, (list, tuple)) or not config_paths:
        raise ValueError("config_paths 必须为非空配置路径列表")
    if type(dry_run) is not bool or not math.isfinite(pending_poll_seconds) or pending_poll_seconds <= 0:
        raise ValueError("dry_run 须为布尔值，pending_poll_seconds 须为正数")
    paths, batches, outputs = [], [], []
    for supplied in config_paths:
        if not isinstance(supplied, (str, Path)) or not str(supplied).strip():
            raise ValueError("config_paths 的每一项必须是非空路径")
        path = Path(supplied).expanduser().resolve()
        if path in paths:
            raise ValueError(f"独立测试配置重复：{path}")
        paths.append(path)
        jobs = prepare_test_jobs(path)
        roots = []
        for job in jobs:
            root = Path(job["config"]["save_root"]).expanduser().resolve()
            if any(root == previous or root.is_relative_to(previous) or previous.is_relative_to(root)
                   for previous in outputs):
                raise ValueError(f"独立测试输出目录重复或互相包含：{root}")
            original = Path(job["config"]["save_root"]).expanduser()
            if original.exists() or original.is_symlink():
                raise FileExistsError(f"测试集目录已存在，拒绝覆盖：{original}")
            outputs.append(root)
            roots.append(str(root))
        batches.append({"config_path": str(path), "status": "pending", "dataset_roots": roots})
    if state_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        state_dir = Path("/data/ssd1/yifei.yang/EXP_Results/schedules/test_synthesis") / stamp
    directory = Path(state_dir).expanduser().resolve()
    if directory.exists() or Path(state_dir).expanduser().is_symlink():
        raise FileExistsError(f"测试批次状态目录已存在：{directory}")
    if any(directory == root or directory.is_relative_to(root) or root.is_relative_to(directory)
           for root in outputs):
        raise ValueError("状态目录不能与测试集输出目录重叠")
    for position, batch in enumerate(batches, 1):
        batch["state_dir"] = str(directory / f"{position:02d}_{paths[position - 1].stem}")
        print(f"[独立测试队列] {position}/{len(batches)}：{batch['config_path']} "
              f"| 测试集数={len(batch['dataset_roots'])}", flush=True)
    state = {"status": "dry_run" if dry_run else "running", "config_paths": [str(path) for path in paths],
             "batches": batches, "started_at": datetime.now().astimezone().isoformat(timespec="seconds")}
    if dry_run:
        return state
    directory.mkdir(parents=True, exist_ok=False)
    state_path = directory / "batch_state.json"
    current = None
    try:
        write_json(state_path, state)
        for position, batch in enumerate(batches, 1):
            current = batch
            state["current_batch"] = position
            batch["status"] = "running"
            write_json(state_path, state)
            result = run_test_datasets(
                batch["config_path"], state_dir=batch["state_dir"], dry_run=False,
                pending_poll_seconds=pending_poll_seconds,
            )
            if result.get("status") != "completed":
                raise RuntimeError(f"独立测试批次未完成：{batch['config_path']}，状态={result.get('status')}")
            batch["status"] = "completed"
            batch["completed_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
            write_json(state_path, state)
        state["status"] = "completed"
    except BaseException as error:
        status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        message = f"{type(error).__name__}: {error}"
        state.update(status=status, error=message)
        if current is not None:
            current.update(status=status, error=message)
        raise
    finally:
        state["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        write_json(state_path, state)
    return state
