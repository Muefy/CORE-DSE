"""预检或执行实验改名、历史报告迁移和临时清理，运行中的依赖会延后处理。"""

import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from utils.evaluation.report_migration import discover_report_roots, migrate_reports
from utils.inference.inference_output import write_json
from utils.runtime.results_maintenance import (
    cleanup_temporary_results, path_dependencies, rename_experiments, runtime_dependencies,
)


args = {
    "results_root": "/data/ssd1/yifei.yang/EXP_Results",  # 需要维护的实验根目录，临时清理排除 LibriSpeech。
    "dataset_roots": ["/data/ssd1/yifei.yang/Datasets/SimMC"],  # 需要整理 mixture 报告的数据集根目录。
    "policy_path": CODE_ROOT / "configs/inference/cfg_infer.yaml",  # 本次报告保留指标的 YAML 来源。
    "dry_run": True,  # True 仅生成候选及预检，False 执行已明确的维护动作。
    "rename": True,  # 按固定五项映射改名旧实验。
    "migrate": True,  # 只整理已计算的指标，不启动音频或评分模型。
    "cleanup": True,  # 清理未被使用的一次性脚本与明确的试跑结果。
    "wait_for_running": False,  # True 等待已有报告写入任务结束后补做延后迁移。
    "poll_seconds": 30.0,  # 延后报告的检查间隔。
    "audit_dir": None,  # None 在 schedules/maintenance 创建必要的维护记录。
}


def _declared_dataset_reports(dataset_roots, dependencies):
    """捕获当前合成批次已声明的测试集，只等这些目录发布，不等待训练队列未来实验。"""
    result = set()
    for root in (Path(item).expanduser().resolve() for item in dataset_roots):
        for item in dependencies:
            path = Path(item["path"])
            if item["kind"] != "declared_input" or not path.is_relative_to(root):
                continue
            relative = path.relative_to(root)
            if (not relative.parts or relative.parts[0].startswith(".")
                    or len(relative.parts) > 1 and relative.parts[1] in {"train", "valid", "validation"}):
                continue
            result.add(root / relative.parts[0] / "test")
    return result


def main(results_root, dataset_roots, policy_path, dry_run=True, rename=True, migrate=True,
         cleanup=True, wait_for_running=False, poll_seconds=30.0, audit_dir=None):
    """先迁移路径及报告，再清理临时产物，保存每一步的独立结果。"""
    if any(type(value) is not bool for value in (dry_run, rename, migrate, cleanup, wait_for_running)):
        raise ValueError("维护开关必须为布尔值")
    if isinstance(poll_seconds, bool) or not math.isfinite(float(poll_seconds)) or float(poll_seconds) <= 0:
        raise ValueError("poll_seconds 必须为有限正数")
    root = Path(results_root).expanduser().resolve()
    directory = (Path(audit_dir).expanduser().resolve() if audit_dir is not None else
                 root / "schedules/maintenance" / datetime.now().strftime("%Y%m%d_%H%M%S"))
    metrics = yaml.safe_load(Path(policy_path).read_text(encoding="utf-8"))["metrics"]
    report = {"status": "dry_run" if dry_run else "running", "metrics": metrics, "migrations": [],
              "deferred": [], "deferred_renames": [], "errors": [],
              "started_at": datetime.now().astimezone().isoformat(timespec="seconds")}
    if not dry_run:
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / "policy.json", metrics)

    def publish():
        """同步维护状态，保留必要审计信息而不保存一次性脚本。"""
        if not dry_run:
            report["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
            write_json(directory / "state.json", report)

    try:
        dependencies = runtime_dependencies()
        if rename:
            report["renames"] = rename_experiments(root, dry_run=dry_run, dependencies=dependencies,
                                                    audit_dir=None if dry_run else directory)
            report["deferred_renames"] = [item for item in report["renames"]["skipped"]
                                          if item["reason"] == "active"]
            publish()
        if migrate:
            roots = [*dataset_roots, root]
            pending = set(discover_report_roots(roots))
            expected_datasets = _declared_dataset_reports(dataset_roots, dependencies)
            pending.update(expected_datasets)
            for dataset_root in dataset_roots:
                for dataset in Path(dataset_root).iterdir():
                    if dataset.name != ".cache" and (dataset / "test/metrics/run.json").is_file():
                        pending.add(dataset / "test")
            pending = sorted(pending)
            while pending:
                deferred = []
                dependencies = runtime_dependencies()
                for path in pending:
                    users = path_dependencies(path, dependencies)
                    if users:
                        deferred.append({"directory": str(path), "reason": "active_dependencies", "dependencies": users})
                        continue
                    if path in expected_datasets and not (path / "metrics/run.json").is_file():
                        report["migrations"].append({"directory": str(path), "status": "not_evaluated",
                                                     "reason": "declared_dataset_did_not_publish_reports"})
                        continue
                    try:
                        outcome = migrate_reports(path, metrics, dry_run=dry_run)
                        if outcome["status"] == "deferred":
                            deferred.append(outcome)
                        else:
                            report["migrations"].append(outcome)
                            print(f"[报告维护] {outcome['status']} {path}", flush=True)
                    except Exception as error:
                        report["errors"].append({"directory": str(path), "error": f"{type(error).__name__}: {error}"})
                report["deferred"] = deferred
                publish()
                if dry_run or not wait_for_running or not deferred:
                    break
                time.sleep(float(poll_seconds))
                pending = [Path(item["directory"]) for item in deferred]
        if cleanup:
            report["cleanup"] = cleanup_temporary_results(root, dry_run=dry_run)
        report["status"] = ("failed" if report["errors"] else "deferred"
                            if report["deferred"] or report["deferred_renames"] else
                            "dry_run" if dry_run else "completed")
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        publish()
    return report


if __name__ == "__main__":
    result = main(**args)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
