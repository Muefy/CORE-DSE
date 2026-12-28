"""串行调度训练与评估，交互终端保留基础训练实时表格，独立保存可读日志和恢复状态。"""

import copy
import ast
import codecs
import errno
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from utils.training.atomic_io import replace_file, read_json
from utils.training.probe_training_config import probe_stage2_enabled

import psutil
import yaml
from omegaconf import OmegaConf

from utils.training.training_config import (
    apply_config_overrides, format_yaml_sections, resolve_experiment_paths, validate_resume_target_type,
)
from utils.training.automatic_evaluation import (
    MANAGED_ENV, load_completed_training, run_automatic_evaluation, validate_completed_resume,
    reconcile_completed_training,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STATE_DIR = "/data/ssd1/yifei.yang/EXP_Results/schedules/queue_training"
TRAINING_ENTRY_DIR = PROJECT_ROOT / "scripts" / "training"
BUILTIN_ENTRY_NAMES = {
    "train_2D.py", "train_3D.py", "train_3D_ssl.py", "train_2D_probe.py", "train_3D_probe.py",
    "train_enhancement.py", "train_separation.py", "train_doa_separation.py",
}


def _console_write(text):
    """及时输出终端文本，输出流关闭时继续保存日志和监管训练。"""
    try:
        sys.stdout.write(text)
        sys.stdout.flush()
    except (OSError, ValueError):
        pass


def _queue_message(text):
    """以统一前缀显示简洁的队列阶段及任务状态。"""
    _console_write(f"[队列] {text}\n")


def _relay_worker_log(stream, decoder, *, final=False):
    """按偏移增量转发 UTF-8 日志，结束时补齐尾部及跨块字符。"""
    content = stream.read() if final else stream.read(1024 * 1024)
    text = decoder.decode(content, final=final)
    if text:
        _console_write(text)


class _WorkerOutput:
    """交互终端使用伪终端转发动态表格，其他输出流沿用文本日志转发。"""

    def __init__(self, path):
        """为本次尝试准备终端通道和独立日志，终端尺寸跟随当前窗口。"""
        self.terminal = (os.name == "posix" and sys.stdout.isatty()
                         and os.environ.get("TERM") != "dumb")
        self.master, self.slave, self.reader = None, None, None
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.escape, self.carriage_return = "", False
        self.size, self.forwarded, self.eof = None, False, False
        self.log = Path(path).open("w", encoding="utf-8", newline="\n")
        try:
            if self.terminal:
                import pty

                self.master, self.slave = pty.openpty()
                os.set_blocking(self.master, False)
                self._resize()
            else:
                self.reader = Path(path).open("rb")
        except BaseException:
            for descriptor in (self.master, self.slave):
                if descriptor is not None:
                    os.close(descriptor)
            self.log.close()
            raise

    @property
    def destination(self):
        """返回传给训练子进程 stdout 和 stderr 的同一个落点。"""
        return self.slave if self.terminal else self.log

    def spawned(self):
        """子进程接管输出后关闭父侧 slave，允许主端正确收到结束信号。"""
        if self.slave is not None:
            os.close(self.slave)
            self.slave = None

    def _resize(self):
        """将当前交互窗口尺寸同步到伪终端，支持 tmux 调整大小。"""
        import fcntl
        import struct
        import termios

        try:
            size = os.get_terminal_size(sys.stdout.fileno())
        except (AttributeError, OSError, ValueError):
            size = os.terminal_size((80, 24))
        if size != self.size:
            fcntl.ioctl(self.master, termios.TIOCSWINSZ,
                        struct.pack("HHHH", size.lines, size.columns, 0, 0))
            self.size = size

    def _plain_text(self, text, *, final=False):
        """跨块过滤 ANSI 控制序列，并将终端回车整理成可读日志换行。"""
        result = []
        for character in text:
            if self.escape:
                if self.escape == "escape":
                    if character == "[":
                        self.escape = "csi"
                    elif character in "]P^_":
                        self.escape = "string"
                    elif not " " <= character <= "/":
                        self.escape = ""
                elif self.escape == "csi":
                    if "@" <= character <= "~":
                        self.escape = ""
                elif self.escape == "string":
                    if character == "\a":
                        self.escape = ""
                    elif character == "\x1b":
                        self.escape = "string_end"
                elif self.escape == "string_end":
                    self.escape = "" if character == "\\" else "string"
                continue
            if character == "\x1b":
                self.escape = "escape"
                continue
            if self.carriage_return:
                if character != "\n":
                    result.append("\n")
                self.carriage_return = False
            if character == "\r":
                self.carriage_return = True
            elif character in "\n\t" or character >= " ":
                result.append(character)
        if final and self.carriage_return:
            result.append("\n")
            self.carriage_return = False
        return "".join(result)

    def relay(self, *, final=False):
        """有界读取新增输出，终端保留控制序列，日志仅保留可读文本。"""
        if not self.terminal:
            _relay_worker_log(self.reader, self.decoder, final=final)
            return
        self._resize()
        remaining = 1024 * 1024
        while remaining and not self.eof:
            try:
                content = os.read(self.master, min(65536, remaining))
            except BlockingIOError:
                break
            except OSError as error:
                if error.errno != errno.EIO:
                    raise
                content = b""
            if not content:
                self.eof = True
                break
            remaining -= len(content)
            text = self.decoder.decode(content)
            if text:
                _console_write(text)
                self.forwarded = True
                self.log.write(self._plain_text(text))
        if final:
            text = self.decoder.decode(b"", final=True)
            if text:
                _console_write(text)
            self.log.write(self._plain_text(text, final=True))
        self.log.flush()

    def close(self):
        """补读末尾输出并释放所有句柄，恢复终端样式及光标。"""
        try:
            self.relay(final=True)
        finally:
            for descriptor in (self.master, self.slave):
                if descriptor is not None:
                    os.close(descriptor)
            if self.reader is not None:
                self.reader.close()
            self.log.close()
            if self.terminal:
                _console_write("\x1b[0m\x1b[?25h\n")


def _job_summary(job, label):
    """显示任务的实验标签、监督目标和总轮数，不改变原始配置。"""
    configuration = job["configuration"]
    dataset = configuration.get("train_dataset")
    target_type = configuration.get("target_type") if "target_type" in configuration else (
        dataset.get("target_type") if isinstance(dataset, dict) else None
    )
    if Path(job["entry"]).name == "train_3D_ssl.py":
        target_type = configuration.get("network_config", {}).get("head", "定位")
    return (f"{label} | 实验={configuration.get('network', '--')} | "
            f"目标={target_type or 'CSV目标'} | 总轮数={job['target_epochs']}")


def _timestamp():
    """返回带本地时区的调度事件时间。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _absolute(path):
    """相对项目根目录解析显式文件或输出目录。"""
    path = Path(path).expanduser()
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def _legacy_entry(entry):
    """为迁移后的内置训练入口返回其原项目根路径。"""
    if entry.parent == TRAINING_ENTRY_DIR and entry.name in BUILTIN_ENTRY_NAMES:
        return PROJECT_ROOT / entry.name
    return None


def _definition_hash(fingerprint):
    """按已有调度协议计算任务定义哈希。"""
    encoded = json.dumps(fingerprint, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _atomic_json(path, payload):
    """在同目录原子保存调度状态，避免中断留下半份 JSON。"""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        replace_file(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _read_json(path):
    """读取已完整发布的 JSON 文件。"""
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


@contextmanager
def _state_lock(state_dir):
    """持有跨平台非阻塞文件锁，防止同一调度目录同时被使用。"""
    path = Path(state_dir) / ".queue.lock"
    with path.open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"该调度目录已被其他进程锁定：{state_dir}") from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _map_gpu_ids(gpu_ids):
    """将父进程可见 GPU 的索引映射为子进程 CUDA_VISIBLE_DEVICES。"""
    if not isinstance(gpu_ids, list) or not gpu_ids:
        raise ValueError("gpu_ids 必须是非空 GPU 编号列表")
    if any(type(index) is not int or index < 0 for index in gpu_ids):
        raise ValueError("gpu_ids 只允许非负整数")
    if len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("同一 GPU 组不能重复指定设备")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return [str(index) for index in gpu_ids]
    parent_devices = [item.strip() for item in visible.split(",") if item.strip()]
    if not parent_devices or "-1" in parent_devices:
        raise ValueError("父进程没有可见 CUDA 设备，无法运行 GPU 队列")
    if max(gpu_ids) >= len(parent_devices):
        raise ValueError(f"gpu_ids 超出父进程可见设备范围：{parent_devices}")
    result = [parent_devices[index] for index in gpu_ids]
    if len(set(result)) != len(result):
        raise ValueError("父进程的可见设备映射导致 GPU 组重复")
    return result


def _gpu_configuration(configuration, count, resume_path=None):
    """以调度 GPU 组覆盖运行设备，并保持其他配置原样。"""
    result = copy.deepcopy(configuration)
    runtime = result.setdefault("runtime", {})
    if not isinstance(runtime, dict):
        raise ValueError("runtime 必须是映射")
    runtime["device"] = "cuda"
    runtime["gpu_ids"] = list(range(count))
    if resume_path is not None:
        runtime["resume_path"] = str(resume_path)
        runtime["init_checkpoint"] = None
    return result


def _prepare_jobs(options, gpu_count):
    """独立合并每项任务的原始 YAML，保留引用并计算稳定定义校验值。"""
    jobs = options.get("jobs")
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("jobs 必须是非空任务列表")
    prepared, names = [], set()
    for job in jobs:
        if not isinstance(job, dict) or set(job) - {"name", "entry", "config_path", "overrides", "replace_sections"}:
            raise ValueError("任务只允许 name、entry、config_path、overrides 和 replace_sections")
        if not {"name", "entry", "config_path"} <= set(job):
            raise ValueError("每项任务必须提供 name、entry 和 config_path")
        name = job["name"]
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError(f"任务 name 不能为空或重复：{name!r}")
        names.add(name)
        entry, config_path = _absolute(job["entry"]), _absolute(job["config_path"])
        if not entry.is_file() and entry.parent == PROJECT_ROOT and entry.name in BUILTIN_ENTRY_NAMES:
            entry = TRAINING_ENTRY_DIR / entry.name
        if not entry.is_file() or entry.suffix != ".py" or not entry.stem.isidentifier():
            raise ValueError(f"entry 必须是可导入的 Python 入口文件：{entry}")
        if not config_path.is_file():
            raise FileNotFoundError(f"任务配置不存在：{config_path}")
        raw = OmegaConf.load(config_path)
        if not OmegaConf.is_dict(raw):
            raise ValueError(f"配置必须是映射：{config_path}")
        if "includes" in raw:
            raise ValueError("调度只接受单文件完整 YAML，不支持 includes")
        overrides, replacements = job.get("overrides", {}), job.get("replace_sections", {})
        merged = apply_config_overrides(raw, overrides=overrides, replace_sections=replacements)
        definition = OmegaConf.to_container(merged, resolve=False)
        if not isinstance(definition, dict):
            raise ValueError("覆盖后的任务配置必须是映射")
        entry_tree = ast.parse(entry.read_text(encoding="utf-8-sig"))
        probe_loaders = {
            alias.asname or alias.name
            for node in entry_tree.body
            if isinstance(node, ast.ImportFrom) and node.module == "utils.training.probe_training_config"
            for alias in node.names if alias.name == "load_probe_training_config"
        }
        probe_entry = any(
            isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in probe_loaders
            for node in ast.walk(entry_tree)
        )
        effective = OmegaConf.create(_gpu_configuration(definition, gpu_count))
        paths = {"trainer": {"exp_path": OmegaConf.select(effective, "trainer.exp_path", default=None)}}
        if "exp_root" in definition:
            paths["exp_root"] = OmegaConf.select(effective, "exp_root")
        resolve_experiment_paths(paths, PROJECT_ROOT)
        kind = OmegaConf.select(effective, "workflow_kind", default=None)
        if "workflow_kind" in definition:
            if not isinstance(kind, str) or kind not in {"jnf_probe", "spatial_probe"}:
                raise ValueError(f"任务 {name} 的 workflow_kind 必须为 jnf_probe 或 spatial_probe")
            if entry.parent == TRAINING_ENTRY_DIR and entry.name in BUILTIN_ENTRY_NAMES and not probe_entry:
                raise ValueError(f"任务 {name} 的普通训练入口不能配置 Probe workflow_kind")
        elif probe_entry:
            raise ValueError(f"任务 {name} 的 Probe YAML 必须提供 workflow_kind")
        # 只展开资源预检使用的节点，task 等入口元数据稍后由实际入口注入。
        epochs = OmegaConf.select(effective, "trainer.epochs", default=None)
        batch = OmegaConf.select(effective, "trainer.global_batch_size", default=None)
        micro = OmegaConf.select(effective, "trainer.micro_batch_size", default=None)
        if type(epochs) is not int or epochs < 1:
            raise ValueError(f"任务 {name} 的 trainer.epochs 必须为正整数")
        if probe_stage2_enabled(effective):
            probe_epochs = OmegaConf.select(effective, "probe.epochs", default=None)
            if type(probe_epochs) is not int or probe_epochs < 1:
                raise ValueError(f"任务 {name} 的 probe.epochs 必须为正整数")
            epochs += probe_epochs
        if type(batch) is not int or type(micro) is not int or min(batch, micro) < 1 or batch % (gpu_count * micro):
            raise ValueError(f"任务 {name} 的 global_batch_size 必须能被 GPU 数 × micro_batch_size 整除")
        fingerprint_config = definition.copy()
        if fingerprint_config.get("target_type") is None:
            fingerprint_config.pop("target_type", None)
        fingerprint = {
            "entry": str(entry),
            "configuration": fingerprint_config, "overrides": overrides, "replace_sections": replacements,
        }
        legacy_entry = _legacy_entry(entry)
        legacy_hash = _definition_hash({**fingerprint, "entry": str(legacy_entry)}) if legacy_entry else None
        prepared.append({
            "name": name, "entry": str(entry), "config_path": str(config_path),
            "definition_hash": _definition_hash(fingerprint), "legacy_entry": str(legacy_entry) if legacy_entry else None,
            "legacy_definition_hash": legacy_hash, "entry_sha256": hashlib.sha256(entry.read_bytes()).hexdigest(),
            "configuration": _gpu_configuration(definition, gpu_count),
            "target_epochs": epochs,
        })
    return prepared


def _process_identity(process):
    """记录 PID 与创建时间，避免把复用 PID 当作原训练进程。"""
    return {"pid": process.pid, "create_time": process.create_time()}


def _same_process(identity):
    """仅在 PID、创建时间及存活状态均吻合时返回进程对象。"""
    try:
        process = psutil.Process(int(identity["pid"]))
        if abs(process.create_time() - float(identity["create_time"])) > 0.001:
            return None
        if not process.is_running() or process.status() == psutil.STATUS_ZOMBIE:
            return None
        return process
    except psutil.AccessDenied as error:
        raise RuntimeError(f"无法核验训练进程身份，拒绝将其视为已退出：{identity}") from error
    except (KeyError, TypeError, ValueError, psutil.NoSuchProcess, psutil.ZombieProcess):
        return None


def _collect_processes(identity, known):
    """持续记录当前训练根进程及其子孙进程的精确身份。"""
    root = _same_process(identity)
    if root is not None:
        try:
            descendants = root.children(recursive=True)
        except psutil.Error:
            descendants = []
        for process in [root, *descendants]:
            try:
                details = _process_identity(process)
                known[(details["pid"], details["create_time"])] = details
            except psutil.Error:
                continue
    return [details for details in known.values() if _same_process(details) is not None]


def _control_processes_only(identities):
    """识别仅剩的 multiprocessing 控制进程，避免父任务结束后继续占用队列。"""
    for identity in identities:
        process = _same_process(identity)
        if process is None:
            continue
        try:
            command = " ".join(process.cmdline())
        except psutil.Error:
            return False
        if not any(marker in command for marker in (
            "from multiprocessing.resource_tracker import main",
            "from multiprocessing.forkserver import main",
        )):
            return False
    return bool(identities)


def _terminate_processes(identities):
    """只终止本次尝试已确认身份的训练进程树，不触及其他进程。"""
    targets = {}
    for identity in identities:
        process = _same_process(identity)
        if process is not None:
            targets[(process.pid, process.create_time())] = process
            try:
                for child in process.children(recursive=True):
                    targets[(child.pid, child.create_time())] = child
            except psutil.Error:
                continue
    for process in targets.values():
        try:
            process.terminate()
        except psutil.Error:
            continue
    _, alive = psutil.wait_procs(list(targets.values()), timeout=3)
    for process in alive:
        try:
            if _same_process(_process_identity(process)) is not None:
                process.kill()
        except psutil.Error:
            continue
    _, remaining = psutil.wait_procs(alive, timeout=3)
    if remaining:
        raise RuntimeError(f"本次训练进程树尚未退出：{[process.pid for process in remaining]}")


def _event_directory(path):
    """读取训练进程报告的实验目录，忽略尚未完整发布的事件。"""
    try:
        event = _read_json(path)
        location = event.get("experiment_dir")
        return str(Path(location).expanduser().resolve()) if location else None
    except (OSError, ValueError, TypeError):
        return None


def _recover_event(record):
    """从最后一次尝试的外部事件补回尚未来得及写入状态的实验路径。"""
    for attempt in reversed(record.get("attempts", [])):
        directory = _event_directory(attempt["event_file"])
        if directory:
            record["experiment_dir"] = directory
            return directory
    return record.get("experiment_dir")


def _attempt_configuration(job, record, gpu_count):
    """有完整断点时使用原配置和冻结入口，否则重新运行原任务定义。"""
    experiment = _recover_event(record)
    explicit_resume = OmegaConf.select(
        OmegaConf.create(job["configuration"]), "runtime.resume_path", default=None
    )
    if experiment is None and explicit_resume:
        experiment = str(_absolute(explicit_resume))
    has_progress = False
    if experiment:
        checkpoint_root = Path(experiment) / "checkpoints"
        has_progress = (checkpoint_root / "progress.tar").is_file() or any((checkpoint_root / stage / "progress.tar").is_file() for stage in ("stage1", "stage2"))
    if experiment and has_progress:
        directory = Path(experiment).resolve()
        info = _read_json(directory / "codes" / "experiment_info.json")
        entry = (directory / "codes" / info["entry"]).resolve()
        if not entry.is_relative_to(directory / "codes") or not entry.is_file():
            raise ValueError(f"冻结入口不存在或越界：{entry}")
        configuration = yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8"))
        validate_resume_target_type(OmegaConf.create(job["configuration"]), configuration)
        configuration = _gpu_configuration(configuration, gpu_count, directory)
        target = int(configuration["trainer"]["epochs"])
        if configuration.get("workflow_kind"):
            from utils.training.probe_workflow import probe_total_epochs
            target = probe_total_epochs(configuration)
        return str(entry), configuration, target, "resume", str(directory)
    if explicit_resume:
        raise FileNotFoundError(f"显式续训实验没有完整断点：{explicit_resume}")
    return job["entry"], copy.deepcopy(job["configuration"]), job["target_epochs"], "new", None


def _check_previous_processes(state):
    """拒绝接管仍在运行的旧训练或评估，避免同一任务被重复启动。"""
    for name, record in state.get("jobs", {}).items():
        identities = list(record.get("processes", []))
        if record.get("pid") is not None:
            identities.append({"pid": record["pid"], "create_time": record.get("create_time")})
        evaluation = record.get("automatic_evaluation", {})
        identities.extend(evaluation.get("processes", []))
        if evaluation.get("pid") is not None:
            identities.append({"pid": evaluation["pid"], "create_time": evaluation.get("create_time")})
        living = [identity["pid"] for identity in identities if _same_process(identity) is not None]
        if living:
            raise RuntimeError(f"任务 {name} 的旧训练或评估进程仍存活，拒绝重复启动：{sorted(set(living))}")


def _recover_completed_job(job, record):
    """终轮已提交但状态未发布时直接确认完成，不再初始化训练组件。"""
    experiment = _recover_event(record)
    if experiment is None:
        explicit = OmegaConf.select(OmegaConf.create(job["configuration"]), "runtime.resume_path", default=None)
        experiment = str(_absolute(explicit)) if explicit else None
    if experiment is None:
        return False
    completed = load_completed_training(experiment, job["target_epochs"])
    if completed is None:
        return False
    validate_resume_target_type(OmegaConf.create(job["configuration"]), completed["config"])
    validate_completed_resume(completed, completed["config"], Path(experiment) / "codes")
    reconcile_completed_training(experiment)
    record.update(status="completed", phase="completed", experiment_dir=str(Path(experiment).resolve()),
                  execution_device=completed["execution_device"], recovered_completed_epoch=completed["epoch"],
                  pid=None, create_time=None, processes=[], last_error=None)
    return True


def _run_job_evaluation(job, record, state, state_path):
    """训练成功后独立评估；失败留在后处理状态，不改变训练成功或阻止后续任务。"""
    def changed(evaluation):
        """同步实验元信息中的自动评估状态到调度状态。"""
        record["automatic_evaluation"] = evaluation
        record["phase"] = "evaluation" if evaluation.get("status") == "running" else "completed"
        state["updated_at"] = _timestamp()
        _atomic_json(state_path, state)

    try:
        enabled = OmegaConf.select(OmegaConf.create(job["configuration"]), "runtime.auto_evaluate", default=False)
        result = run_automatic_evaluation(record["experiment_dir"], on_state=changed, enabled=enabled)
        if result.get("status") == "eval_failed":
            _queue_message(f"{job['name']} 自动推理评估失败，继续队列：{result.get('error')}")
        elif result.get("status") == "disabled":
            _queue_message(f"{job['name']} 未启用自动推理评估")
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        evaluation = record.setdefault("automatic_evaluation", {})
        evaluation.update(status="eval_failed", error=f"{type(error).__name__}: {error}")
        changed(evaluation)
        _queue_message(f"{job['name']} 自动推理评估失败：{error}")
    # 仅资源或指标失败可以继续；仍存活的进程必须阻止下一项占用同一 GPU 组。
    _check_previous_processes({"jobs": {job["name"]: record}})


def _initialize_state(path, jobs, gpu_ids):
    """校验已有任务定义并为新任务建立可恢复状态。"""
    state = _read_json(path) if path.is_file() else {"version": 2, "jobs": {}, "created_at": _timestamp()}
    if state.get("version") != 2 or not isinstance(state.get("jobs"), dict):
        raise ValueError(f"无法识别队列状态格式：{path}")
    _check_previous_processes(state)
    for job in jobs:
        old = state["jobs"].get(job["name"])
        if old is not None and old.get("definition_hash") != job["definition_hash"]:
            if (not job["legacy_entry"] or old.get("entry") != job["legacy_entry"]
                    or old.get("definition_hash") != job["legacy_definition_hash"]):
                raise ValueError(f"任务 {job['name']} 的定义已改变，请使用新的 name 或 state_dir")
        if old is not None and not _recover_event(old) and old["entry_sha256"] != job["entry_sha256"]:
            raise ValueError(f"未绑定实验的任务 {job['name']} 入口源码已改变，请使用新的name")
        if old is None:
            state["jobs"][job["name"]] = {
                "definition_hash": job["definition_hash"], "entry_sha256": job["entry_sha256"], "entry": job["entry"],
                "config_path": job["config_path"], "status": "pending", "pid": None,
                "create_time": None, "processes": [], "experiment_dir": None,
                "attempts": [], "last_error": None,
            }
    state["gpu_ids"] = gpu_ids
    state["updated_at"] = _timestamp()
    return state


def _run_attempt(job, state, state_path, state_dir, devices, poll_interval):
    """隔离执行并保留基础训练的终端能力，进程树退出后核验终轮及补读日志。"""
    record = state["jobs"][job["name"]]
    entry, configuration, target_epochs, mode, previous_experiment = _attempt_configuration(job, record, len(devices))
    job_folder = hashlib.sha256(job["name"].encode("utf-8")).hexdigest()[:16]
    attempt_number = len(record["attempts"]) + 1
    attempt_dir = state_dir / "attempts" / job_folder / f"{attempt_number:03d}"
    while attempt_dir.exists():
        attempt_number += 1
        attempt_dir = state_dir / "attempts" / job_folder / f"{attempt_number:03d}"
    attempt_dir.mkdir(parents=True, exist_ok=False)
    config_path, event_path = attempt_dir / "config.yaml", attempt_dir / "event.json"
    result_path, spec_path = attempt_dir / "result.json", attempt_dir / "spec.json"
    config_path.write_text(
        format_yaml_sections(yaml.safe_dump(configuration, allow_unicode=True, sort_keys=False)),
        encoding="utf-8",
    )
    spec = {
        "entry": entry, "config_path": str(config_path), "event_file": str(event_path),
        "result_file": str(result_path), "target_epochs": target_epochs,
        "experiment_dir": previous_experiment,
    }
    _atomic_json(spec_path, spec)
    attempt = {
        "number": attempt_number, "mode": mode, "started_at": _timestamp(),
        "event_file": str(event_path), "directory": str(attempt_dir), "status": "running",
    }
    record["attempts"].append(attempt)
    record.update(status="running", last_error=None, pid=None, create_time=None, processes=[])
    _atomic_json(state_path, state)
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
    environment["CORE_DSE_QUEUE_EVENT_FILE"] = str(event_path)
    environment[MANAGED_ENV] = "1"
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONUNBUFFERED"] = "1"
    entry_path = Path(entry)
    working_directory = PROJECT_ROOT if _legacy_entry(entry_path) else entry_path.parent
    process, known, output = None, {}, None
    announced_experiment = previous_experiment
    _queue_message(f"{'恢复训练' if mode == 'resume' else '新建训练'} | 日志：{attempt_dir / 'worker.log'}")
    if announced_experiment:
        _queue_message(f"实验目录：{announced_experiment}")
    try:
        output = _WorkerOutput(attempt_dir / "worker.log")
        try:
            process = subprocess.Popen(
                [sys.executable, "-u", "-B", str(Path(__file__).with_name("training_queue_worker.py")), str(spec_path)],
                cwd=working_directory, env=environment, stdout=output.destination, stderr=subprocess.STDOUT,
                close_fds=True, start_new_session=os.name != "nt",
            )
        finally:
            output.spawned()
        try:
            identity = _process_identity(psutil.Process(process.pid))
            record.update(identity)
            known[(identity["pid"], identity["create_time"])] = identity
        except psutil.NoSuchProcess:
            identity = {"pid": process.pid, "create_time": None}
        while True:
            record["processes"] = _collect_processes(identity, known)
            reported = _event_directory(event_path)
            if reported:
                record["experiment_dir"] = reported
                if reported != announced_experiment and (not output.terminal or not output.forwarded):
                    _queue_message(f"实验目录：{reported}")
                    announced_experiment = reported
            output.relay()
            state["updated_at"] = _timestamp()
            _atomic_json(state_path, state)
            return_code = process.poll()
            if return_code is not None and return_code != 0 and record["processes"]:
                _terminate_processes(record["processes"])
                record["processes"] = []
            if return_code is not None and _control_processes_only(record["processes"]):
                _terminate_processes(record["processes"])
                record["processes"] = []
            if return_code is not None and not record["processes"]:
                break
            time.sleep(poll_interval)
        result = _read_json(result_path) if result_path.is_file() else {}
        if return_code != 0 or not result.get("ok"):
            raise RuntimeError(result.get("error") or f"训练进程退出码={return_code}，请查看 {attempt_dir / 'worker.log'}")
        record["experiment_dir"] = result["experiment_dir"]
        record["status"] = attempt["status"] = "completed"
        record["phase"] = "completed"
        if result.get("execution_device") is not None:
            record["execution_device"] = result["execution_device"]
        attempt.update(epoch=result["epoch"], target_epochs=result["target_epochs"])
    except BaseException as error:
        identities = list(known.values())
        if process is not None and process.poll() is None and not identities:
            try:
                identities.append(_process_identity(psutil.Process(process.pid)))
            except psutil.Error:
                pass
        _terminate_processes(identities)
        record["experiment_dir"] = _event_directory(event_path) or record.get("experiment_dir")
        record["status"] = attempt["status"] = "cancelled" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed"
        record["last_error"] = f"{type(error).__name__}: {error}"
        if isinstance(error, (KeyboardInterrupt, SystemExit)):
            raise
    finally:
        try:
            if output is not None:
                output.close()
            if record.get("experiment_dir") and record["experiment_dir"] != announced_experiment:
                _queue_message(f"实验目录：{record['experiment_dir']}")
        finally:
            attempt["finished_at"] = _timestamp()
            remaining = [details for details in known.values() if _same_process(details) is not None]
            record["processes"] = remaining
            if not remaining:
                record.update(pid=None, create_time=None)
            state["updated_at"] = _timestamp()
            _atomic_json(state_path, state)
    return record["status"] == "completed"


def run_training_queue(args):
    """校验固定 GPU 组后串行调度任务，完成项跳过，失败或中断停止队列。"""
    if not isinstance(args, dict):
        raise TypeError("调度输入必须是 args 字典")
    unknown = set(args) - {"gpu_ids", "state_dir", "jobs", "dry_run", "poll_interval"}
    if unknown:
        raise ValueError(f"未知调度参数：{sorted(unknown)}")
    devices = _map_gpu_ids(args.get("gpu_ids"))
    prepared = _prepare_jobs(args, len(devices))
    state_dir = _absolute(args.get("state_dir", DEFAULT_STATE_DIR))
    dry_run = args.get("dry_run", True)
    if not isinstance(dry_run, bool):
        raise ValueError("dry_run 必须是布尔值")
    interval = float(args.get("poll_interval", 0.5))
    if not 0 < interval <= 60:
        raise ValueError("poll_interval 必须位于 (0,60]")
    state_path = state_dir / "state.json"
    if dry_run:
        state = _initialize_state(state_path, prepared, args["gpu_ids"])
        state["dry_run"] = True
        state["visible_devices"] = devices
        _queue_message(f"仅预览 | 任务数={len(prepared)} | GPU组={','.join(devices)}")
        for index, job in enumerate(prepared, 1):
            _queue_message(_job_summary(job, f"任务 {index}/{len(prepared)} · {job['name']}"))
            _queue_message(f"入口：{job['entry']} | 配置：{job['config_path']}")
        return state
    state_dir.mkdir(parents=True, exist_ok=True)
    with _state_lock(state_dir):
        state = _initialize_state(state_path, prepared, args["gpu_ids"])
        state["status"] = "running"
        _atomic_json(state_path, state)
        _queue_message(f"任务数={len(prepared)} | GPU组={','.join(devices)} | 状态目录：{state_dir}")
        old_term = None
        if threading.current_thread() is threading.main_thread():
            old_term = signal.getsignal(signal.SIGTERM)
            def interrupted(signum, frame):
                """将终止信号转换为可清理本次进程树的中断。"""
                raise KeyboardInterrupt("队列收到终止信号")
            signal.signal(signal.SIGTERM, interrupted)
        try:
            for index, job in enumerate(prepared, 1):
                record = state["jobs"][job["name"]]
                label = f"任务 {index}/{len(prepared)} · {job['name']}"
                _queue_message(_job_summary(job, label))
                if record["status"] != "completed":
                    try:
                        _recover_completed_job(job, record)
                    except Exception as error:
                        record.update(status="failed", last_error=f"{type(error).__name__}: {error}")
                        state["status"] = "failed"
                        _queue_message(f"{label} 恢复检查失败，停止队列：{record['last_error']}")
                        break
                if record["status"] == "completed":
                    _queue_message(f"{label} 训练已完成，跳过训练")
                    succeeded = True
                else:
                    record["phase"] = "training"
                    try:
                        succeeded = _run_attempt(job, state, state_path, state_dir, devices, interval)
                    except Exception as error:
                        record.update(status="failed", last_error=f"{type(error).__name__}: {error}")
                        succeeded = False
                    if succeeded:
                        _queue_message(f"{label} 训练完成")
                if not succeeded:
                    state["status"] = "failed"
                    _queue_message(f"{label} 训练失败，停止队列，后续任务未启动：{record['last_error']}")
                    break
                _atomic_json(state_path, state)
                try:
                    _run_job_evaluation(job, record, state, state_path)
                except Exception as error:
                    state.update(status="failed", last_error=f"后处理进程未结束，队列停止：{error}")
                    _queue_message(f"{label} 后处理未结束，停止队列：{error}")
                    break
                _queue_message(f"{label} 已结束")
            else:
                state["status"] = "completed"
                _queue_message(f"全部 {len(prepared)} 项任务已结束")
        except (KeyboardInterrupt, SystemExit):
            state["status"] = "cancelled"
            _queue_message("已中断队列，后续任务未启动")
            raise
        finally:
            if old_term is not None:
                signal.signal(signal.SIGTERM, old_term)
            state["updated_at"] = _timestamp()
            _atomic_json(state_path, state)
        return state
