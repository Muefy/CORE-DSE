"""完整记录训练启动日志，终端仅提示关键就绪状态和启动失败。"""

import json
import os
import time
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path


_DIRECTORY = "CORE_DSE_STARTUP_DIRECTORY"
_IDENTITY = "CORE_DSE_STARTUP_ID"
_STARTED = "CORE_DSE_STARTUP_STARTED"
_PHASE = "CORE_DSE_STARTUP_PHASE"
_PHASE_STARTED = "CORE_DSE_STARTUP_PHASE_STARTED"
_CONSOLE_STATUSES = {
    "数据索引准备完成": "数据准备完成",
    "DDP包装完成": "模型与并行设置就绪",
    "首批数据到达": "首批训练数据就绪",
}
_PHASE_LABELS = {"training": "训练", "stage1": "底座", "stage2": "Probe"}


@contextmanager
def _environment(values):
    """临时设置内部启动协议并在退出时恢复原有环境。"""
    previous = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextmanager
def startup_session(directory):
    """为一次启动建立可跨冻结子进程继承的标识和日志位置。"""
    directory = str(Path(directory).resolve())
    if os.environ.get(_DIRECTORY) == directory and os.environ.get(_IDENTITY):
        yield
        return
    values = {_DIRECTORY: directory, _IDENTITY: uuid.uuid4().hex,
              _STARTED: str(time.monotonic()), _PHASE: "startup",
              _PHASE_STARTED: str(time.monotonic())}
    with _environment(values):
        startup_event("启动开始")
        try:
            yield
        except BaseException as error:
            startup_event("启动或训练失败", error=f"{type(error).__name__}: {error}")
            raise


@contextmanager
def startup_phase(phase, rank=None):
    """建立当前训练阶段的计时基准，子进程继承同一开始时间。"""
    with _environment({_PHASE: phase, _PHASE_STARTED: str(time.monotonic())}):
        yield


@contextmanager
def startup_rank(rank):
    """标记实际训练进程，供公共数据读取器选择独立 rank 日志。"""
    with _environment({"CORE_DSE_STARTUP_RANK": str(rank)}):
        yield


def _print_startup_status(record):
    """仅显示主进程的关键完成状态，并保留任意进程的失败原因。"""
    name, rank = record["event"], record["rank"]
    failed = name.endswith("失败")
    if failed:
        message = name
        if record.get("error"):
            message += f"：{record['error']}"
    elif rank is None or rank == 0:
        message = _CONSOLE_STATUSES.get(name)
    else:
        return
    if message is None:
        return
    prefix = "[启动]"
    phase = _PHASE_LABELS.get(record["phase"])
    if phase is not None:
        prefix += f"[{phase}]"
    if failed and rank is not None:
        prefix += f"[rank{rank}]"
    print(f"{prefix} {message}", flush=True)


def startup_event(name, rank=None, **fields):
    """完整保存启动事件，终端仅输出关键完成状态或失败提示。"""
    directory = os.environ.get(_DIRECTORY)
    if not directory:
        return
    record = {"time": datetime.now().astimezone().isoformat(timespec="milliseconds"),
              "startup_id": os.environ[_IDENTITY], "phase": os.environ.get(_PHASE, "startup"),
              "rank": rank, "event": name, **fields}
    folder = Path(directory) / "logs"
    if rank is None:
        path = folder / "startup.log"
    else:
        path = folder / "startup" / f"rank_{rank}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, allow_nan=False, default=str)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
    _print_startup_status(record)


@contextmanager
def startup_span(name, rank=None, **fields):
    """记录一个初始化步骤的开始、结束耗时及失败原因。"""
    started = time.monotonic()
    startup_event(name + "开始", rank, **fields)
    try:
        yield
    except BaseException as error:
        startup_event(name + "失败", rank, elapsed_seconds=time.monotonic() - started,
                      error=f"{type(error).__name__}: {error}", **fields)
        raise
    else:
        startup_event(name + "完成", rank, elapsed_seconds=time.monotonic() - started, **fields)


def first_batch_event(wait_seconds, rank):
    """记录当前阶段首批数据的等待时间及从阶段和任务启动起的耗时。"""
    if not os.environ.get(_DIRECTORY):
        return
    now = time.monotonic()
    startup_event("首批数据到达", rank, loader_wait_seconds=wait_seconds,
                  stage_elapsed_seconds=now - float(os.environ[_PHASE_STARTED]),
                  startup_elapsed_seconds=now - float(os.environ[_STARTED]))
