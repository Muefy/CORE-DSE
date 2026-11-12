"""记录任务准备、各训练进程初始化及首批数据等待的独立启动日志。"""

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


def startup_event(name, rank=None, **fields):
    """向协调或独立 rank 日志追加一条带身份的启动事件。"""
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
    if rank is None or rank == 0:
        details = " ".join(f"{key}={value:.3f}" if isinstance(value, float) else f"{key}={value}"
                           for key, value in fields.items())
        print(f"[启动][{record['phase']}][{'协调' if rank is None else 'rank' + str(rank)}] {name} {details}", flush=True)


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
