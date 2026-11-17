"""识别并清理本地子进程树，供推理和评估共用。"""

import psutil


def process_identity(process):
    """同时记录 PID 与创建时间，防止误操作系统复用的 PID。"""
    return {"pid": process.pid, "create_time": process.create_time()}


def live_process(identity):
    """只有身份和存活状态仍吻合时才返回原进程。"""
    try:
        process = psutil.Process(identity["pid"])
        if abs(process.create_time() - identity["create_time"]) < 0.001 and process.is_running() and process.status() != psutil.STATUS_ZOMBIE:
            return process
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return None
    return None


def collect_processes(identity, known):
    """持续记住本次启动的全部子孙身份，退出后仍能清理被托管的子进程。"""
    process = live_process(identity)
    if process is not None:
        try:
            children = process.children(recursive=True)
        except psutil.NoSuchProcess:
            children = []
        for child in [process, *children]:
            try:
                details = process_identity(child)
                known[(details["pid"], details["create_time"])] = details
            except psutil.NoSuchProcess:
                pass
    return [item for item in known.values() if live_process(item) is not None]


def terminate_processes(identities):
    """终止本次确认身份的进程及其子孙，确认全部退出后才返回。"""
    targets = {}
    for identity in identities:
        process = live_process(identity)
        if process is None:
            continue
        try:
            children = process.children(recursive=True)
        except psutil.NoSuchProcess:
            children = []
        for child in [*children, process]:
            try:
                targets[(child.pid, child.create_time())] = child
            except psutil.NoSuchProcess:
                pass
    for process in targets.values():
        try:
            process.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(list(targets.values()), timeout=3)
    for process in alive:
        try:
            process.kill()
        except psutil.NoSuchProcess:
            pass
    _, remaining = psutil.wait_procs(alive, timeout=3)
    if remaining:
        raise RuntimeError(f"推理子进程未能退出：{[item.pid for item in remaining]}")
