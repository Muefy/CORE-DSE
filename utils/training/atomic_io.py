"""对共享状态文件进行短限时重试，处理 Windows 读句柄与原子替换竞争。"""

import json
import os
import time
from pathlib import Path


def replace_file(temporary, destination, timeout_seconds=5):
    """保持旧文件完整，在短暂权限竞争消失后原子发布新文件。"""
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            os.replace(temporary, destination)
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.01)


def read_json(path, timeout_seconds=5):
    """在原子发布期间短暂重试读取，其他格式或路径错误立即传播。"""
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.01)
