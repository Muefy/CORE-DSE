"""汇总推理和指标评估的进度，并在冻结子进程与启动器之间传递临时显示数据。"""

import json
import time
from pathlib import Path

from utils.runtime.progress_display import ProgressDisplay, phase_fields


PROGRESS_INTERVAL = 5


def dataset_display_name(dataset):
    """从已解析的索引路径取数据集目录名，跳过常用划分子目录。"""
    directory = Path(dataset["csv_path"]).parent
    if directory.name.lower() in {"train", "valid", "validation", "val", "test"} and directory.parent.name:
        directory = directory.parent
    return directory.name or dataset["name"]


def render_progress(display, frame):
    """按数据集绘制进度，结果写入期间保留标题并显示状态。"""
    inference = frame["phase"] == "infer"
    label = "样本进度" if inference else "评估进度"
    title = "正在推理" if inference else "正在评估"
    fields = phase_fields(
        frame["completed"], frame["total"], frame["elapsed"], progress_label=label, bar=True,
    )
    if frame["saving"]:
        fields["状态"] = "发布预测" if inference else "保存评估结果"
        fields["本环节剩余(s)"] = "估算中"
        fields["预计完成时间"] = "估算中"
    display.show(f"{title}：{frame['dataset']}", fields, force=frame["force"])


def consume_progress(path, offset, display):
    """读取新增完整记录，保留阶段边界并合并同次轮询中的中间帧。"""
    pending = None
    try:
        with Path(path).open("rb") as stream:
            stream.seek(offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                offset += len(line)
                try:
                    frame = json.loads(line)
                except ValueError:
                    continue
                if frame["force"]:
                    render_progress(display, frame)
                    pending = None
                else:
                    pending = frame
    except OSError:
        return offset
    if pending is not None:
        render_progress(display, pending)
    return offset


class InferenceProgress:
    """累计实际完成数，达到固定步数或阶段边界时上报。"""

    def __init__(self, path=None):
        """冻结子进程写临时通道，直接运行的入口负责自身显示。"""
        self.path = Path(path) if path is not None else None
        self.display = ProgressDisplay() if self.path is None else None

    def start(self, phase, dataset, total):
        """切换数据集或环节并在第一条样本完成前显示总量。"""
        self.phase, self.dataset = phase, dataset_display_name(dataset)
        self.total, self.completed = total, 0
        self.started = time.perf_counter()
        self._publish(force=True)

    def update(self, completed):
        """按累计的实际完成数刷新，完整显示不足五步的尾批。"""
        previous = self.completed
        self.completed = completed
        if completed > previous and (completed == self.total
                                     or completed // PROGRESS_INTERVAL > previous // PROGRESS_INTERVAL):
            self._publish(force=completed == self.total)

    def evaluated_sample(self):
        """记录一个已完成的测试集、输出分支和 mixture 组合。"""
        self.update(self.completed + 1)
        if self.completed == self.total:
            self.saving()

    def saving(self, dataset=None, total=None):
        """样本计算完成后标记当前数据集的发布环节。"""
        if dataset is not None:
            self.dataset = dataset_display_name(dataset)
            self.total = self.completed = total
        self.started = time.perf_counter()
        self._publish(force=True, saving=True)

    def _publish(self, *, force, saving=False):
        """追加小型进度记录，独立于持久化的阶段和结果事件。"""
        frame = {"phase": self.phase, "dataset": self.dataset,
                 "completed": self.completed, "total": self.total,
                 "elapsed": time.perf_counter() - self.started, "saving": saving, "force": force}
        if self.display is not None:
            render_progress(self.display, frame)
        else:
            data = (json.dumps(frame, separators=(",", ":")) + "\n").encode("ascii")
            try:
                with self.path.open("ab", buffering=0) as stream:
                    stream.write(data)
            except OSError:
                # 临时显示通道故障时仍通过原有阶段事件报告运行状态。
                pass

    def close(self):
        """关闭直接运行入口的实时区域。"""
        if self.display is not None:
            self.display.close()
