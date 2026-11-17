"""显示训练、推理评估和分析共用的终端进度与计时信息。"""

import time
from datetime import datetime, timedelta


WALL_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
TEXT_INTERVAL_SECONDS = 5.0


def duration_hms(seconds):
    """将已用或剩余秒数转换为时、分、秒。"""
    hours, remainder = divmod(max(0, int(seconds)), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def duration_mmss(seconds):
    """将秒数转换为累计分钟和秒。"""
    minutes, seconds = divmod(max(0, int(seconds)), 60)
    return f"{minutes:02d}:{seconds:02d}"


def completion_time(now, remaining):
    """从同一墙钟读数计算预计完成时刻。"""
    if remaining is None:
        return "估算中"
    return (now + timedelta(seconds=remaining)).strftime(WALL_TIME_FORMAT)


def phase_fields(completed, total, elapsed, *, progress_label="轮内进度", bar=False,
                 now=None, eta_seconds=None, epoch_time=False):
    """按当前环节的完成数生成进度及时间字段。"""
    now = datetime.now() if now is None else now
    remaining = eta_seconds
    if remaining is None and completed:
        remaining = elapsed * max(0, total - completed) / completed
    progress = f"{completed}/{total}"
    if bar:
        width = 20
        filled = min(width, width * completed // total) if total else 0
        progress = f'{"█" * filled}{"░" * (width - filled)}  {progress}'
    fields = {
        progress_label: progress,
        "当前时间": now.strftime(WALL_TIME_FORMAT),
    }
    if epoch_time:
        fields["本轮耗时(分:秒)"] = duration_mmss(elapsed)
        fields["本轮剩余(分:秒)"] = duration_mmss(remaining) if remaining is not None else "估算中"
    else:
        fields["本环节耗时(s)"] = f"{elapsed:.1f}"
        fields["本环节剩余(s)"] = f"{remaining:.1f}" if remaining is not None else "估算中"
    if bar:
        fields["预计完成时间"] = completion_time(now, remaining)
    return fields


def _display_value(value):
    """用紧凑数字或占位符显示已上报的字段。"""
    if isinstance(value, float):
        return f"{value:.6g}"
    return "--" if value is None else str(value)


class ProgressDisplay:
    """交互终端维护一个表格，其他输出流使用周期文本。"""

    def __init__(self):
        """检测当前终端能力，等第一帧才启动动态表格。"""
        self.console = None
        self.live = None
        self.last_title = None
        self.last_print = None
        try:
            from rich.console import Console

            self.console = Console(stderr=True)
        except ImportError:
            pass

    def message(self, text):
        """在同一个输出流显示普通消息。"""
        if self.console is None:
            print(text, flush=True)
        else:
            self.console.print(str(text), markup=False, highlight=False)

    def show(self, title, fields, *, force=False):
        """更新交互进度，或在阶段边界及固定时间间隔写一行。"""
        if self.console is not None and self.console.is_terminal and not self.console.is_dumb_terminal:
            from rich.live import Live
            from rich.table import Table
            from rich.text import Text

            table = Table(title=Text(title), expand=True)
            table.add_column("项目")
            table.add_column("数值")
            for name, value in fields.items():
                table.add_row(Text(name), Text(_display_value(value)))
            if self.live is None:
                self.live = Live(table, console=self.console, auto_refresh=False, transient=True)
                self.live.start(refresh=True)
            else:
                self.live.update(table, refresh=True)
            return

        now = time.monotonic()
        if (force or title != self.last_title or self.last_print is None
                or now - self.last_print >= TEXT_INTERVAL_SECONDS):
            detail = " | ".join(f"{name}={_display_value(value)}" for name, value in fields.items())
            self.message(f"{title} | {detail}")
            self.last_title, self.last_print = title, now

    def close(self):
        """释放动态区域，使下一阶段可以重新绘制。"""
        if self.live is not None:
            self.live.stop()
            self.live = None
        self.last_title = None
        self.last_print = None
