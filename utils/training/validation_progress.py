"""按真实样本汇总各 rank 的验证进度，允许验证 batch 数不等长。"""

import threading
import time


_validation_slots = None


def run_with_validation_progress(rank, worker, config, world_size, port, slots):
    """将单机共享验证计数交给子进程，沿用训练入口的调用方式。"""
    global _validation_slots
    _validation_slots = slots
    try:
        worker(rank, config, world_size, port)
    finally:
        _validation_slots = None


class ValidationProgress:
    """在不额外同步模型的情况下，按已完成 batch 数刷新全组验证进度。"""

    def __init__(self, logger, epoch, epochs, phase, total, rank, interval, started):
        """初始化本 rank 的验证计数和主 rank 的观察状态。"""
        self.logger = logger
        self.epoch, self.epochs, self.phase = epoch, epochs, phase
        self.total, self.rank, self.interval, self.started = total, rank, interval, started
        self.slots = _validation_slots
        self.batches, self.count, self.loss_sum = 0, 0, 0.0
        self.stop = threading.Event()
        self.monitor = None
        self.error = None

    def __enter__(self):
        """显示验证阶段起点，多进程时由主 rank 持续观察。"""
        if self.rank == 0:
            self._show(0, 0.0, force=True)
            if self.slots is not None:
                self.monitor = threading.Thread(target=self._observe, daemon=True)
                self.monitor.start()
        return self

    def __exit__(self, *exception):
        """正常完成或发生异常时关闭观察线程。"""
        self._stop()

    def report(self, count, loss_sum):
        """发布一个本地 batch 的实际样本数和损失和。"""
        self.batches += 1
        self.count += count
        self.loss_sum += loss_sum
        if self.slots is not None:
            offset = self.rank * 4
            with self.slots.get_lock():
                self.slots.get_obj()[offset:offset + 4] = (
                    self.epoch, self.batches, self.count, self.loss_sum,
                )
        elif self.rank == 0 and self.batches % self.interval == 0 and self.count < self.total:
            self._show(self.count, self.loss_sum)

    def finish(self, count, loss_sum):
        """使用现有验证归约的结果显示完整进度，包括不足间隔的尾批。"""
        if self.rank == 0:
            self._stop()
            if self.error is not None:
                raise self.error
            self._show(count, loss_sum, force=True)

    def _stop(self):
        """等待观察者退出，随后可安全刷新或关闭终端。"""
        self.stop.set()
        if self.monitor is not None:
            self.monitor.join()
            self.monitor = None

    def _observe(self):
        """读取当前 epoch 的各 rank 快照，并在跨过刷新门槛时渲染。"""
        displayed = 0
        try:
            while not self.stop.wait(0.05):
                with self.slots.get_lock():
                    values = self.slots.get_obj()[:]
                rows = [values[index:index + 4] for index in range(0, len(values), 4)
                        if values[index] == self.epoch]
                boundary = int(sum(row[1] for row in rows)) // self.interval
                if boundary > displayed:
                    displayed = boundary
                    count = int(sum(row[2] for row in rows))
                    if count < self.total:
                        self._show(count, sum(row[3] for row in rows))
        except Exception as error:
            self.error = error

    def _show(self, count, loss_sum, force=False):
        """用全组真实样本计数估算进度和累计平均 loss。"""
        elapsed = time.perf_counter() - self.started
        self.logger.progress(self.epoch, self.epochs, self.phase, count, self.total,
                             loss=loss_sum / count if count else None, elapsed_seconds=elapsed,
                             eta_seconds=elapsed * (self.total - count) / count if count else None,
                             force=force)
