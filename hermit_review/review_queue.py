"""单进程队列：每个 PR 至多占一个排队位置，替换评审须等旧 handler 清理完毕。"""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Literal

from .logs import new_review_id, review_context

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Job:
    pr_key: str
    head_sha: str
    payload: object
    review_id: str = field(default_factory=new_review_id)
    # 平台提供的单调事件序号（不是本机接收顺序）；用于区分强推回滚和旧事件重投。
    sequence: int | None = None


Handler = Callable[[Job], Awaitable[None]]
FailureCallback = Callable[[Job, Exception], Awaitable[None] | None]
JobStatus = Literal["queued", "running", "cancelling", "completed", "failed", "superseded", "cancelled"]


@dataclass
class _Running:
    job: Job
    task: asyncio.Task
    cancelled: bool = False

    def cancel(self) -> None:
        if not self.cancelled and not self.task.done():
            self.cancelled = True
            self.task.cancel()


class ReviewQueue:
    def __init__(self, handler: Handler, workers: int = 1, *, capacity: int = 256,
                 history_size: int = 4096, on_failure: FailureCallback | None = None):
        if min(workers, capacity, history_size) < 1:
            raise ValueError("workers、capacity、history_size 必须为正")
        self._handler = handler
        self._on_failure = on_failure
        self._workers = workers
        self._capacity = capacity
        self._history_size = history_size
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._pending: dict[str, Job] = {}
        self._running: dict[str, _Running] = {}
        self._seen: OrderedDict[tuple[str, str], None] = OrderedDict()
        self._sequences: OrderedDict[str, tuple[int, str, bool]] = OrderedDict()
        self._active_sequences: dict[str, tuple[int, str, bool]] = {}
        self._active_status: dict[str, JobStatus] = {}
        self._terminal_status: OrderedDict[str, JobStatus] = OrderedDict()
        self._tasks: list[asyncio.Task] = []
        self._closed = False

    def _remember(self, history, key, value) -> None:
        history[key] = value
        history.move_to_end(key)
        if len(history) > self._history_size:
            history.popitem(last=False)

    def submit(self, job: Job) -> bool:
        """重复或过时返回 False；满载抛 QueueFull；stop 后拒绝接单。

        去重只记在本进程内存里：成功评审过的提交不会再评；handler 抛异常（失败）的提交可以重新提交。
        """
        accepted = self._submit(job)
        if not accepted:
            with review_context(job.review_id, job.pr_key, job.head_sha):
                log.info("重复或过时的请求，已跳过")
        return accepted

    def _submit(self, job: Job) -> bool:
        if self._closed:
            raise RuntimeError("队列已关闭")
        pr = job.pr_key
        key = (pr, job.head_sha)
        pending = self._pending.get(pr)
        running = self._running.get(pr)
        current = pending or (running.job if running else None)
        previous = self._active_sequences.get(pr) or self._sequences.get(pr)
        if job.sequence is not None:
            if previous:
                last_sequence, last_sha, failed = previous
                retry = failed and job.sequence == last_sequence and job.head_sha == last_sha
                if job.sequence <= last_sequence and not retry:
                    return False
            elif current and current.sequence is not None and job.sequence <= current.sequence:
                return False
        elif (key in self._seen or (pending and pending.head_sha == job.head_sha)
              or (running and running.job.head_sha == job.head_sha)):
            return False

        if job.sequence is not None:
            sequence = (job.sequence, job.head_sha, False)
            if current is None and previous and not previous[2] and job.head_sha == previous[1]:
                self._remember(self._sequences, pr, sequence)
                return False
            if current and current.head_sha == job.head_sha:
                self._active_sequences[pr] = sequence
                return False
        if current is None and len(self._running) + self._queue.qsize() >= self._capacity:
            raise asyncio.QueueFull
        if job.review_id in self._active_status:
            raise ValueError("review_id 仍在使用")
        if job.sequence is not None:
            self._active_sequences[pr] = (job.sequence, job.head_sha, False)
        self._remember(self._seen, key, None)
        if pending:
            self._finish(pending, "superseded")
        self._pending[pr] = job
        self._active_status[job.review_id] = "queued"
        if running:
            running.cancel()
            if running.cancelled:
                self._active_status[running.job.review_id] = "cancelling"
        elif not pending:
            self._queue.put_nowait(pr)
        with review_context(job.review_id, pr, job.head_sha):
            log.info("已入队，当前等待 %d 个 PR", len(self._pending))
        return True

    def status(self, review_id: str) -> JobStatus | None:
        """查询活跃任务及最近结束的任务；未接收或已淘汰的 ID 返回 None。"""
        return self._active_status.get(review_id) or self._terminal_status.get(review_id)

    @property
    def closed(self) -> bool:
        return self._closed

    def position(self, review_id: str) -> tuple[int, int] | None:
        """排队中的评审前面有几个：(正在评审的数量, 排在它前面等待的数量)。不在排队就返回 None。"""
        for index, job in enumerate(self._pending.values()):
            if job.review_id == review_id:
                return len(self._running), index
        return None

    def _finish(self, job: Job, status: JobStatus) -> None:
        self._active_status.pop(job.review_id, None)
        self._remember(self._terminal_status, job.review_id, status)

    async def _handle(self, job: Job) -> None:
        try:
            await self._handler(job)
        except Exception as error:
            if self._on_failure is not None:
                try:
                    callback = self._on_failure(job, error)
                    if inspect.isawaitable(callback):
                        await callback
                except Exception:
                    log.exception("评审失败回调出错")
            raise

    def is_latest(self, job: Job) -> bool:
        pending = self._pending.get(job.pr_key)
        running = self._running.get(job.pr_key)
        latest = pending or (running.job if running else None)
        return not self._closed and latest is not None and latest.review_id == job.review_id

    async def _work(self) -> None:
        while True:
            pr = await self._queue.get()
            try:
                if pr is None:
                    return
                job = self._pending.pop(pr)
                with review_context(job.review_id, pr, job.head_sha):
                    running = _Running(job, asyncio.create_task(self._handle(job)))
                    self._running[pr] = running
                    self._active_status[job.review_id] = "running"
                    status: JobStatus = "completed"
                    try:
                        await running.task
                    except asyncio.CancelledError:
                        status = "cancelled"
                        log.info("已取消")
                    except Exception:
                        status = "failed"
                        log.exception("评审失败")
                    finally:
                        if status in ("failed", "cancelled") and self.is_latest(job):
                            self._seen.pop((pr, job.head_sha), None)
                            previous = self._active_sequences.get(pr) or self._sequences.get(pr)
                            if previous and previous[1] == job.head_sha:
                                self._active_sequences[pr] = (previous[0], previous[1], True)
                        if running.cancelled:
                            status = "cancelled" if self._closed else "superseded"
                        self._finish(job, status)
                        del self._running[pr]
                        if pr in self._pending:
                            self._queue.put_nowait(pr)
                        else:
                            previous = self._active_sequences.pop(pr, None)
                            if previous:
                                self._remember(self._sequences, pr, previous)
            finally:
                self._queue.task_done()

    def start(self) -> None:
        if self._closed:
            raise RuntimeError("队列已关闭")
        if not self._tasks:
            self._tasks = [asyncio.create_task(self._work()) for _ in range(self._workers)]

    async def stop(self) -> None:
        if not self._closed:
            self._closed = True
            for pending in self._pending.values():
                self._finish(pending, "cancelled")
            self._pending.clear()
            self._active_sequences.clear()
            while not self._queue.empty():
                self._queue.get_nowait()
                self._queue.task_done()
            for running in self._running.values():
                running.cancel()
                if running.cancelled:
                    self._active_status[running.job.review_id] = "cancelling"
            for _ in self._tasks:
                self._queue.put_nowait(None)
        # Cancelling one caller waiting on stop must not cancel cleanup again.
        await asyncio.shield(asyncio.gather(*self._tasks))

    async def join(self) -> None:
        await self._queue.join()
