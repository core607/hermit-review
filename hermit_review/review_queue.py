"""进程内的评审队列：固定数量的 worker、按 key 去重、同一个 PR 只评最新的提交。

同一个 PR 推了新提交时：还在排队的旧任务直接跳过；正在跑的旧任务立即取消
（handler 会收到 asyncio.CancelledError，应在 finally 里清理临时目录、结束子进程），
然后开始评审最新的提交。

只适合单进程、单副本部署；服务重启会丢掉排队中的任务。多副本时需要换成 Redis 之类的共享队列。
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from .logs import new_review_id, review_context

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Job:
    pr_key: str        # 标识一个 PR，例如 "owner/repo#12"
    head_sha: str      # 这次要评审的提交
    payload: object    # 交给 handler 的任意数据
    # 评审 ID，所有日志都带着它；webhook 可以把它返回给调用方，之后按它筛日志
    review_id: str = field(default_factory=new_review_id)


Handler = Callable[[Job], Awaitable[None]]


class ReviewQueue:
    def __init__(self, handler: Handler, workers: int = 1):
        self._handler = handler
        self._queue: asyncio.Queue[Job] = asyncio.Queue()
        self._pending: set[tuple[str, str]] = set()
        self._latest: dict[str, str] = {}
        self._running: dict[str, tuple[str, asyncio.Task]] = {}   # pr_key -> (head_sha, 任务)
        self._workers = workers
        self._tasks: list[asyncio.Task] = []

    def submit(self, job: Job) -> bool:
        """加入队列；同一个 PR 的同一个提交已经在排队或正在跑时返回 False。

        如果这个 PR 正在评审一个更旧的提交，会立刻取消它。
        """
        with review_context(job.review_id, job.pr_key, job.head_sha):
            key = (job.pr_key, job.head_sha)
            self._latest[job.pr_key] = job.head_sha
            running = self._running.get(job.pr_key)
            if running and running[0] != job.head_sha and not running[1].done():
                log.info("有新提交，取消正在进行的 %s@%s", job.pr_key, running[0][:12])
                running[1].cancel()
            if key in self._pending:
                log.info("重复的请求，忽略（同一个提交已在排队或评审中）")
                return False
            self._pending.add(key)
            self._queue.put_nowait(job)
            log.info("已入队，当前排队 %d 个", self._queue.qsize())
            return True

    def is_latest(self, job: Job) -> bool:
        """handler 在发评论前可以再查一次，防止极端情况下发出过时的结果。"""
        return self._latest.get(job.pr_key) == job.head_sha

    async def _run_one(self, job: Job) -> None:
        # 同一个 PR 的旧任务刚被取消、可能还在清理，等它收尾完再开始
        previous = self._running.get(job.pr_key)
        if previous and not previous[1].done():
            await asyncio.gather(previous[1], return_exceptions=True)
        if not self.is_latest(job):
            log.info("跳过：这个 PR 已经有更新的提交")
            return
        log.info("开始处理")
        task = asyncio.create_task(self._handler(job))   # 会继承当前的评审 ID
        self._running[job.pr_key] = (job.head_sha, task)
        try:
            await task
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling():   # 是 worker 自己被停掉，继续往外抛
                task.cancel()
                raise
            log.info("已取消")
        finally:
            if self._running.get(job.pr_key, (None, None))[1] is task:
                del self._running[job.pr_key]

    async def _work(self) -> None:
        while True:
            job = await self._queue.get()
            with review_context(job.review_id, job.pr_key, job.head_sha):
                try:
                    await self._run_one(job)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    log.exception("评审失败")
                finally:
                    self._pending.discard((job.pr_key, job.head_sha))
                    self._forget_if_idle(job.pr_key)
                    self._queue.task_done()

    def _forget_if_idle(self, pr_key: str) -> None:
        # 这个 PR 没有排队和进行中的任务了，就不用再记它的最新提交，免得字典越长越大
        if pr_key in self._running or any(k == pr_key for k, _ in self._pending):
            return
        self._latest.pop(pr_key, None)

    def start(self) -> None:
        if not self._tasks:
            self._tasks = [asyncio.create_task(self._work()) for _ in range(self._workers)]

    async def stop(self) -> None:
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []

    async def join(self) -> None:
        await self._queue.join()
