"""用事件控制评审的开始和结束，不靠等待固定时长猜测 worker 的进度。"""
import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, call

import pytest

from app.review_agent.review_queue import Job, ReviewQueue


@asynccontextmanager
async def running_queue(handler, **options):
    queue = ReviewQueue(handler, **options)
    queue.start()
    try:
        yield queue
    finally:
        await queue.stop()


@asynccontextmanager
async def busy_queue(**options):
    """让唯一的 worker 一直评审第一个 PR，退出时由 stop 取消。"""
    started = asyncio.Event()
    first = Job("demo#1", "a", None)

    async def handler(job):
        started.set()
        await asyncio.Event().wait()

    async with running_queue(handler, **options) as queue:
        queue.submit(first)
        await asyncio.wait_for(started.wait(), timeout=2)
        yield queue, first


def test_满载时同一PR的新提交原位取代排队中的旧提交():
    async def run():
        handler = AsyncMock()
        old = Job("demo#1", "a", None)
        other = Job("demo#2", "b", None)
        new = Job("demo#1", "c", None)
        async with running_queue(handler, capacity=2) as queue:
            # 第一次让出事件循环前，两个 PR 都还在排队。
            queue.submit(old)
            queue.submit(other)
            assert queue.submit(new)
            assert queue.status(old.review_id) == "superseded"
            await asyncio.wait_for(queue.join(), timeout=2)
            assert handler.await_args_list == [call(new), call(other)]

    asyncio.run(run())


def test_新提交取消正在评审的旧提交并等它清理完再开始():
    async def run():
        old = Job("demo#1", "a", None)
        new = Job("demo#1", "b", None)
        started = asyncio.Event()
        events = []

        async def handler(job):
            if job == old:
                started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    events.append("旧评审收到取消")
                    await asyncio.sleep(0)  # 清理时让另一个 worker 有机会运行
                    events.append("旧评审清理完毕")
                    raise
            else:
                events.append("新评审开始")

        async with running_queue(handler, workers=2) as queue:
            queue.submit(old)
            await asyncio.wait_for(started.wait(), timeout=2)
            assert queue.submit(new)
            assert queue.status(old.review_id) == "cancelling"
            await asyncio.wait_for(queue.join(), timeout=2)
            assert events == ["旧评审收到取消", "旧评审清理完毕", "新评审开始"]
            assert queue.status(old.review_id) == "superseded"

    asyncio.run(run())


def test_评审抛异常后同一提交可以重试():
    async def run():
        first = Job("demo#1", "a", None)
        retry = Job("demo#1", "a", None)
        handler = AsyncMock(side_effect=[RuntimeError("评审失败"), None])
        async with running_queue(handler) as queue:
            queue.submit(first)
            await asyncio.wait_for(queue.join(), timeout=2)
            assert queue.status(first.review_id) == "failed"
            assert queue.submit(retry)
            await asyncio.wait_for(queue.join(), timeout=2)
            assert queue.status(retry.review_id) == "completed"

    asyncio.run(run())


def test_乱序到达的旧事件不能取代较新的提交():
    async def run():
        queue = ReviewQueue(AsyncMock())
        latest = Job("demo#1", "b", None, sequence=12)
        queue.submit(latest)
        assert not queue.submit(Job("demo#1", "a", None, sequence=11))
        assert queue.is_latest(latest)

    asyncio.run(run())


def test_评审中的PR占满容量后新PR入队抛出QueueFull():
    async def run():
        async with busy_queue(capacity=1) as (queue, _):
            with pytest.raises(asyncio.QueueFull):
                queue.submit(Job("demo#2", "b", None))

    asyncio.run(run())


def test_排队位置分别统计评审中和排在前面等待的PR():
    async def run():
        async with busy_queue() as (queue, running):
            last = Job("demo#4", "d", None)
            queue.submit(Job("demo#2", "b", None))
            queue.submit(Job("demo#3", "c", None))
            queue.submit(last)
            assert queue.position(running.review_id) is None
            assert queue.position(last.review_id) == (1, 2)

    asyncio.run(run())


def test_队列停止后拒绝新提交():
    async def run():
        queue = ReviewQueue(AsyncMock())
        await queue.stop()
        with pytest.raises(RuntimeError, match="队列已关闭"):
            queue.submit(Job("demo#1", "a", None))

    asyncio.run(run())
