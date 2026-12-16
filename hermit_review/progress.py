"""PR 上的进度评论：开始时先发一条占位，评审中定期改写进度，结束时改成最终结果。

用法（发评论、改评论的接口由平台胶水提供）：

    progress = ProgressComment(post, update)
    await progress.start()
    outcome = await review_pull_request(pr, ..., on_step=progress.on_step)
    await progress.finish(outcome.markdown)      # 失败时传 failure_comment(...)

post(body) 发一条新评论，返回评论 id（拿不到就返回 None）；update(comment_id, body) 改写它。
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import PurePosixPath
from typing import Any, Awaitable, Callable

from .result import _format_duration

log = logging.getLogger(__name__)

PostComment = Callable[[str], Awaitable["str | int | None"]]
UpdateComment = Callable[[Any, str], Awaitable[None]]

# 容器里常常没有 tzdata，也常常是 UTC，所以用固定的东八区，不依赖系统时区。
BEIJING = timezone(timedelta(hours=8))


class ProgressComment:
    """改写进度失败只记日志，不影响评审。

    占位没发出去或拿不到 id 时，退化成结束时发一条新评论；结束时改写失败也退回发新评论，
    保证结果不丢。finish 里发新评论失败会照常抛出，和直接发评论时一样。
    """

    def __init__(self, post: PostComment, update: UpdateComment, *, interval: float = 60.0,
                 tz: tzinfo = BEIJING, clock: Callable[[], float] = time.monotonic,
                 now: Callable[[tzinfo], datetime] = datetime.now):
        self._post = post
        self._update = update
        self._interval = interval
        self._tz = tz
        self._clock = clock
        self._now = now
        self.comment_id: str | int | None = None
        self._started = 0.0
        self._started_at = ""
        self._last_push = 0.0
        self._pending: asyncio.Task | None = None
        self._done = False
        self._turn = 0
        self._attempt = 1
        self._tool_calls = 0
        self._files: set[str] = set()

    def _wall(self) -> str:
        return self._now(self._tz).strftime("%H:%M")

    def render(self, stage: str | None = None) -> str:
        elapsed = _format_duration(self._clock() - self._started)
        if stage is None:
            parts = [f"第 {self._turn} 轮", f"调用工具 {self._tool_calls} 次", f"读了 {len(self._files)} 个文件"]
            if self._attempt > 1:
                parts.append(f"第 {self._attempt} 次尝试")
            stage = " · ".join(parts)
        return (f"**AI 评审进行中** · {stage} · 已用时 {elapsed}\n\n"
                f"开始于 {self._started_at}，最后更新 {self._wall()}（北京时间）。"
                f"进度大约每 {round(self._interval)} 秒更新一次，长时间不变说明可能卡住了。\n")

    async def start(self, stage: str = "正在拉取代码") -> None:
        self._started = self._last_push = self._clock()
        self._started_at = self._wall()
        try:
            self.comment_id = await self._post(self.render(stage))
        except Exception:
            log.exception("发进度评论失败，结束时改为直接发结果")
        if self.comment_id is None:
            log.warning("没拿到进度评论的 id，评审中不更新进度")

    def on_step(self, step: dict[str, Any]) -> None:
        """传给 review_pull_request 的 on_step。只更新计数；到间隔才在后台改写评论，不阻塞评审。"""
        if self._done:
            return
        turn = step.get("turn", 0)
        if turn < self._turn:  # 换了一次尝试，轮数从头算
            self._attempt += 1
        self._turn = turn
        if step.get("kind") == "tool_call":
            self._tool_calls += 1
            path = (step.get("input") or {}).get("file_path")
            # hermit- 开头的是我们自己写的补丁和清单文件，不算读代码
            if step.get("tool") == "Read" and isinstance(path, str) \
                    and not PurePosixPath(path.replace("\\", "/")).name.startswith("hermit-"):
                self._files.add(path)
        if self.comment_id is None or (self._pending is not None and not self._pending.done()):
            return
        if self._clock() - self._last_push < self._interval:
            return
        self._last_push = self._clock()
        self._pending = asyncio.get_running_loop().create_task(self._safe_update(self.render()))

    async def _safe_update(self, body: str) -> None:
        try:
            await self._update(self.comment_id, body)
        except Exception:
            log.warning("更新进度评论失败", exc_info=True)

    async def finish(self, body: str) -> None:
        """把占位评论改成最终结果（评审结果或失败说明）。"""
        self._done = True
        if self._pending is not None:
            # 等它落地再改最终结果，免得旧进度晚到、盖掉结果
            await asyncio.gather(self._pending, return_exceptions=True)
        if self.comment_id is not None:
            try:
                await self._update(self.comment_id, body)
                return
            except Exception:
                log.exception("改写进度评论失败，改为发新评论")
        await self._post(body)
