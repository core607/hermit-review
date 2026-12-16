"""PR 上的进度评论：入队就发一条占位，排队时显示前面还有几个 PR，评审中每分钟刷新
「已看几个变更文件、最近在做什么」，结束时把这条改成最终结果。每次评审各用各的评论：
同一个 PR 推了新提交，旧的那条改成「已取消」，新提交另发一条。

用法（发评论、改评论由平台胶水提供，post(job, body) 返回评论 id）：

    board = ProgressBoard(post, update, queue=queue)

    if queue.submit(job):                      # webhook 里
        await board.enqueued(job)

    progress = board.begin(job)                # handler 里
    try:
        outcome = await review_pull_request(pr, ..., on_step=progress.on_step)
        ...
    except asyncio.CancelledError:
        await progress.cancelled()
        raise
    except Exception as exc:
        await progress.finish(failure_comment(exc), footprint=False)
        raise
    else:
        await progress.finish(outcome.markdown)
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Literal

from .result import _format_duration

if TYPE_CHECKING:
    from .review_queue import Job, ReviewQueue

log = logging.getLogger(__name__)

PostComment = Callable[["Job", str], Awaitable["str | int | None"]]
UpdateComment = Callable[["Job", Any, str], Awaitable[None]]
Footprint = Literal["details", "line", "none"]

# 容器里常常没有 tzdata，也常常是 UTC，所以用固定的东八区，不依赖系统时区。
BEIJING = timezone(timedelta(hours=8))
BAR_CELLS = 10
SUPERSEDED_TEXT = "PR 有了新的提交，这次评审已取消，会按最新的提交重新评审。"
STOPPED_TEXT = "评审服务重启，这次评审中断了。推送新的提交会重新评审。"

# 我们自己写进工作区给模型读的文件，不算「看代码」
_OWN_FILES = {"hermit-diff-": "读 PR 的补丁", "hermit-files-": "读变更文件清单", "hermit-pr-": "读 PR 标题和描述"}


def _clip(text: str, limit: int = 40) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + "…"


def _ago(seconds: float) -> str:
    seconds = max(0, round(seconds))
    if seconds < 60:
        return "刚刚"
    return f"{seconds // 60} 分钟前"


def changed_paths(manifest: str) -> list[str]:
    """git diff --name-status 的输出 → 还存在的变更文件（删掉的读不到，不算进度）。"""
    paths = []
    for line in manifest.splitlines():
        parts = line.split("\t")
        if len(parts) >= 2 and not parts[0].startswith("D"):
            paths.append(parts[-1])
    return paths


class _Slot:
    """一次评审在 PR 上的那条评论。写入串行；结束后 closed，之后的写入直接丢弃。"""

    def __init__(self, post: Callable[[str], Awaitable[Any]], update: Callable[[Any, str], Awaitable[None]]):
        self.post = post
        self.update = update
        self.comment_id: Any = None
        self.lock = asyncio.Lock()
        self.closed = False

    async def write(self, body: str, when: Callable[[], bool] | None = None) -> bool:
        async with self.lock:  # 串行写，旧进度不会晚到、盖掉新内容
            if self.closed or (when is not None and not when()):
                return False
            if self.comment_id is None:
                self.comment_id = await self.post(body)
                if self.comment_id is None:
                    log.warning("发了进度评论但没拿到 id，之后改为结束时直接发结果")
                    self.closed = True
                else:
                    log.info("进度评论已发出，id=%s", self.comment_id)
            else:
                await self.update(self.comment_id, body)
            return True


class ProgressComment:
    """一次评审的进度。计数来自 on_step，评论由后台每 interval 秒刷新一次，不阻塞评审。"""

    def __init__(self, job: Job, slot: _Slot, board: ProgressBoard):
        self.job = job
        self._slot = slot
        self._board = board
        self._started = board.clock()
        self._started_at = board.wall()
        self._stage = "正在拉取代码"
        self._root = ""
        self._changed: list[str] = []
        self._seen: set[str] = set()
        self._reads: list[str] = []
        self._searches: list[str] = []
        self._turn = 0
        self._attempt = 1
        self._activity = ""
        self._activity_at = self._started
        self._heartbeat: asyncio.Task | None = None
        self._done = False

    # ---- 记录 ----

    def _relative(self, path: str) -> str:
        path = path.replace("\\", "/")
        root = self._root.rstrip("/") + "/"
        return path[len(root):] if self._root and path.startswith(root) else path

    def _set_activity(self, text: str) -> None:
        self._activity = text
        self._activity_at = self._board.clock()

    def on_step(self, step: dict[str, Any]) -> None:
        """传给 review_pull_request 的 on_step。只记数据，不发请求。"""
        if self._done:
            return
        kind = step.get("kind")
        if kind == "workspace":
            self._root = str(step.get("root") or "").replace("\\", "/")
            self._changed = list(step.get("files") or [])
            self._stage = ""
            self._set_activity("开始读代码")
            return
        turn = step.get("turn", 0)
        if turn < self._turn:  # 换了一次尝试，轮数从头算
            self._attempt += 1
        self._turn = turn
        if kind == "tool_call":
            tool = step.get("tool")
            data = step.get("input") or {}
            if tool == "Read" and isinstance(data.get("file_path"), str):
                rel = self._relative(data["file_path"])
                own = next((v for k, v in _OWN_FILES.items() if PurePosixPath(rel).name.startswith(k)), None)
                if own:
                    self._set_activity(own)
                    return
                if rel not in self._seen:
                    self._seen.add(rel)
                    self._reads.append(rel)
                self._set_activity(f"看 `{_clip(rel, 60)}`")
            elif tool == "Grep":
                pattern = _clip(data.get("pattern", ""))
                self._searches.append(pattern)
                self._set_activity(f"搜索「{pattern}」")
            elif tool == "Glob":
                pattern = _clip(data.get("pattern", ""))
                self._searches.append(pattern)
                self._set_activity(f"查找文件 `{pattern}`")
            else:
                self._set_activity(f"调用 {tool}")
        elif kind in ("thinking", "text"):
            self._set_activity("分析中")
        elif kind == "wrap_up":
            self._set_activity("整理结论")

    # ---- 展示 ----

    def render(self) -> str:
        board = self._board
        now = board.clock()
        head = f"**AI 评审进行中** · 已用时 {_format_duration(now - self._started)}"
        if self._attempt > 1:
            head += f" · 第 {self._attempt} 次尝试"
        lines = [head, ""]
        if self._stage:
            lines.append(self._stage)
        else:
            total = len(self._changed)
            if total:
                looked = len(self._seen & set(self._changed))
                filled = round(BAR_CELLS * looked / total)
                lines.append(f"本次改了 {total} 个文件，已看 {looked} 个 `{'▓' * filled}{'░' * (BAR_CELLS - filled)}`")
            if self._activity:
                lines.append(f"最近：{self._activity}（{_ago(now - self._activity_at)}）")
        lines += ["", f"开始于 {self._started_at}，最后更新 {board.wall()}（北京时间），每分钟刷新。"]
        return "\n\n".join(line for line in lines if line) + "\n"

    def footprint(self, style: Footprint) -> str:
        if style == "none" or (not self._reads and not self._searches):
            return ""
        used = _format_duration(self._board.clock() - self._started)
        did = "、".join(part for part in (f"读了 {len(self._reads)} 个文件" if self._reads else "",
                                          f"搜索 {len(self._searches)} 次" if self._searches else "") if part)
        summary = f"评审足迹：{did}，用时 {used}"
        if style == "line":
            return f"\n\n{summary}\n"
        items = [f"- 读 `{path}`" for path in self._reads] + [f"- 搜索「{p}」" for p in self._searches]
        return f"\n\n<details>\n<summary>{summary}</summary>\n\n" + "\n".join(items) + "\n\n</details>\n"

    # ---- 生命周期 ----

    async def _write(self, body: str) -> None:
        try:
            if await self._slot.write(body):
                log.debug("进度已更新")
        except Exception:
            log.warning("更新进度评论失败", exc_info=True)

    async def _beat(self) -> None:
        while True:
            await asyncio.sleep(self._board.interval)
            if self._done:
                return
            await self._write(self.render())

    def start(self) -> None:
        self._heartbeat = asyncio.get_running_loop().create_task(self._write_then_beat())

    async def _write_then_beat(self) -> None:
        await self._write(self.render())
        await self._beat()

    async def _stop(self) -> None:
        self._done = True
        if self._heartbeat is not None:
            self._heartbeat.cancel()
            await asyncio.gather(self._heartbeat, return_exceptions=True)

    async def finish(self, body: str, *, footprint: bool = True) -> None:
        """把评论改成最终结果；改不了就发一条新评论，保证结果不丢。"""
        await self._stop()
        if footprint:
            body = body.rstrip("\n") + self.footprint(self._board.footprint)
        await self._board.close(self.job, self._slot, body)

    async def cancelled(self) -> None:
        """评审被取消：被新提交取代，或服务在停。"""
        await self._stop()
        queue = self._board.queue
        text = STOPPED_TEXT if queue is not None and queue.closed else SUPERSEDED_TEXT
        await self.finish(text, footprint=False)


class ProgressBoard:
    def __init__(self, post: PostComment, update: UpdateComment, *, queue: ReviewQueue | None = None,
                 interval: float = 60.0, footprint: Footprint = "details", tz: tzinfo = BEIJING,
                 clock: Callable[[], float] = time.monotonic,
                 now: Callable[[tzinfo], datetime] = datetime.now):
        """footprint：结果下面的评审足迹。"details" 是可折叠的完整清单（平台要支持 <details>），
        "line" 只写一行摘要，"none" 不写。"""
        self._post = post
        self._update = update
        self.queue = queue
        self.interval = interval
        self.footprint = footprint
        self._tz = tz
        self.clock = clock
        self._now = now
        self._slots: dict[str, _Slot] = {}   # review_id → 这次评审的评论
        self._queued: dict[str, Job] = {}    # review_id → 排队中的评审
        self._last_queue_text: dict[str, str] = {}

    def wall(self) -> str:
        return self._now(self._tz).strftime("%H:%M")

    def _slot_for(self, job: Job) -> _Slot:
        slot = self._slots.get(job.review_id)
        if slot is None:
            slot = _Slot(lambda body: self._post(job, body),
                         lambda comment_id, body: self._update(job, comment_id, body))
            self._slots[job.review_id] = slot
        return slot

    async def close(self, job: Job, slot: _Slot, body: str) -> None:
        """把评论改成最终内容；改不了就发一条新评论，保证结果不丢。"""
        if self._slots.get(job.review_id) is slot:
            del self._slots[job.review_id]
        async with slot.lock:
            if slot.closed and slot.comment_id is not None:
                return  # 已经结束过了
            slot.closed = True
            if slot.comment_id is not None:
                try:
                    await slot.update(slot.comment_id, body)
                    log.info("进度评论已改成最终内容")
                    return
                except Exception:
                    log.exception("改写进度评论失败，改为发新评论")
            await slot.post(body)
            log.info("已发出结果评论")

    def queue_text(self, job: Job) -> str:
        running, waiting = (self.queue.position(job.review_id) if self.queue else None) or (0, 0)
        ahead = running + waiting
        if ahead == 0:
            line = "**AI 评审排队中** · 马上开始"
        else:
            detail = "，".join(part for part in (f"{running} 个评审中" if running else "",
                                                  f"{waiting} 个等待中" if waiting else "") if part)
            line = f"**AI 评审排队中** · 前面还有 {ahead} 个 PR（{detail}）"
        return f"{line}\n\n最后更新 {self.wall()}（北京时间）。\n"

    async def _write_queued(self, job: Job) -> None:
        slot = self._slots.get(job.review_id)
        text = self.queue_text(job)
        if slot is None or self._last_queue_text.get(job.review_id) == text:
            return
        try:
            # 拿到锁时可能已经开始评审或被取代了，那就别再写「排队中」
            if await slot.write(text, when=lambda: job.review_id in self._queued):
                self._last_queue_text[job.review_id] = text
        except Exception:
            log.warning("更新排队评论失败", exc_info=True)

    async def enqueued(self, job: Job) -> None:
        """queue.submit 返回 True 之后调用：发排队占位。同一 PR 还在排队的旧提交改成「已取消」。"""
        for review_id, queued in list(self._queued.items()):
            if queued.pr_key == job.pr_key and review_id != job.review_id:
                del self._queued[review_id]
                self._last_queue_text.pop(review_id, None)
                slot = self._slots.get(review_id)
                if slot is not None:
                    try:
                        await self.close(queued, slot, SUPERSEDED_TEXT)
                    except Exception:
                        log.warning("改写被取代的排队评论失败", exc_info=True)
        self._slot_for(job)
        self._queued[job.review_id] = job
        await self._write_queued(job)

    async def refresh_queue(self) -> None:
        """有评审开始时，排在后面的都往前挪了一位，把它们的排队数字改一下。"""
        for job in list(self._queued.values()):
            await self._write_queued(job)

    def begin(self, job: Job) -> ProgressComment:
        """handler 一开始调用：评论转为「进行中」，开始每分钟刷新。没经过 enqueued 的会新发一条。"""
        self._queued.pop(job.review_id, None)
        self._last_queue_text.pop(job.review_id, None)
        progress = ProgressComment(job, self._slot_for(job), self)
        progress.start()
        asyncio.get_running_loop().create_task(self.refresh_queue())
        return progress
