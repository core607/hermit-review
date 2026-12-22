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
import math
import re
import time
import unicodedata
from urllib.parse import quote
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Literal, Sequence

from .result import _format_duration, sanitize

if TYPE_CHECKING:
    from .review_queue import Job, ReviewQueue

log = logging.getLogger(__name__)

PostComment = Callable[["Job", str], Awaitable["str | int | None"]]
UpdateComment = Callable[["Job", Any, str], Awaitable[None]]
Footprint = Literal["details", "line", "none"]

# 容器里常常没有 tzdata，也常常是 UTC，所以用固定的东八区，不依赖系统时区。
# 评论里不再写「北京时间」，默认按东八区显示；要换时区就传 tz。
BEIJING = timezone(timedelta(hours=8))
SUPERSEDED_TEXT = "PR 有了新的提交，这次评审已取消，会按最新的提交重新评审。"
STOPPED_TEXT = "评审服务重启，这次评审中断了。推送新的提交会重新评审。"

# 我们自己写进工作区给模型读的文件，不算「看代码」
_OWN_FILES = {
    "hermit-diff-": (":page_facing_up: AI 正在看补丁，摸清改动范围", "补丁"),
    "hermit-files-": (":file_folder: AI 正在看这次改了哪些文件", "变更清单"),
    "hermit-pr-": (":memo: AI 正在看 PR 的标题和描述", "PR 标题和描述"),
}
HISTORY_ITEMS = 10   # 进行中折叠显示最近几步
IDLE_SECONDS = 90    # 这么久没有新动作，就显示「在想」
_PHASES = ("checkout", "patch", "changed", "explore")  # 拉代码 → 读补丁 → 读改动的代码 → 查影响范围
_TEST_PATH = re.compile(r"(^|/)(tests?|__tests__|spec)/|(Tests?|_test|\.test|\.spec)\.[^/]+$")
_DOC_PATH = re.compile(r"\.(md|rst|adoc|txt)$|(^|/)(docs?|notes)/", re.IGNORECASE)


def _clip(text: str, limit: int = 40) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + "…"


def _minutes(seconds: float) -> str:
    """进度里的时长统一按分钟写，一位小数：0.4 分钟、3.5 分钟。"""
    return f"{max(0.1, seconds / 60):.1f} 分钟"


def _ago(seconds: float) -> str:
    seconds = max(0, round(seconds))
    if seconds < 60:
        return "刚刚"
    return f"{seconds // 60} 分钟前"


NARRATION_LIMIT = 40
BAR_CELLS = 10
# 默认用字符拼（不依赖平台的表情库）；平台能显示图片的话，传 bar_image 换成 assets/progress 里的进度条图
BAR_DONE, BAR_TODO = "▰", "▱"
# 进度条只是个「它在往前走」的直观提示，不是精确进度：拉代码 1 格，读补丁 2 格，
# 之后按时间慢慢逼近 9 格（大约 EASE_SECONDS 走完三分之二），永远不会提前满格。
EASE_SECONDS = 180
FOOTPRINT_ITEMS = 60  # 足迹清单最多列这么多条，免得评论太长
_VERDICT = re.compile(r"问题|可疑|疑点|bug|错误|漏洞|缺陷|风险|写反|有误|不对", re.IGNORECASE)
_MARKUP = re.compile(r"[`*_#>\[\]<]|https?://\S+")


def narration(text: str) -> str:
    """模型调工具前说的那句话 → 能贴到 PR 上的一行。剥掉思考、链接和 Markdown，只留一行，截短。

    这句话来自读了别人代码的模型，可能被代码里的文字诱导，所以只当一行纯文本展示。
    """
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        return ""  # 思考没写完，不展示
    # 回复里可能先写了一段分析（提示词要求的），话术是其中 emoji 开头的那一行，取最后一个
    line = next((part.strip() for part in reversed(text.splitlines()) if _starts_with_emoji(part.strip())), "")
    if not line:
        return ""  # 没按格式说话术（多半只有分析过程或 JSON 结论），不展示
    if _VERDICT.search(line):
        return ""  # 提前透露了判断（「这里有问题」），不展示，继续显示上一句
    line = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", line)  # Markdown 链接只留文字
    line = sanitize(_MARKUP.sub("", line)).strip()
    return line if len(line) <= NARRATION_LIMIT else line[:NARRATION_LIMIT] + "…"


def _starts_with_emoji(text: str) -> bool:
    return bool(text) and unicodedata.category(text[0]) == "So"  # emoji 都属于「其他符号」


def blob_url(job: Job, path: str) -> str | None:
    """按 clone 地址推出文件网页地址：<仓库网页>/blob/<提交>/<路径>，Gitee 和 GitHub 都是这个格式。
    job.payload 要是 PullRequest；地址不是 http(s) 或没有提交号时返回 None（不加链接）。"""
    pr = job.payload
    repo = getattr(pr, "repo_url", "") or ""
    if not job.head_sha or not repo.startswith(("http://", "https://")):
        return None
    scheme, _, rest = repo.partition("://")
    host_path = rest.rsplit("@", 1)[-1] if "@" in rest.split("/", 1)[0] else rest  # 去掉地址里的账号
    base = f"{scheme}://{host_path}".rstrip("/").removesuffix(".git")
    return f"{base}/blob/{job.head_sha}/{quote(path)}"


def changed_paths(manifest: str) -> list[str]:
    """git diff --name-status 的输出 → 还存在的变更文件（删掉的读不到，不算进度）。"""
    paths = []
    for line in manifest.splitlines():
        parts = line.split("\t")
        if len(parts) >= 2 and not parts[0].startswith("D"):
            paths.append(parts[-1])
    return paths


def plain_bmp(text: str) -> str:
    """去掉 4 字节字符（emoji 等）。有的私有化平台用 MySQL utf8（不是 utf8mb4），存不下它们：
    接口照样返回成功，评论却存坏了、页面上看不到。模板里的表情用 :eyes: 这种短代码，平台会渲染成图标。"""
    return "".join(ch for ch in text if ord(ch) <= 0xFFFF)


class _Slot:
    """一次评审在 PR 上的那条评论。写入串行；结束后 closed，之后的写入直接丢弃。"""

    def __init__(self, post: Callable[[str], Awaitable[Any]], update: Callable[[Any, str], Awaitable[None]],
                 min_gap: float = 0.0, clock: Callable[[], float] = time.monotonic):
        self.post = post
        self.update = update
        self.min_gap = min_gap
        self.clock = clock
        self.last_write = float("-inf")
        self.comment_id: Any = None
        self.lock = asyncio.Lock()
        self.closed = False

    async def write(self, body: str, when: Callable[[], bool] | None = None) -> bool:
        async with self.lock:  # 串行写，旧进度不会晚到、盖掉新内容
            if self.closed or (when is not None and not when()):
                return False
            body = plain_bmp(body)
            await self.wait_gap()
            if self.comment_id is None:
                self.comment_id = await self.post(body)
                if self.comment_id is None:
                    log.warning("发了进度评论但没拿到 id，之后改为结束时直接发结果")
                    self.closed = True
                else:
                    log.info("进度评论已发出，id=%s", self.comment_id)
            else:
                await self.update(self.comment_id, body)
            self.last_write = self.clock()
            return True

    async def wait_gap(self) -> None:
        """同一条评论两次写入至少隔 min_gap 秒：有的平台刚建好的评论马上就改，页面上会暂时看不到它。"""
        wait = self.last_write + self.min_gap - self.clock()
        if wait > 0:
            await asyncio.sleep(wait)


class ProgressComment:
    """一次评审的进度。计数来自 on_step，评论由后台每 interval 秒刷新一次，不阻塞评审。"""

    def __init__(self, job: Job, slot: _Slot, board: ProgressBoard):
        self.job = job
        self._slot = slot
        self._board = board
        self._started = board.clock()
        self._started_at = board.wall()
        self._root = ""
        self._changed: set[str] = set()
        self._changed_count = 0
        self._seen: set[str] = set()
        self._reads: list[str] = []
        self._searches: list[tuple[str, str]] = []
        self._turn = 0
        self._attempt = 1
        self._phase = "checkout"  # 只往前走，见 _PHASES
        self._changed_reads: set[str] = set()
        self._other_reads: set[str] = set()
        self._active_at = self._started  # 最近一次调工具或说话的时间，用来算「这一轮想了多久」
        self._explore_at = self._started
        self._line = ":inbox_tray: AI 正在拉取代码"  # 「AI 正在…」那句：模板填空，模型按格式说了话就用它的
        self._said_turn = -1
        self._turn_reads: list[str] = []  # 当前这一轮读的文件，用来说「同时看 N 个」
        self._turn_reads_turn = -1
        self._history: list[tuple[float, str]] = []  # (时间, 「Read xxx」)，折叠显示最近几步
        self._heartbeat: asyncio.Task | None = None
        self._done = False

    # ---- 记录 ----

    def _relative(self, path: str) -> str:
        path = path.replace("\\", "/")
        root = self._root.rstrip("/") + "/"
        return path[len(root):] if self._root and path.startswith(root) else path

    def _say(self, line: str, turn: int | None = None) -> None:
        # 这一轮模型自己说过话了，就不用模板盖掉它
        if turn is not None and turn == self._said_turn:
            return
        self._line = line

    def _log(self, label: str) -> None:
        self._history.append((self._board.clock(), label))
        del self._history[:-HISTORY_ITEMS]

    def on_step(self, step: dict[str, Any]) -> None:
        """传给 review_pull_request 的 on_step。只记数据，不发请求。"""
        if self._done:
            return
        kind = step.get("kind")
        if kind == "workspace":
            self._root = str(step.get("root") or "").replace("\\", "/")
            files = list(step.get("files") or [])
            self._changed, self._changed_count = set(files), len(files)
            self._phase = "patch"
            self._say(":page_facing_up: AI 正在看补丁，摸清改动范围")
            return
        turn = step.get("turn", 0)
        if kind in ("tool_call", "text"):
            self._active_at = self._board.clock()
        if turn < self._turn:  # 换了一次尝试，轮数从头算
            self._attempt += 1
            self._said_turn = -1
            self._say(":repeat: AI 第一次没跑顺，正在重来一遍")
        self._turn = turn
        if kind == "tool_call":
            self._on_tool(step.get("tool"), step.get("input") or {}, turn)
        elif kind == "text":
            said = narration(str(step.get("text") or ""))
            if said:
                self._say(said)
                self._said_turn = turn

    def _on_tool(self, tool: Any, data: dict, turn: int) -> None:
        if tool == "Read" and isinstance(data.get("file_path"), str):
            rel = self._relative(data["file_path"])
            name = PurePosixPath(rel).name
            own = next((v for k, v in _OWN_FILES.items() if name.startswith(k)), None)
            if own:
                line, label = own
                self._say(line, turn)
                self._log(f"Read {label}")
                return
            if rel in self._changed:
                self._advance("changed")
                self._changed_reads.add(rel)
            else:
                self._advance("explore")
                self._other_reads.add(rel)
            if rel not in self._seen:
                self._seen.add(rel)
                self._reads.append(rel)
            self._log(f"Read {self._file(rel, short=True)}")  # 只写文件名，完整路径在链接和足迹里
            if self._turn_reads_turn != turn:
                self._turn_reads, self._turn_reads_turn = [], turn
            self._turn_reads.append(rel)
            if len(self._turn_reads) > 1:
                names = "、".join(self._file(r, short=True) for r in self._turn_reads[:2])
                more = " 等" if len(self._turn_reads) > 2 else ""
                self._say(f":eyes: AI 正在同时看 {len(self._turn_reads)} 个文件：{names}{more}", turn)
            else:
                self._say(self._read_line(rel), turn)
        elif tool in ("Grep", "Glob"):
            self._advance("explore")
            pattern = _clip(data.get("pattern", ""))
            self._searches.append((tool, pattern))
            self._log(f"{tool} `{pattern}`")
            if tool == "Grep":
                self._say(f":mag: AI 正在全仓库搜 `{pattern}` 的用法", turn)
            else:
                self._say(f":file_folder: AI 正在找文件 `{pattern}`", turn)
        elif tool:
            self._log(str(tool))
            self._say(f":wrench: AI 正在用 {tool}", turn)

    def _read_line(self, rel: str) -> str:
        name = self._file(rel, short=True)
        if _TEST_PATH.search(rel):
            return f":microscope: AI 正在看测试 {name}"
        if _DOC_PATH.search(rel):
            return f":books: AI 正在看文档 {name}"
        if rel in self._changed:
            return f":eyes: AI 正在看改动的文件 {name}"
        return f":link: AI 正在看相关代码 {name}"

    def _file(self, rel: str, limit: int = 60, *, short: bool = False) -> str:
        """文件名；平台给了链接规则就做成链接，指向这次评审的提交。short 只显示文件名。"""
        url = self._board.file_url(self.job, rel) if self._board.file_url else None
        label = f"`{_clip(PurePosixPath(rel).name if short else rel, limit)}`"
        return f"[{label}]({url})" if url else label

    def _advance(self, phase: str) -> None:
        """阶段只往前走：模型回头再翻改动的文件，清单不会倒退。"""
        if _PHASES.index(phase) <= _PHASES.index(self._phase):
            return
        if self._phase in ("checkout", "patch"):
            self._explore_at = self._board.clock()  # 进度条从这里开始按时间慢慢走
        self._phase = phase

    # ---- 展示 ----

    def progress_bar(self) -> str:
        if self._phase == "checkout":
            fraction = 0.1  # 一开始就亮一格，看得出已经动起来了
        elif self._phase == "patch":
            fraction = 0.2
        else:
            elapsed = self._board.clock() - self._explore_at
            fraction = 0.3 + 0.6 * (1 - math.exp(-elapsed / EASE_SECONDS))
        filled = min(BAR_CELLS - 1, round(BAR_CELLS * fraction))
        text = BAR_DONE * filled + BAR_TODO * (BAR_CELLS - filled)
        image = self._board.bar_image
        if image:
            url = image.format(step=filled, percent=filled * 10) if isinstance(image, str) else image[filled]
            return f"![{text}]({url})"  # 图加载不出来时显示字符版
        return text

    def checklist(self) -> str:
        """步骤清单：做完的打勾，正在做的加粗。写结论时这条评论直接换成正式结果，所以最后一项不会打勾。

        步骤按实测的评审路线定：先读 PR 描述和补丁，再读改动的文件，最后搜调用方、读相关代码。
        测试和文档不是每次都看，不单列，算在「查影响范围」里。"""
        # 不做「已看 x/总数」：模型多半通过补丁看改动，不会逐个打开变更文件，比例会一直很低
        explored = "，".join(part for part in (
            f"读了 {len(self._other_reads)} 个文件" if self._other_reads else "",
            f"搜索 {len(self._searches)} 次" if self._searches else "") if part)
        steps = [("拉取代码", ""),
                 ("读 PR 和补丁", f"改了 {self._changed_count} 个文件" if self._phase != "checkout" else ""),
                 ("读改动的代码", f"{len(self._changed_reads)} 个文件" if self._changed_reads else ""),
                 ("查影响范围", explored),
                 ("写结论", "")]
        current = _PHASES.index(self._phase)
        items = []
        for index, (name, note) in enumerate(steps):
            label = f"**{name}**" if index == current else name
            items.append(f"- [{'x' if index < current else ' '}] {label}" + (f" · {note}" if note else ""))
        return "\n".join(items)

    def render(self) -> str:
        board = self._board
        now = board.clock()
        head = f"**AI 评审进行中** · 已用时 {_minutes(now - self._started)}"
        if self._attempt > 1:
            head += f" · 第 {self._attempt} 次尝试"
        head += board._model_suffix
        line = self._line
        if self._phase != "checkout" and now - self._active_at > IDLE_SECONDS:
            # 实测一轮长考常有两三分钟，最长近七分钟；写出想了多久，免得像卡住了
            line = f":hourglass_flowing_sand: AI 正在思考，这一轮已想了 {_minutes(now - self._active_at)}"
        # 顺序：状态和用时 → 步骤清单 → 进度条 → AI 此刻在做什么（引用块，一眼看出是 AI 的动作）→ 时间
        bar = self.progress_bar()
        if not self._board.bar_image:
            bar = "### " + bar  # 字符条放大成标题字号，显示器上才看得清
        lines = [head, self.checklist(), bar, f"> {line}"]
        lines.append(f"{self._started_at} 开始 · {board.wall()} 更新")
        body = "\n\n".join(lines) + "\n"
        if self._history:
            items = [f"- {label} · {_ago(now - at)}" for at, label in reversed(self._history)]
            body += "\n<details>\n<summary>最近的步骤</summary>\n\n" + "\n".join(items) + "\n\n</details>\n"
        return body

    def footprint(self, style: Footprint) -> str:
        if style == "none" or (not self._reads and not self._searches):
            return ""
        used = _format_duration(self._board.clock() - self._started)
        did = "、".join(part for part in (f"读了 {len(self._reads)} 个文件" if self._reads else "",
                                          f"搜索 {len(self._searches)} 次" if self._searches else "") if part)
        summary = f"评审足迹：{did}，用时 {used}"
        if style == "line":
            return f"\n\n{summary}\n"
        # 看 PR 的都是开发，直接用工具名
        items = [f"- Read {self._file(path, 120)}" for path in self._reads] + [f"- {tool} `{p}`" for tool, p in self._searches]
        if len(items) > FOOTPRINT_ITEMS:
            items = items[:FOOTPRINT_ITEMS] + [f"- ……另有 {len(items) - FOOTPRINT_ITEMS} 条"]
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
        trail = self.footprint(self._board.footprint) if footprint else ""
        if trail:
            # 足迹放在脚标上面，脚标留在最后
            head, sep, foot = body.rpartition("\n---\n")
            body = (head.rstrip("\n") + trail + "\n" + sep + foot) if sep else (body.rstrip("\n") + trail)
        await self._board.close(self.job, self._slot, body)

    async def cancelled(self) -> None:
        """评审被取消：被新提交取代，或服务在停。"""
        await self._stop()
        queue = self._board.queue
        text = STOPPED_TEXT if queue is not None and queue.closed else SUPERSEDED_TEXT
        await self.finish(text, footprint=False)


class ProgressBoard:
    def __init__(self, post: PostComment, update: UpdateComment, *, queue: ReviewQueue | None = None,
                 interval: float = 60.0, footprint: Footprint = "details",
                 file_url: Callable[[Job, str], str | None] | None = None, min_gap: float = 5.0,
                 bar_image: str | Sequence[str] | None = None,
                 model: str | None = None,
                 tz: tzinfo = BEIJING,
                 clock: Callable[[], float] = time.monotonic,
                 now: Callable[[tzinfo], datetime] = datetime.now):
        """footprint：结果下面的评审足迹。"details" 是可折叠的完整清单（平台要支持 <details>），
        "line" 只写一行摘要，"none" 不写。

        model 是发起评审时配置的公开模型名，不代表网关实际路由。

        file_url(job, 相对路径) 返回文件在平台上的网址，进度和足迹里的文件名就会变成链接，
        Gitee / GitHub 直接传 file_url=blob_url。不传就不加链接。

        bar_image 是进度条图片地址模板，{step} 换成 0–10、{percent} 换成 0–100，比如
        "https://cdn.jsdelivr.net/gh/core607/hermit-review@45e26c8/assets/progress/bar-{step}.svg"（本仓库自带的图），
        或 "https://progress-bar.xyz/{percent}/?show_text=false"。图片要放在看 PR 的人都能访问的地方。
        也可以直接给 11 个地址的列表（第 n 个是 n/10），适合传到平台上、地址没有规律的图。
        不传就用字符进度条。"""
        self._post = post
        self._update = update
        self.queue = queue
        self.interval = interval
        self.footprint = footprint
        self.file_url = file_url
        self.min_gap = min_gap
        if bar_image is not None and not isinstance(bar_image, str) and len(bar_image) != BAR_CELLS + 1:
            raise ValueError(f"bar_image 列表要有 {BAR_CELLS + 1} 个地址")
        self.bar_image = bar_image
        label = " ".join((model or "").split()).replace("`", "")
        self._model_suffix = f" · 配置模型：`{label}`" if label else ""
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
                         lambda comment_id, body: self._update(job, comment_id, body), self.min_gap)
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
            body = plain_bmp(body)
            await slot.wait_gap()
            if slot.comment_id is not None:
                try:
                    await slot.update(slot.comment_id, body)
                    log.info("进度评论已改成最终内容")
                    return
                except Exception:
                    log.exception("改写进度评论失败，改为发新评论")
            await slot.post(body)
            log.info("已发出结果评论")

    async def _close_quietly(self, job: Job, slot: _Slot, body: str) -> None:
        try:
            await self.close(job, slot, body)
        except Exception:
            log.warning("改写被取代的排队评论失败", exc_info=True)

    def queue_text(self, job: Job) -> str:
        running, waiting = (self.queue.position(job.review_id) if self.queue else None) or (0, 0)
        ahead = running + waiting
        if ahead == 0:
            line = "**AI 评审排队中** · 马上开始"
        else:
            detail = "，".join(part for part in (f"{running} 个评审中" if running else "",
                                                  f"{waiting} 个等待中" if waiting else "") if part)
            line = f"**AI 评审排队中** · 前面还有 {ahead} 个 PR（{detail}）"
        return f"{line}{self._model_suffix}\n\n最后更新 {self.wall()}。\n"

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
                    # 放到后台：可能要等写入间隔，别拖慢 webhook 的响应
                    asyncio.get_running_loop().create_task(self._close_quietly(queued, slot, SUPERSEDED_TEXT))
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
