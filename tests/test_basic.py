"""不需要模型、不需要联网的测试：python -m unittest discover -s tests"""

import asyncio
import io
import json
import logging
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hermit_review.logs import LOG_FORMAT, ReviewContextFilter, setup_logging  # noqa: E402
from hermit_review.prompt import build_prompt  # noqa: E402
from hermit_review.result import MAX_COMMENT_CHARS, Finding, Review, parse_review, render_markdown  # noqa: E402
from hermit_review.review_queue import Job, ReviewQueue  # noqa: E402
from hermit_review.workspace import WORKSPACE_PREFIX, _MARKER_CONTENT, _WORKSPACE_MARKER, GitError, checkout, sweep_stale  # noqa: E402

try:
    import codebuddy_agent_sdk  # noqa: F401
    HAS_SDK = True
except ImportError:
    HAS_SDK = False


class FakeSession:
    """代替 CLI 会话：每个参数是一次回复要吐出的消息列表；记录 send/interrupt。"""

    def __init__(self, *responses):
        self.responses_left = list(responses)
        self.sent, self.interrupts = [], 0

    def responses(self):
        batch = self.responses_left.pop(0) if self.responses_left else []

        @asynccontextmanager
        async def stream():
            async def gen():
                for message in batch:
                    yield message
            yield gen()
        return stream()

    async def send(self, text):
        self.sent.append(text)

    async def interrupt(self):
        self.interrupts += 1


def fake_session(session):
    @asynccontextmanager
    async def factory(*_):
        yield session
    return factory


def git(*args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                   env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
                        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"})


class ResultTest(unittest.TestCase):
    def test_parse_wrapped_json(self):
        text = '好的，结果如下：\n```json\n{"summary": "ok", "findings": [' \
               '{"severity": "low", "file": "a.py", "line": 3, "title": "t1"},' \
               '{"severity": "HIGH", "file": "b.py", "line": "x", "title": "t2"}]}\n```'
        review = parse_review(text)
        self.assertEqual([f.title for f in review.findings], ["t2", "t1"])
        self.assertIsNone(review.findings[0].line)
        self.assertIn("[严重] t2", render_markdown(review, "abcdef1234567890"))

    def test_no_json(self):
        with self.assertRaises(ValueError):
            parse_review("没有问题")

    def test_not_an_object(self):
        for text in ('[1, 2]', '"ok"', '{"summary": "s", "findings": "none"}'):
            with self.assertRaises(ValueError):
                parse_review(text)
        review = parse_review('{"summary": "s", "findings": ["bad", {"title": "t"}]}')
        self.assertEqual([f.title for f in review.findings], ["t"])

    def test_malformed_reviews_do_not_look_clean(self):
        for text in ('{}', '{"error": "failure"}', '{"findings": false}', '{"findings": [{}]}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_review(text)

    def test_wrapping_and_null_fields_preserve_suggestion(self):
        fence = chr(96) * 3
        suggestion = f"{fence}py\nprint('good')\n{fence}"
        value = {"summary": None, "findings": [
            {"file": None, "line": True, "title": "issue", "detail": None, "suggestion": suggestion},
        ]}
        for wrapper in ("{}", "说明 {{a: 1}}；评审：{}",
                        "说明\n" + fence + "json\n{}\n" + fence):
            with self.subTest(wrapper=wrapper):
                review = parse_review(wrapper.format(json.dumps(value)))
                self.assertIsNone(review.findings[0].line)
                body = render_markdown(review)
                self.assertIn(suggestion, body)
                self.assertNotIn("None", body)
                self.assertNotIn("位置：", body)

    def test_mentions_and_length(self):
        review = Review(summary="@all 注意", findings=[
            Finding("high", "a.py", 1, "找 @someone", "x" * (MAX_COMMENT_CHARS + 100))])
        body = render_markdown(review)
        self.assertNotIn("@all", body)
        self.assertNotIn("@someone", body)
        self.assertLessEqual(len(body), MAX_COMMENT_CHARS)
        self.assertIn("已截断", body)

    def test_failure_comment_hides_details(self):
        from hermit_review.pipeline import ReviewIncomplete, failure_comment
        self.assertIn("评审超时", failure_comment(ReviewIncomplete("timeout")))
        self.assertIn("格式不对", failure_comment(ReviewIncomplete("parse_error")))
        self.assertIn("模型调用出错", failure_comment(ReviewIncomplete("cli_error:error_during_execution")))
        git_comment = failure_comment(GitError("git clone 失败：fatal: could not read Username for 'https://git.internal'"))
        self.assertIn("拉取代码失败", git_comment)
        self.assertNotIn("git.internal", git_comment)
        self.assertIn("服务内部错误", failure_comment(KeyError("secret-path")))
        self.assertNotIn("secret-path", failure_comment(KeyError("secret-path")))

    def test_failure_comment_detail_is_opt_in(self):
        from hermit_review.pipeline import FAILURE_DETAIL_LIMIT, failure_comment
        error = GitError("git fetch 失败：fatal: repository 'http://10.0.0.1/a.git/' not found @all ```")
        body = failure_comment(error, detail=True)
        self.assertIn("拉取代码失败", body)
        self.assertIn("GitError: git fetch 失败", body)
        self.assertIn("10.0.0.1/a.git", body)
        self.assertNotIn("@all", body)
        self.assertEqual(body.count("```"), 2)
        self.assertNotIn("调试信息", failure_comment(error))
        long = failure_comment(RuntimeError("x" * (FAILURE_DETAIL_LIMIT * 2)), detail=True)
        self.assertLess(len(long), FAILURE_DETAIL_LIMIT + 200)

    def test_parse_review_skips_thinking(self):
        draft = '{"summary": "draft", "findings": [{"title": "old"}]}'
        final = '{"summary": "final", "findings": [{"title": "new"}]}'
        review = parse_review(f"let me think\n```json\n{draft}\n```\n</think>\n\n{final}")
        self.assertEqual(review.summary, "final")
        self.assertEqual([f.title for f in review.findings], ["new"])
        with self.assertRaises(ValueError):
            parse_review(f"{draft}\n</think>\n没有结论")

    def test_progress_board(self):
        from datetime import datetime
        from hermit_review.progress import ProgressBoard, changed_paths

        self.assertEqual(changed_paths("M\ta.py\nD\tgone.py\nR100\told.py\tnew.py\n"), ["a.py", "new.py"])

        class FakeQueue:
            def __init__(self):
                self.positions = {}
                self.closed = False

            def position(self, review_id):
                return self.positions.get(review_id)

        def make_board(post_id="c1", fail_final=False):
            calls = []

            async def post(job, body):
                calls.append(("post", job.review_id, body))
                return post_id

            async def update(job, comment_id, body):
                if fail_final and body.startswith("结果"):
                    raise RuntimeError("boom")
                calls.append(("update", comment_id, body))

            queue = FakeQueue()
            board = ProgressBoard(post, update, queue=queue, interval=0.02, min_gap=0,
                                  now=lambda tz: datetime(2026, 12, 16, 14, 5, tzinfo=tz))
            return board, queue, calls

        async def normal():
            board, queue, calls = make_board()
            a, b = Job("p#1", "a" * 40, None), Job("p#2", "b" * 40, None)
            await board.enqueued(a)
            queue.positions[b.review_id] = (1, 1)
            await board.enqueued(b)
            progress = board.begin(a)
            progress.on_step({"kind": "workspace", "root": "/w", "files": ["a.py", "b.py"]})
            progress.on_step({"kind": "tool_call", "turn": 1, "tool": "Read", "input": {"file_path": "/w/hermit-diff-1.patch"}})
            progress.on_step({"kind": "tool_call", "turn": 2, "tool": "Read", "input": {"file_path": "/w/a.py"}})
            progress.on_step({"kind": "tool_call", "turn": 3, "tool": "Grep", "input": {"pattern": "calc"}})
            await asyncio.sleep(0.05)
            await progress.finish("结果正文")
            return calls

        from hermit_review.platforms.base import PullRequest
        from hermit_review.progress import blob_url
        pr = PullRequest(key="k", number="1", repo_url="http://u:t@10.0.0.1/ns/repo.git",
                         source_branch="f", target_branch="m")
        self.assertEqual(blob_url(Job("k", "abc", pr), "src/a b.py"), "http://10.0.0.1/ns/repo/blob/abc/src/a%20b.py")
        self.assertIsNone(blob_url(Job("k", "abc", pr.__class__(key="k", number="1", repo_url="git@x:ns/r.git",
                                                               source_branch="f", target_branch="m")), "a.py"))

        calls = asyncio.run(normal())
        self.assertIn("马上开始", calls[0][2])
        self.assertIn("前面还有 2 个 PR（1 个评审中，1 个等待中）", calls[1][2])
        bodies = [c[2] for c in calls if c[0] == "update"]
        self.assertTrue(any("- [x] 读 PR 和补丁 · 改了 2 个文件\n- [x] 读改动的代码 · 1 个文件\n- [ ] **查影响范围** · 搜索 1 次" in body and "### ▰" in body and "> :mag: AI 正在全仓库搜 `calc` 的用法" in body and "▰" in body and "- Grep `calc` · 刚刚" in body for body in bodies))
        self.assertTrue(bodies[-1].startswith("结果正文"))
        self.assertNotIn("北京时间", "".join(bodies))
        self.assertFalse(any(ord(ch) > 0xFFFF for body in bodies for ch in body))  # 不发 4 字节字符
        self.assertIn("<summary>评审足迹：读了 1 个文件、搜索 1 次", bodies[-1])
        self.assertIn("- Read `a.py`", bodies[-1])
        self.assertIn("- Grep `calc`", bodies[-1])
        self.assertNotIn("hermit-diff", "".join(bodies))

        async def new_commit():
            board, _, calls = make_board()
            running, queued, newest = (Job("p#1", c * 40, None) for c in "abc")
            await board.enqueued(running)
            progress = board.begin(running)
            await asyncio.sleep(0.01)
            await board.enqueued(queued)    # 运行中的旧提交由 handler 的 cancelled() 收尾
            await progress.cancelled()
            await board.enqueued(newest)    # 还在排队的旧提交直接改成已取消
            await board.begin(newest).finish("结果新")
            return calls

        calls = asyncio.run(new_commit())
        self.assertEqual([c[0] for c in calls].count("post"), 3)  # 每次评审各一条
        self.assertEqual(sum("这次评审已取消" in c[-1] for c in calls), 2)
        self.assertTrue(calls[-1][2].startswith("结果新"))

        async def fallback(**kwargs):
            board, _, calls = make_board(**kwargs)
            job = Job("p#1", "a" * 40, None)
            await board.enqueued(job)
            await board.begin(job).finish("结果", footprint=False)
            return calls

        calls = asyncio.run(fallback(post_id=None))
        self.assertEqual([c[0] for c in calls], ["post", "post"])
        self.assertEqual(calls[-1][2], "结果")
        calls = asyncio.run(fallback(fail_final=True))
        self.assertEqual(calls[-1][:3:2], ("post", "结果"))

    def test_narration(self):
        from hermit_review.progress import narration
        self.assertEqual(narration("这个文件改了排序。\n\n🔍 我逐个确认一下调用方"), "🔍 我逐个确认一下调用方")
        self.assertEqual(narration("<think>📄 想想</think>\n👀 我在看 [A](http://x) 和 @all"), "👀 我在看 A 和 @\u200ball")
        self.assertEqual(narration("🐛 我发现这里有问题"), "")
        self.assertEqual(narration("只有分析，没有话术"), "")
        self.assertEqual(narration("<think>📄 还在想"), "")

    def test_queue_position(self):
        async def scenario():
            queue = ReviewQueue(AsyncMock())
            a, b = Job("p#1", "a" * 40, None), Job("p#2", "b" * 40, None)
            queue.submit(a)
            queue.submit(b)
            return queue.position(a.review_id), queue.position(b.review_id), queue.position("nope")

        self.assertEqual(asyncio.run(scenario()), ((0, 0), (0, 1), None))

    def test_footer_on_review_and_failure(self):
        from hermit_review.logs import review_context
        from hermit_review.pipeline import failure_comment
        body = render_markdown(Review("ok"), "abcdef1234567890", model="glm-4.6", duration_s=192.4,
                               review_id="a1b2c3d4")
        footer = body.rsplit("---", 1)[1]
        for part in ("AI 生成，仅供参考", "abcdef123456", "glm-4.6", "3 分 12 秒", "a1b2c3d4"):
            self.assertIn(part, footer)
        long = render_markdown(Review("ok", [Finding("high", "a.py", 1, "t", "x" * (MAX_COMMENT_CHARS + 100))]),
                               review_id="a1b2c3d4")
        self.assertLessEqual(len(long), MAX_COMMENT_CHARS)
        self.assertTrue(long.rstrip().endswith("`a1b2c3d4`"))
        self.assertIn("`id-1`", failure_comment(RuntimeError(), review_id="id-1"))
        with review_context("id-2", "o/r#1"):
            self.assertIn("`id-2`", failure_comment(RuntimeError()))

    def test_prompt_keeps_braces(self):
        prompt = build_prompt("+ x = {1: 2}")
        self.assertIn("+ x = {1: 2}", prompt)
        self.assertIn('"findings"', prompt)


class QueueTest(unittest.TestCase):
    def test_dedupe_and_supersede(self):
        seen = []

        async def handler(job):
            seen.append(job.head_sha)

        async def scenario():
            q = ReviewQueue(handler)
            self.assertTrue(q.submit(Job("r#1", "aaa", None)))
            self.assertFalse(q.submit(Job("r#1", "aaa", None)))   # 重复，丢弃
            self.assertTrue(q.submit(Job("r#1", "bbb", None)))    # 新提交，旧的会被跳过
            q.start()
            await q.join()
            await q.stop()

        asyncio.run(scenario())
        self.assertEqual(seen, ["bbb"])

    def test_new_commit_cancels_running(self):
        events = []

        async def handler(job):
            events.append(("start", job.head_sha))
            try:
                await asyncio.sleep(0.2 if job.head_sha == "a1" else 0.01)
                events.append(("done", job.head_sha))
            except asyncio.CancelledError:
                events.append(("cancelled", job.head_sha))
                raise

        async def scenario():
            q = ReviewQueue(handler, workers=2)
            q.start()
            q.submit(Job("r#1", "a1", None))
            q.submit(Job("r#2", "b1", None))
            await asyncio.sleep(0.02)
            q.submit(Job("r#1", "a2", None))   # r#1 的旧评审应被立即取消
            await q.join()
            await q.stop()

        asyncio.run(scenario())
        self.assertIn(("cancelled", "a1"), events)
        self.assertNotIn(("done", "a1"), events)
        self.assertIn(("done", "a2"), events)
        self.assertIn(("done", "b1"), events)
        self.assertLess(events.index(("cancelled", "a1")), events.index(("start", "a2")))

    def test_old_redelivery_and_rapid_updates_do_not_interrupt_cleanup(self):
        async def scenario():
            started = asyncio.Event()
            cancelling = asyncio.Event()
            release = asyncio.Event()
            events = []

            async def handler(job):
                if job.head_sha == "a":
                    started.set()
                    try:
                        await asyncio.Future()
                    finally:
                        cancelling.set()
                        await release.wait()
                        events.append("a cleaned")
                else:
                    events.append(job.head_sha)

            q = ReviewQueue(handler, workers=3)
            q.start()
            self.assertTrue(q.submit(Job("r#1", "a", None)))
            await started.wait()
            self.assertTrue(q.submit(Job("r#1", "b", None)))
            await cancelling.wait()
            self.assertFalse(q.submit(Job("r#1", "a", None)))
            self.assertTrue(q.submit(Job("r#1", "c", None)))
            release.set()
            await q.join()
            self.assertFalse(q.submit(Job("r#1", "b", None)))
            await q.stop()
            self.assertEqual(events, ["a cleaned", "c"])

        asyncio.run(asyncio.wait_for(scenario(), 2))

    def test_ordered_rollback_can_return_to_cancelled_head(self):
        async def scenario():
            seen = []

            async def handler(job):
                seen.append(job.head_sha)

            q = ReviewQueue(handler)
            self.assertTrue(q.submit(Job("r#1", "a", None, sequence=1)))
            self.assertTrue(q.submit(Job("r#1", "b", None, sequence=2)))
            self.assertFalse(q.submit(Job("r#1", "a", None, sequence=1)))
            self.assertTrue(q.submit(Job("r#1", "a", None, sequence=3)))
            q.start()
            await q.join()
            await q.stop()
            self.assertEqual(seen, ["a"])

        asyncio.run(scenario())

    def test_stop_cancels_running(self):
        async def handler(job):
            await asyncio.sleep(10)

        async def scenario():
            q = ReviewQueue(handler)
            q.start()
            q.submit(Job("r#1", "a1", None))
            await asyncio.sleep(0.01)
            await asyncio.wait_for(q.stop(), 1)

        asyncio.run(scenario())

    def test_stop_after_handler_swallows_cancellation(self):
        async def scenario():
            started = asyncio.Event()

            async def handler(job):
                started.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    await asyncio.sleep(0)

            q = ReviewQueue(handler, capacity=1)
            self.assertTrue(q.submit(Job("r#1", "a", None)))
            q.start()
            await started.wait()
            with self.assertRaises(asyncio.QueueFull):
                q.submit(Job("r#2", "b", None))
            await q.stop()
            await q.join()
            with self.assertRaises(RuntimeError):
                q.submit(Job("r#3", "c", None))

        asyncio.run(asyncio.wait_for(scenario(), 2))

    def test_review_status_and_async_failure_callback(self):
        async def scenario():
            errors = []

            async def handler(job):
                if job.head_sha == "bad":
                    raise ValueError("test failure")

            async def on_failure(job, error):
                await asyncio.sleep(0)
                errors.append((job.review_id, type(error)))

            q = ReviewQueue(handler, on_failure=on_failure)
            replaced = Job("r#1", "old", None)
            failed = Job("r#1", "bad", None, sequence=2)
            next_job = Job("r#2", "ok", None)
            q.submit(replaced)
            q.submit(failed)
            q.submit(next_job)
            self.assertEqual(q.status(replaced.review_id), "superseded")
            self.assertEqual(q.status(failed.review_id), "queued")
            q.start()
            with self.assertLogs("hermit_review.review_queue", logging.ERROR):
                await q.join()
            self.assertEqual(q.status(failed.review_id), "failed")
            self.assertEqual(q.status(next_job.review_id), "completed")
            self.assertEqual(errors, [(failed.review_id, ValueError)])
            self.assertTrue(q.submit(Job("r#1", "bad", None, sequence=2)))
            await q.stop()

        asyncio.run(scenario())

    def test_failed_review_can_be_resubmitted_and_duplicates_are_logged(self):
        from hermit_review.pipeline import ReviewIncomplete

        async def scenario():
            calls = []

            async def handler(job):
                calls.append(job.head_sha)
                if job.head_sha == "bad" and calls.count("bad") == 1:
                    raise ReviewIncomplete("parse_error")

            q = ReviewQueue(handler)
            q.start()
            self.assertTrue(q.submit(Job("r#1", "bad", None)))
            self.assertTrue(q.submit(Job("r#2", "good", None)))
            with self.assertLogs("hermit_review.review_queue", logging.ERROR):
                await q.join()
            # 失败的提交可以原样再提交；成功过的提交再来就是重复，并且留下日志。
            self.assertTrue(q.submit(Job("r#1", "bad", None)))
            with self.assertLogs("hermit_review.review_queue", logging.INFO) as logs:
                self.assertFalse(q.submit(Job("r#2", "good", None)))
            self.assertTrue(any("重复" in line for line in logs.output))
            await q.join()
            await q.stop()
            self.assertEqual(calls, ["bad", "good", "bad"])

        asyncio.run(scenario())

    def test_logs_carry_review_id(self):
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        handler.addFilter(ReviewContextFilter())
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        logger = logging.getLogger("hermit_review")
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        handler_log = logging.getLogger("hermit_review.test")

        async def handler_fn(job):
            handler_log.info("working on %s", job.head_sha)

        async def scenario():
            q = ReviewQueue(handler_fn)
            q.start()
            q.submit(Job("r#1", "a1", None, review_id="rid00001"))
            q.submit(Job("r#2", "b1", None, review_id="rid00002"))
            await q.join()
            await q.stop()
            return q

        try:
            q = asyncio.run(scenario())
        finally:
            logger.removeHandler(handler)
        lines = stream.getvalue().splitlines()
        self.assertTrue(any("[rid00001 r#1@a1]" in l and "working on a1" in l for l in lines))
        self.assertTrue(any("[rid00002 r#2@b1]" in l and "working on b1" in l for l in lines))
        self.assertFalse(q.is_latest(Job("r#1", "a1", None)))



class LoggingTest(unittest.TestCase):
    def test_setup_is_idempotent_and_reuses_host_handlers(self):
        root = logging.getLogger()
        host = logging.getLogger("uvicorn.error")
        root_handler = logging.StreamHandler(io.StringIO())
        host_handler = logging.StreamHandler(io.StringIO())
        try:
            with patch.object(root, "handlers", [root_handler]), patch.object(root, "setLevel"), \
                    patch.object(host, "handlers", [host_handler]):
                setup_logging()
                setup_logging()
                self.assertEqual(root.handlers, [root_handler])
                for handler in (root_handler, host_handler):
                    self.assertEqual(len(handler.filters), 1)
                    self.assertIsInstance(handler.filters[0], ReviewContextFilter)
        finally:
            root_handler.close()
            host_handler.close()


def make_repo(tmp):
    src = Path(tmp, "src")
    src.mkdir()
    git("init", "-q", "-b", "master", cwd=src)
    Path(src, "a.txt").write_text("one\n")
    git("add", ".", cwd=src)
    git("commit", "-qm", "base", cwd=src)
    git("checkout", "-qb", "feature", cwd=src)
    Path(src, "a.txt").write_text("one\ntwo\n")
    Path(src, ".codebuddy").mkdir()
    Path(src, ".codebuddy", "settings.json").write_text("{}")
    Path(src, "AGENTS.md").write_text("reviewable text")
    Path(src, "nested").mkdir()
    Path(src, "nested", "CodeBuddy.local.md").write_text("reviewable text")
    os.symlink("/etc/hostname", Path(src, "link"))
    git("add", ".", cwd=src)
    git("commit", "-qm", "change", cwd=src)
    first = subprocess.run(["git", "rev-parse", "HEAD"], cwd=src, capture_output=True,
                           text=True, check=True).stdout.strip()
    Path(src, "a.txt").write_text("one\ntwo\nthree\n")
    git("commit", "-qam", "more", cwd=src)
    bare = Path(tmp, "repo.git")
    git("clone", "-q", "--bare", str(src), str(bare), cwd=tmp)
    return bare.as_uri(), first


class WorkspaceTest(unittest.TestCase):
    def test_checkout_and_diff(self):
        with tempfile.TemporaryDirectory() as tmp:
            url, _ = make_repo(tmp)
            ws = asyncio.run(checkout(url, "feature", "master", token="secret",
                                      allow_protocols="file"))
            try:
                self.assertIn("+three", ws.diff)
                self.assertTrue((ws.path / "a.txt").exists())
                config = (ws.path / ".git" / "config").read_text()
                self.assertNotIn("Authorization", config)   # 令牌不落盘
                self.assertFalse((ws.path / ".codebuddy").exists())  # 仓库里的 agent 配置被删掉
                self.assertFalse((ws.path / "AGENTS.md").exists())
                self.assertFalse((ws.path / "nested" / "CodeBuddy.local.md").exists())
                self.assertIn("AGENTS.md", ws.diff)
                self.assertIn("AGENTS.md", ws.changed_files)
                link = ws.path / "link"
                self.assertFalse(link.is_symlink())          # 符号链接变成普通文件
                self.assertEqual(link.read_text(), "/etc/hostname")
            finally:
                ws.cleanup()
            self.assertFalse(ws.path.exists())

    def test_checkout_older_head_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            url, first = make_repo(tmp)
            ws = asyncio.run(checkout(url, "feature", "master", head_sha=first,
                                      allow_protocols="file"))
            try:
                self.assertEqual(ws.head_sha, first)
                self.assertNotIn("+three", ws.diff)
            finally:
                ws.cleanup()

    def test_checkout_fork_and_target_hosted_pr_ref(self):
        with tempfile.TemporaryDirectory() as tmp:
            url, _ = make_repo(tmp)
            origin = Path(tmp, "repo.git")
            fork = Path(tmp, "fork.git")
            git("clone", "-q", "--bare", str(origin), str(fork), cwd=tmp)
            git("update-ref", "refs/pull/1/head", "refs/heads/feature", cwd=origin)
            git("update-ref", "-d", "refs/heads/feature", cwd=origin)
            for source in ({"source_repo_url": fork.as_uri()}, {"source_ref": "refs/pull/1/head"}):
                with self.subTest(source=source):
                    ws = asyncio.run(checkout(url, "feature", "master", allow_protocols="file", **source))
                    try:
                        self.assertIn("+three", ws.diff)
                    finally:
                        ws.cleanup()

    def test_orphan_source_reports_missing_merge_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            url, _ = make_repo(tmp)
            src = Path(tmp, "src")
            git("checkout", "--orphan", "unrelated", cwd=src)
            git("commit", "-qm", "unrelated root", cwd=src)
            git("push", "-q", url, "unrelated", cwd=src)
            with self.assertRaisesRegex(GitError, "没有共同祖先"):
                asyncio.run(checkout(url, "unrelated", "master", allow_protocols="file"))

    def test_rejects_bad_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            url, _ = make_repo(tmp)
            with self.assertRaises(GitError):           # 默认不允许 file 协议
                asyncio.run(checkout(url, "feature", "master", base_dir=tmp))
            with self.assertRaises(GitError):           # 分支名像参数
                asyncio.run(checkout(url, "--upload-pack=touch x", "master",
                                     allow_protocols="file", base_dir=tmp))
            with self.assertRaisesRegex(GitError, "完整的提交 ID"):
                asyncio.run(checkout(url, "feature", "master", head_sha="HEAD", allow_protocols="file"))
            self.assertEqual(list(Path(tmp).glob(WORKSPACE_PREFIX + "*")), [])  # 失败也不留目录

    def test_sweep_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp, WORKSPACE_PREFIX + "old")
            old.mkdir()
            (old / _WORKSPACE_MARKER).write_bytes(_MARKER_CONTENT)
            fresh = Path(tmp, WORKSPACE_PREFIX + "fresh")
            fresh.mkdir()
            (fresh / _WORKSPACE_MARKER).write_bytes(_MARKER_CONTENT)
            other = Path(tmp, WORKSPACE_PREFIX + "keep-me")
            other.mkdir()
            os.utime(other, (0, 0))
            url, _ = make_repo(tmp)
            active = asyncio.run(checkout(url, "feature", "master", base_dir=tmp, allow_protocols="file"))
            try:
                os.utime(old / _WORKSPACE_MARKER, (0, 0))
                os.utime(active.path.parent / _WORKSPACE_MARKER, (0, 0))
                self.assertEqual(sweep_stale(tmp, max_age_hours=1), 1)
                self.assertFalse(old.exists())
                self.assertTrue(fresh.exists() and other.exists() and active.path.exists())
            finally:
                active.cleanup()

    def test_token_only_authorized_on_https_origin(self):
        from hermit_review.workspace import _authorized_origin, _git_env

        for repo_url in ("http://trusted.invalid/repo", "https://other.invalid/repo",
                         "https://user:password@trusted.invalid/repo"):
            with self.subTest(repo_url=repo_url), self.assertRaises(GitError):
                _authorized_origin(repo_url, "https:http", "test-token", "https://trusted.invalid")
        origin = _authorized_origin("https://trusted.invalid/repo", "https", "test-token",
                                    "https://trusted.invalid")
        authenticated = _git_env("https", origin, "user", "test-token")
        self.assertNotIn("test-token", authenticated["GIT_CONFIG_PARAMETERS"])  # 只有 base64 后的头
        def header_for(url):
            return subprocess.run(["git", "config", "--get-urlmatch", "http.extraHeader", url],
                                  env=authenticated, capture_output=True, text=True).stdout
        self.assertTrue(header_for("https://trusted.invalid/project").startswith("Authorization: Basic "))
        self.assertFalse(header_for("https://other.invalid/project"))
        def config(key):
            return subprocess.run(["git", "config", "--get", key], env=authenticated,
                                  capture_output=True, text=True).stdout.strip()
        self.assertEqual(config("http.followRedirects"), "false")
        self.assertEqual(config("credential.helper"), "")
        self.assertFalse(any("Authorization" in value for value in _git_env("").values()))

    def test_http_token_requires_explicit_http_origin(self):
        from hermit_review.workspace import _authorized_origin

        self.assertEqual(_authorized_origin("http://10.0.0.1/group/repo.git", "https:http", "t",
                                            "http://10.0.0.1"), "http://10.0.0.1")
        for repo_url, trusted in (("https://10.0.0.1/repo", "http://10.0.0.1"),
                                  ("http://10.0.0.1/repo", "http://10.0.0.2"),
                                  ("http://10.0.0.1/repo", "http://10.0.0.1/group")):
            with self.subTest(repo_url=repo_url, trusted=trusted), self.assertRaises(GitError):
                _authorized_origin(repo_url, "https:http", "t", trusted)

    def test_large_diff_is_explicitly_partial(self):
        from hermit_review.workspace import _read_pipe

        async def scenario():
            stream = asyncio.StreamReader()
            stream.feed_data(("中" * 40_000).encode())
            stream.feed_eof()
            self.assertEqual(await _read_pipe(stream, 20_000), ("中" * 20_000, True))

        asyncio.run(scenario())
        self.assertIn("仅部分评审", render_markdown(Review("ok"), partial=True))


@unittest.skipUnless(HAS_SDK, "没装 codebuddy-agent-sdk")
class AgentTest(unittest.TestCase):
    def test_guard(self):
        from hermit_review.agent import make_path_guard
        with tempfile.TemporaryDirectory() as tmp:
            denied = []
            guard = make_path_guard(Path(tmp), lambda *a: denied.append(a[0]))

            def check(tool, inp):
                return type(asyncio.run(guard(tool, inp, None))).__name__

            self.assertEqual(check("Read", {"file_path": "a.py"}), "PermissionResultAllow")
            self.assertEqual(check("Read", {"file_path": "/etc/passwd"}), "PermissionResultDeny")
            self.assertEqual(check("Grep", {"path": "../"}), "PermissionResultDeny")
            self.assertEqual(check("Glob", {"pattern": "/root/**"}), "PermissionResultDeny")
            self.assertEqual(check("Bash", {"command": "ls"}), "PermissionResultDeny")
            self.assertEqual(denied, ["Read", "Grep", "Glob", "Bash"])

    def test_missing_or_failed_terminal_message_is_not_success(self):
        from hermit_review.agent import run_review
        from codebuddy_agent_sdk import AssistantMessage, ErrorMessage, TextBlock

        async def scenario(workdir):
            for terminal in ([], [ErrorMessage(error="test failure")]):
                session = FakeSession([AssistantMessage(content=[TextBlock(text='{"findings": []}')], model="test"),
                                       *terminal])
                with patch("hermit_review.agent._review_session", fake_session(session)):
                    run = await run_review(workdir, "review test")
                self.assertTrue(run.is_error)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(Path(tmp)))

    def test_budget_interrupts_and_asks_for_conclusion_in_same_session(self):
        from hermit_review.agent import WRAP_UP_PROMPT, run_review
        from codebuddy_agent_sdk import (AssistantMessage, ResultMessage, TextBlock, ToolResultBlock,
                                         ToolUseBlock, UserMessage)

        def tool_turn(i):
            return [AssistantMessage(content=[ToolUseBlock(id=f"t{i}", name="Read", input={"file_path": "a.py"})],
                                     model="test"),
                    UserMessage(content=[ToolResultBlock(tool_use_id=f"t{i}", content="x")])]

        def result(text, is_error=False):
            return ResultMessage(subtype="error_during_execution" if is_error else "success", duration_ms=1,
                                 duration_api_ms=1, is_error=is_error, num_turns=1, session_id="s", result=text)

        # 第 3 轮还在调工具：打断，打断后的错误结束不算失败；收尾消息之后给出 JSON。
        first = [m for i in range(3) for m in tool_turn(i)] + [result("", is_error=True)]
        final = [AssistantMessage(content=[TextBlock(text='{"summary": "ok", "findings": []}')], model="test"),
                 result('{"summary": "ok", "findings": []}')]
        session = FakeSession(first, final)

        async def scenario(workdir):
            with patch("hermit_review.agent._review_session", fake_session(session)):
                return await run_review(workdir, "review test", max_turns=3)

        with tempfile.TemporaryDirectory() as tmp:
            run = asyncio.run(scenario(Path(tmp)))
        self.assertFalse(run.is_error, run.error)
        self.assertEqual(session.interrupts, 1)
        self.assertEqual(session.sent, [WRAP_UP_PROMPT])
        self.assertIn('"summary": "ok"', run.text)

    def test_unusable_final_answer_gets_one_nudge(self):
        from hermit_review.agent import NUDGE_PROMPT, run_review
        from codebuddy_agent_sdk import AssistantMessage, ResultMessage, TextBlock

        def result(text):
            return ResultMessage(subtype="success", duration_ms=1, duration_api_ms=1, is_error=False,
                                 num_turns=1, session_id="s", result=text)

        stalled = [AssistantMessage(content=[TextBlock(text="现在让我再检查一下")], model="test"),
                   result("现在让我再检查一下")]
        fixed = [AssistantMessage(content=[TextBlock(text="{}")], model="test"), result('{"findings": []}')]

        async def scenario(workdir, session, accept):
            with patch("hermit_review.agent._review_session", fake_session(session)):
                return await run_review(workdir, "review test", accept_final=accept)

        accept = lambda text: text.startswith("{")  # noqa: E731
        with tempfile.TemporaryDirectory() as tmp:
            session = FakeSession(stalled, fixed)
            run = asyncio.run(scenario(Path(tmp), session, accept))
            self.assertEqual(session.sent, [NUDGE_PROMPT])
            self.assertEqual(run.text, '{"findings": []}')
            # 只追问一次：还不合格就原样交给调用方判断（pipeline 会记成 parse_error）。
            session = FakeSession(stalled, stalled, fixed)
            run = asyncio.run(scenario(Path(tmp), session, accept))
            self.assertEqual(len(session.sent), 1)
            self.assertFalse(run.is_error)
            self.assertEqual(run.text, "现在让我再检查一下")
            # 不给 accept_final 就不追问。
            session = FakeSession(stalled, fixed)
            asyncio.run(scenario(Path(tmp), session, None))
            self.assertEqual(session.sent, [])

    def test_transport_closes_when_sdk_startup_is_cancelled(self):

        from hermit_review.agent import run_review
        from codebuddy_agent_sdk import CodeBuddyAgentOptions

        async def scenario(workdir):
            transport = type("Transport", (), {"close": AsyncMock()})()
            ready = asyncio.Event()

            async def start(_prompt):
                ready.set()
                await asyncio.Future()

            client = type("Client", (), {"connect": staticmethod(start), "disconnect": AsyncMock()})()
            with patch("hermit_review.agent.SubprocessTransport", return_value=transport) as make_transport, \
                    patch("hermit_review.agent.CodeBuddySDKClient", return_value=client), \
                    patch.dict(os.environ, {"GIT_TOKEN": "example-test-token"}):
                task = asyncio.create_task(run_review(workdir, "review test", base_options=CodeBuddyAgentOptions()))
                await ready.wait()
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            client.disconnect.assert_awaited_once()
            transport.close.assert_awaited_once()
            opts = make_transport.call_args.kwargs["options"]
            self.assertEqual(opts.env["GIT_TOKEN"], "")
            self.assertEqual(opts.setting_sources, [])
            self.assertIn("PreToolUse", opts.hooks)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(asyncio.wait_for(scenario(Path(tmp)), 2))

    @unittest.skipIf(os.name == "nt", "测试传输使用可执行脚本")
    def test_sdk_subprocess_roundtrip_and_async_step(self):
        from codebuddy_agent_sdk import CodeBuddyAgentOptions
        from hermit_review.agent import run_review

        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp).resolve()
            cli = workdir / "fake-cli"
            cli.write_text("#!/usr/bin/env python3\n" + textwrap.dedent("""
                import json
                import os
                import sys

                def receive():
                    return json.loads(sys.stdin.readline())

                def send(message):
                    print(json.dumps(message), flush=True)

                initialization = receive()
                assert "--strict-mcp-config" in sys.argv
                assert not os.environ.get("GIT_TOKEN")
                callback_id = initialization["request"]["hooks"]["PreToolUse"][0]["hookCallbackIds"][0]
                send({"type": "control_response", "response": {"subtype": "success",
                      "request_id": initialization["request_id"], "response": {}}})
                assert receive()["type"] == "user"
                send({"type": "control_request", "request_id": "read-test",
                      "request": {"subtype": "hook_callback", "callback_id": callback_id,
                                  "input": {"tool_name": "Read", "tool_input": {"file_path": "draft.py"}}}})
                call = receive()["response"]["response"]["hookSpecificOutput"]
                assert call["updatedInput"]["file_path"] == os.path.join(os.getcwd(), "draft.py")
                send({"type": "result", "subtype": "success", "num_turns": 1,
                      "result": json.dumps({"summary": "ok", "findings": []}), "is_error": False})
                sys.stdin.read()
            """), encoding="utf-8")
            cli.chmod(0o700)
            observed = []

            async def on_step(step):
                await asyncio.sleep(0)
                observed.append(step["kind"])

            with patch.dict(os.environ, {"GIT_TOKEN": "test-token"}):
                run = asyncio.run(run_review(workdir, "Synthetic review", timeout=5,
                                             base_options=CodeBuddyAgentOptions(codebuddy_code_path=cli),
                                             on_step=on_step))
            self.assertFalse(run.is_error)
            self.assertEqual(parse_review(run.text).summary, "ok")
            self.assertEqual(observed, ["result"])

    def test_pipeline_keeps_patch_out_of_prompt_and_does_not_publish_failures(self):
        from hermit_review.agent import AgentRun
        from hermit_review import review_pull_request, PullRequest, Workspace
        from codebuddy_agent_sdk import CodeBuddyAgentOptions

        async def scenario(workdir):
            config = CodeBuddyAgentOptions(thinking={"type": "disabled"})
            async def review(path, prompt, *, base_options, **_):
                self.assertIs(base_options, config)
                self.assertNotIn("PATCH_PAYLOAD", prompt)
                self.assertEqual(next(path.glob("hermit-diff-*.patch")).read_text(), "PATCH_PAYLOAD")
                return AgentRun(text='{"summary": "PRIVATE_RAW", "findings": []}', is_error=True)

            ws = Workspace(workdir, "abc", "def", "PATCH_PAYLOAD", False)
            pr = PullRequest("test#1", "1", "https://example.invalid/test", "head", "base")
            with patch("hermit_review.pipeline.checkout", AsyncMock(return_value=ws)), \
                    patch("hermit_review.agent.run_review", review):
                outcome = await review_pull_request(pr, base_options=config)
            self.assertIsNone(outcome.review)
            self.assertNotIn("PRIVATE_RAW", outcome.markdown)

        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp, "workspace")
            workdir.mkdir()
            asyncio.run(scenario(workdir))

    def test_pipeline_passes_pr_title_and_description_through_a_file(self):
        from hermit_review.agent import AgentRun
        from hermit_review import review_pull_request, PullRequest, Workspace

        async def scenario(workdir):
            async def review(path, prompt, **_):
                self.assertNotIn("TITLE_PAYLOAD", prompt)
                self.assertNotIn("BODY_PAYLOAD", prompt)
                info = next(path.glob("hermit-pr-*.md"))
                self.assertIn(info.name, prompt)
                self.assertIn("TITLE_PAYLOAD", info.read_text())
                self.assertIn("BODY_PAYLOAD", info.read_text())
                return AgentRun(text='{"summary": "ok", "findings": []}')

            ws = Workspace(workdir, "abc", "def", "PATCH_PAYLOAD", False)
            pr = PullRequest("test#1", "1", "https://example.invalid/test", "head", "base",
                             title="TITLE_PAYLOAD", description="BODY_PAYLOAD")
            with patch("hermit_review.pipeline.checkout", AsyncMock(return_value=ws)), \
                    patch("hermit_review.agent.run_review", review):
                outcome = await review_pull_request(pr)
            self.assertIsNotNone(outcome.review)

        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp, "workspace")
            workdir.mkdir()
            asyncio.run(scenario(workdir))

    def test_pipeline_reports_unfinished_when_agent_times_out(self):
        from hermit_review import review_pull_request, PullRequest, Workspace

        async def scenario(workdir):
            async def review(*_args, **_kwargs):
                raise asyncio.TimeoutError

            ws = Workspace(workdir, "abc", "def", "PATCH_PAYLOAD", False)
            pr = PullRequest("test#1", "1", "https://example.invalid/test", "head", "base")
            with patch("hermit_review.pipeline.checkout", AsyncMock(return_value=ws)), \
                    patch("hermit_review.agent.run_review", review):
                outcome = await review_pull_request(pr)
            self.assertIsNone(outcome.review)
            self.assertIn("未完成", outcome.markdown)

        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp, "workspace")
            workdir.mkdir()
            asyncio.run(scenario(workdir))

    def test_failure_reasons_are_recorded_and_logged(self):
        from hermit_review.agent import run_review
        from codebuddy_agent_sdk import AssistantMessage, ErrorMessage, ResultMessage, TextBlock

        failed_result = ResultMessage(subtype="error_during_execution", duration_ms=1, duration_api_ms=1,
                                      is_error=True, num_turns=1, session_id="s", errors=["upstream 500: boom"])
        cases = [([], "no_result", None), ([ErrorMessage(error="socket closed")], "stream_error", "socket closed"),
                 ([failed_result], "cli_error:error_during_execution", "upstream 500: boom")]

        async def scenario(workdir):
            for terminal, reason, detail in cases:
                session = FakeSession([AssistantMessage(content=[TextBlock(text='{"findings": []}')], model="test"),
                                       *terminal])
                with patch("hermit_review.agent._review_session", fake_session(session)), \
                        self.assertLogs("hermit_review.agent", logging.INFO) as logs:
                    run = await run_review(workdir, "review test")
                self.assertTrue(run.is_error)
                self.assertEqual(run.error, reason)
                if detail:
                    self.assertTrue(any(detail in line for line in logs.output), logs.output)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(Path(tmp)))

    def _run_pipeline(self, results, **kwargs):
        """results 依次是每次 run_review 的返回值（AgentRun）或要抛的异常。返回 (outcome, 调用次数, 日志)。"""
        from hermit_review import review_pull_request, PullRequest, Workspace

        calls = []

        async def review(*_args, **_kwargs):
            result = results[len(calls)]
            calls.append(result)
            if isinstance(result, BaseException):
                raise result
            return result

        async def scenario(workdir):
            ws = Workspace(workdir, "abc", "def", "PATCH_PAYLOAD", False)
            pr = PullRequest("test#1", "1", "https://example.invalid/test", "head", "base")
            with patch("hermit_review.pipeline.checkout", AsyncMock(return_value=ws)), \
                    patch("hermit_review.agent.run_review", review), \
                    self.assertLogs("hermit_review.pipeline", logging.INFO) as logs:
                outcome = await review_pull_request(pr, **kwargs)
            return outcome, logs.output

        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp, "workspace")
            workdir.mkdir()
            outcome, logs = asyncio.run(scenario(workdir))
        return outcome, len(calls), logs

    def test_pipeline_retries_agent_error_once(self):
        from hermit_review.agent import AgentRun
        ok = AgentRun(text='{"summary": "ok", "findings": []}')
        outcome, calls, logs = self._run_pipeline([AgentRun(text="", is_error=True, error="stream_error"), ok])
        self.assertEqual(calls, 2)
        self.assertIsNotNone(outcome.review)
        self.assertIsNone(outcome.error)
        self.assertEqual(outcome.attempts, 2)
        self.assertTrue(any("stream_error" in line for line in logs))

    def test_pipeline_retries_unparseable_output_and_logs_why(self):
        from hermit_review.agent import AgentRun
        bad = AgentRun(text="我觉得这个 PR 挺好的")
        outcome, calls, logs = self._run_pipeline([bad, bad])
        self.assertEqual(calls, 2)
        self.assertIsNone(outcome.review)
        self.assertEqual(outcome.error, "parse_error")
        self.assertIn("格式不对", outcome.markdown)
        self.assertTrue(any("输出解析失败" in line and "挺好的" in line for line in logs))

    def test_pipeline_does_not_retry_timeouts_or_turn_limits(self):
        from hermit_review.agent import AgentRun
        ok = AgentRun(text='{"summary": "ok", "findings": []}')
        outcome, calls, _ = self._run_pipeline([asyncio.TimeoutError(), ok])
        self.assertEqual((calls, outcome.error), (1, "timeout"))
        self.assertIn("评审超时", outcome.markdown)
        outcome, calls, _ = self._run_pipeline([AgentRun(text="", is_error=True, error="turn_limit"), ok])
        self.assertEqual((calls, outcome.error), (1, "turn_limit"))
        outcome, calls, _ = self._run_pipeline([AgentRun(text="", is_error=True, error="stream_error"), ok],
                                               attempts=1)
        self.assertEqual((calls, outcome.error), (1, "stream_error"))


if __name__ == "__main__":
    unittest.main()
