"""不需要模型、不需要联网的测试：python -m unittest discover -s tests"""

import asyncio
import io
import json
import logging
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hermit_review.logs import LOG_FORMAT, ReviewContextFilter  # noqa: E402
from hermit_review.prompt import build_prompt  # noqa: E402
from hermit_review.result import MAX_COMMENT_CHARS, Finding, Review, parse_review, render_markdown  # noqa: E402
from hermit_review.review_queue import Job, ReviewQueue  # noqa: E402
from hermit_review.workspace import WORKSPACE_PREFIX, _MARKER_CONTENT, _WORKSPACE_MARKER, GitError, checkout, sweep_stale  # noqa: E402

try:
    import codebuddy_agent_sdk  # noqa: F401
    HAS_SDK = True
except ImportError:
    HAS_SDK = False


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
        self.assertLessEqual(len(body), MAX_COMMENT_CHARS + 50)
        self.assertIn("已截断", body)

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
        self.assertIn("http.https://trusted.invalid/.extraHeader", authenticated.values())
        self.assertEqual(authenticated["GIT_CONFIG_VALUE_0"], "false")
        self.assertFalse(any("Authorization" in value for value in _git_env("").values()))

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
                async def messages():
                    yield AssistantMessage(content=[TextBlock(text='{"findings": []}')], model="test")
                    for message in terminal:
                        yield message

                @asynccontextmanager
                async def stream(*_):
                    yield messages()

                with patch("hermit_review.agent._review_messages", stream):
                    run = await run_review(workdir, "review test")
                self.assertTrue(run.is_error)

        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(scenario(Path(tmp)))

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

    def test_pipeline_keeps_patch_out_of_prompt_and_does_not_publish_failures(self):
        from hermit_review.agent import AgentRun
        from hermit_review.pipeline import review_pull_request
        from hermit_review.platforms.base import PullRequest
        from hermit_review.workspace import Workspace

        async def scenario(workdir):
            async def review(path, prompt, **_):
                self.assertNotIn("PATCH_PAYLOAD", prompt)
                self.assertEqual(next(path.glob("hermit-diff-*.patch")).read_text(), "PATCH_PAYLOAD")
                return AgentRun(text='{"summary": "PRIVATE_RAW", "findings": []}', is_error=True)

            ws = Workspace(workdir, "abc", "def", "PATCH_PAYLOAD", False)
            pr = PullRequest("test#1", "1", "https://example.invalid/test", "head", "base")
            with patch("hermit_review.pipeline.checkout", AsyncMock(return_value=ws)), \
                    patch("hermit_review.agent.run_review", review):
                outcome = await review_pull_request(pr)
            self.assertIsNone(outcome.review)
            self.assertNotIn("PRIVATE_RAW", outcome.markdown)

        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp, "workspace")
            workdir.mkdir()
            asyncio.run(scenario(workdir))



if __name__ == "__main__":
    unittest.main()
