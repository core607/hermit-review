"""不需要模型、不需要联网的测试：python -m unittest discover -s tests"""

import asyncio
import io
import logging
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hermit_review.logs import LOG_FORMAT, ReviewContextFilter  # noqa: E402
from hermit_review.prompt import build_prompt  # noqa: E402
from hermit_review.result import MAX_COMMENT_CHARS, Finding, Review, parse_review, render_markdown  # noqa: E402
from hermit_review.review_queue import Job, ReviewQueue  # noqa: E402
from hermit_review.workspace import WORKSPACE_PREFIX, GitError, checkout, sweep_stale  # noqa: E402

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
        self.assertEqual(q._latest, {})   # 跑完就不再记着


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

    def test_rejects_bad_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            url, _ = make_repo(tmp)
            with self.assertRaises(GitError):           # 默认不允许 file 协议
                asyncio.run(checkout(url, "feature", "master", base_dir=tmp))
            with self.assertRaises(GitError):           # 分支名像参数
                asyncio.run(checkout(url, "--upload-pack=touch x", "master",
                                     allow_protocols="file", base_dir=tmp))
            self.assertEqual(list(Path(tmp).glob(WORKSPACE_PREFIX + "*")), [])  # 失败也不留目录

    def test_sweep_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp, WORKSPACE_PREFIX + "old")
            old.mkdir()
            os.utime(old, (0, 0))
            fresh = Path(tmp, WORKSPACE_PREFIX + "fresh")
            fresh.mkdir()
            other = Path(tmp, "keep-me")
            other.mkdir()
            os.utime(other, (0, 0))
            self.assertEqual(sweep_stale(tmp, max_age_hours=1), 1)
            self.assertFalse(old.exists())
            self.assertTrue(fresh.exists() and other.exists())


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


if __name__ == "__main__":
    unittest.main()
