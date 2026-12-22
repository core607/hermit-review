"""进度评论：只用假的发评论函数，不连平台。"""
import asyncio
from datetime import datetime
from unittest.mock import AsyncMock, Mock

from hermit_review import Job, PullRequest, ReviewQueue
from hermit_review.progress import ProgressBoard, blob_url, narration, plain_bmp


def make_job(sha="b" * 40):
    pr = PullRequest(key="team/demo#6", number="6", repo_url="http://git.example/team/demo.git",
                     source_branch="feature/login", target_branch="master", head_sha=sha)
    return Job(pr.key, sha, pr)


def make_board(post, update, *, queue=None, clock=lambda: 0.0):
    return ProgressBoard(post, update, queue=queue, min_gap=0, clock=clock,
                         now=lambda tz: datetime(2026, 12, 16, 10, 30, tzinfo=tz))


def test_同一个提交重复推送只评一次():
    async def handler(job):
        pass

    async def run():
        queue = ReviewQueue(handler)
        job = make_job()
        first = queue.submit(job)
        again = queue.submit(Job(job.pr_key, job.head_sha, job.payload))
        return first, again

    assert asyncio.run(run()) == (True, False)


def test_进度评论的步骤清单():
    clock = [0.0]
    posted = []

    async def post(job, body):
        posted.append(body)
        return 1

    async def update(job, comment_id, body):
        posted.append(body)

    async def run():
        board = make_board(post, update, clock=lambda: clock[0])
        progress = board.begin(make_job())
        progress.on_step({"kind": "workspace", "root": "/w", "files": ["src/A.py", "src/B.py"]})
        progress.on_step({"kind": "tool_call", "turn": 1, "tool": "Read", "input": {"file_path": "/w/hermit-diff-1.patch"}})
        progress.on_step({"kind": "tool_call", "turn": 2, "tool": "Read", "input": {"file_path": "/w/src/A.py"}})
        progress.on_step({"kind": "tool_call", "turn": 3, "tool": "Grep", "input": {"pattern": "login"}})
        clock[0] = 200  # 超过 90 秒没动静，算在长考
        body = progress.render()
        await progress.finish("评审结果")
        return body

    body = asyncio.run(run())
    assert "- [x] 拉取代码" in body
    assert "- [x] 读 PR 和补丁 · 改了 2 个文件" in body
    assert "- [x] 读改动的代码 · 1 个文件" in body
    assert "- [ ] **查影响范围** · 搜索 1 次" in body
    assert "这一轮已想了 3.3 分钟" in body
    assert posted[-1].startswith("评审结果")  # 结束时评论改成了结果


def test_评论里不发4字节字符():
    assert plain_bmp("👍好的🔍 ▰▱ :eyes:") == "好的 ▰▱ :eyes:"


def test_排队评论区分前方评审中和等待中的PR():
    async def run():
        job = make_job()
        queue = Mock(spec=ReviewQueue)
        queue.position.return_value = (2, 1)
        post = AsyncMock(return_value=11)
        board = make_board(post, AsyncMock(), queue=queue)
        await board.enqueued(job)
        queue.position.assert_called_once_with(job.review_id)
        assert "前面还有 3 个 PR（2 个评审中，1 个等待中）" in post.await_args.args[1]

    asyncio.run(run())


def test_同一PR新提交入队时旧排队评论改为已取消():
    async def run():
        old, new = make_job("a" * 40), make_job("b" * 40)
        post = AsyncMock(side_effect=[11, 12])
        updated = asyncio.Event()
        update = AsyncMock(side_effect=lambda job, comment_id, body: updated.set())
        board = make_board(post, update)
        await board.enqueued(old)
        await board.enqueued(new)
        # 旧评论由后台任务改写，等到实际收到更新再检查。
        await asyncio.wait_for(updated.wait(), timeout=2)
        job, comment_id, body = update.await_args.args
        assert (job, comment_id) == (old, 11)
        assert "已取消" in body
        assert post.await_args.args[0] == new
        assert "排队中" in post.await_args.args[1]

    asyncio.run(run())


def test_评审失败时即使读过文件也不附加足迹():
    async def run():
        job = make_job()
        update = AsyncMock()
        board = make_board(AsyncMock(return_value=11), update)
        await board.enqueued(job)
        progress = board.begin(job)
        progress.on_step({"kind": "tool_call", "tool": "Read", "input": {"file_path": "login.py"}})
        await progress.finish("评审失败", footprint=False)
        update.assert_awaited_with(job, 11, "评审失败")

    asyncio.run(run())


def test_评审成功时足迹插在脚标之前():
    async def run():
        job = make_job()
        update = AsyncMock()
        board = make_board(AsyncMock(return_value=11), update)
        await board.enqueued(job)
        progress = board.begin(job)
        progress.on_step({"kind": "tool_call", "tool": "Grep", "input": {"pattern": "login"}})
        await progress.finish("评审结果\n\n---\n\n评审 ID `abc`\n")
        body = update.await_args.args[2]
        assert "评审足迹：搜索 1 次" in body
        assert body.endswith("\n---\n\n评审 ID `abc`\n")

    asyncio.run(run())


def test_改写评论失败时另发一条完整的评审结果():
    async def run():
        job = make_job()
        post = AsyncMock(side_effect=[11, 12])
        update = AsyncMock(side_effect=RuntimeError("无法修改评论"))
        board = make_board(post, update)
        await board.enqueued(job)
        await board.begin(job).finish("评审结果")
        update.assert_awaited_with(job, 11, "评审结果")
        assert post.await_count == 2
        post.assert_awaited_with(job, "评审结果")

    asyncio.run(run())


def test_从最近一次工具调用起超过90秒才显示长考时长():
    async def run():
        clock = [0.0]
        board = make_board(AsyncMock(return_value=11), AsyncMock(), clock=lambda: clock[0])
        progress = board.begin(make_job())
        clock[0] = 60
        progress.on_step({"kind": "tool_call", "tool": "Grep", "input": {"pattern": "login"}})
        clock[0] = 150
        assert "这一轮已想了" not in progress.render()
        clock[0] = 180
        assert "这一轮已想了 2.0 分钟" in progress.render()
        await progress.finish("评审结果")

    asyncio.run(run())


def test_查影响范围时回读改动文件不会让清单倒退():
    async def run():
        board = make_board(AsyncMock(return_value=11), AsyncMock())
        progress = board.begin(make_job())
        progress.on_step({"kind": "workspace", "root": "/w", "files": ["login.py"]})
        read = {"kind": "tool_call", "tool": "Read", "input": {"file_path": "/w/login.py"}}
        progress.on_step(read)
        progress.on_step({"kind": "tool_call", "tool": "Grep", "input": {"pattern": "login"}})
        progress.on_step(read)
        checklist = progress.checklist()
        assert "- [x] 读改动的代码 · 1 个文件" in checklist
        assert "- [ ] **查影响范围**" in checklist
        await progress.finish("评审结果")

    asyncio.run(run())


def test_旁白不提前公布发现的缺陷():
    assert narration("🔍 我发现这里有一个 BUG") == ""


def test_旁白只展示思考结束后的动作():
    assert narration("<think>🔍 这里有风险</think>📄 我在看登录流程") == "📄 我在看登录流程"


def test_文件链接去掉账号密码并编码路径中的特殊字符():
    job = make_job()
    job.payload.repo_url = "https://user:fake@git.example/team/demo.git"
    assert blob_url(job, "src/a #1.py") == (
        f"https://git.example/team/demo/blob/{job.head_sha}/src/a%20%231.py"
    )


def test_SSH克隆地址不生成文件链接():
    job = make_job()
    job.payload.repo_url = "git@git.example:team/demo.git"
    assert blob_url(job, "src/login.py") is None


def test_配置模型从排队到长考都可见():
    async def run():
        post = AsyncMock(return_value=1)
        board = ProgressBoard(post, AsyncMock(), min_gap=0, model="deepseek-test", clock=lambda: 0)
        job = make_job()
        await board.enqueued(job)
        label = "配置模型：`deepseek-test`"
        assert label in post.await_args.args[1]
        progress = board.begin(job)
        assert label in progress.render()
        progress.on_step({"kind": "workspace", "root": "/w", "files": []})
        board.clock = lambda: 200
        assert label in progress.render()
        await progress.finish("完成")
        assert "配置模型" not in make_board(post, AsyncMock()).queue_text(job)

    asyncio.run(run())
