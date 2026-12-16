"""进度评论：只用假的发评论函数，不连平台。"""
import asyncio

from app.review_agent import Job, PullRequest, ReviewQueue
from app.review_agent.progress import ProgressBoard, plain_bmp


def make_job(sha="b" * 40):
    pr = PullRequest(key="team/demo#6", number="6", repo_url="http://git.example/team/demo.git",
                     source_branch="feature/login", target_branch="master", head_sha=sha)
    return Job(pr.key, sha, pr)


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
        board = ProgressBoard(post, update, interval=3600, min_gap=0, clock=lambda: clock[0])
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
    assert plain_bmp("好的👍") == "好的"
