"""本地手动评审一个 PR，结果打印出来，不发评论。

用法：
    set GIT_USERNAME=你的用户名
    set GIT_TOKEN=你的令牌
    set GIT_TRUSTED_ORIGIN=https://git.example.com
    set PR_TITLE=PR 标题（可选）
    set PR_BODY=PR 描述（可选）
    python examples/review_once.py <仓库 clone 地址> <源分支> <目标分支> [模型 id]

需要：git、pip install codebuddy-agent-sdk，并配好 CodeBuddy 的模型（models.json + CODEBUDDY_API_KEY）。
"""

import asyncio
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hermit_review.logs import setup_logging  # noqa: E402
from hermit_review.pipeline import review_pull_request  # noqa: E402
from hermit_review.platforms.base import PullRequest  # noqa: E402


async def main() -> None:
    repo_url, source, target = sys.argv[1:4]
    model = sys.argv[4] if len(sys.argv) > 4 else None
    pr = PullRequest(key=f"manual#{source}", number="", repo_url=repo_url,
                     source_branch=source, target_branch=target,
                     title=os.getenv("PR_TITLE", ""), description=os.getenv("PR_BODY", ""))
    outcome = await review_pull_request(pr, git_username=os.getenv("GIT_USERNAME"),
                                        git_token=os.getenv("GIT_TOKEN"), model=model,
                                        trusted_git_origin=os.getenv("GIT_TRUSTED_ORIGIN"))
    print(f"\n用时 {outcome.duration_s}s，调用工具 {outcome.tool_calls} 次\n")
    print(outcome.markdown)
    if outcome.review is None:
        raise SystemExit(1)


if __name__ == "__main__":
    # 想看工具结果全文、CLI 自己的输出，把 INFO 换成 DEBUG
    setup_logging(logging.INFO)
    asyncio.run(main())
