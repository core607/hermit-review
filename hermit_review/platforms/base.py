"""平台适配的接口：解析 webhook、发评论。各平台（Gitee/GitHub/GitLab/私有化部署）各实现一份。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class PullRequest:
    key: str              # 唯一标识，例如 "owner/repo#12"，用于去重
    number: str           # 平台上用来调接口的 PR 编号/id
    repo_url: str         # git clone 用的地址
    source_branch: str
    target_branch: str
    head_sha: str | None = None
    title: str = ""


class Platform(Protocol):
    def parse_event(self, payload: dict, headers: dict[str, str]) -> PullRequest | None:
        """返回需要评审的 PR；不需要处理的事件（关闭、合并、评论……）返回 None。
        需要校验 webhook 签名的话也在这里做，失败时抛异常。"""
        ...

    async def post_comment(self, pr: PullRequest, body: str) -> None:
        """把评审结果发成 PR 评论。"""
        ...
