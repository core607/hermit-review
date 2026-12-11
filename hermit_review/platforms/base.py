"""平台适配的接口：解析 webhook、发评论。各平台（Gitee/GitHub/GitLab/私有化部署）各实现一份。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol


@dataclass
class PullRequest:
    key: str              # 唯一标识，例如 "owner/repo#12"，用于去重
    number: str           # 平台上用来调接口的 PR 编号/id
    repo_url: str         # 目标仓库的 clone URL
    source_branch: str
    target_branch: str
    head_sha: str | None = None
    title: str = ""
    source_repo_url: str | None = None  # 跨仓 Fork；空值表示从目标仓抓取
    source_ref: str | None = None       # 可用目标仓暴露的 PR 引用，必须是完整 refs/...
    description: str = ""               # PR 描述；和标题一起写成文件交给模型，不进提示词


class Platform(Protocol):
    def parse_event(self, payload: dict, headers: Mapping[str, str], *,
                    raw_body: bytes | None = None) -> PullRequest | None:
        """返回需要评审的 PR；不需要处理的事件（关闭、合并、评论……）返回 None。
        headers 的名称按不区分大小写处理。签名覆盖请求体的平台必须验证原始\n        raw_body 字节；没有提供或验证失败应抛异常，不可将 payload 重新编码替代。"""
        ...

    async def post_comment(self, pr: PullRequest, body: str) -> None:
        """把评审结果发成 PR 评论。"""
        ...
