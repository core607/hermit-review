"""Gitee 适配（待实现）。

TODO：
- parse_event：Gitee PR webhook（action 为 open / update 时评审），取 pull_request 的编号、
  head/base 的分支和 sha、仓库 clone 地址；校验 webhook 密码或签名。
- post_comment：v5 `POST /api/v5/repos/{owner}/{repo}/pulls/{number}/comments`，
  或 v8 企业版接口；api_base 可配置，以支持私有化部署。
- 字段以真实 payload 为准，测试数据放 tests/fixtures/。
"""

from __future__ import annotations

from typing import Mapping

from .base import PullRequest


class GiteePlatform:
    def __init__(self, api_base: str, token: str, webhook_secret: str | None = None):
        self.api_base = api_base.rstrip("/")
        self.token = token
        self.webhook_secret = webhook_secret

    def parse_event(self, payload: dict, headers: Mapping[str, str], *,
                    raw_body: bytes | None = None) -> PullRequest | None:
        raise NotImplementedError

    async def post_comment(self, pr: PullRequest, body: str) -> None:
        raise NotImplementedError
