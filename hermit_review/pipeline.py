"""评审一个 PR 的完整流程：拉仓库 → 算 diff → 跑 agent → 解析 → 排版。不负责发评论。"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TYPE_CHECKING

from .logs import current_context, new_review_id, review_context
from .platforms.base import PullRequest
from .prompt import DEFAULT_PROMPT, build_prompt
from .result import Review, parse_review, render_markdown
from .workspace import DEFAULT_PROTOCOLS, checkout

if TYPE_CHECKING:
    from codebuddy_agent_sdk import CodeBuddyAgentOptions
    from .agent import StepCallback

log = logging.getLogger(__name__)


@dataclass
class ReviewOutcome:
    head_sha: str
    review: Review | None
    markdown: str
    raw_text: str = field(repr=False)
    tool_calls: int
    duration_s: float = 0.0
    steps: list[dict[str, Any]] = field(default_factory=list, repr=False)  # 仅供诊断，勿直接发布


async def review_pull_request(pr: PullRequest, *, git_username: str | None = None,
                              git_token: str | None = None, model: str | None = None,
                              prompt_template: str = DEFAULT_PROMPT, max_turns: int = 40,
                              timeout: float = 900, work_dir: str | None = None,
                              git_timeout: float = 300,
                              allow_protocols: str = DEFAULT_PROTOCOLS, trusted_git_origin: str | None = None,
                              base_options: CodeBuddyAgentOptions | None = None,
                              on_step: StepCallback | None = None, review_id: str | None = None) -> ReviewOutcome:
    """review_id：日志里的评审 ID。在 ReviewQueue 里跑时已经带上了，不用传；单独调用时不传会自动生成。"""
    from .agent import AgentRun, run_review  # 延迟导入：没装 SDK 时，其余模块照样能用、能测

    ctx = contextlib.nullcontext()
    if review_id or current_context() == "-":
        ctx = review_context(review_id or new_review_id(), pr.key, pr.head_sha or "")
    with ctx:
        started = time.monotonic()
        log.info("开始评审 %s：%s -> %s", pr.key, pr.source_branch, pr.target_branch)
        ws = await checkout(pr.repo_url, pr.source_branch, pr.target_branch, head_sha=pr.head_sha,
                            username=git_username, token=git_token, base_dir=work_dir,
                            allow_protocols=allow_protocols, trusted_git_origin=trusted_git_origin,
                            source_repo_url=pr.source_repo_url, source_ref=pr.source_ref,
                            git_timeout=git_timeout)
        try:
            # CLI 会预处理用户消息；只有工具结果可以包含不可信的 diff。
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=ws.path,
                                             prefix="hermit-diff-", suffix=".patch", delete=False) as patch:
                patch.write(ws.diff)
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=ws.path,
                                             prefix="hermit-files-", suffix=".txt", delete=False) as manifest:
                manifest.write(ws.changed_files)
            entry = f"请用 Read 分段读取 {Path(patch.name).name}（补丁）和 {Path(manifest.name).name}（变更文件）"
            if pr.title.strip() or pr.description.strip():
                # 标题和描述是作者写的，同补丁一样只经工具结果交给模型。
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=ws.path,
                                                 prefix="hermit-pr-", suffix=".md", delete=False) as info:
                    info.write(f"标题：{pr.title.strip()}\n\n描述：\n{pr.description.strip() or '（无）'}\n")
                entry = f"先读 {Path(info.name).name}（PR 标题和描述），再" + entry[1:]
            prompt = build_prompt(
                entry,
                ws.diff_truncated or ws.manifest_truncated, prompt_template,
            )
            try:
                run = await run_review(ws.path, prompt, model=model, max_turns=max_turns,
                                       timeout=timeout, base_options=base_options, on_step=on_step)
            except asyncio.TimeoutError:
                run = AgentRun(text="", is_error=True)  # 超时按未完成处理，不让整个脚本崩掉
        finally:
            ws.cleanup()

        try:
            if run.is_error:
                raise ValueError("模型未成功完成评审")
            review = parse_review(run.text)
            markdown = render_markdown(review, ws.head_sha, partial=ws.diff_truncated or ws.manifest_truncated)
            log.info("解析完成：%d 个问题（%s）", len(review.findings),
                     ", ".join(f"{f.severity}:{f.file}" for f in review.findings) or "无")
        except ValueError as exc:
            log.warning("评审未完成：%s", type(exc).__name__)
            review, markdown = None, "AI 评审未完成，无法给出结论。请重试。"
        duration = round(time.monotonic() - started, 2)
        log.info("评审结束，总用时 %.1fs", duration)
        return ReviewOutcome(head_sha=ws.head_sha, review=review, markdown=markdown,
                             raw_text=run.text, tool_calls=len(run.tool_calls),
                             duration_s=duration, steps=run.steps)
