"""评审一个 PR 的完整流程：拉仓库 → 算 diff → 跑 agent → 解析 → 排版。不负责发评论。"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TYPE_CHECKING

from .logs import current_context, new_review_id, review_context
from .platforms.base import PullRequest
from .prompt import DEFAULT_PROMPT, build_prompt
from .result import SEVERITY_ORDER, Finding, Review, parse_final, render_markdown
from .tools import FILES_DIR, ReviewSession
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
            # 补丁和文件清单只经工具结果交给模型（CLI 会预处理用户消息），按文件分段读。
            session = ReviewSession(ws.diff, ws.changed_files, patch_truncated=ws.diff_truncated,
                                    manifest_truncated=ws.manifest_truncated)
            files = session.write_files(ws.path)
            entry = f"请先用 Read 读 {files}（改动文件清单，列出了每个文件对应的补丁文件），再逐个读取补丁"
            if pr.title.strip() or pr.description.strip():
                # 标题和描述是作者写的，同补丁一样只经工具结果交给模型。
                info = f"{FILES_DIR}/pr.md"
                (ws.path / info).write_text(
                    f"标题：{pr.title.strip()}\n\n描述：\n{pr.description.strip() or '（无）'}\n", encoding="utf-8")
                entry = f"先用 Read 读 {info}（PR 标题和描述），再读 " + entry[len("请先用 Read 读 "):]
            prompt = build_prompt(entry, ws.diff_truncated or ws.manifest_truncated, prompt_template)
            try:
                run = await run_review(ws.path, prompt, model=model, max_turns=max_turns,
                                       timeout=timeout, base_options=base_options, on_step=on_step,
                                       session=session)
            except asyncio.TimeoutError:
                # 超时也不丢清单：已经记下的问题照常出报告，标明没有正常结束。
                run = AgentRun(text="", is_error=True)
        finally:
            ws.cleanup()

        final = parse_final(run.text) if run.text else Review(summary="")
        findings = [Finding(e.severity, e.file, e.line, e.title, e.detail, e.suggestion) for e in session.active()]
        recorded = {(f.file, f.line, f.title) for f in findings}
        # 模型没按要求用工具、直接写进最终 JSON 的，也收下。
        findings += [f for f in final.findings if (f.file, f.line, f.title) not in recorded]
        findings.sort(key=lambda f: SEVERITY_ORDER[f.severity])
        retracted = [e for e in session.entries if e.retracted_reason is not None]
        if run.is_error and not findings:
            log.warning("评审未完成：模型没有正常结束，清单里没有有效问题（共记录 %d 条，撤回 %d 条）",
                        len(session.entries), len(retracted))
            review, markdown = None, "AI 评审未完成，无法给出结论。请重试。"
        else:
            summary = final.summary
            if run.is_error:
                summary = "评审没有正常结束，以下是过程中已经记录的问题。" + (f"\n\n{summary}" if summary else "")
            review = Review(summary=summary, findings=findings)
            markdown = render_markdown(review, ws.head_sha, partial=ws.diff_truncated or ws.manifest_truncated)
            log.info("评审完成：%d 个问题（%s），撤回 %d 条", len(findings),
                     ", ".join(f"{f.severity}:{f.file}" for f in findings) or "无", len(retracted))
            for entry in retracted:
                log.info("已撤回 %s %s：%s", entry.id, entry.title, (entry.retracted_reason or "")[:300])
        duration = round(time.monotonic() - started, 2)
        log.info("评审结束，总用时 %.1fs", duration)
        return ReviewOutcome(head_sha=ws.head_sha, review=review, markdown=markdown,
                             raw_text=run.text, tool_calls=len(run.tool_calls),
                             duration_s=duration, steps=run.steps)
