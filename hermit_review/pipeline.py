"""评审一个 PR 的完整流程：拉仓库 → 算 diff → 跑 agent → 解析 → 排版。不负责发评论。"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TYPE_CHECKING

from .logs import current_context, current_review_id, new_review_id, review_context
from .platforms.base import PullRequest
from .progress import changed_paths
from .prompt import DEFAULT_PROMPT, build_prompt
from .result import Review, parse_review, render_footer, render_markdown, sanitize
from .workspace import DEFAULT_PROTOCOLS, GitError, checkout

if TYPE_CHECKING:
    from codebuddy_agent_sdk import CodeBuddyAgentOptions
    from .agent import StepCallback

log = logging.getLogger(__name__)

# 换一次运气也没用的失败：超时和轮数用完，重跑基本还是一样，只会白等一倍时间。
NOT_RETRYABLE = frozenset({"timeout", "turn_limit"})
# 发到 PR 上的原因只说大类，具体报错只进日志（可能带内部路径、模型原文）。
PUBLIC_REASONS = {
    "timeout": "评审超时",
    "turn_limit": "读代码的轮数用完了，模型还没给出结论",
    "parse_error": "模型输出的格式不对",
}


def describe_error(error: str | None) -> str:
    return PUBLIC_REASONS.get(error or "", "模型调用出错")


class ReviewIncomplete(RuntimeError):
    """评审没出结果。handler 抛它，队列才会记成失败：同一个提交可以重新提交，on_failure 也会被调用。"""

    def __init__(self, reason: str | None):
        super().__init__(f"评审未完成：{reason or 'unknown'}")
        self.reason = reason


FAILURE_DETAIL_LIMIT = 1000


def failure_comment(error: BaseException, *, detail: bool = False, review_id: str | None = None) -> str:
    """评审失败时发到 PR 上的说明，给 ReviewQueue 的 on_failure 用。

    默认只说大类，不含具体报错。detail=True 时在后面附上报错原文（截断到
    FAILURE_DETAIL_LIMIT 字），方便在测试环境排查；报错里可能有内部地址和路径，
    生产环境不要打开。review_id 会写进脚标，不传就用当前日志上下文里的。
    """
    if isinstance(error, ReviewIncomplete):
        reason = describe_error(error.reason)
    elif isinstance(error, GitError):
        reason = "拉取代码失败"
    else:
        reason = "服务内部错误"
    text = f"AI 评审这次没有完成（{reason}）。推送新的提交会重新评审；一直失败的话请联系维护者。"
    if detail:
        raw = f"{type(error).__name__}: {error}"
        if len(raw) > FAILURE_DETAIL_LIMIT:
            raw = raw[:FAILURE_DETAIL_LIMIT] + "…"
        raw = sanitize(raw).replace("`", "'")
        text += f"\n\n调试信息：\n\n```\n{raw}\n```\n"
    return text + render_footer(review_id=review_id or current_review_id(), disclaimer=False)


def _is_review(text: str) -> bool:
    try:
        parse_review(text)
    except ValueError:
        return False
    return True


def _head(text: str, limit: int = 300) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[:limit] + f"…（共 {len(text)} 字）"


@dataclass
class ReviewOutcome:
    head_sha: str
    review: Review | None
    markdown: str
    raw_text: str = field(repr=False)
    tool_calls: int
    duration_s: float = 0.0
    steps: list[dict[str, Any]] = field(default_factory=list, repr=False)  # 仅供诊断，勿直接发布
    error: str | None = None  # 没完成时的原因，取值见 AgentRun.error，另有 parse_error
    attempts: int = 1


async def review_pull_request(pr: PullRequest, *, git_username: str | None = None,
                              git_token: str | None = None, model: str | None = None,
                              prompt_template: str = DEFAULT_PROMPT, max_turns: int = 40,
                              timeout: float = 900, work_dir: str | None = None,
                              git_timeout: float = 300,
                              allow_protocols: str = DEFAULT_PROTOCOLS, trusted_git_origin: str | None = None,
                              base_options: CodeBuddyAgentOptions | None = None,
                              on_step: StepCallback | None = None, review_id: str | None = None,
                              attempts: int = 2) -> ReviewOutcome:
    """review_id：日志里的评审 ID。在 ReviewQueue 里跑时已经带上了，不用传；单独调用时不传会自动生成。

    attempts：agent 出错或输出解析失败时最多跑几次（复用同一个工作区，不重新拉代码）。
    超时和轮数用完不重试。timeout 是每一次的上限，最坏情况总用时接近 attempts 倍。
    拉代码失败直接抛 GitError，不重试。
    """
    if attempts < 1:
        raise ValueError("attempts 至少为 1")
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
        if on_step is not None:
            # 告诉进度展示：工作区在哪、改了哪些文件（用来算「已看几个」）
            try:
                callback = on_step({"kind": "workspace", "turn": 0, "t": round(time.monotonic() - started, 2),
                                    "root": str(ws.path), "files": changed_paths(ws.changed_files)})
                if inspect.isawaitable(callback):
                    await callback
            except Exception:
                log.exception("on_step 回调出错")
        runs: list[AgentRun] = []
        review: Review | None = None
        error: str | None = "no_result"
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
            for attempt in range(1, attempts + 1):
                try:
                    run = await run_review(ws.path, prompt, model=model, max_turns=max_turns,
                                           timeout=timeout, base_options=base_options, on_step=on_step,
                                           accept_final=_is_review)
                except asyncio.TimeoutError:
                    run = AgentRun(text="", is_error=True, error="timeout")
                runs.append(run)
                error = (run.error or "agent_error") if run.is_error else None
                if error is None:
                    try:
                        review = parse_review(run.text)
                    except ValueError as exc:
                        error = "parse_error"
                        log.warning("第 %d 次评审：输出解析失败：%s；输出开头：%s",
                                    attempt, exc, _head(run.text) or "（空）")
                else:
                    log.warning("第 %d 次评审：agent 未完成：%s", attempt, error)
                if error is None or error in NOT_RETRYABLE or attempt == attempts:
                    break
                log.info("重试评审（第 %d/%d 次）", attempt + 1, attempts)
        finally:
            ws.cleanup()

        duration = round(time.monotonic() - started, 2)
        if review is not None:
            markdown = render_markdown(review, ws.head_sha, partial=ws.diff_truncated or ws.manifest_truncated,
                                       model=model, duration_s=duration, review_id=current_review_id())
            log.info("解析完成：%d 个问题（%s）", len(review.findings),
                     ", ".join(f"{f.severity}:{f.file}" for f in review.findings) or "无")
        else:
            log.warning("评审未完成：%s，共跑了 %d 次", error, len(runs))
            markdown = f"AI 评审未完成（{describe_error(error)}），无法给出结论。"
        log.info("评审结束，总用时 %.1fs", duration)
        return ReviewOutcome(head_sha=ws.head_sha, review=review, markdown=markdown,
                             raw_text=runs[-1].text if runs else "",
                             tool_calls=sum(len(r.tool_calls) for r in runs), duration_s=duration,
                             steps=[step for r in runs for step in r.steps],
                             error=None if review is not None else error, attempts=len(runs))
