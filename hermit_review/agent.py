"""在拉下来的仓库里跑 CodeBuddy agent：只读工具 + 只能读仓库目录里的文件。

只放行 Read、Grep、Glob 三个自带工具；它们不放进 allowed_tools（那样会自动放行），
跳出仓库目录的访问会走到 can_use_tool 回调，被拒绝。

注意 CLI 自己的规则：工作目录（以及用户级配置里的 trustedDirectories、permissions.allow）
里面的读操作不会经过回调，直接放行。所以：
- 跑服务的账号，用户级 CodeBuddy 配置里不要加 trustedDirectories 和 Read/Grep/Glob 的 allow 规则；
- 仓库里的符号链接在 checkout 时已经变成普通文本文件（见 workspace.py），不能借它读到目录外。

日志：INFO 只有开始/结束和每次工具调用（一行），被拒绝的调用是 WARNING；
模型的思考、说的话、工具结果在 DEBUG。完整的每一步都记在 AgentRun.steps 里，也可以用 on_step 实时拿。
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import time
from contextlib import aclosing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from codebuddy_agent_sdk import (AssistantMessage, CodeBuddyAgentOptions, PermissionResultAllow,
                                 PermissionResultDeny, ResultMessage, SystemMessage, TextBlock,
                                 ThinkingBlock, ToolResultBlock, ToolUseBlock, UserMessage, query)

log = logging.getLogger(__name__)
cli_log = logging.getLogger(__name__ + ".cli")

READ_ONLY_TOOLS = ["Read", "Grep", "Glob"]
DENIED_TOOLS = ["Bash", "Write", "Edit", "MultiEdit", "NotebookEdit",
                "WebFetch", "WebSearch", "Task", "Agent"]
PATH_KEYS = ("file_path", "path", "notebook_path")
LOG_TEXT_LIMIT = 2000      # 模型的话在日志里最多显示多少字
LOG_RESULT_PREVIEW = 300   # 工具结果在 INFO 日志里预览多少字（完整内容在 DEBUG）


@dataclass
class AgentRun:
    text: str
    num_turns: int | None = None
    is_error: bool = False
    duration_s: float = 0.0
    usage: Any = None
    cost_usd: float | None = None
    steps: list[dict[str, Any]] = field(default_factory=list)

    @property
    def tool_calls(self) -> list[dict[str, Any]]:
        return [s for s in self.steps if s["kind"] == "tool_call"]


StepCallback = Callable[[dict[str, Any]], None]


def _short(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[:limit] + f"…（共 {len(text)} 字）"


def _result_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for item in content:
        if isinstance(item, dict) and "text" in item:
            parts.append(str(item["text"]))
        else:
            parts.append(json.dumps(item, ensure_ascii=False))
    return "\n".join(parts)


def _inside(root: Path, candidate: str) -> bool:
    target = Path(candidate)
    if not target.is_absolute():
        target = root / target
    try:
        target.resolve().relative_to(root)
        return True
    except ValueError:
        return False


def make_path_guard(root: Path, on_deny: Callable[[str, dict, str], None] | None = None):
    root = root.resolve()

    def deny(tool_name: str, tool_input: dict, reason: str):
        if on_deny:
            on_deny(tool_name, tool_input, reason)
        return PermissionResultDeny(message=reason)

    async def guard(tool_name: str, tool_input: dict[str, Any], _options: Any):
        if tool_name not in READ_ONLY_TOOLS:
            return deny(tool_name, tool_input, f"评审时不允许使用 {tool_name}")
        for key in PATH_KEYS:
            value = tool_input.get(key)
            if value and not _inside(root, str(value)):
                return deny(tool_name, tool_input, f"只能读取仓库目录里的文件：{value}")
        pattern = str(tool_input.get("pattern") or "")
        if tool_name == "Glob" and (Path(pattern).is_absolute() or ".." in Path(pattern).parts):
            return deny(tool_name, tool_input, f"Glob 只能在仓库目录里查找：{pattern}")
        return PermissionResultAllow()

    return guard


async def run_review(workdir: Path, prompt: str, *, model: str | None = None,
                     max_turns: int = 30, timeout: float = 900,
                     base_options: CodeBuddyAgentOptions | None = None,
                     on_step: StepCallback | None = None) -> AgentRun:
    """跑完整个 agent 循环，返回最终答案。超时抛 asyncio.TimeoutError。

    base_options 会被复制一份再改，调用方传进来的对象不受影响，可以放心复用。
    on_step 每产生一步就回调一次（比如推给前端实时展示），参数和 AgentRun.steps 里的元素一样。
    """
    run = AgentRun(text="")
    started = time.monotonic()
    turn = 0
    tool_names: dict[str, str] = {}

    def record(kind: str, **data: Any) -> None:
        step = {"kind": kind, "turn": turn, "t": round(time.monotonic() - started, 2), **data}
        run.steps.append(step)
        if on_step:
            try:
                on_step(step)
            except Exception:
                log.exception("on_step 回调出错")

    def on_deny(tool_name: str, tool_input: dict, reason: str) -> None:
        log.warning("[第%d步] 拒绝 %s %s：%s", turn, tool_name,
                    json.dumps(tool_input, ensure_ascii=False)[:300], reason)
        record("denied", tool=tool_name, input=tool_input, reason=reason)

    options = dataclasses.replace(
        base_options or CodeBuddyAgentOptions(),
        cwd=str(workdir),
        tools=list(READ_ONLY_TOOLS),
        allowed_tools=[],
        disallowed_tools=list(DENIED_TOOLS),
        permission_mode="default",
        can_use_tool=make_path_guard(workdir, on_deny),
        max_turns=max_turns,
        agents=None,
        persist_session=False,
        # 只读用户级配置；不加载仓库里的项目级配置（PR 作者可控，可能带 hooks 或权限规则）
        setting_sources=["user"],
        stderr=lambda line: cli_log.debug("%s", line.rstrip()),
    )
    if model:
        options = dataclasses.replace(options, model=model)

    log.info("agent 开始：model=%s workdir=%s max_turns=%d timeout=%ss prompt=%d 字",
             options.model or "(默认)", workdir, max_turns, timeout, len(prompt))
    last_text = ""

    async def consume():
        nonlocal last_text, turn
        # aclosing：被取消或超时时立刻关闭生成器，SDK 会在它的 finally 里结束 CLI 子进程
        async with aclosing(query(prompt=prompt, options=options)) as messages:
            async for message in messages:
                if isinstance(message, AssistantMessage):
                    turn += 1
                    texts = []
                    for block in message.content:
                        if isinstance(block, ThinkingBlock) and block.thinking.strip():
                            log.debug("[第%d步] 思考：%s", turn, _short(block.thinking, LOG_TEXT_LIMIT))
                            record("thinking", text=block.thinking)
                        elif isinstance(block, TextBlock) and block.text.strip():
                            texts.append(block.text)
                            log.debug("[第%d步] 模型：%s", turn, _short(block.text, LOG_TEXT_LIMIT))
                            record("text", text=block.text)
                        elif isinstance(block, ToolUseBlock):
                            tool_names[block.id] = block.name
                            log.info("[第%d步] 调用 %s %s", turn, block.name,
                                     json.dumps(block.input, ensure_ascii=False)[:200])
                            record("tool_call", id=block.id, tool=block.name, input=block.input)
                    if texts:
                        last_text = "".join(texts)  # 只保留最后一条，不把整个过程拼在一起
                    if message.error:
                        log.warning("[第%d步] 模型返回错误：%s", turn, message.error)
                        record("error", error=message.error)
                elif isinstance(message, UserMessage) and isinstance(message.content, list):
                    for block in message.content:
                        if isinstance(block, ToolResultBlock):
                            name = tool_names.get(block.tool_use_id, "?")
                            body = _result_text(block.content)
                            lines = body.count("\n") + 1 if body else 0
                            log.debug("[第%d步] 结果 %s%s：%d 行 %d 字 | %s", turn, name,
                                     "（出错）" if block.is_error else "", lines, len(body),
                                     _short(body, LOG_RESULT_PREVIEW).replace("\n", "⏎"))
                            log.debug("[第%d步] 结果 %s 全文：\n%s", turn, name, body)
                            record("tool_result", id=block.tool_use_id, tool=name,
                                   is_error=bool(block.is_error), chars=len(body), lines=lines,
                                   preview=_short(body, LOG_RESULT_PREVIEW))
                elif isinstance(message, SystemMessage):
                    log.debug("系统消息 %s %s", message.subtype,
                              json.dumps(message.data, ensure_ascii=False, default=str)[:500])
                elif isinstance(message, ResultMessage):
                    run.num_turns = message.num_turns
                    run.is_error = message.is_error
                    run.usage = message.usage
                    run.cost_usd = message.total_cost_usd
                    if message.result:
                        run.text = message.result
                    if message.errors:
                        log.warning("agent 报错：%s", message.errors)

    try:
        await asyncio.wait_for(consume(), timeout)
    except asyncio.TimeoutError:
        log.error("agent 超时（%ss），已进行 %d 步、调用工具 %d 次",
                  timeout, turn, len(run.tool_calls))
        raise
    except asyncio.CancelledError:
        log.info("agent 被取消，已进行 %d 步", turn)
        raise
    if not run.text:
        run.text = last_text
    run.duration_s = round(time.monotonic() - started, 2)
    record("result", text=run.text, is_error=run.is_error)
    log.info("agent 结束：%.1fs，%s 轮，调用工具 %d 次，拒绝 %d 次，出错=%s，用量=%s",
             run.duration_s, run.num_turns, len(run.tool_calls),
             sum(1 for s in run.steps if s["kind"] == "denied"), run.is_error, run.usage)
    log.debug("最终输出全文：\n%s", run.text)
    return run
