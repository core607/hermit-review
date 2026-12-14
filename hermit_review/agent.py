"""用 CodeBuddy 的只读工具评审工作区；工具约束不替代操作系统隔离。"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
import logging
import os
import time
from collections.abc import Awaitable
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Any, Callable, cast

from codebuddy_agent_sdk import (
    AssistantMessage, CodeBuddyAgentOptions, CodeBuddySDKClient, CodeBuddySDKError,
    ErrorMessage, HookMatcher, PermissionResultAllow, PermissionResultDeny, ResultMessage,
    SystemMessage, TextBlock, ThinkingBlock, ToolResultBlock, ToolUseBlock, UserMessage,
)
from codebuddy_agent_sdk.transport import SubprocessTransport

log = logging.getLogger(__name__)

READ_ONLY_TOOLS = ["Read", "Grep", "Glob"]
DENIED_TOOLS = ["Bash", "Write", "Edit", "MultiEdit", "NotebookEdit",
                "WebFetch", "WebSearch", "Task", "Agent"]
PATH_KEYS = ("file_path", "path", "notebook_path")
TRACE_RESULT_PREVIEW = 300  # 存在诊断步骤中，不写入日志
# 软上限用完后再留几轮给模型写结论，还不结束就由我们主动断开。
# CLI 自己的 max_turns 计数方式和我们不同（数得更快），只设成远大于此的兜底，不靠它停。
GRACE_TURNS = 3
CLI_TURNS_FACTOR = 4
FINAL_NOTICE = ("工具轮数已用完，工具已停用。不要再调用任何工具，下一次回复直接按要求输出最终 JSON："
                "只根据已经读到的内容下结论，没能确认的问题标为 unverified。")


@dataclass
class AgentRun:
    text: str = field(repr=False)
    num_turns: int | None = None
    is_error: bool = False
    # 失败原因（给日志和调用方判断能否重试用）：timeout、turn_limit、no_result、
    # assistant_error、stream_error、cli_error:<subtype>、sdk_error:<异常类名>
    error: str | None = None
    duration_s: float = 0.0
    usage: Any = None
    cost_usd: float | None = None
    steps: list[dict[str, Any]] = field(default_factory=list, repr=False)

    @property
    def tool_calls(self) -> list[dict[str, Any]]:
        return [s for s in self.steps if s["kind"] == "tool_call"]

    def fail(self, reason: str) -> None:
        """标记失败；只保留第一个原因，后面的多半是它引起的。"""
        self.is_error = True
        self.error = self.error or reason


StepCallback = Callable[[dict[str, Any]], Awaitable[None] | None]
DenyCallback = Callable[[str, dict[str, Any], str], Awaitable[None] | None]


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


def _validated_path(root: Path, value: object) -> Path:
    if not isinstance(value, str) or not value or value.casefold().startswith(("~", "@", "file:")):
        raise ValueError("不支持的路径格式")
    if os.name == "nt":
        # Windows 上 CLI 传来的绝对路径用反斜杠；统一成正斜杠后照常做仓库内校验。
        value = value.replace("\\", "/")
    if "\\" in value or any(ord(char) < 32 for char in value):
        raise ValueError("不支持的路径格式")
    if PureWindowsPath(value).drive and not Path(value).is_absolute():
        raise ValueError("不支持的路径格式")
    target = (root / value).resolve()
    target.relative_to(root)
    return target


def make_path_guard(root: Path, on_deny: DenyCallback | None = None):
    root = root.resolve()

    async def deny(tool_name: str, tool_input: dict, reason: str):
        if on_deny:
            callback = on_deny(tool_name, tool_input, reason)
            if inspect.isawaitable(callback):
                await callback
        return PermissionResultDeny(message=reason)

    async def guard(tool_name: str, tool_input: dict[str, Any], _options: Any):
        if tool_name not in READ_ONLY_TOOLS:
            return await deny(tool_name, tool_input, f"评审时不允许使用 {tool_name}")
        updated = dict(tool_input)
        for key in PATH_KEYS:
            value = tool_input.get(key)
            if value is None:
                continue
            try:
                updated[key] = _validated_path(root, value).as_posix()
            except (ValueError, OSError, RuntimeError):
                return await deny(tool_name, tool_input, "只接受仓库内的普通路径")
        if tool_name == "Glob":
            pattern = tool_input.get("pattern")
            # Keep shell-style basics only; fallback glob engines can interpret
            # alternation and platform-specific path syntax differently.
            if (not isinstance(pattern, str) or pattern.startswith(("/", "@", "~"))
                    or any(char in pattern for char in "\\:{}")
                    or ".." in pattern.split("/")):
                return await deny(tool_name, tool_input, "Glob 只接受仓库内的相对匹配模式")
        return PermissionResultAllow(updated_input=updated)

    return guard


@asynccontextmanager
async def _review_messages(prompt: str, options: CodeBuddyAgentOptions):
    # SDK query() doesn't own a finally during connection/startup. Keep an
    # explicit reference to the transport, in the task that opened its scopes.
    transport = SubprocessTransport(options=options, prompt=prompt)
    client = CodeBuddySDKClient(options=options, transport=transport)
    try:
        await client.connect(prompt)
        async with aclosing(cast(Any, client.receive_response())) as messages:  # SDK 的类型标注没写 aclose
            yield messages
    finally:
        try:
            await client.disconnect()
        finally:
            await transport.close()


async def run_review(workdir: Path, prompt: str, *, model: str | None = None,
                     max_turns: int = 30, timeout: float = 900,
                     base_options: CodeBuddyAgentOptions | None = None,
                     on_step: StepCallback | None = None) -> AgentRun:
    """跑完整个 agent 循环，返回最终答案。超时抛 asyncio.TimeoutError。

    base_options 会被复制一份再改，调用方传进来的对象不受影响，可以放心复用。
    on_step 支持同步或异步回调，参数和 AgentRun.steps 里的元素一样。
    """
    run = AgentRun(text="")
    started = time.monotonic()
    turn = 0
    tool_names: dict[str, str] = {}

    async def record(kind: str, **data: Any) -> None:
        step = {"kind": kind, "turn": turn, "t": round(time.monotonic() - started, 2), **data}
        run.steps.append(step)
        if on_step:
            try:
                callback = on_step(step)
                if inspect.isawaitable(callback):
                    await callback
            except Exception:
                log.exception("on_step 回调出错")

    async def on_deny(tool_name: str, tool_input: dict, reason: str) -> None:
        log.warning("[第%d步] 拒绝 %s %s：%s", turn, tool_name,
                    json.dumps(tool_input, ensure_ascii=False)[:300], reason)
        await record("denied", tool=tool_name, input=tool_input, reason=reason)

    guard = make_path_guard(workdir, on_deny)

    async def budgeted(tool_name, tool_input, options):
        if turn >= max_turns:
            log.info("[第%d步] 轮数用完，拒绝 %s，要求出结论", turn, tool_name)
            await record("denied", tool=tool_name, input=tool_input, reason="budget")
            return PermissionResultDeny(message=FINAL_NOTICE)
        return await guard(tool_name, tool_input, options)

    async def pre_tool_use(hook_input, _tool_use_id, _context):
        # In-workdir calls need no approval in CodeBuddy; validate those too.
        decision = await budgeted(hook_input.get("tool_name"), hook_input.get("tool_input") or {}, None)
        if isinstance(decision, PermissionResultDeny):
            return {"hookSpecificOutput": {
                "hookEventName": "PreToolUse", "permissionDecision": "deny",
                "permissionDecisionReason": decision.message,
            }}
        return {"hookSpecificOutput": {
            "hookEventName": "PreToolUse", "updatedInput": decision.updated_input,
        }}

    base_options = base_options or CodeBuddyAgentOptions()
    env = dict(base_options.env)
    for key in os.environ.keys() | env.keys():
        if key.upper() in {"GIT_TOKEN", "GIT_USERNAME", "GIT_CONFIG_PARAMETERS"} or key.upper().startswith("GIT_CONFIG_"):
            env[key] = ""
    env.update(CODEBUDDY_DISABLE_SYSTEM_REMINDER_MD="1", CODEBUDDY_DISABLE_AUTO_MEMORY="1",
               CODEBUDDY_CODE_DISABLE_BACKGROUND_TASKS="1")
    options = dataclasses.replace(
        base_options,
        cwd=str(workdir),
        tools=list(READ_ONLY_TOOLS),
        allowed_tools=[],
        disallowed_tools=list(DENIED_TOOLS),
        permission_mode="default",
        can_use_tool=budgeted,
        hooks={"PreToolUse": [HookMatcher(hooks=[cast(Any, pre_tool_use)])]},
        max_turns=(max_turns + GRACE_TURNS) * CLI_TURNS_FACTOR,
        agents=None,
        persist_session=False,
        setting_sources=[],
        mcp_servers={},
        env=env,
        extra_args={**base_options.extra_args, "strict-mcp-config": None, "no-plugin-management": None},
        stderr=None,
    )
    if model:
        options = dataclasses.replace(options, model=model)

    log.info("agent 开始：model=%s workdir=%s max_turns=%d timeout=%ss prompt=%d 字",
             options.model or "(默认)", workdir, max_turns, timeout, len(prompt))
    last_text = ""
    finished = False
    # CLI 可能把一次回复拆成多条 AssistantMessage（文字、每个工具调用各一条），
    # 所以按"收到工具结果之后的第一条回复"计轮，而不是按消息条数。
    new_turn = True

    async def consume():
        nonlocal last_text, turn, finished, new_turn
        async with _review_messages(prompt, options) as messages:
            async for message in messages:
                if isinstance(message, AssistantMessage):
                    if new_turn:
                        turn += 1
                        new_turn = False
                        if turn > max_turns + GRACE_TURNS:
                            log.warning("超过 %d 轮仍未收尾，主动结束", max_turns + GRACE_TURNS)
                            await record("error", error="turn_limit")
                            run.fail("turn_limit")
                            break
                    texts = []
                    for block in message.content:
                        if isinstance(block, ThinkingBlock) and block.thinking.strip():
                            log.debug("[第%d步] 思考：%s", turn, _short(block.thinking, 2000))
                            await record("thinking", text=block.thinking)
                        elif isinstance(block, TextBlock) and block.text.strip():
                            texts.append(block.text)
                            log.debug("[第%d步] 模型：%s", turn, _short(block.text, 2000))
                            await record("text", text=block.text)
                        elif isinstance(block, ToolUseBlock):
                            tool_names[block.id] = block.name
                            log.info("[第%d步] 调用 %s %s", turn, block.name,
                                     json.dumps(block.input, ensure_ascii=False)[:200])
                            await record("tool_call", id=block.id, tool=block.name, input=block.input)
                    if any(isinstance(block, ToolUseBlock) for block in message.content):
                        last_text = ""
                    elif texts:
                        last_text = "".join(texts)
                    if message.error:
                        run.fail("assistant_error")
                        log.warning("[第%d步] 模型返回错误：%s", turn, _short(str(message.error), 500))
                        await record("error", error="assistant_error", detail=str(message.error))
                elif isinstance(message, UserMessage) and isinstance(message.content, list):
                    for block in message.content:
                        if isinstance(block, ToolResultBlock):
                            new_turn = True
                            name = tool_names.get(block.tool_use_id, "?")
                            body = _result_text(block.content)
                            lines = body.count("\n") + 1 if body else 0
                            log.debug("[第%d步] %s 返回 %d 行 %d 字%s", turn, name, lines, len(body),
                                      "（出错）" if block.is_error else "")
                            await record("tool_result", id=block.tool_use_id, tool=name,
                                         is_error=bool(block.is_error), chars=len(body), lines=lines,
                                         preview=_short(body, TRACE_RESULT_PREVIEW))
                elif isinstance(message, SystemMessage):
                    log.debug("系统消息 %s %s", message.subtype,
                              json.dumps(message.data, ensure_ascii=False, default=str)[:300])
                elif isinstance(message, ErrorMessage):
                    run.fail("stream_error")
                    log.warning("CLI 报错：%s", _short(str(message.error), 500))
                    await record("error", error="stream_error", detail=str(message.error))
                    break
                elif isinstance(message, ResultMessage):
                    finished = True
                    run.num_turns = message.num_turns
                    if message.is_error or message.errors:
                        run.fail(f"cli_error:{message.subtype}")
                        log.warning("agent 报错：subtype=%s errors=%s", message.subtype,
                                    _short("; ".join(map(str, message.errors or [])), 500) or "（无）")
                    run.usage = message.usage
                    run.cost_usd = message.total_cost_usd
                    if message.result:
                        run.text = message.result

    try:
        await asyncio.wait_for(consume(), timeout)
    except CodeBuddySDKError as exc:
        run.fail(f"sdk_error:{type(exc).__name__}")
        log.warning("SDK 评审失败：%s %s subtype=%s", type(exc).__name__, _short(str(exc), 500),
                    getattr(exc, "subtype", None))
        await record("error", error=type(exc).__name__, detail=str(exc))
    except asyncio.TimeoutError:
        log.error("agent 超时（%ss），已进行 %d 步、调用工具 %d 次",
                  timeout, turn, len(run.tool_calls))
        raise
    except asyncio.CancelledError:
        log.info("agent 被取消，已进行 %d 步", turn)
        raise
    if not finished:
        run.fail("no_result")
    if not run.text and not run.is_error:
        run.text = last_text
    run.duration_s = round(time.monotonic() - started, 2)
    await record("result", text=run.text, is_error=run.is_error)
    log.info("agent 结束：%.1fs，%s 轮，调用工具 %d 次，拒绝 %d 次，出错=%s，用量=%s",
             run.duration_s, run.num_turns, len(run.tool_calls),
             sum(1 for s in run.steps if s["kind"] == "denied"), run.error or False, run.usage)
    return run
