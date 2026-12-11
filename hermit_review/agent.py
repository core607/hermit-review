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

from .tools import FILES_DIR, LEDGER_TOOLS, TOOL_PREFIX, ReviewSession

log = logging.getLogger(__name__)

READ_ONLY_TOOLS = ["Read", "Grep", "Glob"]
DENIED_TOOLS = ["Bash", "Write", "Edit", "MultiEdit", "NotebookEdit",
                "WebFetch", "WebSearch", "Task", "Agent"]
PATH_KEYS = ("file_path", "path", "notebook_path")
# 带 ReviewSession 时：问题清单走自定义工具，自带工具留 Read（限行数）、Grep、Glob。
# Glob 不能去掉：模型习惯性会调，有的 CLI 版本遇到工具集里没有的工具会直接中止整次执行。
SESSION_BUILTIN_TOOLS = ["Read", "Grep", "Glob"]
SESSION_READ_LIMIT = 500
# 同一段内容（同文件、同 offset、同 limit）最多读这么多次，再读就拒绝并提示换个做法，防止原地打转。
REPEAT_READ_LIMIT = 2
TRACE_RESULT_PREVIEW = 300  # 存在诊断步骤中，不写入日志
# 软上限用完后再留几轮给模型收尾，还不结束就由我们主动断开（已记录的问题照样保留）。
# CLI 自己的 max_turns 计数方式和我们不同（数得更快），只设成远大于此的兜底，不靠它停。
GRACE_TURNS = 3
CLI_TURNS_FACTOR = 4
FINAL_NOTICE = ("工具轮数已用完，工具已停用。不要再调用任何工具，下一次回复直接按要求输出最终 JSON："
                "只根据已经读到的内容下结论，没能确认的问题标为 unverified。")
SESSION_FINAL_NOTICE = ("工具轮数已用完，读取类工具已停用。还没记录的问题现在立刻用 record_finding 记下"
                        "（没能确认的标 unverified），然后按要求输出最终 JSON 结束。")


@dataclass
class AgentRun:
    text: str = field(repr=False)
    num_turns: int | None = None
    is_error: bool = False
    duration_s: float = 0.0
    usage: Any = None
    cost_usd: float | None = None
    steps: list[dict[str, Any]] = field(default_factory=list, repr=False)

    @property
    def tool_calls(self) -> list[dict[str, Any]]:
        return [s for s in self.steps if s["kind"] == "tool_call"]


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


def make_path_guard(root: Path, on_deny: DenyCallback | None = None, *,
                    allowed: frozenset[str] | None = None, read_limit: int | None = None):
    """allowed：允许的工具名，默认只读三件套。read_limit：Read 单次最多读的行数，不带或超出就压到这个值。"""
    root = root.resolve()
    allowed = frozenset(READ_ONLY_TOOLS) if allowed is None else allowed
    reads: dict[tuple[str, int, int], int] = {}

    async def deny(tool_name: str, tool_input: dict, reason: str):
        if on_deny:
            callback = on_deny(tool_name, tool_input, reason)
            if inspect.isawaitable(callback):
                await callback
        return PermissionResultDeny(message=reason)

    async def guard(tool_name: str, tool_input: dict[str, Any], _options: Any):
        if tool_name not in allowed:
            return await deny(tool_name, tool_input, f"评审时不允许使用 {tool_name}")
        updated = dict(tool_input)
        if tool_name.startswith(TOOL_PREFIX):
            return PermissionResultAllow(updated_input=updated)  # 自定义工具在自己的实现里校验参数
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
        if tool_name == "Read" and read_limit:
            try:
                limit = int(tool_input.get("limit") or read_limit)
            except (TypeError, ValueError):
                limit = read_limit
            updated["limit"] = max(1, min(limit, read_limit))
            try:
                offset = int(tool_input.get("offset") or 1)
            except (TypeError, ValueError):
                offset = 1
            key = (updated["file_path"], offset, updated["limit"])
            reads[key] = reads.get(key, 0) + 1
            if reads[key] > REPEAT_READ_LIMIT:
                return await deny(tool_name, tool_input,
                                  f"这一段（offset={offset}，limit={updated['limit']}）已经读过 {reads[key] - 1} 次，"
                                  "内容不会变。要看后面的内容请增大 offset；这个文件看完了就把发现的问题用 "
                                  "record_finding 记下，然后去看下一个文件。")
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
                     on_step: StepCallback | None = None,
                     session: ReviewSession | None = None) -> AgentRun:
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

    if session is None:
        builtin, mcp_servers, notice = list(READ_ONLY_TOOLS), {}, FINAL_NOTICE
        guard = make_path_guard(workdir, on_deny)
    else:
        server = session.mcp_server()
        names = frozenset(TOOL_PREFIX + name for name in server["server"].tools)
        builtin, mcp_servers, notice = list(SESSION_BUILTIN_TOOLS), {server["name"]: server}, SESSION_FINAL_NOTICE
        guard = make_path_guard(workdir, on_deny, allowed=frozenset(builtin) | names,
                                read_limit=SESSION_READ_LIMIT)

    patch_turn: dict[str, Any] = {"turn": None, "path": None}

    async def budgeted(tool_name, tool_input, options):
        if turn >= max_turns and tool_name not in LEDGER_TOOLS:
            log.info("[第%d步] 轮数用完，拒绝 %s，要求出结论", turn, tool_name)
            await record("denied", tool=tool_name, input=tool_input, reason="budget")
            return PermissionResultDeny(message=notice)
        if session is not None and tool_name == "Read":
            # 补丁一轮只读一个文件：一口气全读进来，就又回到了"一次塞满、看了也记不住"。
            path = str(tool_input.get("file_path") or "").replace("\\", "/")
            if f"{FILES_DIR}/diff/" in path:
                name = path.rsplit("/", 1)[-1]
                if patch_turn["turn"] == turn and patch_turn["path"] != name:
                    reason = (f"补丁要一个文件一个文件地看：这一轮已经在读 {patch_turn['path']}。先把它分析完"
                              "（写几句分析，有问题用 record_finding 记下），下一轮再读下一个补丁。"
                              "仓库里的其他文件可以并行读。")
                    log.info("[第%d步] 拒绝同一轮读第二个补丁 %s", turn, name)
                    await record("denied", tool=tool_name, input=tool_input, reason="one_patch_per_turn")
                    return PermissionResultDeny(message=reason)
                patch_turn.update(turn=turn, path=name)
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
        tools=builtin,
        allowed_tools=[],
        disallowed_tools=list(DENIED_TOOLS),
        permission_mode="default",
        can_use_tool=budgeted,
        hooks={"PreToolUse": [HookMatcher(hooks=[cast(Any, pre_tool_use)])]},
        max_turns=(max_turns + GRACE_TURNS) * CLI_TURNS_FACTOR,
        agents=None,
        persist_session=False,
        setting_sources=[],
        mcp_servers=mcp_servers,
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
                            run.is_error = True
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
                        run.is_error = True
                        log.warning("[第%d步] 模型返回错误", turn)
                        await record("error", error="assistant_error")
                elif isinstance(message, UserMessage) and isinstance(message.content, list):
                    for block in message.content:
                        if isinstance(block, ToolResultBlock):
                            new_turn = True
                            name = tool_names.get(block.tool_use_id, "?")
                            body = _result_text(block.content)
                            lines = body.count("\n") + 1 if body else 0
                            log.debug("[第%d步] %s 返回 %d 行 %d 字%s", turn, name, lines, len(body),
                                      "（出错）" if block.is_error else "")
                            if name in LEDGER_TOOLS:  # 记账结果很短又关键，直接打全文
                                log.info("[第%d步] %s 返回%s：%s", turn, name.removeprefix(TOOL_PREFIX),
                                         "（出错）" if block.is_error else "", _short(body, 600))
                            await record("tool_result", id=block.tool_use_id, tool=name,
                                         is_error=bool(block.is_error), chars=len(body), lines=lines,
                                         preview=_short(body, TRACE_RESULT_PREVIEW))
                elif isinstance(message, SystemMessage):
                    log.debug("系统消息 %s %s", message.subtype,
                              json.dumps(message.data, ensure_ascii=False, default=str)[:300])
                elif isinstance(message, ErrorMessage):
                    run.is_error = True
                    await record("error", error="stream_error")
                    break
                elif isinstance(message, ResultMessage):
                    finished = True
                    run.num_turns = message.num_turns
                    run.is_error |= message.is_error or bool(message.errors)
                    run.usage = message.usage
                    run.cost_usd = message.total_cost_usd
                    if message.result:
                        run.text = message.result
                    if message.errors:
                        log.warning("agent 报错")

    try:
        await asyncio.wait_for(consume(), timeout)
    except CodeBuddySDKError as exc:
        run.is_error = True
        log.warning("SDK 评审失败：%s subtype=%s errors=%s", type(exc).__name__,
                    getattr(exc, "subtype", None), getattr(exc, "errors", None))
        await record("error", error=type(exc).__name__)
    except asyncio.TimeoutError:
        log.error("agent 超时（%ss），已进行 %d 步、调用工具 %d 次",
                  timeout, turn, len(run.tool_calls))
        raise
    except asyncio.CancelledError:
        log.info("agent 被取消，已进行 %d 步", turn)
        raise
    run.is_error |= not finished
    if not run.text and not run.is_error:
        run.text = last_text
    run.duration_s = round(time.monotonic() - started, 2)
    await record("result", text=run.text, is_error=run.is_error)
    log.info("agent 结束：%.1fs，%s 轮，调用工具 %d 次，拒绝 %d 次，出错=%s，用量=%s",
             run.duration_s, run.num_turns, len(run.tool_calls),
             sum(1 for s in run.steps if s["kind"] == "denied"), run.is_error, run.usage)
    return run
