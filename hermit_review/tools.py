"""评审的补丁视图和问题清单。

小模型一次读完整份补丁、最后凭记忆汇总时，容易漏掉早先看到的问题，或者越复述越不敢报。
这里把补丁按文件拆成多个文件，让模型用自带的 Read 逐个读（Read 会注明读到第几行、共多少行）；
问题一发现就用 record_finding 记进清单，清单由代码保存，最终报告直接用它生成，撤回必须给出证据。

补丁不走自定义工具返回：CodeBuddy CLI 会把 MCP 工具结果整体序列化成 JSON 字符串交给模型，
换行和引号全被转义，小模型读 diff 会很吃力。自定义工具只用来记账，返回内容都很短。
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

SERVER_NAME = "hermit"
TOOL_PREFIX = f"mcp__{SERVER_NAME}__"
LINE_CHARS = 500   # 补丁里单行超长时截断，防止压缩代码之类撑爆上下文
# 补丁和清单放在 .git 下：Grep（ripgrep）不搜 .git，不会把补丁当成仓库代码搜出来。
FILES_DIR = ".git/hermit-review"
SEVERITIES = ("high", "medium", "low", "unverified")
# 轮数用完以后仍然允许调用：只记账，不读内容。
LEDGER_TOOLS = frozenset({TOOL_PREFIX + "record_finding", TOOL_PREFIX + "retract_finding"})

_HEADER = re.compile(r"^diff --git (\"?)a/(.+?)\1 (\"?)b/(.+?)\3$")


@dataclass
class LedgerEntry:
    id: str
    severity: str
    file: str
    line: int | None
    title: str
    detail: str
    suggestion: str
    retracted_reason: str | None = None


def _unquote(path: str) -> str:
    return path[1:-1] if len(path) >= 2 and path[0] == path[-1] == '"' else path


def _strip_side(path: str) -> str:
    path = _unquote(path.strip())
    return path[2:] if path.startswith(("a/", "b/")) else path


def split_patch(patch: str) -> dict[str, str]:
    """把 git diff 输出按文件拆开，键是新路径（删除的文件用旧路径）。"""
    chunks: dict[str, list[str]] = {}
    current: list[str] | None = None
    path = ""
    for line in patch.splitlines():
        if line.startswith("diff --git "):
            match = _HEADER.match(line)
            path = _unquote(match.group(4)) if match else line[len("diff --git "):]
            current = chunks.setdefault(path, [])
        if current is None:
            continue
        if line.startswith("+++ ") and line[4:].strip() != "/dev/null":
            new = _strip_side(line[4:])
            if new != path:
                chunks[new] = chunks.pop(path)
                path = new
        current.append(line)
    return {key: "\n".join(lines) for key, lines in chunks.items()}


def _manifest_paths(manifest: str) -> list[tuple[str, str]]:
    rows = []
    for line in manifest.splitlines():
        parts = line.split("\t")
        if len(parts) >= 2 and parts[0]:
            rows.append((parts[0], _unquote(parts[-1])))
    return rows


def _clip(line: str) -> str:
    return line if len(line) <= LINE_CHARS else line[:LINE_CHARS] + f"…（此行共 {len(line)} 字，已截断）"


class ReviewSession:
    """一次评审的补丁视图和问题清单。工具函数直接读写这里的状态。"""

    def __init__(self, patch: str, manifest: str = "", *, patch_truncated: bool = False,
                 manifest_truncated: bool = False):
        self.files = split_patch(patch)
        self.patch_truncated = patch_truncated
        self.manifest = _manifest_paths(manifest)
        self.manifest_truncated = manifest_truncated
        self.entries: list[LedgerEntry] = []

    # ---------- 补丁 ----------

    def write_files(self, root: Path) -> str:
        """把补丁按文件写到 root/FILES_DIR 下，返回改动清单文件的相对路径。"""
        base = root / FILES_DIR
        (base / "diff").mkdir(parents=True, exist_ok=True)
        rows = self.manifest or [("?", path) for path in self.files]
        lines = [f"本次 PR 共改动 {len(rows)} 个文件。逐个用 Read 读取右边的补丁文件：", ""]
        for index, (status, path) in enumerate(rows, 1):
            diff = self.files.get(path)
            if diff is None:
                lines.append(f"{status}\t{path}\t（补丁中没有：超出上限或二进制文件）")
                continue
            name = f"{FILES_DIR}/diff/{index:03d}.patch"
            (root / name).write_text("\n".join(_clip(line) for line in diff.splitlines()) + "\n", encoding="utf-8")
            lines.append(f"{status}\t{path}\t（diff {diff.count(chr(10)) + 1} 行）\t补丁：{name}")
        if self.manifest_truncated:
            lines.append("\n（文件清单超出上限，以上不是全部文件。）")
        if self.patch_truncated:
            lines.append("\n（补丁超出上限被截断，最后一个文件的 diff 可能不完整。）")
        (base / "files.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return f"{FILES_DIR}/files.txt"

    # ---------- 问题清单 ----------

    def active(self) -> list[LedgerEntry]:
        return [entry for entry in self.entries if entry.retracted_reason is None]

    def ledger_text(self) -> str:
        # 结果会被 CLI 转成 JSON 字符串，写成一行，避免满屏的 \n。
        active = self.active()
        if not active:
            return "当前清单为空。"
        items = []
        for entry in active:
            where = f"{entry.file}:{entry.line}" if entry.line else entry.file
            items.append(f"{entry.id} [{entry.severity}] {where} {entry.title}")
        return f"当前清单共 {len(active)} 条：" + "；".join(items)

    def record(self, args: dict[str, Any]) -> tuple[str, bool]:
        severity = str(args.get("severity") or "").strip().lower()
        title = str(args.get("title") or "").strip()
        if severity not in SEVERITIES:
            return f"severity 只能是 {' / '.join(SEVERITIES)}。", True
        if not title:
            return "title 不能为空。", True
        line = args.get("line")
        try:
            line = int(line) if line not in (None, "") else None
        except (TypeError, ValueError):
            line = None
        entry = LedgerEntry(
            id=f"F{len(self.entries) + 1}", severity=severity,
            file=_strip_side(str(args.get("file") or "")), line=line if line and line > 0 else None,
            title=title, detail=str(args.get("detail") or "").strip(),
            suggestion=str(args.get("suggestion") or "").strip(),
        )
        self.entries.append(entry)
        return f"已记录 {entry.id}。{self.ledger_text()}", False

    def retract(self, args: dict[str, Any]) -> tuple[str, bool]:
        finding_id = str(args.get("id") or "").strip().upper()
        evidence = str(args.get("evidence") or "").strip()
        entry = next((e for e in self.entries if e.id == finding_id), None)
        if entry is None or entry.retracted_reason is not None:
            return f"清单里没有可撤回的 {finding_id}。{self.ledger_text()}", True
        if len(evidence) < 10:
            return ("撤回必须写明证据：读到了哪个文件哪几行、为什么说明它不成立。"
                    "只是不确定的话不要撤回，保持原样或另记一条 unverified。"), True
        entry.retracted_reason = evidence
        return f"已撤回 {entry.id}。{self.ledger_text()}", False

    # ---------- 注册给 CLI ----------

    @staticmethod
    def _unwrap(args: Any, field: str) -> dict[str, Any]:
        """不同 CLI 版本传参的包法可能不同：外面多包一层，或者整个参数是 JSON 字符串。"""
        for _ in range(3):
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    return {}
            elif isinstance(args, dict) and field not in args and len(args) == 1:
                args = next(iter(args.values()))
            else:
                break
        return args if isinstance(args, dict) else {}

    def mcp_server(self):
        from codebuddy_agent_sdk import CallToolResult, create_sdk_mcp_server, tool

        # 返回值标成 CallToolResult：@tool 的类型签名要求这个，写 dict 的话 IDE 会报类型错误（运行不受影响）。
        def reply(result: tuple[str, bool]) -> CallToolResult:
            text, is_error = result
            out: CallToolResult = {"content": [{"type": "text", "text": text}]}
            if is_error:
                out["isError"] = True
            return out

        @tool("record_finding",
              "发现一个问题就立刻记录一条，不要等到最后。返回当前完整清单。最终报告直接由这份清单生成。",
              {"properties": {
                  "severity": {"type": "string", "enum": list(SEVERITIES),
                               "description": "high/medium/low 为已确认；没能完全确认的用 unverified"},
                  "file": {"type": "string", "description": "相对仓库根目录的路径"},
                  "line": {"type": "integer", "description": "行号，不确定可省略"},
                  "title": {"type": "string", "description": "一句话说明问题"},
                  "detail": {"type": "string", "description": "触发条件、后果，以及怎么核实的；unverified 写明还缺什么证据"},
                  "suggestion": {"type": "string", "description": "建议怎么改"},
              }, "required": ["severity", "file", "title", "detail"]})
        async def record_finding(args: dict[str, Any]) -> CallToolResult:
            log.debug("record_finding 收到参数：%s", json.dumps(args, ensure_ascii=False, default=str)[:500])
            return reply(self.record(self._unwrap(args, "severity")))

        @tool("retract_finding",
              "撤回清单里的一条。只有读到了能证明它不成立的新证据时才能撤回，并写明证据；只是不确定的话不要撤回。",
              {"properties": {
                  "id": {"type": "string", "description": "要撤回的编号，例如 F2"},
                  "evidence": {"type": "string", "description": "证明它不成立的证据：哪个文件哪几行、为什么"},
              }, "required": ["id", "evidence"]})
        async def retract_finding(args: dict[str, Any]) -> CallToolResult:
            log.debug("retract_finding 收到参数：%s", json.dumps(args, ensure_ascii=False, default=str)[:500])
            return reply(self.retract(self._unwrap(args, "id")))

        return create_sdk_mcp_server(SERVER_NAME, tools=[record_finding, retract_finding])
