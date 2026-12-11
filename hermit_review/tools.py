"""评审的补丁视图：把补丁按文件拆开，写成多个文件让模型用自带的 Read 逐个读。

小模型一次读完整份补丁，后面的细节很容易被冲掉；按文件读、一轮只读一个（agent 里有限制），
注意力更集中。Read 会注明读到第几行、文件共多少行。

补丁不经自定义 MCP 工具返回：CodeBuddy CLI 会把 MCP 工具结果整体序列化成 JSON 字符串交给模型，
换行和引号全被转义，小模型读 diff 会很吃力。
（曾经试过用 record_finding/retract_finding 工具让模型边看边记，内网小模型用不好，已移除，见 git 历史。）
"""

from __future__ import annotations

import re
from pathlib import Path

LINE_CHARS = 500   # 补丁里单行超长时截断，防止压缩代码之类撑爆上下文
# 补丁和清单放在 .git 下：Grep（ripgrep）不搜 .git，不会把补丁当成仓库代码搜出来。
FILES_DIR = ".git/hermit-review"

_HEADER = re.compile(r"^diff --git (\"?)a/(.+?)\1 (\"?)b/(.+?)\3$")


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
    """一次评审的补丁视图。"""

    def __init__(self, patch: str, manifest: str = "", *, patch_truncated: bool = False,
                 manifest_truncated: bool = False):
        self.files = split_patch(patch)
        self.patch_truncated = patch_truncated
        self.manifest = _manifest_paths(manifest)
        self.manifest_truncated = manifest_truncated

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
