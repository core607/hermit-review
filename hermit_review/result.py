"""解析模型输出的 JSON（容错），排成一条 Markdown 评论。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}
SEVERITY_LABEL = {"high": "严重", "medium": "一般", "low": "轻微"}
# 评论长度上限（GitHub 是 65536 字符，其他平台更小也有可能），超出截断
MAX_COMMENT_CHARS = 30_000
_ZWSP = "\u200b"


@dataclass
class Finding:
    severity: str
    file: str
    line: int | None
    title: str
    detail: str = ""
    suggestion: str = ""


@dataclass
class Review:
    summary: str
    findings: list[Finding] = field(default_factory=list)


def _extract_json(text: str) -> dict:
    cleaned = re.sub(r"```(?:json)?", "", text or "").strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise ValueError(f"评审结果里没有找到 JSON：{cleaned[:200]}")
        data = json.loads(cleaned[start:end + 1])   # JSONDecodeError 本身就是 ValueError
    if not isinstance(data, dict):
        raise ValueError(f"评审结果不是 JSON 对象：{cleaned[:200]}")
    return data


def sanitize(text: str) -> str:
    """模型写的内容会原样发成评论：把 @ 打断，避免 @ 到真人或 @all。"""
    return str(text).replace("@", "@" + _ZWSP)


def finalize_comment(body: str) -> str:
    if len(body) > MAX_COMMENT_CHARS:
        body = body[:MAX_COMMENT_CHARS].rstrip() + "\n\n（评论过长，已截断）\n"
    return body


def parse_review(text: str) -> Review:
    data = _extract_json(text)
    findings = []
    items = data.get("findings")
    if not isinstance(items, list):
        raise ValueError("findings 不是列表")
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("title"), str) or not item["title"].strip():
            continue
        severity = str(item.get("severity", "low")).lower()
        line = item.get("line")
        findings.append(Finding(
            severity=severity if severity in SEVERITY_ORDER else "low",
            file=str(item.get("file", "")),
            line=line if isinstance(line, int) else None,
            title=str(item.get("title", "")).strip(),
            detail=str(item.get("detail", "")).strip(),
            suggestion=str(item.get("suggestion", "")).strip(),
        ))
    if items and not findings:
        raise ValueError("没有有效的问题条目")
    findings.sort(key=lambda f: SEVERITY_ORDER[f.severity])
    return Review(summary=str(data.get("summary", "")).strip(), findings=findings)


def render_markdown(review: Review, head_sha: str | None = None, *, partial: bool = False) -> str:
    lines = ["## AI 代码评审", ""]
    if head_sha:
        lines += [f"评审提交：`{head_sha[:12]}`", ""]
    if partial:
        lines += ["仅部分评审：补丁或变更清单超过上限，未覆盖全部改动。", ""]
    lines += [sanitize(review.summary) or "（没有总结）", ""]
    if not review.findings:
        lines.append("在已评审的改动中没有发现需要处理的问题。" if partial else "没有发现需要处理的问题。")
        return finalize_comment("\n".join(lines) + "\n")
    for i, f in enumerate(review.findings, 1):
        where = sanitize(f"{f.file}:{f.line}" if f.line else f.file).replace("`", "'")
        lines.append(f"### {i}. [{SEVERITY_LABEL[f.severity]}] {sanitize(f.title)}")
        lines.append(f"位置：`{where}`")
        if f.detail:
            lines += ["", sanitize(f.detail)]
        if f.suggestion:
            lines += ["", f"建议：{sanitize(f.suggestion)}"]
        lines.append("")
    return finalize_comment("\n".join(lines).rstrip() + "\n")
