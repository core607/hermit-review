"""解析模型输出的 JSON（容错），排成一条 Markdown 评论。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2, "unverified": 3}
SEVERITY_LABEL = {"high": "严重", "medium": "一般", "low": "轻微", "unverified": "待核实"}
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


_FENCED_JSON = re.compile(
    r"^[ \t]*(?P<fence>\x60{3,})(?:json)?[ \t]*\r?\n(.*?)^[ \t]*(?P=fence)[ \t]*\r?$",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)
_JSON_START = re.compile(r'\{(?=\s*["}])')


def _extract_json(text: str) -> dict:
    cleaned = (text or "").strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        fenced = list(_FENCED_JSON.finditer(cleaned))
        if fenced:
            candidates = []
            for block in fenced:
                try:
                    candidate = json.loads(block[2])
                except json.JSONDecodeError:
                    continue
                if isinstance(candidate, dict) and "findings" in candidate:
                    candidates.append(candidate)
        else:
            candidates = []
            decode = json.JSONDecoder().raw_decode
            start = 0
            while match := _JSON_START.search(cleaned, start):
                try:
                    candidate, start = decode(cleaned, match.start())
                except json.JSONDecodeError:
                    start = match.end()
                    continue
                if "findings" in candidate:
                    candidates.append(candidate)
        if len(candidates) != 1:
            raise ValueError("没有找到唯一的评审 JSON 对象") from None
        data = candidates[0]
    if not isinstance(data, dict):
        raise ValueError("评审结果不是 JSON 对象")
    return data


def sanitize(text: str) -> str:
    """模型写的内容会原样发成评论：把 @ 打断，避免 @ 到真人或 @all。"""
    return str(text).replace("@", "@" + _ZWSP)


def finalize_comment(body: str) -> str:
    if len(body) > MAX_COMMENT_CHARS:
        suffix = "\n\n（评论过长，已截断）\n"
        body = body[: MAX_COMMENT_CHARS - len(suffix)].rstrip() + suffix
    return body


def _optional_text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def parse_review(text: str) -> Review:
    return _review_from_data(_extract_json(text))


def parse_final(text: str) -> Review:
    """带问题清单评审时的最终回复：问题已经通过工具记录，这里只要 summary；findings 可省略。
    回复不是 JSON 时，把原文当总结（截断），不让一句格式错误毁掉整份清单。"""
    try:
        data = _extract_json(text)
    except ValueError:
        return Review(summary=_optional_text(text)[:1000])
    if not isinstance(data.get("findings"), list):
        data = {**data, "findings": []}
    try:
        return _review_from_data(data)
    except ValueError:
        return Review(summary=_optional_text(data.get("summary")))


def _review_from_data(data: dict) -> Review:
    findings = []
    items = data.get("findings")
    if not isinstance(items, list):
        raise ValueError("findings 不是列表")
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("title"), str) or not item["title"].strip():
            continue
        severity = _optional_text(item.get("severity")).lower()
        line = item.get("line")
        findings.append(Finding(
            severity=severity if severity in SEVERITY_ORDER else "low",
            file=_optional_text(item.get("file")),
            line=line if type(line) is int and line > 0 else None,
            title=item["title"].strip(),
            detail=_optional_text(item.get("detail")),
            suggestion=_optional_text(item.get("suggestion")),
        ))
    if items and not findings:
        raise ValueError("没有有效的问题条目")
    findings.sort(key=lambda f: SEVERITY_ORDER[f.severity])
    return Review(summary=_optional_text(data.get("summary")), findings=findings)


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
        where = sanitize(f"{f.file}:{f.line}" if f.file and f.line else f.file).replace("`", "'")
        lines.append(f"### {i}. [{SEVERITY_LABEL[f.severity]}] {sanitize(f.title)}")
        if where:
            lines.append(f"位置：`{where}`")
        if f.detail:
            lines += ["", sanitize(f.detail)]
        if f.suggestion:
            lines += ["", f"建议：{sanitize(f.suggestion)}"]
        lines.append("")
    return finalize_comment("\n".join(lines).rstrip() + "\n")
