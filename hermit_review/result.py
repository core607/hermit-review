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


_THINK_END = "</think>"


def _extract_json(text: str) -> dict:
    cleaned = text or ""
    # 服务端没开 reasoning parser 时，思考文字会混在正文前面，以 </think> 结尾；
    # 里面可能有草稿 JSON，只看最后一个 </think> 之后的部分。
    if _THINK_END in cleaned:
        cleaned = cleaned.rsplit(_THINK_END, 1)[1]
    cleaned = cleaned.strip()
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


def finalize_comment(body: str, footer: str = "") -> str:
    """截断到评论长度上限；footer 接在最后，截断时也保留。"""
    limit = MAX_COMMENT_CHARS - len(footer)
    if len(body) > limit:
        suffix = "\n\n（评论过长，已截断）\n"
        body = body[: limit - len(suffix)].rstrip() + suffix
    return body + footer


def _format_duration(seconds: float) -> str:
    seconds = round(seconds)
    return f"{seconds // 60} 分 {seconds % 60} 秒" if seconds >= 60 else f"{seconds} 秒"


def render_footer(*, head_sha: str | None = None, model: str | None = None,
                  duration_s: float | None = None, review_id: str | None = None,
                  disclaimer: bool = True) -> str:
    """评论末尾的脚标：AI 生成提示，加上提交、模型、用时、评审 ID（日志里按 ID 能搜到这次评审）。"""
    parts = ["AI 生成，仅供参考"] if disclaimer else []
    if head_sha:
        parts.append(f"提交 `{head_sha[:12]}`")
    if model:
        parts.append(f"模型 {sanitize(model).replace('`', '')}")
    if duration_s is not None:
        parts.append(f"用时 {_format_duration(duration_s)}")
    if review_id:
        parts.append(f"评审 ID `{review_id}`")
    # 前面空一行：紧跟在文字下面的 --- 会被 Markdown 当成标题下划线，把上一行变成大标题
    return "\n\n---\n\n" + " · ".join(parts) + "\n" if parts else ""


def _optional_text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def parse_review(text: str) -> Review:
    data = _extract_json(text)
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


def render_markdown(review: Review, head_sha: str | None = None, *, partial: bool = False,
                    model: str | None = None, duration_s: float | None = None,
                    review_id: str | None = None) -> str:
    footer = render_footer(head_sha=head_sha, model=model, duration_s=duration_s, review_id=review_id)
    lines = ["## AI 代码评审", ""]
    if partial:
        lines += ["仅部分评审：补丁或变更清单超过上限，未覆盖全部改动。", ""]
    lines += [sanitize(review.summary) or "（没有总结）", ""]
    if not review.findings:
        lines.append("在已评审的改动中没有发现需要处理的问题。" if partial else "没有发现需要处理的问题。")
        return finalize_comment("\n".join(lines) + "\n", footer)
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
    return finalize_comment("\n".join(lines).rstrip() + "\n", footer)
