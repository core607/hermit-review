"""日志：每条日志都带上评审 ID，方便按一次请求筛出完整过程。

用法：
    from hermit_review.logs import setup_logging
    setup_logging()          # 或者自己配 handler，记得 addFilter(ReviewContextFilter())

日志格式里的 [a1b2c3d4 owner/repo#12@0123456789ab] 就是评审 ID + PR + 提交，
grep a1b2c3d4 就能看到这次评审从入队、拉代码、模型每一步到出结果的全部日志。
"""

from __future__ import annotations

import contextvars
import logging
import uuid
from contextlib import contextmanager

LOG_FORMAT = "%(asctime)s %(levelname)s [%(review)s] %(name)s: %(message)s"

_current: contextvars.ContextVar[str] = contextvars.ContextVar("hermit_review_context", default="-")


def new_review_id() -> str:
    return uuid.uuid4().hex[:12]


def current_context() -> str:
    return _current.get()


@contextmanager
def review_context(review_id: str, pr_key: str = "", head_sha: str = ""):
    """在这个 with 里产生的日志（包括里面 create_task 出去的协程）都会带上评审 ID。"""
    label = review_id
    if pr_key:
        label += f" {pr_key}" + (f"@{head_sha[:12]}" if head_sha else "")
    token = _current.set(label)
    try:
        yield label
    finally:
        _current.reset(token)


class ReviewContextFilter(logging.Filter):
    """给日志记录加上 review 字段。要加在 handler 上（加在 logger 上对子 logger 不生效）。"""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "review"):
            record.review = _current.get()
        return True


def setup_logging(level: int = logging.INFO, handler: logging.Handler | None = None) -> None:
    """复用宿主已配置的 handler；不改宿主格式，也不重复添加过滤器。"""
    root = logging.getLogger()
    if handler is None and not root.handlers:
        handler = logging.StreamHandler()
    if handler is not None:
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        root.addHandler(handler)  # logging already deduplicates identical handlers.
    hosts = (root, logging.getLogger("uvicorn"), logging.getLogger("uvicorn.error"),
             logging.getLogger("uvicorn.access"))
    for existing in {item for logger in hosts for item in logger.handlers}:
        if not any(isinstance(added, ReviewContextFilter) for added in existing.filters):
            existing.addFilter(ReviewContextFilter())
    root.setLevel(level)
