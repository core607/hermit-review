"""把 PR 的代码拉到一个临时目录，并算出这次 PR 的 diff。

令牌不写进远程地址、不出现在命令行参数里，而是通过 GIT_CONFIG_* 环境变量
临时注入一个 Authorization 请求头，所以不会落进 .git/config，模型读不到。
需要 git >= 2.31。
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import shutil
import stat
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

DIFF_CHAR_LIMIT = 200_000
WORKSPACE_PREFIX = "review-"
# 仓库里这些目录是 agent 自己的配置（权限规则、hooks、自定义模型地址……），
# 出现在被评审的代码里就是不可信的，拉下来以后直接删掉，避免被 PR 作者利用
AGENT_CONFIG_DIRS = (".codebuddy",)
# 只允许这些协议拉代码（ext::、file:// 等都不行）。本地测试时可以传 allow_protocols="file"
DEFAULT_PROTOCOLS = "https:http:ssh"


class GitError(RuntimeError):
    pass


@dataclass
class Workspace:
    path: Path
    head_sha: str
    base_sha: str
    diff: str
    diff_truncated: bool

    def cleanup(self) -> None:
        remove_tree(self.path)


def _make_writable_and_retry(func, path, _exc):
    # Windows 上 .git/objects 里的文件是只读的，rmtree 会失败，改成可写再删一次
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except OSError:
        pass


def remove_tree(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    elif path.exists():
        if sys.version_info >= (3, 12):
            shutil.rmtree(path, onexc=_make_writable_and_retry)
        else:
            shutil.rmtree(path, onerror=_make_writable_and_retry)


def sweep_stale(base_dir: str | None = None, max_age_hours: float = 6) -> int:
    """删除超过时限的残留工作目录（进程崩溃、被杀时来不及清理的）。服务启动时调用一次。"""
    root = Path(base_dir or tempfile.gettempdir())
    cutoff = time.time() - max_age_hours * 3600
    removed = 0
    for entry in root.glob(f"{WORKSPACE_PREFIX}*"):
        try:
            if entry.is_dir() and entry.stat().st_mtime < cutoff:
                remove_tree(entry)
                removed += 1
        except OSError:
            continue
    return removed


def _auth_env(username: str | None, token: str | None,
              allow_protocols: str = DEFAULT_PROTOCOLS) -> dict[str, str]:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"  # 认证失败直接报错，不要卡在交互输入上
    env["GIT_ALLOW_PROTOCOL"] = allow_protocols
    if token:
        basic = base64.b64encode(f"{username or 'oauth2'}:{token}".encode()).decode()
        env["GIT_CONFIG_COUNT"] = "1"
        env["GIT_CONFIG_KEY_0"] = "http.extraHeader"
        env["GIT_CONFIG_VALUE_0"] = f"Authorization: Basic {basic}"
    return env


async def _git(*args: str, cwd: Path | None = None, env: dict[str, str] | None = None,
               timeout: float = 300) -> str:
    started = time.monotonic()
    proc = await asyncio.create_subprocess_exec(
        "git", *args, cwd=cwd, env=env,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise GitError(f"git {args[0]} 超时（{timeout}s）")
    except asyncio.CancelledError:   # 评审被取消（比如 PR 有了新提交）：别留下还在下载的 git
        proc.kill()
        await proc.wait()
        raise
    if proc.returncode != 0:
        raise GitError(f"git {args[0]} 失败：{err.decode(errors='replace').strip()[-500:]}")
    log.debug("git %s 完成，%.1fs", " ".join(a for a in args if "://" not in a)[:200],
              time.monotonic() - started)
    return out.decode(errors="replace")


def _check_ref(name: str, what: str) -> None:
    # 分支名来自 webhook，以 - 开头会被 git 当成参数
    if not name or name.startswith("-"):
        raise GitError(f"{what}不合法：{name!r}")


async def _has_commit(sha: str, cwd: Path, env: dict[str, str]) -> bool:
    try:
        await _git("cat-file", "-e", f"{sha}^{{commit}}", cwd=cwd, env=env)
        return True
    except GitError:
        return False


async def checkout(repo_url: str, source_branch: str, target_branch: str, *,
                   head_sha: str | None = None, username: str | None = None,
                   token: str | None = None, base_dir: str | None = None,
                   allow_protocols: str = DEFAULT_PROTOCOLS) -> Workspace:
    """部分克隆（文件内容用到才下载），切到 PR 的提交，算出相对目标分支的 diff。

    出错时会清理掉临时目录再抛异常；成功时由调用方负责 workspace.cleanup()。
    """
    _check_ref(source_branch, "源分支")
    _check_ref(target_branch, "目标分支")
    if head_sha:
        _check_ref(head_sha, "提交")
    started = time.monotonic()
    path = Path(tempfile.mkdtemp(prefix=WORKSPACE_PREFIX, dir=base_dir))
    env = _auth_env(username, token, allow_protocols)
    log.info("拉取代码：%s %s -> %s 到 %s", source_branch, target_branch,
             head_sha[:12] if head_sha else "HEAD", path)
    try:
        # core.symlinks=false：仓库里的符号链接检出成普通文本文件，模型没法借它读到仓库外面
        await _git("clone", "--filter=blob:none", "--no-checkout", "-c", "core.symlinks=false",
                   "--branch", source_branch, "--end-of-options", repo_url, str(path), env=env)
        await _git("fetch", "origin", "--end-of-options", target_branch, cwd=path, env=env)
        # webhook 里的提交通常就是源分支最新的；不在本地（推送很快、源分支又变了）才单独拉
        if head_sha and not await _has_commit(head_sha, path, env):
            await _git("fetch", "origin", "--end-of-options", head_sha, cwd=path, env=env)
        ref = head_sha or "HEAD"
        await _git("checkout", "--quiet", "--detach", ref, "--", cwd=path, env=env)
        head = (await _git("rev-parse", "HEAD", cwd=path)).strip()
        base = (await _git("merge-base", "HEAD", f"origin/{target_branch}", cwd=path, env=env)).strip()
        diff = await _git("diff", f"{base}..{head}", cwd=path, env=env)
        for name in AGENT_CONFIG_DIRS:
            remove_tree(path / name)
    except BaseException:
        remove_tree(path)
        raise
    truncated = len(diff) > DIFF_CHAR_LIMIT
    if truncated:
        diff = diff[:DIFF_CHAR_LIMIT]
    log.info("代码就绪：head=%s base=%s diff=%d 字%s，用时 %.1fs", head[:12], base[:12], len(diff),
             "（已截断）" if truncated else "", time.monotonic() - started)
    return Workspace(path=path, head_sha=head, base_sha=base, diff=diff, diff_truncated=truncated)
