"""拉取 PR 到独占工作区；认证只用于获准的 HTTPS 抓取。"""

from __future__ import annotations

import asyncio
import base64
import codecs
import logging
import os
import re
import shutil
import signal
import stat
import sys
import tempfile
import time
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO
from urllib.parse import urlsplit

log = logging.getLogger(__name__)

DIFF_CHAR_LIMIT = 200_000
MANIFEST_CHAR_LIMIT = 50_000
WORKSPACE_PREFIX = "hermit-review-"
_WORKSPACE_MARKER = ".hermit-review-lease"
_MARKER_CONTENT = b"hermit-review workspace v1\n"
_LAST_SWEEP: dict[Path, float] = {}
_AGENT_FILES = frozenset(
    {".codebuddy", "codebuddy.md", "codebuddy.mdc", "agents.md", "agents.mdc", "codebuddy.local.md"}
)
DEFAULT_PROTOCOLS = "https:http:ssh"


class GitError(RuntimeError):
    def __init__(self, message: str, *, returncode: int | None = None):
        super().__init__(message)
        self.returncode = returncode


@dataclass
class Workspace:
    path: Path
    head_sha: str
    base_sha: str
    diff: str
    diff_truncated: bool
    changed_files: str = ""
    manifest_truncated: bool = False
    _lease: BinaryIO | None = field(default=None, repr=False, compare=False)

    def cleanup(self) -> None:
        if self._lease is None:
            remove_tree(self.path)
            return
        lease = self._lease
        self._lease = None
        with suppress(FileNotFoundError):
            _remove_workspace(self.path.parent, lease)


def _make_writable_and_retry(func, path, exc):
    path = Path(path)
    if path.is_symlink():
        raise exc[1] if isinstance(exc, tuple) else exc
    path.chmod(path.stat().st_mode | stat.S_IWRITE)
    func(path)


def remove_tree(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    elif path.exists():
        if os.name == "nt":
            callbacks = {"onexc" if sys.version_info >= (3, 12) else "onerror": _make_writable_and_retry}
            shutil.rmtree(path, **callbacks)
            return
        try:
            shutil.rmtree(path)
        except PermissionError:
            # Deleting entries needs write permission on their parent directories.
            path.chmod(path.stat().st_mode | stat.S_IRWXU)
            for directory, children, _ in os.walk(path, onerror=_raise_os_error):
                for child in children:
                    child_path = Path(directory, child)
                    if not child_path.is_symlink():
                        child_path.chmod(child_path.stat().st_mode | stat.S_IRWXU)
            shutil.rmtree(path)


def _raise_os_error(error: OSError) -> None:
    raise error


def _lock_lease(lease: BinaryIO) -> None:
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(lease.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _remove_workspace(root: Path, lease: BinaryIO) -> None:
    try:
        remove_tree(root / "repo")
        # A held marker protects the repository during traversal. Windows needs
        # the marker handle closed before unlinking it.
    finally:
        lease.close()
    (root / _WORKSPACE_MARKER).unlink(missing_ok=True)
    root.rmdir()


def sweep_stale(base_dir: str | None = None, max_age_hours: float = 6) -> int:
    """只清理有所有权标记、过期且没有活动评审持锁的目录。"""
    cutoff = time.time() - max_age_hours * 3600
    removed = 0
    for root in Path(base_dir or tempfile.gettempdir()).glob(f"{WORKSPACE_PREFIX}*"):
        try:
            marker = root / _WORKSPACE_MARKER
            owner = root.lstat()
            if not stat.S_ISDIR(owner.st_mode):
                continue
            if hasattr(os, "getuid") and owner.st_uid != os.getuid():
                continue
            marker_info = marker.lstat()
            if not stat.S_ISREG(marker_info.st_mode) or marker_info.st_mtime >= cutoff:
                continue
            with marker.open("r+b") as lease:
                try:
                    _lock_lease(lease)
                except OSError:
                    continue
                if lease.read(len(_MARKER_CONTENT) + 1) != _MARKER_CONTENT:
                    continue
                _remove_workspace(root, lease)
            removed += 1
        except FileNotFoundError:
            continue
        except OSError as exc:
            log.warning("工作目录清理失败：%s (%s)", root, exc.strerror or type(exc).__name__)
    return removed


def _validate_url(url: str, allow_protocols: str) -> tuple[str, str | None]:
    if not url or any(ord(char) <= 32 for char in url) or "\\" in url:
        raise GitError("仓库地址不合法")
    try:
        parsed = urlsplit(url)
        scheme = parsed.scheme
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        raise GitError("仓库地址不合法") from None
    if parsed.password is not None or parsed.username is not None and scheme != "ssh":
        raise GitError("仓库地址不能内嵌凭据")
    if scheme not in allow_protocols.split(":") or scheme not in {"http", "https", "ssh", "file"}:
        raise GitError("仓库地址必须使用获准的显式 URL 协议")
    if parsed.query or parsed.fragment or not parsed.path or parsed.path.startswith("//"):
        raise GitError("仓库地址不合法")
    if scheme == "file":
        if parsed.netloc or not parsed.path.startswith("/"):
            raise GitError("只允许本机 file URL")
        return scheme, None
    if not hostname or "%" in parsed.netloc:
        raise GitError("仓库地址缺少有效主机名")
    host = f"[{hostname}]" if ":" in hostname else hostname
    if port is not None and (scheme, port) not in {("https", 443), ("http", 80)}:
        host = f"{host}:{port}"
    return scheme, f"{scheme}://{host}"


def _sq_quote(text: str) -> str:
    # 和 git 自己的 sq_quote 一致：单引号包起来，' 和 ! 转义。
    return "'" + text.replace("'", "'\\''").replace("!", "'\\!'") + "'"


def _git_env(protocols: str, origin: str | None = None, username: str | None = None,
             token: str | None = None) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith("GIT_")}
    settings = {"http.followRedirects": "false", "credential.helper": ""}
    if token and origin:
        basic = base64.b64encode(f"{username or 'oauth2'}:{token}".encode()).decode()
        settings[f"http.{origin}/.extraHeader"] = f"Authorization: Basic {basic}"
    # 配置经 GIT_CONFIG_PARAMETERS 传，效果同 git -c，但令牌不会出现在进程参数里。
    # 用 'key=value' 的老格式：GIT_CONFIG_COUNT 要 git 2.31+，这个老格式从 1.7 起都认，
    # 新版 git 也继续兼容。键里的 origin 已是小写，老版本把整个键转小写也不影响匹配。
    # GIT_CONFIG_GLOBAL 要 2.32+，更老的 git 仍会读 ~/.gitconfig，但上面这几项是命令行级，
    # 优先级最高，不会被它覆盖。
    env.update(GIT_ALLOW_PROTOCOL=protocols, GIT_TERMINAL_PROMPT="0", GIT_CONFIG_NOSYSTEM="1",
               GIT_CONFIG_GLOBAL=os.devnull,
               GIT_CONFIG_PARAMETERS=" ".join(_sq_quote(f"{key}={value}") for key, value in settings.items()))
    return env


def _authorized_origin(url: str, protocols: str, token: str | None, trusted: str | None) -> str | None:
    scheme, origin = _validate_url(url, protocols)
    if not token or scheme == "file":
        return None
    # 令牌默认只发往 HTTPS。内网平台只有 HTTP 时，须把受信 origin 显式写成 http://，
    # 视为调用方接受令牌明文传输；https 的仓库地址不会因此降级。
    if scheme not in ("https", "http") or not trusted:
        raise GitError("使用 Git 令牌必须提供受信 origin")
    trusted_scheme, trusted_origin = _validate_url(trusted.rstrip("/") + "/", "https:http")
    if scheme != trusted_scheme:
        raise GitError("仓库地址与受信 origin 的协议不一致")
    if origin != trusted_origin or urlsplit(trusted).path not in {"", "/"}:
        raise GitError("仓库不在 Git 令牌授权的 origin")
    return origin


async def _read_pipe(stream: asyncio.StreamReader, limit: int) -> tuple[str, bool]:
    decode = codecs.getincrementaldecoder("utf-8")(errors="replace")
    parts = []
    truncated = False
    while chunk := await stream.read(32 * 1024):
        if not truncated:
            text = decode.decode(chunk)
            parts.append(text[:limit])
            truncated = len(text) > limit
            limit -= len(parts[-1])
    if not truncated:
        tail = decode.decode(b"", final=True)
        parts.append(tail[:limit])
        truncated = len(tail) > limit
    return "".join(parts), truncated


async def _kill_git(proc: asyncio.subprocess.Process) -> None:
    with suppress(ProcessLookupError):
        if os.name != "nt":
            os.killpg(proc.pid, signal.SIGKILL)
        elif proc.returncode is None:
            # Git for Windows can launch helpers of its own; terminate its tree.
            killer = await asyncio.create_subprocess_exec(
                "taskkill", "/PID", str(proc.pid), "/T", "/F",
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
            )
            _, _ = await asyncio.wait_for(killer.communicate(), 5)
            if proc.returncode is None:
                proc.kill()


async def _git_output(*args: str, cwd: Path | None = None, env: dict[str, str],
                      timeout: float = 300, limit: int = 64_000) -> tuple[str, bool]:
    spawn = asyncio.create_task(asyncio.create_subprocess_exec(
        "git", *args, cwd=cwd, env=env, start_new_session=os.name != "nt",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    ))
    try:
        proc = await asyncio.shield(spawn)
    except asyncio.CancelledError:
        proc = await spawn
        with suppress(asyncio.TimeoutError, OSError):
            await _kill_git(proc)
            await asyncio.wait_for(proc.communicate(), 5)
        raise

    async def collect():
        assert proc.stdout is not None and proc.stderr is not None  # 上面都设成了 PIPE
        out, err, _ = await asyncio.gather(
            _read_pipe(proc.stdout, limit), _read_pipe(proc.stderr, 4000), proc.wait()
        )
        return out, err

    collect_task = asyncio.create_task(collect())
    try:
        out, (err, _) = await asyncio.wait_for(asyncio.shield(collect_task), timeout)
    except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
        try:
            await _kill_git(proc)
        except (OSError, asyncio.TimeoutError):
            with suppress(ProcessLookupError):
                proc.kill()
        finally:
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(collect_task, 5)
        if isinstance(exc, asyncio.TimeoutError):
            raise GitError(f"git {args[0]} 超时（{timeout}s）") from None
        raise
    if proc.returncode != 0:
        detail = err.strip()[:500] if err.strip() else f"退出码 {proc.returncode}"
        raise GitError(f"git {args[0]} 失败：{detail}", returncode=proc.returncode)
    return out


async def _git(*args: str, cwd: Path | None = None, env: dict[str, str], timeout: float = 300) -> str:
    output, truncated = await _git_output(*args, cwd=cwd, env=env, timeout=timeout)
    if truncated:
        raise GitError(f"git {args[0]} 输出超过上限")
    return output


async def _check_ref(ref: str, env: dict[str, str], timeout: float) -> None:
    if not ref.startswith("refs/"):
        raise GitError("源引用必须是完整的 refs/... 引用")
    try:
        await _git("check-ref-format", ref, env=env, timeout=timeout)
    except GitError as exc:
        if exc.returncode is None:
            raise
        raise GitError("无效的 Git 引用") from None


async def _has_commit(sha: str, cwd: Path, env: dict[str, str], timeout: float) -> bool:
    try:
        # Require the supplied object ID itself to refer to a commit, not a tag.
        return (await _git("cat-file", "-t", sha, cwd=cwd, env=env, timeout=timeout)).strip() == "commit"
    except GitError as exc:
        if exc.returncode is None:
            raise
        return False


def _remove_agent_files(path: Path) -> None:
    for directory, children, files in os.walk(path, onerror=_raise_os_error):
        for name in children[:]:
            if name.casefold() == ".git" or name.casefold() in _AGENT_FILES:
                children.remove(name)
                if name.casefold() != ".git":
                    remove_tree(Path(directory, name))
        for name in files:
            if name.casefold() in _AGENT_FILES:
                remove_tree(Path(directory, name))


async def checkout(repo_url: str, source_branch: str, target_branch: str, *,
                   head_sha: str | None = None, username: str | None = None,
                   token: str | None = None, base_dir: str | None = None,
                   allow_protocols: str = DEFAULT_PROTOCOLS,
                   trusted_git_origin: str | None = None, source_repo_url: str | None = None,
                   source_ref: str | None = None, git_timeout: float = 300) -> Workspace:
    """拉取提交、计算有界 diff；调用方完成评审后要 cleanup()。"""
    if not source_branch or source_branch.startswith("-") or not target_branch or target_branch.startswith("-"):
        raise GitError("源分支或目标分支不合法")
    if head_sha is not None:
        if not re.fullmatch(r"(?:[a-fA-F0-9]{40}|[a-fA-F0-9]{64})", head_sha):
            raise GitError("head_sha 必须是完整的提交 ID")
        head_sha = head_sha.lower()
    if git_timeout <= 0:
        raise ValueError("git_timeout 必须为正")
    local_env = _git_env("")
    source_ref = source_ref or f"refs/heads/{source_branch}"
    await _check_ref(source_ref, local_env, git_timeout)
    await _check_ref(f"refs/heads/{target_branch}", local_env, git_timeout)
    origin = _authorized_origin(repo_url, allow_protocols, token, trusted_git_origin)
    source_url = source_repo_url or repo_url
    _validate_url(source_url, allow_protocols)
    started = time.monotonic()
    parent = Path(base_dir or tempfile.gettempdir()).resolve()
    if started - _LAST_SWEEP.get(parent, float("-inf")) >= 3600:
        # Reclaim leftovers during long-lived workers too, outside the event loop.
        _LAST_SWEEP[parent] = started
        await asyncio.to_thread(sweep_stale, str(parent))
    root = Path(tempfile.mkdtemp(prefix=WORKSPACE_PREFIX, dir=parent))
    path = root / "repo"
    try:
        lease = (root / _WORKSPACE_MARKER).open("x+b")
    except OSError:
        root.rmdir()
        raise
    try:
        lease.write(_MARKER_CONTENT)
        lease.flush()
        lease.seek(0)
        _lock_lease(lease)
        target_env = _git_env(allow_protocols, origin, username, token)
        # A fork never receives the target repository's credentials. Private
        # forks can be fetched via a PR ref exposed by the target platform.
        source_env = target_env if source_url == repo_url else _git_env(allow_protocols)
        log.info("拉取代码：%s %s -> %s 到 %s", source_branch, target_branch,
                 head_sha[:12] if head_sha else "该分支最新提交", path)
        await _git("clone", "--single-branch", "--no-tags", "--no-checkout", "--template=",
                   "-c", "core.symlinks=false", "--branch", target_branch,
                   "--end-of-options", repo_url, str(path), env=target_env, timeout=git_timeout)
        if not head_sha or not await _has_commit(head_sha, path, local_env, git_timeout):
            refspec = f"{source_ref}:refs/hermit/head"
            try:
                await _git("fetch", "--no-tags", "--end-of-options", source_url, refspec,
                           cwd=path, env=source_env, timeout=git_timeout)
            except GitError as exc:
                if not head_sha or exc.returncode is None:
                    raise
            if head_sha and not await _has_commit(head_sha, path, local_env, git_timeout):
                await _git("fetch", "--no-tags", "--end-of-options", source_url, head_sha,
                           cwd=path, env=source_env, timeout=git_timeout)
                if not await _has_commit(head_sha, path, local_env, git_timeout):
                    raise GitError("head_sha 指向的对象不是提交")

        local = {"cwd": path, "env": local_env, "timeout": git_timeout}
        await _git("checkout", "--quiet", "--detach", head_sha or "refs/hermit/head", "--", **local)
        head = (await _git("rev-parse", "HEAD", **local)).strip()
        if head_sha is not None and head != head_sha:
            raise GitError("实际检出的提交与 head_sha 不一致")
        try:
            base = (await _git("merge-base", head, f"refs/remotes/origin/{target_branch}", **local)).strip()
        except GitError as exc:
            if exc.returncode == 1:
                raise GitError("源提交和目标分支没有共同祖先") from None
            raise
        diff_args = ("--no-ext-diff", "--no-textconv", f"{base}..{head}", "--")
        diff, truncated = await _git_output("diff", *diff_args, limit=DIFF_CHAR_LIMIT, **local)
        manifest, manifest_truncated = await _git_output("diff", "--name-status", *diff_args,
                                                        limit=MANIFEST_CHAR_LIMIT, **local)
        if manifest_truncated:
            manifest = manifest.rpartition("\n")[0]
        _remove_agent_files(path)
    except BaseException:
        try:
            _remove_workspace(root, lease)
        except OSError:
            log.exception("评审准备失败后未能清理工作区")
        raise
    log.info("代码就绪：head=%s base=%s diff=%d 字%s，用时 %.1fs", head[:12], base[:12], len(diff),
             "（已截断）" if truncated else "", time.monotonic() - started)
    return Workspace(path, head, base, diff, truncated, manifest, manifest_truncated, lease)
