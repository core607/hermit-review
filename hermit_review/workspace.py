"""拉取 PR 到独占工作区；认证只用于获准的 HTTPS 抓取。"""

from __future__ import annotations

import asyncio
import base64
import codecs
import logging
import os
import shutil
import signal
import stat
import sys
import tempfile
import time
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

log = logging.getLogger(__name__)

DIFF_CHAR_LIMIT = 200_000
MANIFEST_CHAR_LIMIT = 50_000
WORKSPACE_PREFIX = "hermit-review-"
_WORKSPACE_MARKER = ".hermit-review-lease"
_AGENT_FILES = frozenset(
    {".codebuddy", "codebuddy.md", "codebuddy.mdc", "agents.md", "agents.mdc", "codebuddy.local.md"}
)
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
    changed_files: str = ""
    manifest_truncated: bool = False
    _lease: object | None = field(default=None, repr=False, compare=False)

    def cleanup(self) -> None:
        if self._lease is None:
            remove_tree(self.path)
            return
        lease = self._lease
        self._lease = None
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
        if os.name != "nt":
            # Deleting entries needs write permission on their parent directories.
            path.chmod(path.stat().st_mode | stat.S_IRWXU)
            for directory, children, _ in os.walk(path, onerror=_raise_os_error):
                for child in children:
                    child_path = Path(directory, child)
                    if not child_path.is_symlink():
                        child_path.chmod(child_path.stat().st_mode | stat.S_IRWXU)
            shutil.rmtree(path)
        else:
            callbacks = {"onexc" if sys.version_info >= (3, 12) else "onerror": _make_writable_and_retry}
            shutil.rmtree(path, **callbacks)


def _raise_os_error(error: OSError) -> None:
    raise error


def _lock_lease(lease) -> None:
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(lease.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _remove_workspace(root: Path, lease) -> None:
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
            if root.is_symlink() or marker.is_symlink():
                continue
            if marker.stat().st_mtime >= cutoff:
                continue
            with marker.open("r+b") as lease:
                try:
                    _lock_lease(lease)
                except OSError:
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


def _git_env(protocols: str, origin: str | None = None, username: str | None = None,
             token: str | None = None) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith("GIT_")}
    settings = {"http.followRedirects": "false", "credential.helper": ""}
    if token and origin:
        basic = base64.b64encode(f"{username or 'oauth2'}:{token}".encode()).decode()
        settings[f"http.{origin}/.extraHeader"] = f"Authorization: Basic {basic}"
    env.update(GIT_ALLOW_PROTOCOL=protocols, GIT_TERMINAL_PROMPT="0", GIT_CONFIG_NOSYSTEM="1",
               GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_COUNT=str(len(settings)))
    for index, (key, value) in enumerate(settings.items()):
        env[f"GIT_CONFIG_KEY_{index}"] = key
        env[f"GIT_CONFIG_VALUE_{index}"] = value
    return env


def _authorized_origin(url: str, protocols: str, token: str | None, trusted: str | None) -> str | None:
    scheme, origin = _validate_url(url, protocols)
    if not token or scheme == "file":
        return None
    if scheme != "https" or not trusted:
        raise GitError("使用 Git 令牌必须提供受信 HTTPS origin")
    _, trusted_origin = _validate_url(trusted.rstrip("/") + "/", "https")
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
        else:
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
        raise GitError(f"git {args[0]} 失败：{detail}")
    return out


async def _git(*args: str, cwd: Path | None = None, env: dict[str, str], timeout: float = 300) -> str:
    output, truncated = await _git_output(*args, cwd=cwd, env=env, timeout=timeout)
    if truncated:
        raise GitError(f"git {args[0]} 输出超过上限")
    return output


def _check_ref(name: str, what: str) -> None:
    if not name or name.startswith("-"):
        raise GitError(f"{what}不合法：{name!r}")


async def _has_commit(sha: str, cwd: Path, env: dict[str, str]) -> bool:
    try:
        await _git("cat-file", "-e", f"{sha}^{{commit}}", cwd=cwd, env=env)
        return True
    except GitError:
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
                   trusted_git_origin: str | None = None) -> Workspace:
    """拉取提交、计算有界 diff；调用方完成评审后要 cleanup()。"""
    _check_ref(source_branch, "源分支")
    _check_ref(target_branch, "目标分支")
    if head_sha:
        _check_ref(head_sha, "提交")
    origin = _authorized_origin(repo_url, allow_protocols, token, trusted_git_origin)
    started = time.monotonic()
    root = Path(tempfile.mkdtemp(prefix=WORKSPACE_PREFIX, dir=base_dir))
    path = root / "repo"
    try:
        lease = (root / _WORKSPACE_MARKER).open("x+b")
    except OSError:
        root.rmdir()
        raise
    try:
        lease.write(b"1")
        lease.flush()
        lease.seek(0)
        _lock_lease(lease)
        fetch_env = _git_env(allow_protocols, origin, username, token)
        local_env = _git_env("")
        log.info("拉取代码：%s %s -> %s 到 %s", source_branch, target_branch,
                 head_sha[:12] if head_sha else "HEAD", path)
        # Fetch complete objects before running checkout/diff without networking
        # or credentials. Ignore global filters and skip hooks/templates.
        await _git("clone", "--single-branch", "--no-tags", "--no-checkout", "--template=",
                   "-c", "core.symlinks=false", "--branch", source_branch,
                   "--end-of-options", repo_url, str(path), env=fetch_env)
        await _git("fetch", "--no-tags", "origin", "--end-of-options",
                   f"refs/heads/{target_branch}:refs/hermit/base", cwd=path, env=fetch_env)
        if head_sha and not await _has_commit(head_sha, path, local_env):
            await _git("fetch", "--no-tags", "origin", "--end-of-options", head_sha, cwd=path, env=fetch_env)
        await _git("checkout", "--quiet", "--detach", head_sha or "HEAD", "--", cwd=path, env=local_env)
        head = (await _git("rev-parse", "HEAD", cwd=path, env=local_env)).strip()
        base = (await _git("merge-base", "HEAD", "refs/hermit/base", cwd=path, env=local_env)).strip()
        diff_args = ("--no-ext-diff", "--no-textconv", f"{base}..{head}", "--")
        diff, truncated = await _git_output("diff", *diff_args, cwd=path, env=local_env, limit=DIFF_CHAR_LIMIT)
        manifest, manifest_truncated = await _git_output("diff", "--name-status", *diff_args,
                                                        cwd=path, env=local_env, limit=MANIFEST_CHAR_LIMIT)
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
