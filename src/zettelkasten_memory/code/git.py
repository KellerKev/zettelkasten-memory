"""The little git plumbing the code index needs: where a repository's root is,
what it is called, which commit it is at, and every file with its blob id as it
is in the working tree (so a file the agent just edited, or created and not
yet added, is seen at once)."""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path


class GitError(RuntimeError):
    pass


def git(root: str | Path, *args: str, input: bytes | None = None, check: bool = True) -> bytes:
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), *args],
            input=input,
            capture_output=True,
            timeout=120,
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0", "LC_ALL": "C"},
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GitError(f"git {args[0]} failed: {exc}") from exc
    if check and proc.returncode != 0:
        raise GitError(f"git {' '.join(args[:2])}: {proc.stderr.decode(errors='replace').strip()}")
    return proc.stdout


def repo_root(path: str | Path) -> Path | None:
    """The top of the git work tree containing *path*, or None."""
    p = Path(path).expanduser()
    if p.is_file():
        p = p.parent
    if not p.is_dir():
        return None
    try:
        out = git(p, "rev-parse", "--show-toplevel").decode().strip()
    except GitError:
        return None
    return Path(out).resolve() if out else None


_REMOTE = re.compile(
    r"""^(?:[a-z+]+://)?          # scheme
        (?:[^@/]+@)?              # user@
        (?P<host>[^/:]+)          # host
        (?::\d+)?                 # :port
        [:/]                      # scp-style ':' or '/'
        (?P<path>.+?)             # owner/repo (maybe deeper)
        (?:\.git)?/?$""",
    re.X,
)


def remote_identity(url: str) -> str | None:
    """'owner/repo' from a remote URL, lower-case: the same for an SSH and an
    HTTPS clone, so two checkouts of one project share their memories."""
    m = _REMOTE.match(url.strip())
    if not m:
        return None
    parts = [p for p in m.group("path").split("/") if p]
    if len(parts) < 2:
        return None
    return "/".join(parts[-2:]).lower()


def repo_identity(root: str | Path) -> str:
    """A stable name for the repository at *root*: 'owner/repo' from its
    origin remote (else its first remote), else 'local/<directory name>'."""
    try:
        remotes = git(root, "remote").decode().split()
    except GitError:
        remotes = []
    for name in (["origin"] if "origin" in remotes else []) + remotes:
        url = git(root, "config", "--get", f"remote.{name}.url", check=False).decode().strip()
        ident = remote_identity(url) if url else None
        if ident:
            return ident
    return "local/" + Path(root).resolve().name.lower()


def head(root: str | Path) -> str:
    """The commit checked out ('' in a repository with no commits yet)."""
    return git(root, "rev-parse", "--verify", "-q", "HEAD", check=False).decode().strip()


def branch(root: str | Path) -> str:
    return git(root, "branch", "--show-current", check=False).decode().strip()


@dataclass(frozen=True)
class TrackedFile:
    path: str  # relative to the root, '/'-separated
    blob: str  # git blob id of the content as it is in the working tree
    size: int


def list_files(root: str | Path) -> list[TrackedFile]:
    """Every file git knows (tracked) or would add (untracked, not ignored),
    as it is on disk now. Blob ids of unchanged tracked files come from the
    index; changed and new files are hashed (git hash-object), so the result
    always describes the working tree."""
    root = Path(root)
    staged: dict[str, str] = {}
    for rec in git(root, "ls-files", "-s", "-z").split(b"\0"):
        if not rec:
            continue
        meta, _, path = rec.partition(b"\t")
        mode, blob, _stage = meta.split(b" ")
        if mode == b"160000":  # a submodule, not a file
            continue
        staged[path.decode("utf-8", "surrogateescape")] = blob.decode()
    def _paths(*args: str) -> list[str]:
        return [
            p.decode("utf-8", "surrogateescape")
            for p in git(root, *args).split(b"\0")
            if p
        ]

    deleted = set(_paths("ls-files", "-d", "-z"))
    changed = set(_paths("ls-files", "-m", "-z")) - deleted
    untracked = _paths("ls-files", "-o", "--exclude-standard", "-z")
    to_hash = [p for p in sorted(changed | set(untracked)) if (root / p).is_file()]
    if to_hash:
        out = git(root, "hash-object", "--no-filters", "--stdin-paths",
                  input="\n".join(to_hash).encode("utf-8", "surrogateescape") + b"\n")
        for p, blob in zip(to_hash, out.decode().split()):
            staged[p] = blob
    files = []
    for path, blob in staged.items():
        if path in deleted:
            continue
        full = root / path
        try:
            st = full.lstat()
        except OSError:
            continue
        if not full.is_file() or full.is_symlink():
            continue
        files.append(TrackedFile(path, blob, st.st_size))
    files.sort(key=lambda f: f.path)
    return files
