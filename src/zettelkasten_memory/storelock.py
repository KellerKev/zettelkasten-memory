"""Cross-process locking and atomic writes for store files.

Several agents (two MCP servers started by two editor sessions, a LangGraph
worker and a CLI, ...) can point at the same store file. Each holds its own
copy in memory, so without coordination the last one to save silently wipes
out what the others wrote. Two pieces fix that:

- ``store_lock(path)``: an exclusive advisory lock on ``<path>.lock``, held
  across "read what is on disk, change it, write it back". It is a separate
  file because the store itself is replaced by rename on every save, which
  would orphan a lock taken on it. Within one process the lock is re-entrant
  and shared by every thread (an ``fcntl``/``msvcrt`` lock alone does not
  exclude threads of the same process); across processes it is the OS lock.
- ``atomic_write(path, data)``: write a uniquely named temporary file in the
  same directory, fsync it, rename it over the target and fsync the directory.
  Two writers can never collide on one temporary name, and a crash leaves the
  old file or the new one, never a torn mix. The file is created 0600.

``file_stamp(path)`` identifies the on-disk version (inode, size, mtime), so a
holder can tell whether someone else wrote the file since it last read it.

Advisory locks only bind processes that use them; every writer in this
package does. On platforms with neither ``fcntl`` nor ``msvcrt`` locking is a
no-op with a one-time warning.
"""

from __future__ import annotations

import contextlib
import logging
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Iterator

logger = logging.getLogger(__name__)

try:  # POSIX
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows
    _fcntl = None
try:  # Windows
    import msvcrt as _msvcrt
except ImportError:
    _msvcrt = None

DEFAULT_TIMEOUT = 30.0


class StoreLockedError(TimeoutError):
    """Another process held the store's lock for longer than the timeout."""


class StoreConflictError(RuntimeError):
    """The store file was changed by another writer since this instance last
    read or wrote it, and saving now would silently discard that change."""


class _PathLock:
    """One per resolved lock path per process: a thread lock plus the OS lock,
    taken once on first entry and released on last exit."""

    def __init__(self, lock_path: str) -> None:
        self.lock_path = lock_path
        self._tlock = threading.RLock()
        self._depth = 0
        self._fh = None

    def acquire(self, timeout: float) -> None:
        if not self._tlock.acquire(timeout=max(0.0, timeout)):
            raise StoreLockedError(f"timed out waiting for {self.lock_path} (held in this process)")
        try:
            if self._depth == 0:
                self._fh = _os_lock(self.lock_path, timeout)
            self._depth += 1
        except BaseException:
            self._tlock.release()
            raise

    def release(self) -> None:
        try:
            self._depth -= 1
            if self._depth == 0 and self._fh is not None:
                _os_unlock(self._fh)
                self._fh = None
        finally:
            self._tlock.release()


_registry: dict[str, _PathLock] = {}
_registry_guard = threading.Lock()
_warned_no_lock = False


def _lock_for(path: str | Path) -> _PathLock:
    key = str(Path(str(path) + ".lock").resolve())
    with _registry_guard:
        lock = _registry.get(key)
        if lock is None:
            lock = _registry[key] = _PathLock(key)
        return lock


def _os_lock(lock_path: str, timeout: float):
    global _warned_no_lock
    Path(lock_path).parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    fh = os.fdopen(fd, "r+b")
    if _fcntl is None and _msvcrt is None:  # pragma: no cover
        if not _warned_no_lock:
            logger.warning("no file locking on this platform; concurrent writers are not excluded")
            _warned_no_lock = True
        return fh
    deadline = time.monotonic() + max(0.0, timeout)
    delay = 0.01
    while True:
        try:
            if _fcntl is not None:
                _fcntl.flock(fh.fileno(), _fcntl.LOCK_EX | _fcntl.LOCK_NB)
            else:  # pragma: no cover - Windows
                fh.seek(0)
                _msvcrt.locking(fh.fileno(), _msvcrt.LK_NBLCK, 1)
            return fh
        except OSError:
            if time.monotonic() >= deadline:
                fh.close()
                raise StoreLockedError(
                    f"another process holds {lock_path}; gave up after {timeout:.0f}s"
                ) from None
            time.sleep(delay)
            delay = min(delay * 2, 0.2)


def _os_unlock(fh) -> None:
    try:
        if _fcntl is not None:
            _fcntl.flock(fh.fileno(), _fcntl.LOCK_UN)
        elif _msvcrt is not None:  # pragma: no cover - Windows
            fh.seek(0)
            _msvcrt.locking(fh.fileno(), _msvcrt.LK_UNLCK, 1)
    finally:
        fh.close()


@contextlib.contextmanager
def store_lock(path: str | Path, timeout: float = DEFAULT_TIMEOUT) -> Iterator[None]:
    """Hold the exclusive lock for the store at *path* (re-entrant per process)."""
    lock = _lock_for(path)
    lock.acquire(timeout)
    try:
        yield
    finally:
        lock.release()


@contextlib.contextmanager
def store_lock_unless_busy(path: str | Path, timeout: float = DEFAULT_TIMEOUT) -> Iterator[bool]:
    """Hold the store's lock (yields True), unless another thread of this process holds
    it (yields False without waiting). Then this process holds the OS lock already, so no
    other process can be writing; waiting could deadlock with a thread that holds the
    store lock and waits for a lock the caller holds."""
    lock = _lock_for(path)
    if not lock._tlock.acquire(blocking=False):
        yield False
        return
    try:
        if lock._depth == 0:
            lock._fh = _os_lock(lock.lock_path, timeout)
        lock._depth += 1
    except BaseException:
        lock._tlock.release()
        raise
    try:
        yield True
    finally:
        lock.release()


def file_stamp(path: str | Path) -> tuple[int, int, int] | None:
    """(inode, size, mtime_ns) of *path*, or None if it does not exist."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return None
    return (st.st_ino, st.st_size, st.st_mtime_ns)


def atomic_write(path: str | Path, data: bytes) -> None:
    """Replace *path* with *data* atomically (unique temp file + rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise
    _fsync_dir(path.parent)


def _fsync_dir(directory: Path) -> None:
    if os.name != "posix":  # pragma: no cover
        return
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:  # pragma: no cover
        return
    try:
        os.fsync(fd)
    except OSError:  # pragma: no cover - some filesystems refuse directory fsync
        pass
    finally:
        os.close(fd)
