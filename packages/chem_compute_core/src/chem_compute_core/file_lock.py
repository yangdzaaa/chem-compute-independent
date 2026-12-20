"""Cross-process file locks shared by local plans, projections and indexes."""

from __future__ import annotations

import os
import stat
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any
from weakref import WeakValueDictionary

_LOCKS: WeakValueDictionary[str, threading.RLock] = WeakValueDictionary()
_LOCKS_GUARD = threading.Lock()


@contextmanager
def project_file_lock(
    path: Path, *, blocking: bool = True, transient: bool = False,
) -> Iterator[None]:
    """Use transient markers only for nonblocking POSIX callers that can retry."""
    ephemeral = transient and not blocking and os.name == "posix"
    lock_path = path.with_name(path.name + ".lock")
    if lock_path.is_symlink():
        raise ValueError("projection_lock_symlink")
    key = str(lock_path)
    with _LOCKS_GUARD:
        lock = _LOCKS.setdefault(key, threading.RLock())
    if not lock.acquire(blocking=blocking):
        raise BlockingIOError("projection_lock_busy")
    try:
        flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        created = False
        try:
            if ephemeral:
                try:
                    fd = os.open(lock_path, flags | os.O_CREAT | os.O_EXCL, 0o600)
                    created = True
                except FileExistsError:
                    try:
                        fd = os.open(lock_path, flags)
                    except FileNotFoundError as exc:
                        raise BlockingIOError("projection_lock_busy") from exc
            else:
                fd = os.open(lock_path, flags | os.O_CREAT, 0o600)
        except OSError as exc:
            if lock_path.is_symlink():
                raise ValueError("projection_lock_symlink") from exc
            raise
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            raise ValueError("projection_lock_not_regular")
        with os.fdopen(fd, "r+b") as handle:
            _lock_file(handle, blocking)
            try:
                # Another process may have unlinked its marker after our open
                # and before flock. Never enter under an obsolete inode.
                if ephemeral:
                    try:
                        current = lock_path.lstat()
                    except FileNotFoundError as exc:
                        raise BlockingIOError("projection_lock_busy") from exc
                    if not os.path.samestat(current, os.fstat(fd)):
                        raise BlockingIOError("projection_lock_busy")
                yield
            finally:
                if created:
                    with suppress(OSError):
                        info = os.fstat(fd)
                        if info.st_nlink == 1 and not info.st_size and os.path.samestat(info, lock_path.lstat()):
                            lock_path.unlink()
                _unlock_file(handle)
    finally:
        lock.release()


def _lock_file(handle: Any, blocking: bool) -> None:
    if sys.platform == "win32":
        import msvcrt

        if os.fstat(handle.fileno()).st_size == 0:
            handle.seek(0)
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK, 1)
        except PermissionError as exc:
            if blocking:
                raise
            raise BlockingIOError("projection_lock_busy") from exc
        return
    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))


def _unlock_file(handle: Any) -> None:
    if sys.platform == "win32":
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        return
    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
