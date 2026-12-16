"""Bounded cross-process reuse for explicitly registered inline local reads."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from contextlib import contextmanager, suppress
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

from mcp_discovery import _schema_runtime, _schema_scope
from mcp_operation_values import local_read_cancelled
from mcp_profiles import PURE_LOCAL_READS

_SLOTS = 512
_MAX_RESULT_BYTES = 256 * 1024
_MAX_INPUT_BYTES = 4 * 1024 * 1024


def _encode(value):
    return json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


def _open_owned(path: Path, flags: int):
    fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise PermissionError("read-cache file ownership or mode")
    except OSError:
        os.close(fd)
        raise
    return fd


@contextmanager
def _lock(path: Path):
    import fcntl

    try:
        fd = _open_owned(path, os.O_RDWR | os.O_CREAT)
    except OSError:
        yield False
        return
    try:
        cancelled = local_read_cancelled.get()
        try:
            if cancelled is None:
                fcntl.flock(fd, fcntl.LOCK_EX)
            else:
                while not cancelled.is_set():
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        cancelled.wait(0.01)
                else:
                    raise InterruptedError("local_read_cancelled")
        except InterruptedError:
            raise
        except OSError:
            yield False
        else:
            yield True
    finally:
        os.close(fd)


def _read(path: Path, key: bytes):
    try:
        with os.fdopen(_open_owned(path, os.O_RDONLY), "rb") as stream:
            record = stream.read(_MAX_RESULT_BYTES + 66)
        if len(record) > _MAX_RESULT_BYTES + 65:
            return None
        digest, body = record.split(b"\n", 1)
        if digest != hashlib.sha256(key + body).hexdigest().encode():
            return None
        result = json.loads(body)
        if isinstance(result, dict) and result.get("status") == "ok":
            return result
    except (OSError, ValueError, RecursionError):
        pass
    return None


def _write(path: Path, key: bytes, result: dict) -> None:
    temporary = None
    try:
        body = _encode(result)
        if len(body) > _MAX_RESULT_BYTES:
            return
        # A killed writer can leave at most one temporary file per slot. Only
        # the owner of the slot lock creates or removes that file.
        temporary = path.with_suffix(".tmp")
        temporary.unlink(missing_ok=True)
        fd = _open_owned(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        with os.fdopen(fd, "wb") as stream:
            stream.write(hashlib.sha256(key + body).hexdigest().encode() + b"\n" + body)
        temporary.replace(path)
    except (OSError, TypeError, ValueError, RecursionError):
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)


class LocalReadCache:
    def __init__(self, directory: Path, identity: bytes):
        self.directory = directory
        self.identity = identity

    @classmethod
    def open(cls, server: str, tool: str, mode: str) -> LocalReadCache | None:
        dependencies = PURE_LOCAL_READS.get((server, tool))
        root = os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT")
        if (
            dependencies is None
            or mode not in {"assist", "reproducible"}
            or not root
            or not Path(root).is_absolute()
            or os.name != "posix"
            or not hasattr(os, "O_NOFOLLOW")
        ):
            return None
        directory = Path(root) / "mcp-inline-reads"
        try:
            stamps = []
            for dependency in dependencies:
                spec = find_spec(dependency)
                if spec is None or not spec.origin:
                    return None
                info = Path(spec.origin).stat()
                stamps.append(
                    (
                        dependency,
                        version(dependency),
                        spec.origin,
                        info.st_mtime_ns,
                        info.st_ctime_ns,
                    )
                )
            directory.mkdir(mode=0o700, parents=False, exist_ok=True)
            info = directory.lstat()
            if (
                not stat.S_ISDIR(info.st_mode)
                or info.st_uid != os.geteuid()
                or info.st_mode & 0o077
            ):
                return None
            identity = _encode([_schema_runtime(), _schema_scope(), server, tool, mode, stamps])
        except (OSError, ImportError, ValueError):
            return None
        return cls(directory, identity)

    def execute(self, arguments: dict, compute):
        try:
            encoded = _encode(arguments)
        except (TypeError, ValueError, RecursionError):
            return compute(), False
        if len(encoded) > _MAX_INPUT_BYTES:
            return compute(), False
        key = hashlib.sha256(self.identity + encoded).digest()
        slot = int.from_bytes(key[:2]) % _SLOTS
        path = self.directory / f"{slot:03x}.json"
        result = _read(path, key)
        if result is not None:
            return result, True
        with _lock(path.with_suffix(".lock")) as locked:
            if locked and (result := _read(path, key)) is not None:
                return result, True
            result = compute()
            if locked and isinstance(result, dict) and result.get("status") == "ok":
                _write(path, key, result)
            return result, False
