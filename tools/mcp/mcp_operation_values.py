"""Shared scalar and path helpers for MCP operation adapters."""

from __future__ import annotations

import hashlib
import posixpath
import re
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from contextvars import ContextVar, copy_context
from pathlib import Path
from threading import BoundedSemaphore, Event
from typing import Any

from chem_mcp_shared import JsonDict, remote_read_path_blocker
from chem_mcp_shared import local_command_path as resolve_local_command
from chem_mcp_shared import normalize_remote_target as resolve_remote_target

local_read_check_cancelled = ContextVar("local_read_check_cancelled", default=None)
local_read_cancelled = ContextVar[Event | None]("local_read_cancelled", default=None)
_LOCAL_READ_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="chem-read")
_LOCAL_READ_SLOTS = BoundedSemaphore(16)


def submission_job_id(value: object) -> str | None:
    """Return only an exact Slurm job or array element accepted by the monitor."""
    if isinstance(value, (int, str)) and re.fullmatch(r"[1-9][0-9]{0,19}(?:_[0-9]{1,20})?", str(value)):
        return str(value)
    return None


def ordered_local_reads(handler, requests, workers, *, shared_pool=False):
    """Keep a separate authorization context per item and return in input order."""
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("invalid_local_worker_count")
    if not shared_pool:
        if workers == 1:
            yield from map(handler, requests)
        else:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="chem-read") as pool:
                yield from _ordered_pool_reads(pool, handler, requests, workers)
        return
    yield from _ordered_pool_reads(
        _LOCAL_READ_POOL, handler, requests, workers, slots=_LOCAL_READ_SLOTS,
        check=local_read_check_cancelled.get(),
    )


def _ordered_pool_reads(pool, handler, requests, workers, *, slots=None, check=None):
    pending = deque()
    cancelled = Event() if check is not None else None

    def completed():
        future = pending[0]
        if check is not None:
            while not future.done():
                check()
                wait((future,), timeout=0.05)
            check()
        pending.popleft()
        return future.result()

    try:
        for request in requests:
            if len(pending) == workers:
                yield completed()
            if check is not None:
                check()
            while slots is not None and not slots.acquire(timeout=0.05):
                if check is not None:
                    check()
            try:
                if check is not None:
                    check()
                context = copy_context()
                if cancelled is not None:
                    context.run(local_read_cancelled.set, cancelled)
                future = pool.submit(context.run, handler, request)
            except BaseException:
                if slots is not None:
                    slots.release()
                raise
            if slots is not None:
                future.add_done_callback(lambda _: slots.release())
            pending.append(future)
        while pending:
            yield completed()
    finally:
        # Stop submitting after cancellation. Let entered handlers finish
        # their own cleanup, without touching work in other requests.
        if cancelled is not None:
            cancelled.set()
        for future in pending:
            future.cancel()
        wait(pending)


def parse_marker(stdout: str, marker: str) -> str | None:
    prefix = marker + "|"
    for line in stdout.splitlines():
        if line.startswith(prefix):
            return line.split("|", 1)[1].strip()
    return None


def normalize_remote_path_text(value: str) -> str:
    return value.strip().rstrip("/")


def checked_remote_root(root: object, configured: str | None) -> tuple[str | None, str | None]:
    """Resolve a project namespace without broadening the selected target's scope."""
    if root is None:
        return None, "remote_root_not_configured"
    if (
        not isinstance(root, str) or not root.startswith("/") or root.startswith("//")
        or posixpath.normpath(root) == "/" or root.strip() != root
        or ".." in root.split("/") or any(c in root for c in ("\x00", "\n", "\r"))
    ):
        return None, "invalid_remote_root"
    if configured and (error := remote_read_path_blocker(root, remote_root=configured)):
        return None, error
    return posixpath.normpath(root), None


def execution_status_ok(execution: JsonDict) -> bool:
    from chem_compute_ops.remote_observation import complete_remote_receipt

    if not isinstance(execution, dict):
        return False
    if "exit_code" in execution and (type(execution["exit_code"]) is not int or execution["exit_code"]):
        return False
    if any(execution.get(k) for k in ("timed_out", "stderr_truncated", "stdout_truncated",
                                      "failure_class", "blockers")):
        return False
    if "queue" in execution:
        queue = execution["queue"]
        return (execution.get("queue_complete") is not False and isinstance(queue, dict)
                and complete_remote_receipt(queue, allow_fixture=True, require_exit_code=False))
    if "status" in execution:
        return execution["status"] in {"fixture", "completed", "ok"}
    results = execution.get("results")
    return bool(results) and all(isinstance(item, dict) and execution_status_ok(item) for item in results)


def path_basename(path: str) -> str:
    normalized = path.rstrip("/\\")
    return re.split(r"[/\\]", normalized)[-1] if normalized else normalized


def positive_int(value: object, *, default: int) -> int:
    try:
        parsed = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def remote_path_under(path: str, parent: str) -> bool:
    normalized_path = normalize_remote_path_text(path)
    normalized_parent = normalize_remote_path_text(parent)
    return normalized_path == normalized_parent or normalized_path.startswith(
        normalized_parent + "/"
    )


def invalid_remote_artifact_pattern(name: str) -> bool:
    normalized = name.replace("\\", "/")
    return (
        not name
        or "\x00" in name
        or "\n" in name
        or "\r" in name
        or normalized.startswith("/")
        or ".." in normalized.split("/")
    )


def local_command_path(tool_id: str) -> str:
    return resolve_local_command(tool_id)


def quote_linux(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"


def quote_linux_args(values: list[str]) -> str:
    return " ".join(quote_linux(value) for value in values)


def local_checksum(*, path: Path, algorithm: str) -> JsonDict:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "status": "ok",
        "location": "local",
        "path": str(path),
        "algorithm": algorithm,
        "hexdigest": digest.hexdigest(),
        "size": path.stat().st_size,
        "qualification_boundary": "checksum verifies bytes only; not artifact promotion or scientific success",
        "can_promote_to_success": False,
    }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def optional_string(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def parse_float_values(text: str) -> list[float]:
    return [
        float(match) for match in re.findall(r"[+-]?(?:\d+\.\d+|\.\d+|\d+)(?:[Ee][+-]?\d+)?", text)
    ]


def normalize_remote_target(target: str | None) -> str:
    return resolve_remote_target(target)


def compact_text(text: str, max_chars: int = 500) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3] + "..."


def classify_tool_side_effect(tool_id: str) -> str:
    lower = tool_id.lower()
    if lower in {"git", "uv", "python", "pip", "node", "npm", "pnpm", "npx"}:
        return "P1_local_process"
    if lower in {"7z", "pdflatex", "xelatex", "lualatex", "latex", "bibtex", "biber"}:
        return "P2_local_file_write"
    if lower in {"rclone", "rsync", "scp", "sftp", "ssh"}:
        return "P3_transfer_or_remote"
    return "P2_local_science_tool"
