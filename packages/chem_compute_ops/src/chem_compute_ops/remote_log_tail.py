"""Bounded, read-only log observations over the existing remote runner.

Transport content is consumed in memory; callers persist metadata and recognized
diagnostic codes, never arbitrary log text. No remote file is written.
"""

from __future__ import annotations

import base64
import hashlib
import json
import posixpath
import re
from typing import Any, TypeGuard

from chem_compute_core.runtime_support import quote_linux_args, remote_read_path_blocker

from chem_compute_ops.remote_artifact_manifest import _reject_constant, _unique_object

LOG_TAIL_MAX_BYTES = 32768
LOG_TAIL_MAX_FILES = 4
LOG_TAIL_FRAME_LIMIT = LOG_TAIL_MAX_FILES * (LOG_TAIL_MAX_BYTES * 2 + 1024)
_SCHEMA = "chem.compute.log-tail.v1"
_TAIL_SOURCE = """import base64, errno, hashlib, json, os, stat, sys
workdir, names, limit = sys.argv[1], json.loads(sys.argv[2]), int(sys.argv[3])
previous = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
rows = []
parent = None
try:
    parent = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    for part in workdir.strip("/").split("/"):
        child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
        os.close(parent)
        parent = child
    for name in names:
        row = {"name": name}
        fd = None
        try:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode):
                row["status"] = "unsafe"
            else:
                signature = lambda s: [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]
                version = signature(before)
                if previous.get(name) == version:
                    current = os.stat(name, dir_fd=parent, follow_symlinks=False)
                    if signature(current) == version:
                        row.update(status="not_modified", file_version=version)
                        rows.append(row)
                        continue
                offset = max(0, before.st_size - limit)
                data = os.pread(fd, min(limit, before.st_size), offset)
                if sys.argv[5:6] == ["launch"] and name.startswith("slurm-") and name.endswith(".out"):
                    row["launch"] = base64.b64encode(os.pread(fd, 8192, 0)).decode("ascii")
                if sys.argv[5:6] == ["signals"] and name.startswith("slurm-") and name.endswith(".out"):
                    import re
                    # Count across the file, even when MPI cleanup fills the tail.
                    # A partial scan is explicitly a lower bound.
                    end = min(before.st_size, 64 * 1024 * 1024)
                    head = os.pread(fd, 8192, 0)
                    row["head"] = base64.b64encode(head).decode("ascii")
                    counts = {}
                    first = None
                    phase = None
                    first_phase = None
                    evidence = []
                    with os.fdopen(os.dup(fd), "rb") as stream:
                        while stream.tell() < end:
                            line = stream.readline(min(65536, end - stream.tell()))
                            if not line:
                                break
                            if re.match(rb"^\\s*\\d+\\s+F=", line):
                                phase = "ionic"
                            elif phase != "ionic" and re.match(rb"^\\s*(DAV|RMM|CGA):\\s*\\d+", line):
                                phase = "electronic"
                            elif phase == "startup" and line.strip().lower() == b"entering main loop":
                                # Startup ended. The first solver line may never have been flushed.
                                phase = None
                            elif not phase and re.match(rb"^\\s*(CHEM_START|vasp\\.\\d)", line):
                                phase = "startup"
                            match = re.search(rb"KILLED BY SIGNAL:\\s*(\\d{1,2})\\b", line)
                            if match:
                                signal = int(match[1])
                                counts[signal] = counts.get(signal, 0) + 1
                                if first is None:
                                    first = signal
                                    first_phase = phase
                                if len(evidence) < 8:
                                    evidence.append([stream.tell() - len(line), signal])
                    row["scan"] = dict(counts=counts, first=first, phase=first_phase,
                                       matches=evidence, complete=end == before.st_size)
                after = os.fstat(fd)
                current = os.stat(name, dir_fd=parent, follow_symlinks=False)
                if signature(before) != signature(after) or signature(after) != signature(current) or len(data) != before.st_size - offset:
                    row["status"] = "changed"
                else:
                    row.update(status="observed", size_bytes=before.st_size,
                               offset_bytes=offset, captured_bytes=len(data),
                               truncated=offset > 0, mtime_ns=before.st_mtime_ns,
                               file_version=version, last_line_complete=not data or data.endswith(b"\\n"),
                               tail_sha256=hashlib.sha256(data).hexdigest(),
                               content_base64=base64.b64encode(data).decode("ascii"))
        except OSError as exc:
            row["status"] = "missing" if exc.errno == errno.ENOENT else "unsafe" if exc.errno in (errno.ELOOP, errno.ENOTDIR) else "unavailable"
        finally:
            if fd is not None:
                os.close(fd)
        rows.append(row)
except OSError:
    rows = [{"name": name, "status": "unavailable"} for name in names]
finally:
    if parent is not None:
        os.close(parent)
print(json.dumps({"schema": "chem.compute.log-tail.v1", "files": rows}, separators=(",", ":")))
"""


def _valid_version(version: object) -> TypeGuard[list[int]]:
    return (isinstance(version, list) and len(version) == 5
            and all(type(value) is int and value >= 0 for value in version))


def _reusable_tail(row: dict[str, Any]) -> bool:
    version = row.get("file_version")
    return (row.get("status") == "observed" and _valid_version(version)
            and version[2:4] == [row.get("size_bytes"), row.get("mtime_ns")])


def build_remote_log_tail_command(*, workdir: str, names: list[str], remote_root: str,
                                  previous: list[dict[str, Any]] | None = None,
                                  scan_signals: bool = False, launch_only: bool = False) -> str:
    if remote_read_path_blocker(workdir, remote_root=remote_root):
        raise ValueError("log_tail_workdir_invalid")
    if (
        any(ord(char) < 32 or ord(char) == 127 for char in workdir)
        or posixpath.normpath(workdir) != workdir
        or not 1 <= len(names) <= LOG_TAIL_MAX_FILES
        or len(set(names)) != len(names)
        or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", name) for name in names)
    ):
        raise ValueError("log_tail_request_invalid")
    versions = {}
    for row in previous or []:
        if not isinstance(row, dict):
            continue
        name = row.get("name")
        if name not in names or not _reusable_tail(row):
            continue
        # An unchanged tail says nothing about earlier startup or MPI failures.
        if name.startswith("slurm-") and name.endswith(".out"):
            if (launch_only or scan_signals) and "head" not in row:
                continue
            if scan_signals and "scan" not in row:
                continue
        versions[name] = row["file_version"]
    return quote_linux_args(
        ["python3", "-c", _TAIL_SOURCE, workdir, json.dumps(names), str(LOG_TAIL_MAX_BYTES),
         json.dumps(versions),
         "signals" if scan_signals else "launch" if launch_only else "tail"]
    )


def decode_remote_log_tails(stdout: str, *, names: list[str],
                            previous: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Reject incomplete, changed or oversized transport frames before domain use."""
    if not isinstance(stdout, str):
        raise ValueError("log_tail_response_invalid")
    if len(stdout.encode("utf-8")) > LOG_TAIL_FRAME_LIMIT:
        raise ValueError("log_tail_response_too_large")
    try:
        value = json.loads(stdout, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
        rows = value["files"]
        if value["schema"] != _SCHEMA or not isinstance(rows, list):
            raise ValueError
        if len(rows) != len(names) or [row["name"] for row in rows] != names:
            raise ValueError
        decoded = []
        prior = {row["name"]: row for row in previous or []
                 if isinstance(row, dict) and row.get("name") in names and _reusable_tail(row)}
        for row in rows:
            status = row["status"]
            if status == "not_modified":
                saved = prior.get(row["name"]) or {}
                if not _valid_version(row.get("file_version")) or saved.get("file_version") != row["file_version"]:
                    raise ValueError
                decoded.append({**saved, "reused": True})
                continue
            if status not in {"observed", "missing", "unsafe", "changed", "unavailable"}:
                raise ValueError
            metadata = {"name": row["name"], "status": status}
            if status == "observed":
                content = base64.b64decode(row["content_base64"], validate=True)
                for key in ("size_bytes", "offset_bytes", "captured_bytes", "mtime_ns"):
                    if type(row[key]) is not int or row[key] < 0:
                        raise ValueError
                if (
                    len(content) != row["captured_bytes"]
                    or len(content) > LOG_TAIL_MAX_BYTES
                    or row["offset_bytes"] != max(0, row["size_bytes"] - LOG_TAIL_MAX_BYTES)
                    or row["size_bytes"] - row["offset_bytes"] != len(content)
                    or row["truncated"] is not (row["offset_bytes"] > 0)
                    or row["tail_sha256"] != hashlib.sha256(content).hexdigest()
                ):
                    raise ValueError
                metadata.update(
                    {
                        key: row[key]
                        for key in (
                            "size_bytes",
                            "offset_bytes",
                            "captured_bytes",
                            "mtime_ns",
                            "truncated",
                            "tail_sha256",
                        )
                    }
                )
                metadata["text"] = content.decode("utf-8", errors="replace")
                if "launch" in row and row["name"].startswith("slurm-"):
                    head = base64.b64decode(row["launch"], validate=True)
                    if len(head) != min(8192, row["size_bytes"]):
                        raise ValueError
                    metadata["head"] = head.decode("utf-8", errors="replace")
                if "head" in row and row["name"].startswith("slurm-"):
                    head = base64.b64decode(row["head"], validate=True)
                    if len(head) != min(8192, row["size_bytes"]):
                        raise ValueError
                    metadata["head"] = head.decode("utf-8", errors="replace")
                    scan = row["scan"]
                    if (not isinstance(scan, dict) or set(scan) != {"counts", "first", "phase", "matches", "complete"}
                            or scan["phase"] not in (None, "startup", "electronic", "ionic")
                            or type(scan["complete"]) is not bool
                            or not isinstance(scan["counts"], dict)
                            or any(not re.fullmatch(r"[0-9]{1,2}", k) or type(v) is not int or v < 1
                                   for k, v in scan["counts"].items())
                            or (scan["first"] is not None and type(scan["first"]) is not int)
                            or not isinstance(scan["matches"], list) or len(scan["matches"]) > 8
                            or any(not isinstance(pair, list) or len(pair) != 2 or any(type(n) is not int for n in pair)
                                   for pair in scan["matches"])):
                        raise ValueError
                    metadata["scan"] = scan
                if "file_version" in row:
                    if (not _valid_version(row["file_version"])
                            or row["file_version"][2:4] != [row["size_bytes"], row["mtime_ns"]]
                            or row.get("last_line_complete") is not (not content or content.endswith(b"\n"))):
                        raise ValueError
                    metadata["file_version"] = row["file_version"]
                    metadata["last_line_complete"] = row.get("last_line_complete") is True
                    metadata["reused"] = False
            decoded.append(metadata)
        return decoded
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as exc:
        raise ValueError("log_tail_response_invalid") from exc
