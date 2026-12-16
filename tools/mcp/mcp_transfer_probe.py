"""Content hashes for a bounded batch in one read-only remote process."""

import base64
import hashlib
import json
import os
import stat
import sys
import zlib
from functools import lru_cache
from pathlib import Path

from chem_compute_core.runtime_support import remote_python_functions
from mcp_operation_values import quote_linux, quote_linux_args


def _file_stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _open_beneath(root, relative):
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    directory = os.open(root.anchor, directory_flags)
    try:
        for part in (*root.parts[1:], *relative.parts[:-1]):
            following = os.open(part, directory_flags, dir_fd=directory)
            os.close(directory)
            directory = following
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        return os.open(relative.name, flags, dir_fd=directory)
    finally:
        os.close(directory)


def _snapshot(root, name, segment_size=0, payload_limit=None):
    requested = root / name
    path = requested.resolve(strict=True)
    try:
        relative = path.relative_to(root)
    except ValueError:
        raise ValueError("remote_read_policy") from None
    if requested.is_symlink():
        raise ValueError("remote_read_policy")
    if any(
        part.upper() in {"POTCAR", "WAVECAR", "CHGCAR", "LOCPOT"}
        or part.upper().startswith("AECCAR")
        for part in relative.parts
    ):
        raise ValueError("remote_read_policy")
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError("remote_read_policy")
    with os.fdopen(_open_beneath(root, relative), "rb") as stream:
        opened = os.fstat(stream.fileno())
        if _file_stamp(before) != _file_stamp(opened):
            raise ValueError("source_changed")
        digest = hashlib.sha256()
        segments = []
        payload = (
            bytearray() if payload_limit is not None and before.st_size <= payload_limit else None
        )
        remaining = before.st_size
        # A segment call additionally returns a bounded table of whole segments.
        size = segment_size or 1024 * 1024
        while remaining:
            expected = min(size, remaining)
            segment = hashlib.sha256() if segment_size else None
            left = expected
            while left:
                data = stream.read(min(left, 1024 * 1024))
                if not data:
                    raise ValueError("source_changed")
                digest.update(data)
                if payload is not None:
                    payload.extend(data)
                if segment is not None:
                    segment.update(data)
                left -= len(data)
            if segment_size:
                segments.append(segment.hexdigest())
            remaining -= expected
        after = os.fstat(stream.fileno())
    if (
        requested.resolve(strict=True) != path
        or _file_stamp(path.lstat()) != _file_stamp(after)
        or _file_stamp(before)[:2] != _file_stamp(after)[:2]
        or after.st_size < before.st_size
        or (after.st_size == before.st_size and _file_stamp(before) != _file_stamp(after))
    ):
        raise ValueError("source_changed")
    canonical_name = relative.as_posix()
    result = [
        before.st_size,
        digest.hexdigest(),
        canonical_name if canonical_name != name else None,
    ]
    if segment_size:
        result.append(segments)
    elif payload_limit is not None:
        result.append(base64.b64encode(payload).decode("ascii") if payload is not None else None)
    return result


def _probe(root, names, segment_size, payload_limits):
    root = Path(root)
    if root.resolve(strict=True) != root or not root.is_dir():
        raise ValueError("remote_read_policy")
    rows = []
    for name in names:
        try:
            result = _snapshot(root, name, segment_size, payload_limits.get(name))
        except FileNotFoundError:
            result = ["source_missing"]
        except PermissionError:
            result = ["permission"]
        except ValueError as exc:
            result = [str(exc)]
        except (OSError, RuntimeError):
            result = ["source_read_failed"]
        rows.append(result)
    encoded = zlib.compress(json.dumps(rows, separators=(",", ":")).encode(), level=1)
    print("chem_transfer " + base64.b64encode(encoded).decode("ascii"), flush=True)


@lru_cache(maxsize=1)
def _probe_program():
    return (
        "import base64, hashlib, json, os, stat, sys\nfrom pathlib import Path\n"
        "try:\n    import zlib\nexcept ImportError:\n    sys.exit(127)\n"
        + remote_python_functions(_file_stamp, _open_beneath, _snapshot, _probe)
        + "\n_probe(sys.argv[1], json.loads(sys.argv[2]), int(sys.argv[3]), json.loads(sys.argv[4]))"
    )


def batch_probe_command(root, names, segment_size=0, payload_limits=None):
    command = "exec python3 -I -c " + quote_linux_args(
        [
            _probe_program(),
            root,
            json.dumps(names),
            str(segment_size),
            json.dumps(payload_limits or {}),
        ]
    )
    return "bash -lc " + quote_linux(command)


def decode_probe_rows(output, expected_rows):
    prefix = "chem_transfer "
    frames = [line[len(prefix) :] for line in output.splitlines() if line.startswith(prefix)]
    if len(frames) != 1:
        raise ValueError("invalid transfer probe frame")
    decoder = zlib.decompressobj()
    try:
        data = decoder.decompress(base64.b64decode(frames[0], validate=True), 1 << 20)
    except zlib.error as exc:
        raise ValueError("invalid transfer probe compression") from exc
    if not decoder.eof or decoder.unused_data:
        raise ValueError("incomplete or oversized transfer probe frame")
    rows = json.loads(data)
    if not isinstance(rows, list) or len(rows) != expected_rows:
        raise ValueError("invalid transfer probe row count")
    return rows


def _emit_range(root, name, start, length):
    root = Path(root)
    requested = root / name
    if root.resolve(strict=True) != root or requested.resolve(strict=True) != requested:
        raise ValueError("source_changed")
    relative = requested.relative_to(root)
    if any(
        part.upper() in {"POTCAR", "WAVECAR", "CHGCAR", "LOCPOT"}
        or part.upper().startswith("AECCAR")
        for part in relative.parts
    ):
        raise ValueError("remote_read_policy")
    with os.fdopen(_open_beneath(root, relative), "rb") as reader:
        before = os.fstat(reader.fileno())
        if (
            not stat.S_ISREG(before.st_mode)
            or start < 0
            or length < 1
            or start + length > before.st_size
        ):
            raise ValueError("invalid_source_range")
        reader.seek(start)
        data = reader.read(length)
        if (
            len(data) != length
            or _file_stamp(before) != _file_stamp(os.fstat(reader.fileno()))
            or _file_stamp(before) != _file_stamp(requested.lstat())
        ):
            raise ValueError("source_changed")
        sys.stdout.buffer.write(data)


@lru_cache(maxsize=1)
def _range_program():
    return (
        "import os, stat, sys\nfrom pathlib import Path\n"
        + remote_python_functions(_file_stamp, _open_beneath, _emit_range)
        + "\n_emit_range(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))"
    )


def range_probe_command(root, name, start, length):
    command = "exec python3 -I -c " + quote_linux_args(
        [_range_program(), root, name, str(start), str(length)]
    )
    return "bash -lc " + quote_linux(command)
