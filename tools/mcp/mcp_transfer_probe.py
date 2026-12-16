"""Content hashes for a bounded batch in one read-only remote process."""

import hashlib
import json
import os
import stat
from functools import lru_cache
from pathlib import Path

from chem_compute_core.runtime_support import remote_python_functions
from mcp_operation_values import quote_linux, quote_linux_args


def _file_stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _snapshot(root, name, segment_size=0):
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
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(path, flags), "rb") as stream:
        opened = os.fstat(stream.fileno())
        if _file_stamp(before) != _file_stamp(opened):
            raise ValueError("source_changed")
        digest = hashlib.sha256()
        segments = []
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
    return result


def _probe(root, names, segment_size):
    root = Path(root)
    if root.resolve(strict=True) != root or not root.is_dir():
        raise ValueError("remote_read_policy")
    for index, name in enumerate(names):
        try:
            result = _snapshot(root, name, segment_size)
        except FileNotFoundError:
            result = ["source_missing"]
        except PermissionError:
            result = ["permission"]
        except ValueError as exc:
            result = [str(exc)]
        except (OSError, RuntimeError):
            result = ["source_read_failed"]
        print("chem_transfer " + json.dumps([index, result], separators=(",", ":")), flush=True)


@lru_cache(maxsize=1)
def _probe_program():
    return (
        "import hashlib, json, os, stat, sys\nfrom pathlib import Path\n"
        + remote_python_functions(_file_stamp, _snapshot, _probe)
        + "\n_probe(sys.argv[1], json.loads(sys.argv[2]), int(sys.argv[3]))"
    )


def batch_probe_command(root, names, segment_size=0):
    command = "exec python3 -I -c " + quote_linux_args(
        [_probe_program(), root, json.dumps(names), str(segment_size)]
    )
    return "bash -lc " + quote_linux(command)
