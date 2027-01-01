"""Read project-resolved MD archives without allocating their full size limits."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path


def read_pinned(
    path: Path,
    expected_sha256: str | None,
    budget: int,
    *,
    error: str,
    size_error: str | None = None,
) -> bytes:
    """Size the read from the opened file, then verify exactly the bytes returned."""
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if size > budget:
            raise ValueError(size_error or error)
        data = stream.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError(error)
    return data
