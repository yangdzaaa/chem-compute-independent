"""Recognize the standard ionic-velocity block in collected VASP structures."""

from __future__ import annotations

import math


def is_ionic_velocity_block(lines: list[str], atom_count: int) -> bool:
    rows = [line.split() for line in lines if line.strip()]
    if rows and len(rows[0]) == 1 and rows[0][0].lower() in {"d", "direct", "c", "cartesian"}:
        rows = rows[1:]
    if len(rows) != atom_count or any(len(row) != 3 for row in rows):
        return False
    try:
        return all(math.isfinite(float(value)) for row in rows for value in row)
    except ValueError:
        return False
