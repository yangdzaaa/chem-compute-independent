"""Read the final spinor-frame magnetization tables from VASP OUTCAR."""

from __future__ import annotations

import math
import re
from pathlib import Path

from chem_compute_core.log_stream import scan_text_log
from chem_compute_core.runtime_support import JsonDict


def final_spinor_moment(path: Path, *, ions: int, expected_sha256: str) -> JsonDict:
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    axis = None
    rows = 0
    summed = 0.0
    valid = False

    def consume(text: str) -> None:
        nonlocal axis, rows, summed, valid
        for line in text.splitlines():
            if re.search(r"^\s*vasp\.\d|\bIteration\s+\d+\(\s*1\)", line):
                totals.clear()
                counts.clear()
                axis = None
            if match := re.fullmatch(r"\s*magnetization\s+\(([xyz])\)\s*", line, re.I):
                axis = match[1].lower()
                counts[axis] = counts.get(axis, 0) + 1
                totals.pop(axis, None)
                rows, summed, valid = 0, 0.0, True
                continue
            if axis is None:
                continue
            fields = line.split()
            if not fields or (not fields[0].isdigit() and fields[0] != "tot"):
                continue
            try:
                if len(fields) < 5 or not all(math.isfinite(float(token)) for token in fields[1:]):
                    raise ValueError
                value = float(fields[-1])
            except ValueError:
                valid = False
                continue
            if fields[0] == "tot":
                # The printed per-ion moments and the total are independently rounded.
                if valid and rows == ions and abs(value - summed) <= 0.00051 * (ions + 1):
                    totals[axis] = value
                axis = None
            else:
                rows += 1
                valid = valid and int(fields[0]) == rows
                summed += value

    identity = scan_text_log(path, consume)
    if (identity["truncated"] or not identity["source_unchanged"]
            or identity["source_sha256"] != expected_sha256):
        raise ValueError("magnetic_outcar_changed_or_truncated")
    if ions < 1 or set(totals) != {"x", "y", "z"} or set(counts.values()) != {1}:
        raise ValueError("complete_final_magnetization_tables_required")
    return {"spinor_moment_mu_b": [totals[xyz] for xyz in "xyz"],
            "outcar_sha256": identity["source_sha256"], "ion_count": ions}
