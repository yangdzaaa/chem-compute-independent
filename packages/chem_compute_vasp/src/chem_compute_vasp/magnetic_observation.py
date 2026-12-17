"""Read the final spinor-frame magnetization tables from VASP OUTCAR."""

from __future__ import annotations

import math
import re

from chem_compute_core.runtime_support import JsonDict


def review_spinor_axis(moment: JsonDict, axis, policy: JsonDict, label: str) -> JsonDict:
    """VASP SAXIS convention: M_cartesian = R_z(alpha) R_y(beta) M_spinor."""
    sx, sy, sz = axis
    alpha = math.atan2(sy, sx)
    beta = math.atan2(math.hypot(sx, sy), sz)
    mx, my, mz = moment["spinor_moment_mu_b"]
    norm = math.hypot(mx, my, mz)
    if norm < policy["minimum_moment_mu_b"]:
        raise ValueError("mae_final_moment_too_small:" + label)
    signed_deviation = math.degrees(math.atan2(math.hypot(mx, my), mz))
    deviation = math.degrees(math.atan2(math.hypot(mx, my), abs(mz)))
    reversed_moment = mz < 0
    if deviation > policy["maximum_axis_deviation_deg"]:
        raise ValueError("mae_final_moment_off_requested_axis:" + label)
    rotated_x = math.cos(beta) * mx + math.sin(beta) * mz
    return {
        **moment, "requested_axis_cartesian": list(axis), "moment_magnitude_mu_b": norm,
        "axis_deviation_deg": deviation, "signed_axis_deviation_deg": signed_deviation,
        "moment_reversed": reversed_moment,
        "cartesian_moment_mu_b": [math.cos(alpha) * rotated_x - math.sin(alpha) * my,
                                  math.sin(alpha) * rotated_x + math.cos(alpha) * my,
                                  -math.sin(beta) * mx + math.cos(beta) * mz],
    }


def soc_energy_resolution(energies: dict[str, float], resolutions: dict[str, float | None]) -> JsonDict:
    minimum = min(energies, key=energies.__getitem__)
    rows = {}
    for label, energy in energies.items():
        left, right = resolutions[minimum], resolutions[label]
        bound = 500 * (left + right) if left and right else None
        difference = 1000 * (energy - energies[minimum])
        rows[label] = {
            "difference_from_lowest_printed_mev_per_cell": difference,
            "rounding_bound_mev_per_cell": bound,
            "resolved_above_lowest_printed": None if bound is None else difference > bound,
        }
    return {"lowest_printed_label": minimum, "relative_resolution": rows}


def spinor_moment_collector():
    """Attach spinor table parsing to the caller's existing OUTCAR scan."""
    totals: dict[str, tuple[int, float, float]] = {}
    counts: dict[str, int] = {}
    axis = None
    rows = 0
    summed = 0.0
    valid = False

    def consume(text: str) -> None:
        nonlocal axis, rows, summed, valid
        for line in text.splitlines():
            if re.search(r"^\s*vasp\.\d|\bIteration\s+\d+\(\s*\d+\)", line):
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
                if valid:
                    totals[axis] = (rows, value, summed)
                axis = None
            else:
                rows += 1
                valid = valid and int(fields[0]) == rows
                summed += value

    def result(summary: JsonDict) -> JsonDict:
        if summary["truncated"] or not summary["source_unchanged"]:
            raise ValueError("magnetic_outcar_changed_or_truncated")
        ions = summary["nions"] or 0
        if (ions < 1 or set(totals) != {"x", "y", "z"} or set(counts.values()) != {1}
                or any(rows != ions or abs(value - summed) > 0.00051 * (ions + 1)
                       for rows, value, summed in totals.values())):
            raise ValueError("complete_final_magnetization_tables_required")
        return {"spinor_moment_mu_b": [totals[xyz][1] for xyz in "xyz"],
                "outcar_sha256": summary["source_sha256"], "ion_count": ions}

    return consume, result
