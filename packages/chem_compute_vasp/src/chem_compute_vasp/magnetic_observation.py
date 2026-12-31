"""Read the final collinear or spinor-frame magnetization tables from VASP OUTCAR."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence

from chem_compute_core.runtime_support import JsonDict

from chem_compute_vasp.execution_settings import OutcarSettings


def review_spinor_axis(moment: JsonDict, axis: Sequence[float], policy: JsonDict, label: str) -> JsonDict:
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


def magnetization_collector(
    *, collinear: bool = False, static_comparison: bool = False,
) -> tuple[Callable[[str], None], Callable[[JsonDict], JsonDict]]:
    """Attach table parsing to the caller's OUTCAR scan, retaining only the final iteration."""
    totals: dict[str, tuple[int, float, float]] = {}
    counts: dict[str, int] = {}
    moments: list[float] = []
    elements: list[str] = []
    ion_counts: list[int] = []
    spin_conflict = False
    columns = None
    axis = None
    rows = 0
    summed = 0.0
    valid = False
    force_headers = 0
    first_table: tuple[int | None, tuple[float, ...], float | None] | None = None
    # Static comparisons already match the settings against both OUTCAR and XML.
    log = OutcarSettings() if collinear and not static_comparison else None

    def complete_table() -> bool:
        total = totals.get("x")
        return (
            valid and rows == len(moments) and rows > 0 and math.isfinite(summed)
            and (rows == 1 or total is not None or (static_comparison and columns == 2))
            and (total is None or abs(total[1] - summed) <= 0.00051 * (rows + 1))
        )

    def snapshot() -> tuple[int | None, tuple[float, ...], float | None]:
        return columns, tuple(moments), totals["x"][1] if "x" in totals else None

    def consume(text: str) -> None:
        nonlocal force_headers, first_table
        nonlocal axis, rows, summed, valid, spin_conflict, columns
        if log is not None and ("MAGMOM" in text or "vasp." in text):
            log.consume(text)
        for line in text.splitlines():
            header = re.match(r"\s*vasp\.\d", line)
            if header:
                spin_conflict = False
                elements.clear()
                ion_counts.clear()
            if collinear and "VRHFIN" in line and (species := re.match(r"\s*VRHFIN\s*=\s*([A-Z][a-z]?)\s*:", line)):
                elements.append(species[1])
            if collinear and "ions per type" in line:
                values = line.partition("=")[2].split()
                ion_counts[:] = [int(x) if x.isdecimal() and len(x) < 12 else -1 for x in values] or [-1]
            if header or ("Iteration" in line and re.search(r"\bIteration\s+\d+\(\s*\d+\)", line)):
                totals.clear()
                counts.clear()
                moments.clear()
                axis = None
                force_headers = 0
                first_table = None
            if collinear and "TOTAL-FORCE" in line:
                force_headers += 1
                # VASP can reprint the final projection after the energy summary.
                # Only a complete pre-force table can authenticate that repeat.
                if counts == {"x": 1} and complete_table():
                    first_table = snapshot()
                axis = None
            if collinear and "=" in line and re.search(
                r"\b(?:ISPIN\s*=\s*1\b|(?:LSORBIT|LNONCOLLINEAR)\s*=\s*\.?T)", line, re.I
            ):
                spin_conflict = True
            if line.lstrip().lower().startswith("magnetization"):
                match = re.fullmatch(r"\s*magnetization\s+\(([xyz])\)\s*", line, re.I)
                if not match:
                    if collinear and re.match(r"\s*magnetization\s*\(", line, re.I):
                        counts["invalid"] = 1
                    continue
                axis = match[1].lower()
                counts[axis] = counts.get(axis, 0) + 1
                if collinear:
                    moments.clear()
                totals.pop(axis, None)
                rows, summed, valid = 0, 0.0, True
                columns = None
                continue
            if axis is None:
                continue
            fields = line.split()
            if collinear and fields[:3] == ["#", "of", "ion"]:
                valid &= not rows and columns is None
                columns = len(fields) - 2
                valid &= columns >= 3 and fields[-1] == "tot"
                continue
            if collinear and rows and (not fields or (not fields[0].isdigit() and fields[0] != "tot")):
                if not line.strip().startswith("-"):
                    axis = None
                continue
            if not fields or (not fields[0].isdigit() and fields[0] != "tot"):
                continue
            try:
                # Some archived comparison records retain only index and tot.
                # Never reinterpret a short row under a full orbital header.
                if static_comparison and columns is None and not rows and len(fields) == 2:
                    columns = 2
                width_ok = len(fields) == columns if collinear else len(fields) >= 5
                if not width_ok or not all(math.isfinite(float(token)) for token in fields[1:]):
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
                valid = valid and fields[0] == str(rows)
                summed += value
                if collinear:
                    moments.append(value)

    def result(summary: JsonDict) -> JsonDict:
        if summary["truncated"] or not summary["source_unchanged"]:
            raise ValueError("magnetic_outcar_changed_or_truncated")
        ions = summary["nions"] or 0
        if collinear:
            if not summary["completed"] or summary["error_markers"] or not summary["electronic_cycles"]["last_cycle_converged"]:
                raise ValueError("completed_scf_required_for_site_magnetization")
            if static_comparison and summary["nions"] is None:
                ions = summary["force_row_count"]
            repeated = (
                counts == {"x": 2} and force_headers == 1 and first_table == snapshot()
                and (summary.get("final_ionic_step") or {}).get("force_table_is_final")
            )
            if spin_conflict or (counts != {"x": 1} and not repeated):
                raise ValueError("final_collinear_magnetization_table_required")
            # VASP omits the 'tot' row for a single ion.
            if len(moments) != ions or not complete_table():
                raise ValueError("complete_site_magnetization_table_required")
            if ion_counts and (min(ion_counts) < 0 or sum(ion_counts) != ions):
                raise ValueError("magnetic_source_species_count_mismatch")
            if elements and ion_counts and len(elements) != len(ion_counts):
                raise ValueError("magnetic_source_species_table_incomplete")
            reported_seeds = []
            if log is not None:
                for current, prior in ((log.echo, log.prior_echo), (log.parameters, log.prior_parameters)):
                    if "MAGMOM" in current:
                        reported_seeds.append(current["MAGMOM"])
                    reported_seeds.extend(prior.get("MAGMOM", []))
            return {
                "moments_mu_b": moments,
                "projection_table_format": "site_totals_only" if columns == 2 else "orbital_resolved",
                "reported_seeds": reported_seeds,
                "table_count_final_iteration": counts["x"],
                "outcar_species": (
                    [el for el, count in zip(elements, ion_counts, strict=True) for _ in range(count)]
                    if elements and ion_counts else None
                ),
                "outcar_sha256": summary["source_sha256"],
                "final_ionic_step": summary.get("final_ionic_step") or {},
            }
        if (ions < 1 or set(totals) != {"x", "y", "z"} or set(counts.values()) != {1}
                or any(rows != ions or abs(value - summed) > 0.00051 * (ions + 1)
                       for rows, value, summed in totals.values())):
            raise ValueError("complete_final_magnetization_tables_required")
        return {"spinor_moment_mu_b": [totals[xyz][1] for xyz in "xyz"],
                "outcar_sha256": summary["source_sha256"], "ion_count": ions}

    return consume, result
