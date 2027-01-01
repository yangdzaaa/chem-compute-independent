"""Read one ORCA job for a fixed-geometry state check, never borrowing an earlier SCF."""

from __future__ import annotations

import math
import posixpath
import re
from collections.abc import Callable
from typing import Any

from .electronic_methods import NORMAL_END, RUN_ERROR, echoed_methods
from .irc import ANGSTROM_TABLE, endpoint_record, printed_frame
from .results import (
    OPTIMIZATION_CONVERGED,
    OPTIMIZATION_FAILURE,
    SCAN_FAILURE,
    SCAN_STEP,
    contains_gaussian_output,
    current_segment,
    electronic_route,
    final_energy_records,
    observe_scan_coordinate,
    printed_spin_values,
    printed_state_values,
    printed_vibrations,
    termination_evidence,
    without_credits,
)

_observe: Callable[[str, str], dict[str, Any]] = endpoint_record
_SCF = re.compile(r"(?i)\bSCF CONVERGED AFTER\b")
_FAILED = re.compile(r"(?i)\bSCF (?:(?:HAS )?NOT CONVERGED|DID NOT CONVERGE|FAILED)\b")


def _scan_point_frame(point: str) -> tuple[list[int], list[list[float]], float] | None:
    """A step's final electronic result must be supported inside that step."""
    if OPTIMIZATION_CONVERGED not in point or SCAN_FAILURE.search(point) or _FAILED.search(point):
        return None
    records = list(final_energy_records(point))
    if not records or records[-1][1] is None:
        return None
    tail = point[records[-2][0]:] if len(records) > 1 else point
    markers = list(_SCF.finditer(tail))
    if len(markers) != 1 or markers[0].start() >= tail.find("FINAL SINGLE POINT ENERGY"):
        return None
    stop = markers[0].start()
    headers = list(ANGSTROM_TABLE.finditer(tail, 0, stop))
    if not headers:
        return None
    try:
        atoms, coords = printed_frame(tail, "scan", headers[-1].end(), stop)
    except (KeyError, ValueError):
        return None
    if not all(math.isfinite(v) for row in coords for v in row):
        return None
    return atoms, coords, records[-1][1]


def _spin_table(tail: str) -> dict[str, Any]:
    """Keep damaged tables distinct from an absent optional analysis."""
    tables = list(re.finditer(r"(?im)^[ \t]*MULLIKEN ATOMIC CHARGES AND SPIN POPULATIONS[ \t\r]*$", tail))
    if not tables:
        return {}
    blocks = [_population_block(tail[header.end():tables[i + 1].start() if i + 1 < len(tables) else None])
              for i, header in enumerate(tables)]
    return blocks[0] if all(block == blocks[0] for block in blocks) else {"rows": []}


def _population_block(text: str) -> dict[str, Any]:
    rows: list[tuple[str, str, str]] = []
    table: dict[str, Any] = {}
    for line in text.splitlines():
        if not line.strip("- \t"):
            continue
        if re.match(r"\s*Sum of (atomic charges|spin populations)", line, re.I):
            total = re.fullmatch(r"\s*Sum of (atomic charges|spin populations)\s*[:=]\s*(\S+)\s*", line, re.I)
            if not total:
                return {"rows": []}
            key = "charge" if total[1].lower() == "atomic charges" else "spin"
            if key in table:
                return {"rows": []}
            table[key] = total[2]
            continue
        if table:
            break
        match = re.fullmatch(r"\s*(\d+)\s+([A-Za-z]+)\s*:\s+(\S+)\s+(\S+)\s*", line)
        if not match or match[1] != str(len(rows)):
            return {"rows": []}
        rows.append((match[2], match[3], match[4]))
    return {**table, "rows": rows} if "charge" in table else {"rows": []}


def orbital_links(segment: str, issues: list[str]) -> dict[str, str]:
    """Only use echoed names. A local copy of the output may have been renamed."""
    result: dict[str, str] = {}
    for directive, key in (("moinp", "restart_file"), ("base", "orbital_base")):
        directives = re.findall(
            rf'(?im)^[ \t]*(?:\|[ \t]*\d+>[ \t]*)?%{directive}\b([^\r\n]*)', segment,
        )
        if not directives:
            continue
        match = re.fullmatch(r'\s+"([^"]+)"\s*(?:#.*)?', directives[0])
        if len(directives) != 1 or not match or not match[1].strip():
            issues.append("orca_ambiguous_orbital_source")
        else:
            result[key] = match[1]
    if "orbital_base" in result:
        result["checkpoint"] = result.pop("orbital_base") + ".gbw"
    elif len(inputs := re.findall(r"(?im)^[ \t]*NAME\s*=\s*(\S+)\.inp[ \t\r]*$", segment)) == 1:
        result["checkpoint"] = inputs[0] + ".gbw"
    if ("restart_file" in result and "checkpoint" in result
            and posixpath.normpath(result["restart_file"]) == posixpath.normpath(result["checkpoint"])):
        issues.append("orca_orbital_input_output_alias")
    return result


def read_state(
    text: str, index: int | None, *, include_scan: bool = False, _bounds: tuple[list[tuple[int, int]], int] | None = None,
) -> dict[str, Any]:
    segment, source = current_segment(text, index, _bounds=_bounds)
    if contains_gaussian_output(segment):
        raise ValueError("orca_log_contains_gaussian_output")
    segment = without_credits(segment)
    issues: list[str] = []
    normal, after = termination_evidence(segment)
    if end := NORMAL_END.search(segment):
        segment = segment[:end.end()]
    route = electronic_route(segment)
    steps = list(re.finditer(SCAN_STEP.pattern, segment, re.I | re.M))
    current = segment[steps[-1].end():] if steps else segment
    energies = list(final_energy_records(current))
    energy = energies[-1][1] if energies else None
    # A previous cycle may have printed good spin data and then a failed final SCF.
    tail = current[energies[-2][0]:] if len(energies) > 1 else current
    scf_markers = list(_SCF.finditer(tail))
    failed = bool(_FAILED.search(segment))
    if failed:
        issues.append("scf_unconverged")
    elif energy is None or len(scf_markers) != 1 or scf_markers[0].start() >= tail.find("FINAL SINGLE POINT ENERGY"):
        issues.append("scf_evidence_missing")
    optimization = bool(steps or re.search(r"(?i)\b(?:verytight|tight|loose|c)?opt(?:ts)?\b", route))
    optimized = OPTIMIZATION_CONVERGED in current
    if OPTIMIZATION_FAILURE.search(segment):
        issues.append("optimization_unconverged")
    elif optimization and not optimized:
        issues.append("optimization_completion_missing")
    elif not steps and optimized and current.rfind("FINAL SINGLE POINT ENERGY") < current.rfind(OPTIMIZATION_CONVERGED):
        issues.append("stationary_energy_missing")
    elif optimized and len(energies) > 1 and "CARTESIAN COORDINATES (ANGSTROEM)" not in tail:
        issues.append("stationary_geometry_missing")
    elif not optimized and len(energies) > 1:
        issues.append("multiple_single_point_energies")
    if not normal or after or RUN_ERROR.search(segment):
        issues.append("incomplete_or_failed_job")
    methods = echoed_methods(segment, route)
    if (methods["multireference_methods"] or methods["correlated_methods"]
            or re.search(r"(?i)\b(?:IRC|TDDFT|CIS|MP2|CCSD|QM/MM|BSSE|COUNTERPOISE)\b", route)):
        issues.append("unsupported_electronic_scope")
    if re.search(r"(?im)^(?:[ \t]*\|\s*\d+>\s*)?[ \t]*%(?:basis|method|casscf|tddft|rel|qmmm|mrci)\b", segment):
        issues.append("unsupported_electronic_scope")
    if re.search(r"(?im)^[ \t]*(?:\|\s*\d+>\s*)?%cpcm\b", segment):
        # A named solvent alone cannot identify custom dielectric/cavity overrides.
        issues.append("solvent_block_requires_review")
    result: dict[str, Any] = dict(segment=source, normal_termination=normal, energy_hartree=energy, route=route,
                  scf_converged=False if failed else None if "scf_evidence_missing" in issues else True,
                  optimization_converged=False if "optimization_unconverged" in issues else True if optimized else None,
                  blockers=issues)
    if steps:
        contiguous = all(step[1] is not None and int(step[1]) == n for n, step in enumerate(steps, 1))
        prefix = 0
        atoms = None
        points = []
        for n, step in enumerate(steps, 1):
            stop = steps[n].start() if n < len(steps) else len(segment)
            block = segment[step.end():stop]
            coordinate_evidence: dict[str, Any] = {}
            for line in block.splitlines():
                observe_scan_coordinate(coordinate_evidence, line)
            if issue := coordinate_evidence.get("coordinate_error"):
                issues.append(issue)
                break
            observed = _scan_point_frame(block)
            if step[1] is None or int(step[1]) != n or observed is None:
                break
            ordered, coordinates, point_energy = observed
            if include_scan:
                points.append(dict(point=n, frame_index=n - 1, energy_hartree=point_energy,
                                   positions_angstrom=coordinates, constraints=coordinate_evidence.get("coordinates", [])))
            if atoms is not None and atoms != ordered:
                # With no atom map there is no defensible choice of which
                # inventory belongs to the intended scan.
                issues.append("scan_ordered_atoms_mismatch")
                prefix = 0
                break
            atoms = ordered
            prefix = n
        result["scan_progress"] = {
            "current_point": int(steps[-1][1]) if steps[-1][1] else None,
            "completed_prefix": prefix, "sequence_consistent": contiguous,
        }
        if len(steps) < 2 or not contiguous:
            issues.append("scan_sequence_incomplete")
        if prefix < len(steps):
            issues.append("scan_point_convergence_unverified")
        if "CARTESIAN COORDINATES (ANGSTROEM)" not in current or SCAN_FAILURE.search(current):
            issues.append("scan_endpoint_unverified")
        if not issues and prefix == len(steps):
            if include_scan:
                result["scan_points"] = points
            result["scan_endpoint"] = {"point": int(steps[-1][1]), "energy_hartree": energy}
    if issues:
        return result
    restart = bool(re.search(r"(?i)\bMOREAD\b", route) or re.search(
        r"(?im)^[ \t]*(?:\|\s*\d+>\s*)?%moinp\b", segment,
    ))
    result.update(orbital_links(segment, issues))
    record = _observe(segment, "boundary_observation")
    if include_scan and "isotope_masses_amu" in record:
        result["isotope_masses_amu"] = record["isotope_masses_amu"]
    counts = printed_state_values(segment, "Number of Electrons", 0)
    references = set(re.findall(r"(?im)^[ \t]*Hartree-Fock type\s+HFTyp\s+\.+\s+(\w+)", segment))
    if len(counts) > 1 or None in counts:
        issues.append("mixed_electron_counts")
    if len(references) != 1:
        issues.append("reference_not_confirmed")
    elif next(iter(references)).upper() not in {"RHF", "UHF", "ROHF", "RKS", "UKS", "ROKS"}:
        issues.append("unsupported_reference")
    tail = tail[scf_markers[0].end():]
    # Only the final converged SCF can support the comparison. Neither a
    # later spin print nor a repeated verdict resolves conflicting evidence.
    spin = set(printed_spin_values(tail))
    if len(spin) > 1:
        issues.append("conflicting_spin_diagnostics")
    verdicts = {v.lower() for v in re.findall(
        r"(?im)^[ \t]*(?:the[ \t]+)?wave[ \t]*function[ \t]+is[ \t]+(unstable|stable)[.! \t\r]*$", tail,
    )}
    if "unstable" in verdicts:
        issues.append("wavefunction_unstable")
    modes = printed_vibrations(current[current.rfind(OPTIMIZATION_CONVERGED):] if optimized else current)
    frequency = modes["vibfreqs"] or re.search(r"(?i)\b(?:an|num)?freq\b", route)
    result.update(
        electron_count=counts.pop() if len(counts) == 1 else None,
        reference=references.pop().upper() if len(references) == 1 else None,
        restart_requested=restart, energy_label="FINAL SINGLE POINT ENERGY",
        evaluated_frame=record.get("evaluated_frame"),
        state=record["state"], frames=record["frames"], local=_spin_table(tail),
        s2=spin.pop() if len(spin) == 1 else None,
        wavefunction_stability="stable" in verdicts if len(verdicts) == 1 else None,
        frequency_count=len(modes["vibfreqs"]), imaginary_count=sum(v < 0 for v in modes["vibfreqs"]),
        frequency_invalid=bool(frequency and modes.get("vibration_table_count") != 1),
        role="scan_endpoint" if steps else "frequency" if frequency
        else "optimization" if optimized else "single_point",
    )
    return result
