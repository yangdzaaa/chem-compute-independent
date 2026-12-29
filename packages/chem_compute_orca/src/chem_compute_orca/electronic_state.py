"""Read one ORCA job for a fixed-geometry state check, never borrowing an earlier SCF."""

from __future__ import annotations

import re
from collections.abc import Callable
from itertools import pairwise
from typing import Any

from .electronic_methods import NORMAL_END, RUN_ERROR, echoed_methods
from .irc import endpoint_record
from .results import (
    OPTIMIZATION_CONVERGED,
    OPTIMIZATION_FAILURE,
    SCAN_FAILURE,
    SCAN_STEP,
    contains_gaussian_output,
    current_segment,
    electronic_route,
    final_energy_records,
    printed_electronic,
    printed_vibrations,
    termination_evidence,
    without_credits,
)

_observe: Callable[[str, str], dict[str, Any]] = endpoint_record


def _spin_table(tail: str) -> list[tuple[int, str, str]]:
    tables = list(re.finditer(r"(?im)^[ \t]*MULLIKEN ATOMIC CHARGES AND SPIN POPULATIONS[ \t\r]*$", tail))
    if not tables:
        return []
    rows: list[tuple[int, str, str]] = []
    for line in tail[tables[-1].end():].splitlines():
        if line.strip().startswith("Sum of atomic charges"):
            return rows
        if not line.strip("- \t"):
            continue
        match = re.fullmatch(r"\s*(\d+)\s+([A-Za-z]+)\s*:\s+\S+\s+(\S+)\s*", line)
        if not match:
            return []
        rows.append((int(match[1]), match[2], match[3]))
    return []


def read_state(text: str, index: int | None) -> dict[str, Any]:
    segment, source = current_segment(text, index)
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
    scf_markers = list(re.finditer(r"(?i)\bSCF CONVERGED AFTER\b", tail))
    failed = bool(re.search(r"(?i)\bSCF (?:(?:HAS )?NOT CONVERGED|DID NOT CONVERGE|FAILED)\b", segment))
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
    result = dict(segment=source, normal_termination=normal, energy_hartree=energy, route=route,
                  scf_converged=False if failed else None if "scf_evidence_missing" in issues else True,
                  optimization_converged=False if "optimization_unconverged" in issues else True if optimized else None,
                  blockers=issues)
    if issues:
        return result
    restart = bool(re.search(r"(?i)\bMOREAD\b", route) or re.search(
        r"(?im)^[ \t]*(?:\|\s*\d+>\s*)?%moinp\b", segment,
    ))
    record = _observe(segment, "boundary_observation")
    counts = set(re.findall(r"(?im)^[ \t]*Number of Electrons[^\r\n]*?\.\.+[ \t]*(\d+)[ \t\r]*$", segment))
    references = set(re.findall(r"(?im)^[ \t]*Hartree-Fock type\s+HFTyp\s+\.+\s+(\w+)", segment))
    if len(counts) > 1:
        issues.append("mixed_electron_counts")
    if len(references) != 1:
        issues.append("reference_not_confirmed")
    elif next(iter(references)).upper() not in {"RHF", "UHF", "ROHF", "RKS", "UKS", "ROKS"}:
        issues.append("unsupported_reference")
    if steps:
        if len(steps) < 2 or any(int(step[1]) != n for n, step in enumerate(steps, 1)):
            issues.append("scan_sequence_incomplete")
        if "CARTESIAN COORDINATES (ANGSTROEM)" not in current or SCAN_FAILURE.search(current):
            issues.append("scan_endpoint_unverified")
        for step, following in pairwise(steps):
            point = segment[step.end():following.start()]
            records = list(final_energy_records(point))
            if (OPTIMIZATION_CONVERGED not in point or SCAN_FAILURE.search(point)
                    or not records or records[-1][1] is None):
                issues.append("scan_point_convergence_unverified")
                break
        result["scan_endpoint"] = {"point": int(steps[-1][1]), "energy_hartree": energy}
    tail = tail[scf_markers[0].end():]
    modes = printed_vibrations(current[current.rfind(OPTIMIZATION_CONVERGED):] if optimized else current)
    frequency = modes["vibfreqs"] or re.search(r"(?i)\b(?:an|num)?freq\b", route)
    result.update(
        electron_count=int(counts.pop()) if len(counts) == 1 else None,
        reference=references.pop().upper() if len(references) == 1 else None,
        restart_requested=restart, energy_label="FINAL SINGLE POINT ENERGY",
        evaluated_frame=record.get("evaluated_frame"),
        state=record["state"], frames=record["frames"], local=_spin_table(tail),
        s2=printed_electronic(tail).get("s2"),
        frequency_count=len(modes["vibfreqs"]), imaginary_count=sum(v < 0 for v in modes["vibfreqs"]),
        frequency_invalid=bool(frequency and modes.get("vibration_table_count") != 1),
        role="scan_endpoint" if steps else "frequency" if frequency
        else "optimization" if optimized else "single_point",
    )
    return result
