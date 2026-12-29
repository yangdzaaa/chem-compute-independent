"""Read the final electronic state of one Gaussian job without joining Link1 results."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from typing import Any

from .family_evidence import family_blockers
from .irc import _internal_optimization, endpoint_record
from .log_metadata import _route_metadata
from .scientific_reader import selected_segment
from .toolkit import parse_gaussian_text, parse_spin_diagnostics, route_keywords

_observe: Callable[[str, str], dict[str, Any]] = endpoint_record
_parent_route: Callable[[str | None, str, dict[str, Any]], str] = _internal_optimization


def _spin_table(tail: str) -> list[tuple[int, str, str]]:
    tables = list(re.finditer(r"(?im)^[ \t]*Mulliken charges and spin densities:[ \t\r]*$", tail))
    if not tables:
        return []
    body, end, _ = tail[tables[-1].end():].partition("Sum of Mulliken charges")
    if not end:
        return []
    rows = []
    for line in body.splitlines():
        fields = line.split()
        if not fields or fields == ["1", "2"]:
            continue
        if len(fields) != 4 or not fields[0].isdigit():
            return []
        rows.append((int(fields[0]) - 1, fields[1], fields[-1]))
    return rows


def read_state(text: str, index: int | None) -> dict[str, Any]:
    segment, previous, source = selected_segment(text, index, include_previous=True, trim_next_entry=True)
    source["segment_sha256"] = hashlib.sha256(segment.encode()).hexdigest()
    parsed = parse_gaussian_text(segment)
    if parsed.get("foreign_engine_output"):
        raise ValueError("gaussian_log_contains_orca_output")
    issues: list[str] = []
    normal = parsed["normal_termination"] and not parsed["error_termination"]
    energy = parsed["last_scf_energy_hartree"]
    scf = list(re.finditer(r"(?im)^[ \t]*SCF Done:[ \t]*E\(([^)\r\n]+)\)", segment))
    failed = bool(re.search(r"(?i)Convergence failure|SCF has not converged|Convergence criterion not met", segment))
    if failed:
        issues.append("scf_unconverged")
    elif not scf or energy is None:
        issues.append("scf_evidence_missing")
    opt_failed = bool(re.search(r"(?i)Optimization stopped|Number of steps exceeded", segment))
    if opt_failed:
        issues.append("optimization_unconverged")
    result = dict(segment=source, normal_termination=normal, energy_hartree=energy,
                  optimization_converged=False if opt_failed else None,
                  scf_converged=False if failed else True if scf and energy is not None else None,
                  blockers=issues)
    if not normal or parsed.get("results_after_termination"):
        issues.append("incomplete_or_failed_job")
        return result
    if issues:
        return result
    end = re.search(r"(?im)^[ \t]*Normal termination of Gaussian\b[^\r\n]*", segment)
    if end:
        segment = segment[:end.end()]
    route = route_keywords(parsed.get("route") or "")
    restart = bool(re.search(
        r"(?i)\b(?:geom\s*=\s*\(?(?:allcheck|check(?:point)?)|guess\s*=\s*\(?read|restart)\b", route,
    ))
    record = _observe(segment, "boundary_observation")
    internal = previous is not None and bool(re.search(
        r"(?i)\bGeom=AllCheck\s+Guess=TCheck\s+SCRF=Check\s+GenChk\b", route,
    ))
    if internal:
        route = _parent_route(previous, route, record)
        result["parent_segment_index"] = int(source["segment_index"]) - 1
    model = _route_metadata(route)
    method = (model.get("method") or "").upper()
    reference = scf[-1][1].upper()
    if not method or reference not in {method, "R" + method, "U" + method, "RO" + method}:
        issues.append("scf_method_not_confirmed")
    if re.search(r"(?i)\b(?:ONIOM|IRC|TD|CIS|Counterpoise|External|GenECP|Gen|Pseudo|ECP|IOp|ExtraBasis)\b", route):
        issues.append("unsupported_electronic_scope")
    counts = set(re.findall(r"(?im)^[ \t]*(\d+) alpha electrons[ \t]+(\d+) beta electrons\b", segment))
    electrons = None
    if len(counts) == 1:
        alpha, beta = map(int, counts.pop())
        electrons = alpha + beta
        if alpha - beta != record["state"][1] - 1:
            issues.append("occupation_multiplicity_mismatch")
    elif counts:
        issues.append("mixed_electron_counts")
    optimization = bool(re.search(r"(?i)\bopt\b", route))
    frequency = bool(internal or parsed["frequency_count"] or (
        not optimization and re.search(r"(?i)\bfreq\b", route)
    ))
    if optimization and not internal and not parsed["optimization_completed"]:
        issues.append("optimization_completion_missing")
    family = parsed["family_evidence"]
    scan = family.get("scan_summary") or family.get("scan_pending") or re.search(r"(?i)\bscan\b", route)
    if scan:
        issues.extend(family_blockers("scan", parsed, {}))
        if not issues:
            table = family["scan_segments"][-1]
            point = table["points"][-1]
            result["scan_endpoint"] = point
            completions = list(re.finditer(r"(?im)^[ \t]*Optimization completed\b", segment))
            # A table can survive a partial tail. The last point must have
            # its own evaluated geometry after the previous point finished.
            if (table["format"] != "optimized" or point["energy_hartree"] is None
                    or len(completions) < 2 or scf[-1].start() > completions[-1].start()
                    or not re.search(r"(?im)^[ \t]*(?:Input|Standard) orientation:",
                                     segment[completions[-2].end():scf[-1].start()])):
                issues.append("scan_endpoint_unverified")
    tail = segment[scf[-1].end():]
    spin = parse_spin_diagnostics(tail)
    result.update(
        route=route, method=method, basis=model["basis"], reference=reference, electron_count=electrons,
        restart_requested=restart, energy_label="SCF Done",
        evaluated_frame=record.get("evaluated_frame"),
        state=record["state"], frames=record["frames"], s2=spin.get("s2_after"),
        s2_before=spin.get("s2_before"), local=_spin_table(tail),
        optimization_converged=True if internal or parsed["optimization_completed"] else None,
        frequency_count=parsed["frequency_count"], imaginary_count=parsed["imaginary_frequency_count"],
        frequency_invalid=bool(parsed["invalid_frequency_count"]),
        role="scan_endpoint" if scan else "frequency" if frequency
        else "optimization" if optimization else "single_point",
    )
    return result
