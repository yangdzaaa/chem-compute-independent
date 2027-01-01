"""Read the final electronic state of one Gaussian job without joining Link1 results."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from typing import Any

from .family_evidence import family_blockers
from .irc import _internal_optimization, checkpoint_links, endpoint_record, printed_orientations
from .log_metadata import _route_metadata
from .scientific_reader import selected_segment
from .state_values import state_integer
from .toolkit import (
    _clean_termination,
    checkpoint_geometry_mode,
    parse_gaussian_text,
    parse_spin_diagnostics,
    reads_checkpoint_guess,
    route_keywords,
)

_observe: Callable[[str, str], dict[str, Any]] = endpoint_record
_parent_route: Callable[[str | None, str, dict[str, Any]], str] = _internal_optimization


def _spin_table(tail: str) -> dict[str, Any]:
    """An absent table is optional. An identified but unreadable table is not evidence."""
    tables = list(re.finditer(r"(?im)^[ \t]*Mulliken charges and spin densities:[ \t\r]*$", tail))
    if not tables:
        return {}
    # Several population analyses may follow the same SCF. Only identical
    # atom-resolved tables can be used without a density selector.
    first = None
    for i, header in enumerate(tables):
        stop = tables[i + 1].start() if i + 1 < len(tables) else len(tail)
        table = _read_spin_table(tail[header.end():stop])
        if not table["rows"] or (first is not None and table != first):
            return {"rows": []}
        first = table
    return first or {}


def _read_spin_table(body: str) -> dict[str, Any]:
    rows: list[tuple[str, str, str]] = []
    lines = iter(body.splitlines())
    for line in lines:
        fields = line.split()
        if not fields or fields == ["1", "2"]:
            continue
        if fields[:4] == ["Sum", "of", "Mulliken", "charges"]:
            if len(fields) != 7 or fields[4] != "=":
                return {"rows": []}
            # The separate hydrogen-summed table has its own totals.
            following = next((s.strip() for s in lines if s.strip()), "")
            if following.startswith("Sum of Mulliken charges"):
                return {"rows": []}
            return {"rows": rows, "charge": fields[5], "spin": fields[6]}
        if len(fields) != 4 or fields[0] != str(len(rows) + 1):
            return {"rows": []}
        rows.append((fields[1], fields[2], fields[3]))
    return {"rows": []}


def _stopped_optimization(segment: str, parsed: dict[str, Any], last_scf: int) -> bool:
    """Recognize an explicit exhausted optimization, never a running or truncated job."""
    family = parsed["family_evidence"]
    if (parsed["failure_class"] != "opt_convergence" or parsed["failure_link"] != "l9999.exe"
            or not parsed["error_termination"] or parsed["normal_termination"]
            or not re.search(r"(?i)(?<!\S)opt\b", parsed.get("route") or "")
            or not re.search(r"(?im)^[ \t]*Optimization stopped\b", segment[last_scf:])
            or len(re.findall(r"(?im)^[ \t]*Error termination via\b", segment)) != 1
            or family["scan_summary"]):
        return False
    if not family["scan_pending"]:
        return not parsed["optimization_completed"] and not re.search(r"(?i)\b(?:scan|modredundant)\b", parsed["route"])
    progress = family["scan_progress"]
    last_completed = segment.lower().rfind("optimization completed")
    return bool(
        progress["sequence_consistent"] and progress["current_failed"]
        and progress["completed_prefix"] + 1 == progress["current_point"]
        and re.search(r"(?im)^[ \t]*(?:Input|Standard) orientation:", segment[max(0, last_completed):last_scf])
    )


def read_state(
    text: str, index: int | None, *, for_restart: bool = False, include_scan: bool = False,
    _bounds: tuple[list[tuple[int, int]], int] | None = None,
) -> dict[str, Any]:
    segment, previous, source = selected_segment(
        text, index, include_previous=True, trim_next_entry=True, _bounds=_bounds,
    )
    source["segment_sha256"] = hashlib.sha256(segment.encode()).hexdigest()
    parsed = parse_gaussian_text(segment)
    if parsed.get("foreign_engine_output"):
        raise ValueError("gaussian_log_contains_orca_output")
    issues: list[str] = []
    normal = _clean_termination(parsed)
    energy = parsed["last_scf_energy_hartree"]
    scf = list(re.finditer(r"(?im)^[ \t]*SCF Done:[ \t]*E\(([^)\r\n]+)\)", segment))
    failed = bool(re.search(r"(?i)Convergence failure|SCF has not converged|Convergence criterion not met", segment))
    if failed:
        issues.append("scf_unconverged")
    elif not scf or energy is None:
        issues.append("scf_evidence_missing")
    opt_failed = bool(re.search(r"(?i)Optimization stopped|Number of steps exceeded", segment))
    recoverable = bool(for_restart and not issues and opt_failed and _stopped_optimization(segment, parsed, scf[-1].start()))
    if opt_failed and not recoverable:
        issues.append("optimization_unconverged")
    result = dict(segment=source, normal_termination=normal, failure_class=parsed["failure_class"], energy_hartree=energy,
                  recovery_only=recoverable, scan_progress=parsed["family_evidence"].get("scan_progress"),
                  optimization_converged=False if opt_failed else None,
                  scf_converged=False if failed else True if scf and energy is not None else None,
                  blockers=issues)
    # Only the scan geometry reader can request a prefix ending exactly at
    # a completed point. Never qualify this as an electronic endpoint.
    progress = result["scan_progress"]
    prefix = bool(include_scan and not normal and not parsed["error_termination"] and progress
                  and progress["sequence_consistent"] and not parsed["family_evidence"]["scan_summary"]
                  and progress["completed_prefix"] == progress["current_point"]
                  and re.search(r"(?i)\bOpt\b", parsed.get("route") or "")
                  and segment.lower().endswith("optimization completed"))
    if (not normal and not recoverable and not prefix) or parsed.get("results_after_termination"):
        issues.append("incomplete_or_failed_job")
        return result
    if issues:
        return result
    end = re.search(r"(?im)^[ \t]*Normal termination of Gaussian\b[^\r\n]*", segment)
    if end:
        segment = segment[:end.end()]
    route = route_keywords(parsed.get("route") or "")
    restart = bool(checkpoint_geometry_mode(route) or reads_checkpoint_guess(route)
                   or re.search(r"(?i)\brestart\b", route))
    result.update(checkpoint_links(segment))
    restart = restart or bool(result.get("geometry_checkpoint"))
    if restart and result.get("checkpoint"):
        result.setdefault("restart_file", result["checkpoint"])
    record = (printed_orientations(segment, "boundary_observation")[0]
              if recoverable or prefix else _observe(segment, "boundary_observation"))
    internal = previous is not None and bool(re.search(
        r"(?i)\bGeom=AllCheck\s+Guess=TCheck\s+SCRF=Check\s+GenChk\b", route,
    ))
    if internal:
        route = _parent_route(previous, route, record)
        result["parent_segment_index"] = int(source["segment_index"]) - 1
        if previous:
            # The internal step may reuse the working Chk. An OldChk
            # identifies the optimizer's input, never the child's source.
            inherited = checkpoint_links(previous).get("checkpoint")
            if inherited:
                result.setdefault("checkpoint", inherited)
                result.setdefault("restart_file", result["checkpoint"])
                if result["restart_file"] != inherited:
                    issues.append("restart_parent_filename_mismatch")
    model = _route_metadata(route)
    method = (model.get("method") or "").upper()
    reference = scf[-1][1].upper()
    # Stable=Opt may lift a reference restriction, but an unrelated method
    # earlier in the same job cannot be attributed to this route.
    references = {method, "R" + method, "U" + method, "RO" + method}
    if not method or any(step[1].upper() not in references for step in scf):
        issues.append("scf_method_not_confirmed")
    if re.search(r"(?i)\b(?:ONIOM|IRC|TD|CIS|Counterpoise|External|GenECP|Gen|Pseudo|ECP|IOp|ExtraBasis)\b", route):
        issues.append("unsupported_electronic_scope")
    counts = set()
    for row in re.finditer(r"(?im)^[ \t]*(\S+)[ \t]+alpha electrons\b([^\r\n]*)", segment):
        beta_record = re.fullmatch(r"\s+(\S+)\s+beta electrons\s*", row[2], re.I)
        if not beta_record:
            issues.append("invalid_electron_count")
            break
        counts.add((state_integer(row[1], "electron_count"), state_integer(beta_record[1], "electron_count")))
    electrons = None
    if len(counts) == 1:
        alpha, beta = counts.pop()
        electrons = alpha + beta
        if alpha - beta != record["state"][1] - 1:
            issues.append("occupation_multiplicity_mismatch")
    elif counts:
        issues.append("mixed_electron_counts")
    # Stable=Opt optimizes the orbitals at fixed nuclei, not the geometry.
    optimization = bool(re.search(r"(?i)(?<!\S)opt\b", route))
    if optimization and not internal and not result.get("checkpoint"):
        # G16 can run Opt/Freq without %Chk. During optimization the guess
        # echoed *after* the first SCF is the working copy, not the initial seed.
        echoes = set(re.findall(
            r'(?im)^[ \t]*Initial guess from the checkpoint file:[ \t]*"([^"\r\n]+)"[ \t\r]*$',
            segment[scf[0].end():],
        ))
        if len(echoes) == 1:
            result["optimization_guess_echo"] = echoes.pop()
    frequency = bool(internal or parsed["frequency_count"] or (
        not optimization and re.search(r"(?i)\bfreq\b", route)
    ))
    if optimization and not internal and not parsed["optimization_completed"] and not recoverable:
        issues.append("optimization_completion_missing")
    family = parsed["family_evidence"]
    scan = family.get("scan_summary") or family.get("scan_pending") or re.search(r"(?i)\bscan\b", route)
    if prefix:
        result.update(recovery_only=True, scan_prefix=True)
    elif scan and not recoverable:
        issues.extend(family_blockers("scan", parsed, {}))
        if not issues:
            table = family["scan_segments"][-1]
            point = table["points"][-1]
            result["scan_endpoint"] = point
            if include_scan and len(family["scan_segments"]) == 1:
                result["scan_table"] = table
            completions = list(re.finditer(r"(?im)^[ \t]*Optimization completed\b", segment))
            # A table can survive a partial tail. The last point must have
            # its own evaluated geometry after the previous point finished.
            if (table["format"] != "optimized" or point["energy_hartree"] is None
                    or len(completions) < 2 or scf[-1].start() > completions[-1].start()
                    or not re.search(r"(?im)^[ \t]*(?:Input|Standard) orientation:",
                                     segment[completions[-2].end():scf[-1].start()])):
                issues.append("scan_endpoint_unverified")
    tail = segment[scf[-1].end():]
    spin = parse_spin_diagnostics(tail, single_scf=True)
    if spin.get("conflicting"):
        issues.append("conflicting_spin_diagnostics")
    stability = parsed["wavefunction_stability"]["stable"]
    if stability is False:
        issues.append("wavefunction_unstable")
    elif stability is None and re.search(r"(?i)(?<!\S)stable\b", route):
        issues.append("stability_assessment_missing")
    result.update(
        wavefunction_stability=stability,
        route=route, method=method, basis=model["basis"], reference=reference, electron_count=electrons,
        restart_requested=restart, energy_label="SCF Done",
        evaluated_frame=record.get("evaluated_frame"),
        state=record["state"], frames=record["frames"], s2=spin.get("s2_after"),
        s2_before=spin.get("s2_before"), local=_spin_table(tail),
        optimization_converged=False if recoverable or prefix else True if internal or parsed["optimization_completed"] else None,
        frequency_count=parsed["frequency_count"], imaginary_count=parsed["imaginary_frequency_count"],
        frequency_invalid=bool(parsed["invalid_frequency_count"]),
        role="interrupted_optimization" if recoverable or prefix else "scan_endpoint" if scan else "frequency" if frequency
        else "optimization" if optimization else "single_point",
    )
    return result
