"""Resume complete Gaussian lines. Never promote observations to accepted totals."""

import re

from .electronic_summary import ENERGY_MARKERS, ElectronicSummary
from .family_evidence import (
    IRC_COMPLETION,
    IRC_STEP,
    NUMBER,
    FamilyEvidenceScanner,
    finite_numbers,
    irc_progress_line,
)
from .geometry_convergence import GaussianGeometryScanner
from .log_segments import INTERNAL_LINK_ENTRY, RESULT_LINE, GaussianLogBoundary
from .toolkit import frequency_values


def advance(state, raw):
    boundary = GaussianLogBoundary()
    geometry = GaussianGeometryScanner()
    scan = FamilyEvidenceScanner()
    electronic = ElectronicSummary()
    boundary.__dict__.update(state.get("boundary", {}))
    geometry.__dict__.update(state.get("geometry", {}))
    electronic.energies = state.get("totals", {})
    saved = state.get("scan", {})
    scan._segments = saved.get("segments", [])
    scan._completed = set(saved.get("completed", []))
    scan._failed = set(saved.get("failed", []))
    scan._convergence = set(saved.get("convergence", []))
    scan._point = saved.get("point")
    scan._expected = saved.get("expected")
    scan._scan_inventory_changed = saved.get("inventory_changed", False)
    if saved.get("open"):
        scan._table = scan._segments[-1]
        scan._columns = saved["columns"]
        if saved["rows"]:
            scan._coordinate_rows = scan._table["points"][-saved["rows"] :]
    p = state.setdefault("progress", {"termination": "pending"})
    offset = state.get("offset", 0)
    for data in raw.splitlines(keepends=True):
        line = data.decode(errors="replace")
        if boundary.consume_line(line):
            # Only a verified internal Link1 banner assigns the preceding
            # l1.exe line to the transition. Until then it is restart evidence.
            entry = state.pop("pending_internal_entry", None)
            if entry is not None and line.lstrip().casefold().startswith("link1:"):
                state.setdefault("historical_ends", {})[str(offset)] = entry
            geometry = GaussianGeometryScanner(start_line=boundary.line_number)
            scan = FamilyEvidenceScanner()
            electronic = ElectronicSummary()
            p = state["progress"] = {"termination": "pending"}
            state.pop("irc_progress_point", None)
            state.pop("irc_direction", None)
            state.pop("irc_accepted", None)
            state["start"] = offset
            state.setdefault("starts", [0]).append(offset)
        if p["termination"] == "normal" and INTERNAL_LINK_ENTRY.fullmatch(line):
            state["pending_internal_entry"] = offset
        elif line.strip():
            state.pop("pending_internal_entry", None)
        offset += len(data)
        geometry.consume(line)
        lower = line.strip().lower()
        scan._scan_line(lower)
        if lower.startswith(("optimization stopped","number of steps exceeded")):
            p["scan_failure"] = line.strip()[:180]
        if p["termination"] == "normal" and RESULT_LINE.match(line):
            p.update(termination="error", reason="ambiguous_restart_after_termination")
        if "SCF Done:" in line:
            electronic.energies.clear()
            match = re.search(rf"SCF Done:\s+\S+\s*=\s*({NUMBER})(?=\s|$)", line)
            if match and (values := finite_numbers(match[1])):
                history = p.setdefault("energy_trend_hartree", [])
                history.append(values[0])
                del history[:-5]
                p["energy_count"] = p.get("energy_count", 0) + 1
        elif any(marker in line for marker in ENERGY_MARKERS):
            electronic.terminated = p["termination"] == "normal"
            electronic.consume_correlated(line)
            if electronic.post_termination_energy:
                p.update(termination="error", reason="ambiguous_restart_after_termination")
        if "Frequencies" in line:
            values = frequency_values(line)
            p["frequency_count"] = p.get("frequency_count", 0) + len(values)
            p["imaginary_count"] = p.get("imaginary_count", 0) + sum(v < 0 for v in values)
        if "point number" in lower or "irc_progress_point" in state:
            previous_point = state.pop("irc_progress_point", None)
            if step := IRC_STEP.match(line):
                direction = state["irc_direction"] = step[2].lower()
                p["irc_" + direction + "_point"] = int(step[1])
            elif progress := irc_progress_line(line, previous_point):
                point, direction = progress
                if direction is None:
                    state["irc_progress_point"] = point
                elif point:
                    key = "irc_" + state.get("irc_direction", direction) + "_point"
                    state["irc_accepted"] = point
                    p[key] = max(p.get(key, 0), point)
            if p["termination"] == "normal" and "point number" in lower:
                p.update(termination="error", reason="ambiguous_restart_after_termination")
        elif "pes minimum detected" in lower and state.get("irc_direction") and state.get("irc_accepted"):
            p["irc_" + state["irc_direction"] + "_point"] = state["irc_accepted"]
        elif "path" in lower and IRC_COMPLETION.match(line):
            state.pop("irc_direction", None)
            state.pop("irc_accepted", None)
            if p["termination"] == "normal":
                p.update(termination="error", reason="ambiguous_restart_after_termination")
        if lower.startswith("error termination") or "convergence failure" in lower:
            p.update(termination="error", reason=line.strip()[:180])
        elif lower.startswith("normal termination of gaussian") and p["termination"] != "error":
            p["termination"] = "normal"
    tables = [
        t
        for t in geometry.result()["tables"]
        if t["status"] in ("all_reported_yes", "some_reported_no")
    ]
    scan_evidence = scan.result()
    p.update(
        segment=boundary.segment_count - 1,
        latest_complete_step=tables[-1] if tables else None,
        max_force_ratio_trend=[t["rows"]["maximum_force"]["ratio"] for t in tables[-5:]],
        correlated_total_hartree=electronic.energies,
        scan_energy_count=scan_evidence["scan_energy_count"],
        scan_point=scan._point,
        scan_expected=scan._expected,
        scan_completed_count=len(scan._completed - scan._failed),
    )
    p.pop("last_confirmed_scan_point", None)
    for table in reversed(scan_evidence["scan_segments"]):
        if table["complete"] and (
            table["format"] == "unrelaxed" or all(point["converged"] for point in table["points"])
        ):
            p["last_confirmed_scan_point"] = {
                **table["points"][-1], "offset_hartree": table["offset_hartree"], "format": table["format"],
            }
            if "coordinate_labels" in table:
                p["last_confirmed_scan_point"]["coordinate_labels"] = table["coordinate_labels"]
            break
    state.update(
        offset=offset,
        boundary=vars(boundary),
        geometry=vars(geometry),
        totals=electronic.energies,
        scan=dict(
            segments=scan._segments,
            completed=sorted(scan._completed),
            failed=sorted(scan._failed),
            convergence=sorted(getattr(scan, "_convergence", [])),
            point=scan._point,
            expected=scan._expected,
            inventory_changed=scan._scan_inventory_changed,
            open=scan._table is not None,
            columns=scan._columns,
            rows=len(scan._coordinate_rows),
        ),
    )
    return state
