"""Streaming observation of VASP text outputs."""

from __future__ import annotations

import hashlib
import math
import os
import re
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path
from typing import Any

FLOAT = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?"


def _number(value: str) -> float:
    return float(value.replace("D", "E").replace("d", "e"))


class _ObservationStream:
    """Hash the original bytes consumed by the text or XML parser."""

    def __init__(self, source: Path):
        self.handle = source.open("rb")
        self.before = os.fstat(self.handle.fileno())
        self.digest = hashlib.sha256()

    def read(self, size: int) -> bytes:
        chunk = self.handle.read(size)
        self.digest.update(chunk)
        return chunk

    def __iter__(self):
        for raw in self.handle:
            self.digest.update(raw)
            yield raw.decode("utf-8", errors="replace")

    def identity(self) -> dict[str, Any]:
        try:
            after = os.stat(self.handle.name)
            unchanged = all(getattr(self.before, key) == getattr(after, key) for key in (
                "st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns"
            ))
        except OSError:
            unchanged = False
        return {"sha256": self.digest.hexdigest(), "source_unchanged": unchanged}


def _recent_append(records: deque[dict[str, Any]], item: dict[str, Any], limit: int) -> None:
    records.append(item)
    while len(records) > limit:
        records.popleft()


def observe_outcar(path: str | Path, *, keep: int = 12, force_context: dict | None = None) -> dict[str, Any]:
    """Parse bounded OUTCAR observations in one pass."""
    source = Path(path)
    electronic: deque[dict[str, Any]] = deque(maxlen=keep)
    ionic: deque[dict[str, Any]] = deque(maxlen=keep)
    energies: deque[dict[str, Any]] = deque(maxlen=keep)
    stresses: deque[dict[str, Any]] = deque(maxlen=keep)
    diagnostics: list[dict[str, Any]] = []
    version = None
    interpreted: dict[str, Any] = {}
    current_ionic_step = 0
    force_rows: list[list[float]] = []
    in_force_table = False
    line_count = 0
    convergence_markers = 0
    final_marker = None
    last_electronic_line = None
    final_iteration = None
    explicit_ionic_step = None
    expected_atoms = None
    run_count = 0
    latest_force = None
    latest_energy = None
    table_complete = None

    force_context = force_context or {}

    def finish_forces(*, complete: bool = True) -> None:
        nonlocal force_rows, in_force_table, latest_force, table_complete
        if force_rows:
            complete = complete and (expected_atoms is None or expected_atoms == len(force_rows))
            magnitudes = [math.hypot(*row[3:]) for row in force_rows]
            mode = interpreted.get("IBRION")
            kind = "finite_displacement_or_response" if mode in {"5", "6", "7", "8"} else ("relaxation" if mode in {"1", "2", "3"} else "unknown_or_other")
            record = {"ionic_step": current_ionic_step, "force_max": max(magnitudes), "force_rms": (sum(value * value for value in magnitudes) / len(magnitudes)) ** 0.5, "atom_count": len(magnitudes), "force_kind": kind, "table_complete": complete, "residual_force_status": "unknown", "active_force_max": None}
            mask = force_context.get("active_cartesian")
            valid_mask = (isinstance(mask, list) and len(mask) == len(force_rows)
                          and all(isinstance(row, list) and len(row) == 3 and all(type(v) is bool for v in row) for row in mask))
            bound = run_count <= 1 and bool(force_context.get("evidence_ids")) and force_context.get("geometry_binding") == "verified_same_equilibrium_geometry"
            if kind == "finite_displacement_or_response":
                record["residual_force_status"] = "not_equilibrium_residual"
            elif complete and kind == "relaxation" and valid_mask and bound:
                active = [sum(row[j + 3] ** 2 for j in range(3) if flags[j]) ** 0.5 for row, flags in zip(force_rows, mask, strict=True) if any(flags)]
                record["active_force_max"] = max(active) if active else None
                record["residual_force_status"] = "active_cartesian_summary" if active else "no_active_dofs"
            record["context_requirement"] = "Verified atom order and Cartesian active-direction mask for this geometry; this summary alone is not ionic convergence or physical acceptance."
            _recent_append(ionic, record, keep)
            latest_force = record
            table_complete = complete
        force_rows = []
        in_force_table = False
    try:
        stream = _ObservationStream(source)
    except OSError as exc:
        return {"path": str(source), "error": str(exc), "files": {"missing": [source.name]}}
    with stream.handle:
        for line_number, raw in enumerate(stream, 1):
            line_count = line_number
            line = raw.rstrip("\r\n")
            lower = line.lower()
            version_match = re.match(r"\s*vasp\s*\.\s*(\d+(?:\.\d+){1,2})", line, re.IGNORECASE)
            if version_match:
                run_count += 1
                if run_count > 1 or electronic or ionic or energies:
                    run_count = max(2, run_count)
                    for history in (electronic, ionic, energies, stresses, interpreted, force_rows):
                        history.clear()
                    in_force_table = False
                    convergence_markers = current_ionic_step = 0
                    latest_force = latest_energy = table_complete = None
                    final_marker = last_electronic_line = final_iteration = explicit_ionic_step = expected_atoms = None
                version = version_match.group(1)
            if "NIONS" in line and (ions := re.search(r"\bNIONS\s*=\s*(\d+)", line)):
                expected_atoms = int(ions[1])
            for key in ("NELM", "NSW", "EDIFF", "EDIFFG", "ENCUT", "ISMEAR", "SIGMA", "IBRION", "ISIF"):
                match = re.search(rf"\b{key}\s*=\s*([^\s]+)", line, re.IGNORECASE)
                if match:
                    interpreted[key] = match.group(1)
            header = re.search(r"Iteration\s+(\d+)\(\s*(\d+)\)", line, re.IGNORECASE)
            if header:
                step, iteration_number = map(int, header.groups())
                if explicit_ionic_step != step:
                    final_marker = None
                explicit_ionic_step = step
                current_ionic_step = step
                last_electronic_line = line_number
                final_iteration = iteration_number
                _recent_append(electronic, {"line": line_number, "ionic_step": step, "algorithm": "OUTCAR", "iteration": iteration_number}, keep)
            if "ediff is reached" in lower:
                convergence_markers += 1
                final_marker = line_number
            iteration = re.search(r"\b(DAV|RMM|Damped|CG):\s*(\d+)\b", line, re.IGNORECASE)
            if iteration:
                if final_marker is not None or int(iteration.group(2)) == 1:
                    final_marker = None
                last_electronic_line = line_number
                final_iteration = int(iteration.group(2))
                _recent_append(electronic, {"line": line_number, "ionic_step": current_ionic_step, "algorithm": iteration.group(1), "iteration": int(iteration.group(2))}, keep)
            if re.search(r"POSITION\s+TOTAL-FORCE", line, re.IGNORECASE):
                if explicit_ionic_step is None:
                    current_ionic_step += 1
                force_rows = []
                in_force_table = True
                latest_force = None
                table_complete = False
                continue
            if in_force_table:
                if set(line.strip()) <= {"-", " "} and line.strip():
                    if force_rows:
                        finish_forces()
                        continue
                    continue
                if not line.strip() or lower.lstrip().startswith("total drift:"):
                    finish_forces()
                    continue
                numeric = line.split()
                if len(numeric) == 6:
                    try:
                        row = [_number(value) for value in numeric]
                        if not all(map(math.isfinite, row)):
                            raise ValueError
                        force_rows.append(row)
                    except ValueError:
                        finish_forces(complete=False)
                else:
                    finish_forces(complete=False)
            if "toten" in lower or "sigma->0" in lower:
                for match in re.finditer(r"(free\s+energy\s+TOTEN|energy\(sigma->0\))\s*=\s*(\S*)", line, re.I):
                    latest_energy = None
                    if not re.fullmatch(FLOAT, match[2]) or not math.isfinite(_number(match[2])):
                        continue
                    kind = "free_energy_toten" if "toten" in match[1].lower() else "energy_sigma0"
                    latest_energy = {"line": line_number, "kind": kind, "value": _number(match[2]),
                                     "ionic_step": current_ionic_step}
                    _recent_append(energies, latest_energy, keep)
            stress = re.search(r"in kB\s+(%s)\s+(%s)\s+(%s)\s+(%s)\s+(%s)\s+(%s)" % ((FLOAT,) * 6), line, re.IGNORECASE)
            if stress:
                _recent_append(stresses, {"line": line_number, "values_kb": [_number(stress.group(index)) for index in range(1, 7)], "ionic_step": current_ionic_step}, keep)
    if in_force_table:
        finish_forces(complete=False)
    if run_count > 1:
        diagnostics.append({"code": "MULTIPLE_OUTCAR_RUNS", "severity": "warning", "status": "last_run_only"})
    final_status = "converged" if final_marker is not None and last_electronic_line is not None and final_marker > last_electronic_line else "unknown"
    if interpreted.get("NELM") and electronic:
        try:
            nelm = int(float(str(interpreted["NELM"])))
            if final_iteration is not None and final_iteration >= nelm and final_status != "converged":
                diagnostics.append({"code": "NELM_REACHED", "severity": "warning", "status": "diagnostic_signal"})
                final_status = "not_converged"
        except ValueError:
            pass
    if electronic and not convergence_markers:
        diagnostics.append({"code": "NO_ELECTRONIC_CONVERGENCE_MARKER", "severity": "warning", "status": "unknown"})
    identity = stream.identity()
    if not identity["source_unchanged"]:
        diagnostics.append({"code": "OUTCAR_CHANGED_DURING_READ", "severity": "warning", "status": "unknown"})
        final_status = "unknown"
    return {
        "path": str(source),
        **identity,
        "line_count": line_count,
        "vasp_version": version,
        "interpreted_settings": interpreted,
        "electronic": {"recent": list(electronic), "convergence_markers": convergence_markers, "final_status": final_status, "final_marker_line": final_marker, "last": electronic[-1] if electronic else None},
        "ionic": {"recent": list(ionic), "last": latest_force, "latest_force_block_complete": table_complete},
        "energies": {"recent": list(energies), "last": latest_energy},
        "stresses": {"recent": list(stresses), "last": stresses[-1] if stresses else None},
        "diagnostics": diagnostics,
    }


def observe_oszicar(path: str | Path, *, keep: int = 12) -> dict[str, Any]:
    source = Path(path)
    records: deque[dict[str, Any]] = deque(maxlen=keep)
    electronic: deque[dict[str, Any]] = deque(maxlen=keep)
    scf_cycle = 0
    previous_iteration = None
    after_ionic = False
    unparsed_electronic_lines = 0
    unparsed_ionic_lines = 0
    line_count = 0
    try:
        stream = _ObservationStream(source)
    except OSError as exc:
        return {"path": str(source), "error": str(exc), "files": {"missing": [source.name]}}
    pattern = re.compile(
        rf"^\s*(\d+)\s+F=\s*({FLOAT})\s+E0=\s*({FLOAT})\s+d\s*E\s*=\s*({FLOAT})(?=\s|$)",
        re.IGNORECASE,
    )
    electronic_pattern = re.compile(
        r"^\s*(DAV|RMM|Damped|CG):\s*(\d+)\s+(%s)\s+(%s)\s+(%s)\s+(\d+)\s+(%s)(?:\s+(%s))?\s*$"
        % ((FLOAT,) * 5), re.IGNORECASE
    )
    with stream.handle:
        for line_count, line in enumerate(stream, 1):
            electronic_match = electronic_pattern.match(line)
            if electronic_match:
                algorithm, iteration, energy, delta_e, delta_eps, ncg, rms, rms_charge = electronic_match.groups()
                if any(not math.isfinite(_number(v)) for v in (energy, delta_e, delta_eps, rms, rms_charge) if v):
                    unparsed_electronic_lines += 1
                    continue
                iteration_number = int(iteration)
                if previous_iteration is None or after_ionic or iteration_number <= previous_iteration:
                    scf_cycle += 1
                previous_iteration, after_ionic = iteration_number, False
                _recent_append(electronic, {
                    "line": line_count, "scf_cycle": scf_cycle,
                    "algorithm": algorithm, "iteration": iteration_number,
                    "energy": _number(energy), "delta_e": _number(delta_e),
                    "delta_eps": _number(delta_eps), "ncg": int(ncg),
                    "rms": _number(rms),
                    "rms_charge": _number(rms_charge) if rms_charge is not None else None,
                }, keep)
            elif re.match(r"^\s*(DAV|RMM|Damped|CG):", line, re.IGNORECASE):
                unparsed_electronic_lines += 1
            match = pattern.search(line)
            if match and all(math.isfinite(_number(v)) for v in match.groups()[1:]):
                _recent_append(records, {"line": line_count, "ionic_step": int(match.group(1)), "free": _number(match.group(2)), "e0": _number(match.group(3)), "delta": _number(match.group(4))}, keep)
                after_ionic = True
            elif re.match(r"^\s*\d+\s+F=", line, re.I):
                unparsed_ionic_lines += 1
                after_ionic = True
    return {
        "path": str(source), **stream.identity(), "line_count": line_count,
        "records": list(records), "last": records[-1] if records else None,
        "unparsed_ionic_lines": unparsed_ionic_lines,
        "electronic": {
            "recent": list(electronic), "last": electronic[-1] if electronic else None,
            "current_cycle_recent": [item for item in electronic if item["scf_cycle"] == scf_cycle],
            "unparsed_lines": unparsed_electronic_lines,
            "trend_status": "requires_model_review" if electronic else "unknown",
            "scope": "Bounded numeric evidence only; no automatic SCF health, convergence, cancellation or retry decision. Read final-cycle OUTCAR evidence separately.",
        },
    }


def observe_vasprun_xml(path: str | Path, *, keep: int = 12) -> dict[str, Any]:
    """Extract bounded energies and calculation count with streaming ``iterparse``."""
    source = Path(path)
    energies: deque[dict[str, Any]] = deque(maxlen=keep)
    calculations = 0
    parse_warning: str | None = None
    try:
        stream = _ObservationStream(source)
    except OSError as exc:
        return {"path": str(source), "error": str(exc), "status": "partial_or_invalid",
                "calculations": 0, "energies": [], "last": None}
    stack = []
    pending: dict[str, float] = {}
    with stream.handle:
        try:
            for event, element in ET.iterparse(stream, events=("start", "end")):
                tag = element.tag.rsplit("}", 1)[-1]
                if event == "start":
                    stack.append(tag)
                    if tag == "calculation":
                        pending.clear()
                    continue
                # Electronic substeps have their own energy blocks. Commit
                # only ionic energies once the enclosing calculation closes.
                if tag == "calculation":
                    calculations += 1
                    for key, value in pending.items():
                        energies.append({"name": key, "value": value, "calculation": calculations})
                elif tag == "i" and stack[-3:] == ["calculation", "energy", "i"]:
                    key = element.attrib.get("name")
                    if key in {"e_fr_energy", "e_0_energy", "e_wo_entrp"}:
                        try:
                            value = _number((element.text or "").strip())
                            if not math.isfinite(value):
                                raise ValueError
                            pending[key] = value
                        except ValueError:
                            pending.pop(key, None)
                            parse_warning = "invalid ionic energy value"
                stack.pop()
                element.clear()
        except ET.ParseError as exc:
            parse_warning = str(exc)
            while stream.read(1024 * 1024):
                pass  # Include the unread suffix in the damaged file's digest.
    last = energies[-1] if energies and energies[-1]["calculation"] == calculations else None
    result: dict[str, Any] = {"path": str(source), **stream.identity(), "calculations": calculations,
                              "energies": list(energies), "last": last}
    if parse_warning:
        result["parse_warning"] = parse_warning
        result["status"] = "partial_or_invalid"
    else:
        result["status"] = "parsed"
    return result


def observe_calculation(outcar: str | Path | None = None, oszicar: str | Path | None = None, vasprun: str | Path | None = None, *, keep: int = 12, force_context: dict | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {"schema_version": "2", "files": {"present": [], "missing": []}}
    if outcar is not None:
        observed = observe_outcar(outcar, keep=keep, force_context=force_context)
        result["outcar"] = observed
        (result["files"]["present"] if "error" not in observed else result["files"]["missing"]).append(Path(outcar).name)
    if oszicar is not None:
        observed = observe_oszicar(oszicar, keep=keep)
        result["oszicar"] = observed
        (result["files"]["present"] if "error" not in observed else result["files"]["missing"]).append(Path(oszicar).name)
    if vasprun is not None:
        observed = observe_vasprun_xml(vasprun, keep=keep)
        result["vasprun"] = observed
        (result["files"]["present"] if "error" not in observed else result["files"]["missing"]).append(Path(vasprun).name)
    return result
