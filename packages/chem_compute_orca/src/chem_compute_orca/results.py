"""Segment-bound ORCA results, with cclib enrichment and printed IR evidence.

IR column/units and mode-index pairing follow Ester Studio 2.2.3
src/results/orca-scientific-parser.ts (unofficial Python adaptation).
Copyright (c) 2026 Zixuan Zhang. See ester_studio_LICENSE.txt.
cclib handles trajectories, modes, orbitals, excited states and thermochemistry.
"""

from __future__ import annotations

import hashlib
import io
import logging
import math
import re
from pathlib import Path
from typing import Any

from chem_compute_core.molecular_spectroscopy import build_infrared_spectrum

from chem_compute_orca.inputs import NUMBER


def current_segment(text: str) -> tuple[str, dict[str, Any]]:
    starts = [m.start() for m in re.finditer(r"^[ \t]*Program Version\s+\S+", text, re.M)]
    jobs = [
        m.start()
        for m in re.finditer(r"^[ \t]*\*?[ \t]*JOB NUMBER\s+(?:[2-9]|[1-9]\d+)\b", text, re.M)
    ]
    boundaries = sorted({0, *starts[1:], *jobs})
    start = boundaries[-1]
    return text[start:], {
        "segment_index": len(boundaries) - 1,
        "start_line": text.count("\n", 0, start) + 1,
        "end_line": len(text.splitlines()),
        "selection": "last_job_only",
        "segment_sha256": hashlib.sha256(text[start:].encode()).hexdigest(),
    }


def printed_vibrations(text: str) -> dict[str, Any]:
    headings = list(re.finditer(r"^\s*VIBRATIONAL FREQUENCIES\s*$", text, re.M))
    if not headings:
        return {"modes": [], "vibfreqs": [], "reason": "frequency_table_not_printed"}
    section = text[headings[-1].end() :]
    frequency_text = re.split(
        r"^\s*(?:NORMAL MODES|IR SPECTRUM|THERMOCHEMISTRY.*?)\s*$", section, maxsplit=1, flags=re.M
    )[0]
    modes = {}
    for match in re.finditer(
        rf"^\s*(\d+):\s+({NUMBER})\s+cm(?:\*\*|\^)?-1\b[^\n]*", frequency_text, re.M | re.I
    ):
        index, frequency = int(match[1]), float(match[2])
        modes[index] = {
            "mode_index": index,
            "frequency_cm1": frequency,
            "ir_intensity_km_mol": None,
        }
    ir = re.search(r"^\s*IR SPECTRUM\s*$", section, re.M)
    reason = "ir_intensity_table_not_printed"
    if ir:
        lines = section[ir.end() :].splitlines()
        column = None
        unit = False
        for line in lines:
            tokens = line.split()
            if tokens and tokens[0].lower() == "mode":
                column = next(
                    (i for i, token in enumerate(tokens) if token.lower() in {"int", "intensity"}),
                    None,
                )
            elif "km/mol" in line:
                unit = (
                    column is not None and len(tokens) >= column and tokens[column - 1] == "km/mol"
                )
            row = re.match(rf"^\s*(\d+):\s+({NUMBER})\s+", line)
            if row:
                index = int(row[1])
                if column is None or not unit:
                    reason = "ir_km_mol_intensity_column_unavailable"
                    continue
                if index not in modes or not math.isclose(
                    float(row[2]), modes[index]["frequency_cm1"], abs_tol=0.02
                ):
                    reason = "ir_frequency_mode_mapping_mismatch"
                    continue
                try:
                    intensity = float(tokens[column])
                except (ValueError, IndexError):
                    reason = "ir_intensity_row_incomplete"
                    continue
                if math.isfinite(intensity) and intensity >= 0:
                    modes[index]["ir_intensity_km_mol"] = intensity
            elif modes and re.match(
                r"\s*(?:RAMAN SPECTRUM|THERMOCHEMISTRY|ORCA TERMINATED|NORMAL MODES)", line
            ):
                break
    # ORCA prints rigid translations/rotations as exactly zero and may omit
    # those rows from IR. Keep every printed mode; only pair actual IR rows.
    selected = [
        mode
        for mode in modes.values()
        if mode["frequency_cm1"] != 0 or mode["ir_intensity_km_mol"] is not None
    ]
    result = {
        "modes": list(modes.values()),
        "mode_indices": [m["mode_index"] for m in selected],
        "vibfreqs": [m["frequency_cm1"] for m in selected],
    }
    if selected and all(m["ir_intensity_km_mol"] is not None for m in selected):
        result["vibirs"] = [m["ir_intensity_km_mol"] for m in selected]
    else:
        result["reason"] = reason
    return result


def _cclib(text: str) -> dict[str, Any]:
    from cclib.parser import ORCA

    try:
        parser = ORCA(io.StringIO(text), loglevel=logging.CRITICAL)
        data = parser.parse().getattributes(tolists=True)
    except Exception as exc:
        return {"status": "unavailable", "reason": type(exc).__name__}
    # Preserve complete scientific arrays, with cclib's documented units.
    names = (
        "atomnos",
        "atomcoords",
        "atommasses",
        "charge",
        "mult",
        "scfenergies",
        "optdone",
        "geovalues",
        "geotargets",
        "vibfreqs",
        "vibdisps",
        "vibramans",
        "moenergies",
        "mocoeffs",
        "homos",
        "etenergies",
        "etoscs",
        "etsecs",
        "etsyms",
        "atomcharges",
        "enthalpy",
        "entropy",
        "freeenergy",
        "zpve",
        "temperature",
        "pressure",
    )
    metadata = dict(data.get("metadata", {}))
    for key in ("wall_time", "cpu_time"):
        durations = metadata.pop(key, None)
        if durations is not None:
            metadata[key + "_seconds"] = [duration.total_seconds() for duration in durations]
    return {
        "status": "ok",
        "metadata": metadata,
        "units": {
            "atomcoords": "angstrom",
            "scfenergies": "eV",
            "vibfreqs": "cm^-1",
            "moenergies": "eV",
            "etenergies": "cm^-1",
            "enthalpy": "hartree",
            "freeenergy": "hartree",
            "entropy": "hartree/K",
            "zpve": "hartree",
        },
        "data": {name: data[name] for name in names if name in data},
    }


def parse_output(path: Path, *, use_cclib: bool = True) -> dict[str, Any]:
    before = path.stat()
    raw = path.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    segment, source = current_segment(text)
    digest = hashlib.sha256(raw).hexdigest()
    versions = re.findall(r"\bProgram Version\s+(\S+)", text[: len(text) - len(segment)] + segment)
    energy = re.findall(rf"^\s*FINAL SINGLE POINT ENERGY\s+({NUMBER})\s*$", segment, re.M)
    vibrations = printed_vibrations(segment)
    enrichment = _cclib(segment) if use_cclib else {"status": "not_requested"}
    after = path.stat()
    unchanged = (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) == (
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    )
    errors = re.findall(
        r"^.*(?:ORCA finished by error termination|ORCA TERMINATED ABNORMALLY|SCF NOT CONVERGED).*$",
        segment,
        re.M | re.I,
    )
    normal = bool(re.search(r"\*+\s*ORCA TERMINATED NORMALLY\s*\*+", segment))
    spectrum = build_infrared_spectrum(
        vibrations,
        source_sha256=digest,
        segment_index=source["segment_index"],
        schema_version="chem.compute.orca.ir-spectrum.v1",
    )
    # Mode identities are ORCA's printed zero-based indices, not list positions.
    for stick, mode in zip(spectrum["sticks"], vibrations.get("mode_indices", []), strict=False):
        stick["mode_index"] = mode
    return {
        "engine": "orca",
        "parser_contract": "orca.native-output.v1",
        "source_sha256": digest,
        "source": str(path),
        "source_unchanged": unchanged,
        "current_segment": source,
        "program_version": versions[-1] if versions else None,
        "normal_termination": normal,
        "error_markers": errors,
        "optimization_converged": bool(re.search(r"THE OPTIMIZATION HAS CONVERGED", segment)),
        "last_scf_energy_hartree": float(energy[-1]) if energy else None,
        "vibrations": vibrations,
        "ir_spectrum": spectrum,
        "cclib": enrichment,
        "warnings": [] if enrichment["status"] == "ok" else ["cclib_enrichment_unavailable"],
    }


def assess_output(parsed: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    blockers = []
    if not parsed["normal_termination"]:
        blockers.append("orca_normal_termination_missing")
    if parsed["error_markers"]:
        blockers.append("orca_error_termination")
    if not parsed["source_unchanged"]:
        blockers.append("orca_output_changed_during_parse")
    if parsed["last_scf_energy_hartree"] is None:
        blockers.append("orca_final_energy_missing")
    if expected.get("optimization_requested") and not parsed["optimization_converged"]:
        blockers.append("orca_optimization_not_converged")
    if expected.get("frequency_requested"):
        frequencies = parsed["vibrations"]["vibfreqs"]
        if not frequencies:
            blockers.append("orca_vibrational_frequencies_missing")
        if any(value < 0 for value in frequencies):
            blockers.append("orca_imaginary_frequencies_for_minimum")
        if parsed["ir_spectrum"]["status"] != "available":
            blockers.append("orca_paired_ir_intensities_missing")
    return {
        "status": "pass" if not blockers else "blocked",
        "blockers": blockers,
        "scope": "termination_energy_and_requested_minimum_opt_freq",
        "method_species_binding": "not_assessed",
        "scientifically_qualified": False,
    }
