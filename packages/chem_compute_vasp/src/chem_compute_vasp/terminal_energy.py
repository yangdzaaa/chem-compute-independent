"""Compare only like energy channels in the same ionic footer (all values in eV)."""

from __future__ import annotations

import math
import re
from itertools import pairwise
from pathlib import Path

from chem_compute_core.log_stream import scan_text_log
from chem_compute_core.runtime_support import JsonDict

from chem_compute_vasp.live_log import OszicarSteps
from chem_compute_vasp.neb_band_reader import oszicar_matches

_CHANNELS = {
    "free_energy_ev": "energy",
    "energy_sigma0_ev": "sigma0",
    "energy_without_entropy_ev": "without_entropy",
}


def scan_terminal_oszicar(
    path: Path, *, closed_records_only: bool,
) -> tuple[OszicarSteps, str, list[str]]:
    """Retain a bounded tail, a digest and evidence of any newer cycle."""
    if path.is_symlink() or not path.is_file():
        raise ValueError("scientific_input_missing_or_symlink:OSZICAR")
    history = OszicarSteps(live=True)
    blockers: list[str] = []

    def consume(block: str) -> None:
        if not block.endswith("\n"):
            blockers.append("oszicar_trailing_record_incomplete")
            if closed_records_only:
                block = block.rpartition("\n")[0]
        history.consume(block.splitlines())

    identity = scan_text_log(path, consume, buffer_bytes=65_536)
    if not identity["source_unchanged"]:
        blockers.append("scientific_output_changed_during_assessment")
    if history.segment != 1:
        blockers.append("oszicar_contains_restarted_segments")
    if history.pending:
        blockers.append("oszicar_newer_electronic_cycle_pending")
    if not history.steps:
        blockers.append("oszicar_final_energy_incomplete")
    return history, identity["source_sha256"], blockers


def read_terminal_oszicar(path: Path) -> JsonDict:
    history, digest, blockers = scan_terminal_oszicar(path, closed_records_only=False)
    return {**history.result(), "source_sha256": digest, "blockers": blockers,
            "last_cycle_iterations": history.last_completed_cycle_electronic_steps}


def outcar_footer_conflicts(outcar: JsonDict) -> list[str]:
    counts = outcar.get("ionic_energy_records")
    if not counts:
        return []
    issues = []
    if any(n > 1 for n in counts.values()):
        issues.append("outcar_final_energy_ambiguous")
    for key, label in _CHANNELS.items():
        value = outcar.get(key, outcar.get("total_energy_ev") if key == "free_energy_ev" else None)
        if (key == "free_energy_ev" or key in counts) and value is None:
            issues.append(f"outcar_final_{label}_invalid")
    return issues


def oszicar_conflicts(outcar: JsonDict, row: JsonDict) -> list[str]:
    issues = []
    raw = row.get("raw", "")
    if any(len(re.findall(pattern, raw)) > 1 for pattern in (r"\bF\s*=", r"\bE0\s*=")):
        issues.append("oszicar_final_energy_ambiguous")
    if row.get("e0") is None and re.search(r"\bE0\s*=", raw):
        issues.append("oszicar_final_energy_incomplete")
    for key, field in (("free_energy_ev", "free_energy"), ("energy_sigma0_ev", "e0")):
        value = row.get(field)
        reference = outcar.get(key, outcar.get("total_energy_ev") if field == "free_energy" else None)
        if value is not None and reference is not None and not oszicar_matches(reference, value):
            issues.append(f"oszicar_outcar_{_CHANNELS[key]}_mismatch")
    return issues


def relaxation_cycle_conflicts(outcar: JsonDict, oszicar: JsonDict) -> list[str]:
    """Match explicit terminal SCF labels, not the number of rows or a configured NELM."""
    rows = oszicar.get("ionic_steps") or []
    if not rows:
        return []
    issues: list[str] = []
    if any(b["step"] <= a["step"] for a, b in pairwise(rows)):
        issues.append("oszicar_contains_restarted_segments")
    if rows[-1].get("free_energy") is None:
        issues.append("oszicar_final_energy_incomplete")
    step = outcar.get("last_ionic_iteration")
    if oszicar.get("pending_electronic_steps") or not step or rows[-1]["step"] != step:
        return issues
    iteration = (oszicar.get("last_electronic_step") or {}).get("iteration")
    expected = outcar.get("last_electronic_iteration")
    if expected and iteration and expected != iteration:
        issues.append("relaxation_oszicar_electronic_step_mismatch")
    return issues


def xml_conflicts(outcar: JsonDict, xml: JsonDict, prefix: str, *, free_tolerance: float = 1e-5) -> list[str]:
    issues = []
    for key, label in _CHANNELS.items():
        reference, observed = outcar.get(key), xml.get(key)
        if reference is not None and observed is not None and not math.isclose(
            reference, observed, abs_tol=free_tolerance if key == "free_energy_ev" else 1e-5, rel_tol=0
        ):
            issues.append(f"{prefix}_{label}_mismatch")
    return issues


def terminal_energy_review(
    outcar: JsonDict, xml: JsonDict | None, oszicar: JsonDict, stage: str, expected_step: int,
) -> JsonDict:
    """Incomplete XML is handled by the caller. Never substitute an SCF energy for an ionic value."""
    prefix = "relaxation" if stage == "relax" else stage
    scope = "last_displacement" if stage == "frequency" else "endpoint"
    records = {"OUTCAR": {key: outcar.get(key) for key in _CHANNELS}}
    issues = list(oszicar.get("blockers", []))
    issues.extend(outcar_footer_conflicts(outcar))
    if xml:
        records["vasprun.xml"] = {key: xml.get(key) for key in _CHANNELS}
        if xml.get("final_energy_block_count", 0) > 1:
            issues.append("vasprun_final_energy_ambiguous")
        if expected_step and xml.get("calculation_count") != expected_step:
            issues.append(f"{prefix}_vasprun_ionic_step_mismatch")
        else:
            issues.extend(xml_conflicts(outcar, xml, f"{prefix}_final_vasprun"))
        issues.extend(f"vasprun_final_{error}" for error in xml.get("energy_value_errors", []))
    rows = oszicar.get("ionic_steps")
    if stage == "relax":
        issues.extend(relaxation_cycle_conflicts(outcar, oszicar))
    if rows:
        row = rows[-1]
        records["OSZICAR"] = {"free_energy_ev": row["free_energy"], "energy_sigma0_ev": row["e0"]}
        if expected_step and row["step"] != expected_step:
            issues.append("oszicar_outcar_step_mismatch")
        else:
            issues.extend(oszicar_conflicts(outcar, row))
        if row["free_energy"] is None or row["e0"] is None:
            issues.append("oszicar_final_energy_incomplete")
    return {
        "scope": scope, "ionic_step": expected_step or None, "records": records,
        "vasprun_version": (xml or {}).get("generator_version"),
        "vasprun_steps": (xml or {}).get("calculation_count"),
        "oszicar_step": rows[-1]["step"] if rows else None,
        "blockers": sorted(set(issues)),
    }


def local_comparison_records(
    directory: Path, summary: JsonDict, *, stage: str = "static", expected_step: int = 1,
    oszicar: JsonDict | None = None,
) -> tuple[JsonDict, JsonDict | None]:
    """Check local companion logs for a fixed geometry or one indexed image."""
    from chem_compute_vasp.text_output import stream_vasprun_summary

    path = directory / "OSZICAR"
    if oszicar is None:
        oszicar = read_terminal_oszicar(path) if path.is_symlink() or path.exists() else {}
    path = directory / "vasprun.xml"
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("vasprun_xml_not_regular_file")
    observed = stream_vasprun_summary(path, ionic_steps=[] if stage == "static" else None) if path.is_file() else None
    xml = None
    if observed and observed["status"] == "ok" and observed["xml_root_seen"] and observed["calculation_count"]:
        xml = observed
    review = terminal_energy_review(summary, xml, oszicar, stage, expected_step)
    review["oszicar_sha256"] = oszicar.get("source_sha256")
    if observed:
        review["vasprun_sha256"] = observed["source_sha256"]
        if not observed["source_unchanged"]:
            review["blockers"].append("scientific_output_changed_during_assessment")
        elif not xml:
            review["warnings"] = ["optional_vasprun_xml_incomplete"]
    return review, xml
