"""ORCA output/HESS quantities for portable shared scientific operations."""
from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Any

from chem_compute_orca.hess_reader import parse_hess
from chem_compute_orca.results import (
    NUMBER,
    _cclib,
    current_segment,
    printed_electronic,
    printed_vibrations,
    without_credits,
)

VERSION = "orca.scientific-reader.v14"

THERMAL_FIELDS = {
    "temperature_kelvin": ("Temperature", "K"),
    "pressure_atm": ("Pressure", "atm"),
    "sum_electronic_thermal_enthalpy_hartree": ("Total Enthalpy", "Eh"),
    "sum_electronic_thermal_gibbs_hartree": ("Final Gibbs free energy", "Eh"),
}
THERMAL_LINE = re.compile(
    rf"(?im)^[ \t]*({'|'.join(label for label, _ in THERMAL_FIELDS.values())})"
    rf"[ \t]+\.+[ \t]+({NUMBER})[ \t]+(\S+)[ \t\r]*$"
)


def _summary_thermochemistry(segment):
    if len(re.findall(r"(?im)^[ \t]*THERMOCHEMISTRY\s+AT\b", segment)) > 1:
        return dict(status="unavailable", reason="ambiguous_printed_thermochemistry")
    printed = {}
    for label, value, unit in THERMAL_LINE.findall(segment):
        number = float(re.sub("[Dd]", "E", value))
        printed.setdefault(label.casefold(), set()).add((number, unit.casefold()))
    values = {}
    for key, (label, expected_unit) in THERMAL_FIELDS.items():
        matches = printed.get(label.casefold(), set())
        if len(matches) > 1:
            return dict(status="unavailable", reason="ambiguous_printed_thermochemistry")
        if matches:
            number, unit = next(iter(matches))
            if unit == expected_unit.casefold() and math.isfinite(number):
                values[key] = number
    return dict(
        status="available" if values.keys() == THERMAL_FIELDS.keys() else "partial" if values else "unavailable",
        **values,
    )


def _candidate_title(segment):
    tags = set(re.findall(r"(?m)^[ \t]*(?:\|[ \t]*\d+>[ \t]*)?#[ \t]*([a-f0-9]{64})[ \t\r]*$", segment))
    return tags.pop() if len(tags) == 1 else None


def read_scientific(path: str, raw: bytes, *, segment_index: int | None = None, irc_role=None, fragment_energy=False, summary_level=None, progress_state=None, spectral=False, summary_evidence=False, scoped_segment=False) -> dict[str, Any]:
    if progress_state is not None:
        from .log_progress import advance

        return advance(progress_state, raw)
    text = raw.decode("utf-8", errors="replace")
    if Path(path).suffix.lower() == ".hess":
        if fragment_energy or summary_level is not None:
            raise ValueError("orca_single_point_output_required")
        return {"data": parse_hess(text), "source": {"segment_index": 0, "format": "hess"}, "parser_version": VERSION}
    if scoped_segment:
        segment, source = text, {"segment_index": 0, "segment_count": 1, "start_line": 1}
    else:
        segment, source = current_segment(text, segment_index)
    if spectral:
        if "ORCA TERMINATED NORMALLY" not in segment or re.search(r"error termination|SCF NOT CONVERGED",segment,re.I):
            raise ValueError("complete_orca_output_required")
        return segment, source, printed_vibrations(segment)
    if summary_level is not None:
        from .results import single_point_reference

        original_segment = segment
        route = " ".join(re.findall(r"(?m)^[ \t]*(?:\|\s*\d+>\s*)?!([^\n]*)",segment))
        if summary_level not in ("MP2","RI-MP2","CCSD(T)","DLPNO-CCSD(T)","DLPNO-CCSD(T1)","FINAL"):
            raise ValueError("unsupported_orca_total")
        if summary_level!="FINAL" and summary_level not in route.upper().split():
            raise ValueError("orca_method_not_confirmed")
        segment = without_credits(segment)
        if re.search(r"(?im)^[ \t*=-]*RELAXED SURFACE SCAN\s+(?:STEP|POINT)\b", segment):
            raise ValueError("orca_relaxed_scan_requires_point_qualification")
        stationary = "FINAL ENERGY EVALUATION AT THE STATIONARY POINT"
        converged = "THE OPTIMIZATION HAS CONVERGED"
        done = "OPTIMIZATION RUN DONE"
        reference = segment
        if stationary in segment or converged in segment or done in segment:
            if (any(segment.count(marker) != 1 for marker in (stationary, converged, done))
                    or not segment.index(converged) < segment.index(stationary) < segment.index(done)
                    or re.search(r"BSSE|COUNTERPOISE|QM/?MM|SCF NOT CONVERGED|ERROR TERMINATION|RELAXED SURFACE SCAN", segment, re.I)):
                raise ValueError("orca_unambiguous_optimization_required")
            reference = segment.split(stationary)[1]
            if "FINAL SINGLE POINT ENERGY" not in reference.split(done)[0]:
                raise ValueError("orca_stationary_energy_missing")
        energy=single_point_reference(reference)["complex_energy_hartree"]
        if irc_role == "single_point":
            from .irc import endpoint_record

            return {
                **endpoint_record(segment, irc_role),
                "segment": source,
                "energy_hartree": energy,
                "energy_selection": {"level": summary_level, "segment_index": source["segment_index"]},
                "echoed_candidate_id": _candidate_title(segment),
                "s2": printed_electronic(segment).get("s2"),
            }
        result = {"echoed_candidate_id": _candidate_title(segment),
                "energy_hartree":energy,"segment":source["segment_index"],"route":route,"printed_electronic":printed_electronic(segment)}
        if summary_evidence:
            from chem_compute_core.molecular_spectra import printed_summary

            from .irc import endpoint_record

            evidence = printed_summary(
                original_segment, source, "orca", printed_vibrations(segment), endpoint_record,
            )
            evidence["thermochemistry"] = _summary_thermochemistry(segment)
            result["evidence"] = evidence
        return result
    if fragment_energy:
        from .results import single_point_reference

        return {**single_point_reference(segment), "segment_index":source["segment_index"]}
    if irc_role:
        from .irc import endpoint_record

        return {**endpoint_record(segment, irc_role), "segment": source,
                "echoed_candidate_id": _candidate_title(segment),
                "s2": printed_electronic(segment).get("s2")}
    read = _cclib(segment)
    if read["status"] != "ok":
        raise ValueError("orca_scientific_data_unavailable:" + str(read.get("reason")))
    data = read["data"]
    if re.search(r"\bQM/?MM\b",without_credits(segment),re.I):
        data["energy_scope"] = "qmmm"
    data["printed_electronic"] = printed_electronic(segment)
    # Printed IR mode identities override no other scientific quantity.
    vibrations = printed_vibrations(segment)
    if vibrations.get("vibfreqs"):
        data["printed_vibrations"] = vibrations
        data["source_sha256"] = hashlib.sha256(raw).hexdigest()
    return {"data": data, "source": source, "parser_version": VERSION}
