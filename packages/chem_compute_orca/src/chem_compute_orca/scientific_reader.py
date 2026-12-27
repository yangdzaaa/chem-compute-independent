"""ORCA output/HESS quantities for portable shared scientific operations."""
from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Any

from chem_compute_orca.electronic_methods import (
    CORRELATED_METHODS,
    NORMAL_END,
    RESULT_LINE,
    RUN_ERROR,
    STREAM_MARKER,
    active_occupations,
    casscf_states,
    corroborate_total,
    echoed_methods,
    multireference_evidence,
)
from chem_compute_orca.hess_reader import parse_hess
from chem_compute_orca.results import (
    OPTIMIZATION_CONVERGED,
    OPTIMIZATION_FAILURE,
    THERMAL_FIELDS,
    _cclib,
    contains_gaussian_output,
    current_segment,
    electronic_route,
    initial_frequencies_only,
    negative_rotational_entropy,
    printed_electronic,
    printed_symmetry_number,
    printed_vibrations,
    termination_evidence,
    thermal_records,
    without_credits,
)

VERSION = "orca.scientific-reader.v40"


def _summary_thermochemistry(segment):
    segment = segment.rpartition(OPTIMIZATION_CONVERGED)[2]
    blocks = re.split(r"(?im)^[ \t]*THERMOCHEMISTRY\s+AT\b", segment, maxsplit=2)
    if len(blocks) > 2:
        return dict(status="unavailable", reason="ambiguous_printed_thermochemistry")
    printed = {}
    try:
        for label, number, unit in thermal_records(segment):
            # ORCA repeats the same H in its enthalpy and Gibbs summaries.
            # T, P and G must each occur once, as for the IRC reader.
            entries = printed.setdefault(label, [])
            if label != "total enthalpy" or not entries or entries[0] != (number, unit):
                entries.append((number, unit))
    except ValueError as exc:
        return dict(status="unavailable", reason=str(exc))
    values = {}
    for key, (label, expected_unit) in THERMAL_FIELDS.items():
        matches = printed.get(label.casefold(), [])
        if len(matches) > 1:
            return dict(status="unavailable", reason="ambiguous_printed_thermochemistry")
        if matches:
            number, unit = next(iter(matches))
            if unit != expected_unit.casefold() or not math.isfinite(number):
                return dict(status="unavailable", reason="orca_invalid_thermal_record")
            values[key] = number
    complete = THERMAL_FIELDS.keys() <= values.keys()
    if corrections := printed.get("g-e(el)"):
        if len(corrections) != 1:
            return dict(status="unavailable", reason="ambiguous_printed_thermochemistry")
        values["thermal_correction_gibbs_hartree"] = next(iter(corrections))[0]
    if negative_rotational_entropy(segment):
        return dict(status="partial", reason="orca_negative_rotational_entropy", **values)
    try:
        if (symmetry := printed_symmetry_number(blocks[-1])) is not None:
            values["rotational_symmetry_number"] = symmetry
    except ValueError as exc:
        return dict(status="partial", reason=str(exc), **values)
    return dict(
        status="available" if complete else "partial" if values else "unavailable",
        **values,
    )


def _candidate_title(segment):
    tags = set(re.findall(r"(?m)^[ \t]*(?:\|[ \t]*\d+>[ \t]*)?#[ \t]*([a-f0-9]{64})[ \t\r]*$", segment))
    return tags.pop() if len(tags) == 1 else None


_ROUTE = re.compile(r"^[ \t]*(?:\|[ \t]*\d+>[ \t]*)?!([^#\r\n]*)")
_STATIONARY = "FINAL ENERGY EVALUATION AT THE STATIONARY POINT"
_OPTIMIZATION_DONE = "OPTIMIZATION RUN DONE"
_NUMERIC_ROW = re.compile(r"[0-9.+-][0-9DdEe.+ \t-]*")
_REVIEW_MARKER = re.compile(
    OPTIMIZATION_FAILURE.pattern + "|" + RUN_ERROR.pattern + r"|FINAL SINGLE POINT ENERGY|BSSE|COUNTERPOISE|QM/?MM|"
    r"RELAXED SURFACE SCAN|ORCA TERMINATED NORMALLY|Expectation value of <S\*\*2>|Mayer bond orders|"
    r"THERMOCHEMISTRY\s+AT\b|" + STREAM_MARKER + "|" + "|".join((OPTIMIZATION_CONVERGED, _STATIONARY, _OPTIMIZATION_DONE)),
    re.I,
)


def _accepted_energy(segment, level, route):
    from .results import single_point_reference

    if level not in {*CORRELATED_METHODS, "CASSCF", "FINAL"}:
        raise ValueError("unsupported_orca_total")
    if (ending := NORMAL_END.search(segment)) and RESULT_LINE.search(segment, ending.end()):
        raise ValueError("ambiguous_restart_after_termination")
    methods = echoed_methods(segment, route) if level != "FINAL" else {}
    if level in CORRELATED_METHODS and (
        methods["correlated_methods"] != [level] or methods["multireference_methods"]
    ):
        raise ValueError("orca_method_not_confirmed")
    if level == "CASSCF" and (
        methods["multireference_methods"] != ["CASSCF"] or methods["correlated_methods"]
        or methods["casscf_block_count"] > 1 or "perturbation" in methods["active_space"]
    ):
        raise ValueError("orca_single_root_casscf_request_required")
    if re.search(r"(?im)^[ \t*=-]*RELAXED SURFACE SCAN\s+(?:STEP|POINT)\b", segment):
        raise ValueError("orca_relaxed_scan_requires_point_qualification")
    if OPTIMIZATION_FAILURE.search(segment):
        raise ValueError("orca_optimization_not_converged")
    markers = (OPTIMIZATION_CONVERGED, _STATIONARY, _OPTIMIZATION_DONE)
    if any(marker in segment for marker in markers):
        if (
            any(segment.count(marker) != 1 for marker in markers)
            or not segment.index(OPTIMIZATION_CONVERGED) < segment.index(_STATIONARY) < segment.index(_OPTIMIZATION_DONE)
            or RUN_ERROR.search(segment)
            or re.search(r"BSSE|COUNTERPOISE|QM/?MM|RELAXED SURFACE SCAN", segment, re.I)
        ):
            raise ValueError("orca_unambiguous_optimization_required")
        segment = segment.split(_STATIONARY, 1)[1]
        if "FINAL SINGLE POINT ENERGY" not in segment.split(_OPTIMIZATION_DONE, 1)[0]:
            raise ValueError("orca_stationary_energy_missing")
    energy = single_point_reference(segment)["complex_energy_hartree"]
    if level in CORRELATED_METHODS:
        return energy, corroborate_total(segment, level, energy)
    if level == "CASSCF":
        roots = casscf_states(segment)
        space = methods["active_space"]
        if (
            len(roots) != 1 or "electrons" not in space or "orbitals" not in space
            or not 0 < space["electrons"] <= 2 * space["orbitals"]
            or space.get("roots_per_multiplicity", [1]) != [1]
            or space.get("multiplicities", [roots[0]["multiplicity"]]) != [roots[0]["multiplicity"]]
        ):
            raise ValueError("orca_single_root_casscf_evidence_required")
        root = roots[0]
        electrons, orbitals = space["electrons"], space["orbitals"]
        unpaired = root["multiplicity"] - 1
        if not 0 <= unpaired <= min(electrons, 2 * orbitals - electrons) or (electrons - unpaired) % 2:
            raise ValueError("orca_casscf_active_space_spin_incompatible")
        if not math.isclose(root["energy_hartree"], energy, rel_tol=0, abs_tol=5e-8):
            raise ValueError("orca_casscf_root_energy_mismatch")
        before_end = NORMAL_END.search(segment).start()
        if active_occupations(segment[:before_end], space)["status"] == "inconsistent":
            raise ValueError("orca_casscf_active_occupation_mismatch")
        return energy, {"method": level, "label": "CAS-SCF STATES FOR BLOCK", "root": root,
                        "active_space": space, "final_total_hartree": energy}
    return energy, None


def _summary(segment, route, selected, tag, source, include_evidence, *, original_segment=None, observations=None):
    energy, energy_evidence = selected
    result = dict(echoed_candidate_id=tag, energy_hartree=energy, segment=source["segment_index"],
                  route=route, printed_electronic=printed_electronic(segment))
    if energy_evidence is not None:
        result["printed_electronic"]["energy_evidence"] = energy_evidence
    result["energy_selection"] = dict(
        kind="final_electronic" if energy_evidence is None else (
            "casscf_root_electronic" if energy_evidence["method"] == "CASSCF" else "correlated_electronic"
        ),
        unit="hartree",
        label="FINAL SINGLE POINT ENERGY" if energy_evidence is None else energy_evidence["label"],
    )
    if energy_evidence and energy_evidence["method"] == "CASSCF":
        result["printed_electronic"]["multireference"] = multireference_evidence(segment, route)
    if include_evidence:
        from chem_compute_core.molecular_spectra import printed_summary

        from .irc import endpoint_record

        vibrations = printed_vibrations(segment if observations is None else observations.vibration_text())
        if observations is not None:
            vibrations["vibration_table_count"] = observations.vibration_table_count
        evidence = printed_summary(original_segment, source, "orca", vibrations, endpoint_record,
                                   observations=observations)
        if initial_frequencies_only(segment):
            evidence["vibrations"] = dict(status="unavailable", reason="orca_stationary_frequencies_missing")
        result["imaginary_count"] = evidence["vibrations"].get("imaginary_count")
        evidence["thermochemistry"] = _summary_thermochemistry(segment)
        if evidence["thermochemistry"]["status"] == "available" and evidence["vibrations"]["status"] != "available":
            evidence["thermochemistry"]["qualification_blockers"] = ["vibrations_unavailable"]
        result["evidence"] = evidence
    return result


class _SummaryStream:
    def __init__(self, level, include_evidence):
        from chem_compute_core.molecular_log_evidence import LogObservations

        self.level = level
        self.observations = LogObservations("orca") if include_evidence else None
        self.review_lines = []
        self.route = []
        self.tags = set()
        self.mayer = False
        self.credit_start = None
        self.foreign_output = False

    def consume(self, block):
        text = block.decode("utf-8", errors="replace")
        self.foreign_output |= contains_gaussian_output(text)
        for line in text.splitlines(keepends=True):
            stripped = line.strip()
            if stripped == "With contributions from (in alphabetic order):":
                self.credit_start = len(self.review_lines)
            if stripped == "INPUT FILE" and self.credit_start is not None:
                del self.review_lines[self.credit_start:]
                self.credit_start = None
            if match := _ROUTE.match(line):
                self.route.append(match[1])
            if "#" in line and len(self.tags) < 2 and (tag := _candidate_title(line)) is not None:
                self.tags.add(tag)
            if self.observations is not None:
                self.observations.consume(line if self.credit_start is None else "\n")
            # Matrix rows may carry geometry or mode evidence, but cannot
            # contain any review label. Keep the Mayer block terminator.
            if not self.mayer and _NUMERIC_ROW.fullmatch(stripped):
                continue
            if _REVIEW_MARKER.search(line) or RESULT_LINE.match(line):
                self.review_lines.append(line)
                self.mayer = self.mayer or stripped.casefold().startswith("mayer bond orders")
            elif self.mayer:
                self.review_lines.append(line)
                if stripped and "B(" not in stripped:
                    self.mayer = False
            elif self.level == "CASSCF" and line.lstrip().startswith("|"):
                self.review_lines.append(line)

    def result(self):
        if self.foreign_output:
            raise ValueError("orca_log_contains_gaussian_output")
        segment = "".join(self.review_lines)
        route = " ".join(self.route)
        return _summary(segment, route, _accepted_energy(segment, self.level, route),
                        next(iter(self.tags)) if len(self.tags) == 1 else None,
                        {"segment_index": 0}, self.observations is not None,
                        observations=self.observations)


def read_scientific(path: str, raw: bytes, *, segment_index: int | None = None, irc_role=None, irc_prepare=None, irc_source=None, fragment_energy=False, summary_level=None, progress_state=None, spectral=False, summary_evidence=False, scoped_segment=False, review_blocks=None, review_stream=False) -> dict[str, Any] | _SummaryStream:
    if progress_state is not None:
        from .log_progress import advance

        return advance(progress_state, raw)
    if review_stream or review_blocks is not None:
        summary = _SummaryStream(summary_level, summary_evidence)
        if review_stream:
            return summary
        for block in review_blocks:
            summary.consume(block)
        return summary.result()
    text = raw.decode("utf-8", errors="replace")
    if Path(path).suffix.lower() == ".hess":
        if segment_index is not None and (type(segment_index) is not int or segment_index != 0):
            raise ValueError("orca_segment_index_out_of_range")
        if spectral or irc_role:
            raise ValueError("complete_orca_output_required")
        if fragment_energy or summary_level is not None:
            raise ValueError("orca_single_point_output_required")
        return {"data": parse_hess(text), "source": {"segment_index": 0, "format": "hess"}, "parser_version": VERSION}
    if scoped_segment:
        segment, source = text, {"segment_index": 0, "segment_count": 1, "start_line": 1}
    else:
        segment, source = current_segment(text, segment_index)
    if contains_gaussian_output(segment):
        raise ValueError("orca_log_contains_gaussian_output")
    if spectral:
        ending = NORMAL_END.search(segment)
        if ending is None or RUN_ERROR.search(segment):
            raise ValueError("complete_orca_output_required")
        if RESULT_LINE.search(segment, ending.end()) or NORMAL_END.search(segment, ending.end()):
            raise ValueError("orca_spectral_data_after_termination")
        return segment, source, printed_vibrations(segment)
    if summary_level is not None:
        original_segment = segment
        route = " ".join(match[1] for match in re.finditer(_ROUTE.pattern, segment, re.M))
        segment = without_credits(segment)
        selected = _accepted_energy(segment, summary_level, route)
        if irc_role == "single_point":
            from .irc import endpoint_record

            return {
                **endpoint_record(segment, irc_role),
                "segment": source,
                "energy_hartree": selected[0],
                "energy_selection": {"level": summary_level, "segment_index": source["segment_index"],
                                     "printed": selected[1]},
                "echoed_candidate_id": _candidate_title(segment),
                "s2": printed_electronic(segment).get("s2"),
            }
        return _summary(segment, route, selected, _candidate_title(segment), source, summary_evidence,
                        original_segment=original_segment)
    if fragment_energy:
        from .irc import endpoint_record
        from .results import single_point_reference

        reference = single_point_reference(segment)
        record = endpoint_record(segment, "single_point")
        if len(record["frames"]) != 1:
            raise ValueError("orca_fragment_complex_requires_one_geometry")
        atomnos, coordinates = record["frames"][0]
        return {**reference, "segment_index": source["segment_index"], "route": record["route"],
                "state": record["state"], "atomnos": atomnos, "coordinates_angstrom": coordinates}
    if irc_role:
        from .irc import endpoint_record

        record = {**endpoint_record(segment, irc_role, path=path, irc_source=irc_source), "segment": source,
                  "echoed_candidate_id": _candidate_title(segment),
                  "s2": printed_electronic(segment).get("s2")}
        if irc_prepare is not None:
            from .irc import render_continuation

            record["custom_isotopes"] = bool(re.search(
                r"(?i)\bIsotopes\b|\bM\s*=|\bmass\s*(?:=|\d)", segment,
            ))
            record["inputs"] = render_continuation(
                record, "transition_state" if irc_role == "frequency" else irc_role, irc_prepare, segment,
            )
        return record
    if termination_evidence(segment)[1]:
        raise ValueError("ambiguous_restart_after_termination")
    read = _cclib(segment)
    if read["status"] != "ok":
        raise ValueError("orca_scientific_data_unavailable:" + str(read.get("reason")))
    data = read["data"]
    if re.search(r"\bQM/?MM\b",without_credits(segment),re.I):
        data["energy_scope"] = "qmmm"
    data["printed_electronic"] = printed_electronic(segment)
    thermal = _summary_thermochemistry(segment)
    if thermal["status"] != "unavailable" or "reason" in thermal:
        data["printed_thermochemistry"] = thermal
    route = electronic_route(segment)
    if evidence := multireference_evidence(segment, route):
        data["printed_electronic"]["multireference"] = evidence
    # Printed IR mode identities override no other scientific quantity.
    vibrations = printed_vibrations(segment)
    if vibrations.get("vibfreqs"):
        data["printed_vibrations"] = vibrations
        data["source_sha256"] = hashlib.sha256(raw).hexdigest()
    return {"data": data, "source": source, "parser_version": VERSION}
