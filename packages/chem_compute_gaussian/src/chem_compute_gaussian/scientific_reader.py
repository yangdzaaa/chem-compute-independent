"""Lossless last-segment scientific quantities for shared analysis documents."""
from __future__ import annotations

import io
import logging
import re
from pathlib import Path
from typing import Any

from cclib.parser import FChk, Gaussian
from chem_compute_core.molecular_analysis import scientific_json

from chem_compute_gaussian.toolkit import parse_gaussian_text

VERSION = "gaussian.scientific-reader.v12"


def _summary_thermochemistry(parsed):
    values = {
        key: value for key, value in {**parsed["conditions"], **parsed["thermochemistry"]}.items()
        if value is not None
    }
    complete = {
        "temperature_kelvin", "pressure_atm", "sum_electronic_thermal_gibbs_hartree",
        "sum_electronic_thermal_enthalpy_hartree",
    } <= values.keys()
    return dict(status="available" if complete else "partial" if values else "unavailable", **values)


def _candidate_title(segment):
    tags = set(re.findall(r"(?m)^[ \t]*([a-f0-9]{64})[ \t\r]*$", segment))
    return tags.pop() if len(tags) == 1 else None


def read_scientific(path: str, raw: bytes, *, segment_index: int | None = None, irc_role=None, fragment_energy=False, summary_level=None, progress_state=None, spectral=False, summary_evidence=False, scoped_segment=False) -> dict[str, Any]:
    if progress_state is not None:
        from .log_progress import advance

        return advance(progress_state, raw)
    text = raw.decode("utf-8", errors="replace")
    if Path(path).suffix.lower() in {".fchk", ".fch"}:
        parser, segment, source = FChk, text, {"segment_index": 0, "format": "fchk"}
    elif scoped_segment:
        parser, segment, selected = Gaussian, text, 0
        parsed = parse_gaussian_text(segment)
        source = parsed["log_scope"]
        if source["segment_count"] != 1:
            raise ValueError("multiple_jobs_in_review_window")
    else:
        from chem_compute_gaussian.log_segments import GaussianLogBoundary

        boundary = GaussianLogBoundary()
        lines = text.splitlines(keepends=True)
        starts = [0]
        for index, line in enumerate(lines):
            if boundary.consume_line(line):
                starts.append(index)
        selected = len(starts) - 1 if segment_index is None else segment_index
        if type(selected) is not int or not 0 <= selected < len(starts):
            raise ValueError("gaussian_segment_index_out_of_range")
        end = starts[selected + 1] if selected + 1 < len(starts) else len(lines)
        segment = text if selected == 0 and len(starts) == 1 else "".join(lines[starts[selected]:end])
        del lines
        source = {"policy": "current_segment_only", "segment_index": selected,
            "segment_count": len(starts), "start_line": starts[selected] + 1, "end_line": end}
        parser = Gaussian
    if spectral:
        lower = segment.lower()
        if parser is not Gaussian or "normal termination of gaussian" not in lower or "error termination" in lower:
            raise ValueError("complete_gaussian_log_required")
        return segment, source, {}
    if parser is Gaussian and not scoped_segment:
        parsed = parse_gaussian_text(segment)
        source = {**parsed["log_scope"], **source}
    if summary_level is not None:
        if parser is not Gaussian or not parsed["normal_termination"] or parsed["error_termination"]:
            raise ValueError("complete_gaussian_output_required")
        family=parsed["family_evidence"]
        if family.get("scan_summary") and any(not table["complete"] for table in family["scan_segments"]):
            raise ValueError("incomplete_scan_summary")
        electronic=parsed["printed_electronic"]
        energies=electronic["correlated_total_hartree"]
        if family.get("counterpoise_detected"):
            energies={"CP":family.get("counterpoise_corrected_energy_hartree")} if family.get("bsse_energy_hartree") is not None else {}
        elif "oniom_gridpoints" in family:
            energies={"ONIOM":family.get("oniom_extrapolated_energy_hartree")} if family.get("oniom_layers_complete") else {}
        else:
            energies={**energies,"SCF":parsed.get("last_scf_energy_hartree")}
        if energies.get(summary_level) is None:
            raise ValueError("requested_gaussian_total_unavailable")
        if irc_role == "single_point":
            from .irc import endpoint_record

            return {
                **endpoint_record(segment, irc_role),
                "segment": source,
                "energy_hartree": energies[summary_level],
                "energy_selection": {"level": summary_level, "segment_index": selected},
                "echoed_candidate_id": _candidate_title(segment),
                "s2": (parsed.get("spin_diagnostics") or {}).get("s2_after"),
            }
        result = {"echoed_candidate_id": _candidate_title(segment),
                "energy_hartree":energies[summary_level],"segment":selected,"printed_electronic":electronic,
                "optimization_converged":parsed["optimization_completed"],"imaginary_count":parsed["imaginary_frequency_count"]}
        if summary_evidence:
            from chem_compute_core.molecular_spectra import printed_summary

            from .irc import endpoint_record

            evidence = printed_summary(segment, source, "gaussian", {}, endpoint_record)
            evidence["thermochemistry"] = _summary_thermochemistry(parsed)
            if family["scan_summary"]:
                scan_tables = family["scan_segments"]
                evidence["scan"] = {
                    "status": "available", "table_count": len(scan_tables),
                    "point_count": family["scan_energy_count"], "tables": scan_tables,
                }
            result["evidence"] = evidence
        return result
    if fragment_energy:
        if parser is not Gaussian or not parsed["normal_termination"] or parsed["error_termination"]:
            raise ValueError("gaussian_normal_counterpoise_output_required")
        family = parsed["family_evidence"]
        keys = ("counterpoise_corrected_energy_hartree", "bsse_energy_hartree", "fragment_sum_hartree")
        if "oniom_gridpoints" in family or any(family.get(k) is None for k in keys[:2]):
            raise ValueError("gaussian_counterpoise_summary_required")
        return {"segment_index":selected, **{k:family[k] for k in keys if k in family}}
    if irc_role:
        from .irc import endpoint_record

        return {**endpoint_record(segment, irc_role), "segment": source,
                "echoed_candidate_id": _candidate_title(segment),
                "s2": (parsed.get("spin_diagnostics") or {}).get("s2_after")}
    data = parser(io.StringIO(segment), loglevel=logging.CRITICAL).parse()
    if data is None:
        raise ValueError("gaussian_scientific_data_unavailable")
    values = scientific_json(data.getattributes(tolists=True))
    if parser is Gaussian:
        values["printed_electronic"]=parsed["printed_electronic"]
        family = parsed["family_evidence"]
        if family.get("counterpoise_detected") or "oniom_gridpoints" in family:
            values["energy_scope"] = "fragment_or_layer"
    return {"data": values, "source": source, "parser_version": VERSION}
