"""Lossless last-segment scientific quantities for shared analysis documents."""
from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any

from cclib.parser import FChk, Gaussian
from chem_compute_core.molecular_analysis import scientific_json

from chem_compute_gaussian.toolkit import parse_gaussian_text

VERSION = "gaussian.scientific-reader.v2"


def read_scientific(path: str, raw: bytes, *, segment_index: int | None = None, irc_role=None, fragment_energy=False) -> dict[str, Any]:
    text = raw.decode("utf-8", errors="replace")
    if Path(path).suffix.lower() in {".fchk", ".fch"}:
        parser, segment, source = FChk, text, {"segment_index": 0, "format": "fchk"}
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
        segment = "".join(lines[starts[selected]:end])
        parsed = parse_gaussian_text(segment)
        source = {**parsed["log_scope"], "segment_index": selected,
            "segment_count": len(starts), "start_line": starts[selected] + 1, "end_line": end}
        parser = Gaussian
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

        return {**endpoint_record(segment, irc_role), "segment": source}
    data = parser(io.StringIO(segment), loglevel=logging.CRITICAL).parse()
    if data is None:
        raise ValueError("gaussian_scientific_data_unavailable")
    values = scientific_json(data.getattributes(tolists=True))
    if parser is Gaussian:
        family = parsed["family_evidence"]
        if family.get("counterpoise_detected") or "oniom_gridpoints" in family:
            values["energy_scope"] = "fragment_or_layer"
    return {"data": values, "source": source, "parser_version": VERSION}
