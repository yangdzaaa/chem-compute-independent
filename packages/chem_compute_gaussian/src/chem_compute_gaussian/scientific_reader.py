"""Lossless last-segment scientific quantities for shared analysis documents."""
from __future__ import annotations

import hashlib
import io
import logging
import posixpath
import re
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cclib.parser.fchkparser import FChk
from cclib.parser.gaussianparser import Gaussian
from chem_compute_core.molecular_analysis import scientific_json

from chem_compute_gaussian.electronic_summary import COMPOSITE_METHODS, route_methods
from chem_compute_gaussian.log_metadata import CCLIB_MAXMEM
from chem_compute_gaussian.log_segments import RESULT_LINE, GaussianLogBoundary
from chem_compute_gaussian.toolkit import (
    contains_orca_output,
    parse_gaussian_text,
    parse_spin_diagnostics,
    parse_wavefunction_stability,
    thermal_reference_issue,
)

if TYPE_CHECKING:
    from chem_compute_core.molecular_log_evidence import LogObservations

VERSION = "gaussian.scientific-reader.v56"

_NORMAL_END = re.compile(r"(?im)^[ \t]*Normal termination of Gaussian\b[^\r\n]*")
_LOG_LINE = re.compile(r"[^\r\n]*(?:\r\n|\n|\r)|[^\r\n]+\Z")
_POST_END_RESULT = re.compile(RESULT_LINE.pattern, re.M)


def _mode_displacement_issue(segment: str, data: dict[str, Any]) -> str | None:
    """Do not let a positional parser assign a printed displacement to another center."""
    from .irc import printed_orientations

    if not data.get("vibdisps") or not data.get("atomnos"):
        return None
    # Earlier optimizations may have their own independent frequency tables.
    starts = list(re.finditer(r"(?im)^[ \t]*Harmonic frequencies\b", segment))
    start = starts[-1].start() if starts else 0
    header = re.compile(r"(?im)^[ \t]*Atom[ \t]+AN[ \t]+X[ \t]+Y[ \t]+Z\b[^\n]*\n")
    blocks = list(header.finditer(segment, start))
    if not blocks:
        return None
    for block in blocks:
        lines = _LOG_LINE.finditer(segment, block.end())
        for index, number in enumerate(data["atomnos"], 1):
            row = next(lines, None)
            fields = row[0].split() if row else []
            if (len(fields) < 5 or not fields[0].isdigit() or int(fields[0]) != index
                    or not fields[1].lstrip("-").isdigit() or int(fields[1]) != number):
                return "gaussian_displacement_atom_order_mismatch"
    # A frequency calculation followed by another orientation is not
    # necessarily a mode of the final geometry used by the viewer.
    if re.search(r"(?im)^[ \t]*(?:Standard|Input) orientation:", segment[blocks[-1].end():]):
        try:
            earlier, before = printed_orientations(segment[:blocks[-1].start()], "observation")
            latest, after = printed_orientations(segment, "observation")
        except ValueError:
            return "gaussian_displacement_geometry_unconfirmed"
        if (not before or not after or earlier["frames"] != latest["frames"]):
            return "gaussian_displacement_geometry_mismatch"
    return None


def _spin_values(diagnostics: dict[str, Any]) -> dict[str, float | None]:
    if not diagnostics.get("available"):
        return {"s2": None}
    return {"s2": diagnostics["s2_after"], "s2_before": diagnostics["s2_before"]}


def _thermal_spin(segment: str) -> dict[str, float | None]:
    ending = _NORMAL_END.search(segment)
    body = segment[:ending.start()] if ending else segment
    if re.search(r"(?im)^[ \t]*(?:Convergence criterion not met\.|SCF has not converged\b)", body):
        raise ValueError("gaussian_scf_not_converged")
    tail = body.rpartition("SCF Done:")[2]
    if parse_wavefunction_stability(tail.lower())["stable"] is False:
        raise ValueError("gaussian_unstable_wavefunction")
    return _spin_values(parse_spin_diagnostics(tail, single_scf=True))


def _summary_thermochemistry(parsed: dict[str, Any]) -> dict[str, Any]:
    values = {
        key: value for key, value in {**parsed["conditions"], **parsed["thermochemistry"]}.items()
        if value is not None
    }
    if parsed.get("rotational_symmetry_number") is not None:
        values["rotational_symmetry_number"] = parsed["rotational_symmetry_number"]
    complete = {
        "temperature_kelvin", "pressure_atm", "sum_electronic_thermal_gibbs_hartree",
        "sum_electronic_thermal_enthalpy_hartree",
    } <= values.keys()
    if parsed.get("rotational_temperature_overflow"):
        return dict(status="partial", reason="gaussian_rotational_temperature_overflow", **values)
    if parsed.get("invalid_thermal_fields"):
        return dict(status="partial", reason="gaussian_invalid_thermal_record", **values)
    if reason := thermal_reference_issue(parsed):
        return dict(status="partial", reason=reason, **values)
    return dict(status="available" if complete else "partial" if values else "unavailable", **values)


def _candidate_title(segment: str) -> str | None:
    if ending := _NORMAL_END.search(segment):
        segment = segment[:ending.start()]
    tags = set(re.findall(r"(?m)^[ \t]*([a-f0-9]{64})[ \t\r]*$", segment))
    return tags.pop() if len(tags) == 1 else None


def _internal_parent(
    previous: str, segment: str, selected: int, tag: str | None,
) -> dict[str, Any]:
    """Use only after endpoint_record verified the generated frequency and parent geometry."""
    from .irc import before_internal_link, checkpoint_links

    previous = before_internal_link(previous)

    inherited = _candidate_title(previous)
    if inherited and tag and inherited != tag:
        raise ValueError("gaussian_internal_frequency_candidate_mismatch")
    checkpoint = checkpoint_links(previous).get("checkpoint")
    links = checkpoint_links(segment)
    source = links.get("restart_file") or links.get("checkpoint")
    if checkpoint and source and posixpath.normpath(checkpoint) != posixpath.normpath(source):
        raise ValueError("checkpoint_geometry_source_mismatch")
    return {
        "segment": {"segment_index": selected - 1, "segment_sha256": hashlib.sha256(previous.encode()).hexdigest()},
        "checkpoint_name_matched": bool(checkpoint and source),
        "candidate_id": inherited,
        **_thermal_spin(previous),
    }


def _accepted_energy(parsed: dict[str, Any], level: str) -> float:
    if parsed.get("foreign_engine_output"):
        raise ValueError("gaussian_log_contains_orca_output")
    if not parsed["normal_termination"] or parsed["error_termination"]:
        raise ValueError("complete_gaussian_output_required")
    if parsed["printed_electronic"]["correlated_after_termination"]:
        raise ValueError("gaussian_correlated_energy_after_termination")
    if parsed.get("results_after_termination"):
        raise ValueError("ambiguous_restart_after_termination")
    family = parsed["family_evidence"]
    if family.get("scan_pending") or (
        family.get("scan_summary") and any(not table["complete"] for table in family["scan_segments"])
    ):
        raise ValueError("incomplete_scan_summary")
    if any(
        point["converged"] is not True
        for table in family.get("scan_segments", [])
        if table["format"] == "optimized"
        for point in table["points"]
    ):
        raise ValueError("gaussian_relaxed_scan_requires_point_qualification")
    if family.get("counterpoise_detected"):
        energies = {"CP": family.get("counterpoise_corrected_energy_hartree")} if family.get("bsse_energy_hartree") is not None else {}
    elif "oniom_gridpoints" in family:
        energies = {"ONIOM": family.get("oniom_extrapolated_energy_hartree")} if family.get("oniom_layers_complete") else {}
    else:
        electronic = parsed["printed_electronic"]
        energies = {**electronic["correlated_total_hartree"], "SCF": parsed["last_scf_energy_hartree"]}
        energies.update({method: data["energy_0k_hartree"]
                         for method, data in electronic["composite_totals"].items()})
        energies["MP4"] = energies.get("MP4(SDTQ)")
    route = parsed.get("route_metadata") or {}
    if level in {*COMPOSITE_METHODS, "MP2", "MP3", "MP4", "MP4(DQ)", "MP4(SDQ)", "MP4(SDTQ)", "CCSD", "CCSD(T)"}:
        methods = {re.sub(r"^(?:RO|R|U)(?=MP)", "", method)
                   for method in route_methods(route.get("route_line") or "")["methods"]}
        if level == "MP4":
            methods = {"MP4" if method == "MP4(SDTQ)" else method for method in methods}
        elif level == "MP4(SDTQ)":
            methods = {level if method == "MP4" else method for method in methods}
        if (route.get("route_line") or level not in {"MP2", "CCSD", "CCSD(T)"}) and methods != {level}:
            raise ValueError("gaussian_method_not_confirmed")
    energy: float | None = energies.get(level)
    if energy is None:
        raise ValueError("requested_gaussian_total_unavailable")
    return energy


def _energy_selection(parsed: dict[str, Any], level: str) -> dict[str, str]:
    electronic = parsed["printed_electronic"]
    if level in COMPOSITE_METHODS:
        return dict(kind="composite_0k_with_zpve", unit="hartree",
                    label=electronic["composite_totals"][level]["label"])
    if level in {"SCF", "CP", "ONIOM"}:
        kind, label = {
            "SCF": ("scf_reference", "SCF Done"),
            "CP": ("counterpoise_corrected", "Counterpoise corrected energy"),
            "ONIOM": ("oniom_extrapolated", "ONIOM: extrapolated energy"),
        }[level]
        return dict(kind=kind, unit="hartree", label=label)
    label = electronic["correlated_total_labels"]["MP4(SDTQ)" if level == "MP4" else level]
    return dict(kind="correlated_electronic", unit="hartree", label=label)


def _summary(
    parsed: dict[str, Any], energy: float, level: str, tag: str | None, segment: str,
    source: dict[str, Any], include_evidence: bool, observations: LogObservations | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = dict(
        echoed_candidate_id=tag, energy_hartree=energy, segment=source["segment_index"],
        printed_electronic=parsed["printed_electronic"],
        energy_selection=_energy_selection(parsed, level),
        scf_energy_count=parsed["scf_energy_count"],
        optimization_converged=parsed["optimization_completed"],
        imaginary_count=(
            parsed["imaginary_frequency_count"]
            if parsed["frequency_count"] and not parsed["invalid_frequency_count"]
            else None
        ),
    )
    if route := (parsed.get("route_metadata") or {}).get("route_line"):
        result["route"] = route
    if include_evidence:
        from chem_compute_core.molecular_spectra import printed_summary

        from .irc import endpoint_record

        evidence = printed_summary(segment, source, "gaussian", {}, endpoint_record, observations=observations)
        result["imaginary_count"] = evidence["vibrations"].get("imaginary_count")
        evidence["thermochemistry"] = _summary_thermochemistry(parsed)
        if evidence["thermochemistry"]["status"] == "available" and evidence["vibrations"]["status"] != "available":
            evidence["thermochemistry"]["qualification_blockers"] = ["vibrations_unavailable"]
        family = parsed["family_evidence"]
        if family["scan_summary"]:
            tables = family["scan_segments"]
            evidence["scan"] = dict(status="available", table_count=len(tables),
                                    point_count=family["scan_energy_count"], tables=tables)
        result["evidence"] = evidence
    return result


class _SummaryStream:
    def __init__(self, level: str, include_evidence: bool) -> None:
        from chem_compute_core.molecular_log_evidence import LogObservations

        from .toolkit import GaussianLogScanner

        self.level = level
        self.scanner = GaussianLogScanner()
        self.tags: set[str] = set()
        self.ended = False
        self.observations = LogObservations("gaussian") if include_evidence else None

    def consume(self, block: bytes) -> None:
        text = block.decode("utf-8", errors="replace")
        self.scanner.consume_scoped(text)
        if not self.ended and len(self.tags) < 2:
            ending = _NORMAL_END.search(text)
            self.ended = ending is not None
            title_window = text[:ending.start()] if ending else text
            for match in re.finditer(r"(?m)^[ \t]*([a-f0-9]{64})[ \t\r]*$", title_window):
                self.tags.add(match[1])
                if len(self.tags) == 2:
                    break
        if self.observations is not None:
            self.observations.consume_block(text)

    def result(self) -> dict[str, Any]:
        parsed = self.scanner.result()
        return _summary(parsed, _accepted_energy(parsed, self.level), self.level,
                        next(iter(self.tags)) if len(self.tags) == 1 else None, "",
                        parsed["log_scope"], self.observations is not None, self.observations)


def segment_boundaries(text: str) -> tuple[list[tuple[int, int]], int]:
    """Character offsets and preceding line counts in one decoded snapshot."""
    boundary = GaussianLogBoundary()
    starts = [(0, 0)]
    for line in _LOG_LINE.finditer(text):
        if boundary.consume_line(line[0]):
            starts.append((line.start(), boundary.line_number - 1))
    return starts, boundary.line_number


def selected_segment(
    text: str, segment_index: int | None, *, include_previous: bool, trim_next_entry: bool = False,
    _bounds: tuple[list[tuple[int, int]], int] | None = None,
) -> tuple[str, str | None, dict[str, int | str]]:
    """Select a single printed job, retaining its predecessor for internal frequencies."""
    previous = None
    starts, line_count = _bounds or segment_boundaries(text)
    selected = len(starts) - 1 if segment_index is None else segment_index
    if type(selected) is not int or not 0 <= selected < len(starts):
        raise ValueError("gaussian_segment_index_out_of_range")
    start, first_line = starts[selected]
    stop, end_line = starts[selected + 1] if selected + 1 < len(starts) else (len(text), line_count)
    segment = text[start:stop]
    if trim_next_entry and re.match(r"[ \t]*Link1:\s+Proceeding to internal job step", text[stop:stop + 160], re.I):
        from .irc import before_internal_link

        segment = before_internal_link(segment)
        end_line = first_line + len(segment.splitlines())
    if selected and include_previous and segment.lstrip().startswith("Link1:"):
        previous = text[starts[selected - 1][0]:start]
    source: dict[str, int | str] = {
        "policy": "current_segment_only", "segment_index": selected,
        "segment_count": len(starts), "start_line": first_line + 1, "end_line": end_line,
    }
    return segment, previous, source


def _relaxed_scan(segment: str, source: dict[str, Any]) -> dict[str, Any]:
    """Pair each optimized summary column with the geometry evaluated at its own final SCF."""
    from bisect import bisect_left

    from cclib.parser.utils import convertor

    from .electronic_state import read_state
    from .family_evidence import NUMBER
    from .irc import printed_orientations
    from .log_metadata import finite_number

    completions = list(re.finditer(r"(?im)^[ \t]*Optimization completed\b", segment))
    ends = [m.start() for m in completions]
    digest = hashlib.sha256(segment.encode()).hexdigest()
    partial = not _NORMAL_END.search(segment) and not re.search(
        r"(?i)summary of (?:optimized potential surface|the potential surface) scan", segment)
    if partial and ends:
        # Ignore any unfinished cycle, including a truncated orientation.
        # A contradictory inventory or damaged summary is not a prefix.
        progress = parse_gaussian_text(segment)["family_evidence"].get("scan_progress")
        if (not progress or not progress["sequence_consistent"] or progress["completed_prefix"] != len(ends)
                or progress["current_point"] not in (len(ends), len(ends) + 1)):
            raise ValueError("gaussian_scan_prefix_unverified")
        segment = segment[:completions[-1].end()]
        source.update(completed_prefix=len(ends), expected_points=progress["expected_points"])
    state = read_state(segment, None, include_scan=True)
    if state["blockers"]:
        raise ValueError(state["blockers"][0])
    table = state.get("scan_table")
    if partial and state.get("scan_prefix"):
        points = [dict(point=i, converged=True) for i in range(1, len(ends)+1)]
    elif not partial and table and table["format"] == "optimized":
        points = table["points"]
    else:
        raise ValueError("one_optimized_gaussian_scan_required")
    if len(ends) != len(points):
        raise ValueError("gaussian_scan_completion_count_mismatch")
    record, headers = printed_orientations(segment, "scan")
    starts = [h.start() for h in headers]
    energies = list(re.finditer(r"(?m)^[ \t]*SCF Done:([^\r\n]*)", segment))
    offsets = [m.start() for m in energies]
    # A D1 summary label alone is not an atom mapping. Bind only an
    # explicitly scanned Gaussian parameter, retaining its one-based IDs.
    torsions: dict[str, list[int]] = {}
    if not partial:
        for row in re.finditer(
            rf"(?im)^[ \t]*![ \t]*(D[0-9]+)[ \t]+D\(([0-9, \t]+)\)[ \t]+{NUMBER}[ \t]+Scan[ \t]*!",
            segment,
        ):
            name = row[1].upper()
            fields = row[2].split(",")
            if any(not x.strip().isdigit() for x in fields):
                raise ValueError("gaussian_scan_dihedral_mapping_invalid")
            atoms = [int(x) for x in fields]
            if (len(atoms) != 4 or len(set(atoms)) != 4 or min(atoms) < 1
                    or max(atoms) > len(state["evaluated_frame"][0])
                    or (name in torsions and torsions[name] != atoms)):
                raise ValueError("gaussian_scan_dihedral_mapping_invalid")
            torsions[name] = atoms
        if len(torsions) == 1:
            name, atoms = next(iter(torsions.items()))
            scanned = re.findall(r"(?im)^[ \t]*![ \t]*([a-z]+[0-9]+)[ \t]+[^!\r\n]*?\bScan[ \t]*!", segment)
            if {label.upper() for label in scanned} == {name} and all(name in p["coordinates"] for p in points):
                source["scan_coordinate_atoms"] = [i - 1 for i in atoms]
    frames = []
    previous = -1
    for point, end in zip(points, ends, strict=True):
        last = bisect_left(offsets, end) - 1
        if last < 0 or offsets[last] <= previous:
            raise ValueError("gaussian_scan_point_scf_missing")
        match = re.match(rf"\s*E\([^)]+\)\s*=\s*({NUMBER})(?=\s|$)", energies[last][1])
        if partial and match:
            point["energy_hartree"] = finite_number(match[1])
        # Gaussian's optimized scan summary normally prints five decimal places.
        if not match or abs(finite_number(match[1]) - point["energy_hartree"]) > 5.0001e-6:
            raise ValueError("gaussian_scan_point_energy_mismatch")
        index = bisect_left(starts, offsets[last]) - 1
        if index < 0 or starts[index] <= max(previous, offsets[last - 1] if last else -1):
            raise ValueError("gaussian_scan_point_geometry_missing")
        numbers, xyz = record["frames"][index]
        if numbers != state["evaluated_frame"][0]:
            raise ValueError("gaussian_scan_atom_order_mismatch")
        point["constraints"] = [
            dict(kind="dihedral", label=name, printed_atom_indices=atoms, atom_indices=[i - 1 for i in atoms],
                 value=point["coordinates"][name], unit="degree")
            for name, atoms in torsions.items() if name in point["coordinates"]
        ]
        frames.append(xyz)
        previous = end
    minimum = min(p["energy_hartree"] for p in points)
    data = dict(atomnos=state["evaluated_frame"][0], atomcoords=frames,
                charge=state["state"][0], mult=state["state"][1],
                relaxed_scan_points=points,
                scanenergies=[convertor(p["energy_hartree"], "hartree", "eV") for p in points],
                lowest_sampled_points=[p["point"] for p in points if p["energy_hartree"] == minimum])
    source.update(relaxed_scan=True, segment_sha256=digest,
                  normal_termination=not partial, route=state["route"], offset_hartree=None if partial else table["offset_hartree"],
                  energy_label="completed_prefix_final_scf_only" if partial else "optimized_scan_summary_checked_against_scf",
                  geometry="evaluated_step_final_not_unconstrained_stationary",
                  custom_isotopes=bool(re.search(r"(?i)\bReadIsotopes\b|\bIso\s*=|\bIsotope\s*=", segment)))
    return dict(data=data, source=source, parser_version=VERSION)


def read_scientific(
    path: str, raw: bytes, *, segment_index: int | None = None,
    irc_role: str | None = None, irc_prepare: dict[str, Any] | None = None,
    fragment_energy: bool = False, summary_level: str | None = None,
    progress_state: dict[str, Any] | None = None, spectral: bool = False,
    summary_evidence: bool = False, scoped_segment: bool = False, relaxed_scan: bool = False,
    review_blocks: Iterable[bytes] | None = None, review_stream: bool = False,
) -> dict[str, Any] | _SummaryStream | tuple[str, dict[str, Any], dict[str, Any]]:
    if progress_state is not None:
        from .log_progress import advance

        return advance(progress_state, raw)
    if review_stream or review_blocks is not None:
        if summary_level is None:
            raise ValueError("summary_level_required")
        summary = _SummaryStream(summary_level, summary_evidence)
        if review_stream or review_blocks is None:
            return summary
        for block in review_blocks:
            summary.consume(block)
        return summary.result()
    text = raw.decode("utf-8", errors="replace")
    if irc_role == "path_inventory":
        from .family_evidence import IRC_POINT, IRC_STEP
        from .irc import _route_text

        bounds = segment_boundaries(text)
        candidates = []
        for index in range(len(bounds[0])):
            block, _, scope = selected_segment(text, index, include_previous=False, _bounds=bounds)
            if IRC_POINT.search(block) or IRC_STEP.search(block):
                candidates.append({**scope, "route": _route_text(block)[:512]})
                if len(candidates) == 100:
                    break
        return {"segment_count": len(bounds[0]), "path_candidates": candidates}
    previous = None
    parser: type[Gaussian] | type[FChk]
    if Path(path).suffix.lower() in {".fchk", ".fch"}:
        if segment_index is not None and (type(segment_index) is not int or segment_index != 0):
            raise ValueError("gaussian_segment_index_out_of_range")
        parser, segment, source = FChk, text, {"segment_index": 0, "format": "fchk"}
    elif scoped_segment:
        parser, segment, selected = Gaussian, text, 0
        parsed = parse_gaussian_text(segment)
        source = parsed["log_scope"]
        if source["segment_count"] != 1:
            raise ValueError("multiple_jobs_in_review_window")
    else:
        segment, previous, scope = selected_segment(
            text, segment_index, include_previous=bool(irc_role) or not (
                summary_level or relaxed_scan or spectral or fragment_energy
            ), trim_next_entry=True,
        )
        selected = int(scope["segment_index"])
        source = {**scope}
        if irc_role:
            source["segment_sha256"] = hashlib.sha256(segment.encode()).hexdigest()
        parser = Gaussian
    if parser is Gaussian and contains_orca_output(segment):
        raise ValueError("gaussian_log_contains_orca_output")
    if relaxed_scan:
        if parser is not Gaussian:
            raise ValueError("complete_gaussian_log_required")
        return _relaxed_scan(segment, source)
    if spectral:
        lower = segment.lower()
        ending = _NORMAL_END.search(segment)
        if parser is not Gaussian or ending is None or "error termination" in lower:
            raise ValueError("complete_gaussian_log_required")
        if _POST_END_RESULT.search(segment, ending.end()) or _NORMAL_END.search(segment, ending.end()):
            raise ValueError("gaussian_spectral_data_after_termination")
        return segment, source, {}
    sp_seed = (irc_prepare is not None and irc_prepare.get("phase") == "stationary_sp"
               and irc_role in ("stationary", "frequency"))
    irc_seed = irc_prepare is not None and irc_role == "frequency" and not sp_seed
    if irc_role == "retry_origin" and parser is Gaussian and not scoped_segment:
        from .irc import retry_origin

        return {**retry_origin(segment), "segment": source, "echoed_candidate_id": _candidate_title(segment),
                **_spin_values(parse_spin_diagnostics(segment))}
    if ((irc_role in ("forward", "reverse", "transition_state") or irc_seed)
        and summary_level is None and parser is Gaussian and not scoped_segment):
        from .irc import endpoint_record

        record = {**endpoint_record(segment, irc_role, previous=previous),
                  "segment": {"history": [], "history_truncated": False, **source},
                  "echoed_candidate_id": _candidate_title(segment),
                  **_spin_values(parse_spin_diagnostics(segment))}
        if irc_prepare is not None and irc_role is not None:
            from .irc import render_continuation

            record["custom_isotopes"] = bool(re.search(
                r"(?i)\bReadIsotopes\b|\bIso\s*=|\bIsotope\s*=", segment,
            ))
            record["inputs"] = render_continuation(
                record, "transition_state" if irc_seed else irc_role, irc_prepare,
            )
        return record
    if parser is Gaussian and not scoped_segment:
        parsed = parse_gaussian_text(segment)
        source = {**parsed["log_scope"], **source}
    if summary_level is not None:
        if parser is not Gaussian:
            raise ValueError("complete_gaussian_output_required")
        energy = _accepted_energy(parsed, summary_level)
        if irc_role == "single_point":
            if summary_level in COMPOSITE_METHODS:
                raise ValueError("gaussian_composite_0k_already_includes_zero_point_energy")
            from .irc import endpoint_record

            route_echoes = list(re.finditer(r"(?m)^[ \t]*#", segment))
            stage = segment[route_echoes[-1].start():] if len(route_echoes) > 1 else segment
            return {
                **endpoint_record(stage, irc_role, family_evidence=parsed["family_evidence"]),
                "route": (parsed.get("route_metadata") or {}).get("route_line") or "",
                "segment": source,
                "energy_hartree": energy,
                "energy_selection": {**_energy_selection(parsed, summary_level),
                                     "level": summary_level, "segment_index": selected},
                "custom_isotopes": bool(re.search(r"(?i)\bReadIsotopes\b|\bIso\s*=|\bIsotope\s*=", segment)),
                "echoed_candidate_id": _candidate_title(segment),
                **_thermal_spin(stage),
            }
        return _summary(parsed, energy, summary_level, _candidate_title(segment), segment, source, summary_evidence)
    if fragment_energy:
        if parser is not Gaussian or not parsed["normal_termination"] or parsed["error_termination"]:
            raise ValueError("gaussian_normal_counterpoise_output_required")
        if parsed.get("results_after_termination"):
            raise ValueError("ambiguous_restart_after_termination")
        family = parsed["family_evidence"]
        keys = ("counterpoise_corrected_energy_hartree", "bsse_energy_hartree", "fragment_sum_hartree")
        if "oniom_gridpoints" in family or any(family.get(k) is None for k in keys[:2]):
            raise ValueError("gaussian_counterpoise_summary_required")
        fragment = {"segment_index": selected, **{k: family[k] for k in keys if k in family}}
        if route := (parsed.get("route_metadata") or {}).get("route_line"):
            counts = re.findall(r"(?i)\bCounterpoise[ \t]*=[ \t]*(\d+)\b", route)
            if len(counts) != 1:
                raise ValueError("gaussian_counterpoise_route_required")
            fragment.update(route=route, fragment_count=int(counts[0]))
        return fragment
    if irc_role:
        from .irc import endpoint_record

        if parser is not Gaussian:
            raise ValueError(irc_role + "_gaussian_termination_invalid")
        record = endpoint_record(
            segment, irc_role, family_evidence=parsed["family_evidence"], previous=previous,
            thermal_metadata=parsed,
        )
        if irc_role == "optimization":
            from .geometry_convergence import check_final_optimization_step

            check_final_optimization_step(segment)
        if irc_role == "optimization" or sp_seed:
            record["custom_isotopes"] = bool(re.search(
                r"(?i)\bReadIsotopes\b|\bIso\s*=|\bIsotope\s*=", segment,
            ))
        if (irc_role == "optimization" or sp_seed) and irc_prepare is not None:
            from .irc import render_continuation

            _accepted_energy(parsed, "SCF")
            record.update(_thermal_spin(segment))
            record["inputs"] = render_continuation(record, "stationary_sp" if sp_seed else irc_role, irc_prepare)
        tag = _candidate_title(segment)
        if irc_role == "stationary" and record.get("internal_frequency") and previous:
            parent = _internal_parent(previous, segment, selected, tag)
            record["internal_optimization"] = parent
            tag = tag or parent["candidate_id"]
        return {**record, "segment": source,
                "echoed_candidate_id": tag,
                **(_thermal_spin(segment) if irc_role in {"stationary", "optimization", "frequency"}
                   else _spin_values(parsed.get("spin_diagnostics") or {}))}
    if parser is Gaussian and parsed.get("results_after_termination"):
        raise ValueError("ambiguous_restart_after_termination")
    if parser is Gaussian and "MaxMem=" in segment:
        segment = CCLIB_MAXMEM.sub(r"\1 ", segment)
    if parser is FChk:
        from .checkpoint import checkpoint_geometry, checkpoint_occupations

        geometry = checkpoint_geometry(Path(path), text=segment)
        if not geometry["coordinate_count_matches_atoms"]:
            raise ValueError("fchk_geometry_missing_or_incomplete")
        if geometry["orbital_error"]:
            raise ValueError(geometry["orbital_error"])
    logfile = parser(io.StringIO(segment), loglevel=logging.CRITICAL)
    try:
        data = logfile.parse()
    except (AssertionError, AttributeError) as exc:
        # cclib starts optdone at an Opt completion/stop, but needs the earlier
        # Step number and (for completion) convergence table to index that step.
        # Never invent a step or return the half-populated parser arrays.
        if parser is Gaussian and hasattr(logfile, "optdone"):
            if isinstance(exc, AttributeError) and exc.name == "geovalues":
                raise ValueError("gaussian_optimization_convergence_table_missing") from exc
            if (isinstance(exc, AssertionError) or exc.name == "optstatus") and not getattr(logfile, "optstatus", None):
                raise ValueError("gaussian_optimization_step_number_missing") from exc
        raise
    if data is None:
        raise ValueError("gaussian_scientific_data_unavailable")
    values = scientific_json(data.getattributes(tolists=True))
    if parser is FChk:
        if len(values.get("atomnos", [])) != geometry["atom_count"]:
            raise ValueError("fchk_atom_geometry_mismatch")
        checkpoint_occupations(values, geometry)
    if parser is Gaussian:
        if values.get("vibfreqs") and source["segment_count"] > 1:
            from .geometry_convergence import check_final_optimization_step
            from .irc import before_internal_link, endpoint_record

            # Never infer an Opt parent from adjacency alone. A failed link
            # leaves the selected segment's own frequencies and IR readable.
            source["segment_sha256"] = hashlib.sha256(segment.encode()).hexdigest()
            try:
                if not previous:
                    raise ValueError("gaussian_generated_frequency_link_missing")
                endpoint_record(segment, "vibration_link", previous=previous, family_evidence=parsed["family_evidence"])
                check_final_optimization_step(before_internal_link(previous))
                parent = _internal_parent(previous, segment, selected, _candidate_title(segment))
            except ValueError as exc:
                reason = str(exc) if re.fullmatch(r"[a-z0-9_]+", str(exc)) else "invalid_optimization_link"
                source["optimization_link"] = {"status": "unverified", "reason": reason}
            else:
                source["optimization_link"] = {
                    "status": "matched", "basis": "internal_opt_freq_route_state_and_geometry",
                    **parent["segment"],
                }
        if issue := _mode_displacement_issue(segment, values):
            values["mode_displacement_issue"] = issue
            values.pop("vibdisps", None)
        elif values.get("vibdisps") and values.get("atomnos"):
            # cclib atommasses may reflect AtmWgt from before Freq=ReadIsotopes.
            # Only a single mode section with its own explicit mass table is bound.
            from .irc import _printed_masses

            sections = re.split(r"(?im)^[ \t]*Harmonic frequencies\b", segment)
            if len(sections) == 2 and re.search(r"(?im)^[ \t]*Atom\s+\d+\s+has atomic number\b", sections[1]):
                masses = _printed_masses(sections[1], values["atomnos"])
                if masses and min(masses) > 0:
                    values["vibration_masses_u"] = masses
        values["printed_electronic"] = parsed["printed_electronic"]
        thermal = _summary_thermochemistry(parsed)
        if thermal["status"] != "unavailable":
            values["printed_thermochemistry"] = thermal
        family = parsed["family_evidence"]
        if family.get("counterpoise_detected") or "oniom_gridpoints" in family:
            values["energy_scope"] = "fragment_or_layer"
    return {"data": values, "source": source, "parser_version": VERSION}
