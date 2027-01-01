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
from collections.abc import Callable, Iterator
from decimal import Decimal
from itertools import pairwise
from pathlib import Path
from typing import Any, Protocol, TypedDict, TypeGuard

from chem_compute_core.molecular_spectroscopy import build_infrared_spectrum

from chem_compute_orca.electronic_methods import NORMAL_END, RESULT_LINE, RUN_ERROR
from chem_compute_orca.inputs import NUMBER, printed_number, state_value


def printed_state_values(segment: str, label: str, minimum: int | None = None) -> set[int | None]:
    """Preserve bad repeats of ORCA summary rows, including truncated values."""
    rows = re.finditer(rf"(?im)^[ \t]*{label}\b[^\r\n]*?(?:\.{{2,}}|:)[ \t]*([^\r\n]*)", segment)
    return {state_value(m[1], minimum=minimum) for m in rows}


def _printed_state(segment: str) -> dict[str, int | None]:
    result = {}
    for key, label, minimum in (("charge", "Total Charge", None), ("multiplicity", "Multiplicity", 1)):
        values = printed_state_values(segment, label, minimum)
        if values:
            result[key] = values.pop() if len(values) == 1 else None
    return result


def _state_conflicts(parsed: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    # Stored records and native calls can bypass the text parser. Never let
    # Python's False == 0 or True == 1 certify a requested state.
    printed = parsed.get("printed_state", {})
    if not isinstance(printed, dict):
        return ["orca_invalid_printed_state"]
    issues = []
    for key, minimum in (("charge", None), ("multiplicity", 1)):
        requested = state_value(expected.get(key), minimum=minimum)
        observed = state_value(printed.get(key), minimum=minimum)
        if key in expected and requested is None:
            issues.append("orca_invalid_expected_" + key)
        if key not in printed:
            continue
        if observed is None:
            issues.append("orca_printed_" + key + "_invalid_or_mixed")
        elif key in expected and observed != requested:
            issues.append("orca_printed_" + key + "_input_mismatch")
    for record in (expected, printed):
        if "spin_multiplicity" in record:
            alias = state_value(record["spin_multiplicity"], minimum=1)
            if alias is None or alias != state_value(record.get("multiplicity"), minimum=1):
                issues.append("orca_conflicting_spin_multiplicity")
                break
    return issues


PARSER_CONTRACT = "orca.native-output.v23"

_GAUSSIAN_MARKERS = re.compile(
    r"(?m)^[ \t]*(?:Normal termination of Gaussian\b|SCF Done:[ \t]+E\([^)\r\n]+\)[ \t]*=)"
)


def contains_gaussian_output(segment: str) -> bool:
    return ("termination of Gaussian" in segment or "SCF Done:" in segment) and bool(_GAUSSIAN_MARKERS.search(segment))


# A damaged header still starts another step. Never append its energy and
# convergence markers to the last recognizable step.
SCAN_STEP = re.compile(
    r"^[ \t*=-]*RELAXED SURFACE SCAN[ \t]+(?:STEP|POINT)\b[ \t]*[:#]?[ \t]*(?:(\d{1,9})\b(?!\.\d))?", re.I
)
IRC_POINT = re.compile(r"^[ \t*=\-]*IRC[ \t]+(?:STEP|POINT)[ \t]*[:#]?[ \t]*(\d+)\b", re.I | re.M)
IRC_CONVERGED = re.compile(r"(?im)^[ \t*-]*(?:THE )?IRC (?:HAS )?CONVERGED\b")
ROTATIONAL_ENTROPY = re.compile(
    rf"(?im)^[ \t]*Rotational entropy[ \t]+\.+[ \t]*({NUMBER})[ \t]+Eh\b"
)
THERMAL_FIELDS = {
    "temperature_kelvin": ("Temperature", "K"),
    "pressure_atm": ("Pressure", "atm"),
    "sum_electronic_thermal_enthalpy_hartree": ("Total Enthalpy", "Eh"),
    "sum_electronic_thermal_gibbs_hartree": ("Final Gibbs free energy", "Eh"),
}
_THERMAL_LABEL = re.compile(
    rf"(?im)^[ \t]*({'|'.join(label for label, _ in THERMAL_FIELDS.values())}|Final Gibbs free enthalpy|"
    r"Electronic energy|G-E\(el\))"
    r"[ \t]*\.+[ \t]*([^\r\n]*)"
)
_THERMAL_VALUE = re.compile(rf"({NUMBER})[ \t]+(\S+)[ \t]*")
_GIBBS_CORRECTION = re.compile(rf"({NUMBER})[ \t]+(Eh)(?:[ \t]+{NUMBER}[ \t]+kcal/mol)?[ \t]*", re.I)
_THERMAL_HEADING = re.compile(r"(?im)^[ \t]*THERMOCHEMISTRY[ \t]+AT\b([^\r\n]*)")
_HEADING_TEMPERATURE = re.compile(rf"[ \t]+({NUMBER})[ \t]*K\b", re.I)


def printed_symmetry_number(block: str) -> int | None:
    """Read the Point Group row in a thermal block, never the trial sn=1..12 table."""
    numbers = {
        row.strip()
        for row in re.findall(r"(?im)^[ \t]*Point Group:[^\r\n]*Symmetry Number:([^\r\n]*)", block)
    }
    if not numbers:
        return None
    number = numbers.pop()
    if numbers or not re.fullmatch(r"[1-9]\d{0,8}", number):
        raise ValueError("orca_invalid_rotational_symmetry_number")
    return int(number)


def thermal_records(segment: str) -> Iterator[tuple[str, float | None, str | None]]:
    """Count broken printed rows too, so an older valid field cannot mask them."""
    heading = _THERMAL_HEADING.search(segment)
    if heading:
        # A malformed title must not look like a missing optional header.
        temperature = _HEADING_TEMPERATURE.match(heading[1])
        if not temperature or not 0 < printed_number(temperature[1]) < math.inf:
            raise ValueError("orca_invalid_thermal_record")
        header = Decimal(re.sub("[Dd]", "E", temperature[1]))
    for label, raw in _THERMAL_LABEL.findall(segment):
        # cclib's ORCA reader recognises both names for G across versions.
        key = label.casefold().replace("free enthalpy", "free energy")
        pattern = _GIBBS_CORRECTION if key == "g-e(el)" else _THERMAL_VALUE
        match = pattern.fullmatch(raw)
        if match and math.isfinite(number := printed_number(match[1])):
            if key == "electronic energy" and match[2].casefold() != "eh":
                raise ValueError("orca_invalid_thermal_record")
            if key in {"temperature", "pressure"} and number <= 0:
                raise ValueError("orca_invalid_thermal_record")
            if key == "temperature" and heading:
                # Allow rounding to the less precise of the two printed fields.
                field = Decimal(re.sub("[Dd]", "E", match[1]))
                header_exp = header.as_tuple().exponent
                field_exp = field.as_tuple().exponent
                if not isinstance(header_exp, int) or not isinstance(field_exp, int):
                    raise ValueError("orca_invalid_thermal_record")
                precision = max(header_exp, field_exp)
                if abs(header - field) > Decimal("0.5").scaleb(precision):
                    raise ValueError("orca_thermal_temperature_mismatch")
            yield key, number, match[2].casefold()
        elif key == "total enthalpy":
            # Preserve a separately verified G when only H is corrupt.
            yield key, None, None
        else:
            raise ValueError("orca_invalid_thermal_record")


def labelled_thermal_blocks(text: str) -> tuple[str, list[str], list[float]]:
    """Inventory printed temperatures inside one vibrational analysis, not across restarts."""
    headers = list(re.finditer(r"(?m)^[ \t]*VIBRATIONAL FREQUENCIES[ \t\r]*$", text))
    if len(headers) != 1 or re.search(
        r"(?im)^[ \t*]*(?:INPUT FILE|SCF CONVERGED AFTER|THE OPTIMIZATION HAS CONVERGED|"
        r"CARTESIAN COORDINATES)\b", text[headers[0].end():],
    ):
        raise ValueError("orca_single_thermal_frequency_stage_required")
    headings = list(_THERMAL_HEADING.finditer(text))
    if not headings or headings[0].start() < headers[0].end():
        raise ValueError("orca_labelled_thermal_blocks_required")
    # Keep segment-wide declarations (e.g. QRRHO) when selecting the table.
    prelude = text[:headings[0].start()]
    if next(thermal_records(prelude), None) is not None:
        raise ValueError("orca_labelled_thermal_blocks_required")
    if next(final_energy_records(text[headings[0].start():headings[-1].start()]), None) is not None:
        raise ValueError("orca_single_thermal_frequency_stage_required")
    blocks = [
        text[h.start():headings[i + 1].start() if i + 1 < len(headings) else len(text)]
        for i, h in enumerate(headings)
    ]
    temperatures = []
    for block in blocks:
        fields = [(v, u) for key, v, u in thermal_records(block) if key == "temperature"]
        if len(fields) != 1 or fields[0][0] is None or fields[0][1] != "k":
            raise ValueError("orca_labelled_thermal_blocks_required")
        temperatures.append(fields[0][0])
    if any(b - a <= .001 for a, b in pairwise(sorted(temperatures))):
        raise ValueError("orca_unique_matching_thermal_temperature_required")
    return prelude, blocks, temperatures


def thermal_at_temperature(text: str, target: float) -> tuple[str, dict[str, Any]]:
    """Select one labelled ORCA %freq Temp block, not a fallback or interpolation."""
    prelude, blocks, temperatures = labelled_thermal_blocks(text)
    matches = [i for i, value in enumerate(temperatures) if abs(value - target) <= .001]
    if len(matches) != 1:
        raise ValueError("orca_unique_matching_thermal_temperature_required")
    index, = matches
    return prelude + blocks[index], {"index": index, "count": len(blocks), "temperatures_k": temperatures}


def thermal_reference_issue(
    printed: dict[str, list[tuple[float | None, str | None]]], energy: float,
) -> str | None:
    """Compare the thermal block to the final electronic energy in the same job."""
    references = printed.get("electronic energy", [])
    if references and (len(set(references)) != 1 or any(
        value is None or abs(value - energy) > 2e-6 for value, _ in references
    )):
        return "orca_thermal_electronic_reference_mismatch"
    totals = printed.get("final gibbs free energy", [])
    corrections = printed.get("g-e(el)", [])
    if len(totals) == len(corrections) == 1:
        total, correction = totals[0][0], corrections[0][0]
        if total is not None and correction is not None and abs(total - correction - energy) > 2e-6:
            return "printed_gibbs_correction_mismatch"
    return None


SCAN_COORDINATE = re.compile(
    rf"^[ \t*]*(Bond|Angle|Dihedral)\s*\(\s*([0-9, \t]+)\)\s*:\s*({NUMBER})[ \t*]*$",
    re.I,
)
_SCAN_COORDINATE_LABEL = re.compile(r"^[ \t*]*(?:Bond|Angle|Dihedral)\s*\(", re.I)
# ORCA 6.1 may terminate normally at MaxIter. Do not match the intermediate
# "has not yet converged" line from ordinary optimization cycles.
OPTIMIZATION_CONVERGED = "THE OPTIMIZATION HAS CONVERGED"
OPTIMIZATION_FAILURE = re.compile(
    r"(?m:^[ \t*=-]*(?:WARNING[ \t:!]+)?(?:THE )?(?:"
    r"OPTIMIZATION (?:DID NOT CONVERGE|HAS NOT CONVERGED)|"
    r"MAXIMUM NUMBER OF OPTIMIZATION CYCLES REACHED)\b)",
    re.I,
)
SCAN_FAILURE = re.compile(OPTIMIZATION_FAILURE.pattern + "|" + RUN_ERROR.pattern, re.I)
FINAL_ENERGY = re.compile(rf"FINAL SINGLE POINT ENERGY[ \t]+({NUMBER})")
_FINAL_RECORD = re.compile(r"(?m)^[ \t]*(FINAL SINGLE POINT ENERGY\b[^\r\n]*)")
_JOB_VERSION = re.compile(r"Program Version\s+\S+")
_JOB_NUMBER = re.compile(r"\*?\s*JOB NUMBER\s+(?:[2-9]|[1-9]\d+)\b")
_JOB_INPUT_ROUTE = re.compile(r"(?:\|\s*\d+>\s*)?!")
_LINE_END = r"\r\n|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]"
_LINE_CONTENT = r"[^\n\r\v\f\x1c-\x1e\x85\u2028\u2029]"
_OUTPUT_LINE = re.compile(rf"{_LINE_CONTENT}*(?:{_LINE_END})|{_LINE_CONTENT}+\Z")


def negative_rotational_entropy(text: str) -> bool:
    return any(printed_number(m[1]) < 0 for m in ROTATIONAL_ENTROPY.finditer(text))


def final_energy_selection() -> dict[str, str]:
    return {"kind": "final_electronic", "unit": "hartree", "label": "FINAL SINGLE POINT ENERGY"}


def final_energy_records(segment: str) -> Iterator[tuple[int, float | None]]:
    """Keep malformed rows in sequence so a broken final row cannot inherit an earlier energy."""
    for row in _FINAL_RECORD.finditer(segment):
        match = FINAL_ENERGY.fullmatch(row[1].rstrip())
        value = printed_number(match[1]) if match else math.nan
        yield row.end(), value if math.isfinite(value) else None


def _last_energy(segment: str) -> float | None:
    last = None
    for _, value in final_energy_records(segment):
        last = value
    return last


def termination_evidence(segment: str) -> tuple[bool, bool]:
    end = NORMAL_END.search(segment)
    return end is not None, bool(
        end and (RESULT_LINE.search(segment, end.end()) or NORMAL_END.search(segment, end.end()))
    )


def scan_coordinate(line: str) -> dict[str, Any] | None:
    match = SCAN_COORDINATE.fullmatch(line)
    if match is None:
        return None
    kind = match[1].lower()
    indices = [part.strip() for part in match[2].split(",")]
    if (len(indices) != {"bond": 2, "angle": 3, "dihedral": 4}[kind]
            or not all(index.isdecimal() and len(index) <= 9 for index in indices)
            or len(set(map(int, indices))) != len(indices)):
        return None
    value = printed_number(match[3])
    if (not math.isfinite(value) or (kind == "bond" and value <= 0)
            or (value == 0 and re.search("[1-9]", re.split("[EeDd]", match[3])[0]))):
        return None
    return dict(kind=kind, printed_atom_indices=list(map(int, indices)),
                value=value, unit="angstrom" if kind == "bond" else "degree")


def observe_scan_coordinate(point: dict[str, Any], line: str) -> None:
    if not _SCAN_COORDINATE_LABEL.match(line):
        return
    coordinate = scan_coordinate(line)
    if coordinate is None or any(
        row["kind"] == coordinate["kind"] and row["printed_atom_indices"] == coordinate["printed_atom_indices"]
        for row in point.get("coordinates", [])
    ):
        point["coordinate_error"] = "orca_scan_coordinate_unverified"
    else:
        point.setdefault("coordinates", []).append(coordinate)


def starts_job(line: str, state: dict[str, bool]) -> bool:
    if not line:
        return False
    version = bool(line.startswith("Program Version") and _JOB_VERSION.match(line))
    new = bool(
        (version and state.get("version_seen"))
        or ("JOB NUMBER" in line and _JOB_NUMBER.match(line))
        or (state.get("ended")
        and (version or line == "INPUT FILE" or _JOB_INPUT_ROUTE.match(line)))
    )
    if new:
        state["ended"] = False
    if version:
        state["version_seen"] = True
    low = line.lower()
    # This path also runs once per orbital, gradient and matrix row.
    if (
        "orca terminated normally" in low
        or "error termination" in low
        or "terminated abnormally" in low
        or "finished by error" in low
    ):
        state["ended"] = True
    return new


def segment_boundaries(text: str) -> tuple[list[tuple[int, int]], int]:
    """Character offsets and preceding line counts in one decoded snapshot."""
    state: dict[str, bool] = {}
    boundaries = [(0, 0)]
    line_count = 0
    for line_count, line in enumerate(_OUTPUT_LINE.finditer(text), 1):
        if starts_job(line[0].strip(), state) and line.start():
            boundaries.append((line.start(), line_count - 1))
    return boundaries, line_count


def current_segment(
    text: str, segment_index: int | None = None, *, _bounds: tuple[list[tuple[int, int]], int] | None = None,
) -> tuple[str, dict[str, Any]]:
    boundaries, line_count = _bounds or segment_boundaries(text)
    selected = len(boundaries) - 1 if segment_index is None else segment_index
    if type(selected) is not int or not 0 <= selected < len(boundaries):
        raise ValueError("orca_segment_index_out_of_range")
    start, first_line = boundaries[selected]
    end, last_line = boundaries[selected + 1] if selected + 1 < len(boundaries) else (len(text), line_count)
    segment = text[start:end]
    digest = hashlib.sha256()
    for start_offset in range(0, len(segment), 1 << 20):
        digest.update(segment[start_offset:start_offset + (1 << 20)].encode())
    return segment, {
        "segment_index": selected,
        "segment_count": len(boundaries),
        "start_line": first_line + 1,
        "end_line": last_line,
        "selection": "last_job_only" if segment_index is None else "explicit",
        "segment_sha256": digest.hexdigest(),
    }


def without_credits(segment: str) -> str:
    """ORCA contributor lists mention QM/MM and other unrelated methods."""
    return re.sub(
        r"(?ms)^[ \t]*With contributions from \(in alphabetic order\):.*?(?=^[ \t]*INPUT FILE[ \t]*\r?$)",
        "",
        segment,
        count=1,
    )


def electronic_route(segment: str) -> str:
    """Retain simple keywords and explicit solvent settings echoed from the input."""
    route, echoed = [], []
    for match in re.finditer(r"(?m)^[ \t]*(?:\|[ \t]*\d+>[ \t]?([^\r\n]*)|!([^\r\n]*))", segment):
        if match[1] is not None:
            line = match[1].split("#", 1)[0].strip()
            if line.startswith("!"):
                route.append(line[1:].strip())
            echoed.append(line)
        else:
            route.append(match[2].split("#", 1)[0].strip())
    if echoed:
        echo = "\n".join(echoed)
        cpcm = re.search(r"(?is)%cpcm\b(.*?)(?=\bend\b)", echo)
        if cpcm:
            solvents = re.findall(r'(?i)\bSMDsolvent[ \t]+"([^"\r\n]+)"', cpcm[1])
            explicit_smd = re.findall(r"(?i)\bSMD[ \t]+(true|false)\b", cpcm[1])
            if len(solvents) == 1 and [v.lower() for v in explicit_smd] == ["true"]:
                route.append(f"SMD({solvents[0]})")
    return " ".join(route)


def initial_frequencies_only(segment: str) -> bool:
    # Calc_Hess can print a complete table at the starting geometry.
    return 0 <= segment.rfind("VIBRATIONAL FREQUENCIES") < segment.rfind(OPTIMIZATION_CONVERGED)


SCF_FAILURE = re.compile(r"(?m:^[ \t*]*(?:WARNING[ \t:!]+)?SCF (?:FAILED TO CONVERGE|DID NOT CONVERGE)\b)", re.I)
_SCF_RETRY = re.compile(r"(?im)^[ \t*]*SCF CONVERGED AFTER[ \t]+\d+\b")


def unresolved_scf_failure(segment: str) -> bool:
    """A printed total alone cannot overturn an explicit SCF failure."""
    first = SCF_FAILURE.search(segment)
    if first is None:
        return False
    ending = NORMAL_END.search(segment)
    stop = ending.start() if ending else len(segment)
    if first.start() >= stop:
        return False
    last = max((m.end() for m in SCF_FAILURE.finditer(segment, first.end(), stop)), default=first.end())
    retry = _SCF_RETRY.search(segment, last, stop)
    return retry is None or _FINAL_RECORD.search(segment, retry.end(), stop) is None


def single_point_reference(segment: str) -> dict[str, Any]:
    """Independent complex energy only. Never infer a CP sequence from line order."""
    segment = without_credits(segment)
    if OPTIMIZATION_FAILURE.search(segment):
        raise ValueError("orca_optimization_not_converged")
    if unresolved_scf_failure(segment):
        raise ValueError("orca_scf_not_converged")
    energies = list(final_energy_records(segment))
    endings = list(NORMAL_END.finditer(segment))
    if (
        len(energies) != 1
        or len(endings) != 1
        or energies[0][0] >= endings[0].start()
        or RESULT_LINE.search(segment, endings[0].end())
        or RUN_ERROR.search(segment)
        or re.search(r"BSSE|COUNTERPOISE|QM/?MM", segment, re.I)
    ):
        raise ValueError("orca_unambiguous_uncorrected_single_point_required")
    value = energies[0][1]
    if value is None:
        raise ValueError("orca_finite_single_point_required")
    return {"complex_energy_hartree": value}


MAYER_ATOMS = re.compile(r"(?m)^[ \t]*ATOM[ \t]+NA[ \t]+ZA[ \t]+QA[ \t]+VA[ \t]+BVA[ \t]+FA[ \t\r]*$")
MAYER_ATOM = re.compile(r"[ \t]*(\d+)[ \t]+([A-Za-z]+)(?=\s|$)")
_MAYER_PAIR = re.compile(
    rf"\s*B\(\s*(\d+)-([A-Za-z]+)\s*,\s*(\d+)-([A-Za-z]+)\s*\)\s*:\s*({NUMBER})(?=\s|$)"
)


def printed_spin_values(text: str) -> list[float | None]:
    """Keep malformed rows distinct from an absent spin diagnostic."""
    spin = re.findall(r"(?im)^[ \t]*Expectation value of <S\*\*2>[ \t]*[:=]([^\r\n]*)", text)
    values = []
    for field in spin:
        token = field.strip()
        value = printed_number(token) if re.fullmatch(NUMBER, token) else None
        values.append(value if value is not None and math.isfinite(value) else None)
    return values


def printed_electronic(text: str) -> dict[str, Any]:
    """Last printed spin expectation and thresholded Mayer pairs, zero-based."""
    spin = printed_spin_values(text)
    headings = list(re.finditer(r"(?im)^\s*Mayer bond orders[^\n]*", text))
    result: dict[str, Any] = {}
    if spin and spin[-1] is not None:
        result["s2"] = spin[-1]
    if headings:
        # Use only the population table for this block. Some logs contain
        # just the thresholded pairs, without the population table.
        start = headings[-2].end() if len(headings) > 1 else 0
        stop = headings[-1].start()
        tables = list(MAYER_ATOMS.finditer(text, start, stop))
        elements: dict[int, str] = {}
        if tables:
            for line in text[tables[-1].end():stop].strip().splitlines():
                atom = MAYER_ATOM.match(line)
                if not atom or int(atom[1]) in elements:
                    return {**result, "mayer_reason": "orca_invalid_mayer_row"}
                elements[int(atom[1])] = atom[2].casefold()
        rows = []
        seen = set()
        for line in text[headings[-1].end() :].strip().splitlines():
            if "B(" not in line:
                break
            line = line.rstrip()
            offset = 0
            while offset < len(line):
                pair = _MAYER_PAIR.match(line, offset)
                if not pair:
                    return {**result, "mayer_reason": "orca_invalid_mayer_row"}
                a, b, value = int(pair[1]), int(pair[3]), printed_number(pair[5])
                for index, label in ((a, pair[2]), (b, pair[4])):
                    if not tables:
                        elements.setdefault(index, label.casefold())
                    if elements.get(index) != label.casefold():
                        return {**result, "mayer_reason": "orca_invalid_mayer_row"}
                key = (min(a, b), max(a, b))
                if not math.isfinite(value) or a == b or key in seen:
                    return {**result, "mayer_reason": "orca_invalid_mayer_row"}
                seen.add(key)
                rows.append({"atoms": [a, b], "order": value})
                offset = pair.end()
        result["mayer"] = {"heading": headings[-1][0].strip(), "pairs": rows}
    return result


class _Mode(TypedDict):
    mode_index: int
    frequency_cm1: float
    ir_intensity_km_mol: float | None


def printed_vibrations(text: str) -> dict[str, Any]:
    headings = list(re.finditer(r"^[ \t]*VIBRATIONAL FREQUENCIES[ \t\r]*$", text, re.M))
    if not headings:
        return {"modes": [], "vibfreqs": [], "reason": "frequency_table_not_printed"}
    section = text[headings[-1].end() :]
    frequency_text = re.split(
        r"^\s*(?:NORMAL MODES|IR SPECTRUM|THERMOCHEMISTRY.*?)\s*$", section, maxsplit=1, flags=re.M
    )[0]
    modes: dict[int, _Mode] = {}
    for row in re.finditer(r"(?m)^[ \t]*\d+:[^\r\n]*", frequency_text):
        match = re.match(rf"^\s*(\d+):\s+({NUMBER})\s+cm(?:\*\*|\^)?-1\b", row[0], re.I)
        if not match:
            return {"modes": [], "vibfreqs": [], "reason": "orca_invalid_or_duplicate_mode"}
        index, frequency = int(match[1]), printed_number(match[2])
        if (modes and index != next(reversed(modes)) + 1) or not math.isfinite(frequency):
            return {"modes": [], "vibfreqs": [], "reason": "orca_invalid_or_duplicate_mode"}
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
        seen_indices = set()
        for line in lines:
            tokens = line.split()
            if tokens and tokens[0].lower() == "mode":
                unit = False
                column = next(
                    (i for i, token in enumerate(tokens) if token.lower() in {"int", "intensity"}),
                    None,
                )
                if column is None and "t**2" in line.lower() and "freq" in line.lower():
                    reason = "orca_ir_reports_transition_moment_squared"
            elif "km/mol" in line:
                unit = (
                    column is not None and len(tokens) >= column and tokens[column - 1] == "km/mol"
                )
            # Count the mode even if its frequency field is unreadable.
            if ir_row := re.match(r"^\s*(\d+):", line):
                index = int(ir_row[1])
                if index in seen_indices:
                    if index in modes:
                        modes[index]["ir_intensity_km_mol"] = None
                    reason = "orca_duplicate_ir_mode"
                    continue
                seen_indices.add(index)
                if column is None or not unit:
                    if reason != "orca_ir_reports_transition_moment_squared":
                        reason = "ir_km_mol_intensity_column_unavailable"
                    continue
                if (
                    index not in modes or not tokens[0].endswith(":") or len(tokens) < 2
                    or not re.fullmatch(NUMBER, tokens[1])
                    or not math.isclose(
                        printed_number(tokens[1]), modes[index]["frequency_cm1"], abs_tol=0.02
                    )
                ):
                    reason = "ir_frequency_mode_mapping_mismatch"
                    continue
                if len(tokens) <= column or not re.fullmatch(NUMBER, tokens[column]):
                    reason = "ir_intensity_row_incomplete"
                    continue
                intensity = printed_number(tokens[column])
                if math.isfinite(intensity) and intensity >= 0:
                    modes[index]["ir_intensity_km_mol"] = intensity
                else:
                    reason = "ir_intensity_row_incomplete"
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
        "vibration_table_count": len(headings),
        "stationary_table_count": sum(
            heading.start() > converged for heading in headings
        ) if (converged := text.rfind(OPTIMIZATION_CONVERGED)) >= 0 else len(headings),
        "mode_indices": [m["mode_index"] for m in selected],
        "vibfreqs": [m["frequency_cm1"] for m in selected],
    }
    # Source metadata only: do not undo or reapply a scale to the printed modes.
    header = re.split(r"(?m)^[ \t]*\d+:", frequency_text, maxsplit=1)[0]
    scales = re.findall(r"(?im)^[ \t]*Scaling factor for frequencies\b([^\r\n]*)", header)
    if len(scales) == 1 and (match_scale := re.fullmatch(rf"\s*=\s*({NUMBER})\s*", scales[0])):
        factor = printed_number(match_scale[1])
        if math.isfinite(factor) and factor > 0:
            result["printed_frequency_scale_factor"] = factor
    if (
        selected and reason not in {"ir_frequency_mode_mapping_mismatch", "orca_duplicate_ir_mode"}
        and all(m["ir_intensity_km_mol"] is not None for m in selected)
    ):
        result["vibirs"] = [m["ir_intensity_km_mol"] for m in selected]
    else:
        result["reason"] = reason
    return result


def bind_printed_ir(data: dict[str, Any], printed: dict[str, Any]) -> None:
    """Only attach intensities to mode arrays in the same printed order."""
    frequencies = data.get("vibfreqs")
    if frequencies is None and "vibirs" not in data:
        return
    # cclib may supply zeros for a malformed table. Zero itself is a valid intensity.
    strengths = printed.get("vibirs")
    if strengths is not None and isinstance(frequencies, list) and (
        len(frequencies) == len(strengths)
        and all(
            type(value) in (float, int) and math.isclose(value, expected, rel_tol=0, abs_tol=0.02)
            for value, expected in zip(frequencies, printed["vibfreqs"], strict=True)
        )
    ):
        data["vibirs"] = list(strengths)
        return
    data.pop("vibirs", None)
    data["ir_intensity_unavailable_reason"] = printed.get("reason", "ir_frequency_mode_mapping_mismatch")


class _Attributes(Protocol):
    def getattributes(self, *, tolists: bool) -> dict[str, Any]: ...


class _Parser(Protocol):
    def parse(self) -> _Attributes: ...


def _cclib(text: str) -> dict[str, Any]:
    from cclib.parser.orcaparser import ORCA

    # Match normal text-file reading for cclib's blank-line table delimiters.
    # Keep segmentation, line numbers and source hashes on the original bytes.
    text = text.replace("\r\n", "\n")
    print_limits = re.findall(r"\*Only the first (\d+) virtual orbitals were printed", text)
    try:
        reader: Callable[..., _Parser] = ORCA
        if "ORCA LEAN-SCF" in text:
            from chem_compute_orca.cclib_reader import Orca611Reader, reader_text

            reader = Orca611Reader
            text = reader_text(text)
        parser = reader(io.StringIO(text), loglevel=logging.CRITICAL)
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
        "ccenergies",
        "mpenergies",
        "optdone",
        "geovalues",
        "geotargets",
        "vibfreqs",
        "vibdisps",
        "vibirs",
        "vibramans",
        "vibrmasses",
        "vibfconsts",
        "moenergies",
        "mocoeffs",
        "mooccs",
        "gbasis",
        "aonames",
        "atombasis",
        "aooverlaps",
        "homos",
        "etenergies",
        "etoscs",
        "etsecs",
        "etsyms",
        "etdips",
        "etmagdips",
        "etrotats",
        "atomcharges",
        "atomspins",
        "moments",
        "nmrtensors",
        "nmrcouplingtensors",
        "scfvalues",
        "scftargets",
        "optstatus",
        "scanparm",
        "scannames",
        "scanenergies",
        "scancoords",
        "enthalpy",
        "entropy",
        "freeenergy",
        "zpve",
        "temperature",
        "pressure",
    )
    metadata = dict(data.get("metadata", {}))
    if print_limits:
        metadata["virtual_orbital_print_limit"] = int(print_limits[-1])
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
            "ccenergies": "eV",
            "mpenergies": "eV",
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


def parse_output(path: Path, *, use_cclib: bool = True, raw: bytes | None = None) -> dict[str, Any]:
    from .electronic_methods import multireference_evidence

    before = path.stat()
    raw = path.read_bytes() if raw is None else raw
    text = raw.decode("utf-8", errors="replace")
    segment, source = current_segment(text)
    digest = hashlib.sha256(raw).hexdigest()
    versions = re.findall(r"\bProgram Version\s+(\S+)", text)
    foreign = contains_gaussian_output(segment)
    energy = None if foreign else _last_energy(segment)
    vibrations = printed_vibrations(segment)
    steps = list(re.finditer(SCAN_STEP.pattern, segment, re.I | re.M))
    scan_points = []
    for i, step in enumerate(steps):
        block = segment[step.end() : steps[i + 1].start() if i + 1 < len(steps) else None]
        row: dict[str, Any] = {
            "point": int(step[1]) if step[1] else None,
            "converged": OPTIMIZATION_CONVERGED in block and not SCAN_FAILURE.search(block),
            "energy_hartree": _last_energy(block),
        }
        for line in block.splitlines():
            observe_scan_coordinate(row, line)
        scan_points.append(row)
    # Missing first-step gradients/energy changes are NaN in cclib arrays.
    # Retain their positions as null for strict JSON clients and cached results.
    if foreign:
        enrichment = {"status": "unavailable", "reason": "orca_log_contains_gaussian_output"}
    elif use_cclib:
        from chem_compute_core.molecular_analysis import scientific_json

        enrichment = scientific_json(_cclib(segment))
        if enrichment["status"] == "ok":
            bind_printed_ir(enrichment["data"], vibrations)
    else:
        enrichment = {"status": "not_requested"}
    after = path.stat()
    unchanged = (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) == (
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    )
    errors = [match[0] for match in RUN_ERROR.finditer(segment)]
    normal, ambiguous = termination_evidence(segment)
    failed_optimization = bool(OPTIMIZATION_FAILURE.search(segment))
    spectrum = build_infrared_spectrum(
        vibrations,
        source_sha256=digest,
        segment_index=source["segment_index"],
        schema_version="chem.compute.orca.ir-spectrum.v1",
    )
    # Mode identities are ORCA's printed zero-based indices, not list positions.
    for stick, mode in zip(spectrum["sticks"], vibrations.get("mode_indices", []), strict=False):
        stick["mode_index"] = mode
    electronic = printed_electronic(segment)
    route = electronic_route(segment)
    if multireference := multireference_evidence(segment, route):
        electronic["multireference"] = multireference
    initial_only = initial_frequencies_only(segment)
    frequencies = vibrations["vibfreqs"]
    counts = {}
    if not foreign and frequencies and not initial_only and vibrations["stationary_table_count"] == 1:
        counts = {"frequency_count": len(frequencies),
                  "imaginary_frequency_count": sum(value < 0 for value in frequencies)}
    return {
        "engine": "orca",
        "parser_contract": PARSER_CONTRACT,
        **({"foreign_engine_output": "gaussian"} if foreign else {}),
        "source_sha256": digest,
        "source": str(path),
        "source_unchanged": unchanged,
        "current_segment": source,
        "program_version": versions[-1] if versions else None,
        "normal_termination": normal,
        "results_after_termination": ambiguous,
        "error_markers": errors,
        **({"scf_failure": True} if unresolved_scf_failure(segment) else {}),
        "optimization_converged": OPTIMIZATION_CONVERGED in segment and not failed_optimization,
        "optimization_failed": failed_optimization,
        "initial_frequencies_only": initial_only,
        **counts,
        "scan_points": scan_points,
        "irc_converged": bool(IRC_CONVERGED.search(segment)),
        # Retain the historic field name even for correlated and QM/MM totals.
        "last_scf_energy_hartree": energy,
        **({"energy_selection": final_energy_selection()} if energy is not None else {}),
        "energy_scope": "qmmm"
        if re.search(r"\bQM/?MM\b", without_credits(segment), re.I)
        else "molecular",
        "vibrations": vibrations,
        "printed_electronic": electronic,
        "printed_state": _printed_state(segment) if not foreign else {},
        "ir_spectrum": spectrum,
        "cclib": enrichment,
        "warnings": [] if enrichment["status"] == "ok" else ["cclib_enrichment_unavailable"],
    }


def assess_output(parsed: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    blockers = _state_conflicts(parsed, expected)
    if parsed.get("foreign_engine_output"):
        blockers.append("orca_log_contains_gaussian_output")
    if not parsed["normal_termination"]:
        blockers.append("orca_normal_termination_missing")
    if parsed["error_markers"]:
        blockers.append("orca_error_termination")
    if parsed.get("scf_failure"):
        blockers.append("orca_scf_not_converged")
    if parsed.get("results_after_termination"):
        blockers.append("ambiguous_restart_after_termination")
    if not parsed["source_unchanged"]:
        blockers.append("orca_output_changed_during_parse")
    if parsed["last_scf_energy_hartree"] is None or not math.isfinite(parsed["last_scf_energy_hartree"]):
        blockers.append("orca_final_energy_missing")
    if parsed.get("optimization_failed") or (
        expected.get("optimization_requested") and not parsed["optimization_converged"]
    ):
        blockers.append("orca_optimization_not_converged")
    data = parsed.get("cclib", {}).get("data", {})
    if expected.get("nmr_requested") and not data.get("nmrtensors"):
        blockers.append("orca_nmr_shielding_missing")
    if expected.get("excited_states_requested"):
        energies = data.get("etenergies", [])
        if len(energies) < (expected.get("requested_roots") or 1):
            blockers.append("orca_excited_states_incomplete")
        if any(e is None or not math.isfinite(e) or e <= 0 for e in energies):
            blockers.append("orca_excitation_energy_invalid")
    if expected.get("irc_requested") and not parsed.get("irc_converged"):
        blockers.append("orca_irc_convergence_unverified")
    elif expected.get("irc_requested"):
        blockers.append("irc_endpoint_identity_requires_irc_endpoints")
    if expected.get("scan_requested"):
        points = parsed.get("scan_points", [])
        if (
            len(points) < 2
            or len(points) != expected.get("scan_point_count")
            or any(
                p["point"] != i or not p["converged"] or p["energy_hartree"] is None or p.get("coordinate_error")
                for i, p in enumerate(points, 1)
            )
        ):
            blockers.append("orca_scan_point_convergence_unverified")
    ts = expected.get("transition_state_requested")
    spin = {}
    multiplicity = state_value(expected.get("multiplicity"), minimum=1)
    if multiplicity is not None:
        target = (multiplicity**2 - 1) / 4
        observed = parsed.get("printed_electronic", {}).get("s2")
        spin = {
            "expected_s2": target,
            "observed_s2": observed,
            "deviation": observed - target if observed is not None else None,
        }
    if expected.get("frequency_requested") and parsed.get("initial_frequencies_only"):
        blockers.append("orca_stationary_frequencies_missing")
    elif expected.get("frequency_requested"):
        frequencies = parsed["vibrations"]["vibfreqs"]
        if parsed["vibrations"].get("stationary_table_count", 1) > 1:
            blockers.append("ambiguous_orca_vibration_blocks")
        if not frequencies:
            blockers.append("orca_vibrational_frequencies_missing")
        if ts and sum(value < 0 for value in frequencies) != 1:
            blockers.append("orca_ts_requires_one_imaginary_frequency")
        if not ts and any(value < 0 for value in frequencies):
            blockers.append("orca_imaginary_frequencies_for_minimum")
        if not ts and parsed["ir_spectrum"]["status"] != "available":
            blockers.append("orca_paired_ir_intensities_missing")
    return {
        "status": "pass" if not blockers else "blocked",
        "blockers": blockers,
        "scope": "termination_energy_and_requested_output_evidence",
        "spin_diagnostics": spin,
        "follow_up": (
            ["verify_imaginary_mode_and_irc_endpoints"]
            if expected.get("frequency_requested")
            else ["run_frequency_at_ts_geometry"]
        )
        if ts
        else [],
        "method_species_binding": "not_assessed",
        "scientifically_qualified": False,
    }


def valid_atom_numbers(numbers: Any) -> bool:
    from ase.data import chemical_symbols

    return isinstance(numbers, list) and bool(numbers) and all(
        type(n) is int and 0 < n < len(chemical_symbols) for n in numbers
    )


def complete_coordinates(positions: Any, count: int) -> TypeGuard[list[list[float]]]:
    return isinstance(positions, list) and len(positions) == count and all(
        isinstance(row, list) and len(row) == 3
        and all(type(v) in (float, int) and math.isfinite(v) for v in row)
        for row in positions
    )


def input_binding(
    parsed: dict[str, Any], expected: dict[str, Any], geometry: dict[str, Any]
) -> dict[str, Any]:
    """Compare printed engine requests and initial atom mapping to the sealed input."""
    from ase.data import chemical_symbols

    reader = parsed.get("cclib") or {}
    data, metadata = reader.get("data", {}), reader.get("metadata", {})
    result = {
        "version": "orca.printed-input-binding.v3",
        "coordinate_tolerance_angstrom": 1e-6,
        "observed_methods": metadata.get("methods"),
        "observed_basis": metadata.get("basis_set"),
        "status": "unavailable",
        "blockers": [],
    }
    if reader.get("status") != "ok" or geometry.get("blockers"):
        result["reason"] = "orca_input_binding_geometry_or_reader_unavailable"
        return result
    keywords = metadata.get("keywords")
    blockers = _state_conflicts(parsed, expected)
    if keywords is not None and sorted(str(word).casefold() for word in keywords) != sorted(
        expected["keywords"].casefold().split()
    ):
        blockers.append("orca_printed_keywords_input_mismatch")
    for key, printed in (("charge", "charge"), ("multiplicity", "mult")):
        minimum = 1 if key == "multiplicity" else None
        requested = state_value(expected.get(key), minimum=minimum)
        if printed in data and (requested is None or state_value(data[printed], minimum=minimum) != requested):
            issue = "orca_printed_" + key + "_input_mismatch"
            if issue not in blockers:
                blockers.append(issue)
    if not data.get("atomnos") or not data.get("atomcoords"):
        return {
            **result,
            "status": "blocked" if blockers else "unavailable",
            "blockers": blockers,
            "reason": "orca_printed_input_binding_fields_missing",
        }
    numbers, frames = data["atomnos"], data["atomcoords"]
    positions = frames[0] if isinstance(frames, list) else None
    if not valid_atom_numbers(numbers) or [chemical_symbols[n] for n in numbers] != geometry["symbols"]:
        blockers.append("orca_initial_atom_mapping_input_mismatch")
    elif not complete_coordinates(positions, len(geometry["positions"])) or any(
        any(
            not math.isclose(a, b, abs_tol=1e-6, rel_tol=0)
            for a, b in zip(left, right, strict=True)
        )
        for left, right in zip(positions, geometry["positions"], strict=True)
    ):
        blockers.append("orca_initial_coordinates_input_mismatch")
    if keywords is None or "charge" not in data or "mult" not in data:
        result["reason"] = "orca_printed_input_binding_fields_missing"
    return {
        **result,
        "status": "blocked" if blockers else "unavailable" if "reason" in result else "verified",
        "blockers": blockers,
    }
