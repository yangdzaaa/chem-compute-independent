"""Read one Gaussian path direction or a minimum in one output segment."""

import posixpath
import re
from bisect import bisect_left
from itertools import pairwise
from typing import Any

from chem_compute_core.molecular_irc import (
    _rmsd,
    check_optimization_tail,
    continuation_seed,
    printed_path_frames,
)

from .electronic_summary import _TOTAL_ASSIGNMENT
from .family_evidence import (
    IRC_COMPLETION,
    IRC_DIRECTIONS,
    IRC_POINT,
    IRC_PROGRESS_PAIR,
    IRC_STEP,
    NUMBER,
    extract_family_evidence,
    finite_numbers,
)
from .geometry_convergence import review_saddle_forces
from .log_metadata import (
    ROTATIONAL_OVERFLOW,
    _route_metadata,
    finite_number,
    frequency_observations,
    join_route_lines,
    parse_log_metadata,
)
from .log_segments import INTERNAL_LINK_ENTRY, RESULT_LINE
from .state_values import STATE_LINE, PrintedState

_RESULT_AFTER_END = re.compile(RESULT_LINE.pattern, re.M)
_CONSTRAINT_OPTIONS = re.compile(
    r"\b(?:ModRedundant|ReadFreeze|ReadOpt(?:imize)?|ReadActive|(?:Add|Read)?GIC)\b", re.I,
)
_LINE = re.compile(r"[^\r\n]*(?:\r?\n|\r|$)")


def _printed_directions(segment, role):
    """Split at each completion and preserve whether point labels open or close frames."""
    directions = {}
    shared_origin = False
    start = 0
    blocker = role + "_incomplete_or_mixed_path"
    for end in IRC_COMPLETION.finditer(segment):
        steps = list(IRC_STEP.finditer(segment, start, end.start()))
        named_direction = end[1].lower() if end[1] else None
        # G16 writes a general footer immediately after the named completion.
        if not named_direction and directions and not segment[start:end.start()].strip(" .\r\n\t"):
            start = end.end()
            continue
        if steps:
            step_directions = {step[2].lower() for step in steps}
            if len(step_directions) != 1:
                raise ValueError(blocker)
            direction = step_directions.pop()
            if named_direction is not None and direction != named_direction:
                raise ValueError(blocker)
            points = [int(step[1]) for step in steps]
            pairs = list(IRC_PROGRESS_PAIR.finditer(segment, start, end.start()))
            if pairs:
                # A one-way reverse calculation also uses Path Number 1. The
                # explicit direction and the accepted point numbers are decisive.
                # In a two-way G16 job path 2 resumes from the single printed
                # TS. Require the explicit transition and all accepted points.
                resumed = (
                    shared_origin and direction == "reverse" and pairs[0][2] == "2"
                    and int(pairs[0][1]) == 1 and "forward" in directions
                    and "Beginning calculation of the REVERSE path." in segment[start:steps[0].start()]
                )
                if (
                    len({pair[2] for pair in pairs}) != 1
                    or len(pairs) != len(IRC_POINT.findall(segment, start, end.start()))
                    or (not resumed and int(pairs[0][1]) != 0)
                ):
                    raise ValueError(blocker)
                if "PES minimum detected" in segment[steps[-1].end():end.start()]:
                    if len(steps) < 2 or points[-1] != points[-2] + 1:
                        raise ValueError(blocker)
                    steps.pop()
                    points.pop()
                accepted = pairs if resumed else pairs[1:]
                if points != [int(pair[1]) for pair in accepted]:
                    raise ValueError(blocker)
                shared_origin = direction == "forward" and pairs[0][2] == "1"
            closes_point = False
        else:
            steps = list(IRC_PROGRESS_PAIR.finditer(segment, start, end.start()))
            if (
                not named_direction
                or {IRC_DIRECTIONS[step[2]] for step in steps} != {named_direction}
                or len(steps) != len(IRC_POINT.findall(segment, start, end.start()))
            ):
                raise ValueError(blocker)
            direction = named_direction
            points = [int(step[1]) for step in steps]
            closes_point = True
        if (
            direction in directions
            or len(points) < (3 if closes_point else 2)
            or points[0] != (0 if closes_point else 1)
            or any(b != a + 1 for a, b in pairwise(points))
        ):
            raise ValueError(blocker)
        directions[direction] = (start, end.start(), steps, points, closes_point)
        start = end.end()
    if role not in directions or IRC_STEP.search(segment, start) or IRC_POINT.search(segment, start):
        raise ValueError(blocker)
    return directions


def _checkpoint_origin(
    prefix: str, numbers: list[int], role: str,
) -> tuple[list[int], list[list[float]]]:
    """Read only the explicit G16 Cartesian echo before L123, never a displaced frame."""
    from ase.data import atomic_numbers

    marker = "Redundant internal coordinates found in file."
    if prefix.count(marker) != 1 or "Structure from the checkpoint file:" not in prefix:
        raise ValueError(role + "_point_geometry_missing")
    rows = prefix.split(marker, 1)[1].splitlines()[1:]
    error = role + "_invalid_checkpoint_origin"
    if len(rows) <= len(numbers) or not rows[len(numbers)].strip().startswith("Recover connectivity"):
        raise ValueError(error)
    positions = []
    for element, line in zip(numbers, rows[:len(numbers)], strict=True):
        fields = [item.strip() for item in line.split(",")]
        if (
            len(fields) != 5 or atomic_numbers.get(fields[0]) != element or fields[1] != "0"
            or not all(re.fullmatch(NUMBER, value) for value in fields[2:])
        ):
            raise ValueError(error)
        positions.append([finite_number(token) for token in fields[2:]])
    return numbers, positions


def _corrected_path(segment, steps, end, frames, role):
    """Prefer the accepted Cartesian structure over a predictor geometry."""
    for index, step in enumerate(steps, 1):
        stop = steps[index].start() if index < len(steps) else end
        block = segment[step.end():stop]
        marker = re.search(r"(?im)^[ \t]*CURRENT STRUCTURE[ \t\r]*$", block)
        if not marker:
            continue
        lines = block[marker.end():].strip().splitlines()
        numbers = frames[0][0]
        if (
            len(lines) < len(numbers) + 6
            or lines[0].strip() != "Cartesian Coordinates (Ang):"
            or "(Angstroms)" not in lines[2]
            or not lines[len(numbers) + 5].strip().startswith("-----")
        ):
            raise ValueError(role + "_invalid_corrected_frame")
        positions = []
        for n, element in enumerate(numbers, 1):
            tokens = lines[n + 4].split()
            if len(tokens) != 5 or tokens[:2] != [str(n), str(element)]:
                raise ValueError(role + "_invalid_corrected_frame")
            positions.append([finite_number(token) for token in tokens[2:]])
        frames[index] = (numbers, positions)


def _printed_masses(segment, numbers):
    # The frequency thermochemistry table can reflect a ReadIsotopes override.
    rows = re.findall(r"(?im)^[ \t]*Atom[ \t]+\d+[ \t]+has atomic number\b[^\r\n]*", segment)
    tables = []
    if rows:
        if len(rows) % len(numbers):
            return None
        expected = list(enumerate(numbers, 1))
        for start in range(0, len(rows), len(numbers)):
            table = []
            for row, (index, number) in zip(rows[start : start + len(numbers)], expected, strict=True):
                match = re.fullmatch(
                    rf"\s*Atom\s+(\d+)\s+has atomic number\s+(\d+)\s+and mass\s+({NUMBER})\.?\s*",
                    row,
                    re.I,
                )
                if not match or (int(match[1]), int(match[2])) != (index, number):
                    return None
                table.extend(finite_numbers(match[3]))
            tables.append(table)
    else:
        tokens = [
            token
            for line in re.findall(r"(?m)^[ \t]*AtmWgt=([^\r\n]*)", segment)
            for token in line.split()
        ]
        if any(not re.fullmatch(NUMBER, token) for token in tokens):
            return None
        weights = finite_numbers(" ".join(tokens))
        if len(weights) != len(tokens):
            return None
        tables = [weights[i : i + len(numbers)] for i in range(0, len(weights), len(numbers))]
    if tables and len(tables[0]) == len(numbers) and all(table == tables[0] for table in tables):
        return tables[0]
    return None


def _route_text(segment):
    routes = []
    for start in re.finditer(r"(?m)^[ \t]*#(?! OF )[^\r\n]*", segment):
        lines = [start[0]]
        end = start.end()
        while len(lines[-1]) == 71 and len(lines) < 235:
            continuation = re.compile(r"\r?\n( [^\r\n]+)").match(segment, end)
            if not continuation or continuation[1].strip().startswith(("-----", "#")):
                break
            lines.append(continuation[1])
            end = continuation.end()
        routes.append(join_route_lines(lines))
    return " ".join(routes)


def before_internal_link(previous: str) -> str:
    """Drop only the Link 1 executable line preceding a verified Link1 banner."""
    return INTERNAL_LINK_ENTRY.sub("", previous)


def _internal_optimization(previous, route, record):
    """Attribute a generated AllCheck frequency to its immediately preceding Opt/Freq."""
    if not previous:
        raise ValueError("gaussian_internal_frequency_parent_missing")
    # G16 prints the entry to Link 1 just before the generated frequency
    # banner. Only in that verified context does it belong to the next job.
    previous = before_internal_link(previous)
    opt = endpoint_record(previous, "optimization")
    before = _route_metadata(opt["route"])
    after = _route_metadata(route)
    method = (before["method"] or "").casefold()
    allowed = {method}
    if method and not method.startswith(("u", "r")):
        allowed.add(("r" if record["state"][1] == 1 else "u") + method)
    if (
        not method
        or (after["method"] or "").casefold() not in allowed
        or before["basis"].casefold() != after["basis"].casefold()
        or not re.search(r"(?i)\bfreq\b", opt["route"])
        or opt["state"] != record["state"]
        or not record["frames"]
    ):
        raise ValueError("gaussian_internal_frequency_parent_mismatch")
    numbers, xyz = opt["frames"][-1]
    if any(z != numbers or _rmsd(numbers, xyz, other) > 1e-5 for z, other in record["frames"]):
        raise ValueError("gaussian_internal_frequency_geometry_mismatch")
    return opt["route"]


def printed_orientations(segment: str, role: str) -> tuple[dict[str, Any], list[re.Match[str]]]:
    """Printed state and coordinates only. This does not classify termination or convergence."""
    state = PrintedState()
    for row in STATE_LINE.finditer(segment):
        state.observe(row[0])
    if state.value is None or re.search(r"Counterpoise:|Counterpoise corrected energy", segment, re.I):
        raise ValueError(role + "_ambiguous_state_or_layer")
    headers = list(re.finditer(r"(?im)^[ \t]*(?:Standard|Input) orientation:[ \t\r]*$", segment))
    if role == "observation":
        headers = headers[-1:]
    elif role == "boundary_observation" and headers:
        # A later orientation may have been printed without a fresh SCF.
        last_scf = segment.rfind("SCF Done:")
        evaluated = next((h for h in reversed(headers) if h.start() < last_scf), None)
        if evaluated is None:
            raise ValueError("scf_geometry_missing")
        headers = list(dict.fromkeys((headers[0], evaluated, headers[-1])))
        evaluated_index = headers.index(evaluated)
    frames: list[tuple[list[int], list[list[float]]]] = []
    for i, header in enumerate(headers):
        stop = headers[i + 1].start() if i + 1 < len(headers) else len(segment)
        lines = _LINE.finditer(segment, header.end(), stop)
        head = [next(lines, None) for _ in range(5)]
        if head[-1] is None or head[2] is None or "(Angstroms)" not in head[2][0]:
            raise ValueError(role + "_invalid_orientation_header")
        nums, xyz = [], []
        for match in lines:
            line = match[0]
            if line.strip().startswith("-----"):
                break
            fields = line.split()
            if len(fields) != 6 or int(fields[0]) != len(nums) + 1:
                raise ValueError(role + "_invalid_orientation_row")
            nums.append(int(fields[1]))
            xyz.append(list(map(finite_number, fields[3:])))
        else:
            raise ValueError(role + "_unfinished_orientation")
        if not nums:
            raise ValueError(role + "_invalid_orientation_row")
        frames.append((nums, xyz))
    record: dict[str, Any] = {"frames": frames, "state": list(state.value)}
    if role == "boundary_observation" and frames:
        record["evaluated_frame"] = frames[evaluated_index]
    return record, headers


def checkpoint_links(segment: str) -> dict[str, str]:
    """Read Link 0 declarations and cross-check the printed checkpoint geometry source."""
    route = re.search(r"(?m)^[ \t]*#", segment)
    header = segment[:route.start()] if route else segment
    links = {}
    for keyword, key in (("chk", "checkpoint"), ("oldchk", "restart_file")):
        names = re.findall(rf"(?im)^[ \t]*%{keyword}[ \t]*=[ \t]*([^\r\n]*)", header)
        if len(names) > 1 or (names and not names[0].strip()):
            raise ValueError("ambiguous_checkpoint_directive")
        if names:
            links[key] = names[0].strip()
    if ("restart_file" in links and "checkpoint" in links
            and posixpath.normpath(links["restart_file"]) == posixpath.normpath(links["checkpoint"])):
        raise ValueError("checkpoint_input_output_alias")
    echoes = re.findall(
        r'(?im)^[ \t]*Structure from the checkpoint file:[ \t]*"([^"\r\n]+)"[ \t\r]*$', segment,
    )
    if echoes:
        # OldChk is copied into Chk before execution. Gaussian can report the
        # working copy as the source, but never an unrelated third filename.
        declared = {posixpath.normpath(name) for name in links.values()}
        actual = {posixpath.normpath(name) for name in echoes}
        if len(actual) != 1 or (declared and not actual <= declared):
            raise ValueError("checkpoint_geometry_source_mismatch")
        links["geometry_checkpoint"] = echoes[0]
        links.setdefault("restart_file", links.get("checkpoint", echoes[0]))
    return links


def retry_origin(segment):
    """Identity evidence only; an interrupted path has no accepted endpoint."""
    steps = list(IRC_STEP.finditer(segment))
    route = _route_text(segment)
    if (not steps or int(steps[0][1]) != 1 or len({s[2].lower() for s in steps}) != 1
            or IRC_POINT.search(segment) or _CONSTRAINT_OPTIONS.search(route)
            or re.search(r"(?i)ONIOM|counterpoise|normal termination of Gaussian", segment)):
        raise ValueError("review_interrupted_gaussian_irc_origin")
    record, _ = printed_orientations(segment[:steps[0].start()], "retry_origin")
    if len(record["frames"]) != 1:
        raise ValueError("unique_printed_irc_origin_required")
    return dict(record, route=route, direction=steps[0][2].lower())


def endpoint_record(segment, role, *, family_evidence=None, previous=None, thermal_metadata=None):
    termination = re.search(r"(?im)^[ \t]*Normal termination of Gaussian\b[^\r\n]*", segment)
    if termination is None or re.search(
        r"Error termination|Optimization stopped|Convergence failure", segment, re.I
    ):
        raise ValueError(role + "_gaussian_termination_invalid")
    if role != "observation" and any(
        pattern.search(segment, termination.end())
        for pattern in (IRC_STEP, IRC_POINT, IRC_COMPLETION, _RESULT_AFTER_END)
    ):
        raise ValueError(role + "_gaussian_termination_invalid")
    record, headers = printed_orientations(segment, role)
    frames = record["frames"]
    if frames and frames[-1][0] and (masses := _printed_masses(segment, frames[-1][0])) is not None:
        record["isotope_masses_amu"] = masses
    if role in {"observation", "boundary_observation"}:
        return record
    layer_output = re.search(r"ONIOM:|ONIOM\s*\(", segment, re.I)
    evidence = family_evidence
    if evidence is None and (role not in ("forward", "reverse") or layer_output):
        evidence = extract_family_evidence(segment)
    route = _route_text(segment)
    internal = (
        role in {"stationary", "transition_state", "reactant", "product", "vibration_link"}
        and re.match(r"(?i)\s*Link1:\s+Proceeding to internal job step number\s+\d+", segment)
        and re.search(r"(?i)\bGeom=AllCheck\s+Guess=TCheck\s+SCRF=Check\s+GenChk\b", route)
        and re.search(r"(?i)\bFreq\b", route)
    )
    if internal:
        route = _internal_optimization(previous, route, record)
        record["internal_frequency"] = True
    if role == "vibration_link":
        # IR provenance needs the generated route and all printed frames, not
        # a Gibbs energy or any claim that the geometry is a minimum.
        if not internal:
            raise ValueError("gaussian_generated_frequency_link_missing")
        return record
    if role in {"transition_state", "forward", "reverse"}:
        record.update(checkpoint_links(segment))
        if internal and "checkpoint" not in record:
            record.update(checkpoint_links(previous))
    if role == "transition_state" or (
        role in {"stationary", "optimization"} and re.search(r"(?i)\b(?:TS|QST[23])\b", route)
    ):
        review_saddle_forces(segment)
    if role in {"stationary", "frequency", "optimization"} and _CONSTRAINT_OPTIONS.search(route):
        record["geometry_constraints"] = True
    if role in ("optimization", "frequency"):
        if (
            not frames
            or evidence["irc_completion_count"]
            or re.search(r"ONIOM|\bIRC\b|ModRedundant", route, re.I)
        ):
            raise ValueError(role + "_molecular_geometry_unavailable")
        converged = "Optimization completed." in segment and "Stationary point found" in segment
        if role == "optimization":
            if not converged or not re.search(r"\bopt(?:[\s=(]|$)", route, re.I):
                raise ValueError("gaussian_optimized_reference_unavailable")
            if (energy := segment.rfind("SCF Done:")) >= 0:
                check_optimization_tail(frames, [header.start() for header in headers], energy)
            return {**record, "route": route}
        # G16 may repeat the stationarity message after its frequency table
        # even for an explicit Freq Geom=AllCheck step with no optimization.
        if (
            "Optimization completed." in segment.partition("Frequencies --")[0]
            or re.search(r"\bopt(?:[\s=(]|$)", route, re.I)
            or not re.search(r"\bfreq(?:[\s=(]|$)", route, re.I)
        ):
            raise ValueError("independent_gaussian_frequency_required")
    if role == "single_point":
        # Some correlated jobs print no SCF Done line. Even there the
        # geometry must precede the first electronic result, not follow it.
        before = segment[:headers[0].start()] if headers else ""
        if (
            not frames
            or re.search(r"(?m)^[ \t]*SCF Done:", before)
            or any(_TOTAL_ASSIGNMENT.match(line) for line in before.splitlines())
            or re.search(r"(?i)\b(?:opt|freq|irc|scan)\b", route)
            or evidence.get("counterpoise_detected")
            or "oniom_gridpoints" in evidence
            or re.search(r"ONIOM|Optimization completed", segment, re.I)
        ):
            raise ValueError("independent_molecular_single_point_required")
        # A post-SCF orientation can repeat the structure in another
        # coordinate system. It must not substitute a different geometry
        # for the last evaluated one. Correlated logs may omit SCF Done.
        scf = max((m.start() for m in re.finditer(
            rf"(?m)^[ \t]*SCF Done:[ \t]+E\([^)\r\n]+\)[ \t]+=[ \t]*{NUMBER}(?=\s|$)", segment,
        )), default=-1)
        if 0 <= scf < headers[-1].start():
            try:
                check_optimization_tail(frames, [header.start() for header in headers], scf)
            except ValueError as exc:
                raise ValueError("single_point_geometry_mismatch") from exc
        return {**record, "route": " ".join(re.findall(r"(?m)^\s*#.*$", segment))}
    if layer_output:
        models = set(re.findall(r"(?im)^\s*#.*?\b(oniom\([^()\n]+\))", segment))
        if len(models) != 1 or not evidence.get("oniom_layers_complete"):
            raise ValueError("oniom_model_or_layers_incomplete")
        record.update(energy_scope="oniom", layer_model=models.pop())
    if role in ("forward", "reverse"):
        if re.search(r"\bModRedundant\b|\bReadFreeze\b", route, re.I):
            raise ValueError(role + "_unconstrained_irc_required")
        directions = _printed_directions(segment, role)
        start, end, steps, points, closes_point = directions[role]
        selected = [(frame, header.start()) for frame, header in zip(frames, headers, strict=True)
                    if start <= header.start() < end]
        path_frames = [frame for frame, _ in selected]
        offsets = [offset for _, offset in selected]
        if closes_point:
            bounds = [bisect_left(offsets, step.start()) for step in steps]
            if bounds[0] == 0 or any(a == b for a, b in pairwise(bounds)):
                raise ValueError(role + "_point_geometry_missing")
            record["frames"] = [path_frames[bound - 1] for bound in bounds]
            record["points"] = points[1:]
        else:
            if not offsets or offsets[0] >= steps[0].start():
                first = next(iter(directions.values()))[2][0].start()
                if not path_frames or not re.search(r"\bGeom\s*=\s*AllCheck\b", route, re.I):
                    raise ValueError(role + "_point_geometry_missing")
                origin = _checkpoint_origin(segment[:first], path_frames[0][0], role)
                path_frames.insert(0, origin)
                offsets.insert(0, start)
                record["checkpoint_origin"] = True
            record["frames"] = printed_path_frames(
                path_frames, offsets, [step.end() for step in steps], end, role,
            )
            _corrected_path(segment, steps, end, record["frames"], role)
            record["points"] = points
        if len(directions) == 2:
            record["path_direction"] = role
    else:
        opt = 0 if role == "frequency" or internal else segment.rfind("Optimization completed.")
        if role != "frequency" and not internal and (
            opt < 0
            or "Stationary point found" not in segment[opt:]
            or evidence["irc_completion_count"]
        ):
            raise ValueError(role + "_stationary_point_missing")
        record["frequencies_cm1"], invalid = frequency_observations(segment[opt:])
        if invalid:
            raise ValueError("frequency_values_invalid_or_nonfinite")
    record["route"] = route
    if role in ("stationary", "frequency", "reactant", "product"):
        # A rounded/near-linear rotor can have a printed G but the wrong
        # rotational partition function. The geometry remains usable for IRC.
        if role in ("stationary", "frequency") and ROTATIONAL_OVERFLOW.search(segment):
            raise ValueError("gaussian_rotational_temperature_overflow")

        def one(pattern):
            matches = re.findall(pattern, segment, re.I)
            if len(matches) != 1:
                raise ValueError("gaussian_single_thermal_block_required")
            return finite_number(matches[0])

        if record.get("energy_scope") == "oniom" and role in ("reactant", "product"):
            total = evidence["oniom_extrapolated_energy_hartree"]
            record["electronic"] = total
            record["energy_evidence"] = {
                "value_hartree": total,
                "source": "ONIOM extrapolated energy",
                "count": 1,
            }
            return record
        thermal_patterns = (
            rf"Temperature\s+({NUMBER})\s+Kelvin",
            rf"Pressure\s+({NUMBER})\s+Atm",
            rf"Sum of electronic and thermal Free Energies\s*=\s*({NUMBER})(?=\s|$)",
        )
        thermal_matches = [re.findall(pattern, segment, re.I) for pattern in thermal_patterns]
        if thermal_metadata is None:
            thermal_metadata = parse_log_metadata(segment)
        invalid = set(thermal_metadata["invalid_thermal_fields"])
        if invalid - {"thermal_correction_enthalpy_hartree", "sum_electronic_thermal_enthalpy_hartree"}:
            raise ValueError("gaussian_invalid_thermal_record")
        if role in ("stationary", "frequency") or any(thermal_matches):
            if any(len(matches) != 1 for matches in thermal_matches):
                raise ValueError("gaussian_single_thermal_block_required")
            record.update(
                temperature=finite_number(thermal_matches[0][0]),
                pressure=finite_number(thermal_matches[1][0]),
                freeenergy=finite_number(thermal_matches[2][0]),
                rotational_symmetry_number=thermal_metadata.get("rotational_symmetry_number"),
            )
        enthalpies = re.findall(rf"(?im)^[ \t]*Sum of electronic and thermal Enthalpies\s*=\s*({NUMBER})[ \t\r]*$", segment)
        enthalpy_corrections = re.findall(
            rf"(?im)^[ \t]*Thermal correction to Enthalpy[ \t]*=[ \t]*({NUMBER})[ \t\r]*$", segment,
        )
        if len(enthalpies) == 1:
            record["enthalpy"] = float(re.sub(r"[dD]", "E", enthalpies[0]))
        elif len(enthalpies) > 1:
            record["enthalpy_reason"] = "ambiguous_printed_enthalpy"
        if len(enthalpy_corrections) == 1:
            record["printed_enthalpy_correction_hartree"] = float(
                re.sub(r"[dD]", "E", enthalpy_corrections[0]),
            )
        elif len(enthalpy_corrections) > 1:
            record.pop("enthalpy", None)
            record["enthalpy_reason"] = "ambiguous_printed_enthalpy_correction"
        if invalid:
            record.pop("enthalpy", None)
            record.pop("printed_enthalpy_correction_hartree", None)
            record["enthalpy_reason"] = "invalid_printed_enthalpy"
        energies = re.findall(r"(?m)^[ \t]*SCF Done:([^\r\n]*)", segment)
        if record.get("energy_scope") == "oniom":
            total = evidence["oniom_extrapolated_energy_hartree"]
            correction = one(r"Thermal correction to Gibbs Free Energy\s*=\s*([-\d.D+E]+)")
            if abs(total + correction - record["freeenergy"]) > 2e-6:
                raise ValueError("oniom_gibbs_reference_mismatch")
            record["electronic"] = total
            return record
        if not energies or re.search(r"EUMP2|CCSD\(|E\(CORR\)", segment, re.I):
            raise ValueError("gaussian_unambiguous_scf_reference_required")
        energy = re.match(rf"\s+E\([^)]+\)\s*=\s*({NUMBER})(?=\s|$)", energies[-1])
        if not energy:
            raise ValueError("gaussian_unambiguous_scf_reference_required")
        record["electronic"] = finite_number(energy[1])
        record["energy_evidence"] = {
            "value_hartree": record["electronic"],
            "source": "SCF Done",
            "count": len(energies),
        }
        record["frequency_evidence"] = {
            "count": len(record["frequencies_cm1"]),
            "unit": "cm^-1",
            "source": "Frequencies --",
        }
        corrections = re.findall(
            rf"(?im)^\s*Thermal correction to Gibbs Free Energy\s*=\s*({NUMBER})", segment
        )
        if corrections:
            if len(corrections) != 1:
                raise ValueError("gaussian_single_gibbs_correction_required")
            record["printed_gibbs_correction_hartree"] = float(re.sub(r"[dD]", "E", corrections[0]))
    return record


def render_continuation(record: dict[str, Any], role: str, settings: dict[str, Any]) -> dict[str, str]:
    from .toolkit import render_gaussian_input

    seed = continuation_seed(record, role, settings)
    model = settings["electronic_model"]
    method_basis = f"{model['method']}/{model['basis']}"
    source_route = re.sub(r"(?i)^\s*#(?:[pnt](?=\s))?\s*", "", record["route"]).strip()
    # Dropping Opt below also drops its option list. A constrained saddle
    # cannot be handed off as a free Cartesian IRC without a model review.
    if _CONSTRAINT_OPTIONS.search(source_route):
        raise ValueError("gaussian_irc_seed_constraints_require_review")
    source_route = re.sub(
        r"(?i)(?<!\S)(?:opt|freq|irc)(?:\s*=\s*(?:\([^()]*\)|[\w-]+))?(?!\S)",
        "", source_route,
    )
    chemistry = method_basis
    if role in {"forward", "reverse"} and record.get("checkpoint_origin"):
        # The regenerated endpoint has explicit Cartesian coordinates and a
        # fresh checkpoint. No restart data is carried into its optimization.
        source_route = re.sub(r"(?i)(?<!\S)(?:geom=allcheck|guess=read)(?!\S)", "", source_route)
    # SCF convergence belongs to this optimization level, not to the
    # correlated model or IRC. Removing just one exact token leaves duplicate,
    # contradictory and unsupported options for the strict comparison below.
    precision = ""
    if role == "optimization":
        source_route, changed = re.subn(r"(?i)(?<!\S)scf=tight(?!\S)", "", source_route, count=1)
        if changed:
            precision = " SCF=Tight"
    retained = []
    for token in source_route.split():
        if re.fullmatch(r"(?i)nosymm(?:etry)?|(?:temperature|pressure)=[0-9]+(?:\.[0-9]+)?", token):
            retained.append(token)
    if retained:
        chemistry += " " + " ".join(retained)
    if model["environment"] != "gas":
        solvent_model = model["solvation_model"].upper()
        if solvent_model not in {"PCM", "CPCM", "SMD"}:
            raise ValueError("gaussian_irc_seed_solvation_model_unsupported")
        chemistry += f" SCRF=({solvent_model},Solvent={model['environment']})"
    # Route keywords can be reordered, but additional options may affect the surface.
    if sorted(source_route.casefold().split()) != sorted(chemistry.casefold().split()):
        raise ValueError("gaussian_irc_seed_route_contains_additional_options")
    cores, memory = settings["nprocshared"], settings["memory"]
    if type(cores) is not int or not 1 <= cores <= 256 or not re.fullmatch(r"[1-9]\d*[KMGT]B", memory, re.I):
        raise ValueError("valid_gaussian_irc_resources_required")
    if role in {"optimization", "stationary_sp"}:
        from chem_compute_core.molecular_followup import (
            followup_model,
            optimized_candidate,
            solvent_hf_point,
        )

        high = followup_model(settings, {"MP2", "MP3", "MP4", "MP4(DQ)", "MP4(SDQ)", "MP4(SDTQ)", "CCSD", "CCSD(T)"})
        if role == "stationary_sp":
            if not high or record.get("geometry_constraints"):
                raise ValueError("unconstrained_stationary_sp_model_required")
            candidate = {"candidate_id": settings["title"]}
        elif settings.get("phase") == "frequency":
            if record.get("geometry_constraints"):
                raise ValueError("constrained_optimization_requires_review")
            candidate = {"candidate_id": settings["title"]}
        else:
            candidate = optimized_candidate(record, seed, settings)
            record["optimized_candidate"] = candidate
        if role == "optimization" and settings.get("followup_kind") == "nmr":
            return {"nmr": render_gaussian_input("nmr", {
                **seed, "route": f"#p {chemistry}{precision} NMR", "title": candidate["candidate_id"],
                "memory": memory, "nprocshared": cores,
            }).text}
        routes = {"frequency": f"#p {chemistry}{precision} Freq"}
        if high:
            target = f"{high['method']}/{high['basis']}" + chemistry[len(method_basis):]
            if "single_point_approximation" in settings:
                if solvent_hf_point(settings):
                    target += precision
                target += f" SCRF=(CPCM,Solvent={high['environment']})"
            routes["single_point"] = f"#p {target} SP"
        return {
            name: render_gaussian_input("freq" if name == "frequency" else "sp", {
                **seed, "route": route, "title": candidate["candidate_id"],
                "memory": memory, "nprocshared": cores,
            }).text
            for name, route in routes.items() if role == "optimization" or name == "single_point"
        }
    jobs = {}
    for direction, stem in settings["stems"].items():
        signed = settings["signed_seeds"][direction] if settings.get("phase") == "mode_seeds" else None
        coordinates = signed["coordinates"] if signed else seed["coordinates"]
        title = signed["candidate_id"] if signed else settings["title"]
        if role == "transition_state" and not signed:
            options = ["CalcFC", direction.title(), f"MaxPoints={settings['max_steps']}"]
            for name, keyword in (("gaussian_step_size", "StepSize"), ("gaussian_recalc", "ReCalcFC")):
                if name in settings:
                    if type(settings[name]) is not int or not settings[name]:
                        raise ValueError(name + "_nonzero_integer_required")
                    options.append(f"{keyword}={settings[name]}")
            job = "IRC=(" + ",".join(options) + ")"
        else:
            job = "Opt Freq"
        input_text = render_gaussian_input("irc" if job.startswith("IRC=") else "opt_freq", {
            **seed, "coordinates": coordinates, "route": f"#p {chemistry} {job}", "title": title,
            "checkpoint": f"{stem}.chk", "memory": memory, "nprocshared": cores,
        }).text
        jobs[direction] = input_text
    return jobs
