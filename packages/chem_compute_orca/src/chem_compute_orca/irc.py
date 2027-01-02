"""ORCA path and optimized endpoint output evidence."""

import itertools
import math
import re
from pathlib import Path

from ase.data import atomic_numbers
from chem_compute_core.molecular_irc import (
    check_optimization_tail,
    continuation_seed,
    printed_path_frames,
)

from .electronic_methods import NORMAL_END, RESULT_LINE, RUN_ERROR
from .inputs import printed_number
from .results import (
    IRC_CONVERGED,
    IRC_POINT,
    NUMBER,
    OPTIMIZATION_FAILURE,
    electronic_route,
    final_energy_records,
    labelled_thermal_blocks,
    negative_rotational_entropy,
    printed_state_values,
    printed_symmetry_number,
    printed_vibrations,
    thermal_at_temperature,
    thermal_records,
    thermal_reference_issue,
    without_credits,
)

_CONSTRAINTS = re.compile(
    r"^[ \t]*(?:\|[ \t]*\d+>[ \t]*)?(?:%geom[ \t]+)?Constraints\s*(?:$|\{)|"
    r"^[ \t]*Number of (?:active )?constraints\s*(?:[:=]|\.+)\s*[1-9]",
    re.I | re.M,
)


def render_continuation(record, role, settings, segment):
    from .inputs import conformer_input

    seed = continuation_seed(record, role, settings)
    if _CONSTRAINTS.search(segment):
        raise ValueError("orca_irc_seed_constraints_require_review")
    model = settings["electronic_model"]
    method_basis = f"{model['method']} {model['basis']}"
    if model["environment"] != "gas":
        if model["solvation_model"].upper() != "CPCM":
            raise ValueError("orca_irc_seed_solvation_model_unsupported")
        method_basis += f" CPCM({model['environment']})"
    task_words = {"opt", "optts", "freq", "anfreq", "numfreq", "irc", "noautostart"}
    # Geometry convergence is not a frequency or SP option. Keep TightSCF
    # only on the same-level follow-up, not on a different correlated model.
    independent_model = method_basis
    words = record["route"].casefold().split()
    if role == "optimization" and "tightopt" in words:
        if words.count("tightopt") != 1 or "opt" in words or "optts" in words:
            raise ValueError("orca_conflicting_optimization_keywords")
        task_words.add("tightopt")
    # Preserve explicit SCF accuracy while replacing only the job directives.
    if "tightscf" in words:
        method_basis += " TightSCF"
    model_words = [word for word in words if word not in task_words]
    if sorted(model_words) != sorted(method_basis.casefold().split()):
        raise ValueError("orca_irc_seed_route_contains_additional_options")
    echo = re.sub(r"(?m)^[ \t]*\|[ \t]*\d+>", "", segment)
    # The initial Hessian is specific to OptTS. Never discard constraints,
    # scans or other geometry settings when constructing path inputs.
    echo = re.sub(r"(?im)^[ \t]*%geom\s+Calc_Hess\s+true\s+end[ \t\r]*$", "", echo)
    echoed_blocks = set(re.findall(r"(?im)^[ \t]*%(\w+)", echo))
    if {name.casefold() for name in echoed_blocks} - {"pal", "maxcore", "irc"}:
        raise ValueError("orca_irc_seed_has_unhandled_input_blocks")
    if role in {"optimization", "stationary_sp"}:
        from chem_compute_core.molecular_followup import (
            followup_model,
            optimized_candidate,
            solvent_hf_point,
        )

        from .electronic_methods import CORRELATED_METHODS

        high = followup_model(settings, CORRELATED_METHODS)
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
            return {"nmr": conformer_input(
                {**seed, "candidate_id": candidate["candidate_id"]},
                {**settings, "keywords": f"{method_basis} NMR NoAutoStart"},
            )}
        routes = {"frequency": f"{method_basis} Freq NoAutoStart"}
        if high:
            base = independent_model if role == "optimization" and not solvent_hf_point(settings) else method_basis
            tail = base[len(f"{model['method']} {model['basis']}"):]
            if "single_point_approximation" in settings:
                tail += f" CPCM({high['environment']})"
            routes["single_point"] = f"{high['method']} {high['basis']}{tail} SP NoAutoStart"
        return {
            name: conformer_input({**seed, "candidate_id": candidate["candidate_id"]}, {**settings, "keywords": route})
            for name, route in routes.items() if role == "optimization" or name == "single_point"
        }
    jobs = {}
    for direction in settings["stems"]:
        signed = settings["signed_seeds"][direction] if settings.get("phase") == "mode_seeds" else None
        coordinates = signed["coordinates"] if signed else seed["coordinates"]
        title = signed["candidate_id"] if signed else settings["title"]
        if role == "transition_state" and not signed:
            orca_direction = "backward" if direction == "reverse" else direction
            irc = (
                f"%irc\n  Direction {orca_direction}\n"
                f"  InitHess calc_numfreq\n  MaxIter {settings['max_steps']}\nend\n"
            )
            keywords = f"{method_basis} IRC NoAutoStart"
        else:
            irc = ""
            keywords = f"{method_basis} Opt Freq NoAutoStart"
        text = conformer_input(
            {**seed, "coordinates": coordinates, "candidate_id": title},
            {**settings, "keywords": keywords},
        )
        jobs[direction] = text.replace("* xyz ", irc + "* xyz ", 1)
    return jobs

_LINE = re.compile(r"[^\r\n]*(?:\r?\n|\r|$)")
_DIRECTION = re.compile(
    r"(?im)^[ \t*=-]*(?:IRC[ \t]+(?:DIRECTION[ \t]*[:=]?[ \t]*)?"
    r"(FORWARD|REVERSE|BACKWARD)|(FORWARD|REVERSE|BACKWARD)[ \t]+IRC)"
    r"[ \t*=\r-]*$"
)
_ITERATION = re.compile(r"(?im)^[ \t]*(?:Iteration|Step)[ \t]+(\d+)\b")
_ITERATION_TABLE = re.compile(r"(?im)^[ \t]*Iteration[ \t]+E\(Eh\)[ \t]+dE\(kcal/mol\)")


def _path_section(segment, directions, role, termination, trajectory):
    labels = [(match[1] or match[2]).lower().replace("backward", "reverse") for match in directions]
    if len(labels) != len(set(labels)) or role not in labels:
        raise ValueError(role + "_incomplete_or_mixed_path")
    index = labels.index(role)
    start = directions[index].end() if index else 0
    end = directions[index + 1].start() if index + 1 < len(directions) else termination
    # A repeated point sequence before the first banner cannot be placed on either branch.
    if IRC_POINT.search(segment, 0, directions[0].start()):
        raise ValueError(role + "_incomplete_or_mixed_path")
    steps = list(IRC_POINT.finditer(segment, start, end))
    if not steps:
        steps = list(_ITERATION.finditer(segment, start, end))
        table = _ITERATION_TABLE.search(segment, directions[index].end(), end)
        if not steps and table:
            if not trajectory:
                raise ValueError(role + "_orca_trajectory_evidence_required")
            completions = list(IRC_CONVERGED.finditer(segment, table.end(), end))
            if len(completions) != 1:
                raise ValueError(role + "_incomplete_or_mixed_path")
            return 0, completions[0].start(), None, table.end()
    completions = list(IRC_CONVERGED.finditer(segment, start, end))
    points = [int(step[1]) for step in steps]
    if (
        len(points) < 2
        or points[0] not in (0, 1)
        or any(b != a + 1 for a, b in itertools.pairwise(points))
        or len(completions) != 1
        or completions[0].start() < steps[-1].end()
    ):
        raise ValueError(role + "_incomplete_or_mixed_path")
    return start, completions[0].start(), steps, points


def _direction_trajectory(segment, role, path, read_source):
    """Only load the expected sibling, never a path supplied by the log."""
    label, suffix = ("forward", "F") if role == "forward" else ("backward", "B")
    reported = re.findall(
        rf"(?im)^[ \t]*Storing {label} trajectory in[ \t]+\.+[ \t]+([^\r\n]+)", segment
    )
    if read_source is None or not reported:
        return None
    expected = Path(path).with_suffix("").name + f"_IRC_{suffix}_trj.xyz"
    if len(reported) != 1 or reported[0].strip() != expected:
        raise ValueError(role + "_trajectory_name_mismatch")
    sibling = str(Path(path).with_name(expected))
    try:
        raw, digest = read_source(sibling)
    except FileNotFoundError:
        return None
    return raw, dict(path=sibling, sha256=digest, bytes=len(raw))


def _table_frames(role, table, origin, trajectory):
    """ORCA 6.1 writes the displaced point 0, not the TS, as the first XYZ."""
    raw, source = trajectory
    lines = iter(raw.decode("utf-8").splitlines())
    numbers, _ = origin
    frames = [origin]
    iterations: list[dict[str, float | int]] = []
    stem = Path(source["path"]).name.removesuffix("_trj.xyz")
    for line in table.splitlines():
        fields = line.split()
        if not fields or not fields[0].isdecimal():
            continue
        if (
            len(fields) != 5 or int(fields[0]) != len(iterations)
            or not all(re.fullmatch(NUMBER, token) for token in fields[1:])
        ):
            raise ValueError(role + "_irc_iteration_table_invalid")
        energy, delta, max_abs, rms = map(printed_number, fields[1:])
        if not all(map(math.isfinite, (energy, delta, max_abs, rms))) or min(max_abs, rms) < 0:
            raise ValueError(role + "_irc_iteration_table_invalid")
        if next(lines, "").strip() != str(len(numbers)):
            raise ValueError(role + "_trajectory_frame_count_or_size_mismatch")
        title = next(lines, "").split()
        if len(title) != 6 or title[:5] != ["Coordinates", "from", "ORCA-job", stem, "E"]:
            raise ValueError(role + "_trajectory_source_mismatch")
        if not re.fullmatch(NUMBER, title[-1]):
            raise ValueError(role + "_trajectory_energy_mismatch")
        value = printed_number(title[-1])
        if not math.isfinite(value) or not math.isclose(value, energy, rel_tol=0, abs_tol=5.1e-7):
            raise ValueError(role + "_trajectory_energy_mismatch")
        coords = []
        for number in numbers:
            row = next(lines, "").split()
            if len(row) != 4 or atomic_numbers.get(row[0].capitalize()) != number:
                raise ValueError(role + "_trajectory_atom_order_mismatch")
            if not all(re.fullmatch(NUMBER, token) for token in row[1:]):
                raise ValueError(role + "_invalid_frame")
            xyz = list(map(printed_number, row[1:]))
            if not all(map(math.isfinite, xyz)):
                raise ValueError(role + "_invalid_frame")
            coords.append(xyz)
        frames.append((numbers, coords))
        # XYZ frame zero is displaced. The prepended TS is not an iteration
        # and must never receive this energy or be drawn as an observed point.
        iterations.append(dict(
            iteration=int(fields[0]), energy_hartree=energy, xyz_energy_hartree=value,
            xyz_frame_index=len(iterations), path_frame_index=len(frames) - 1,
        ))
    if len(iterations) < 2 or any(line.strip() for line in lines):
        raise ValueError(role + "_trajectory_frame_count_or_size_mismatch")
    return frames, {**source, "frame_count": len(iterations), "unit": "angstrom"}, iterations


def _printed_masses(segment, numbers):
    headers = list(
        re.finditer(r"(?m)^[ \t]*NO\s+LB\s+ZA\s+FRAG\s+MASS\s+X\s+Y\s+Z[ \t]*$", segment)
    )
    lines = re.compile(r"[^\r\n]*(?:\r?\n|$)")
    tables = []
    for header in headers:
        table = []
        first_row = segment.find("\n", header.end()) + 1
        if not first_row:
            return None
        for match in lines.finditer(segment, first_row):
            line = match[0]
            if not line.strip():
                break
            fields = line.split()
            if (
                len(fields) != 8
                or fields[0] != str(len(table))
                or atomic_numbers.get(fields[1].capitalize())
                != (numbers[len(table)] if len(table) < len(numbers) else None)
            ):
                return None
            if not re.fullmatch(NUMBER, fields[4]):
                return None
            table.append(float(re.sub(r"[dD]", "E", fields[4])))
        if len(table) != len(numbers):
            return None
        tables.append(table)
    return tables[0] if tables and all(table == tables[0] for table in tables) else None


ANGSTROM_TABLE = re.compile(r"(?im)^[ \t]*CARTESIAN COORDINATES \(ANGSTROEM\)[ \t\r]*$")


def printed_frame(segment: str, role: str, start: int, stop: int) -> tuple[list[int], list[list[float]]]:
    """Read one ordered Cartesian table bounded by its header and the next event."""
    nums, xyz = [], []
    lines = _LINE.finditer(segment, start, stop)
    next(lines, None)
    next(lines, None)
    for match in lines:
        line = match[0]
        if not line.strip():
            break
        fields = line.split()
        if len(fields) != 4:
            raise ValueError(role + "_invalid_cartesian_row")
        nums.append(atomic_numbers[fields[0].capitalize()])
        xyz.append(list(map(printed_number, fields[1:])))
    if not nums:
        raise ValueError(role + "_empty_cartesian_frame")
    return nums, xyz


def endpoint_record(segment, role, *, path=None, irc_source=None, thermal_temperature_k=None):
    inventory = role == "frequency_inventory"
    if inventory:
        role = "frequency"
    segment = without_credits(segment)
    if re.search(r"\bQM/?MM\b", segment, re.I):
        raise ValueError(role + "_orca_molecular_energy_scope_required")
    if role == "retry_origin":
        # Read only an explicit, unique TS frame before the first displaced
        # point. Neither a trajectory guess nor an accepted path endpoint.
        banners = list(_DIRECTION.finditer(segment))
        step = IRC_POINT.search(segment)
        if (len(banners) != 1 or not step or int(step[1]) != 1 or step.start() < banners[0].end()
                or _CONSTRAINTS.search(segment) or NORMAL_END.search(segment)):
            raise ValueError("review_interrupted_orca_irc_origin")
        direction = (banners[0][1] or banners[0][2]).lower().replace("backward", "reverse")
        headers = list(ANGSTROM_TABLE.finditer(segment, 0, step.start()))
        if len(headers) != 1:
            raise ValueError("unique_printed_irc_origin_required")
        state = []
        for label in ("Total Charge", "Multiplicity"):
            values = printed_state_values(segment, label, 1 if label == "Multiplicity" else None)
            if len(values) != 1:
                raise ValueError("irc_origin_state_missing_or_mixed")
            state.append(next(iter(values)))
        return dict(frames=[printed_frame(segment, role, headers[0].end(), step.start())],
                    state=state, route=electronic_route(segment), direction=direction)
    termination = NORMAL_END.search(segment)
    if role != "observation" and OPTIMIZATION_FAILURE.search(segment):
        raise ValueError("orca_optimization_not_converged")
    if termination is None or RUN_ERROR.search(segment) or re.search(r"NOT CONVERGED", segment, re.I):
        raise ValueError(role + "_orca_termination_or_layer_invalid")
    directions = list(_DIRECTION.finditer(segment, 0, termination.start()))
    if role not in {"observation", "boundary_observation"} and (
        RESULT_LINE.search(segment, termination.end())
        or re.search(r"(?im)^[ \t*-]*(?:IRC\b|ORCA TERMINATED NORMALLY|THERMOCHEMISTRY\b)",
                     segment[termination.end():])
    ):
        raise ValueError(role + "_orca_termination_or_layer_invalid")
    state = []
    for label in ("Total Charge", "Multiplicity"):
        values = printed_state_values(segment, label, 1 if label == "Multiplicity" else None)
        value = next(iter(values), None)
        if len(values) != 1 or value is None:
            raise ValueError(role + "_state_missing_or_mixed")
        state.append(value)
    frames = []
    headers = list(ANGSTROM_TABLE.finditer(segment))
    if role in ("forward", "reverse"):
        if _CONSTRAINTS.search(segment):
            raise ValueError(role + "_unconstrained_irc_required")
        trajectory = None
        if _ITERATION_TABLE.search(segment) and not IRC_POINT.search(segment):
            trajectory = _direction_trajectory(segment, role, path, irc_source)
        start, completion, steps, points = _path_section(segment, directions, role, termination.start(), trajectory)
        headers = [header for header in headers if start <= header.start() < completion]
    if role == "observation":
        headers = headers[-1:]
    elif role == "boundary_observation" and headers:
        # A later orientation may have been printed without a fresh SCF.
        last_scf = segment.rfind("SCF CONVERGED AFTER")
        evaluated = next((h for h in reversed(headers) if h.start() < last_scf), None)
        if evaluated is None:
            raise ValueError("scf_geometry_missing")
        headers = list(dict.fromkeys((headers[0], evaluated, headers[-1])))
        evaluated_index = headers.index(evaluated)
    for i, header in enumerate(headers):
        stop = headers[i + 1].start() if i + 1 < len(headers) else len(segment)
        frames.append(printed_frame(segment, role, header.end(), stop))
    record = {"frames": frames, "state": state}
    if frames and (masses := _printed_masses(segment, frames[-1][0])) is not None:
        record["isotope_masses_amu"] = masses
    if role in {"observation", "boundary_observation"}:
        if role == "boundary_observation" and frames:
            record["evaluated_frame"] = frames[evaluated_index]
        return record
    route = electronic_route(segment)
    if role == "single_point":
        before = segment[:headers[0].start()] if headers else ""
        if (
            not frames or "THE OPTIMIZATION HAS CONVERGED" in segment
            or next(final_energy_records(before), None)
            or re.search(r"(?im)^[ \t*]*SCF CONVERGED AFTER\b", before)
            or re.search(r"(?i)\b(?:(?:tight|loose|verytight)?opt(?:ts)?|(?:num|an)?freq|irc|scan)\b", route)
        ):
            raise ValueError("independent_molecular_single_point_required")
        return {**record, "route": route}
    if role in {"stationary", "frequency", "optimization"} and _CONSTRAINTS.search(segment):
        record["geometry_constraints"] = True
    if role in ("optimization", "frequency"):
        if (
            not frames
            or directions
            or re.search(r"RELAXED SURFACE SCAN|QM/?MM|COUNTERPOISE", segment, re.I)
        ):
            raise ValueError(role + "_molecular_geometry_unavailable")
        opt = "THE OPTIMIZATION HAS CONVERGED" in segment
        if role == "optimization":
            if not opt:
                raise ValueError("orca_optimized_reference_unavailable")
            energies = list(final_energy_records(segment))
            if energies:
                check_optimization_tail(frames, [header.start() for header in headers], energies[-1][0])
            return {**record, "route": route}
        if opt or not re.search(r"\b(?:freq|anfreq|numfreq)\b", route, re.I):
            raise ValueError("independent_orca_frequency_required")
    if role in ("forward", "reverse"):
        if steps is None:
            if len(frames) != 1:
                raise ValueError(role + "_orca_unique_ts_frame_required")
            record["frames"], record["trajectory"], record["irc_iterations"] = _table_frames(
                role, segment[points:completion], frames[0], trajectory,
            )
            record["points"] = list(range(record["trajectory"]["frame_count"]))
        else:
            record["frames"] = printed_path_frames(
                frames, [header.start() for header in headers], [step.end() for step in steps],
                completion, role,
            )
            record["points"] = points
        if len(directions) == 2:
            record["path_direction"] = role
    else:
        opt = 0 if role == "frequency" else segment.rfind("THE OPTIMIZATION HAS CONVERGED")
        if opt < 0 or directions:
            raise ValueError(role + "_stationary_point_missing")
        vibration_text = segment[opt:]
        if len(re.findall(r"(?m)^\s*VIBRATIONAL FREQUENCIES\s*$", vibration_text)) != 1:
            raise ValueError("orca_single_vibrational_block_required")
        record["frequencies_cm1"] = printed_vibrations(vibration_text)["vibfreqs"]
    record["route"] = route
    if inventory:
        # A minimum handoff may check common modes before a researcher
        # selects a specific thermal block. Do not return a Gibbs value.
        _, _, record["printed_temperatures_k"] = labelled_thermal_blocks(vibration_text)
        return record
    if role in ("stationary", "frequency", "reactant", "product"):
        # OptTS Calc_Hess can print a complete thermal analysis at the starting
        # structure too. Only the post-convergence block describes this endpoint.
        thermal = vibration_text
        if thermal_temperature_k is not None:
            thermal, record["thermal_block"] = thermal_at_temperature(vibration_text, thermal_temperature_k)
        if role in ("stationary", "frequency") and negative_rotational_entropy(thermal):
            raise ValueError("orca_negative_rotational_entropy")
        printed = {}
        for label, number, unit in thermal_records(thermal):
            printed.setdefault(label, []).append((number, unit))
        fields = {"temperature": "k", "pressure": "atm", "final gibbs free energy": "eh"}
        if role in ("stationary", "frequency") or fields.keys() & printed.keys():
            blocks = re.split(r"(?im)^[ \t]*THERMOCHEMISTRY\s+AT\b", thermal, maxsplit=2)
            if len(blocks) > 2 or any(
                len(printed.get(label, [])) != 1 or printed[label][0][1] != unit
                for label, unit in fields.items()
            ):
                raise ValueError("orca_single_thermal_block_required")
            record.update(
                temperature=printed["temperature"][0][0],
                pressure=printed["pressure"][0][0],
                freeenergy=printed["final gibbs free energy"][0][0],
                rotational_symmetry_number=printed_symmetry_number(blocks[-1]),
            )
        enthalpies = set(printed.get("total enthalpy", []))
        if len(enthalpies) == 1:
            enthalpy, unit = enthalpies.pop()
            if unit == "eh":
                record["enthalpy"] = enthalpy
            else:
                record["enthalpy_reason"] = "invalid_printed_enthalpy"
        elif enthalpies:
            record["enthalpy_reason"] = "ambiguous_printed_enthalpy"
        energies = list(final_energy_records(segment))
        if not energies or (final_energy := energies[-1][1]) is None:
            raise ValueError("orca_final_energy_missing")
        record["electronic"] = final_energy
        record["energy_evidence"] = {
            "value_hartree": record["electronic"],
            "source": "FINAL SINGLE POINT ENERGY",
            "count": len(energies),
        }
        record["frequency_evidence"] = {
            "count": len(record["frequencies_cm1"]),
            "unit": "cm^-1",
            "source": "VIBRATIONAL FREQUENCIES",
        }
        if reason := thermal_reference_issue(printed, final_energy):
            raise ValueError(reason)
        inner_energies = re.findall(
            rf"(?im)^[ \t]*Total thermal energy[ \t.]+({NUMBER})[ \t]+Eh\b", thermal,
        )
        enthalpy_corrections = re.findall(
            rf"(?im)^[ \t]*Thermal Enthalpy correction[ \t]+\.+[ \t]*({NUMBER})[ \t]+Eh\b",
            thermal,
        )
        if inner_energies and enthalpy_corrections:
            # ORCA 6.1 repeats the same inner energy in the enthalpy table.
            if len(set(inner_energies)) == len(enthalpy_corrections) == 1:
                inner, correction = (
                    float(re.sub(r"[dD]", "E", value))
                    for value in (inner_energies[0], enthalpy_corrections[0])
                )
                record["printed_enthalpy_correction_hartree"] = (inner - record["electronic"]) + correction
            else:
                record.pop("enthalpy", None)
                record["enthalpy_reason"] = "ambiguous_printed_enthalpy_correction"
        corrections = printed.get("g-e(el)")
        if corrections:
            if len(corrections) != 1:
                raise ValueError("orca_single_gibbs_correction_required")
            record["printed_gibbs_correction_hartree"] = corrections[0][0]
        record["quasi_rrho_printed"] = bool(
            re.search(
                r"quasi[- ]?rrho\s*(?:\.+|:)\s*(?:true|yes|on)|"
                r"^[ \t]*Vibrational entropy computed according to the QRRHO\b",
                thermal, re.I | re.M,
            )
        )
    return record
