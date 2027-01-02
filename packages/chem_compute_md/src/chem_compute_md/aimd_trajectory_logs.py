"""Extract step-keyed electronic evidence from native MD logs."""

import math
import re

_SCALAR = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?)(?=\s|$)"
_CP_STEP = re.compile(r"^\s*(?:MD\| Step number\s+|STEP NUMBER\s*=\s*)(\d+)\s*$")
_CP_RUN_TYPE = re.compile(r"^\s*GLOBAL\|\s*Run type\s+(\w+)\s*$", re.I)
_CP_OPT_STEP = re.compile(r"^\s*OPTIMIZATION STEP:\s*(\d+)\s*$")
_CP2K_ENDED = re.compile(r"^(?:\*+\s+)*PROGRAM ENDED AT\s+\S")
_CP_OPT_END = re.compile(
    r"^\s*\*+\s*(?:GEOMETRY OPTIMIZATION (?:COMPLETED|NOT COMPLETED)|"
    r"MAXIMUM NUMBER OF OPTIMIZATION STEPS REACHED)\s*\*+\s*$"
)
_CP_POT = re.compile(
    r"^\s*(?:MD(?:_INI)?\| Potential energy \[hartree\]\s+|"
    r"(?:INITIAL )?POTENTIAL ENERGY\s*\[hartree\]\s*=\s*)" + _SCALAR
)
_CP_TIME = re.compile(r"^\s*(?:MD\| Time \[fs\]\s+|TIME \[fs\]\s*=\s*)" + _SCALAR)
_CP_FORCE_EVAL = re.compile(r"^\s*ENERGY\|\s+Total FORCE_EVAL\s*\(\s*QS\s*\)\s+energy\s+")
_CP_ENERGY_VALUE = re.compile(r"(?:\(a\.u\.\):|\[hartree\])\s*" + _SCALAR + r"\s*$")
_CP_FORCE_ROW = re.compile(
    r"^\s*(\d+)\s+\d+\s+([A-Z][a-z]?)\s+" + r"\s+".join([_SCALAR] * 3) + r"\s*$"
)
_CP_STRESS_HEADER = re.compile(r"^\s*(?:STRESS\|\s*)?(?:Analytical\s+)?stress tensor \[GPa\]", re.I)
_CP_STRESS_ROW = re.compile(
    r"^\s*(?:STRESS\|\s*)?([XYZ])\s+" + r"\s+".join([_SCALAR] * 3) + r"\s*$", re.I
)
_VASP_ITER = re.compile(r"\bIteration\s+(\d+)\s*\(\s*(\d+)\s*\)")
_VASP_RUN = re.compile(r"^\s*vasp\.\d")
_VASP_TOTEN = re.compile(r"^\s*free\s+energy\s+TOTEN\s*=\s*")
_VASP_ENERGY_VALUE = re.compile(_SCALAR + r"(?:\s+eV)?\s*$")
_VASP_STRESS_KBAR = re.compile(r"^\s*in\s+kB\s+" + r"\s+".join([_SCALAR] * 6) + r"\s*$")


def _native_float(value):
    result = float(value.replace("D", "E").replace("d", "e"))
    if not math.isfinite(result):
        raise ValueError("nonfinite native log value")
    return result


def _log_lines(path, cursor, growing):
    if cursor is None and not growing:
        with path.open(encoding="utf-8", newline="") as handle:
            for line in handle:
                yield line, 0, 0
        return
    with path.open("rb") as handle:
        offset = cursor.get("offset", 0) if cursor else 0
        handle.seek(offset)
        for raw in handle:
            if growing and not raw.endswith(b"\n"):
                break
            start, offset = offset, offset + len(raw)
            yield raw.decode("utf-8"), start, offset


def cp2k_optimization_termination(previous, line):
    """Native stop markers describe the run, not SCF success or any particular frame."""
    if previous == "multiple_runs" or not line.lstrip().startswith("*"):
        return previous
    marker = line.strip().strip("*").strip()
    if marker == "MAXIMUM NUMBER OF OPTIMIZATION STEPS REACHED":
        status = "step_limit"
    elif marker == "GEOMETRY OPTIMIZATION NOT COMPLETED":
        status = "not_completed"
    elif marker == "GEOMETRY OPTIMIZATION COMPLETED":
        status = "converged"
    else:
        return previous
    if previous in ("unverified", status):
        return status
    if {previous, status} == {"not_completed", "step_limit"}:
        return "step_limit"
    return "conflicting_markers"


def quickstep_initial_positions(path, symbols):
    """Read only a literal GEO_OPT startup prefix, never emit an XYZ or SCF frame."""
    from ase.data import atomic_numbers

    stage, positions = "global", []
    for line, _, _ in _log_lines(path, None, False):
        fields = line.split()
        if not fields:
            continue
        title = " ".join(fields)
        if _CP2K_ENDED.match(title) or "[ABORT]" in line or _CP_OPT_END.match(line):
            return None
        if match := _CP_RUN_TYPE.match(line):
            if stage != "global" or match[1].upper() != "GEO_OPT":
                return None
            stage = "coordinates"
        elif "ATOMIC COORDINATES IN" in title:
            if stage != "coordinates" or title != "MODULE QUICKSTEP: ATOMIC COORDINATES IN angstrom":
                return None
            stage = "header"
        elif stage == "header":
            if title != "Atom Kind Element X Y Z Z(eff) Mass":
                return None
            stage = "rows"
        elif stage == "rows" or (
            stage == "start" and len(fields) >= 3 and fields[0].isdecimal()
            and fields[1].isdecimal() and fields[2] in atomic_numbers
        ):
            index = len(positions)
            if (index >= len(symbols) or len(fields) != 9 or fields[0] != str(index + 1)
                    or not re.fullmatch(r"[1-9][0-9]*", fields[1]) or fields[2] != symbols[index]
                    or fields[3] != str(atomic_numbers.get(symbols[index], -1))):
                return None
            try:
                values = [_native_float(value) for value in fields[4:]]
            except ValueError:
                return None
            positions.append(values[:3])
            if len(positions) == len(symbols):
                stage = "start"
        elif "STARTING GEOMETRY OPTIMIZATION" in title:
            if stage != "start":
                return None
            stage = "scf"
        elif "SCF run NOT converged" in line:
            return None
        elif "SCF run converged" in line:
            if stage != "scf":
                return None
            stage = "energy"
        elif match := _CP_FORCE_EVAL.match(line):
            if stage != "energy" or not _CP_ENERGY_VALUE.match(line, match.end()):
                return None
            stage = "info"
        elif "Informations at step" in title:
            if stage != "info" or not re.fullmatch(r"-+ Informations at step *= *0 -+", title):
                return None
            stage = "numbered"
        elif match := _CP_OPT_STEP.match(line):
            return positions if stage == "numbered" and match[1] == "1" else None
    return None


def cp2k_log(path, initial_step, *, cursor=None, growing=False, audit=None):
    """Use a single QS evaluation whose energy independently agrees with the MD footer."""
    step, time, status, evaluation, forces, in_forces = None, None, None, None, [], False
    run_type = cursor.get("run_type") if cursor else None
    stress = {}
    reading_stress = False
    endpoint = None
    optimization_step = None
    optimization_evaluations = 0
    single_point = {"ENERGY", "ENERGY_FORCE"}
    for line, _, end in _log_lines(path, cursor, growing):
        if audit is not None and run_type == "GEO_OPT" and not growing:
            audit["cp2k_optimization_termination"] = cp2k_optimization_termination(
                audit["cp2k_optimization_termination"], line
            )
            if endpoint is not None:
                if _CP2K_ENDED.match(line.strip()):
                    endpoint["program_ended"] = True
                if "[ABORT]" in line:
                    endpoint["ambiguous"] = True
        if match := _CP_RUN_TYPE.match(line):
            if audit is not None and not growing and (
                match[1].upper() == "GEO_OPT" or "cp2k_optimization_termination" in audit
            ):
                audit["cp2k_optimization_termination"] = (
                    "unverified" if run_type is None else "multiple_runs"
                )
            new_type = match[1].upper()
            if run_type is not None and (run_type in single_point or new_type in single_point):
                raise ValueError("CP2K log contains multiple runs; split single-point outputs")
            run_type = new_type
            if run_type == "GEO_OPT" and audit is not None and not growing:
                endpoint = audit["cp2k_optimization_endpoint"] = dict(
                    last_numbered_step=None, program_ended=False, closed=False, ambiguous=False,
                    post_optimization_evaluations=0, post_optimization_energy_hartree=None,
                    post_optimization_scf=None,
                )
        elif run_type == "GEO_OPT" and not growing and (
            (marker := _CP_OPT_STEP.match(line)) or _CP_OPT_END.match(line)
        ):
            if endpoint is not None:
                if marker:
                    last = endpoint["last_numbered_step"]
                    if endpoint["closed"] or (last is not None and int(marker[1]) <= last):
                        endpoint["ambiguous"] = True
                    endpoint["last_numbered_step"] = int(marker[1])
                elif optimization_step is not None:
                    endpoint["closed"] = optimization_evaluations == 1 and status is None
                if endpoint["program_ended"]:
                    endpoint["ambiguous"] = True
            if optimization_step is not None and optimization_evaluations == 1:
                yield optimization_step, _cp2k_observation(
                    evaluation, forces, in_forces, stress, "ionic_steps"
                )
            # An SCF line without its own evaluation cannot certify the next step.
            status = None
            optimization_step = int(marker[1]) if marker else None
            optimization_evaluations = 0
            evaluation, forces, in_forces = None, [], False
            stress, reading_stress = {}, False
        elif match := _CP_STEP.match(line):
            step, time = int(match[1]), None
        elif match := _CP_TIME.match(line):
            time = _native_float(match[1])
        elif "SCF run NOT converged" in line:
            status = "failed"
        elif "SCF run converged" in line:
            status = "converged"
        elif match := _CP_FORCE_EVAL.match(line):
            if run_type in single_point and evaluation is not None:
                raise ValueError("multiple CP2K QS evaluations; split single-point outputs")
            value = _CP_ENERGY_VALUE.match(line, match.end())
            if value is None:
                raise ValueError("invalid CP2K QS evaluation energy")
            evaluation = (_native_float(value[1]), status or "unknown")
            if optimization_step is not None:
                optimization_evaluations += 1
            elif endpoint is not None and endpoint["closed"]:
                # CP2K can reevaluate the energy after the optimizer stops. This
                # evaluation has no step number and must never replace a frame.
                endpoint["post_optimization_evaluations"] += 1
                single = endpoint["post_optimization_evaluations"] == 1
                endpoint["post_optimization_energy_hartree"] = evaluation[0] if single else None
                endpoint["post_optimization_scf"] = evaluation[1] if single else None
                if endpoint["program_ended"]:
                    endpoint["ambiguous"] = True
            status, forces, in_forces = None, [], False
            stress, reading_stress = {}, False
        elif _CP_STRESS_HEADER.match(line):
            stress, reading_stress = {}, True
        elif reading_stress and (match := _CP_STRESS_ROW.match(line)):
            stress[match[1].lower()] = [_native_float(value) for value in match.groups()[1:]]
            reading_stress = len(stress) < 3
        elif line.lstrip().startswith("ATOMIC FORCES in [a.u.]"):
            in_forces = True
            forces = []
        elif line.lstrip().startswith("SUM OF ATOMIC FORCES"):
            in_forces = False
        elif in_forces and (match := _CP_FORCE_ROW.match(line)):
            forces.append((int(match[1]), match[2], [_native_float(v) for v in match.groups()[2:]]))
        elif match := _CP_POT.match(line):
            if "INITIAL" in line or "MD_INI|" in line:
                step = initial_step
            potential = _native_float(match[1])
            matches = evaluation is not None and abs(evaluation[0] - potential) <= 1e-7
            if step is not None:
                if cursor is not None:
                    cursor.update(offset=end, run_type=run_type)
                yield (
                    step,
                    dict(
                        time_fs=time,
                        potential_hartree=potential,
                        scf_status=evaluation[1] if matches else "unknown",
                        indexed_forces=forces if matches and not in_forces else [],
                        calculation_mode="md",
                        pressure_stress_gpa=[stress[key] for key in "xyz"]
                        if matches and len(stress) == 3
                        else None,
                    ),
                )
            step, evaluation, time, forces, in_forces = None, None, None, [], False
            stress, reading_stress = {}, False
    if not growing and run_type in single_point and evaluation is not None:
        if status is not None:
            raise ValueError("unfinished CP2K evaluation; split single-point outputs")
        yield (
            initial_step,
            _cp2k_observation(evaluation, forces, in_forces, stress, "single_point"),
        )


def _cp2k_observation(evaluation, forces, in_forces, stress, mode):
    return dict(
        time_fs=None,
        potential_hartree=evaluation[0],
        scf_status=evaluation[1],
        indexed_forces=forces if not in_forces else [],
        calculation_mode=mode,
        pressure_stress_gpa=[stress[key] for key in "xyz"] if len(stress) == 3 else None,
    )


def vasp_log(path, *, cursor=None, growing=False):
    """Bind the native EDIFF exit marker to the ionic step and final electronic TOTEN."""
    step, electronic_step, energy, converged = None, None, None, False
    malformed_energy = False
    force_rows = []
    force_state = "absent"
    stress_kbar = None

    def record():
        if malformed_energy:
            raise ValueError(f"invalid VASP final TOTEN at step {step}")
        return dict(
            energy_ev=energy,
            scf_status="converged" if converged else "unknown",
            position_force_rows=force_rows if force_state == "complete" else None,
            stress_kbar=stress_kbar,
        )

    for line, start, _ in _log_lines(path, cursor, growing):
        if step is not None and _VASP_RUN.match(line):
            raise ValueError("split concatenated VASP runs before trajectory ingest")
        if match := _VASP_ITER.search(line):
            current, substep = int(match[1]), int(match[2])
            if step is not None and current == step and substep <= electronic_step:
                raise ValueError("VASP electronic iterations reset; split restarted outputs")
            if step is not None and current != step:
                if cursor is not None:
                    cursor["offset"] = start
                yield step, record()
                force_rows, force_state = [], "absent"
                stress_kbar = None
            energy, converged, malformed_energy = None, False, False
            step, electronic_step = current, substep
        elif step is not None and "TOTAL-FORCE (eV/Angst)" in line:
            force_rows, force_state = [], "reading"
        elif force_state == "reading":
            stripped = line.strip()
            if stripped and set(stripped) == {"-"}:
                if force_rows:
                    force_state = "complete"
            elif len(stripped.split()) == 6:
                try:
                    force_rows.append([_native_float(value) for value in stripped.split()])
                except ValueError:
                    force_state = "invalid"
            elif stripped:
                force_state = "invalid"
        elif step is not None and "aborting loop because EDIFF is reached" in line:
            converged = True
        elif step is not None and (match := _VASP_TOTEN.match(line)):
            value = _VASP_ENERGY_VALUE.match(line, match.end())
            energy = _native_float(value[1]) if value else None
            malformed_energy = value is None
        elif step is not None and (match := _VASP_STRESS_KBAR.match(line)):
            xx, yy, zz, xy, yz, xz = map(_native_float, match.groups())
            stress_kbar = [xx, yy, zz, yz, xz, xy]
    if step is not None and not growing:
        yield step, record()
