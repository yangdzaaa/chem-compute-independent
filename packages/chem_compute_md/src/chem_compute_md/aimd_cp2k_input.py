"""Read literal CP2K input metadata without invoking the CP2K preprocessor."""

import shlex

from .aimd_models import TrajectorySourceError

_TIMESTEP_FACTORS = {"fs": 1.0, "ps": 1000.0}
_MODE = {
    "MD": "md",
    "ENERGY": "single_point",
    "ENERGY_FORCE": "single_point",
    "GEO_OPT": "ionic_steps",
    "CELL_OPT": "ionic_steps",
}


def input_evidence(path):
    with path.open("rb") as stream:
        raw = stream.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024:
        raise ValueError("CP2K input exceeds the metadata inspection budget")
    values, sections, dependencies = {}, [], {}
    constraints, bias, thermostat = set(), set(), {}
    for line in raw.decode("utf-8").splitlines():
        if line.lstrip().startswith("@"):
            return dict(
                status="unresolved_preprocessor_directives",
                applicability="caller_can_supply_a_resolved_input_copy",
            )
        lexer = shlex.shlex(line, posix=True)
        lexer.commenters = "#!"
        lexer.whitespace_split = True
        tokens = list(lexer)
        if not tokens:
            continue
        tag, *args = tokens
        name = tag.upper()
        if name == "&END":
            if not sections or (args and args[0].upper() != sections[-1]):
                raise ValueError("CP2K input has an unmatched section ending")
            sections.pop()
        elif name.startswith("&"):
            sections.append(name[1:])
            if sections[:2] == ["MOTION", "CONSTRAINT"]:
                constraints.add("/".join(sections[2:]) or "CONSTRAINT")
            if sections[:3] == ["MOTION", "FREE_ENERGY", "METADYN"] or (
                sections[:2] == ["MOTION", "CONSTRAINT"] and sections[-1] == "RESTRAINT"
            ):
                bias.add("/".join(sections[1:]))
        elif sections == ["MOTION", "FREE_ENERGY", "METADYN"] and name == "USE_PLUMED":
            _set(values, name, args)
        elif sections[:3] == ["MOTION", "MD", "THERMOSTAT"]:
            thermostat.setdefault("kind", sections[-1])
            if name == "TIMECON":
                _set(thermostat, name, args)
        elif sections == ["GLOBAL"] and name in {"RUN_TYPE", "PROJECT", "PROJECT_NAME"}:
            _set(values, "RUN_TYPE" if name == "RUN_TYPE" else "PROJECT", args)
        elif sections == ["MOTION", "MD"] and name in {"TIMESTEP", "ENSEMBLE"}:
            _set(values, name, args)
        elif sections == ["FORCE_EVAL", "DFT"] and name in {
            "BASIS_SET_FILE_NAME", "POTENTIAL_FILE_NAME",
        }:
            if len(args) != 1:
                raise ValueError(f"invalid CP2K input {name}")
            dependencies[args[0]] = name.lower()
        elif sections == ["EXT_RESTART"] and name == "RESTART_FILE_NAME":
            _set(values, name, args)
            dependencies[args[0]] = "restart_file_name"
    if sections:
        raise ValueError("CP2K input has an unterminated section")
    timestep = values.get("TIMESTEP")
    dt = None
    if timestep:
        unit = timestep[0].strip("[]").casefold() if len(timestep) == 2 else "fs"
        dt = float(timestep[-1].replace("D", "E").replace("d", "e")) * _TIMESTEP_FACTORS.get(
            unit, 0
        )
        if not 0 < dt < float("inf"):
            raise ValueError("CP2K input TIMESTEP requires a positive finite value in fs or ps")
    return dict(
        status="literal_keywords",
        run_type=_first(values, "RUN_TYPE"),
        ensemble=_first(values, "ENSEMBLE"),
        project_name=(values.get("PROJECT") or [None])[0],
        timestep_fs=dt,
        sampling_declarations=dict(
            constraint_sections=sorted(constraints),
            bias_sections=sorted(bias),
            use_plumed=_first(values, "USE_PLUMED"),
            **({"thermostat": thermostat} if thermostat else {}),
        ),
        declared_dependencies=dependencies,
        output_identity="checked_only_against_available_native_time_and_run_type",
    )


def _set(values, name, args):
    if not args or len(args) > (2 if name in {"TIMESTEP", "TIMECON"} else 1):
        raise ValueError(f"invalid CP2K input {name}")
    prior = values.setdefault(name, args)
    if prior != args:
        raise ValueError(f"conflicting CP2K input {name}")


def _first(values, name):
    return values[name][0].upper() if name in values else None


def crosscheck_input(segment, evidence, frame):
    if evidence["status"] != "literal_keywords":
        return
    expected_mode = _MODE.get(evidence["run_type"])
    if expected_mode and frame.calculation_mode not in {"unknown", expected_mode}:
        raise TrajectorySourceError(
            "cp2k_input_mode_conflict",
            "CP2K input RUN_TYPE disagrees with native output",
            path=segment.input_path,
            step=frame.native_step,
        )
