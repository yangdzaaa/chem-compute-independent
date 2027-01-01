"""Prepare a staged LAMMPS input deck using the existing project execution service."""

from __future__ import annotations

import hashlib
import io
import math
import re
import stat
from pathlib import Path

from chem_compute_core.project_engine import NativeProjectEngine, project_source, resource_blockers
from chem_compute_core.runtime_support import quote_linux

from chem_compute_md.thermo_log import ENGINE_ERROR

# The bounded project profile interprets only a linear deck. Names are flat so
# the project service hashes and stages the same paths LAMMPS opens.
_SAFE_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,119}")
_PLAIN_COMMANDS = frozenset(
    {
        "units",
        "atom_style",
        "boundary",
        "mass",
        "neighbor",
        "neigh_modify",
        "bond_style",
        "angle_style",
        "dihedral_style",
        "improper_style",
        "special_bonds",
        "bond_coeff",
        "angle_coeff",
        "dihedral_coeff",
        "improper_coeff",
        "kspace_style",
        "kspace_modify",
        "pair_modify",
        "velocity",
        "thermo",
        "thermo_style",
        "thermo_modify",
        "timestep",
        "min_style",
        "minimize",
        "run",
        "group",
        "unfix",
        "undump",
    }
)
_PAIR_STYLES = {"lj/cut", "lj/cut/coul/cut", "lj/cut/coul/long", "coul/long", "coul/cut", "zero"}
_FIX_STYLES = {"nve", "nvt", "npt", "nph", "shake", "rigid", "setforce", "langevin"}
_INTEGRATORS = {"nve", "nvt", "npt", "nph", "rigid"}
_ASE_DATA_STYLES = {"atomic", "charge", "full", "angle", "bond", "molecular"}


def _filename(value):
    if not _SAFE_NAME.fullmatch(value) or ".." in value:
        raise ValueError("LAMMPS project files require flat basenames")
    return value


def _number(value):
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("nonfinite LAMMPS parameter")
    return parsed


def inspect_deck(deck, input_names, first_step=0):
    """Return a file and time-axis contract for one linear dynamics deck."""
    if len(deck) > 262_144 or type(first_step) is not int or first_step < 0:
        raise ValueError("invalid deck size or first step")
    if any(symbol in deck for symbol in ("$", "&", "\\", "\0", "'", '"')):
        raise ValueError("LAMMPS project decks use literal single-line commands")
    source = None
    restart_source = False
    state_outputs = {}
    trajectory = None
    dump_id = None
    dump_symbols = None
    columns = set()
    records_current = False
    stride = None
    timestep = None
    units = None
    atom_style = None
    pair_style = None
    kspace_style = None
    styles_at_input = set()
    declared_styles = set()
    boundary = None
    steps = 0
    minimized = False
    dump_start = None
    dump_closed = False
    fixes = {}
    stages = []
    norm = False
    for line in deck.splitlines():
        fields = line.split("#", 1)[0].split()
        if not fields:
            continue
        key, *args = fields
        if key in {"read_data", "read_restart"} and len(args) == 1:
            if source is not None:
                raise ValueError("provide exactly one LAMMPS initial structure or restart")
            source = _filename(args[0])
            if source not in input_names:
                raise ValueError(f"LAMMPS dependency was not staged: {source}")
            restart_source = key == "read_restart"
            styles_at_input = declared_styles.copy()
        elif key in {"write_restart", "write_data"} and len(args) == 1:
            if source is None or minimized:
                raise ValueError(
                    "state output requires initialized atoms and an explicit timestep after minimization"
                )
            state_outputs[_filename(args[0])] = dict(step=first_step + steps, command=key)
        elif key == "dump" and len(args) >= 10 and args[1:3] == ["all", "custom"]:
            if source is None or trajectory is not None:
                raise ValueError("provide one LAMMPS trajectory")
            stride = int(args[3])
            dump_id = args[0]
            trajectory = _filename(args[4])
            dump_start = first_step + steps
            columns = set(args[5:])
            records_current = {"q", "vx", "vy", "vz"} <= columns
            if (
                stride <= 0
                or len(columns) != len(args[5:])
                or not {"id", "type", "x", "y", "z"} <= columns
            ):
                raise ValueError("dump must include id type x y z and a positive interval")
        elif key == "dump_modify" and len(args) == 3 and args[1:] == ["sort", "id"]:
            if args[0] != dump_id or dump_closed:
                raise ValueError("dump_modify must name the active trajectory dump")
        elif key == "dump_modify" and len(args) >= 3 and args[1] == "element":
            from ase.data import atomic_numbers

            if (
                args[0] != dump_id
                or dump_closed
                or dump_symbols is not None
                or first_step + steps != dump_start
                or restart_source
                or "element" not in columns
                or any(not atomic_numbers.get(symbol) for symbol in args[2:])
            ):
                raise ValueError(
                    "declare dump_modify element once before sampling an element dump from read_data, using physical element symbols"
                )
            dump_symbols = args[2:]
        elif key == "pair_style" and args and args[0] in _PAIR_STYLES:
            pair_style = args[0]
            declared_styles.add(key)
            for value in args[1:]:
                _number(value)
        elif key == "pair_coeff" and len(args) >= 3:
            if any(value != "*" and not value.isdigit() for value in args[:2]):
                raise ValueError("pair_coeff requires literal atom types")
            for value in args[2:]:
                _number(value)
        elif key == "fix" and len(args) >= 3 and args[2] in _FIX_STYLES:
            fix_id, group, style = args[:3]
            if source is None:
                raise ValueError("define LAMMPS fixes after reading the simulation box")
            if fix_id in fixes and fixes[fix_id] != (group, style):
                raise ValueError("unfix before changing a LAMMPS fix's group or style")
            fixes[fix_id] = (group, style)
        elif (
            key == "reset_timestep"
            and args == [str(first_step)]
            and source
            and not steps
            and not trajectory
        ):
            minimized = False
        elif key in _PLAIN_COMMANDS:
            if key in ("atom_style", "units", "boundary") and source is not None:
                raise ValueError(f"{key} must be declared before LAMMPS data or restart input")
            if key == "atom_style":
                if atom_style is not None or not args:
                    raise ValueError("declare at most one LAMMPS atom_style before reading atoms")
                atom_style = " ".join(args)
            if key == "boundary":
                if len(args) != 3:
                    raise ValueError("LAMMPS boundary requires three dimensions")
                boundary = args
            if key == "kspace_style":
                kspace_style = args[0] if args else None
            if key in ("bond_style", "angle_style", "dihedral_style", "improper_style"):
                declared_styles.add(key)
            if key in ("run", "minimize"):
                if source is None:
                    raise ValueError("read LAMMPS inputs before minimizing or running")
                chosen_style = atom_style or "atomic"
                if (
                    not restart_source
                    and pair_style
                    and "coul/" in pair_style
                    and chosen_style in _ASE_DATA_STYLES - {"charge", "full"}
                ):
                    raise ValueError("LAMMPS Coulomb pair style requires per-atom charges")
                if pair_style and "coul/long" in pair_style and kspace_style in (None, "none"):
                    raise ValueError(
                        "LAMMPS long-range Coulomb requires kspace_style before dynamics"
                    )
            if key == "thermo_style":
                norm = False
            if key == "thermo_modify" and "norm" in args:
                for i, option in enumerate(args):
                    if option == "norm":
                        norm = args[i + 1 : i + 2] in (["yes"], ["on"], ["true"], ["1"])
            if key == "run":
                if len(args) != 1 or not args[0].isdigit() or not int(args[0]):
                    raise ValueError("LAMMPS run requires positive literal steps")
                if minimized:
                    raise ValueError("reset_timestep before defining the dump after minimization")
                if dump_closed:
                    raise ValueError("production dump must cover all steps after its declaration")
                if timestep is None:
                    raise ValueError("declare the integration timestep before the first run")
                integrators = [
                    dict(id=i, group=group, style=style)
                    for i, (group, style) in fixes.items()
                    if style in _INTEGRATORS
                ]
                if not integrators:
                    raise ValueError(
                        "LAMMPS dynamics requires an active time integration fix for each run"
                    )
                groups = [row["group"] for row in integrators]
                if len(set(groups)) != len(groups) or ("all" in groups and len(groups) > 1):
                    raise ValueError("LAMMPS integration groups overlap")
                start = first_step + steps
                steps += int(args[0])
                stages.append(
                    dict(
                        start_step=start,
                        thermo_per_atom=norm,
                        end_step=first_step + steps,
                        integrators=integrators,
                        group_coverage="all" if groups == ["all"] else "unverified",
                    )
                )
            if key == "undump":
                if dump_id is None or args != [dump_id] or dump_closed:
                    raise ValueError("undump must name the active trajectory dump")
                dump_closed = True
            if key == "unfix":
                if len(args) != 1 or args[0] not in fixes:
                    raise ValueError("unfix must name an active LAMMPS fix")
                del fixes[args[0]]
            if key == "minimize":
                if steps or trajectory:
                    raise ValueError("minimize before production and trajectory output")
                minimized = True
            if key == "units":
                if units is not None or args not in (["real"], ["metal"]):
                    raise ValueError("declare one real or metal unit style")
                units = args[0]
            if key == "timestep":
                if timestep is not None or len(args) != 1 or _number(args[0]) <= 0:
                    raise ValueError("declare one positive timestep")
                timestep = float(args[0])
        else:
            raise ValueError(f"unsupported LAMMPS project command: {key}")
    if not source or not trajectory or not units or not timestep or not steps:
        raise ValueError("LAMMPS project deck requires source, dump, units, timestep and run")
    if not restart_source and first_step:
        raise ValueError("fresh LAMMPS run starts at zero")
    last_step = first_step + steps
    if dump_start is None or last_step <= dump_start or dump_start % stride or last_step % stride:
        raise ValueError("first and last step must align with trajectory cadence")
    if trajectory in state_outputs:
        raise ValueError("LAMMPS trajectory and state output paths overlap")
    outputs = {*state_outputs, trajectory}
    if set(input_names) & (outputs | {"log.lammps", "stdout", "stderr"}):
        raise ValueError("LAMMPS input and output paths overlap")
    if not any(result["step"] == last_step for result in state_outputs.values()):
        raise ValueError("write a continuation checkpoint or data artifact at the final step")
    fingerprint = hashlib.sha256(deck.encode()).hexdigest()
    return {
        "deck_sha256": fingerprint,
        "source": source,
        "restart_input": restart_source,
        "atom_style": atom_style or (None if restart_source else "atomic"),
        "native_trajectory_compatible": ((boundary or ["p"] * 3) == ["p"] * 3)
        if not restart_source or boundary is not None
        else None,
        "pre_read_force_styles": sorted(styles_at_input),
        "last_step": last_step,
        "initial_step": first_step,
        "trajectory": trajectory,
        "records_current": records_current,
        **({"dump_type_symbols": dump_symbols} if dump_symbols else {}),
        "dynamics_stages": stages,
        "state_outputs": state_outputs,
        "outputs": ["log.lammps", *sorted(outputs), "stdout", "stderr"],
        "native": {
            "engine": f"lammps_{units}",
            "dt": timestep,
            "step_interval": stride,
            "first_step": dump_start,
        },
    }


def inspect_lammps_data(content, protocol):
    """Validate the declared LAMMPS data form using the ASE structured reader."""
    import numpy as np
    from ase.io.lammpsdata import read_lammps_data

    style = protocol["atom_style"]
    if protocol["restart_input"]:
        raise ValueError("LAMMPS read_restart requires binary restart evidence, not data text")
    if style not in _ASE_DATA_STYLES:
        if protocol.get("dump_type_symbols"):
            raise ValueError("dump_modify element requires a checked data atom style")
        return dict(status="unassessed", reason="atom_style outside the local data reader")
    text = content.decode()
    body = text.partition("\n")[2]
    required = re.search(r"^\s*(\d+)\s+atoms\s*(?:#.*)?$", body, re.M)
    declared = re.search(r"^\s*(\d+)\s+atom types\s*(?:#.*)?$", body, re.M)
    if not required or not declared or not 1 <= int(required[1]) <= body.count("\n") + 1:
        raise ValueError("LAMMPS data atom count or declared types missing or truncated")
    if protocol.get("dump_type_symbols") and len(protocol["dump_type_symbols"]) != int(declared[1]):
        raise ValueError("dump_modify element requires one symbol per declared atom type")
    for section, style_command in (
        ("Pair(?:IJ)?", "pair_style"),
        ("Bond", "bond_style"),
        ("Angle", "angle_style"),
        ("Dihedral", "dihedral_style"),
        ("Improper", "improper_style"),
    ):
        if (
            re.search(rf"^\s*{section} Coeffs\s*(?:#.*)?$", body, re.M)
            and style_command not in protocol["pre_read_force_styles"]
        ):
            raise ValueError(
                f"LAMMPS data has {section.replace('(?:IJ)?', '')} Coeffs before {style_command}"
            )
    try:
        atoms = read_lammps_data(
            io.StringIO(text),
            atom_style=style,
            read_image_flags=False,
            units=protocol["native"]["engine"].removeprefix("lammps_"),
        )
    except (AttributeError, IndexError, KeyError, RuntimeError, StopIteration, ValueError) as exc:
        raise ValueError(
            f"LAMMPS data does not match the declared {style} topology: {exc}"
        ) from exc
    ids, types = atoms.arrays["id"], atoms.arrays["type"]
    if len(ids) != int(required[1]) or np.any(ids <= 0) or len(np.unique(ids)) != len(ids):
        raise ValueError("LAMMPS data has invalid or duplicate atom IDs")
    if protocol.get("dump_type_symbols") and np.any(types <= 0):
        raise ValueError("dump_modify element requires positive data atom types")
    if np.any(types < 0) or types.max(initial=0) > int(declared[1]):
        raise ValueError("LAMMPS data references an undeclared atom type")
    if (
        not np.isfinite(atoms.positions).all()
        or not np.isfinite(atoms.cell).all()
        or atoms.cell.volume <= 0
    ):
        raise ValueError("LAMMPS data contains nonfinite positions or invalid box")
    charges = atoms.arrays.get("initial_charges")
    if charges is not None and not np.isfinite(charges).all():
        raise ValueError("LAMMPS data contains nonfinite atom charges")
    if "masses" in atoms.arrays and (
        not np.isfinite(atoms.arrays["masses"]).all() or np.any(atoms.arrays["masses"] <= 0)
    ):
        raise ValueError("LAMMPS data contains invalid masses")
    from chem_compute_md.lammps_current import fixed_charge_digest
    from chem_compute_md.trajectory_sources import lammps_id_type_sha256

    order = np.argsort(ids)
    return dict(
        status="parsed",
        id_type_sha256=lammps_id_type_sha256(ids[order].tolist(), types[order].tolist())
        if np.all(types > 0)
        else None,
        prepared_fixed_charge_sha256=fixed_charge_digest(
            zip(ids[order], types[order], strict=True), charges[order]
        )
        if charges is not None and np.all(types > 0) and np.any(charges)
        else None,
        sha256=hashlib.sha256(content).hexdigest(),
        atoms=len(ids),
        distinct_types=len(np.unique(types)) if np.all(types > 0) else None,
        declared_atom_types=int(declared[1]),
        cell_nm=(np.asarray(atoms.cell) / 10).tolist(),
        net_charge_e=math.fsum(charges) if charges is not None else None,
        bond_records=sum(
            len(row.split(",")) for row in atoms.arrays.get("bonds", []) if row != "_"
        ),
    )


class LammpsProjectEngine(NativeProjectEngine):
    engine_id = "md"
    adapter_version = "chem.compute.md.lammps.linear.v1"

    def call(self, action, arguments):
        if action == "submit":
            check = (arguments.get("_project_preparation_plan") or {}).get("check") or {}
            prepared = check.get("lammps_observations", {}).get("initial_step")
            requested = arguments["parameters"]["lammps_protocol"].get("first_step", 0)
            if prepared is not None and requested != prepared:
                return {
                    "status": "blocked",
                    "blockers": ["lammps_restart_step_changed_check_stale"],
                }
        return super().call(action, arguments)

    def sources(self, arguments):
        path = project_source(arguments, arguments.get("input_path") or arguments["input_file"])
        result = {_filename(path.name): path}
        for name in arguments.get("input_paths") or []:
            input_path = project_source(arguments, name)
            basename = _filename(input_path.name)
            if basename in result:
                raise ValueError("LAMMPS input basename conflict")
            result[basename] = input_path
        return result

    def check(self, contents, arguments):
        name = Path(arguments.get("input_file") or arguments["input_path"]).name
        options = arguments["parameters"]["lammps_protocol"]
        observations = inspect_deck(contents[name].decode(), contents, options.get("first_step", 0))
        observations["input_data"] = (
            dict(status="unassessed", reason="binary restart not parsed")
            if observations["restart_input"]
            else inspect_lammps_data(contents[observations["source"]], observations)
        )
        blockers = resource_blockers(arguments)
        return {
            "blockers": [],
            "configuration_blockers": blockers,
            "can_submit": not blockers,
            "input_file": name,
            "engine_adapter_version": self.adapter_version,
            "lammps_observations": observations,
            "slurm_script_sha256": hashlib.sha256(self.script(arguments).encode()).hexdigest()
            if not blockers
            else None,
        }

    def _observations(self, arguments):
        check = (arguments.get("_project_preparation_plan") or {}).get("check") or {}
        observations = check.get("lammps_observations")
        if observations is None:
            raise ValueError("checked LAMMPS preparation is required")
        return observations

    def script(self, arguments):
        name = _filename(Path(arguments.get("input_file") or arguments["input_path"]).name)
        resources = arguments["resources"]
        module = str(arguments.get("module") or "LAMMPS/2Jul2021")
        executable = str(arguments.get("executable") or "lmp")
        return (
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    f"#SBATCH --job-name={arguments.get('job_name') or Path(name).stem}",
                    f"#SBATCH --partition={resources['partition']}",
                    f"#SBATCH --nodes={resources['nodes']}",
                    *(["#SBATCH --exclusive"] if resources.get("exclusive") is True else []),
                    f"#SBATCH --ntasks={resources['ntasks']}",
                    f"#SBATCH --time={resources['walltime']}",
                    f"#SBATCH --mem={resources['mem']}",
                    "#SBATCH --output=stdout",
                    "#SBATCH --error=stderr",
                    "set -euo pipefail",
                    f"module load {quote_linux(module)}",
                    f"srun {quote_linux(executable)} -in {quote_linux(name)} -log log.lammps",
                ]
            )
            + "\n"
        )

    def output_names(self, arguments):
        return self._observations(arguments)["outputs"]

    def log_names(self, arguments):
        return ["log.lammps", "stdout", "stderr"]

    def parse(self, workdir, arguments):
        from chem_compute_md.thermo_log import thermo_runs

        observation = self._observations(arguments)
        options = arguments["parameters"]["lammps_protocol"]
        column = options.get("thermo_column", "Temp")
        style = observation["native"]["engine"].removeprefix("lammps_")
        # A rank may abort after the final thermo row, writing only to the screen.
        for name in self.log_names(arguments):
            path = workdir / name
            try:
                info = path.lstat()
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(info.st_mode) or info.st_size > 32 * 1024**2:
                raise ValueError(f"expected a regular LAMMPS {name} of at most 32 MiB")
            if name == "log.lammps":
                continue  # thermo_runs checks this log alongside units and final step.
            with path.open(errors="replace") as stream:
                if any(ENGINE_ERROR.search(line) for line in stream):
                    raise ValueError(f"engine error or lost atoms in {name}")
        from chem_compute_md.lammps_thermo import production_contract, thermo_inputs

        contract = production_contract(observation, column)
        receipt: dict[str, str] = {}
        runs = thermo_runs(
            workdir / "log.lammps",
            column,
            observation["last_step"],
            style,
            periodic_3d=bool(contract and contract["periodic_3d"]),
            production_blocks=len(contract["per_atom"]) if contract else None,
            receipt=receipt,
        )
        handoff = thermo_inputs(workdir, observation, column)
        if handoff and handoff["lammps_production"]["log_sha256"] != receipt["sha256"]:
            raise ValueError("LAMMPS log changed during analysis")
        trajectory = workdir / observation["trajectory"]
        trace = dict(
            trajectory=str(trajectory),
            native=observation["native"],
            expected_last_step=observation["last_step"],
        )
        # Only suggest a current read, not a conductivity result. The transport
        # entry point checks the actual charges, IDs, box and clock before use.
        data = observation.get("input_data", {})
        analysis_inputs = {}
        available = (
            observation.get("native_trajectory_compatible")
            and data.get("status") == "parsed"
            and trajectory.is_file()
            and not trajectory.is_symlink()
        )
        if available and observation.get("dump_type_symbols") and data.get("id_type_sha256"):
            analysis_inputs["interface_inputs"] = dict(
                paths=[str(trajectory)],
                native=dict(
                    **trace["native"],
                    order_from_dump=True,
                    type_symbols=observation["dump_type_symbols"],
                    expected_id_type_sha256=data["id_type_sha256"],
                ),
                expected_last_step=trace["expected_last_step"],
            )
        if (
            available
            and observation.get("records_current")
            and data.get("net_charge_e") is not None
            and abs(data["net_charge_e"]) <= 1e-6
            and handoff
            and handoff["lammps_production"]["fixed_cell"]
        ):
            analysis_inputs["lammps_current"] = dict(**trace, particles=data["atoms"])
            if data.get("prepared_fixed_charge_sha256"):
                analysis_inputs["lammps_current"]["prepared_fixed_charge_sha256"] = data[
                    "prepared_fixed_charge_sha256"
                ]
        return {
            "status": "ok",
            "output_parsed": True,
            "parser_contract": "chem.compute.md.lammps.thermo.v1",
            "column": column,
            "native_units": style,
            "runs": runs,
            **({"thermo_inputs": handoff} if handoff else {}),
            **trace,
            **analysis_inputs,
        }

    def progress(self, logs, arguments):
        errors = [row.get("name") for row in logs if ENGINE_ERROR.search(row.get("text", ""))]
        return {
            "status": "engine_error" if errors else "observed",
            "error_logs": errors,
            "qualification": "check the final thermo step and trajectory before analysis",
        }
