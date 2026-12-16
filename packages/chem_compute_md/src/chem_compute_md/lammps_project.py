"""Prepare a staged LAMMPS input deck using the existing project execution service."""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

from chem_compute_core.project_engine import NativeProjectEngine, project_source, resource_blockers
from chem_compute_core.runtime_support import quote_linux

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
    outputs = set()
    trajectory = None
    stride = None
    timestep = None
    units = None
    steps = 0
    minimized = False
    dump_start = None
    dump_closed = False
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
        elif key in {"write_restart", "write_data"} and len(args) == 1:
            outputs.add(_filename(args[0]))
        elif key == "dump" and len(args) >= 10 and args[1:3] == ["all", "custom"]:
            if trajectory is not None:
                raise ValueError("provide one LAMMPS trajectory")
            stride = int(args[3])
            trajectory = _filename(args[4])
            dump_start = first_step + steps
            columns = set(args[5:])
            if stride <= 0 or not {"id", "type", "x", "y", "z"} <= columns:
                raise ValueError("dump must include id type x y z and a positive interval")
            outputs.add(trajectory)
        elif key == "dump_modify" and len(args) == 3 and args[1:] == ["sort", "id"]:
            continue
        elif key == "pair_style" and args and args[0] in _PAIR_STYLES:
            for value in args[1:]:
                _number(value)
        elif key == "pair_coeff" and len(args) >= 3:
            if any(value != "*" and not value.isdigit() for value in args[:2]):
                raise ValueError("pair_coeff requires literal atom types")
            for value in args[2:]:
                _number(value)
        elif key == "fix" and len(args) >= 3 and args[2] in _FIX_STYLES:
            continue
        elif key == "reset_timestep" and args == [str(first_step)] and not steps and not trajectory:
            minimized = False
        elif key in _PLAIN_COMMANDS:
            if key == "run":
                if len(args) != 1 or not args[0].isdigit() or not int(args[0]):
                    raise ValueError("LAMMPS run requires positive literal steps")
                if minimized:
                    raise ValueError("reset_timestep before defining the dump after minimization")
                if dump_closed:
                    raise ValueError("production dump must cover all steps after its declaration")
                steps += int(args[0])
            if key == "undump":
                dump_closed = True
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
    if set(input_names) & (outputs | {"log.lammps", "stdout", "stderr"}):
        raise ValueError("LAMMPS input and output paths overlap")
    if not any(name != trajectory for name in outputs):
        raise ValueError("write a continuation checkpoint or final data artifact")
    fingerprint = hashlib.sha256(deck.encode()).hexdigest()
    return {
        "deck_sha256": fingerprint,
        "source": source,
        "restart_input": restart_source,
        "last_step": last_step,
        "initial_step": first_step,
        "trajectory": trajectory,
        "outputs": ["log.lammps", *sorted(outputs), "stdout", "stderr"],
        "native": {
            "engine": f"lammps_{units}",
            "dt": timestep,
            "step_interval": stride,
            "first_step": dump_start,
        },
    }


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
        runs = thermo_runs(workdir / "log.lammps", column, observation["last_step"], style)
        return {
            "status": "ok",
            "output_parsed": True,
            "parser_contract": "chem.compute.md.lammps.thermo.v1",
            "column": column,
            "native_units": style,
            "runs": runs,
            "trajectory": str(workdir / observation["trajectory"]),
            "native": observation["native"],
            "expected_last_step": observation["last_step"],
        }

    def progress(self, logs, arguments):
        errors = [
            row.get("name")
            for row in logs
            if re.search(r"^ERROR:|Lost atoms", row.get("text", ""), re.M)
        ]
        return {
            "status": "engine_error" if errors else "observed",
            "error_logs": errors,
            "qualification": "check the final thermo step and trajectory before analysis",
        }
