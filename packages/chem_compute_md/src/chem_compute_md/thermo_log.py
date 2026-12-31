"""Inspect completed LAMMPS thermo blocks separately across restarts."""

import math
import re
from pathlib import Path
from typing import Any

# LAMMPS Error::one includes a rank, sometimes also tagged by the launcher.
# Match diagnostic lines, excluding echoed input, comments and variable names.
ENGINE_ERROR = re.compile(
    r"^[ \t]*(?:(?:\[\d+(?:,\d+)?\](?:<(?:stdout|stderr)>:)?|\d+:)[ \t]*)?"
    r"(?:ERROR\b|(?:WARNING(?: on proc \d+)?:[ \t]*)?Lost atoms\b)",
    re.MULTILINE,
)


def _conversion(column: str, style: str, *, periodic_3d: bool = False) -> tuple[str, float]:
    if style not in ("real", "metal"):
        raise ValueError("unsupported LAMMPS unit style")
    if column in ("TotEng", "PotEng", "KinEng", "E_pair", "E_mol"):
        return ("kJ/mol", 4.184 if style == "real" else 96.48533212331)
    if column in ("Volume", "Density"):
        if not periodic_3d:
            raise ValueError(
                "require a checked periodic 3D LAMMPS data project for Volume or Density"
            )
        # LAMMPS real and metal use angstrom^3 and g/cm^3 in three dimensions.
        return ("nm^3", 0.001) if column == "Volume" else ("kg/m^3", 1000.0)
    if column == "Press":
        return ("bar", 1.01325 if style == "real" else 1.0)
    if column == "Temp":
        return ("K", 1.0)
    if column == "Time":
        return ("ps", 0.001 if style == "real" else 1.0)
    raise ValueError("no unit conversion for this thermo column")


def thermo_runs(
    path: Path,
    column: str,
    expected_step: int,
    style: str | None = None,
    continuous: bool = False,
    *,
    periodic_3d: bool = False,
    production_blocks: int | None = None,
    tables: list[Any] | None = None,
    dt: float | None = None,
) -> list[dict[str, Any]]:
    import numpy as np
    from pymatgen.io.lammps.outputs import parse_lammps_log

    if path.stat().st_size > 32 * 1024**2:
        raise ValueError("LAMMPS log exceeds 32 MiB")
    # Some pymatgen versions intentionally drop an unfinished final block.
    # A previous run at the requested step must not certify a later restart.
    pending = False
    with path.open() as stream:
        for line in stream:
            if line.startswith(
                ("Memory usage per processor =", "Per MPI rank memory allocation (min/avg/max) =")
            ):
                if pending:
                    raise ValueError("incomplete LAMMPS thermo run before next block")
                pending = True
            elif line.startswith("Loop time of"):
                if not pending:
                    raise ValueError("unmatched LAMMPS thermo run end")
                pending = False
            words = line.split()
            if periodic_3d and words[:1] == ["dimension"] and words[1:2] != ["3"]:
                raise ValueError("LAMMPS dimension conflicts with project")
            if style and words[:1] == ["units"] and words[1:2] != [style]:
                raise ValueError("LAMMPS unit declaration conflicts with log")
            if (
                dt is not None
                and words[:1] == ["timestep"]
                and (len(words) < 2 or not math.isclose(float(words[1]), dt))
            ):
                raise ValueError("LAMMPS timestep conflicts with project clock")
            if ENGINE_ERROR.search(line):
                raise ValueError("engine error or lost atoms")
    if pending:
        raise ValueError("incomplete final LAMMPS thermo run")
    result: list[dict[str, Any]] = []
    blocks = parse_lammps_log(str(path))
    for index, table in enumerate(blocks):
        if table.empty or "Step" not in table:
            raise ValueError("missing thermo data")
        steps = table.Step.to_numpy(dtype=float)
        if not np.isfinite(steps).all() or np.any(np.diff(steps) <= 0):
            raise ValueError("nonfinite thermo or non-increasing steps")
        if not np.equal(steps, np.trunc(steps)).all():
            raise ValueError("non-integer thermo step")
        # Initial minimization / warm-up can use a different thermo_style.
        # Never skip a checked production block missing its requested field.
        if production_blocks and index < len(blocks) - production_blocks and column not in table:
            if tables is not None:
                tables.append(table)
            continue
        if column not in table:
            raise ValueError("missing thermo data")
        values = table[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("nonfinite thermo or non-increasing steps")
        extra: dict[str, Any] = {}
        if tables is not None:
            tables.append(table)
        if continuous and result:
            if steps[0] != result[-1]["end_step"] or not np.isclose(
                values[0], result[-1]["last"], rtol=1e-7, atol=1e-10
            ):
                raise ValueError("inconsistent restart boundary for " + column)
            extra["shared_boundary"] = True
        if style:
            unit, factor = _conversion(column, style, periodic_3d=periodic_3d)
            if column in ("Volume", "Density") and np.any(values <= 0):
                raise ValueError("require positive LAMMPS Volume or Density")
            extra["converted"] = dict(
                unit=unit,
                mean=float(values.mean() * factor),
                last=float(values[-1] * factor),
                factor=factor,
            )
        result.append(
            dict(
                start_step=float(steps[0]),
                end_step=float(steps[-1]),
                rows=len(values),
                **extra,
                mean=float(values.mean()),
                last=float(values[-1]),
            )
        )
    if not result or result[-1]["end_step"] != expected_step:
        raise ValueError("unexpected final thermo step")
    return result
