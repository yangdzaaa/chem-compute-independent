"""Inspect completed LAMMPS thermo blocks separately across restarts."""

import hashlib
import math
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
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


_LIMIT = 32 * 1024**2


def _same_log(a: os.stat_result, b: os.stat_result) -> bool:
    # Some filesystems report no file index on open handles. Content is
    # bound by the private snapshot and the independent source digest.
    return (
        (not a.st_ino or not b.st_ino or os.path.samestat(a, b))
        and a.st_size == b.st_size
        and a.st_mtime_ns == b.st_mtime_ns
        and a.st_ctime_ns == b.st_ctime_ns
    )


def _snapshot(
    path: Path,
    snapshot: Path,
    before: os.stat_result,
    style: str | None,
    periodic_3d: bool,
    dt: float | None,
) -> str:
    """Capture exactly the original bytes inspected for errors and stage boundaries."""
    # Some pymatgen versions intentionally drop an unfinished final block.
    # A previous run at the requested step must not certify a later restart.
    pending = False
    digest = hashlib.sha256()
    consumed = 0
    with path.open("rb") as stream, snapshot.open("xb") as copy:
        if os.name == "posix":
            os.fchmod(copy.fileno(), 0o600)
        while raw := stream.readline(_LIMIT + 1):
            consumed += len(raw)
            if consumed > _LIMIT:
                raise ValueError("LAMMPS log exceeds 32 MiB")
            digest.update(raw)
            copy.write(raw)
            line = raw.decode("utf-8")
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
        if not _same_log(before, os.fstat(stream.fileno())) or consumed != before.st_size:
            raise ValueError("LAMMPS log changed during analysis")
    if pending:
        raise ValueError("incomplete final LAMMPS thermo run")
    return digest.hexdigest()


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
    expected_sha256: str | None = None,
    receipt: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    import numpy as np
    from pymatgen.io.lammps.outputs import parse_lammps_log

    before = path.stat()
    if before.st_size > _LIMIT:
        raise ValueError("LAMMPS log exceeds 32 MiB")
    # pymatgen opens a filename itself. Comparing just the original file's
    # pre/post digests misses substitutions restored before the final check.
    with TemporaryDirectory(prefix="chem-lammps-") as directory:
        snapshot = Path(directory) / "thermo.log"
        digest = _snapshot(path, snapshot, before, style, periodic_3d, dt)
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError("LAMMPS project clock or log changed")
        blocks = parse_lammps_log(str(snapshot))
    if not _same_log(before, path.stat()):
        raise ValueError("LAMMPS log changed during analysis")
    result: list[dict[str, Any]] = []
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
    if receipt is not None:
        receipt["sha256"] = digest
    return result
