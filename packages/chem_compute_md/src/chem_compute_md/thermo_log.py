"""Inspect completed LAMMPS thermo blocks separately across restarts."""

import numpy as np
from pymatgen.io.lammps.outputs import parse_lammps_log


def thermo_runs(path, column, expected_step):
    if path.stat().st_size > 32 * 1024**2:
        raise ValueError("LAMMPS log exceeds 32 MiB")
    with path.open() as stream:
        for line in stream:
            if "ERROR" in line or "Lost atoms" in line:
                raise ValueError("engine error or lost atoms")
    result = []
    for table in parse_lammps_log(str(path)):
        if table.empty or "Step" not in table or column not in table:
            raise ValueError("missing thermo data")
        values = table[column].to_numpy(dtype=float)
        steps = table.Step.to_numpy(dtype=float)
        if not np.isfinite([steps, values]).all() or np.any(np.diff(steps) <= 0):
            raise ValueError("nonfinite thermo or non-increasing steps")
        result.append(
            dict(
                start_step=float(steps[0]),
                end_step=float(steps[-1]),
                rows=len(values),
                mean=float(values.mean()),
                last=float(values[-1]),
            )
        )
    if not result or result[-1]["end_step"] != expected_step:
        raise ValueError("unexpected final thermo step")
    return result
