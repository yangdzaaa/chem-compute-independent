"""Build an observed step series from checked LAMMPS dump-stage thermo runs."""

from __future__ import annotations

import hashlib
import json
import math
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from chem_compute_core.runtime_support import JsonDict

from .online import analysis_times
from .sampling_diagnostics import sampling_diagnostics
from .thermo_log import _conversion, thermo_runs


def _digest(payload: object) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _sha(path: Path) -> str:
    if path.stat().st_size > 32 * 1024**2:
        raise ValueError("LAMMPS log exceeds 32 MiB")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def thermo_inputs(workdir: Path, plan: JsonDict, column: str) -> JsonDict | None:
    """Bind the collected log to the checked production steps; omit legacy plans."""
    if not plan.get("dynamics_stages") or column == "Time":
        return None
    native = plan["native"]
    stages = [r for r in plan["dynamics_stages"] if r["start_step"] >= native["first_step"]]
    if not stages or any("thermo_per_atom" not in r for r in stages):
        return None
    contract = dict(
        units=native["engine"].removeprefix("lammps_"),
        dt=float(native["dt"]),
        stage_steps=[native["first_step"], *(r["end_step"] for r in stages)],
        per_atom=[r["thermo_per_atom"] for r in stages],
        restart=plan["restart_input"],
        deck_sha256=plan["deck_sha256"],
        log_sha256=_sha(workdir / "log.lammps"),
    )
    return dict(
        path=str(workdir),
        column=column,
        lammps_production=dict(**contract, manifest_sha256=_digest(contract)),
    )


def summarize(
    sources: list[tuple[Path, JsonDict]],
    column: str,
    start_ps: float,
    destination: Path | None,
) -> JsonDict:
    if not math.isfinite(start_ps) or start_ps < 0 or column == "Time":
        raise ValueError("require a physical thermo observable and a nonnegative start time")
    if sum(path.stat().st_size for path, _ in sources) > 32 * 1024**2:
        raise ValueError("combined LAMMPS thermo logs exceed 32 MiB")
    primary = sources[0][1]
    dt, units = float(primary["dt"]), primary["units"]
    dt_ps = dt * _conversion("Time", units)[1]
    unit, factor = _conversion(column, units)
    basis = primary["per_atom"][0] if unit == "kJ/mol" else None
    chunks = []
    stages = []
    receipts = []
    boundary: tuple[int, float] | None = None
    for index, (path, receipt) in enumerate(sources):
        contract = dict(receipt)
        manifest = contract.pop("manifest_sha256")
        contract["dt"] = float(contract["dt"])
        if _digest(contract) != manifest or _sha(path) != contract["log_sha256"]:
            raise ValueError("LAMMPS project clock or log changed")
        if (
            dt != contract["dt"]
            or units != contract["units"]
            or (index and not contract["restart"])
        ):
            raise ValueError("require a common unit style, integrator dt and explicit restart")
        grid = contract["stage_steps"]
        count = len(grid) - 1
        if count != len(contract["per_atom"]) or (
            basis is not None and any(b != basis for b in contract["per_atom"])
        ):
            raise ValueError("inconsistent LAMMPS normalization across production stages")
        tables: list[Any] = []
        thermo_runs(path, column, grid[-1], units, tables=tables, dt=dt)
        if _sha(path) != contract["log_sha256"] or len(tables) < count:
            raise ValueError("LAMMPS production runs missing or changed")
        receipts.append(dict(**receipt, excluded_initial_blocks=len(tables) - count))
        for block, ((lo, hi), table) in enumerate(
            zip(pairwise(grid), tables[-count:], strict=True), len(tables) - count
        ):
            steps = table.Step.to_numpy(dtype=float)
            values = table[column].to_numpy(dtype=float)
            if hi > 2**53 or steps[0] != lo or steps[-1] != hi or lo >= hi:
                raise ValueError("LAMMPS thermo steps disagree with prepared production stages")
            times = analysis_times(steps.astype(np.int64), {"dt_ps": dt_ps}, relative=True)
            if "Time" in table and not np.allclose(
                table.Time.to_numpy(dtype=float) * _conversion("Time", units)[1],
                times,
                rtol=1e-7,
                atol=1e-10,
            ):
                raise ValueError("LAMMPS recorded Time disagrees with the project clock")
            if boundary is not None and (
                boundary[0] != lo or not np.isclose(values[0], boundary[1], rtol=1e-7, atol=1e-10)
            ):
                raise ValueError("inconsistent LAMMPS restart boundary step or value")
            offset = int(boundary is not None)
            stages.append(
                dict(
                    log=index,
                    block=block,
                    start_step=lo,
                    end_step=hi,
                    rows=len(values),
                    shared_boundary=bool(offset),
                    recorded_time_checked="Time" in table,
                    native_first=float(values[0]),
                )
            )
            chunks.append(
                np.column_stack((steps, times, values, np.full(len(values), len(stages) - 1)))[
                    offset:
                ]
            )
            boundary = hi, float(values[-1])
    raw = np.concatenate(chunks)
    steps = raw[:, 0].astype(np.int64)
    times, native = raw[:, 1], raw[:, 2]
    converted = native * factor
    if (
        not np.isfinite(converted).all()
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("nonfinite or unresolved LAMMPS time series")
    first = int(np.searchsorted(times, math.nextafter(start_ps, -math.inf)))
    if first == len(times):
        raise ValueError("start time excludes all LAMMPS production samples")
    values = converted[first:]
    delta = np.diff(steps[first:])
    uniform = bool(len(delta) and np.all(delta == delta[0]))
    manifest = _digest([receipts, column, first])
    result: JsonDict = dict(
        status="ok",
        column=column,
        unit=unit,
        dt_ps=dt_ps,
        factor=factor,
        energy_per_atom=basis,
        lammps_runs=receipts,
        stages=stages,
        manifest_sha256=manifest,
        duplicates_removed=len(stages) - 1,
        discarded_rows=first,
        requested_start_ps=start_ps,
        row_count=len(values),
        uniform_steps=uniform,
        step_range=[int(steps[first]), int(steps[-1])],
        time_range_ps=[float(times[first]), float(times[-1])],
        min=float(values.min()),
        max=float(values.max()),
        last=float(values[-1]),
        mean=float(values.mean()),
        sampling_diagnostics=sampling_diagnostics(
            np.column_stack((times[first:], values)),
            sample_count=len(values),
            source_sha256=manifest,
            metadata=dict(xaxis="Time (ps)", yaxis=unit),
            legends={0: column},
        )
        if uniform
        else dict(status="unavailable", reason="no_uniform_step_interval"),
        scope="Equal observed row weights in dump-covered runs only. Step zero is 0 ps. "
        "A shared step and matching selected value do not prove checkpoint continuity, "
        "stationarity or independent replicas. No interpolation or equilibration test.",
        scientific_qualification_passed=False,
    )
    if destination is not None:
        from .openmm_thermo_report import publish

        trace = dict(
            step=steps,
            time_ps=times,
            stage=raw[:, 3].astype(int),
            native_value=native,
            selected=np.arange(len(times)) >= first,
        )
        trace[column] = converted
        result["report"] = publish(destination, result, [trace])
    return result
