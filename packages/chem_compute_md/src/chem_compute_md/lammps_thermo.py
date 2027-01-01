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
from numpy.typing import NDArray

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


def production_contract(plan: JsonDict, column: str) -> JsonDict | None:
    """Describe the prepared dynamics stages before reading any measured data."""
    if not plan.get("dynamics_stages") or column == "Time":
        return None
    native = plan["native"]
    stages = [r for r in plan["dynamics_stages"] if r["start_step"] >= native["first_step"]]
    if not stages or any("thermo_per_atom" not in r for r in stages):
        return None
    return dict(
        units=native["engine"].removeprefix("lammps_"),
        dt=float(native["dt"]),
        stage_steps=[native["first_step"], *(r["end_step"] for r in stages)],
        per_atom=[r["thermo_per_atom"] for r in stages],
        restart=plan["restart_input"],
        # The supported read_data deck excludes dimension overrides. A binary
        # restart, however, restores its own dimensionality and boundaries.
        periodic_3d=not plan["restart_input"] and plan.get("native_trajectory_compatible") is True,
        fixed_cell=all(
            fix["style"] not in ("npt", "nph") for stage in stages for fix in stage["integrators"]
        ),
        deck_sha256=plan["deck_sha256"],
    )


def thermo_inputs(workdir: Path, plan: JsonDict, column: str) -> JsonDict | None:
    """Bind the collected log to the checked production steps; omit legacy plans."""
    contract = production_contract(plan, column)
    if contract is None:
        return None
    contract["log_sha256"] = _sha(workdir / "log.lammps")
    return dict(
        path=str(workdir),
        column=column,
        lammps_production=dict(**contract, manifest_sha256=_digest(contract)),
    )


def _observations(
    sources: list[tuple[Path, JsonDict]],
    column: str,
    start_ps: float,
    extra: tuple[str, ...] = (),
) -> tuple[JsonDict, NDArray[np.float64]]:
    """Join checked stage endpoints once for a scalar or synchronous tensor."""
    if not math.isfinite(start_ps) or start_ps < 0 or column == "Time":
        raise ValueError("require a physical thermo observable and a nonnegative start time")
    if sum(path.stat().st_size for path, _ in sources) > 32 * 1024**2:
        raise ValueError("combined LAMMPS thermo logs exceed 32 MiB")
    primary = sources[0][1]
    dt, units = float(primary["dt"]), primary["units"]
    dt_ps = dt * _conversion("Time", units)[1]
    periodic_3d = all(r.get("periodic_3d") is True and not r["restart"] for _, r in sources)
    unit, factor = _conversion(column, units, periodic_3d=periodic_3d)
    basis = primary["per_atom"][0] if unit == "kJ/mol" else None
    chunks = []
    stages = []
    receipts = []
    boundary: tuple[int, NDArray[np.float64]] | None = None
    for index, (path, receipt) in enumerate(sources):
        contract = dict(receipt)
        manifest = contract.pop("manifest_sha256")
        contract["dt"] = float(contract["dt"])
        if _digest(contract) != manifest:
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
        try:
            thermo_runs(
                path,
                column,
                grid[-1],
                units,
                periodic_3d=periodic_3d,
                tables=tables,
                dt=dt,
                production_blocks=count,
                expected_sha256=contract["log_sha256"],
            )
        except ValueError as exc:
            # Keep stale-receipt diagnostics even if the substituted file
            # is itself malformed or its last thermo block is unfinished.
            if _sha(path) != contract["log_sha256"]:
                raise ValueError("LAMMPS project clock or log changed") from exc
            raise
        if _sha(path) != contract["log_sha256"] or len(tables) < count:
            raise ValueError("LAMMPS production runs missing or changed")
        receipts.append(dict(**receipt, excluded_initial_blocks=len(tables) - count))
        for block, ((lo, hi), table) in enumerate(
            zip(pairwise(grid), tables[-count:], strict=True), len(tables) - count
        ):
            steps = table.Step.to_numpy(dtype=float)
            if any(key not in table for key in extra):
                raise ValueError(
                    "LAMMPS shear requires Pxy, Pxz, Pyz and Volume on every production row"
                )
            if any(
                name.startswith(key + ".") and name[len(key) + 1 :].isdigit()
                for key in (column, *extra)
                for name in table.columns
            ):
                raise ValueError("ambiguous duplicate pressure or volume columns or selected field")
            values = table[[column, *extra]].to_numpy(dtype=float)
            if values.shape != (len(steps), 1 + len(extra)) or not np.isfinite(values).all():
                raise ValueError("missing or ambiguous LAMMPS thermo measurements")
            if "Volume" in extra and table.Volume.nunique() != 1:
                raise ValueError("require constant positive recorded LAMMPS Volume")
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
                boundary[0] != lo or not np.allclose(values[0], boundary[1], rtol=1e-7, atol=1e-10)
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
                    native_first=float(values[0, 0]),
                )
            )
            chunks.append(
                np.column_stack((steps, times, values, np.full(len(values), len(stages) - 1)))[
                    offset:
                ]
            )
            boundary = hi, values[-1].copy()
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
    manifest = _digest([receipts, column, first, *extra])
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
    )
    return result, raw


def summarize(
    sources: list[tuple[Path, JsonDict]],
    column: str,
    start_ps: float,
    destination: Path | None,
) -> JsonDict:
    result, raw = _observations(sources, column, start_ps)
    first = result["discarded_rows"]
    steps = raw[:, 0].astype(np.int64)
    times, native = raw[:, 1], raw[:, 2]
    converted = native * result["factor"]
    values = converted[first:]
    result.update(
        min=float(values.min()),
        max=float(values.max()),
        last=float(values[-1]),
        mean=float(values.mean()),
        sampling_diagnostics=sampling_diagnostics(
            np.column_stack((times[first:], values)),
            sample_count=len(values),
            source_sha256=result["manifest_sha256"],
            metadata=dict(xaxis="Time (ps)", yaxis=result["unit"]),
            legends={0: column},
        )
        if result["uniform_steps"]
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


def shear_inputs(
    sources: list[tuple[Path, JsonDict]],
    column: str,
    start_ps: float,
) -> tuple[JsonDict, JsonDict]:
    """Convert simultaneous LAMMPS upper pressure and full box volume observations."""
    if not all(receipt.get("fixed_cell") for _, receipt in sources):
        raise ValueError("require fixed-cell LAMMPS production stages without a barostat")
    components = ("Pxy", "Pxz", "Pyz")
    data, raw = _observations(sources, column, start_ps, (*components, "Volume"))
    if not data["uniform_steps"]:
        raise ValueError("LAMMPS Green-Kubo requires uniform measured production steps")
    # Columns are step, time, handoff observable, xy, xz, yz, volume, stage.
    volumes = raw[:, 6]
    if volumes[0] <= 0 or np.any(volumes != volumes[0]):
        raise ValueError("require constant positive recorded LAMMPS Volume")
    first = data["discarded_rows"]
    style = sources[0][1]["units"]
    scale = _conversion("Press", style)[1]
    tensor = raw[first:, 3:6] * scale
    volume = float(volumes[0]) / 1000
    measured = dict(
        time_ps=raw[first:, 1].tolist(),
        observable=tensor.tolist(),
        observable_unit="bar",
        volume_nm3=volume,
    )
    evidence = dict(
        lammps_runs=data["lammps_runs"],
        stages=data["stages"],
        source_sha256=data["manifest_sha256"],
        selected_rows=data["row_count"],
        row_count=len(raw),
        first_row_index=first,
        observed_window_ps=data["time_range_ps"],
        observed_steps=data["step_range"],
        boundary_duplicates=data["duplicates_removed"],
        integrator_dt_ps=data["dt_ps"],
        sample_interval_ps=float(raw[first + 1, 0] - raw[first, 0]) * data["dt_ps"],
        components=list(components),
        pressure_unit="atm" if style == "real" else "bar",
        pressure_to_bar=scale,
        volume_angstrom3=float(volumes[0]),
        volume_nm3=volume,
        limitations="Fixed-cell project stages and constant logged volume. Verify instantaneous pressure definitions, temperature, ensemble and sampling. Matching restart observations do not prove checkpoint lineage.",
    )
    return measured, evidence
