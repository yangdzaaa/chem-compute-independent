"""Source-bound replica fits from original XVG observations, not sampled displays."""

from __future__ import annotations

import re
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .local_output import _compact_plot_points, parse_md_artifacts, project_xvg
from .msd_fit import (
    _MSD_CM2,
    _TIME_SECONDS,
    MAX_DISPLAY_POINTS,
    MsdFitParameters,
    inclusive_lag_bounds,
)
from .msd_profile import GromacsMsdSource
from .xvg_headers import msd_series_identity

Record = dict[str, Any]
Array = NDArray[np.float64]


def _ratio(native: float, target: float) -> Decimal:
    """Form the exact decimal ratio before applying a unit conversion."""
    return Decimal(str(native)) / Decimal(str(target))


def _native_parameters(spec: Record, common: MsdFitParameters) -> MsdFitParameters:
    unit = spec.get("time_unit", common.time_unit)
    scale = _ratio(_TIME_SECONDS[common.time_unit], _TIME_SECONDS[unit])
    return MsdFitParameters(
        dimensions=common.dimensions,
        time_unit=unit,
        msd_unit=spec.get("msd_unit", common.msd_unit),
        fit_start=float(Decimal(str(common.fit_start)) * scale),
        fit_end=float(Decimal(str(common.fit_end)) * scale),
    )


def _read(
    path: Path,
    spec: Record,
    common: MsdFitParameters,
    series_index: int | None,
) -> tuple[Record, Array | None]:
    bundle = project_xvg(path, "msd", spec.get("expected_sha256"))
    source = bundle.artifacts[0]
    params = _native_parameters(spec, common)
    parsed = parse_md_artifacts(
        bundle,
        msd_fit_parameters=params,
        msd_series_index=spec.get("xvg_series_index", series_index),
        include_msd_series=True,
    ).data["files"][0]
    diagnostic = parsed["msd_fit_diagnostics"]
    row: Record = dict(
        path=spec["path"],
        source_sha256=source.sha256,
        byte_size=source.byte_size,
        replica_id=spec.get("replica_id"),
        trajectory_ref=spec.get("trajectory_ref"),
        msd_fit_diagnostics=diagnostic,
    )
    if "gromacs_source" in spec:
        origin = GromacsMsdSource.model_validate(spec["gromacs_source"])
        if (
            not spec.get("expected_sha256")
            or params.dimensions != 3
            or params.time_unit != "ps"
            or params.msd_unit != "nm^2"
            or parsed["column_count"] != 2
        ):
            raise ValueError("expected one pinned GROMACS atom MSD in 3D, ps and nm^2")
        legend = diagnostic.get("header_evidence", {}).get("labels", {}).get("s0", "")
        selection = origin.analysis_selection.strip()
        for group in re.findall(r"\bD\[([^\]]+)\]\s*=", legend, re.I):
            if (
                group.strip().isdecimal() == selection.isdecimal()
                and group.strip().casefold() != selection.casefold()
            ):
                raise ValueError("xvg_msd_group_conflict")
        row["gromacs_source"] = origin.model_dump(exclude_none=True)
    if "msd_points" not in parsed:
        return row, None
    points = np.asarray(parsed["msd_points"], dtype=float)
    low, high = inclusive_lag_bounds(params.fit_start, params.fit_end)
    start = int(np.searchsorted(points[:, 0], low))
    stop = int(np.searchsorted(points[:, 0], high, side="right"))
    shown = parsed["msd_points"]
    while len(shown) > MAX_DISPLAY_POINTS:
        shown = _compact_plot_points(shown)
    # Preserve extrema as well as the actual fit endpoints, never fit the
    # display sample. Re-sort on the already validated strict native clock.
    shown = sorted(
        dict([*shown, parsed["msd_points"][start], parsed["msd_points"][stop - 1]]).items()
    )
    row["display"] = dict(
        points=[list(p) for p in shown],
        sampled=len(shown) < len(points),
        time_unit=params.time_unit,
        msd_unit=params.msd_unit,
    )
    # Convert only the *already fitted* support. Distinct grids outside the
    # requested interval are irrelevant. No resampling, smoothing or extrapolation.
    scale_time = float(_ratio(_TIME_SECONDS[params.time_unit], _TIME_SECONDS["ps"]))
    scale_msd = float(_ratio(_MSD_CM2[params.msd_unit], _MSD_CM2["nm^2"]))
    row["display"].update(time_to_ps=scale_time, msd_to_nm2=scale_msd)
    with np.errstate(all="raise"):
        support = points[start:stop] * np.array([scale_time, scale_msd])
        slope = diagnostic["slope"] * (scale_msd / scale_time)
    if not np.isfinite(slope) or not (np.diff(support[:, 0]) > 0).all():
        raise ValueError("invalid_converted_msd")
    row.update(
        signed_slope_nm2_ps=slope,
        fit_count=len(support),
        fit_bounds_ps=[float(support[0, 0]), float(support[-1, 0])],
    )
    return row, support


def _same(left: Array, right: Array) -> bool:
    # Only permit floating-point unit conversion noise, not interpolated grids.
    return left.shape == right.shape and bool(np.allclose(left, right, rtol=1e-15, atol=0))


def compare_files(
    files: list[Record],
    resolve: Callable[[str], Path],
    common: MsdFitParameters,
    series_index: int | None = None,
) -> Record:
    if not 1 <= len(files) <= 16:
        raise ValueError("expected_1_to_16_msd_files")
    rows: list[Record] = []
    supports: list[Array] = []
    for spec in files:
        row, support = _read(resolve(spec["path"]), spec, common, series_index)
        rows.append(row)
        if support is not None:
            supports.append(support)
    result: Record = dict(
        analysis_kind="msd_file_comparison",
        status="ok",
        estimate_only=True,
        replicas=rows,
        requested_window=common.model_dump(),
        units_validated=False,
        declared_unit_conversion_validated=len(supports) == len(rows),
        qualification="not_evaluated",
        warnings=[
            "MSD points share origins. SEM assumes independent replicas, the same observable and physical conditions.",
            "Parent trajectory and replica references are caller declarations, not verified lineage. Verify PBC, sampling and the diffusive regime separately.",
        ],
    )
    if len(supports) != len(rows):
        reasons = sorted(
            {r["msd_fit_diagnostics"]["reason"] for r in rows if "signed_slope_nm2_ps" not in r}
        )
        return dict(result, status="BLOCK", blockers=reasons, replica_summary_status="incomplete")
    if len(rows) == 1:
        return dict(result, replica_summary_status="single_file")
    for field in ("trajectory_ref", "replica_id"):
        identifiers = [(r[field] or "").strip().casefold() for r in rows]
        if not all(identifiers):
            return dict(result, replica_summary_status="missing_" + field)
        if len(set(identifiers)) != len(rows):
            return dict(result, replica_summary_status="reused_" + field)
    # An input hash can disprove independent lineage even when the XVGs came
    # from different time windows. Different hashes cannot prove independence.
    origins = [r["gromacs_source"] for r in rows if "gromacs_source" in r]
    if origins:
        if len({r["trajectory_sha256"] for r in origins}) < len(origins):
            return dict(result, replica_summary_status="reused_gromacs_trajectory")
        settings = {
            (r["analysis_selection"], r["msd_restart_ps"], r.get("index_sha256")) for r in origins
        }
        if len(origins) != len(rows) or len(settings) != 1:
            return dict(result, replica_summary_status="unmatched_gromacs_selections")
    if len({r["source_sha256"] for r in rows}) != len(rows):
        return dict(result, replica_summary_status="reused_source")
    if len({msd_series_identity(r["msd_fit_diagnostics"]["header_evidence"]) for r in rows}) != 1:
        return dict(result, replica_summary_status="different_series")
    if not all(_same(s[:, 0], supports[0][:, 0]) for s in supports[1:]):
        return dict(result, replica_summary_status="different_lag_support")
    if any(_same(s[:, 1], prev[:, 1]) for i, s in enumerate(supports) for prev in supports[:i]):
        return dict(result, replica_summary_status="reused_signal")
    slopes = np.asarray([r["signed_slope_nm2_ps"] for r in rows])
    mean = float(slopes.mean())
    sem = float(slopes.std(ddof=1) / np.sqrt(len(slopes)))
    positive = bool((slopes > 0).all())
    factor = 0.01 / (2 * common.dimensions)
    result.update(
        replica_summary_status="descriptive" if positive else "nonpositive_member_slope",
        replica_summary=dict(
            count=len(rows),
            weighting="equal_replica",
            fit_count=len(supports[0]),
            fit_bounds_ps=rows[0]["fit_bounds_ps"],
            signed_slope_nm2_ps=mean,
            slope_sem_nm2_ps=sem,
            candidate_diffusion_cm2_s=mean * factor if positive else None,
            candidate_sem_cm2_s=sem * factor if positive else None,
        ),
    )
    return result
