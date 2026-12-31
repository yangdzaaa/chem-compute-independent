"""Compare directional block MSDs on measured lag support, not pooled origins."""

from __future__ import annotations

from typing import Any

import numpy as np

Record = dict[str, Any]


def _curve(run: Record, basis: str, component: str) -> Record:
    block = run.get("block_msd", {})
    direction = block.get("directional")
    if not direction or "source_stride" not in block:
        raise ValueError("msd_comparison requires density with current msd_directional results")
    if (
        block["source_stride"] > 1
        and block["image_sampling"].get("before_stride") != block["source_stride"]
    ):
        raise ValueError("recompute strided MSD from the original saved frames")
    trace = direction[basis][component]
    times = np.asarray(block["lag_ps"], dtype=float)
    values = np.asarray(trace["msd_nm2"], dtype=float)
    if (
        times.ndim != 1
        or len(times) < 1
        or values.shape != times.shape
        or not np.isfinite(times).all()
        or not np.isfinite(values).all()
        or times[0] <= 0
        or not (np.diff(times) > 0).all()
        or (values < 0).any()
    ):
        raise ValueError("invalid stored lag or directional MSD")
    support = direction.get("fit_lag_ps")
    if support is not None:
        mask = np.isin(times, support)
        if (
            len(support) < 3
            or not np.array_equal(times[mask], support)
            or not np.array_equal(times[(times >= support[0]) & (times <= support[-1])], support)
        ):
            raise ValueError("invalid directional MSD fit support")
        # Compare all signed slopes, including nonpositive estimates. The
        # producer fits in frame indices with the observed lag spacing.
        x = np.flatnonzero(mask).astype(float)
        x -= x.mean()
        slope = float(values[mask] @ (x / (x @ x)) / times[0])
        if not np.isclose(slope, trace["fit"]["slope_nm2_ps"], rtol=1e-7, atol=1e-12):
            raise ValueError("stored slope disagrees with directional MSD")
    return dict(
        seed=run.get("seed"),
        completed_blocks=block["completed_blocks"],
        pending_frames=run.get("pending_frames", 0),
        lag_ps=times.tolist(),
        msd_nm2=values.tolist(),
        block_sem_nm2=trace["block_sem_nm2"],
        fit_lag_ps=support,
        fit=trace.get("fit"),
        image_sampling=block["image_sampling"],
        source_stride=block["source_stride"],
        drift_reference_atom_indices=direction["drift_reference_atom_indices"],
    )


def compare_msd(runs: list[Record], *, basis: str, component: str) -> Record:
    """Estimate between-replica errors only for like-for-like curves and fits."""
    dimensions = {"parallel": 2, "normal": 1, "total": 3}[component]
    members = [_curve(run, basis, component) for run in runs]
    result: Record = dict(
        basis=basis,
        component=component,
        dimensions=dimensions,
        replicas=members,
        weighting="equal replica means; within each run, complete disjoint blocks",
        scope="All selected C/N atoms, not residence conditioned. Origin pairs overlap. "
        "Between-seed SEM assumes independent replicas. No diffusion or equilibrium qualification.",
        diffusion_status="unassessed",
    )
    first = members[0]
    if any(
        m["drift_reference_atom_indices"] != first["drift_reference_atom_indices"] for m in members
    ):
        return dict(result, status="different_drift_reference")
    if any(m["lag_ps"] != first["lag_ps"] for m in members):
        return dict(result, status="different_lag_grid")
    if len(members) > 1:
        curves = np.asarray([m["msd_nm2"] for m in members], dtype=float)
        result.update(
            msd_nm2=curves.mean(axis=0).tolist(),
            sem_nm2=(curves.std(axis=0, ddof=1) / np.sqrt(len(members))).tolist(),
            sem_kind="replica",
        )
    else:
        result.update(msd_nm2=first["msd_nm2"], sem_nm2=first["block_sem_nm2"], sem_kind="block")
    result.update(lag_ps=first["lag_ps"], status="common_grid")
    support = first["fit_lag_ps"]
    if any(m["fit_lag_ps"] != support for m in members):
        return dict(result, fit_status="different_lag_support")
    if not support:
        return dict(result, fit_status="not_requested")
    slopes = [m["fit"]["slope_nm2_ps"] for m in members]
    slope = float(np.mean(slopes))
    factor = 0.01 / (2 * dimensions)
    result.update(
        fit_lag_ps=support,
        slope_nm2_ps=slope,
        slope_replica_sem_nm2_ps=float(np.std(slopes, ddof=1) / np.sqrt(len(slopes)))
        if len(slopes) > 1
        else None,
        nonpositive_slope_seeds=[m["seed"] for m in members if m["fit"]["slope_nm2_ps"] <= 0],
        candidate_diffusion_cm2_s=slope * factor if slope > 0 else None,
        fit_status="descriptive" if slope > 0 else "nonpositive_slope",
    )
    if slope > 0:
        result["fit_handoff"] = dict(
            tool="md_analysis_diffusion_from_msd",
            arguments=dict(
                time=result["lag_ps"],
                msd=result["msd_nm2"],
                dimensions=dimensions,
                time_unit="ps",
                msd_unit="nm^2",
                fit_start=support[0],
                fit_end=support[-1],
            ),
        )
    return result
