"""Compare directional block MSDs on measured lag support, not pooled origins."""

from __future__ import annotations

from typing import Any, NamedTuple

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
        fit=trace.get("fit", direction.get("fit_unavailable")),
        origin_plane=direction.get("origin_plane"),
        image_sampling=block["image_sampling"],
        source_stride=block["source_stride"],
        mobile_atom_indices=block.get("mobile_atom_indices"),
        mobile_selection=block.get("mobile_selection", "carbon_and_nitrogen"),
        mobile_site_summary=block.get("mobile_site_summary"),
        molecules=block.get("molecules"),
        molecule_blocks=block.get("molecule_blocks"),
        drift_reference_atom_indices=direction["drift_reference_atom_indices"],
    )


def _mean_fit(curve: Record, dimensions: int, fit_ps: list[float]) -> Record:
    """Reuse the measured-lag estimator, without treating lags as independent repeats."""
    from .msd_fit import MsdFitParameters, fit_msd, inclusive_lag_bounds

    times, values = curve["lag_ps"], curve["msd_nm2"]
    low, high = inclusive_lag_bounds(*fit_ps)
    points = [(t, y) for t, y in zip(times, values, strict=True) if low <= t <= high]
    lags = [t for t, _ in points]
    positive = [t for t, y in points if y > 0]
    info: Record = dict(
        requested_fit_ps=fit_ps,
        measured_lag_ps=lags,
        measured_window_ps=[lags[0], lags[-1]] if lags else None,
        positive_log_lag_ps=positive,
        log_log_exponent=None,
        status="unavailable",
    )
    if not times:
        return dict(info, reason="no_shared_lags")
    if fit_ps[1] > inclusive_lag_bounds(0, times[-1])[1]:
        return dict(info, reason="fit_window_exceeds_measured_lags")
    if len(points) < 3:
        return dict(info, reason="fewer_than_three_measured_lags")
    diagnostic = fit_msd(
        times,
        values,
        MsdFitParameters(
            dimensions=dimensions,
            time_unit="ps",
            msd_unit="nm^2",
            fit_start=lags[0],
            fit_end=lags[-1],
        ),
    )
    if "slope" not in diagnostic:
        return dict(info, reason=diagnostic["reason"])
    info.update(
        status="descriptive_slope_only",
        slope_nm2_ps=diagnostic["slope"],
        intercept_nm2=diagnostic.get("intercept"),
        residual_rmse_nm2=diagnostic.get("residual_rmse"),
        r_squared=diagnostic.get("r_squared"),
        log_log_exponent=diagnostic.get("log_log_exponent"),
    )
    if info["log_log_exponent"] is None:
        info["exponent_unavailable"] = diagnostic.get("reason") or (
            "fewer_than_three_positive_msd_points"
            if len(positive) < 3
            else "insufficient_log_lag_precision"
        )
    return info


def _window_sensitivity(curve: Record, windows: list[list[float]]) -> Record:
    """Contrast explicit windows of one measured curve, never resample lag points."""
    rows: list[Record] = []
    unique: dict[tuple[float, ...], int] = {}
    for window in windows:
        row = _mean_fit(curve, curve["dimensions"], window)
        slope = row.get("slope_nm2_ps")
        candidate = slope * (0.01 / (2 * curve["dimensions"])) if slope is not None and slope > 0 else None
        row.update(candidate_diffusion_cm2_s=candidate, change_vs_first_pct=None)
        if slope is not None:
            support = tuple(row["measured_lag_ps"])
            row["status"] = "descriptive" if slope > 0 else "nonpositive_slope"
            if support in unique:
                row["same_support_as_index"] = unique[support]
            else:
                unique[support] = len(rows)
                if rows and candidate and (baseline := rows[0]["candidate_diffusion_cm2_s"]):
                    delta = 100 * ((candidate - baseline) / baseline)
                    row["change_vs_first_pct"] = delta if np.isfinite(delta) else None
        if rows:
            row["shared_lag_count_with_first"] = len(
                set(row["measured_lag_ps"]).intersection(rows[0]["measured_lag_ps"])
            )
        rows.append(row)
    advice = []
    if len(curve["replicas"]) == 1:
        advice.append("One trajectory: use independent equilibrated replicas for between-run uncertainty.")
    if len(unique) < 2:
        advice.append("Need two distinct measured lag supports for a slope contrast.")
    if any(row.get("reason") == "fit_window_exceeds_measured_lags" for row in rows):
        advice.append("Check the block lag limit before extending the run; do not extrapolate.")
    if any(r["image_sampling"].get("flagged_intervals") for r in curve["replicas"]):
        advice.append("Inspect periodic jumps and saved cadence before fitting longer lags.")
    if curve.get("drift_reference_count"):
        advice.append("Relative displacement: a moving reference changes the slope; not absolute self-diffusion.")
    advice.append(
        "If slopes vary materially or log-log exponents remain near 2, inspect later measured lags "
        "and extend equilibrated sampling if absent. Near 1 alone does not establish diffusion."
    )
    return dict(
        windows=rows,
        distinct_fitted_supports=len(unique),
        replica_count=len(curve["replicas"]),
        measured_lag_range_ps=[curve["lag_ps"][0], curve["lag_ps"][-1]],
        scope=(
            "Same mean MSD, in request order. Percent change requires a positive candidate in window 0 "
            "and a distinct fitted support. Windows are not independent replicas; no SEM or confidence "
            "interval from their spread. No mechanism or qualification inferred."
        ),
        sampling_guidance=advice,
    )


class ObservationKeys(NamedTuple):
    sources: set[str]
    samples: list[str]
    width: int

    def contains_block(self, other: ObservationKeys) -> bool:
        """Match an entire first MSD block at a constant stride, not one shared start."""
        n = other.width
        if not 2 <= n <= min(len(self.samples), len(other.samples)):
            return False
        block = other.samples[:n]
        if len(set(block)) < 2:
            return False
        return any(
            self.samples[start:start+n*stride:stride] == block
            for start, sample in enumerate(self.samples) if sample == block[0]
            for stride in range(1, (len(self.samples) - 1 - start) // (n - 1) + 1)
        )

    def overlaps(self, other: ObservationKeys) -> bool:
        return bool(self.sources & other.sources) or self.contains_block(other) or other.contains_block(self)


def observation_keys(run: Record) -> ObservationKeys:
    """Positive evidence of reuse only. A different digest cannot prove independence."""
    segments = run.get("verified_segments_sha256", [])
    binding = run.get("openmm_binding") or run.get("gromacs_binding")
    if binding and binding.get("status") in ("verified", "verified_prefix"):
        segments = binding["segments_sha256"][: binding["verified_segments"]]
    keys = set(segments)
    for key in ("first_block_geometry_sha256", "first_block_wrapped_sha256"):
        if prefix := run.get("block_msd", {}).get(key):
            keys.add("first_block:" + prefix)
    block = run.get("block_msd", {})
    samples = block.get("sample_prefix_sha256", [])[:32]
    origins = block.get("origins_per_block")
    return ObservationKeys(keys, samples, origins[0] + 1 if samples and origins else 0)


def _sampling_support(samples: list[tuple[str | None, Record, Record]], fit_ps: list[float]) -> Record:
    """Count required retained frames, never extrapolate MSD or independent errors."""
    from .msd_fit import inclusive_lag_bounds
    from .online import analysis_times

    if not fit_ps or not samples:
        return {}
    low, high = inclusive_lag_bounds(*fit_ps)
    grids, rows = [], []
    for label, run, curve in samples:
        clock, sampling = run.get("validated_step_clock"), run.get("msd_sampling")
        if not clock or not sampling or "pending_frames" not in run:
            return {}
        gap, used = sampling.get("selected_interval_steps"), sampling.get("complete_block_frames")
        count = curve["completed_blocks"]
        if not (type(gap) is int and 0 < gap <= np.iinfo(np.int64).max // 64
                and type(count) is int and count > 0 and type(used) is int
                and type(run["pending_frames"]) is int and clock.get("dt_ps")):
            return {}
        width, remainder = divmod(used, count)
        frames = used + run["pending_frames"]
        if (remainder or frames != run.get("frames") or not 0 <= run["pending_frames"] < width
                or width <= len(curve["lag_ps"])):
            return {}
        # Same bounded clock grid as the XDR reader. Only the prefix was observed.
        grid = analysis_times(np.arange(1, 65, dtype=np.int64) * gap, clock, relative=True).tolist()
        lags = curve["lag_ps"]
        if grid[:len(lags)] != lags or not np.isfinite(grid).all() or min(np.diff(grid)) <= 0:
            return {}
        grids.append(grid)
        rows.append(dict(
            label=label, seed=curve["seed"], retained_frames=frames, block_frames=width,
            selected_interval_ps=grid[0], current_max_lag_frames=len(lags),
            additional_frames_for_two_current_blocks=max(0, 2 * width - frames),
        ))
    measured = sorted(set.intersection(*(set(c["lag_ps"]) for _, _, c in samples)))
    common = sorted(set.intersection(*(set(g) for g in grids)))
    observed = [t for t in measured if low <= t <= high]
    report = dict(
        requested_fit_ps=fit_ps, measured_common_lags_ps=observed,
        missing_to_three_lags=max(0, 3 - len(observed)), runs=rows,
        scope="Retained frames at unchanged cadence. Three lags and two blocks are arithmetic "
        "minima for a slope and block SEM respectively, not accuracy, independence or "
        "diffusion. Check site limits and continuity; never sum deficits across aliases.",
    )
    end = next((t for t in common if inclusive_lag_bounds(0, t)[1] >= fit_ps[1]), None)
    if end is None or sum(low <= t <= high for t in common) < 3:
        report.update(status="window_not_supported_on_grid", next_action=(
            "More frames alone cannot cover this window on the common grid within the "
            "64-lag limit. Check original cadence and stride; review the requested window."
        ))
    else:
        for row, grid in zip(rows, grids, strict=True):
            lag = grid.index(end) + 1
            minimum = lag + 1
            frames = row["retained_frames"]
            row.update(
                required_max_lag_frames=lag, minimum_block_frames=minimum,
                additional_frames_for_one_minimum_block=max(0, minimum - frames),
                additional_frames_for_two_minimum_blocks=max(0, 2 * minimum - frames),
            )
        report.update(
            status="measured" if end in measured else "outside_measured_support",
            next_action="Check measured slopes, block counts and shared sources; no length target inferred."
            if end in measured else
            "Check saved frames first. Lag limit must cover the window and be below block "
            "length; longer trajectories alone cannot change that limit. Reblocking changes "
            "the estimator. No settings changed.",
        )
    return {"sampling_support": report}


def normal_axis_status(members: list[Record]) -> str:
    """Compare unsigned axes in recorded Cartesian coordinates, not material frames."""
    planes = [member.get("origin_plane") for member in members]
    if not all(planes):
        return "unknown"
    if not all(plane["fixed_axis"] for plane in planes):
        return "varying_axis"
    axes = np.asarray([plane["first_normal_xyz"] for plane in planes])
    if not np.allclose(np.cross(axes, axes[0]), 0, atol=1e-12):
        return "different_axes"
    return "same_axis"


def condition_lags(rows: list[Record]) -> Record:
    """Align already computed condition curves without pooling seeds across conditions."""
    motions = [row["msd_comparison"] for row in rows]
    if any(m["status"] != "common_grid" for m in motions):
        return dict(status="condition_curve_unavailable")
    lags = sorted(set.intersection(*(set(m["lag_ps"]) for m in motions)))
    window = motions[0].get("requested_fit_ps")
    support = {}
    if window and all(
        m.get("requested_fit_ps") == window and len(row.get("runs", [])) == len(m["replicas"])
        for row, m in zip(rows, motions, strict=True)
    ):
        support = _sampling_support([
            (row["label"], run, curve)
            for row, motion in zip(rows, motions, strict=True)
            for run, curve in zip(row["runs"], motion["replicas"], strict=True)
        ], window)
    if not lags:
        return dict(status="no_shared_lags", lag_ps=[], **support)
    keys = ("observable", "mobile_atom_indices", "mobile_site_summary", "molecules", "molecule_blocks")
    reference = motions[0]
    series = []
    for row, motion in zip(rows, motions, strict=True):
        values = dict(zip(motion["lag_ps"], motion["msd_nm2"], strict=True))
        series.append(dict(
            label=row["label"],
            **({"axis_vs_reference": motion["axis_vs_reference"]}
               if "axis_vs_reference" in motion else {}),
            msd_nm2=[values[t] for t in lags],
            matches_reference_selection=(
                all(motion[k] == reference[k] for k in keys)
                and motion["replicas"][0]["drift_reference_atom_indices"]
                == reference["replicas"][0]["drift_reference_atom_indices"]
            ),
        ))
    return dict(
        **support, status="common_lags",
        basis=reference["basis"],
        component=reference["component"],
        lag_ps=lags,
        conditions=series,
        scope="Exact measured lag times, not absolute times or frame numbers. No interpolation "
        "or pooling across conditions. Fits remain condition-specific. Check system identity, "
        "thermodynamic ensemble and sampling windows separately.",
    )


def compare_msd(
    runs: list[Record],
    *,
    basis: str | None = None,
    component: str | None = None,
    marker: str | None = None,
    layer_nm: list[float] | None = None,
    cohort: str | None = None,
    fit_ps: list[float] | None = None,
    shared_lags_only: bool = False,
    fit_windows_ps: list[list[float]] | None = None,
) -> Record:
    """Estimate between-replica errors only for like-for-like curves and fits."""
    region: Record = {}
    if marker and layer_nm and cohort and not (basis or component):
        from .msd_region_profile import region_curve

        basis, component = "nonaffine", "parallel"
        members = [region_curve(run, marker, layer_nm, cohort) for run in runs]
        region = dict(marker=marker, layer_nm=layer_nm, cohort=cohort)
        scope = "Observed lag endpoints only. Survivors stay in the layer at saved observations; "
        scope += (
            "the initial cohort may leave. Endpoint occupancy includes survivors and returns "
            "after observed absence, relative to occupied origins with measured endpoints. "
            "Not a first return rate. Neither tests unobserved exits or removes drift."
        )
        weighting = "equal replica means; within each run, observed origin pairs per lag"
    elif basis and component and not (marker or layer_nm or cohort):
        members = [_curve(run, basis, component) for run in runs]
        relative = any(m["drift_reference_atom_indices"] for m in members)
        if any(m["molecules"] or m["molecule_blocks"] for m in members):
            scope = "Molecular COM traces require the same bond graphs and masses to pool."
        elif all(m["mobile_selection"] == "carbon_and_nitrogen" for m in members):
            scope = "All selected C/N atoms, not residence conditioned."
        else:
            kind = "relative" if relative else "self"
            scope = f"Atom {kind} MSD for the selected tracers, not molecular COM or layer conditioned."
        if relative:
            scope = (
                "Directional MSD with drift references uses displacement relative to the "
                "equal-weight mean displacement of those atoms. A moving reference can "
                "change the slope; do not interpret it as absolute self-diffusion. "
                + scope
            )
        weighting = "equal replica means; within each run, complete disjoint blocks"
    else:
        raise ValueError(
            "choose directional MSD basis and component or marker, layer_nm and cohort"
        )
    if fit_windows_ps is not None and (
        region or not 2 <= len(fit_windows_ps) <= 16
        or any(len(w) != 2 or not np.isfinite(w).all() or not 0 <= w[0] < w[1] for w in fit_windows_ps)
    ):
        raise ValueError("fit_windows_ps requires directional MSD and 2-16 increasing nonnegative lag pairs")
    dimensions = {"parallel": 2, "normal": 1, "total": 3}[component]
    result: Record = dict(
        **region,
        basis=basis,
        component=component,
        dimensions=dimensions,
        replicas=members,
        weighting=weighting,
        scope=scope + " Origin pairs overlap. Between-seed SEM assumes independent replicas. "
        "No diffusion or equilibrium qualification.",
        diffusion_status="unassessed",
    )
    if not region and component != "total":
        result["normal_axis_status"] = normal_axis_status(members)
        result["scope"] += (
            " Origin a cross b defines the normal. Check axes in a common Cartesian frame "
            "and plane areas separately; matching selections do not establish direction."
        )
    first = members[0]
    lags = first["lag_ps"]
    same_grid = all(m["lag_ps"] == lags for m in members)
    measured = members
    if shared_lags_only:
        if region:
            raise ValueError("shared_lags_only requires directional MSD")
        # Never snap close points, interpolate, or use a changing set of
        # replicas. Keep every native curve in result["replicas"].
        lags = sorted(set.intersection(*(set(m["lag_ps"]) for m in members)))
        result.update(shared_lags_only=True, shared_lag_ps=lags)
        result["scope"] += (
            " Aggregate uses exact observed lag intersection in ps only. "
            "Shared lags do not establish independence or a diffusive time regime."
        )
        measured = []
        for member in members:
            lookup = dict(zip(member["lag_ps"], member["msd_nm2"], strict=True))
            measured.append(dict(lag_ps=lags, msd_nm2=[lookup[t] for t in lags]))
    if fit_ps is not None:
        if (
            region
            or len(fit_ps) != 2
            or not np.isfinite(fit_ps).all()
            or not 0 <= fit_ps[0] < fit_ps[1]
        ):
            raise ValueError("fit_ps requires directional MSD and two increasing nonnegative lags")
        result["requested_fit_ps"] = fit_ps
        result["scope"] += (
            " Refit of directional mean MSD only. A log-log exponent near 2 suggests "
            "ballistic motion; a value near 1 alone does not establish diffusion. No automatic "
            "coefficient, window selection, or block slope errors reconstructed from lag SEM."
        )
        for member, sample in zip(members, measured, strict=True):
            member["original_fit_lag_ps"] = member["fit_lag_ps"]
            info = _mean_fit(sample, dimensions, fit_ps)
            member["fit"] = info
            member["fit_lag_ps"] = info["measured_lag_ps"] if "slope_nm2_ps" in info else None
    if not region:
        if any(m[k] != first[k] for m in members for k in ("molecules", "molecule_blocks")):
            return dict(result, status="different_molecular_selection")
        if any(
            m["mobile_atom_indices"] != first["mobile_atom_indices"]
            or m["mobile_site_summary"] != first["mobile_site_summary"]
            for m in members
        ):
            return dict(result, status="different_mobile_atoms")
        result.update(
            mobile_atom_indices=first["mobile_atom_indices"],
            mobile_selection=first["mobile_selection"],
            mobile_site_summary=first["mobile_site_summary"],
            molecules=first["molecules"],
            molecule_blocks=first["molecule_blocks"],
            observable="molecular_com_self_msd"
            if first["molecules"] or first["molecule_blocks"]
            else "atom_self_msd",
        )
    if any(
        m.get("drift_reference_atom_indices") != first.get("drift_reference_atom_indices")
        for m in members
    ):
        return dict(result, status="different_drift_reference")
    if not region and first["drift_reference_atom_indices"]:
        result["observable"] = (
            "molecular_com_relative_msd" if first["molecules"] or first["molecule_blocks"]
            else "atom_relative_msd"
        )
        result["drift_reference_count"] = len(first["drift_reference_atom_indices"])
    if not region and len(runs) > 1:
        evidence = [observation_keys(run) for run in runs]
        overlaps = [
            [members[j]["seed"], members[i]["seed"]]
            for i, keys in enumerate(evidence)
            for j in range(i)
            if keys.overlaps(evidence[j])
        ]
        if overlaps:
            result["scope"] += (
                " Shared verified segment or matching first MSD block (raw, wrapped or regularly subsampled). "
                "Individual curves only; do not treat these seeds as independent."
            )
            return dict(
                result,
                status="shared_replica_samples",
                shared_seed_pairs=overlaps,
                weighting="individual curves only; no replica aggregate",
            )
    if fit_ps and (same_grid or shared_lags_only):
        result.update(_sampling_support([
            (None, run, member) for run, member in zip(runs, members, strict=True)
        ], fit_ps))
    if not lags:
        return dict(result, status="no_shared_lags")
    if not same_grid and not shared_lags_only:
        return dict(result, status="different_lag_grid")
    if len(members) > 1:
        curves = np.asarray([m["msd_nm2"] for m in measured], dtype=float)
        # A lag with missing origins in even one replica is not a common
        # point. Keep a true gap, never an average over a changing subset.
        common = np.isfinite(curves).all(axis=0)
        complete = curves[:, common]
        means = iter(complete.mean(axis=0).tolist())
        errors = iter((complete.std(axis=0, ddof=1) / np.sqrt(len(members))).tolist())
        result.update(
            msd_nm2=[next(means) if ok else None for ok in common],
            sem_nm2=[next(errors) if ok else None for ok in common],
            sem_kind="replica",
        )
    else:
        result.update(
            msd_nm2=first["msd_nm2"],
            sem_nm2=first.get("block_sem_nm2"),
            sem_kind="unavailable" if region or first.get("block_sem_nm2") is None else "block",
        )
    result.update(lag_ps=lags, status="common_grid")
    if fit_windows_ps is not None:
        result["window_sensitivity"] = _window_sensitivity(result, fit_windows_ps)
    if shared_lags_only and fit_ps is None:
        return dict(result, fit_status="shared_refit_not_requested")
    if fit_ps is not None:
        summary = _mean_fit(result, dimensions, fit_ps) if len(members) > 1 else first["fit"]
        result["mean_fit"] = summary
        if "slope_nm2_ps" not in summary:
            return dict(result, fit_status=summary["reason"])
        if any(m["fit_lag_ps"] is None for m in members):
            return dict(result, fit_status="missing_replica_fit")
    support = first["fit_lag_ps"]
    if any(m["fit_lag_ps"] != support for m in members):
        return dict(result, fit_status="different_lag_support")
    if not support:
        if not region:
            reasons = {(member["fit"] or {}).get("reason") for member in members}
            if reasons != {None}:
                status = reasons.pop() if len(reasons) == 1 else "different_lag_support"
                return dict(result, fit_status=status, candidate_diffusion_cm2_s=None)
        return dict(result, fit_status="insufficient_support" if region else "not_requested")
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
    if fit_ps is not None:
        return dict(result, fit_status="descriptive_slope_only", candidate_diffusion_cm2_s=None)
    if region and any(v < 0 for v in slopes):
        return dict(result, fit_status="negative_member_slope", candidate_diffusion_cm2_s=None)
    if slope > 0:
        observed = [
            (t, y)
            for t, y in zip(result["lag_ps"], result["msd_nm2"], strict=True)
            if y is not None
        ]
        result["fit_handoff"] = dict(
            tool="md_analysis_diffusion_from_msd",
            arguments=dict(
                time=[t for t, _ in observed],
                msd=[y for _, y in observed],
                dimensions=dimensions,
                time_unit="ps",
                msd_unit="nm^2",
                fit_start=support[0],
                fit_end=support[-1],
            ),
        )
    return result
