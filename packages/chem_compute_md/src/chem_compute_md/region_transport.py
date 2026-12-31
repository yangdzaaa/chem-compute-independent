"""Descriptive lateral transport conditioned on continuous slab membership."""

from itertools import pairwise

import numpy as np

from chem_compute_md.hbond_dynamics import _summary
from chem_compute_md.msd_fit import MsdFitParameters, fit_msd, inclusive_lag_bounds
from chem_compute_md.time_statistics import residence_bounds, residence_error, residence_survival


def _region(mask, t, disp, normal, params, lags, tick, entry_block=None):
    changes = np.diff(mask.astype(np.int8), axis=0, prepend=0, append=0)
    ids, starts = np.where(changes.T == 1)
    _, ends = np.where(changes.T == -1)
    complete = (starts > 0) & (ends < len(t))
    durations = t[ends[complete]] - t[starts[complete]]
    alive = mask
    msd = []
    counts = []
    origin_counts = []
    reentries = []
    cohort_msd = []

    def observe(start, stop, survived):
        row, col = np.where(mask[start])
        retained = survived[row, col]
        counts.append(int(retained.sum()))
        origin_counts.append(len(row))
        reentries.append(int((mask[stop[row], col] & ~retained).sum()))
        delta = disp[stop[row], col] - disp[start[row], col]
        squared = (np.cross(delta, normal[start[row]]) ** 2).sum(axis=1)
        msd.append(float(squared[retained].mean()) if retained.any() else None)
        cohort_msd.append(float(squared.mean()) if len(squared) else None)

    if tick is not None:
        from chem_compute_md.hbond_dynamics import observed_pairs

        for start, stop, survived in observed_pairs(mask, t, tick, len(lags) - 1):
            observe(start, stop, survived)
    for lag in range(len(lags) if tick is None else 0):
        if lag:
            alive = alive[:-1] & mask[lag:]
        start = np.arange(len(alive))
        observe(start, start + lag, alive)

    def estimate(values):
        if tick is None and None in values:
            return {"reason": "no_continuous_origins"}
        points = [(lag, v) for lag, v in zip(lags, values, strict=True) if v is not None]
        fit = fit_msd([p[0] for p in points], [p[1] for p in points], params)
        return fit

    fit = estimate(msd)
    cohort_fit = estimate(cohort_msd)
    fit_indices = [i for i, lag in enumerate(lags) if params.fit_start <= lag <= params.fit_end]
    survivor_support = [i for i in fit_indices if counts[i]]
    cohort_support = [i for i in fit_indices if origin_counts[i]]
    same_support = survivor_support == cohort_support
    survivor_diffusion = fit.get("candidate_diffusion_cm2_s")
    cohort_diffusion = cohort_fit.get("candidate_diffusion_cm2_s")
    paired_difference = (
        survivor_diffusion - cohort_diffusion
        if same_support and survivor_diffusion is not None and cohort_diffusion is not None
        else None
    )
    return dict(
        events=len(ids),
        complete_events=len(durations),
        left_censored=int(mask[0].sum()),
        right_censored=int(mask[-1].sum()),
        mean_complete_residence_ps=float(durations.mean()) if len(durations) else None,
        mean_complete_residence_bounds_ps=residence_bounds(t, starts[complete], ends[complete]),
        **(
            dict(
                **residence_error(
                    t, starts[complete], durations, entry_block, elapsed=tick is not None
                ),
                residence_survival=residence_survival(t, starts, ends),
            )
            if entry_block is not None
            else {}
        ),
        surviving_origins=counts,
        initially_occupied_origins=origin_counts,
        reentered_origins=reentries,
        retained_origin_fraction=[
            k / n if n else None for k, n in zip(counts, origin_counts, strict=True)
        ],
        lateral_msd_nm2=msd,
        initial_cohort_lateral_msd_nm2=cohort_msd,
        signed_slope_nm2_ps=fit.get("slope"),
        initial_cohort_signed_slope_nm2_ps=cohort_fit.get("slope"),
        signed_survivor_minus_cohort_slope_nm2_ps=(
            fit["slope"] - cohort_fit["slope"]
            if same_support and "slope" in fit and "slope" in cohort_fit
            else None
        ),
        candidate_diffusion_cm2_s=survivor_diffusion,
        initial_cohort_diffusion_cm2_s=cohort_diffusion,
        survivor_minus_cohort_cm2_s=paired_difference,
        fit_support=dict(
            requested_lag_points=len(fit_indices),
            survivor_lag_points=len(survivor_support),
            cohort_lag_points=len(cohort_support),
            survivor_lags_ps=[lags[i] for i in survivor_support],
            cohort_lags_ps=[lags[i] for i in cohort_support],
            minimum_surviving_origins=min(counts[i] for i in fit_indices),
            minimum_initial_origins=min(origin_counts[i] for i in fit_indices),
            same_lag_support=same_support,
            paired_difference_status="different_lag_support"
            if not same_support
            else ("fits_unavailable" if paired_difference is None else "descriptive"),
        ),
        diffusion_status="unassessed",
        status=fit.get("reason") or fit.get("status"),
        log_log_exponent=fit.get("log_log_exponent"),
    )


def transport(z, edges, t, disp, normal, selections, window, block, tick=None, *, step_lags=False):
    params = MsdFitParameters(
        dimensions=2, time_unit="ps", msd_unit="nm^2", fit_start=window[0], fit_end=window[1]
    )
    dt = tick or (t[-1] - t[0]) / (len(t) - 1)
    if step_lags and tick is None:
        low, high = inclusive_lag_bounds(*window)
        if params.fit_end > inclusive_lag_bounds(0, t[-1])[1]:
            raise ValueError("transport fit end exceeds verified lag grid")
        limit = int(np.searchsorted(t, high, side="right")) - 1
    else:
        low, high = window[0] - dt * 1e-6, window[1] + dt * 1e-6
        limit = int(np.floor(params.fit_end / dt + 1e-6))
    if (limit >= block and tick is None) or limit < 2 or len(edges) * limit * z.size > 200000000:
        raise ValueError("require 3+ lags within each block and bounded region count")
    lags = (t[: limit + 1] if step_lags and tick is None else dt * np.arange(limit + 1)).tolist()
    # Fit the actual sample grid when the requested endpoints fall between samples.
    selected = [v for v in lags if low <= v <= high]
    if len(selected) < 3:
        raise ValueError("need at least three fit points")
    params = params.model_copy(update=dict(fit_start=selected[0], fit_end=selected[-1]))
    if tick is None:
        block_cuts = np.arange(block, len(t), block)
    else:
        count = (len(t) + block - 1) // block
        boundaries = np.linspace(t[0], t[-1], count + 1)
        block_cuts = np.searchsorted(t, boundaries[1:-1])
    breaks = np.r_[0, block_cuts, len(t)]
    result = dict(
        lag_ps=lags,
        fit_ps=[selected[0], selected[-1]],
        block_basis="observed_time_ps" if tick is not None else "saved_frames",
        block_frame_counts=np.diff(breaks).tolist(),
        limitations="Independent-block SEM. Block boundaries censor events in block means. Residence bounds assume single transitions between saved frames. Survivor-conditioned 2D slopes can be biased by exits, drift and non-diffusive motion.",
    )
    for label, ids in selections.items():
        result[label] = []
        positions = disp[:, ids]
        bins = np.searchsorted(edges, z[:, ids], side="right") - 1
        bins[z[:, ids] == edges[-1]] = len(edges) - 2
        for i in range(len(edges) - 1):
            mask = bins == i
            stats = _region(mask, t, positions, normal, params, lags, tick, entry_block=block)
            parts = []
            for start, stop in pairwise(breaks):
                if stop - start < 2:
                    continue
                s = slice(start, stop)
                parts.append(_region(mask[s], t[s], positions[s], normal[s], params, lags, tick))
            stats["blocks"] = aggregate(parts, blocks=True)
            result[label].append(stats)
    return result


def aggregate(parts, *, blocks=False):
    result = {
        "mean_complete_residence_ps": _summary([row["mean_complete_residence_ps"] for row in parts])
    }
    for key in (
        "signed_slope_nm2_ps",
        "signed_survivor_minus_cohort_slope_nm2_ps",
        "candidate_diffusion_cm2_s",
        "survivor_minus_cohort_cm2_s",
    ):
        fitted = [row for row in parts if row[key] is not None]
        summary = _summary([row[key] for row in fitted])
        if fitted:
            support = [row["fit_support"]["survivor_lags_ps"] for row in fitted]
            if any(
                len(row) != len(support[0])
                or not np.allclose(row, support[0], rtol=1e-5, atol=1e-9)
                for row in support[1:]
            ):
                summary.update(mean=None, sem=None, status="different_lag_support")
            else:
                summary["lags_ps"] = support[0]
        if key.startswith("signed_"):
            summary["negative_members"] = sum(row[key] < 0 for row in fitted)
        result[key] = summary
    # A decreasing curve has no physical candidate D. If its slope was
    # measured, however, averaging just the surviving positive estimates
    # conditions on the sign of the signal (even for the paired contrast).
    for key, signed in (
        ("candidate_diffusion_cm2_s", "signed_slope_nm2_ps"),
        ("survivor_minus_cohort_cm2_s", "signed_survivor_minus_cohort_slope_nm2_ps"),
    ):
        summary = result[key]
        withheld = result[signed]["contributing_replicas"] - summary["contributing_replicas"]
        if withheld:
            summary.update(
                mean=None,
                sem=None,
                status="negative_member_slope",
                withheld_members=withheld,
            )
            summary.pop("lags_ps", None)
    paired = result["survivor_minus_cohort_cm2_s"]
    paired["ci95_cm2_s"] = None
    if paired["sem"] is not None:
        from scipy.stats import t

        radius = paired["sem"] * t.ppf(0.975, paired["contributing_replicas"] - 1)
        paired["ci95_cm2_s"] = [float(paired["mean"] - radius), float(paired["mean"] + radius)]
    if blocks:
        for summary in result.values():
            summary["contributing_blocks"] = summary.pop("contributing_replicas")
    return result


def ensemble(runs):
    if any(not np.allclose(runs[0]["transport"]["fit_ps"], r["transport"]["fit_ps"]) for r in runs):
        return dict(status="incompatible_fit_windows")
    return {
        k: [aggregate(rows) for rows in zip(*(r["transport"][k] for r in runs), strict=True)]
        for k in ("C", "N")
    }
