"""Descriptive lateral transport conditioned on continuous slab membership."""

from itertools import pairwise

import numpy as np

from chem_compute_md.hbond_dynamics import _summary
from chem_compute_md.msd_fit import MsdFitParameters, fit_msd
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
    if tick is not None:
        from chem_compute_md.hbond_dynamics import observed_pairs

        for start, stop, survived in observed_pairs(mask, t, tick, len(lags) - 1):
            row, col = np.where(survived)
            counts.append(len(row))
            delta = disp[stop[row], col] - disp[start[row], col]
            msd.append(
                float((np.cross(delta, normal[start[row]]) ** 2).sum(axis=1).mean())
                if len(row)
                else None
            )
    for lag in range(len(lags) if tick is None else 0):
        if lag:
            alive = alive[:-1] & mask[lag:]
        row, col = np.where(alive)
        counts.append(len(row))
        delta = disp[row + lag, col] - disp[row, col]
        msd.append(
            float((np.cross(delta, normal[row]) ** 2).sum(axis=1).mean()) if len(row) else None
        )
    if tick is not None:
        points = [(lag, v) for lag, v in zip(lags, msd, strict=True) if v is not None]
        fit = fit_msd([p[0] for p in points], [p[1] for p in points], params)
    else:
        fit = fit_msd(lags, msd, params) if None not in msd else {"reason": "no_continuous_origins"}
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
        lateral_msd_nm2=msd,
        candidate_diffusion_cm2_s=fit.get("candidate_diffusion_cm2_s"),
        status=fit.get("reason") or fit.get("status"),
        log_log_exponent=fit.get("log_log_exponent"),
    )


def transport(z, edges, t, disp, normal, selections, window, block, tick=None):
    params = MsdFitParameters(
        dimensions=2, time_unit="ps", msd_unit="nm^2", fit_start=window[0], fit_end=window[1]
    )
    dt = tick or (t[-1] - t[0]) / (len(t) - 1)
    limit = int(np.floor(params.fit_end / dt + 1e-6))
    if (limit >= block and tick is None) or limit < 2 or len(edges) * limit * z.size > 200000000:
        raise ValueError("require 3+ lags within each block and bounded region count")
    lags = (dt * np.arange(limit + 1)).tolist()
    # Fit the actual sample grid when the requested endpoints fall between samples.
    selected = [v for v in lags if window[0] - dt * 1e-6 <= v <= window[1] + dt * 1e-6]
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
            stats["blocks"] = aggregate(parts)
            result[label].append(stats)
    return result


def aggregate(parts):
    return {
        key: _summary([row[key] for row in parts])
        for key in ("candidate_diffusion_cm2_s", "mean_complete_residence_ps")
    }


def ensemble(runs):
    if any(not np.allclose(runs[0]["transport"]["fit_ps"], r["transport"]["fit_ps"]) for r in runs):
        return dict(status="incompatible_fit_windows")
    return {
        k: [aggregate(rows) for rows in zip(*(r["transport"][k] for r in runs), strict=True)]
        for k in ("C", "N")
    }
