"""Block estimates for observations sampled on an irregular time grid."""

import numpy as np


def tick_indices(times, first, tick, max_interval):
    tolerance = max(1e-7, 2 * float(np.spacing(np.float32(np.abs(times).max()))))
    offsets = times - first
    ticks = np.rint(offsets / tick)
    if (
        tolerance >= tick / 2
        or np.any(np.diff(ticks) <= 0)
        or np.any(np.diff(times) > max_interval + tolerance)
        or not np.allclose(offsets, ticks * tick, rtol=0, atol=tolerance)
    ):
        raise ValueError("time outside declared tick grid or gap bound")
    return ticks


def residence_bounds(times, entries, exits):
    """Mean resolution bounds assuming single transitions between saved frames."""
    if not len(entries):
        return None
    return [
        float((times[exits - 1] - times[entries]).mean()),
        float((times[exits] - times[entries - 1]).mean()),
    ]


def residence_survival(times, starts, stops, *, horizon_ps=None):
    """Kaplan-Meier estimate for observed entries, with administrative right censoring."""
    observed = starts > 0
    start, stop = starts[observed], stops[observed]
    exited = stop < len(times)
    follow_up = times[np.minimum(stop, len(times) - 1)] - times[start]
    return survival_from_follow_up(follow_up[exited], follow_up[~exited], horizon_ps=horizon_ps)


def survival_from_follow_up(exits, censored, counts=None, *, horizon_ps=None):
    """Kaplan-Meier integral with optional multiplicities for completed durations."""
    exits, censored = np.asarray(exits, float), np.asarray(censored, float)
    counts = np.ones(len(exits), dtype=int) if counts is None else np.asarray(counts, int)
    failures = int(counts.sum())
    result = dict(
        entry_events=failures + len(censored),
        exits_observed=failures,
        known_entry_right_censored=len(censored),
        horizon_ps=None,
        restricted_mean_ps=None,
        survival_at_horizon=None,
        survival_at_horizon_ci95=None,
        status="no_positive_follow_up",
    )
    horizon = float(max(exits.max(initial=0), censored.max(initial=0)))
    administrative = 0
    if horizon_ps is not None:
        if not np.isfinite(horizon_ps) or horizon_ps <= 0:
            raise ValueError("residence horizon must be positive finite ps")
        result.update(requested_horizon_ps=horizon_ps, observed_follow_up_limit_ps=horizon)
        if horizon_ps > horizon:
            return result | dict(status="insufficient_follow_up")
        horizon = horizon_ps
        within = exits <= horizon
        administrative = int(counts[~within].sum())
        exits, counts = exits[within], counts[within]
        beyond = int(np.count_nonzero(censored > horizon))
        censored = np.minimum(censored, horizon)
        failures -= administrative
        result.update(
            exits_observed=failures,
            administratively_censored=administrative + beyond,
        )
    if not horizon:
        return result
    result.update(
        horizon_ps=horizon,
        restricted_mean_ps=horizon,
        survival_at_horizon=1.0,
        status="no_observed_exits",
    )
    if failures:
        times = np.r_[exits, censored, horizon] if administrative else np.r_[exits, censored]
        durations, index = np.unique(times, return_inverse=True)
        events = np.bincount(index[: len(exits)], weights=counts, minlength=len(durations))
        population = events + np.bincount(
            index[len(exits) : len(exits) + len(censored)], minlength=len(durations)
        )
        population[-1] += administrative
        at_risk = np.cumsum(population[::-1])[::-1]
        survival = np.cumprod(1 - events / at_risk)
        result.update(
            restricted_mean_ps=float(np.diff(durations, prepend=0) @ np.r_[1.0, survival[:-1]]),
            survival_at_horizon=float(survival[-1]),
            status="estimated",
        )
        terminal = float(survival[-1])
        if 0 < terminal < 1:
            # Greenwood variance on the complementary log-log scale.
            variance = np.sum(events / (at_risk * (at_risk - events)))
            center = np.log(-np.log(terminal))
            half_width = 1.959963984540054 * np.sqrt(variance) / abs(np.log(terminal))
            limit = np.exp(-np.exp(np.clip([center + half_width, center - half_width], -700, 700)))
            result.update(
                survival_at_horizon_ci95=limit.tolist(),
                survival_ci_assumption="95% pointwise Greenwood log-log interval, conditional on independent observed-entry spells",
            )
    return result


def residence_error(times, starts, durations, width, elapsed=False):
    """Delete one entry block at a time without splitting dwell events."""
    count = (len(times) + width - 1) // width
    ids = (
        np.searchsorted(
            np.linspace(times[0], times[-1], count + 1)[1:-1], times[starts], side="right"
        )
        if elapsed
        else starts // width
    )
    entries = np.bincount(ids, minlength=count)
    sums = np.bincount(ids, weights=durations, minlength=count)
    support = int(np.count_nonzero(entries))
    result = dict(entry_blocks=support, residence_jackknife_sem_ps=None)
    if not support:
        return dict(**result, residence_status="no_complete_events")
    if support < 2 or count < 4:
        return dict(**result, residence_status="insufficient_entry_blocks")
    estimates = (durations.sum() - sums) / (len(durations) - entries)
    return dict(
        entry_blocks=support,
        residence_status="conditional_on_independent_entry_blocks",
        residence_jackknife_sem_ps=float(np.sqrt(count - 1) * estimates.std()),
    )


def elapsed_blocks(times, samples, count):
    """Integrate left-held samples over equal durations inside the observed span."""
    boundaries = np.linspace(times[0], times[-1], count + 1)
    index = np.clip(np.searchsorted(times, boundaries, side="right") - 1, 0, len(times) - 2)
    delta = np.diff(times)[:, None]
    integral = np.concatenate(
        [np.zeros((1, samples.shape[1])), np.cumsum(samples[:-1] * delta, axis=0)]
    )
    at_boundary = integral[index] + samples[index] * (boundaries - times[index])[:, None]
    return np.diff(at_boundary, axis=0) / ((times[-1] - times[0]) / count)


def elapsed_orientation(times, inside, cosine, count):
    """Average over the observed time spent inside a layer, per selected site."""
    numerator = np.where(inside, cosine, 0).sum(axis=1, keepdims=True)
    denominator = inside.sum(axis=1, keepdims=True)
    blocks = elapsed_blocks(times, np.column_stack((numerator, denominator)), count)
    total, exposure = blocks.sum(axis=0)
    if exposure <= 0:
        return None, None
    remaining = exposure - blocks[:, 1]
    sem = None
    if np.all(remaining > 0) and np.count_nonzero(blocks[:, 1] > 0) >= 2:
        leave_one_out = (total - blocks[:, 0]) / remaining
        sem = float(np.sqrt(count - 1) * leave_one_out.std())
    return float(total / exposure), sem
