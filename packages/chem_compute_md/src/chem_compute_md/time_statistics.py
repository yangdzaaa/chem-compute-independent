"""Block estimates for observations sampled on an irregular time grid."""

from decimal import Decimal, DecimalException
from typing import Any

import numpy as np
from numpy.typing import NDArray


def decimal_time_ps(token: str, unit: str) -> float:
    """Scale the original text before rounding once to a binary64 timestamp."""
    exponent = {"fs": -3, "ps": 0, "ns": 3}[unit]
    try:
        return float(Decimal(token).scaleb(exponent)) if exponent else float(token)
    except DecimalException as exc:
        raise ValueError(f"invalid {unit} timestamp") from exc


def within_gap_limit(times: NDArray[np.float64], limit: float) -> bool:
    """Apply the declared limit with only bounded endpoint storage error."""
    if not np.isfinite(limit) or limit <= 0:
        return False
    ulps = _ulp(times, False)
    slack = np.minimum((ulps[:-1] + ulps[1:]) / 2, limit / 4)
    return bool(np.all(np.diff(times) <= limit * (1 + 1e-10) + slack))


def _ulp(times: NDArray[np.float64], single: bool) -> NDArray[np.float64]:
    """Precision of the source timestamps, not of a later working array."""
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.abs(times)
        return np.asarray(np.spacing(values.astype(np.float32) if single else values), float)


def aligned_times(
    grid: NDArray[np.float64], times: NDArray[np.float64], *, single: bool, atol: float
) -> bool:
    """Match an auxiliary trace to frames, never to a neighbouring observation."""
    if grid.shape != times.shape or not np.isfinite(grid).all() or np.any(np.diff(grid) <= 0):
        return False
    limit = np.diff(times).min() / 4
    tolerance = np.minimum(limit, atol + (_ulp(times, single) + _ulp(grid, False)) / 2)
    return bool(np.all(np.abs(grid - times) <= tolerance))


def check_cadence(
    times: NDArray[np.float64],
    state: dict[str, float],
    *,
    single: bool = False,
    interval_tolerance: float | None = None,
) -> None:
    """Intersect feasible periods from one fixed origin, also across resumed reads.

    A rounded offset has at most half a storage ULP at each endpoint.
    The previous 1e-7 ps allowance for decimal input is bounded by the
    reader's relative interval tolerance, independently of absolute time.
    """
    count = int(state.get("count", 0))
    first = state.setdefault("first", float(times[0]))
    previous = state.get("previous")
    joined = times if previous is None else np.r_[previous, times]
    state.update(count=count + len(times), previous=float(times[-1]))
    if len(joined) < 2:
        return
    gaps = np.diff(joined)
    if np.any(gaps <= 0) or not np.isfinite(gaps).all():
        raise ValueError("require uniformly increasing frame times without time reset")
    ulps = _ulp(joined, single)
    pair_ulp = (ulps[:-1] + ulps[1:]) / 2
    if not np.isfinite(ulps).all() or np.any(pair_ulp >= gaps / 2):
        raise ValueError(
            "time precision cannot distinguish saved frames; restore higher-precision "
            "times or use a verified step_clock where supported"
        )
    delta = state.setdefault("initial_gap", float(gaps[0]))
    elapsed = joined[1:] - first
    index = np.arange(max(1, count), count + len(times), dtype=float)
    rounding = (ulps[1:] + state.setdefault("first_ulp", float(ulps[0]))) / 2
    allowance = (
        min(1e-7, delta * 1e-5)
        if interval_tolerance is None
        else min(delta / 8, interval_tolerance)
    )
    tolerance = rounding + allowance + np.spacing(elapsed)
    # A local jump can be inconsistent even when both endpoints separately
    # look consistent with the first record. Intersect both sets of bounds.
    local = pair_ulp + allowance + np.spacing(gaps)
    lower = max(
        state.get("lower", 0.0),
        float(np.max((elapsed - tolerance) / index)),
        float(np.max(gaps - local)),
    )
    upper = min(
        state.get("upper", np.inf),
        float(np.min((elapsed + tolerance) / index)),
        float(np.min(gaps + local)),
    )
    if not np.isfinite([lower, upper]).all() or lower > upper:
        raise ValueError(
            "require uniformly increasing frame times; time reset or missing saved frame"
        )
    state.update(lower=lower, upper=upper)


def tick_indices(
    times: NDArray[np.float64],
    first: float,
    tick: float,
    max_interval: float,
    *,
    single: bool = False,
) -> NDArray[np.float64]:
    source = _ulp(np.r_[first, times], single)
    tolerance = (source[0] + source[1:]) / 2 + min(1e-7, tick * 1e-5)
    offsets = times - first
    ticks = np.rint(offsets / tick)
    if (
        not np.isfinite(tolerance).all()
        or np.any(tolerance >= tick / 2)
        or np.any(np.diff(ticks) <= 0)
        or np.any(np.diff(ticks) * tick > max_interval + np.spacing(max_interval))
        or not np.allclose(offsets, ticks * tick, rtol=0, atol=tolerance)
    ):
        raise ValueError("time outside declared tick grid or gap bound (possible missing frame)")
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


def survival_from_follow_up(
    exits: Any, censored: Any, counts: Any = None, *, horizon_ps: float | None = None
) -> dict[str, Any]:
    """Kaplan-Meier integral with optional multiplicities for completed durations."""
    exits, censored = np.asarray(exits, float), np.asarray(censored, float)
    counts = np.ones(len(exits), dtype=int) if counts is None else np.asarray(counts, int)
    failures = int(counts.sum())
    result:dict[str,Any] = dict(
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
            np.linspace(0.0, times[-1] - times[0], count + 1)[1:-1],
            times[starts] - times[0],
            side="right",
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
    times = times - times[0]
    boundaries = np.linspace(0.0, times[-1], count + 1)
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
