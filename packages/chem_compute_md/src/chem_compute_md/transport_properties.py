"""Green-Kubo and Einstein-Helfand transport diagnostics."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from typing import Any

import numpy as np
from chem_compute_core.contracts import ContinuationMismatch
from numpy.typing import ArrayLike, NDArray
from scipy.constants import Boltzmann, elementary_charge

from chem_compute_md.time_statistics import check_cadence, within_gap_limit
from chem_compute_md.trajectory_state import ANALYSIS_REFS, json_state_numbers

Record = dict[str, Any]


def _series(values: ArrayLike, name: str, minimum: int = 16) -> NDArray[np.float64]:
    data = np.asarray(values, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, None]
    if (
        data.ndim != 2
        or data.shape[0] < minimum
        or data.shape[1] not in (1, 3, 6)
        or not np.isfinite(data).all()
    ):
        raise ValueError(
            f"{name} requires at least {minimum} finite scalar, vector or tensor samples"
        )
    return data


def _blocks(values, count):
    if count is None:
        return [values]
    if type(count) is not int or not 2 <= count <= 64 or len(values) % count:
        raise ValueError("blocks must divide the series and be between 2 and 64")
    return list(np.split(values, count))


def _lag_products(values, max_lag):
    n = len(values)
    if max_lag <= 8:
        return np.asarray([
            np.einsum("nc,nc->c", values[:n - lag], values[lag:])
            for lag in range(max_lag + 1)
        ])
    from scipy.signal import correlate

    return np.column_stack([correlate(x, x, mode="full")[n - 1 : n + max_lag] for x in values.T])


def _acf(values, max_lag):
    centered = values - values.mean(axis=0, keepdims=True)
    counts = len(values) - np.arange(max_lag + 1)
    return _lag_products(centered, max_lag) / counts[:, None]


def _integral(
    time: NDArray[np.float64], acf: NDArray[np.float64]
) -> NDArray[np.float64]:
    from scipy.integrate import cumulative_trapezoid

    return np.vstack((np.zeros((1, acf.shape[1])), cumulative_trapezoid(acf, time, axis=0)))


def _time_grid(spec, values, method):
    time = np.asarray(spec["time_ps"], dtype=float)
    if (
        time.ndim != 1
        or len(time) != len(values)
        or not np.isfinite(time).all()
        or np.any(np.diff(time) <= 0)
    ):
        raise ValueError("time_ps must be strictly increasing and match the signal rows")
    if "max_sample_gap_ps" in spec:
        limit = spec["max_sample_gap_ps"]
        _check_gap_limit(time, limit)
    if spec.get("variable_volume", False):
        raise ValueError(f"{method} requires a fixed-volume segment")
    return time


def _check_gap_limit(time: NDArray[np.float64], limit: float) -> None:
    if not within_gap_limit(time, limit):
        raise ValueError("The time grid exceeds max_sample_gap_ps or its limit is invalid")


def _uniform_period(
    time: NDArray[np.float64], cadence: dict[str, float], method: str = "Green-Kubo"
) -> float:
    try:
        check_cadence(time, cadence)
    except ValueError as exc:
        raise ValueError(f"{method} requires uniform time spacing: {exc}") from exc
    return (cadence["previous"] - cadence["first"]) / (cadence["count"] - 1)


def _period_roundoff(cadence: dict[str, float]) -> float:
    """Rounding of the two saved times used to estimate the mean interval."""
    intervals = cadence.get("count", 0) - 1
    if intervals < 1:
        return 0.0
    return (math.ulp(cadence["first"]) + math.ulp(cadence["previous"])) / (2 * intervals)


def _components(kind, values, unit):
    if kind == "viscosity":
        if unit != "bar":
            raise ValueError("viscosity expects pressure/stress in bar")
        return {1: ["shear"], 3: ["xy", "xz", "yz"], 6: ["xy", "xz", "yz"]}[values.shape[1]]
    if kind != "conductivity":
        raise ValueError("property must be viscosity or conductivity")
    if unit != "e_nm_ps":
        raise ValueError("conductivity expects total charge current in e nm/ps")
    if values.shape[1] == 6:
        raise ValueError("Total charge current requires one or three components")
    return ["current"] if values.shape[1] == 1 else ["jx", "jy", "jz"]


def _si_factor(spec: Record) -> float:
    temperature = float(spec["temperature_k"])
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature_k must be positive")
    volume_nm3 = float(spec["volume_nm3"])
    if not math.isfinite(volume_nm3) or volume_nm3 <= 0:
        raise ValueError("volume_nm3 must be positive")
    if spec["property"] == "viscosity":
        # V/(k_B T) times integrated shear stress correlation in SI, then Pa s to mPa s.
        return float(volume_nm3 * 1e-27 * 1e10 * 1e-12 * 1e3 / (Boltzmann * temperature))
    return float(
        (elementary_charge * 1e3) ** 2 * 1e-12 / (volume_nm3 * 1e-27 * Boltzmann * temperature)
    )


def _interval_mask(
    time: NDArray[np.float64],
    bounds: list[float],
    name: str,
    period_roundoff: float = 0.0,
) -> NDArray[np.bool_]:
    start, end = bounds
    dt = time[1] - time[0]
    # Each lag is k times the estimated period. Match a requested endpoint
    # within storage precision, never as far as the next observation.
    slack = np.minimum(dt / 4, 1e-10 * dt + np.arange(len(time)) * period_roundoff)
    if not (0 <= start < end <= time[-1] + slack[-1]):
        raise ValueError(f"{name} interval is outside the evaluated lag range")
    selection = (time >= start - slack) & (time <= end + slack)
    if np.count_nonzero(selection) < 3:
        raise ValueError(f"{name} needs at least three lag points")
    return np.asarray(selection, dtype=bool)


def _curve_sections(spec, result, **curves):
    length = len(curves["lag_ps"])
    page = spec.get("curve_page")
    if page is None:
        result.update({name: values.tolist() for name, values in curves.items()})
        return
    bounds, result["curve_page"] = curve_bounds(page, length)
    result.update({name: values[bounds].tolist() for name, values in curves.items()})


def curve_bounds(page: Record, length: int) -> tuple[slice, Record]:
    offset, limit = page.get("offset", 0), page.get("limit", 128)
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 0 <= limit <= 2048:
        raise ValueError("curve_page requires offset >= 0 and a limit of 0-2048")
    stop = min(offset + limit, length)
    return slice(offset, stop), dict(
        total=length,
        offset=offset,
        count=max(0, stop - offset),
        next_offset=stop if limit and stop < length else None,
    )


def _block_uncertainty(estimates: ArrayLike) -> Record:
    from scipy.stats import t

    estimates = np.asarray(estimates, dtype=float)
    sem = estimates.std(axis=0, ddof=1) / math.sqrt(len(estimates))
    mean = estimates.mean(axis=0)
    half_width = sem * t.ppf(0.975, len(estimates) - 1)
    return dict(
        estimates=estimates.tolist(),
        sem=sem.tolist(),
        ci95=np.column_stack((mean - half_width, mean + half_width)).tolist(),
        status="descriptive_blocks",
    )


def _current_contributions(spec, total):
    currents = spec.get("current_contributors")
    if currents is None:
        return {}
    if spec["property"] != "conductivity" or not 2 <= len(currents) <= 32:
        raise ValueError("current_contributors requires conductivity and 2-32 additive currents")
    parts = {name: _series(series, name) for name, series in currents.items()}
    if any(data.shape != total.shape for data in parts.values()):
        raise ValueError("Each current contributor must match the total current shape")
    if not np.allclose(sum(parts.values()), total, rtol=1e-7, atol=1e-10):
        raise ValueError(
            "current_contributors must sum to the supplied total current at every frame"
        )
    return parts


def _decomposition(
    total: NDArray[np.float64], parts: dict[str, NDArray[np.float64]]
) -> Record:
    aggregate_auto = np.sum(list(parts.values()), axis=0)
    return dict(
        contributor_auto={name: estimate.tolist() for name, estimate in parts.items()},
        aggregate_auto=aggregate_auto.tolist(),
        aggregate_cross=(total - aggregate_auto).tolist(),
    )


def _gk_digest(state):
    encoded = json.dumps(state, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _restore_gk_moments(prior, checksum):
    """Check clock and moment invariants even for a re-encoded receipt."""
    try:
        if not checksum or checksum != _gk_digest(prior):
            raise ContinuationMismatch("Invalid Green-Kubo stream state digest", "gk_stream_state")
        signature = prior["signature"]
        version = signature["version"]
        total = prior["samples"]
        dt = prior["dt_ps"]
        last = prior["last_time_ps"]
        if (
            type(version) is not int or version not in (1, 2)
            or type(total) is not int or total < 2
            or type(dt) not in (int, float) or dt <= 0
            or type(last) not in (int, float)
            or any(type(value) is bool for value in signature.values())
        ):
            raise ValueError
        if version == 2:
            clock = prior["cadence"]
            count = clock["count"]
            # A v1 stream upgraded at a seam has fewer clock points than samples.
            if (
                type(count) is not int or not 2 <= count <= total
                or any(type(clock[k]) not in (int, float) for k in (
                    "first", "previous", "lower", "upper", "first_ulp"
                ))
                or clock["previous"] != last
                or clock["first_ulp"] != math.ulp(clock["first"])
                or clock["lower"] > clock["upper"]
                or (float(last) - float(clock["first"])) / (count - 1) != dt
            ):
                raise ValueError
        moments = {}
        for name in ("head", "tail", "reference", "sum", "products", "last_values"):
            data = np.asarray(prior[name])
            if data.dtype.kind not in "iuf" or not np.isfinite(data).all():
                raise ValueError
            moments[name] = data.astype(float, copy=False)
        return moments
    except ContinuationMismatch:
        raise
    except (TypeError, ValueError, KeyError, OverflowError) as exc:
        raise ContinuationMismatch("Invalid Green-Kubo stream state", "gk_stream_state") from exc


def _gk_stream_correlation(spec, values, time, max_lag):
    if not isinstance(spec["gk_stream_state"], dict):
        raise ContinuationMismatch("Invalid Green-Kubo stream state", "gk_stream_state")
    prior = dict(spec["gk_stream_state"])
    signature = dict(
        version=2,
        property=spec["property"],
        observable_unit=spec["observable_unit"],
        volume_nm3=spec["volume_nm3"],
        temperature_k=spec["temperature_k"],
        max_lag=max_lag,
        components=values.shape[1],
        max_sample_gap_ps=spec.get("max_sample_gap_ps"),
        **{key: spec.get(key) for key in (*ANALYSIS_REFS, "trajectory_ref", "replica_id")},
    )
    cadence = {}
    if prior:
        checksum = prior.pop("sha256", None)
        moments = _restore_gk_moments(prior, checksum)
        previous = prior["signature"]
        legacy = previous.get("version") == 1
        # V1 only recorded sampling_ref. Never backfill a new attribution
        # for moments whose original source is not in the receipt.
        changed = [
            key for key, value in signature.items()
            if not (legacy and key == "version") and previous.get(key) != value
        ]
        if changed:
            raise ContinuationMismatch(
                f"Green-Kubo stream settings changed ({', '.join(changed)}). "
                "Restore the original source and state or rebuild from the first sample.",
                "gk_stream_state", *("observable" if k == "components" else k for k in changed),
            )
        dt = prior["dt_ps"]
        last_time = prior["last_time_ps"]
        cadence = (
            dict(first=last_time, previous=last_time, count=1)
            if legacy else dict(prior["cadence"])
        )
        repeat = abs(time[0] - last_time) <= 1e-8 * dt
        reference = moments["reference"]
        head = moments["head"]
        tail = moments["tail"]
        sums = moments["sum"]
        products = moments["products"]
        last_values = moments["last_values"]
        total = prior["samples"]
        if (
            tail.shape != (max_lag, values.shape[1])
            or head.shape != tail.shape
            or products.shape != (max_lag + 1, values.shape[1])
            or sums.shape != reference.shape
            or reference.shape != values.shape[1:]
            or last_values.shape != reference.shape
            or not np.array_equal(last_values - reference, tail[-1])
            or total < max_lag + 2
        ):
            raise ContinuationMismatch(
                "Invalid Green-Kubo stream state dimensions or boundary", "gk_stream_state"
            )
        if repeat:
            if not np.array_equal(values[0], last_values):
                raise ContinuationMismatch(
                    "Green-Kubo stream duplicate boundary sample has changed",
                    "gk_stream_state", "observable",
                )
            values = values[1:]
            time = time[1:]
        if len(time):
            gap = time[0] - last_time
            # V2 carries the full clock intersection, so the seam gets
            # exactly the same precision test as every interior sample.
            # V1 only supplies its original dt and the last timestamp.
            if legacy:
                rounding = (math.ulp(last_time) + math.ulp(float(time[0]))) / 2
                slack = min(dt / 4, 1e-8 * dt + rounding)
                cadence.update(lower=dt - slack, upper=dt + slack, initial_gap=dt)
            if abs(gap - dt) > dt / 4:
                raise ContinuationMismatch(
                    "Green-Kubo stream requires an adjacent sample or one identical boundary row",
                    "gk_stream_state", "time_ps",
                )
            try:
                if "max_sample_gap_ps" in spec:
                    _check_gap_limit(np.asarray([last_time, time[0]]), spec["max_sample_gap_ps"])
                dt = _uniform_period(time, cadence)
            except ValueError as exc:
                raise ContinuationMismatch(str(exc), "gk_stream_state", "time_ps") from exc
        centered = values - reference
        if len(values):
            combined = np.concatenate((tail, centered))
            products += _lag_products(combined, max_lag)
            products[:-1] -= _lag_products(tail, max_lag - 1)
            tail = combined[-max_lag:]
            sums += centered.sum(axis=0)
    else:
        repeat = False
        total = 0
        dt = _uniform_period(time, cadence)
        reference = values[0]
        centered = values - reference
        head = centered[:max_lag]
        tail = centered[-max_lag:]
        sums = centered.sum(axis=0)
        products = _lag_products(centered, max_lag)
    total += len(values)
    counts = total - np.arange(max_lag + 1)
    ends = np.vstack((np.zeros_like(sums), np.cumsum(head + tail[::-1], axis=0)))
    mean = sums / total
    correlation = (products - mean * (2 * sums - ends) + counts[:, None] * mean**2) / counts[
        :, None
    ]
    if not np.isfinite(correlation).all():
        raise ValueError("Green-Kubo streaming moments overflowed")
    if not len(values):
        return correlation, dt, prior | {"sha256": checksum}, 0, int(repeat)
    state = dict(
        signature=signature,
        cadence=cadence,
        dt_ps=float(dt),
        last_time_ps=float(time[-1]),
        samples=int(total),
        last_values=values[-1].tolist(),
        reference=reference.tolist(),
        head=head.tolist(),
        tail=tail.tolist(),
        sum=sums.tolist(),
        products=products.tolist(),
    )
    state = json_state_numbers(state)
    return correlation, dt, state | {"sha256": _gk_digest(state)}, len(values), int(repeat)


def plateau_statistics(
    lag_time: NDArray[np.float64],
    running: NDArray[np.float64],
    plateau: NDArray[np.bool_],
    tolerance: float | None,
) -> Record:
    window = running[plateau]
    summary: Record = dict(
        status="descriptive_window",
        lag_bounds_ps=lag_time[plateau][[0, -1]].tolist(),
        lag_point_count=len(window),
        mean=window.mean(axis=0).tolist(),
        slope_per_ps=np.polyfit(lag_time[plateau], window, 1)[0].tolist(),
        endpoint_change=(window[-1] - window[0]).tolist(),
    )
    if tolerance is not None:
        span = np.ptp(window, axis=0)
        summary.update(
            tolerance=tolerance,
            span=span.tolist(),
            component_within_tolerance=(span <= tolerance).tolist(),
        )
    return summary


def green_kubo(spec):
    if "lags_ps" in spec:
        raise ValueError("lags_ps applies to Einstein-Helfand")
    streaming = "gk_stream_state" in spec
    prior = spec.get("gk_stream_state")
    if streaming and (
        spec.get("blocks") is not None or spec.get("current_contributors") is not None
    ):
        raise ValueError(
            "Green-Kubo stream currently supports the total signal without block estimates"
        )
    values = _series(spec["observable"], "observable", 1 if prior else 16)
    raw_time = _time_grid(spec, values, "Green-Kubo")
    kind = spec["property"]
    labels = _components(kind, values, spec["observable_unit"])
    factor = _si_factor(spec)
    contributors = _current_contributions(spec, values)
    max_lag = spec.get("max_lag", len(values) // 2)
    if streaming and (
        "max_lag" not in spec or type(max_lag) is not int or not 1 <= max_lag <= 1024
    ):
        raise ValueError("Green-Kubo stream requires an explicit max_lag in 1-1024")
    if type(max_lag) is not int or max_lag < 1 or (not prior and max_lag >= len(values) - 1):
        raise ValueError("max_lag must be a positive integer below the series length")
    cadence = {}
    if streaming:
        acf, dt, state, new_samples, repeated = _gk_stream_correlation(
            spec, values, raw_time, max_lag
        )
        cadence = state.get("cadence", {})
    else:
        dt = _uniform_period(raw_time, cadence)
        acf = _acf(values, max_lag)
    lag_time = np.arange(max_lag + 1) * dt
    plateau_window = spec.get("plateau_window_ps")
    tolerance = spec.get("plateau_tolerance")
    if tolerance is not None and (
        plateau_window is None or not math.isfinite(tolerance) or tolerance <= 0
    ):
        raise ValueError("plateau_tolerance requires plateau_window_ps and a positive tolerance")
    plateau = (
        _interval_mask(lag_time, plateau_window, "Green-Kubo plateau", _period_roundoff(cadence))
        if plateau_window is not None
        else None
    )
    series_blocks = _blocks(values, spec["blocks"]) if spec.get("blocks") is not None else []
    if series_blocks and (len(series_blocks[0]) < 16 or max_lag >= len(series_blocks[0]) - 1):
        raise ValueError("Use at least 16 samples per block and a shorter max_lag or longer blocks")
    integral = _integral(lag_time, acf)
    # Preserve all tensor correlations for readback, but convert only the shear components.
    running = integral[:, -len(labels) :] * factor
    raw_unit = "bar^2" if kind == "viscosity" else "(e nm/ps)^2"
    result = dict(
        method="green_kubo",
        property=kind,
        units="mPa*s" if kind == "viscosity" else "S/m",
        estimate=running[-1].tolist(),
        correlation_units=raw_unit,
        cumulative_integral_units=raw_unit + " ps",
        integral_to_estimate_factor=factor,
        running_note="running_estimate uses components in estimate units; cumulative_integral and correlation use correlation_components. Lag pairs overlap and are not independent samples.",
        components=labels,
        correlation_components=(["xx", "yy", "zz", *labels] if values.shape[1] == 6 else labels),
        volume_nm3=float(spec["volume_nm3"]),
        temperature_k=float(spec["temperature_k"]),
        block_count=spec.get("blocks"),
        qualification="not_evaluated",
        limitations="The integral at max_lag is descriptive. A plateau, equilibrium, volume convention, tensor symmetrization and independent block agreement must be checked before a transport claim.",
    )
    total = state["samples"] if streaming else len(values)
    _curve_sections(
        spec,
        result,
        lag_ps=lag_time,
        correlation=acf,
        cumulative_integral=integral,
        lag_pair_counts=total - np.arange(len(lag_time)),
        running_estimate=running,
    )
    if streaming:
        result.update(
            gk_stream_state=state,
            stream_samples=dict(
                total=state["samples"], appended=new_samples, boundary_duplicates=repeated
            ),
        )
    if plateau is not None:
        result["plateau"] = plateau_statistics(lag_time, running, plateau, tolerance)
    if contributors:

        def summarize(curve):
            return curve[-1] if plateau is None else curve[plateau].mean(axis=0)

        parts = {
            name: summarize(_integral(lag_time, _acf(current, max_lag)) * factor)
            for name, current in contributors.items()
        }
        result["current_decomposition"] = _decomposition(summarize(running), parts)
        result["current_decomposition"]["units"] = result["units"]
        result["current_decomposition"]["statistic"] = (
            "endpoint" if plateau is None else "plateau_mean"
        )
    if series_blocks:
        block_curves = [
            _integral(lag_time, _acf(block[:, -len(labels) :], max_lag)) * factor
            for block in series_blocks
        ]
        result["block_uncertainty"] = _block_uncertainty([curve[-1] for curve in block_curves])
        if plateau is not None:
            result["plateau"]["block_uncertainty"] = _block_uncertainty(
                [curve[plateau].mean(axis=0) for curve in block_curves]
            )
    return result


def _helfand_msd(time, values):
    from scipy.integrate import cumulative_trapezoid

    position = cumulative_trapezoid(values, dx=time[1] - time[0], axis=0, initial=0)
    counts = len(values) - np.arange(len(time))
    if len(time) <= 9:
        # Differences avoid cancellation between large squared cumulative moments.
        msd = np.zeros((len(time), values.shape[1]))
        for lag in range(1, len(time)):
            displacement = position[lag:] - position[:-lag]
            msd[lag] = np.einsum("nc,nc->c", displacement, displacement) / counts[lag]
        return msd, counts
    position -= position.mean(axis=0, keepdims=True)
    prefix = np.vstack((np.zeros_like(position[:1]), np.cumsum(position**2, axis=0)))
    # Sum [G(t + lag) - G(t)]^2 over all starts without enumerating frame pairs.
    squares = prefix[counts] + prefix[-1] - prefix[len(values) - counts]
    msd = (squares - 2 * _lag_products(position, len(time) - 1)) / counts[:, None]
    msd[0] = 0
    return np.maximum(msd, 0), counts


def _helfand_fit_support(
    time: NDArray[np.float64],
    msd: NDArray[np.float64],
    counts: NDArray[np.int64],
    slopes: NDArray[np.float64],
) -> Record:
    """Report finite-length support and whether the fit changes across its interval."""
    midpoint = len(time) // 2
    half_slopes = None
    if len(time) >= 5:
        half_slopes = [
            np.polyfit(time[interval], msd[interval], 1)[0].tolist()
            for interval in (slice(None, midpoint + 1), slice(midpoint, None))
        ]
    exponents = []
    for values in msd.T:
        positive = (time > 0) & (values > 0)
        exponent = None
        if np.count_nonzero(positive) >= 3:
            exponent = float(np.polyfit(np.log(time[positive]), np.log(values[positive]), 1)[0])
        exponents.append(exponent)
    return dict(
        status="single_origin_at_longest_fit_lag" if counts[-1] < 2 else "descriptive",
        origin_count_at_shortest_lag=int(counts[0]),
        origin_count_at_longest_lag=int(counts[-1]),
        log_log_exponents=exponents,
        first_and_second_half_slopes=half_slopes,
        nonpositive_slope_components=np.flatnonzero(slopes <= 0).tolist(),
    )


def _irregular_helfand_msd(time, lag_times, values):
    from scipy.integrate import cumulative_trapezoid

    steps = np.diff(time)
    slopes = np.diff(values, axis=0) / steps[:, None]
    moments = cumulative_trapezoid(values, time, axis=0, initial=0)
    msd = np.empty((len(lag_times), values.shape[1]))
    counts = np.empty(len(lag_times), dtype=int)
    for row, lag in enumerate(lag_times):
        end = time + lag
        # Roundoff at the last available frame must not drop a valid origin.
        count = int(np.searchsorted(end, time[-1] + 8 * np.spacing(time[-1]), side="right"))
        counts[row] = count
        end = np.minimum(end[:count], time[-1])
        left = np.clip(np.searchsorted(time, end, side="right") - 1, 0, len(time) - 2)
        dx = (end - time[left])[:, None]
        displacement = (moments[left] - moments[:count]) + dx * (
            values[left] + slopes[left] * dx / 2
        )
        msd[row] = (displacement**2).mean(axis=0)
    msd[0] = 0
    return msd, counts


def fit_helfand_moments(
    kind: str,
    labels: list[str],
    fit_bounds: list[float],
    fit_time: NDArray[np.float64],
    msd: NDArray[np.float64],
    counts: NDArray[np.int64],
) -> Record:
    """Fit the actual lag support, whether directly calculated or archived."""
    slopes = np.polyfit(fit_time, msd, 1)[0]
    return dict(
        method="einstein_helfand",
        property=kind,
        components=labels,
        msd_flux_units=slopes.tolist(),
        fit_slope=slopes.tolist(),
        fit_interval_ps=fit_bounds,
        fit_lag_bounds_ps=fit_time[[0, -1]].tolist(),
        fit_lag_point_count=len(fit_time),
        fit_min_origin_count=int(counts[-1]),
        fit_support=_helfand_fit_support(fit_time, msd, counts, slopes),
        qualification="not_evaluated",
        limitations="Overlapping origins are correlated. The raw flux retains drift. Check equilibrium, window stability, volume and independent blocks before interpreting a coefficient.",
    )


def einstein_helfand(spec: Record) -> Record:
    if {"plateau_window_ps", "plateau_tolerance", "gk_stream_state"}.intersection(spec):
        raise ValueError("Plateau and Green-Kubo stream options apply to Green-Kubo")
    values = _series(spec["flux"], "flux")
    explicit_lags = "lags_ps" in spec
    if explicit_lags and "max_lag" in spec:
        raise ValueError("Specify lags_ps or max_lag")
    raw_time = _time_grid(spec, values, "Einstein-Helfand")
    cadence: dict[str, float] = {}
    if explicit_lags:
        time = raw_time - raw_time[0]
    else:
        period = _uniform_period(raw_time, cadence, "Einstein-Helfand")
        time = np.arange(len(raw_time)) * period
    kind = spec["property"]
    labels = _components(kind, values, spec["flux_unit"])
    contributors = _current_contributions(spec, values)
    values = values[:, -len(labels) :]
    fit_bounds = [spec["fit_start_ps"], spec["fit_end_ps"]]
    if explicit_lags:
        if "max_sample_gap_ps" not in spec:
            raise ValueError("Explicit lags_ps requires max_sample_gap_ps")
        lag_time = np.asarray(spec["lags_ps"], dtype=float)
        if (
            lag_time.ndim != 1
            or not 3 <= len(lag_time) <= 512
            or not np.isfinite(lag_time).all()
            or lag_time[0] != 0
            or np.any(np.diff(lag_time) <= 0)
            or lag_time[-1] > time[-1]
        ):
            raise ValueError(
                "lags_ps requires 3-512 increasing points starting at zero within the series"
            )
    else:
        max_lag = spec.get("max_lag", len(time) - 1)
        if type(max_lag) is not int or not 2 <= max_lag < len(time):
            raise ValueError("max_lag must be at least two and below the series length")
        lag_time = time[: max_lag + 1]
    selection = _interval_mask(lag_time, fit_bounds, "Einstein-Helfand", _period_roundoff(cadence))
    blocks = _blocks(values, spec["blocks"]) if spec.get("blocks") is not None else []
    final_fit_lag = int(np.flatnonzero(selection)[-1])
    block_times = np.split(time, len(blocks)) if blocks else []
    work = len(lag_time) * len(values) * (1 + len(contributors) + bool(blocks))
    if explicit_lags and work > 25_000_000:
        raise ValueError("Too many lag-origin evaluations; choose fewer lags or a shorter series")
    fit_time = lag_time[selection]
    fit_lags = lag_time[: final_fit_lag + 1]
    if blocks and any(
        len(t) < 16 or fit_lags[-1] > t[-2] - t[0] + 8 * np.spacing(t[-1]) for t in block_times
    ):
        raise ValueError(
            "Use at least 16 samples per block and a shorter fit window or longer blocks"
        )

    def evaluate(samples, lags, signal):
        if explicit_lags:
            return _irregular_helfand_msd(samples - samples[0], lags, signal)
        return _helfand_msd(lags, signal)

    msd, counts = evaluate(time, lag_time, values)
    result = fit_helfand_moments(
        kind, labels, fit_bounds, fit_time, msd[selection], counts[selection]
    )
    slopes = np.asarray(result["fit_slope"])
    result.update(
        mean_flux=values.mean(axis=0).tolist(),
        lag_sampling="interpolated_observed_origins"
        if explicit_lags
        else "uniform_observed_origins",
    )
    _curve_sections(spec, result, lag_ps=lag_time, origin_counts=counts, helfand_msd=msd)
    if blocks:
        fit_mask = selection[: final_fit_lag + 1]
        block_slopes = []
        for t, block in zip(block_times, blocks, strict=True):
            block_msd, _ = evaluate(t, fit_lags, block)
            block_slopes.append(np.polyfit(fit_time, block_msd[fit_mask], 1)[0])
        result["block_uncertainty"] = _block_uncertainty(block_slopes)
    if contributors:
        part_slopes = {}
        for name, current in contributors.items():
            current_msd, _ = evaluate(time, lag_time, current)
            part_slopes[name] = np.polyfit(fit_time, current_msd[selection], 1)[0]
        result["current_decomposition"] = _decomposition(slopes, part_slopes)
        result["current_decomposition"].update(statistic="fit_slope", units="e^2 nm^2/ps")
    if spec.get("volume_nm3") is not None:
        factor = _si_factor(spec) / 2
        result["estimate"] = (slopes * factor).tolist()
        result["units"] = "mPa*s" if kind == "viscosity" else "S/m"
        if contributors:
            # Preserve the existing raw decomposition. Its increments carry
            # charge times distance, so the slope is not yet a conductivity.
            converted = _decomposition(
                slopes * factor, {name: value * factor for name, value in part_slopes.items()}
            )
            result["current_decomposition"]["converted"] = dict(
                **converted,
                statistic="fit_estimate",
                units=result["units"],
                slope_to_estimate_factor=factor,
            )
        if blocks:
            result["estimate_block_uncertainty"] = _block_uncertainty(
                np.asarray(block_slopes) * factor
            )
    return result


def paired_helfand(spec: Record, gk: Record) -> Record:
    """Compare co-observed coefficients, not the terminal integral or raw slope."""
    options = spec.copy()
    options["flux"] = options.pop("observable")
    options["flux_unit"] = options.pop("observable_unit")
    options["fit_start_ps"], options["fit_end_ps"] = options.pop("plateau_window_ps")
    options.pop("plateau_tolerance", None)
    return compare_helfand(einstein_helfand(options), gk)


def compare_helfand(eh: Record, gk: Record) -> Record:
    plateau = gk["plateau"]
    if (
        eh["fit_lag_bounds_ps"] != plateau["lag_bounds_ps"]
        or eh["fit_lag_point_count"] != plateau["lag_point_count"]
        or eh["components"] != gk["components"]
        or eh["units"] != gk["units"]
    ):
        raise ValueError(
            "Green-Kubo and Einstein-Helfand require matched lag support and components"
        )
    eh.update(
        helfand_msd_units="bar^2 ps^2" if gk["property"] == "viscosity" else "e^2 nm^2",
        green_kubo_plateau_mean=plateau["mean"],
        estimate_minus_green_kubo=(np.asarray(eh["estimate"]) - plateau["mean"]).tolist(),
        comparison_note="Same observations, not independent replicas. Green-Kubo subtracts the mean; Einstein-Helfand retains drift. Signed differences are not uncertainties or convergence tests.",
    )
    return eh


def analyze_transport(method, spec):
    """Evaluate one trajectory or summarize compatible independent replicate trajectories."""
    if "gk_stream_states" in spec:
        if method != "green_kubo":
            raise ValueError("gk_stream_states requires Green-Kubo")
        return _review_streams(spec, green_kubo)
    if ("replica_id" in spec or "trajectory_ref" in spec) and "gk_stream_state" not in spec:
        raise ValueError("replica_id and trajectory_ref require a single Green-Kubo stream")
    evaluate = green_kubo if method == "green_kubo" else einstein_helfand
    replicas = spec.get("replicas")
    if replicas is None:
        return evaluate(spec)
    if "gk_stream_state" in spec:
        raise ValueError("Green-Kubo streams require one independent call per replica")
    signal = "observable" if method == "green_kubo" else "flux"
    other_signal = "flux" if method == "green_kubo" else "observable"
    if {"time_ps", signal, other_signal, "current_contributors"}.intersection(spec):
        raise ValueError("Supply signals through replicas or a single trajectory")
    identifiers = [replica["id"] for replica in replicas]
    if not 2 <= len(identifiers) <= 16 or len(set(identifiers)) != len(identifiers):
        raise ValueError("Provide 2-16 replicas with distinct IDs")
    shared = {name: value for name, value in spec.items() if name != "replicas"}
    rows = []
    comparable = []
    signal_sources: dict[tuple[tuple[int, ...], bytes], str] = {}
    repeated = []
    for replica in replicas:
        identity = replica["id"]
        if other_signal in replica:
            rows.append(dict(id=identity, status="invalid", diagnostic=f"Expected {signal}"))
            continue
        try:
            series = {name: value for name, value in replica.items() if name != "id"}
            series[signal] = _series(series[signal], signal)
            replica_spec = shared | series
            row = evaluate(replica_spec)
        except (ValueError, KeyError) as exc:
            rows.append(dict(id=identity, status="invalid", diagnostic=str(exc)))
            continue
        rows.append(dict(id=identity, status="ok", result=row))
        # Different IDs or shifted time origins cannot turn the same recorded
        # trace into independent evidence. Scalar and one-column forms agree.
        trace = series[signal][:, -len(row["components"]) :].copy(order="C")
        trace[trace == 0] = 0.0
        signature = (trace.shape, hashlib.sha256(trace).digest())
        original = signal_sources.setdefault(signature, identity)
        if original != identity:
            repeated.append([original, identity])
        key, values, lags = _replica_observation(method, replica_spec, row)
        comparable.append((key, values, lags))
    result = dict(
        method=method,
        property=spec["property"],
        qualification="not_evaluated",
        replicas=rows,
        replica_count=len(rows),
        evaluated_replicas=len(comparable),
        replica_summary_status="incomplete",
    )
    if len(comparable) != len(rows):
        result["status"] = "partial" if comparable else "failed"
        return result
    return _replica_summary(result, comparable, repeated)


def _replica_summary(result: Record, comparable: list[Any], repeated: list[list[str]]) -> Record:
    keys, estimates, supports = zip(*comparable, strict=True)
    if any(key != keys[0] for key in keys[1:]) or any(
        len(lags) != len(supports[0]) or not np.allclose(lags, supports[0], rtol=1e-10, atol=1e-12)
        for lags in supports[1:]
    ):
        result["replica_summary_status"] = "different_lag_support_or_components"
        return result
    if repeated:
        result.update(replica_summary_status="reused_signal", repeated_replica_ids=repeated)
        return result
    uncertainty = _block_uncertainty(estimates)
    result["replica_summary_status"] = "descriptive_independent_replicas"
    result["replica_summary"] = dict(
        statistic=keys[0][0],
        units=keys[0][1],
        components=list(keys[0][2]),
        mean=np.mean(estimates, axis=0).tolist(),
        sem=uncertainty["sem"],
        ci95=uncertainty["ci95"],
        lag_bounds_ps=[float(supports[0][0]), float(supports[0][-1])],
        lag_point_count=len(supports[0]),
    )
    if result["method"] == "green_kubo":
        result["replica_summary"]["running"] = _running_summary(result["replicas"])
    return result


def _running_summary(rows: list[Record]) -> Record:
    """Do not use matching plateau support to justify averaging unlike curve pages."""
    curves = [row["result"] for row in rows]
    times = curves[0]["lag_ps"]
    if not times:
        return dict(status="no_display_points")
    if any(
        len(row["lag_ps"]) != len(times)
        or not np.allclose(row["lag_ps"], times, rtol=1e-10, atol=0)
        for row in curves[1:]
    ):
        return dict(status="different_lag_pages")
    values = np.asarray([row["running_estimate"] for row in curves], dtype=float)
    return dict(
        status="matched_lags",
        lag_ps=times,
        mean=values.mean(axis=0).tolist(),
        sem=(values.std(axis=0, ddof=1) / np.sqrt(len(values))).tolist(),
        uncertainty="Pointwise SEM across independent replicas; not a band or the SEM of a plateau average.",
    )


def _replica_observation(method, spec, result):
    if "lags_ps" in spec:
        lag_time = np.asarray(spec["lags_ps"], dtype=float)
    else:
        time = np.asarray(spec["time_ps"], dtype=float)
        size = spec.get("max_lag", len(time) // 2 if method == "green_kubo" else len(time) - 1)
        lag_time = time[: size + 1] - time[0]
    units = result.get("units")
    if method == "green_kubo":
        if "plateau" in result:
            bounds = spec["plateau_window_ps"]
            # Earlier integration lags contribute to every running integral in the plateau.
            selection = _interval_mask(lag_time, bounds, "Green-Kubo plateau")
            lag_time = lag_time[: np.flatnonzero(selection)[-1] + 1]
            statistic, values = "plateau_mean", result["plateau"]["mean"]
        else:
            statistic, values = "endpoint", result["estimate"]
    else:
        lag_time = lag_time[_interval_mask(lag_time, result["fit_interval_ps"], "Einstein-Helfand")]
        statistic = "fit_estimate" if "estimate" in result else "fit_slope"
        values = result.get("estimate", result["fit_slope"])
        if units is None:
            units = f"({spec['flux_unit']})² ps"
    return (statistic, units, tuple(result["components"])), values, lag_time


def _same_gk_signal(left: Record, right: Record, width: int) -> bool:
    """Compare common shear/current moments, ignoring page, chunk and clock origin."""
    if left["samples"] != right["samples"] or min(3, left["signature"]["components"]) != width:
        return False
    # A longer stored lag range still contains exactly the shorter prefix
    # of products. Sums and products can differ in the last bits after rechunking.
    n = min(left["signature"]["max_lag"], right["signature"]["max_lag"])
    for key, take in (
        ("head", slice(n)),
        ("tail", slice(-n, None)),
        ("sum", slice(None)),
        ("products", slice(n + 1)),
    ):
        a, b = (np.asarray(state[key])[take][..., -width:] for state in (left, right))
        if not np.allclose(a, b, rtol=1e-11, atol=1e-13):
            return False
    return True


def _review_streams(spec: Record, evaluate: Callable[[Record], Record]) -> Record:
    """Re-evaluate plateau or endpoint statistics without resubmitting the raw series."""
    allowed = {
        "gk_stream_states",
        "property",
        "temperature_k",
        "volume_nm3",
        "observable_unit",
        "max_lag",
        "max_sample_gap_ps",
        "curve_page",
        "plateau_window_ps",
        "plateau_tolerance",
        *ANALYSIS_REFS,
    }
    states = spec["gk_stream_states"]
    if not 2 <= len(states) <= 16 or set(spec) - allowed:
        raise ValueError("Provide 2-16 Green-Kubo receipts without new samples or stream options")
    rows: list[Record] = []
    comparable = []
    conditions = set()
    repeated: list[list[str]] = []
    for i, state in enumerate(states):
        signature = state.get("signature")
        if not isinstance(signature, dict) or not state.get("last_values"):
            raise ContinuationMismatch("Invalid Green-Kubo receipt", "gk_stream_states")
        # Replay the receipt's own measured end row through normal boundary,
        # clock, identity and checksum verification. No observation is added.
        query = {
            key: signature[key]
            for key in (
                "volume_nm3",
                "max_lag",
                "max_sample_gap_ps",
                "replica_id",
                "trajectory_ref",
                *ANALYSIS_REFS,
            )
            if signature.get(key) is not None
        }
        query.update({k: v for k, v in spec.items() if k != "gk_stream_states"})
        query.update(
            time_ps=[state.get("last_time_ps")],
            observable=[state["last_values"]],
            gk_stream_state=state,
        )
        observed = evaluate(query)
        receipt = observed.pop("gk_stream_state")
        samples = observed.pop("stream_samples")
        if samples["appended"] or receipt["sha256"] != state["sha256"]:
            raise ContinuationMismatch("Green-Kubo receipt changed on review", "gk_stream_states")
        identity = signature.get("replica_id")
        rows.append(
            dict(
                id=identity,
                trajectory_ref=signature.get("trajectory_ref"),
                status="ok",
                state_sha256=receipt["sha256"],
                samples=samples["total"],
                result=observed,
            )
        )
        conditions.add(
            tuple(
                signature.get(key)
                for key in (
                    "volume_nm3",
                    "topology_ref",
                    "force_field_ref",
                    "method_profile_ref",
                )
            )
        )
        # The integral depends on all preceding lags, not just the plateau.
        # Use the verified clock rather than the (possibly empty) display page.
        lags = np.arange(signature["max_lag"] + 1) * state["dt_ps"]
        plateau = observed.get("plateau")
        if plateau:
            lags = lags[lags <= plateau["lag_bounds_ps"][-1]]
            quantity, values = "plateau_mean", plateau["mean"]
        else:
            quantity, values = "endpoint", observed["estimate"]
        components = tuple(observed["components"])
        statistic_key = (
            quantity,
            observed["units"],
            components,
            plateau["lag_point_count"] if plateau else 0,
        )
        comparable.append((statistic_key, values, lags))
        if identity:
            for previous in states[:i]:
                earlier = previous["signature"].get("replica_id")
                if earlier and _same_gk_signal(previous, state, len(components)):
                    repeated.append([earlier, identity])
                    break
    result: Record = dict(
        method="green_kubo",
        property=spec["property"],
        qualification="not_evaluated",
        replicas=rows,
        replica_count=len(rows),
        evaluated_replicas=len(rows),
        samples_appended=0,
        limitations="Uses stored moments, not new samples. Independent parent trajectories, equilibrium and plateau choice must be verified separately.",
    )
    for key in ("trajectory_ref", "replica_id"):
        names = [(state["signature"].get(key) or "").strip().casefold() for state in states]
        if not all(names):
            return dict(result, replica_summary_status="missing_" + key)
        if len(set(names)) != len(names):
            return dict(result, replica_summary_status="reused_" + key)
    if len(conditions) > 1:
        return dict(result, replica_summary_status="different_stream_conditions")
    reviewed = _replica_summary(result, comparable, repeated)
    if "replica_summary" in reviewed and "plateau" in rows[0]["result"]:
        window = rows[0]["result"]["plateau"]
        reviewed["replica_summary"].update(
            plateau_lag_bounds_ps=window["lag_bounds_ps"],
            plateau_lag_point_count=window["lag_point_count"],
        )
    return reviewed
