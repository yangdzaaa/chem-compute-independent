"""Green-Kubo and Einstein-Helfand transport diagnostics."""

from __future__ import annotations

import math

import numpy as np
from scipy.constants import Boltzmann, elementary_charge


def _series(values, name):
    data = np.asarray(values, dtype=float)
    if data.ndim == 1:
        data = data[:, None]
    if (
        data.ndim != 2
        or data.shape[0] < 16
        or data.shape[1] not in (1, 3, 6)
        or not np.isfinite(data).all()
    ):
        raise ValueError(f"{name} requires at least 16 finite scalar, vector or tensor samples")
    return data


def _blocks(values, count):
    if count is None:
        return [values]
    if type(count) is not int or not 2 <= count <= 64 or len(values) % count:
        raise ValueError("blocks must divide the series and be between 2 and 64")
    return list(np.split(values, count))


def _lag_products(values, max_lag):
    from scipy.signal import correlate

    n = len(values)
    return np.column_stack([correlate(x, x, mode="full")[n - 1 : n + max_lag] for x in values.T])


def _acf(values, max_lag):
    centered = values - values.mean(axis=0, keepdims=True)
    counts = len(values) - np.arange(max_lag + 1)
    return _lag_products(centered, max_lag) / counts[:, None]


def _integral(time, acf):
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
    if not np.allclose(np.diff(time), time[1] - time[0], atol=0):
        raise ValueError(f"{method} lag averaging requires uniform time spacing")
    if spec.get("variable_volume", False):
        raise ValueError(f"{method} requires a fixed-volume segment")
    return time - time[0]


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


def _si_factor(spec):
    temperature = float(spec["temperature_k"])
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature_k must be positive")
    volume_nm3 = float(spec["volume_nm3"])
    if not math.isfinite(volume_nm3) or volume_nm3 <= 0:
        raise ValueError("volume_nm3 must be positive")
    if spec["property"] == "viscosity":
        # V/(k_B T) times integrated shear stress correlation in SI, then Pa s to mPa s.
        return volume_nm3 * 1e-27 * 1e10 * 1e-12 * 1e3 / (Boltzmann * temperature)
    return (elementary_charge * 1e3) ** 2 * 1e-12 / (volume_nm3 * 1e-27 * Boltzmann * temperature)


def _interval_mask(time, bounds, name):
    start, end = bounds
    if not (0 <= start < end <= time[-1] + 1e-10 * (time[1] - time[0])):
        raise ValueError(f"{name} interval is outside the evaluated lag range")
    slack = 1e-10 * (time[1] - time[0])
    selection = (time >= start - slack) & (time <= end + slack)
    if np.count_nonzero(selection) < 3:
        raise ValueError(f"{name} needs at least three lag points")
    return selection


def _block_uncertainty(estimates):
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


def _decomposition(total, parts):
    aggregate_auto = sum(parts.values())
    return dict(
        contributor_auto={name: estimate.tolist() for name, estimate in parts.items()},
        aggregate_auto=aggregate_auto.tolist(),
        aggregate_cross=(total - aggregate_auto).tolist(),
    )


def green_kubo(spec):
    values = _series(spec["observable"], "observable")
    time = _time_grid(spec, values, "Green-Kubo")
    kind = spec["property"]
    labels = _components(kind, values, spec["observable_unit"])
    factor = _si_factor(spec)
    contributors = _current_contributions(spec, values)
    max_lag = spec.get("max_lag", len(values) // 2)
    if type(max_lag) is not int or not 1 <= max_lag < len(values) - 1:
        raise ValueError("max_lag must be a positive integer below the series length")
    lag_time = time[: max_lag + 1]
    plateau_window = spec.get("plateau_window_ps")
    plateau = (
        _interval_mask(lag_time, plateau_window, "Green-Kubo plateau")
        if plateau_window is not None
        else None
    )
    series_blocks = _blocks(values, spec["blocks"]) if spec.get("blocks") is not None else []
    if series_blocks and (len(series_blocks[0]) < 16 or max_lag >= len(series_blocks[0]) - 1):
        raise ValueError("Use at least 16 samples per block and a shorter max_lag or longer blocks")
    acf = _acf(values, max_lag)
    integral = _integral(lag_time, acf)
    # Preserve all tensor correlations for readback, but convert only the shear components.
    running = integral[:, -len(labels) :] * factor
    result = dict(
        method="green_kubo",
        property=kind,
        units="mPa*s" if kind == "viscosity" else "S/m",
        lag_ps=lag_time.tolist(),
        correlation=acf.tolist(),
        cumulative_integral=integral.tolist(),
        estimate=running[-1].tolist(),
        components=labels,
        correlation_components=(["xx", "yy", "zz", *labels] if values.shape[1] == 6 else labels),
        volume_nm3=float(spec["volume_nm3"]),
        temperature_k=float(spec["temperature_k"]),
        block_count=spec.get("blocks"),
        qualification="not_evaluated",
        limitations="The integral at max_lag is descriptive. A plateau, equilibrium, volume convention, tensor symmetrization and independent block agreement must be checked before a transport claim.",
    )
    if plateau is not None:
        window = running[plateau]
        result["plateau"] = dict(
            status="descriptive_window",
            lag_bounds_ps=lag_time[plateau][[0, -1]].tolist(),
            lag_point_count=len(window),
            mean=window.mean(axis=0).tolist(),
            slope_per_ps=np.polyfit(lag_time[plateau], window, 1)[0].tolist(),
            endpoint_change=(window[-1] - window[0]).tolist(),
        )
    if contributors:

        def summarize(curve):
            return curve[-1] if plateau is None else curve[plateau].mean(axis=0)

        parts = {
            name: summarize(_integral(lag_time, _acf(current, max_lag)) * factor)
            for name, current in contributors.items()
        }
        result["current_decomposition"] = _decomposition(summarize(running), parts)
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
    position -= position.mean(axis=0, keepdims=True)
    counts = len(values) - np.arange(len(time))
    prefix = np.vstack((np.zeros_like(position[:1]), np.cumsum(position**2, axis=0)))
    # Sum [G(t + lag) - G(t)]^2 over all starts without enumerating frame pairs.
    squares = prefix[counts] + prefix[-1] - prefix[len(values) - counts]
    msd = (squares - 2 * _lag_products(position, len(time) - 1)) / counts[:, None]
    msd[0] = 0
    return np.maximum(msd, 0), counts


def einstein_helfand(spec):
    if spec.get("plateau_window_ps") is not None:
        raise ValueError("plateau_window_ps applies to Green-Kubo")
    values = _series(spec["flux"], "flux")
    time = _time_grid(spec, values, "Einstein-Helfand")
    kind = spec["property"]
    labels = _components(kind, values, spec["flux_unit"])
    contributors = _current_contributions(spec, values)
    values = values[:, -len(labels) :]
    fit_bounds = [spec["fit_start_ps"], spec["fit_end_ps"]]
    max_lag = spec.get("max_lag", len(time) - 1)
    if type(max_lag) is not int or not 2 <= max_lag < len(time):
        raise ValueError("max_lag must be at least two and below the series length")
    selection = _interval_mask(time[: max_lag + 1], fit_bounds, "Einstein-Helfand")
    blocks = _blocks(values, spec["blocks"]) if spec.get("blocks") is not None else []
    final_fit_lag = int(np.flatnonzero(selection)[-1])
    if blocks and (len(blocks[0]) < 16 or final_fit_lag >= len(blocks[0]) - 1):
        raise ValueError(
            "Use at least 16 samples per block and a shorter fit window or longer blocks"
        )
    time = time[: max_lag + 1]
    fit_time = time[selection]
    msd, counts = _helfand_msd(time, values)
    slopes = np.polyfit(fit_time, msd[selection], 1)[0]
    result = dict(
        method="einstein_helfand",
        property=kind,
        components=labels,
        lag_ps=time.tolist(),
        origin_counts=counts.tolist(),
        helfand_msd=msd.tolist(),
        msd_flux_units=slopes.tolist(),
        fit_slope=slopes.tolist(),
        fit_interval_ps=fit_bounds,
        fit_lag_bounds_ps=fit_time[[0, -1]].tolist(),
        fit_min_origin_count=int(counts[selection][-1]),
        mean_flux=values.mean(axis=0).tolist(),
        qualification="not_evaluated",
        limitations="Overlapping origins are correlated. The raw flux retains drift. Check equilibrium, window stability, volume and independent blocks before interpreting a coefficient.",
    )
    if blocks:
        fit_mask = selection[: final_fit_lag + 1]
        block_slopes = [
            np.polyfit(fit_time, _helfand_msd(time[: final_fit_lag + 1], block)[0][fit_mask], 1)[0]
            for block in blocks
        ]
        result["block_uncertainty"] = _block_uncertainty(block_slopes)
    if contributors:
        part_slopes = {
            name: np.polyfit(fit_time, _helfand_msd(time, current)[0][selection], 1)[0]
            for name, current in contributors.items()
        }
        result["current_decomposition"] = _decomposition(slopes, part_slopes)
        result["current_decomposition"]["statistic"] = "fit_slope"
    if spec.get("volume_nm3") is not None:
        factor = _si_factor(spec) / 2
        result["estimate"] = (slopes * factor).tolist()
        result["units"] = "mPa*s" if kind == "viscosity" else "S/m"
        if blocks:
            result["estimate_block_uncertainty"] = _block_uncertainty(
                np.asarray(block_slopes) * factor
            )
    return result
