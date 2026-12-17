"""Green-Kubo and Einstein-Helfand transport diagnostics."""

from __future__ import annotations

import math

import numpy as np

K_B_KJ_MOL_K = 0.00831446261815324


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


def _acf(values, max_lag):
    centered = values - values.mean(axis=0, keepdims=True)
    result = np.empty((max_lag + 1, values.shape[1]))
    for lag in range(max_lag + 1):
        result[lag] = np.mean(centered[: len(values) - lag] * centered[lag:], axis=0)
    return result


def _integral(time, acf):
    from scipy.integrate import cumulative_trapezoid

    return np.vstack((np.zeros((1, acf.shape[1])), cumulative_trapezoid(acf, time, axis=0)))


def green_kubo(spec):
    time = np.asarray(spec["time_ps"], dtype=float)
    values = _series(spec["observable"], "observable")
    if time.ndim != 1 or len(time) != len(values) or np.any(np.diff(time) <= 0):
        raise ValueError("time_ps must be strictly increasing and match observable rows")
    temperature = float(spec["temperature_k"])
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature_k must be positive")
    max_lag = spec.get("max_lag", len(values) // 2)
    if type(max_lag) is not int or not 1 <= max_lag < len(values) - 1:
        raise ValueError("max_lag must be a positive integer below the series length")
    kind = spec["property"]
    if kind not in ("viscosity", "conductivity"):
        raise ValueError("property must be viscosity or conductivity")
    acf = _acf(values, max_lag)
    lag_time = time[: max_lag + 1] - time[0]
    integral = _integral(lag_time, acf)
    volume_nm3 = float(spec["volume_nm3"])
    if not math.isfinite(volume_nm3) or volume_nm3 <= 0:
        raise ValueError("volume_nm3 must be positive")
    if kind == "viscosity":
        if spec["observable_unit"] != "bar":
            raise ValueError("viscosity Green-Kubo expects pressure/stress in bar")
        # bar² * ps * nm³ / (kJ/mol) -> mPa s
        factor = volume_nm3 * 1e-4 / (K_B_KJ_MOL_K * temperature)
        labels = ["xx", "yy", "zz", "xy", "xz", "yz"]
    else:
        if spec["observable_unit"] != "e_nm_ps":
            raise ValueError("conductivity Green-Kubo expects charge flux in e nm/ps")
        # e² nm²/ps² * ps * nm³ / (kJ/mol) -> S/m
        factor = (
            volume_nm3
            * 1.602176634e-19**2
            * 1e9
            / (K_B_KJ_MOL_K * temperature * 1000 * 1.602176634e-19)
        )
        labels = ["jx", "jy", "jz"]
    estimates = integral[-1] * factor
    if kind == "viscosity" and len(estimates) == 6:
        estimates = np.asarray([np.mean(estimates[:3]), np.mean(estimates[3:])])
        labels = ["diagonal_mean", "off_diagonal_mean"]
    result = dict(
        method="green_kubo",
        property=kind,
        units="mPa*s" if kind == "viscosity" else "S/m",
        lag_ps=lag_time.tolist(),
        correlation=acf.tolist(),
        cumulative_integral=integral.tolist(),
        estimate=estimates.tolist(),
        components=labels,
        volume_nm3=volume_nm3,
        temperature_k=temperature,
        block_count=spec.get("blocks"),
        qualification="not_evaluated",
        limitations="The integral at max_lag is descriptive. A plateau, equilibrium, volume convention, tensor symmetrization and independent block agreement must be checked before a transport claim.",
    )
    if spec.get("blocks") is not None:
        block_estimates = []
        block_size = len(values) // spec["blocks"]
        for index, block in enumerate(_blocks(values, spec["blocks"])):
            block_time = time[index * block_size : (index + 1) * block_size]
            block_spec = dict(
                spec,
                observable=block.tolist(),
                time_ps=(block_time - block_time[0]).tolist(),
                blocks=None,
                max_lag=min(max_lag, len(block) // 2 - 1),
            )
            block_estimates.append(green_kubo(block_spec)["estimate"])
        block_estimates = np.asarray(block_estimates, dtype=float)
        result["block_uncertainty"] = dict(
            estimates=np.atleast_2d(block_estimates).tolist(),
            sem=(block_estimates.std(axis=0, ddof=1) / math.sqrt(len(block_estimates))).tolist(),
            status="descriptive_blocks",
        )
    return result


def einstein_helfand(spec):
    time = np.asarray(spec["time_ps"], dtype=float)
    values = _series(spec["flux"], "flux")
    if len(time) != len(values) or np.any(np.diff(time) <= 0):
        raise ValueError("time_ps must match flux rows and increase")
    if spec["property"] not in ("viscosity", "conductivity"):
        raise ValueError("property must be viscosity or conductivity")
    dt = np.diff(time, prepend=time[0])
    integrated = np.cumsum(values * dt[:, None], axis=0)
    if spec["property"] == "viscosity" and spec["flux_unit"] != "bar":
        raise ValueError("viscosity Einstein-Helfand expects bar flux")
    if spec["property"] == "conductivity" and spec["flux_unit"] != "e_nm_ps":
        raise ValueError("conductivity Einstein-Helfand expects e_nm_ps flux")
    if (
        spec["fit_start_ps"] < 0
        or spec["fit_end_ps"] > time[-1] - time[0]
        or spec["fit_start_ps"] >= spec["fit_end_ps"]
    ):
        raise ValueError("Einstein-Helfand fit interval is outside the trajectory")
    lag = time - time[0]
    selection = (lag >= spec["fit_start_ps"]) & (lag <= spec["fit_end_ps"])
    if selection.sum() < 3:
        raise ValueError("Einstein-Helfand needs at least three fit points")
    slopes = []
    for component in range(values.shape[1]):
        slopes.append(
            float(np.polyfit(lag[selection], integrated[selection, component] ** 2, 1)[0])
        )
    return dict(
        method="einstein_helfand",
        property=spec["property"],
        lag_ps=lag.tolist(),
        msd_flux_units=slopes,
        fit_interval_ps=[spec["fit_start_ps"], spec["fit_end_ps"]],
        qualification="not_evaluated",
        limitations="The slope is descriptive and requires the same volume, temperature, ensemble and unit conversion checks as Green-Kubo.",
    )
