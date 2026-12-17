"""Alchemical free-energy estimators with explicit units and uncertainty limits."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logsumexp

R_KJ_MOL_K = 0.00831446261815324


def _array(values, name, maximum=250_000):
    data = np.asarray(values, dtype=float)
    if data.ndim != 1 or not 2 <= len(data) <= maximum or not np.isfinite(data).all():
        raise ValueError(f"{name} requires 2-{maximum} finite samples")
    return data


def _blocks(values, count):
    if count is None:
        return None
    if type(count) is not int or not 2 <= count <= 64 or len(values) % count:
        raise ValueError("blocks must divide each sample series and be between 2 and 64")
    return np.asarray(np.split(values, count))


def _fep_forward(delta, beta):
    log_mean = logsumexp(-beta * delta) - math.log(len(delta))
    return -log_mean / beta


def _fep_reverse(reverse, beta):
    return -_fep_forward(reverse, beta)


def _bar(forward, reverse, beta):
    # PyMBAR 4 other_estimators.bar_zero uses M=ln(N_F/N_R).
    shift = math.log(len(forward) / len(reverse))

    def equation(delta):
        left = expit(-beta * (forward - delta) - shift).sum()
        right = expit(-beta * (reverse + delta) + shift).sum()
        return left - right

    values = np.r_[forward, -reverse]
    lo = float(values.min() - 100 / beta)
    hi = float(values.max() + 100 / beta)
    if equation(lo) * equation(hi) >= 0:
        raise ValueError(
            "BAR equation has no finite bracket, indicating insufficient bidirectional overlap"
        )
    delta = float(brentq(equation, lo, hi, xtol=1e-12, rtol=1e-12))
    overlap = min(
        float(np.mean(expit(-beta * (forward - delta) - shift))),
        float(np.mean(expit(-beta * (reverse + delta) + shift))),
    )
    if overlap < 1e-6:
        raise ValueError("BAR bidirectional work distributions have insufficient overlap")
    return delta


def _estimate(forward, reverse, beta, method):
    if method == "fep_forward":
        return _fep_forward(forward, beta)
    if method == "fep_reverse":
        return _fep_reverse(reverse, beta)
    if method == "bar":
        return _bar(forward, reverse, beta)
    raise ValueError("method must be fep_forward, fep_reverse or bar")


def _uncertainty(forward, reverse, beta, method, blocks):
    if blocks is None:
        return dict(blocks=None, status="not_requested", ci95_kj_mol=None)
    forward_blocks = _blocks(forward, blocks) if forward is not None else None
    reverse_blocks = _blocks(reverse, blocks) if reverse is not None else None
    estimates = []
    for index in range(blocks):
        estimates.append(
            _estimate(
                forward_blocks[index] if forward_blocks is not None else None,
                reverse_blocks[index] if reverse_blocks is not None else None,
                beta,
                method,
            )
        )
    estimates = np.asarray(estimates)
    if len(estimates) < 2:
        return dict(blocks=blocks, status="insufficient_blocks", ci95_kj_mol=None)
    from scipy.stats import t

    sem = estimates.std(ddof=1) / math.sqrt(len(estimates))
    half = sem * t.ppf(0.975, len(estimates) - 1)
    return dict(
        blocks=blocks,
        status="descriptive_block_t_interval",
        estimates_kj_mol=estimates.tolist(),
        sem_kj_mol=float(sem),
        ci95_kj_mol=[float(estimates.mean() - half), float(estimates.mean() + half)],
    )


def _ti(lambdas, derivatives, blocks):
    order = np.argsort(lambdas)
    x, y = lambdas[order], derivatives[order]
    if np.any(np.diff(x) <= 0):
        raise ValueError("TI lambda values must be strictly increasing")
    from scipy.integrate import trapezoid

    delta = float(trapezoid(y, x))
    result = dict(lambda_values=x.tolist(), mean_dudlambda=y.tolist())
    if blocks is not None:
        raise ValueError("TI window means cannot supply time blocks. Omit blocks.")
    return delta, result


def estimate(spec):
    temperature = float(spec["temperature_k"])
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature_k must be positive")
    beta = 1 / (R_KJ_MOL_K * temperature)
    method = spec.get("method", "bar")
    blocks = spec.get("blocks")
    if method == "ti":
        lambdas = _array(spec["lambda"], "lambda")
        derivatives = _array(spec["dudlambda_kj_mol"], "dudlambda_kj_mol")
        if len(lambdas) != len(derivatives):
            raise ValueError("TI lambda and derivative arrays must have equal length")
        delta, details = _ti(lambdas, derivatives, blocks)
        return dict(
            method="ti",
            delta_kj_mol=delta,
            temperature_k=temperature,
            uncertainty=details,
            units="kJ/mol",
            scientific_qualification_passed=False,
            limitations="Trapezoidal TI over supplied lambda means. Equilibration, lambda overlap and correlated error require independent evidence.",
        )
    forward_values = spec.get("forward_delta_u_kj_mol")
    forward = (
        _array(forward_values, "forward_delta_u_kj_mol") if forward_values is not None else None
    )
    reverse_values = spec.get("reverse_delta_u_kj_mol")
    reverse = (
        _array(reverse_values, "reverse_delta_u_kj_mol") if reverse_values is not None else None
    )
    if method in ("bar", "fep_reverse") and reverse is None:
        raise ValueError(f"{method} requires reverse_delta_u_kj_mol")
    if method in ("bar", "fep_forward") and forward is None:
        raise ValueError(f"{method} requires forward_delta_u_kj_mol")
    delta = _estimate(forward, reverse, beta, method)
    result = dict(
        method=method,
        delta_kj_mol=delta,
        temperature_k=temperature,
        sample_counts=dict(
            forward=len(forward) if forward is not None else 0,
            reverse=len(reverse) if reverse is not None else 0,
        ),
        uncertainty=_uncertainty(
            forward if method != "fep_reverse" else None,
            reverse if method != "fep_forward" else None,
            beta,
            method,
            blocks,
        ),
        units="kJ/mol",
        scientific_qualification_passed=False,
        limitations="FEP/BAR use raw supplied work values. Time correlation, equilibration, bidirectional overlap and force-field comparability require independent evidence.",
    )
    if reverse is not None and forward is not None:
        result["fep_crosscheck_kj_mol"] = dict(
            forward=_fep_forward(forward, beta),
            reverse=_fep_reverse(reverse, beta),
            bar=delta if method == "bar" else _bar(forward, reverse, beta),
        )
    return result


def mbar_delta(spec):
    try:
        from pymbar import MBAR
    except ImportError as exc:
        raise ValueError("MBAR requires the installed PyMBAR extra") from exc
    temperature = float(spec["temperature_k"])
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature_k must be positive")
    rt = R_KJ_MOL_K * temperature
    reduced = np.asarray(spec["reduced_potentials"], dtype=float)
    counts = np.asarray(spec["sample_counts"])
    if (
        reduced.ndim != 2
        or counts.ndim != 1
        or len(counts) < 2
        or counts.dtype.kind not in "iu"
        or reduced.shape[0] != len(counts) + 1
        or np.any(counts <= 0)
        or not np.isfinite(reduced).all()
    ):
        raise ValueError(
            "reduced_potentials must have K+1 states and positive sample_counts for K sampled states"
        )
    if reduced.shape[1] != counts.sum():
        raise ValueError("sample_counts do not match the reduced potential columns")
    model = MBAR(reduced, np.r_[counts, 0], maximum_iterations=5000, relative_tolerance=1e-10)
    delta = model.compute_free_energy_differences(compute_uncertainty=True)
    return dict(
        method="mbar",
        temperature_k=temperature,
        free_energy_differences_kj_mol=(rt * np.asarray(delta["Delta_f"])).tolist(),
        uncertainty_kj_mol=(rt * np.asarray(delta["dDelta_f"])).tolist(),
        overlap=model.compute_overlap()["matrix"].tolist(),
        scientific_qualification_passed=False,
        limitations="PyMBAR statistical uncertainty assumes the supplied reduced potentials and sample counts are comparable. Time correlation and equilibration remain external evidence.",
    )
