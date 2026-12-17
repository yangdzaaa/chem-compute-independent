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


def _ti_window(window, blocks):
    from scipy.integrate import cumulative_trapezoid

    time = _array(window["time_ps"], "TI window time_ps")
    derivatives = _array(window["dudlambda_kj_mol"], "TI window dudlambda_kj_mol")
    if len(time) != len(derivatives) or np.any(np.diff(time) <= 0):
        raise ValueError("TI window time_ps must strictly increase and match the derivative rows")
    if blocks is not None and (type(blocks) is not int or not 2 <= blocks <= 64):
        raise ValueError("TI blocks must be between 2 and 64")
    time = time - time[0]
    integral = cumulative_trapezoid(derivatives, time, initial=0)
    count = blocks or 1
    edges = np.linspace(0, time[-1], count + 1)
    owned_samples = np.diff(np.searchsorted(time, edges, side="left"))
    owned_samples[-1] += 1
    if blocks is not None and np.any(owned_samples < 2):
        raise ValueError("Each TI time block requires at least two recorded samples")
    # Evaluate the integral of the piecewise-linear signal at exact block boundaries.
    left = np.clip(np.searchsorted(time, edges, side="right") - 1, 0, len(time) - 2)
    position = edges - time[left]
    slope = (derivatives[left + 1] - derivatives[left]) / (time[left + 1] - time[left])
    block_means = np.diff(integral[left] + position * (derivatives[left] + slope * position / 2))
    block_means /= np.diff(edges)
    return dict(
        mean_kj_mol=float(integral[-1] / time[-1]),
        duration_ps=float(time[-1]),
        sample_count=len(time),
        block_means_kj_mol=block_means.tolist() if blocks else None,
        sem_kj_mol=float(block_means.std(ddof=1) / math.sqrt(blocks)) if blocks else None,
    )


def _timed_ti(windows, blocks):
    from scipy.stats import t

    ordered = sorted(windows, key=lambda window: window["lambda"])
    x = _array([window["lambda"] for window in ordered], "TI window lambda")
    details = [_ti_window(window, blocks) for window in ordered]
    means = np.array([window["mean_kj_mol"] for window in details])
    delta, result = _ti(x, means, None)
    result.update(status="not_requested", windows=details, ci95_kj_mol=None)
    if blocks is not None:
        spacing = np.diff(x)
        weights = np.r_[spacing, 0] / 2 + np.r_[0, spacing] / 2
        variances = (weights * [window["sem_kj_mol"] for window in details]) ** 2
        sem = float(np.sqrt(variances.sum()))
        half = 0.0
        if sem:
            proportions = variances / variances.sum()
            degrees_of_freedom = (blocks - 1) / np.dot(proportions, proportions)
            half = sem * float(t.ppf(0.975, degrees_of_freedom))
        result.update(
            status="descriptive_independent_window_blocks",
            sem_kj_mol=sem,
            ci95_kj_mol=[delta - half, delta + half],
        )
    return delta, result


def _decorrelated_indices(observable, start):
    from pymbar.timeseries import statistical_inefficiency_fft, subsample_correlated_data

    series = _array(observable, "decorrelation observable")
    if type(start) is not int or not 0 <= start <= len(series) - 2:
        raise ValueError("Equilibration start must leave at least two observations in each state")
    tail = series[start:]
    constant = bool(np.all(tail == tail[0]))
    inefficiency = 1.0 if constant else statistical_inefficiency_fft(tail)
    selected = np.asarray(subsample_correlated_data(tail, g=inefficiency), dtype=int) + start
    if len(selected) < 2:
        raise ValueError("Decorrelation leaves fewer than two observations in one series")
    return selected, dict(
        retained_sample_count=len(selected),
        start_index=start,
        statistical_inefficiency=float(inefficiency),
        effective_sample_count=None if constant else len(tail) / float(inefficiency),
        status="constant_observable" if constant else "one_observable_estimate",
    )


def estimate(spec):
    temperature = float(spec["temperature_k"])
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature_k must be positive")
    beta = 1 / (R_KJ_MOL_K * temperature)
    method = spec.get("method", "bar")
    blocks = spec.get("blocks")
    mbar_options = {
        "reduced_potentials",
        "sample_counts",
        "decorrelation_observables",
        "equilibration_start_indices",
        "minimum_sampled_overlap",
        "include_sample_indices",
    }
    if mbar_options.intersection(spec):
        raise ValueError("Reduced potentials and state sampling options apply to MBAR")
    if method == "ti":
        if {"decorrelate_work", "forward_delta_u_kj_mol", "reverse_delta_u_kj_mol"}.intersection(
            spec
        ):
            raise ValueError("Work samples and work decorrelation apply to FEP or BAR")
        if "ti_windows" in spec:
            if "lambda" in spec or "dudlambda_kj_mol" in spec:
                raise ValueError("Use either ti_windows or lambda and derivative means")
            delta, details = _timed_ti(spec["ti_windows"], blocks)
        else:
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
            limitations="Trapezoidal TI uses lambda means. Time blocks assume independent windows and sufficiently long independent blocks. The interval excludes lambda quadrature error.",
        )
    if {"ti_windows", "lambda", "dudlambda_kj_mol"}.intersection(spec):
        raise ValueError("Lambda input and derivative windows apply to TI")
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
    sampling = {}
    if spec.get("decorrelate_work", False):
        if blocks is not None:
            raise ValueError("Use work decorrelation or contiguous raw work blocks in one call")
        if forward is not None:
            indices, sampling["forward"] = _decorrelated_indices(forward, 0)
            forward = forward[indices]
        if reverse is not None:
            indices, sampling["reverse"] = _decorrelated_indices(reverse, 0)
            reverse = reverse[indices]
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
        limitations="FEP/BAR estimates depend on the supplied work values and sampling. Check equilibration, bidirectional overlap and force-field comparability before interpreting the result.",
    )
    if sampling:
        result["sampling"] = sampling
    if reverse is not None and forward is not None:
        result["fep_crosscheck_kj_mol"] = dict(
            forward=_fep_forward(forward, beta),
            reverse=_fep_reverse(reverse, beta),
            bar=delta if method == "bar" else _bar(forward, reverse, beta),
        )
    return result


def mbar_delta(spec):
    if {
        "decorrelate_work",
        "forward_delta_u_kj_mol",
        "reverse_delta_u_kj_mol",
        "ti_windows",
        "lambda",
        "dudlambda_kj_mol",
    }.intersection(spec):
        raise ValueError("MBAR uses state reduced potentials. Remove work or TI options.")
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
        or reduced.shape[0] <= len(counts)
        or np.any(counts <= 0)
        or not np.isfinite(reduced).all()
    ):
        raise ValueError(
            "reduced_potentials must include K sampled rows and at least one unsampled target row"
        )
    if reduced.shape[1] != counts.sum():
        raise ValueError("sample_counts do not match the reduced potential columns")
    if spec.get("blocks") is not None:
        raise ValueError("MBAR uses sample-level covariance. Omit blocks.")
    observables = spec.get("decorrelation_observables")
    starts = spec.get("equilibration_start_indices", [0] * len(counts))
    if (
        len(starts) != len(counts)
        or any(
            type(start) is not int or not 0 <= start < n
            for start, n in zip(starts, counts, strict=True)
        )
        or (observables is not None and len(observables) != len(counts))
    ):
        raise ValueError(
            "Provide one valid equilibration start and optional observable per sampled state"
        )
    groups = []
    sampling = []
    offset = 0
    for state, (count, start) in enumerate(zip(counts, starts, strict=True)):
        if observables is not None:
            if len(observables[state]) != count:
                raise ValueError("Each MBAR observable must match its original sampled state count")
            indices, details = _decorrelated_indices(observables[state], start)
        else:
            indices = np.arange(start, count)
            details = dict(
                retained_sample_count=len(indices), start_index=start, status="not_decorrelated"
            )
        details.update(state_index=state, original_sample_count=int(count))
        sampling.append(details)
        groups.append(indices + offset)
        offset += int(count)
    selected_counts = [len(group) for group in groups]
    if observables is not None or any(starts):
        reduced = reduced[:, np.concatenate(groups)]
    fitted_counts = np.r_[selected_counts, np.zeros(len(reduced) - len(counts), dtype=int)]
    model = MBAR(reduced, fitted_counts, maximum_iterations=5000, relative_tolerance=1e-10)
    overlap = model.compute_overlap()
    sampled_overlap = np.asarray(overlap["matrix"])[: len(counts), : len(counts)]
    threshold = spec.get("minimum_sampled_overlap", 0)
    if not 0 <= threshold < 1:
        raise ValueError("minimum_sampled_overlap must be in [0, 1)")
    reachable = np.arange(len(counts)) == 0
    edges = np.minimum(sampled_overlap, sampled_overlap.T) > threshold
    while True:
        expanded = reachable | edges[reachable].any(axis=0)
        if np.array_equal(expanded, reachable):
            break
        reachable = expanded
    if not reachable.all():
        raise ValueError("MBAR sampled states are disconnected at the supplied overlap threshold")
    delta = model.compute_free_energy_differences(compute_uncertainty=True)
    if not (np.isfinite(delta["Delta_f"]).all() and np.isfinite(delta["dDelta_f"]).all()):
        raise ValueError("MBAR returned nonfinite free-energy differences or uncertainties")
    result = dict(
        method="mbar",
        temperature_k=temperature,
        free_energy_differences_kj_mol=(rt * np.asarray(delta["Delta_f"])).tolist(),
        uncertainty_kj_mol=(rt * np.asarray(delta["dDelta_f"])).tolist(),
        overlap=overlap["matrix"].tolist(),
        sampled_overlap_threshold=threshold,
        state_sampling=sampling,
        target_state_indices=list(range(len(counts), len(reduced))),
        weight_effective_sample_count=model.compute_effective_sample_number().tolist(),
        scientific_qualification_passed=False,
        limitations="PyMBAR covariance assumes effectively independent samples and comparable reduced potentials. Weight effective counts measure weight concentration. Equilibration and the choice of decorrelation observable require separate checks.",
    )
    if spec.get("include_sample_indices", False):
        result["selected_input_column_indices"] = [group.tolist() for group in groups]
    return result
