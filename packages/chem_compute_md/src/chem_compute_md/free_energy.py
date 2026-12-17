"""Alchemical free-energy estimators with explicit units and uncertainty limits."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logsumexp

R_KJ_MOL_K = 0.00831446261815324


class FreeEnergyIdentifiabilityError(ValueError):
    """A sampled free energy is numerically or statistically unidentifiable."""

    def __init__(self, message, diagnostic):
        super().__init__(message)
        self.diagnostic = diagnostic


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


def _exponential_weight_diagnostics(work, beta):
    log_weights = -beta * (work - np.min(work))
    normalization = logsumexp(log_weights)
    ess = float(np.exp(2 * normalization - logsumexp(2 * log_weights)))
    return dict(
        weight_effective_sample_count=min(ess, len(work)),
        max_normalized_weight=float(np.exp(-normalization)),
    )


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
    logits = [
        -beta * (forward - delta) - shift,
        -beta * (reverse + delta) + shift,
    ]
    forward_acceptance, reverse_acceptance = (float(np.mean(expit(x))) for x in logits)
    if min(forward_acceptance, reverse_acceptance) < 1e-6:
        raise ValueError("BAR bidirectional work distributions have insufficient overlap")
    # Two-state MBAR overlap scalar. The logits use opposite orientations in the two ensembles.
    mixing = math.fsum(float(np.sum(expit(x) * expit(-x))) for x in logits)
    overlap = min(1.0, mixing * (1 / len(forward) + 1 / len(reverse)))
    return delta, dict(
        two_state_overlap=overlap,
        forward_acceptance=forward_acceptance,
        reverse_acceptance=reverse_acceptance,
    )


def _estimate(forward, reverse, beta, method):
    if method == "fep_forward":
        return _fep_forward(forward, beta)
    if method == "fep_reverse":
        return _fep_reverse(reverse, beta)
    if method == "bar":
        return _bar(forward, reverse, beta)[0]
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
    time_range = window.get("time_range_ps")
    if time_range is not None:
        start, stop = time_range
        if not time[0] <= start < stop <= time[-1]:
            raise ValueError("TI time_range_ps must lie within the recorded window")
        selection = (time > start) & (time < stop)
        boundaries = np.interp([start, stop], time, derivatives)
        source_start = max(0, np.searchsorted(time, start, side="right") - 1)
        source_stop = min(len(time) - 1, np.searchsorted(time, stop))
        source_gaps = np.diff(time[source_start : source_stop + 1])
        recorded = time[(time >= start) & (time <= stop)]
        derivatives = np.r_[boundaries[0], derivatives[selection], boundaries[1]]
        time = np.r_[start, time[selection], stop]
    else:
        source_gaps = np.diff(time)
        recorded = time
    if len(recorded) < 2:
        raise ValueError("TI time_range_ps must contain at least two recorded samples")
    largest_gap = float(max(source_gaps))
    if "max_sample_gap_ps" in window:
        limit = window["max_sample_gap_ps"]
        if not math.isfinite(limit) or limit <= 0 or largest_gap > limit * (1 + 1e-10):
            raise ValueError("TI window exceeds max_sample_gap_ps or its limit is invalid")
    bounds = time[[0, -1]].tolist()
    recorded = recorded - time[0]
    time = time - time[0]
    integral = cumulative_trapezoid(derivatives, time, initial=0)
    count = blocks or 1
    edges = np.linspace(0, time[-1], count + 1)
    owned_samples = np.diff(np.searchsorted(recorded, edges, side="left"))
    owned_samples[-1] += np.count_nonzero(recorded == edges[-1])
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
        sample_count=len(recorded),
        time_range_ps=bounds,
        largest_sample_gap_ps=largest_gap,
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


def _read_gromacs_dhdl_windows(windows):
    if not 2 <= len(windows) <= 128:
        raise ValueError("gromacs_dhdl_windows requires 2-128 lambda windows")
    parsed = []
    for window in windows:
        path = window["path"]
        column = window.get("dudlambda_column", 1)
        time_column = window.get("time_column", 0)
        time_unit = window.get("time_unit", "ps")
        if type(column) is not int or type(time_column) is not int or time_unit not in {"ps", "fs"}:
            raise ValueError("GROMACS dhdl columns must be integers and time_unit must be ps or fs")
        times, derivatives = [], []
        with open(path, encoding="utf-8") as stream:
            for line in stream:
                line = line.strip()
                if not line or line[0] in "#@":
                    continue
                fields = line.split()
                if max(column, time_column) >= len(fields):
                    raise ValueError(f"GROMACS dhdl row has no requested column: {path}")
                try:
                    times.append(float(fields[time_column]) * (0.001 if time_unit == "fs" else 1))
                    derivatives.append(float(fields[column]))
                except ValueError as exc:
                    raise ValueError(f"invalid GROMACS dhdl numeric row in {path}") from exc
        parsed.append(
            dict(
                **{"lambda": window["lambda"]},
                time_ps=times,
                dudlambda_kj_mol=derivatives,
            )
        )
    return parsed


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
        if "gromacs_dhdl_windows" in spec:
            if "ti_windows" in spec or "lambda" in spec:
                raise ValueError("Use one TI input form")
            delta, details = _timed_ti(
                _read_gromacs_dhdl_windows(spec["gromacs_dhdl_windows"]),
                blocks,
            )
        elif "ti_windows" in spec:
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
    bar_diagnostics = None
    if method == "bar":
        delta, bar_diagnostics = _bar(forward, reverse, beta)
    else:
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
    result["work_weight_diagnostics"] = {
        label: _exponential_weight_diagnostics(work, beta)
        for label, work in (("forward", forward), ("reverse", reverse))
        if work is not None
    }
    if reverse is not None and forward is not None:
        crosscheck = dict(forward=_fep_forward(forward, beta), reverse=_fep_reverse(reverse, beta))
        if method == "bar":
            crosscheck["bar"] = delta
        else:
            try:
                crosscheck["bar"], bar_diagnostics = _bar(forward, reverse, beta)
            except ValueError as exc:
                crosscheck["bar"] = None
                result["bar_crosscheck_diagnostic"] = str(exc)
        result["fep_crosscheck_kj_mol"] = crosscheck
    if bar_diagnostics is not None:
        result["bar_overlap"] = bar_diagnostics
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
        or reduced.shape[0] < len(counts)
        or np.any(counts <= 0)
        or not np.isfinite(reduced).all()
    ):
        raise ValueError(
            "reduced_potentials must include K sampled rows before any unsampled target rows"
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
    pair_overlap = np.minimum(sampled_overlap, sampled_overlap.T)
    upper = pair_overlap[np.triu_indices(len(counts), 1)]
    min_pair_overlap = float(upper.min()) if len(upper) else 1.0
    numerical_floor = np.finfo(float).eps * max(1, len(counts))
    weak_reference = 1 / float(max(selected_counts))
    if threshold > 0 and min_pair_overlap <= threshold:
        diagnostic = dict(
            status="disconnected_at_requested_threshold",
            minimum_pair_overlap=min_pair_overlap,
            requested_threshold=threshold,
            sampled_state_count=len(counts),
            suggestion="Add equilibrated intermediate windows or lower the diagnostic threshold only when independent overlap evidence supports it.",
        )
        raise FreeEnergyIdentifiabilityError(
            "MBAR sampled states are disconnected at the supplied overlap threshold",
            diagnostic,
        )
    if min_pair_overlap <= numerical_floor:
        diagnostic = dict(
            status="numerically_disconnected",
            minimum_pair_overlap=min_pair_overlap,
            numerical_floor=numerical_floor,
            sampled_state_count=len(counts),
            suggestion="Add one or more equilibrated intermediate lambda windows and rerun overlap diagnostics before interpreting MBAR.",
        )
        raise FreeEnergyIdentifiabilityError(
            "MBAR sampled states are numerically disconnected: "
            f"minimum pair overlap {min_pair_overlap:.3e} is at the "
            f"floating-point floor {numerical_floor:.3e}; add an intermediate window",
            diagnostic,
        )
    identifiability = "weak_overlap" if min_pair_overlap < weak_reference else "connected"
    reachable = np.arange(len(counts)) == 0
    edges = np.minimum(sampled_overlap, sampled_overlap.T) > threshold
    while True:
        expanded = reachable | edges[reachable].any(axis=0)
        if np.array_equal(expanded, reachable):
            break
        reachable = expanded
    if not reachable.all():
        diagnostic = dict(
            status="disconnected_at_requested_threshold",
            minimum_pair_overlap=min_pair_overlap,
            requested_threshold=threshold,
            sampled_state_count=len(counts),
            suggestion="Add equilibrated intermediate windows or lower the diagnostic threshold only when independent overlap evidence supports it.",
        )
        raise FreeEnergyIdentifiabilityError(
            "MBAR sampled states are disconnected at the supplied overlap threshold",
            diagnostic,
        )
    delta = model.compute_free_energy_differences(compute_uncertainty=True)
    if not (np.isfinite(delta["Delta_f"]).all() and np.isfinite(delta["dDelta_f"]).all()):
        raise ValueError("MBAR returned nonfinite free-energy differences or uncertainties")
    result = dict(
        method="mbar",
        temperature_k=temperature,
        free_energy_differences_kj_mol=(rt * np.asarray(delta["Delta_f"])).tolist(),
        uncertainty_kj_mol=(rt * np.asarray(delta["dDelta_f"])).tolist(),
        overlap=overlap["matrix"].tolist(),
        overlap_diagnostics=dict(
            minimum_pair_overlap=min_pair_overlap,
            numerical_floor=numerical_floor,
            weak_overlap_reference=weak_reference,
            identifiability=identifiability,
            connected_at_requested_threshold=bool(reachable.all()),
        ),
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
