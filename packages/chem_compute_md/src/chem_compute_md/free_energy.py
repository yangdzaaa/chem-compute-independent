"""Alchemical free-energy estimators with explicit units and uncertainty limits."""

from __future__ import annotations

import hashlib
import math
import os
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import numpy as np
from chem_compute_core.runtime_support import JsonDict
from numpy.typing import NDArray
from scipy.optimize import brentq
from scipy.sparse.csgraph import connected_components
from scipy.special import expit, logsumexp

from chem_compute_md.time_statistics import check_cadence, within_gap_limit

if TYPE_CHECKING:
    from .gromacs_dhdl import DhdlWindow

R_KJ_MOL_K = 0.00831446261815324


class FreeEnergyIdentifiabilityError(ValueError):
    """A sampled free energy is numerically or statistically unidentifiable."""

    def __init__(self, message, diagnostic):
        super().__init__(message)
        self.diagnostic = diagnostic


def _array(values: Any, name: str, maximum: int = 250_000) -> NDArray[np.float64]:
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


def _ti(x, y, blocks):
    if len(np.unique(x)) != len(x):
        raise ValueError("TI lambda values must be distinct")
    from scipy.integrate import trapezoid

    delta = float(trapezoid(y, x))
    result = dict(lambda_values=x.tolist(), mean_dudlambda=y.tolist())
    if blocks is not None:
        raise ValueError("TI window means cannot supply time blocks. Omit blocks.")
    return delta, result


def _ti_window(window: JsonDict, blocks: int | None) -> JsonDict:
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
        source_time = time[source_start : source_stop + 1]
        recorded = time[(time >= start) & (time <= stop)]
        derivatives = np.r_[boundaries[0], derivatives[selection], boundaries[1]]
        time = np.r_[start, time[selection], stop]
    else:
        source_time = time
        recorded = time
    if len(recorded) < 2:
        raise ValueError("TI time_range_ps must contain at least two recorded samples")
    largest_gap = float(max(np.diff(source_time)))
    if "max_sample_gap_ps" in window:
        limit = window["max_sample_gap_ps"]
        if not within_gap_limit(source_time, limit):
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


def _ti_interval(
    result: JsonDict, delta: float, variances: NDArray[np.float64], blocks: int
) -> None:
    from scipy.stats import t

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


def _timed_ti(windows, blocks, *, native_order=False):
    # GROMACS defines the direction via state indices. SciPy integrates signed
    # intervals in that order, including a decreasing lambda schedule.
    ordered = windows if native_order else sorted(windows, key=lambda window: window["lambda"])
    x = _array([window["lambda"] for window in ordered], "TI window lambda")
    details = [_ti_window(window, blocks) for window in ordered]
    means = np.array([window["mean_kj_mol"] for window in details])
    delta, result = _ti(x, means, None)
    result.update(status="not_requested", windows=details, ci95_kj_mol=None)
    if blocks is not None:
        spacing = np.diff(x)
        weights = np.r_[spacing, 0] / 2 + np.r_[0, spacing] / 2
        variances = (weights * [window["sem_kj_mol"] for window in details]) ** 2
        _ti_interval(result, delta, variances, blocks)
    return delta, result


def _vector_ti(
    windows: list[DhdlWindow], states: list[tuple[float, ...]], blocks: int | None
) -> tuple[float, JsonDict]:
    """Trapezoidal line integral on the ordered native path, with paired time blocks."""
    active = list(windows[0].component_derivatives)
    positions = [windows[0].components.index(name) for name in active]
    steps = np.diff(np.asarray(states)[:, positions], axis=0)
    weights = np.zeros((len(states), len(active)))
    weights[:-1] += steps / 2
    weights[1:] += steps / 2
    details = []
    variances = []
    means = []
    for window, weight in zip(windows, weights, strict=True):
        components = {
            name: _ti_window(
                dict(
                    time_ps=window.time_ps,
                    time_range_ps=window.source["time_range_ps"],
                    dudlambda_kj_mol=window.component_derivatives[name],
                ),
                blocks,
            )
            for name in active
        }
        means.append([components[name]["mean_kj_mol"] for name in active])
        row: JsonDict = dict(
            state_index=window.state, components=components, integration_weights=weight.tolist()
        )
        if blocks is not None:
            # The same window contributes to both incident segments. Combine
            # gradients *within each time block* before estimating variation.
            paired = np.asarray([components[name]["block_means_kj_mol"] for name in active])
            contributions = weight @ paired
            row["weighted_block_contributions_kj_mol"] = contributions.tolist()
            variances.append(float(contributions.var(ddof=1) / blocks))
        details.append(row)
    g = np.asarray(means)
    increments = steps * (g[:-1] + g[1:]) / 2
    segments = [
        dict(
            from_state=i,
            to_state=i + 1,
            delta_lambda=steps[i].tolist(),
            component_delta_kj_mol=row.tolist(),
            delta_kj_mol=math.fsum(row),
        )
        for i, row in enumerate(increments)
    ]
    delta = math.fsum(edge["delta_kj_mol"] for edge in segments)
    result: JsonDict = dict(
        status="not_requested",
        ci95_kj_mol=None,
        windows=details,
        lambda_vectors=[list(state) for state in states],
        active_components=active,
        segments=segments,
        integration="Signed vector trapezoids in native state order; component arrays follow active_components. Project paired within-window blocks before combining independent windows.",
    )
    if blocks is not None:
        _ti_interval(result, delta, np.asarray(variances), blocks)
    return delta, result


def _ti_result(temperature: float, delta: float, details: JsonDict) -> JsonDict:
    return dict(
        method="ti",
        delta_kj_mol=delta,
        temperature_k=temperature,
        uncertainty=details,
        units="kJ/mol",
        scientific_qualification_passed=False,
        limitations=(
            "Trapezoidal line integral of measured time-mean gradients in declared state order. "
            "Paired component blocks assume independent windows and sufficiently long "
            "independent time blocks. The interval excludes path discretization error."
            if "active_components" in details
            else "Trapezoidal TI uses lambda means. Time blocks assume independent windows and sufficiently long independent blocks. The interval excludes lambda quadrature error."
        ),
    )


def _read_gromacs_dhdl_windows(windows):
    from .gromacs_dhdl import femtoseconds_to_ps

    if not 2 <= len(windows) <= 128:
        raise ValueError("gromacs_dhdl_windows requires 2-128 lambda windows")
    parsed = []
    used_columns = set()
    for window in windows:
        if "lambda" not in window or {
            "replica_id", "expected_sha256", "expected_last_time_ps", "continuations",
            "production", "production_binding_sha256",
        }.intersection(window):
            raise ValueError("Column-based DHDL TI requires a scalar lambda per window")
        path = window["path"]
        column = window.get("dudlambda_column", 1)
        time_column = window.get("time_column", 0)
        time_unit = window.get("time_unit", "ps")
        if type(column) is not int or type(time_column) is not int or time_unit not in {"ps", "fs"}:
            raise ValueError("GROMACS dhdl columns must be integers and time_unit must be ps or fs")
        if min(column, time_column) < 0 or column == time_column:
            raise ValueError("GROMACS dhdl time and derivative require distinct nonnegative columns")
        parse_time = femtoseconds_to_ps if time_unit == "fs" else float
        times: list[float] = []
        derivatives: list[float] = []
        try:
            with open(path, encoding="utf-8") as stream:
                before = os.fstat(stream.fileno())
                source_column = (before.st_dev, before.st_ino, column)
                if source_column in used_columns:
                    raise ValueError("different lambda windows cannot use the same derivative column")
                used_columns.add(source_column)
                for line in stream:
                    line = line.strip()
                    if line.startswith("@") and line[1:].lstrip().startswith("subtitle") and (
                        "lambda" in line or "state " in line
                    ):
                        raise ValueError("Use gromacs_lambda_states and state_index for native XVG")
                    if not line or line[0] in "#@":
                        continue
                    fields = line.split()
                    if max(column, time_column) >= len(fields):
                        raise ValueError(f"GROMACS dhdl row has no requested column: {path}")
                    if len(times) >= 250_000:
                        raise ValueError("GROMACS dhdl exceeds the local 250000 row limit")
                    times.append(parse_time(fields[time_column]))
                    derivatives.append(float(fields[column]))
                after = os.fstat(stream.fileno())
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise ValueError("DHDL source changed during reading")
        except (OSError, UnicodeError, ValueError) as exc:
            raise ValueError(f"GROMACS dhdl {path}: {exc}") from exc
        parsed.append(
            dict(
                **{"lambda": window["lambda"]},
                time_ps=times,
                dudlambda_kj_mol=derivatives,
                **{
                    key: window[key] for key in ("time_range_ps", "max_sample_gap_ps")
                    if key in window
                },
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


def _native_dhdl_sampling(window, required, *, decorrelate, replica_samples=None):
    start, stop = window.source["time_range_ps"]
    indices = np.flatnonzero((window.time_ps >= start) & (window.time_ps <= stop))
    selected_time = window.time_ps[indices]
    missing = sorted(set(required) - window.differences_kj_mol.keys())
    if missing:
        raise FreeEnergyIdentifiabilityError(
            "GROMACS window lacks required foreign-state energies",
            dict(
                status="missing_foreign_state_energies",
                state_index=window.state,
                missing_target_indices=missing,
                suggestion="Export the missing foreign-state energies or widen calc-lambda-neighbors.",
            ),
        )
    if replica_samples is not None:
        # Compare the data entering MBAR before thinning. Changing an XVG
        # title, shifting the clock or permuting legend columns must not
        # turn an existing series into another independent simulation.
        # Also compare individual continuation segments (including the
        # repeated prefix). Repackaging a segment as a new replica does
        # not create another independent sample.
        sequences = [indices]
        first = window.source["first_xvg_row"]
        for segment in window.source.get("segments", []):
            start_row = segment["first_joined_row"] - segment["overlap_rows_removed"]
            a = max(0, start_row - first)
            b = min(len(indices), segment["last_joined_row"] + 1 - first)
            if b - a >= 2 and b - a < len(indices):
                sequences.append(indices[a:b])
        identities = set()
        for i, sequence in enumerate(sequences):
            digest = hashlib.sha256()
            varying = False
            for target in required:
                if target == window.state:
                    continue
                values = window.differences_kj_mol[target][sequence].astype("<f8", copy=False)
                values[values == 0] = 0.0
                digest.update(values)
                varying |= bool(np.any(values != values[0]))
            identity = (window.state, digest.hexdigest())
            if i == 0:
                window.source["selected_delta_h_sha256"] = identity[1]
            # Identical constant contrasts alone do not identify a simulation.
            if varying:
                identities.add(identity)
        if identities.intersection(replica_samples):
            raise ValueError("reused nonconstant MBAR sample sequence within a lambda state")
        replica_samples.update(identities)
    if not decorrelate:
        return indices, dict(status="not_decorrelated", retained_sample_count=len(indices))
    try:
        check_cadence(selected_time, {})
    except ValueError as exc:
        raise ValueError(
            f"DHDL decorrelation requires uniformly spaced samples in each replica: {exc}"
        ) from exc
    observables = {
        f"delta_h_to_state_{target}": window.differences_kj_mol[target][indices]
        for target in required
        if target != window.state
    }
    if window.derivative_kj_mol is not None:
        observables["dudlambda"] = window.derivative_kj_mol[indices]
    if not observables:
        raise ValueError("DHDL decorrelation needs a derivative or a foreign-state energy")
    # Use the most correlated observed series to thin the common sample columns.
    samples = [
        (name, *_decorrelated_indices(values, 0)) for name, values in observables.items()
    ]
    name, subset, diagnostics = max(
        samples,
        key=lambda item: (
            item[2]["statistical_inefficiency"], item[2]["status"] != "constant_observable"
        ),
    )
    return indices[subset], diagnostics | dict(observable=name)


def _gromacs_bar(windows, groups, temperature, blocks):
    pairs = []
    for lower, upper in pairwise(windows):
        forward = lower.differences_kj_mol[upper.state][groups[id(lower)]]
        reverse = upper.differences_kj_mol[lower.state][groups[id(upper)]]
        try:
            result = estimate(dict(
                method="bar", temperature_k=temperature, blocks=blocks,
                forward_delta_u_kj_mol=forward, reverse_delta_u_kj_mol=reverse,
            ))
        except ValueError as exc:
            if "overlap" not in str(exc):
                raise
            raise FreeEnergyIdentifiabilityError(
                str(exc),
                dict(
                    status="disconnected_bar_pair", state_indices=[lower.state, upper.state],
                    suggestion="Add an equilibrated intermediate window and export both directions.",
                ),
            ) from exc
        pairs.append(dict(state_indices=[lower.state, upper.state], **result))
    return dict(
        method="bar", temperature_k=temperature, units="kJ/mol",
        delta_kj_mol=math.fsum(pair["delta_kj_mol"] for pair in pairs), pairs=pairs,
        uncertainty=dict(status="pair_intervals_only", ci95_kj_mol=None),
        scientific_qualification_passed=False,
        limitations="Adjacent BAR pairs share samples in intermediate windows. Pair intervals alone do not determine the total interval.",
    )


def _native_overlap(diagnostic: JsonDict, sampled: list[int]) -> None:
    """Identify actual windows to resample even if a target splits their state indices."""
    diagnostic["sampled_state_indices"] = sampled
    if link := diagnostic.get("weakest_adjacent_link_state_indices"):
        diagnostic["weakest_adjacent_link_row_indices"] = link
        diagnostic["weakest_adjacent_link_state_indices"] = [sampled[i] for i in link]
    if "sampled_components" in diagnostic:
        diagnostic["sampled_components"] = [
            [sampled[i] for i in group] for group in diagnostic["sampled_components"]
        ]


def _native_endpoints(result: JsonDict, order: list[int]) -> JsonDict:
    # Matrix rows put every unsampled state last. Use PyMBAR's actual pair
    # uncertainty; differences of estimates relative to row zero are correlated.
    states = [0, len(order) - 1]
    i, j = (order.index(state) for state in states)
    return dict(
        state_indices=states,
        matrix_rows=[i, j],
        sampled=[row not in result["target_state_indices"] for row in (i, j)],
        delta_kj_mol=result["free_energy_differences_kj_mol"][i][j],
        standard_uncertainty_kj_mol=result["uncertainty_kj_mol"][i][j],
        weight_effective_sample_count=[result["weight_effective_sample_count"][row] for row in (i, j)],
    )


def estimate_gromacs_dhdl(spec):
    from .gromacs_dhdl import _MAX_MATRIX_CELLS, read_dhdl_window

    temperature = float(spec["temperature_k"])
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature_k must be positive")
    states = [tuple(vector) for vector in spec["gromacs_lambda_states"]]
    if (
        not 2 <= len(states) <= 128
        or len(set(states)) != len(states)
        or not 1 <= len(states[0]) <= 8
        or any(
            len(state) != len(states[0]) or not all(0 <= value <= 1 for value in state)
            for state in states
        )
    ):
        raise ValueError("gromacs_lambda_states must list distinct, equally sized vectors in [0, 1]")
    method = spec["method"]
    entries = spec["gromacs_dhdl_windows"]
    if not 2 <= len(entries) <= 128 or any("state_index" not in entry for entry in entries):
        raise ValueError("Provide 2-128 native XVG windows identified by state_index")
    if method not in {"ti", "bar", "mbar"}:
        raise ValueError("Native DHDL supports TI, BAR and MBAR")
    if "minimum_sampled_overlap" in spec and method != "mbar":
        raise ValueError("minimum_sampled_overlap applies to MBAR")
    if "include_sample_indices" in spec and method == "ti":
        raise ValueError("include_sample_indices applies to BAR or MBAR")
    target_states = set(spec.get("gromacs_unsampled_target_indices", ()))
    if target_states - set(range(len(states))) or (target_states and method != "mbar"):
        raise ValueError("Only MBAR accepts declared unsampled target indices from the lambda list")
    forbidden = {
        "sample_counts", "reduced_potentials", "decorrelation_observables",
        "equilibration_start_indices", "forward_delta_u_kj_mol", "reverse_delta_u_kj_mol",
        "ti_windows", "lambda", "dudlambda_kj_mol", "decorrelate_work",
    }
    if forbidden.intersection(spec):
        raise ValueError("Use native GROMACS windows without separate estimator input arrays")
    decorrelate = spec.get("gromacs_decorrelate", False)
    blocks = spec.get("blocks")
    if decorrelate and (method == "ti" or blocks is not None):
        raise ValueError("DHDL thinning applies to BAR or MBAR without raw time blocks")
    windows, file_ids, digests = [], set(), set()
    vector_ti = method == "ti" and len(states[0]) > 1
    budget = _MAX_MATRIX_CELLS
    for entry in entries:
        window = read_dhdl_window(entry, states, temperature, width_budget=budget, vector_ti=vector_ti)
        budget -= window.source["cells_read"]
        for source in window.source.get("segments", [window.source]):
            file_id = source.pop("file_identity")
            digest = source["sha256"]
            if file_id in file_ids or digest in digests:
                raise ValueError("DHDL windows must refer to distinct source outputs")
            file_ids.add(file_id)
            digests.add(digest)
        if windows and window.components != windows[0].components:
            raise ValueError("GROMACS XVG lambda component names and order differ between windows")
        windows.append(window)
    windows.sort(key=lambda window: window.state)
    sampled = sorted(set(range(len(states))) - target_states)
    present = {window.state for window in windows}
    if len(sampled) < 2 or present & target_states:
        raise ValueError("Declare at least two sampled states and provide windows only for sampled states")
    if missing := sorted(set(sampled) - present):
        raise FreeEnergyIdentifiabilityError(
            "GROMACS lambda schedule has missing sampled windows",
            dict(
                status="missing_sampled_windows", missing_state_indices=missing,
                lambda_vectors=[list(states[index]) for index in missing],
                suggestion="Collect or run the listed sampled windows before combining them.",
            ),
        )
    if len(present) < len(windows):
        if method != "mbar":
            raise ValueError("DHDL TI and BAR expect one window per sampled state")
        replica_keys = {(window.state, window.source["replica_id"]) for window in windows}
        if len(replica_keys) != len(windows) or any(
            not window.source["replica_id"] for window in windows
            if sum(other.state == window.state for other in windows) > 1
        ):
            raise ValueError("Repeated MBAR windows require distinct replica_id values within each state")
    if vector_ti:
        delta, details = _vector_ti(windows, states, blocks)
        result = _ti_result(temperature, delta, details)
        row_order = sampled
    elif method == "ti":
        if any(window.derivative_kj_mol is None for window in windows):
            raise ValueError("Native DHDL TI requires a scalar lambda and an identified derivative column")
        delta, details = _timed_ti(
            [
                {
                    "lambda": states[window.state][0],
                    "time_ps": window.time_ps,
                    "dudlambda_kj_mol": window.derivative_kj_mol,
                    "time_range_ps": window.source["time_range_ps"],
                }
                for window in windows
            ],
            blocks,
            native_order=True,
        )
        result = _ti_result(temperature, delta, details)
        row_order = sampled
    else:
        row_order = sampled + sorted(target_states)
        indices = {}
        replica_samples: set[tuple[int, str]] | None = set() if method == "mbar" else None
        for window in windows:
            required = row_order
            if method == "bar":
                required = range(max(0, window.state - 1), min(len(states), window.state + 2))
            indices[id(window)], diagnostics = _native_dhdl_sampling(
                window, required, decorrelate=decorrelate, replica_samples=replica_samples
            )
            window.source["sampling"] = diagnostics
            if spec.get("include_sample_indices", False):
                start, _ = window.source["time_range_ps"]
                first_local_row = np.searchsorted(window.time_ps, start)
                rows = indices[id(window)] - first_local_row + window.source["first_xvg_row"]
                if "segments" in window.source:
                    for segment in window.source["segments"]:
                        first = segment["first_joined_row"]
                        start, stop = np.searchsorted(rows, [first, segment["last_joined_row"] + 1])
                        segment["selected_xvg_rows"] = (
                            rows[start:stop] - first + segment["first_xvg_row"]
                        ).tolist()
                else:
                    window.source["selected_xvg_rows"] = rows.tolist()
        if method == "bar":
            result = _gromacs_bar(windows, indices, temperature, blocks)
        else:
            if len(row_order) * sum(map(len, indices.values())) > _MAX_MATRIX_CELLS:
                raise ValueError("DHDL reduced potential matrix exceeds the local cell limit")
            counts = [sum(len(indices[id(w)]) for w in windows if w.state == s) for s in sampled]
            reduced = np.concatenate([
                np.vstack([window.differences_kj_mol[index][indices[id(window)]] for index in row_order])
                for window in windows
            ], axis=1) / (R_KJ_MOL_K * temperature)
            try:
                result = mbar_delta(dict(
                    method="mbar", temperature_k=temperature, blocks=blocks,
                    reduced_potentials=reduced, sample_counts=counts,
                    **({"minimum_sampled_overlap": spec["minimum_sampled_overlap"]}
                       if "minimum_sampled_overlap" in spec else {}),
                ))
            except FreeEnergyIdentifiabilityError as exc:
                _native_overlap(exc.diagnostic, sampled)
                raise
            _native_overlap(result["overlap_diagnostics"], sampled)
            result["native_endpoints"] = _native_endpoints(result, row_order)
            for summary, state in zip(result["state_sampling"], sampled, strict=True):
                summary["native_state_index"] = state
                if decorrelate:
                    summary["status"] = "preprocessed_per_native_window"
    result["gromacs_dhdl"] = dict(
        lambda_components=list(windows[0].components),
        lambda_states=[list(state) for state in states], result_state_indices=row_order,
        energy_unit="kJ/mol",
        reference=(
            "Integrated dH/dlambda from first to last native state"
            if method == "ti"
            else "Foreign-state Delta H relative to each sample's native state under a common ensemble"
        ),
        windows=[window.source for window in windows],
    )
    return result


def estimate(spec):
    temperature = float(spec["temperature_k"])
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature_k must be positive")
    beta = 1 / (R_KJ_MOL_K * temperature)
    method = spec.get("method", "bar")
    if (
        {"gromacs_decorrelate", "gromacs_unsampled_target_indices"}.intersection(spec)
        or ("gromacs_dhdl_windows" in spec and method != "ti")
    ):
        raise ValueError("Use gromacs_lambda_states for native XVG options")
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
            if {"ti_windows", "lambda", "dudlambda_kj_mol"}.intersection(spec):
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
            order = np.argsort(lambdas)
            delta, details = _ti(lambdas[order], derivatives[order], blocks)
        return _ti_result(temperature, delta, details)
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
        forward_fep = _fep_forward(forward, beta)
        reverse_fep = _fep_reverse(reverse, beta)
        crosscheck = dict(forward=forward_fep, reverse=reverse_fep)
        cycle_closure = float(forward_fep - reverse_fep)
        result["hysteresis_kj_mol"] = cycle_closure
        result["cycle_closure_kj_mol"] = cycle_closure
        result["cycle_closure_diagnostic"] = dict(
            status="descriptive",
            value_kj_mol=cycle_closure,
            interpretation=(
                "The forward A->B and reverse B->A estimates do not close by this residual. "
                "It is a sampling-consistency diagnostic, not an uncertainty interval."
            ),
            requires_equilibrated_bidirectional_samples=True,
        )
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
        "gromacs_dhdl_windows",
        "gromacs_decorrelate",
        "gromacs_unsampled_target_indices",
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
    try:
        model = MBAR(reduced, fitted_counts, maximum_iterations=5000, relative_tolerance=1e-10)
        overlap = model.compute_overlap()
    except Exception as exc:
        # PyMBAR versions differ in how they report an ill-conditioned
        # overlap solve. Keep the scientific failure structured so the MCP
        # route can return a recovery diagnostic instead of handler_exception.
        raise FreeEnergyIdentifiabilityError(
            "MBAR overlap solve is numerically unstable",
            dict(
                status="numerically_unstable",
                sampled_state_count=len(counts),
                suggestion=(
                    "Inspect adjacent lambda windows, discard non-equilibrated samples, "
                    "and add equilibrated intermediate windows before rerunning MBAR."
                ),
                cause=str(exc),
            ),
        ) from exc
    overlap_matrix = np.asarray(overlap.get("matrix"), dtype=float)
    if (
        overlap_matrix.shape != (len(reduced), len(reduced))
        or not np.isfinite(overlap_matrix).all()
    ):
        raise FreeEnergyIdentifiabilityError(
            "MBAR returned a non-finite overlap matrix",
            dict(
                status="numerically_unstable",
                sampled_state_count=len(counts),
                suggestion=(
                    "Inspect adjacent lambda windows, discard non-equilibrated samples, "
                    "and add equilibrated intermediate windows before rerunning MBAR."
                ),
            ),
        )
    sampled_overlap = overlap_matrix[: len(counts), : len(counts)]
    threshold = spec.get("minimum_sampled_overlap", 0)
    if not 0 <= threshold < 1:
        raise ValueError("minimum_sampled_overlap must be in [0, 1)")
    pair_overlap = np.minimum(sampled_overlap, sampled_overlap.T)
    upper = pair_overlap[np.triu_indices(len(counts), 1)]
    min_pair_overlap = float(upper.min()) if len(upper) else 1.0
    adjacent = np.diag(pair_overlap, k=1)
    weakest_link_index = int(np.argmin(adjacent)) if len(adjacent) else None
    weakest_link_overlap = float(adjacent[weakest_link_index]) if len(adjacent) else 1.0
    numerical_floor = np.finfo(float).eps * max(1, len(counts))
    weak_reference = 1 / float(max(selected_counts))
    # PyMBAR O[i,j] describes direct overlap. Distant lambda windows may be
    # linked only through intermediate sampled states. Targets cannot bridge.
    def connected(cutoff):
        return connected_components(
            pair_overlap > cutoff, directed=False, return_labels=False
        ) == 1

    def components(cutoff):
        count, memberships = connected_components(pair_overlap > cutoff, directed=False)
        return [np.flatnonzero(memberships == index).tolist() for index in range(count)]

    threshold_explicit = "minimum_sampled_overlap" in spec
    if threshold > 0 and not connected(threshold):
        raise FreeEnergyIdentifiabilityError(
            "MBAR sampled states are disconnected at the supplied overlap threshold",
            dict(
                status="disconnected_at_requested_threshold",
                minimum_pair_overlap=min_pair_overlap,
                requested_threshold=threshold,
                threshold_source="explicit",
                weakest_adjacent_link_state_indices=(
                    [weakest_link_index, weakest_link_index + 1]
                    if weakest_link_index is not None else None
                ),
                weakest_adjacent_link_overlap=weakest_link_overlap,
                sampled_state_count=len(counts),
                sampled_components=components(threshold),
                suggestion=(
                    "Check the weakest adjacent lambda link and add equilibrated "
                    "intermediate lambda windows before rerunning MBAR."
                ),
            ),
        )
    if not connected(numerical_floor):
        raise FreeEnergyIdentifiabilityError(
            "MBAR sampled states are numerically disconnected at the floating-point floor",
            dict(
                status="numerically_disconnected",
                minimum_pair_overlap=min_pair_overlap,
                numerical_floor=numerical_floor,
                threshold_source="floating_point_floor",
                weakest_adjacent_link_state_indices=(
                    [weakest_link_index, weakest_link_index + 1]
                    if weakest_link_index is not None else None
                ),
                weakest_adjacent_link_overlap=weakest_link_overlap,
                sampled_state_count=len(counts),
                sampled_components=components(numerical_floor),
                suggestion=(
                    "Add equilibrated intermediate lambda windows around the weakest "
                    "adjacent link and rerun overlap diagnostics."
                ),
            ),
        )
    identifiability = "connected" if connected(weak_reference) else "weak_overlap"
    delta = model.compute_free_energy_differences(compute_uncertainty=True)
    if not (np.isfinite(delta["Delta_f"]).all() and np.isfinite(delta["dDelta_f"]).all()):
        raise ValueError("MBAR returned nonfinite free-energy differences or uncertainties")
    result = dict(
        method="mbar",
        temperature_k=temperature,
        free_energy_differences_kj_mol=(rt * np.asarray(delta["Delta_f"])).tolist(),
        uncertainty_kj_mol=(rt * np.asarray(delta["dDelta_f"])).tolist(),
        overlap=overlap_matrix.tolist(),
        overlap_diagnostics=dict(
            minimum_pair_overlap=min_pair_overlap,
            minimum_adjacent_overlap=weakest_link_overlap,
            weakest_adjacent_link_state_indices=(
                [weakest_link_index, weakest_link_index + 1]
                if weakest_link_index is not None else None
            ),
            numerical_floor=numerical_floor,
            weak_overlap_reference=weak_reference,
            identifiability=identifiability,
            threshold_source="explicit" if threshold_explicit else "floating_point_floor",
            requested_threshold=threshold if threshold_explicit else None,
            connected_at_requested_threshold=True,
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
