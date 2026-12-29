"""One-dimensional binned free energies with optional periodic collective variables."""

import hashlib
import json
from itertools import pairwise

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.special import logsumexp


def _samples(row, e, period):
    x = np.asarray(row["samples"], float)
    if period:
        x = (x - e[0]) % period + e[0]
    if x.ndim != 1 or not x.size or not np.isfinite(x).all() or x.min() < e[0] or x.max() > e[-1]:
        raise ValueError("require finite samples inside grid")
    return x


def _window_support(windows, e, period):
    if not 2 <= len(windows) <= 128 or len(e) * len(windows) > 100000:
        raise ValueError("require 2-128 windows and at most 100000 grid entries")
    centers = np.asarray([w["center"] for w in windows])
    k = np.asarray([w["k"] for w in windows])
    if not np.isfinite([centers, k]).all() or np.any(np.diff(centers) <= 0) or np.any(k <= 0):
        raise ValueError("order harmonic windows by center and use positive k")
    hist = np.array(
        [
            w["_histogram"] if "_histogram" in w else np.histogram(_samples(w, e, period), e)[0]
            for w in windows
        ]
    )
    size = hist.sum(axis=1)[:, None]
    norm = hist / size
    overlap = np.minimum(norm[:-1], norm[1:]).sum(axis=1)
    if period:
        if centers[0] < e[0] or centers[-1] >= e[-1]:
            raise ValueError("periodic centers must lie in the half-open grid")
        overlap = np.append(overlap, np.minimum(norm[-1], norm[0]).sum())
    support = (hist > 0).astype(np.int32)
    _, labels = connected_components((support @ support.T) > 0, directed=False)
    return centers, k, hist, size, support, overlap, labels


def _overlap_report(windows, e, period, min_overlap):
    centers, _, hist, _, support, overlap, labels = _window_support(windows, e, period)
    next_index = (np.arange(len(overlap)) + 1) % len(centers)
    groups = [centers[labels == label].tolist() for label in np.unique(labels)]
    pairs = []
    for i, fraction in enumerate(overlap):
        j = next_index[i]
        if fraction > 0 and fraction >= min_overlap:
            continue
        seam = j == 0
        midpoint = (centers[i] + centers[j] + (period if seam else 0)) / 2
        if period:
            midpoint = (midpoint - e[0]) % period + e[0]
        pairs.append(
            dict(
                centers=[float(centers[i]), float(centers[j])],
                seam=bool(seam),
                overlap=float(fraction),
                candidate_center=float(midpoint),
                shared_occupied_bins=np.flatnonzero(support[i] & support[j]).tolist(),
            )
        )
    return dict(
        status="disconnected"
        if len(groups) > 1
        else "weak_neighbor_support"
        if pairs
        else "connected",
        connected_center_groups=groups,
        neighbor_overlap=overlap.tolist(),
        required_neighbor_overlap=min_overlap,
        weak_pairs=pairs,
        samples_per_window=hist.sum(axis=1).tolist(),
        interpretation="Candidate centers are geometric midpoints for checking additional coverage; sampling and bias strength remain to be verified.",
    )


def _harmonic_energy(points, centers, k, rt, period):
    displacement = points - centers[:, None]
    if period:
        displacement -= period * np.rint(displacement / period)
    with np.errstate(over="ignore", invalid="ignore"):
        u = k[:, None] * displacement**2 / (2 * rt)
    if not np.isfinite(u).all():
        raise ValueError("nonfinite dimensionless harmonic bias")
    return u


def _mbar_state_overlap(weights, size, centers, period):
    # This symmetric form has the same eigenvalues as PyMBAR's sampled-state
    # overlap matrix W.T @ W @ diag(N). Exclude the unsampled target state.
    sampled = weights[:, :-1]
    scale = np.sqrt(size.ravel())
    overlap = scale[:, None] * (sampled.T @ sampled) * scale[None, :]
    gap = 1 - np.linalg.eigvalsh(overlap)[-2]
    neighbors = np.diag(overlap, k=1)
    if period is not None:
        neighbors = np.r_[neighbors, overlap[-1, 0]]
    if gap <= 8 * len(centers) * np.finfo(float).eps:
        if centers.ndim == 1:
            i = int(neighbors.argmin())
            pair = centers[[i, (i + 1) % len(centers)]].tolist()
            guidance = f"check the weakest neighboring centers {pair}"
        else:
            guidance = "check joint coverage and bias energies between windows"
        raise ValueError(
            f"MBAR state overlap is numerically disconnected even with shared histogram bins; "
            f"{guidance}"
        )
    if centers.ndim > 1:
        return dict(spectral_gap=float(min(1, gap)), matrix=overlap.tolist())
    return dict(spectral_gap=float(min(1, gap)), neighbor_overlap=neighbors.tolist())


def _mbar_log_weights(energies, size, centers, period=None):
    try:
        from pymbar import MBAR
        from pymbar.utils import BoundsError, ConvergenceError, ParameterError
    except ImportError as exc:
        raise ValueError("MBAR requires the existing MD sampling extra with PyMBAR") from exc

    u = np.vstack((energies, np.zeros(energies.shape[1])))
    size = size.ravel()
    counts = np.r_[size, 0].astype(int)
    try:
        model = MBAR(u, counts, maximum_iterations=5000, relative_tolerance=1e-10)
        weights = model.weights()
    except (BoundsError, ConvergenceError, ParameterError, FloatingPointError, RuntimeError) as exc:
        raise ValueError(f"MBAR solver failed: {exc}") from exc
    if not np.isfinite(weights).all() or not np.allclose(weights.sum(axis=0), 1, atol=1e-6, rtol=0):
        raise ValueError("MBAR failed normalized-state weight check")
    overlap = _mbar_state_overlap(weights, size, centers, period)
    # Compute in log space so finite log probability survives weight underflow.
    log_weights = -logsumexp((np.log(size) + model.f_k[:-1])[:, None] - u[:-1], axis=0)
    log_weights -= logsumexp(log_weights)
    return log_weights, overlap


def _check_mbar_budget(samples, states):
    if samples * (states + 1) > 2_000_000:
        raise ValueError("MBAR exceeds two million reduced-energy entries")


def _unbinned_mbar(windows, e, rt, period, centers, k, size):
    _check_mbar_budget(int(size.sum()), len(windows))
    x = np.concatenate([_samples(row, e, period) for row in windows])
    log_weights, overlap = _mbar_log_weights(
        _harmonic_energy(x, centers, k, rt, period), size, centers, period
    )
    bins = np.minimum(np.searchsorted(e, x, side="right") - 1, len(e) - 2)
    logp = np.full(len(e) - 1, -np.inf)
    np.logaddexp.at(logp, bins, log_weights)
    return logp, dict(
        method="unbinned_mbar",
        weight_ess=float(np.exp(-logsumexp(2 * log_weights))),
        state_overlap=overlap,
        correlation_treatment="Raw supplied samples; check time correlation separately",
    )


def _solve_harmonic(windows, e, rt, period, min_overlap=0.0, *, estimator="wham"):
    centers, k, hist, size, support, overlap, labels = _window_support(windows, e, period)
    components = int(labels.max()) + 1
    if components > 1:
        groups = [centers[labels == group].tolist() for group in range(components)]
        raise ValueError(
            f"disconnected histogram overlap: {components} window groups with centers {groups}"
        )
    weakest = int(np.argmin(overlap))
    if overlap[weakest] < min_overlap:
        pair = centers[[weakest, (weakest + 1) % len(centers)]]
        raise ValueError(
            f"neighbor overlap below requested threshold at centers {pair.tolist()}: "
            f"{overlap[weakest]:.6g} < {min_overlap:g}"
        )
    grid = (e[1:] + e[:-1]) / 2
    counts = hist.sum(axis=0)
    evidence = dict(
        neighbor_overlap=overlap.tolist(),
        coverage=dict(
            occupied_bins=int(np.count_nonzero(counts)),
            connected_windows=len(windows),
            windows_per_bin=support.sum(axis=0).tolist(),
        ),
        counts=counts.tolist(),
        centers=centers.tolist(),
        force_constants_kj_mol_per_cv2=k.tolist(),
    )
    if estimator == "mbar":
        logp, details = _unbinned_mbar(windows, e, rt, period, centers, k, size)
        return logp, details | evidence
    u = _harmonic_energy(grid, centers, k, rt, period)
    logcounts = np.full(len(grid), -np.inf)
    np.log(counts, out=logcounts, where=counts > 0)
    offsets = np.zeros(len(windows))
    for iteration in range(1, 5001):
        logp = logcounts - logsumexp(np.log(size) + offsets[:, None] - u, axis=0)
        logp -= logsumexp(logp)
        updated = -logsumexp(logp - u, axis=1)
        if np.max(abs(updated - offsets)) < 1e-9:
            return logp, dict(method="binned_wham", iterations=iteration, **evidence)
        offsets = updated
    raise ValueError("WHAM did not converge within 5000 iterations")


def _check_windows(rows, temperature_k, unit):
    for row in rows:
        if row.get("temperature_k", temperature_k) != temperature_k:
            raise ValueError("window temperature mismatch")
        if row.get("cv_unit", unit) != unit:
            raise ValueError("window CV unit mismatch")


def _row_block(row, index, count):
    size, remainder = divmod(len(row["samples"]), count)
    if not size or remainder:
        raise ValueError("require complete equal blocks for each series")
    selection = slice(index * size, (index + 1) * size)
    result = {
        key: value[selection] if key in ("samples", "rbias_kj_mol") else value
        for key, value in row.items()
        if not key.startswith("_histogram")
    }
    if "_histogram_blocks" in row:
        result["_histogram"] = row["_histogram_blocks"][index]
    return result


def _window_histograms(windows, edges, period, blocks, source_cache):
    cache, sources = source_cache
    remaining = 100_000
    grid_key = hashlib.sha256(json.dumps([edges.tolist(), period, blocks]).encode()).hexdigest()
    for window, source in zip(windows, sources, strict=True):
        key = json.dumps(
            [
                source["sha256"],
                source["cv"],
                source["time_unit"],
                source["time_range_ps"],
                grid_key,
            ]
        )
        estimates = cache["previous_histograms"].get(key)
        source["histograms_reused"] = int(estimates is not None)
        if estimates is None:
            values = _samples(window, edges, period)
            counts = np.histogram(values, edges)[0].tolist()
            block_counts = None
            if type(blocks) is int and 2 <= blocks <= 32 and len(values) % blocks == 0:
                block_counts = [
                    np.histogram(part, edges)[0].tolist() for part in np.split(values, blocks)
                ]
            estimates = dict(counts=counts, blocks=block_counts)
        window["_histogram"] = estimates["counts"]
        if estimates["blocks"] is not None:
            window["_histogram_blocks"] = estimates["blocks"]
        remaining -= (1 + len(estimates["blocks"] or [])) * (len(edges) - 1)
        if remaining >= 0:
            cache["histograms"][key] = estimates


def _contrast(profile_values, path):
    values = np.asarray(profile_values, float)[path]
    start, end = values[[0, -1]]
    return (
        float(end - start) if np.isfinite([start, end]).all() else None,
        float(values.max() - start) if np.isfinite(values).all() else None,
    )


def _contrast_interval(estimates, path):
    from scipy.stats import t

    result = {}
    rows = [_contrast(values, path) for values in estimates]
    for label, values in zip(("difference", "barrier"), zip(*rows, strict=True), strict=True):
        supported = [value for value in values if value is not None]
        count = len(supported)
        summary = dict(contributing_estimates=count, mean_kj_mol=None, ci95_kj_mol=None)
        if count:
            summary["mean_kj_mol"] = float(np.mean(supported))
        if count == len(rows) and count > 1:
            radius = float(np.std(supported, ddof=1) / np.sqrt(count) * t.ppf(0.975, count - 1))
            mean = summary["mean_kj_mol"]
            summary["ci95_kj_mol"] = [mean - radius, mean + radius]
        result[label] = summary
    return result


def _bootstrap_contrast(windows, edges, rt, period, overlap, blocks, path, draws, seed):
    """Resample complete contiguous blocks independently in each harmonic window."""
    rng = np.random.default_rng(seed)
    window_histograms = []
    for window in windows:
        counts = window.get("_histogram_blocks")
        if counts is None:
            values = _samples(window, edges, period)
            counts = [np.histogram(part, edges)[0] for part in np.split(values, blocks)]
        window_histograms.append(np.asarray(counts))
    values = {"difference": [], "barrier": []}
    failures = 0
    for _ in range(draws):
        trial = [
            dict(window, _histogram=counts[rng.integers(blocks, size=blocks)].sum(axis=0))
            for window, counts in zip(windows, window_histograms, strict=True)
        ]
        try:
            logp, _ = _solve_harmonic(trial, edges, rt, period, overlap)
        except ValueError:
            failures += 1
            continue
        energy = -rt * (logp - np.log(np.diff(edges)))
        for key, value in zip(values, _contrast(energy, path), strict=True):
            if value is not None:
                values[key].append(value)
    return dict(
        draws=draws,
        seed=seed,
        failed_draws=failures,
        blocks=blocks,
        method="95% percentile interval for within-window draws of complete contiguous blocks",
        **{
            key: dict(
                contributing_draws=len(samples),
                ci95_kj_mol=np.quantile(samples, [0.025, 0.975]).tolist()
                if 10 * len(samples) >= 9 * draws
                else None,
            )
            for key, samples in values.items()
        },
    )


def _replicate_grids(windows, edges):
    first_center = windows[0]["center"]
    starts = [i for i, row in enumerate(windows) if row["center"] == first_center]
    starts.append(len(windows))
    replicas = [windows[a:b] for a, b in pairwise(starts)]
    grid = [(row["center"], row["k"]) for row in replicas[0]]
    if (
        len(grid) < 2
        or not 2 <= len(replicas) <= 16
        or len(windows) > 128
        or len(edges) * len(windows) > 100000
        or any([(row["center"], row["k"]) for row in group] != grid for group in replicas)
    ):
        raise ValueError(
            "require 2-16 complete replicate grids with the same ordered centers and constants"
        )
    return starts, replicas


def _supported_ranges(mask, span, edges, reference, blocks):
    """Maximal linear bin runs. A reference alone provides no PMF contrast."""
    boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    ranges = []
    interval = None
    for start, end in boundaries.reshape(-1, 2).tolist():
        ranges.append([start, end - 1])
        if start <= reference < end and end - start > 1:
            interval = dict(
                first_bin=start,
                last_bin=end - 1,
                edges=[float(edges[start]), float(edges[end])],
                max_span_kj_mol=float(span[start:end].max()),
                blocks_per_replica=blocks,
            )
    return dict(supported_bin_ranges=ranges, reference_interval=interval)


def _replica_profiles(
    windows, edges, rt, period, reference, min_overlap, blocks, path, estimator, tolerance
):
    """Solve complete, equally weighted replica grids and also pool window counts."""
    starts, replicas = _replicate_grids(windows, edges)
    from scipy.stats import t

    prior_seeds: set[int] = set()
    for group in replicas:
        seeds = {row["openmm_seed"] for row in group if "openmm_seed" in row}
        if prior_seeds.intersection(seeds):
            raise ValueError("reused OpenMM seed across independent replica grids")
        prior_seeds.update(seeds)

    if blocks is not None and (type(blocks) is not int or not 2 <= blocks <= 32):
        raise ValueError("provide 2-32 time blocks per replica")
    if estimator == "mbar":
        # The final pooled fit has the largest energy matrix. If it cannot
        # fit, no partial replica or block result can be returned.
        _check_mbar_budget(sum(len(w["samples"]) for w in windows), len(replicas[0]))

    def solve(group):
        logp, details = _solve_harmonic(group, edges, rt, period, min_overlap, estimator=estimator)
        free_energy = -rt * (logp - np.log(np.diff(edges)))
        if not np.isfinite(free_energy[reference]):
            raise ValueError("reference bin has no observations")
        return free_energy - free_energy[reference], details["neighbor_overlap"]

    relative = []
    summaries = []
    all_blocks = np.ones(len(edges) - 1, dtype=bool)
    max_block_span = np.zeros(len(edges) - 1)
    for i, group in enumerate(replicas):
        try:
            delta, overlap = solve(group)
        except ValueError as exc:
            raise ValueError(f"{estimator.upper()} replicate {i + 1}: {exc}") from exc
        relative.append(delta)
        summary = dict(
            window_indices=list(range(starts[i], starts[i + 1])),
            samples_per_window=[len(row["samples"]) for row in group],
            neighbor_overlap=overlap,
            relative_pmf_kj_mol=[float(v) if np.isfinite(v) else None for v in delta],
        )
        if blocks is not None:
            estimates = []
            for j in range(blocks):
                try:
                    samples = [_row_block(row, j, blocks) for row in group]
                    estimates.append(solve(samples)[0])
                except ValueError as exc:
                    raise ValueError(
                        f"{estimator.upper()} replicate {i + 1} block {j + 1}: {exc}"
                    ) from exc
            matrix = np.asarray(estimates)
            contributing = np.isfinite(matrix).sum(axis=0)
            supported = contributing == blocks
            all_blocks &= supported
            mean, sem = np.full((2, len(edges) - 1), np.nan)
            mean[supported] = matrix[:, supported].mean(axis=0)
            sem[supported] = matrix[:, supported].std(axis=0, ddof=1) / np.sqrt(blocks)
            # Equal pooled histograms can conceal opposite temporal drift.
            # Do not compare only the surviving blocks of a sparsely visited bin.
            span, drift = np.full((2, len(edges) - 1), np.nan)
            span[supported] = np.ptp(matrix[:, supported], axis=0)
            drift[supported] = matrix[-1, supported] - matrix[0, supported]
            max_block_span = np.maximum(max_block_span, span)
            radius = sem * t.ppf(0.975, blocks - 1)
            summary["time_blocks"] = dict(
                count=blocks,
                contributing_blocks=contributing.tolist(),
                span_kj_mol=[float(v) if np.isfinite(v) else None for v in span],
                last_minus_first_kj_mol=[float(v) if np.isfinite(v) else None for v in drift],
                relative_sem_kj_mol=[float(v) if np.isfinite(v) else None for v in sem],
                relative_ci95_kj_mol=[
                    [float(v - w), float(v + w)] if np.isfinite(w) else None
                    for v, w in zip(mean, radius, strict=True)
                ],
            )
            if path is not None:
                summary["time_blocks"]["path_contrast"] = _contrast_interval(estimates, path)
        summaries.append(summary)
    differences = np.array(relative)
    shared = np.isfinite(differences).all(axis=0)
    mean = np.full(differences.shape[1], np.nan)
    sem = mean.copy()
    mean[shared] = differences[:, shared].mean(axis=0)
    sem[shared] = differences[:, shared].std(axis=0, ddof=1) / np.sqrt(len(replicas))
    interval = sem * t.ppf(0.975, len(replicas) - 1)
    pooled = []
    for group in zip(*replicas, strict=True):
        row = dict(group[0])
        if "_histogram" in row:
            row["_histogram"] = np.sum([item["_histogram"] for item in group], axis=0)
        if "_histogram" not in row or estimator == "mbar":
            row["samples"] = np.concatenate([item["samples"] for item in group])
        pooled.append(row)
    uncertainty = dict(
        reference_bin=reference,
        weighting="equal independent replicate grids",
        interval_method="Student t across complete replicate grids",
        replicas=summaries,
        contributing_replicas=np.isfinite(differences).sum(axis=0).tolist(),
        relative_mean_kj_mol=[float(v) if np.isfinite(v) else None for v in mean],
        relative_sem_kj_mol=[float(v) if np.isfinite(v) else None for v in sem],
        relative_ci95_kj_mol=[
            [float(v - w), float(v + w)] if np.isfinite(w) else None
            for v, w in zip(mean, interval, strict=True)
        ],
    )
    if blocks is not None:
        uncertainty["max_within_replica_block_span_kj_mol"] = [
            float(v) if np.isfinite(v) else None for v in max_block_span
        ]
    if tolerance is not None:
        any_observed = np.isfinite(differences).any(axis=0)
        missed = np.flatnonzero(any_observed & ~shared)
        intermittent = np.flatnonzero(shared & ~all_blocks)
        span = np.full(differences.shape[1], np.nan)
        span[shared] = np.ptp(differences[:, shared], axis=0)
        exceeds = np.flatnonzero(span > tolerance)
        uncertainty["consistency"] = dict(
            tolerance_kj_mol=tolerance,
            span_kj_mol=[float(value) if np.isfinite(value) else None for value in span],
            outside_tolerance_bins=exceeds.tolist(),
            missing_replica_support_bins=missed.tolist(),
            missing_block_support_bins=intermittent.tolist(),
            shared_supported_bins=np.flatnonzero(shared).tolist(),
            **_supported_ranges(
                shared & all_blocks & (span <= tolerance), span, edges, reference, blocks
            ),
            status="outside_tolerance"
            if len(exceeds)
            else "missing_replica_support"
            if len(missed)
            else "insufficient_common_bins"
            if np.count_nonzero(shared) < 2
            else "unobserved_bins"
            if not any_observed.all()
            else "missing_block_support"
            if len(intermittent)
            else "within_tolerance",
            definition="Range of replica PMFs after each is aligned to the same reference bin",
        )
    if path is not None:
        uncertainty["path_contrast"] = _contrast_interval(relative, path)
    return pooled, uncertainty


def profile(
    edges,
    temperature_k,
    windows=None,
    metadynamics=None,
    blocks=None,
    reference_bin=None,
    colvar=None,
    trajectory_windows=None,
    topology=None,
    distance_pair=None,
    time_range_ps=None,
    min_overlap=0.0,
    period=None,
    cv_unit=None,
    colvar_windows=None,
    contrast_path_bins=None,
    colvar_segment_state=None,
    contrast_bootstrap=None,
    overlap_only=False,
    estimator="wham",
    replica_pmf_tolerance_kj_mol=None,
    _histogram_cache=None,
):
    if estimator not in ("wham", "mbar") or (
        estimator == "mbar"
        and (metadynamics is not None or colvar is not None or contrast_bootstrap is not None)
    ):
        raise ValueError("MBAR is for harmonic windows; contrast_bootstrap applies to WHAM")
    if colvar_segment_state is not None and colvar_windows is None and colvar is None:
        raise ValueError("colvar_segment_state requires timestamped COLVAR input")
    if period is not None and (not np.isfinite(period) or period <= 0):
        raise ValueError("period must be finite and positive")
    if colvar_windows is not None:
        from chem_compute_md.trajectory_sources import (
            colvar_restraint_windows,
            colvar_segment_cache,
            export_colvar_segment_cache,
        )

        if any(v is not None for v in (colvar, windows, metadynamics, trajectory_windows)):
            raise ValueError("supply exactly one data source")
        _check_windows(colvar_windows, temperature_k, cv_unit)
        cache = (
            colvar_segment_cache(colvar_segment_state) if colvar_segment_state is not None else None
        )
        rows, sources = colvar_restraint_windows(
            colvar_windows, time_range_ps, cv_unit, period, cache
        )
        result = profile(
            edges,
            temperature_k,
            windows=rows,
            cv_unit=cv_unit,
            period=period,
            blocks=blocks,
            reference_bin=reference_bin,
            min_overlap=min_overlap,
            contrast_path_bins=contrast_path_bins,
            contrast_bootstrap=contrast_bootstrap,
            overlap_only=overlap_only,
            estimator=estimator,
            replica_pmf_tolerance_kj_mol=replica_pmf_tolerance_kj_mol,
            _histogram_cache=(cache, sources) if cache is not None else None,
        )
        if cache is not None:
            result["colvar_segment_state"] = export_colvar_segment_cache(cache)
        return {
            "sources": sources,
            "input_kind": "PLUMED_RESTRAINT_WINDOWS",
            **result,
        }
    if trajectory_windows is not None:
        if period is not None or cv_unit not in (None, "nm"):
            raise ValueError("distance trajectories require nonperiodic nm")
        _check_windows(trajectory_windows, temperature_k, "nm")
        from chem_compute_md.trajectory_sources import distance_windows

        if any(v is not None for v in (colvar, windows, metadynamics)):
            raise ValueError("supply exactly one data source")
        rows, sources = distance_windows(trajectory_windows, topology, distance_pair, time_range_ps)
        return dict(
            sources=sources,
            input_kind="trajectory_windows",
            distance_pair=distance_pair,
            topology=topology,
            **profile(
                edges,
                temperature_k,
                windows=rows,
                cv_unit="nm",
                blocks=blocks,
                reference_bin=reference_bin,
                min_overlap=min_overlap,
                contrast_path_bins=contrast_path_bins,
                contrast_bootstrap=contrast_bootstrap,
                overlap_only=overlap_only,
                estimator=estimator,
                replica_pmf_tolerance_kj_mol=replica_pmf_tolerance_kj_mol,
            ),
        )
    if time_range_ps is not None and colvar is None:
        raise ValueError("time selection requires a timestamped source")
    if colvar is not None:
        from chem_compute_md.trajectory_sources import (
            colvar_data,
            colvar_segment_cache,
            export_colvar_segment_cache,
        )

        if (
            contrast_bootstrap is not None
            or overlap_only
            or replica_pmf_tolerance_kj_mol is not None
        ):
            raise ValueError("overlap_only and contrast_bootstrap require harmonic WHAM windows")
        if windows is not None or metadynamics is not None:
            raise ValueError("supply exactly one data source")
        cache = (
            colvar_segment_cache(colvar_segment_state) if colvar_segment_state is not None else None
        )
        values, source = colvar_data(colvar, time_range_ps, period, cache)
        if cv_unit is not None and cv_unit != source["cv_unit"]:
            raise ValueError("COLVAR CV unit mismatch")
        return dict(
            source=source,
            input_kind="PLUMED_COLVAR",
            **({"colvar_segment_state": export_colvar_segment_cache(cache)} if cache else {}),
            **profile(
                edges,
                temperature_k,
                metadynamics=values,
                period=period,
                cv_unit=source["cv_unit"],
                blocks=blocks,
                reference_bin=reference_bin,
                contrast_path_bins=contrast_path_bins,
            ),
        )
    e = np.asarray(edges, float)
    if (
        e.ndim != 1
        or not 2 <= len(e) <= 10001
        or not np.isfinite(e).all()
        or np.any(np.diff(e) <= 0)
    ):
        raise ValueError("invalid grid")
    if period is not None and (
        not cv_unit
        or not np.isfinite(period)
        or period <= 0
        or not np.isclose(period, e[-1] - e[0], rtol=1e-10, atol=0)
    ):
        raise ValueError("period requires CV units and a grid spanning one period")
    if not 0 <= min_overlap <= 1:
        raise ValueError("min_overlap must be a fraction")
    path = contrast_path_bins
    if path is not None:
        if (
            not 2 <= len(path) <= len(e) - 1
            or len(set(path)) != len(path)
            or any(type(index) is not int or not 0 <= index < len(e) - 1 for index in path)
        ):
            raise ValueError("contrast path requires distinct in-range zero-based bins")
        steps = np.diff(path)
        if period is not None and len(e) > 3:
            seam = len(e) - 2
            steps = np.where(np.abs(steps) == seam, -np.sign(steps), steps)
        if not (np.all(steps == 1) or np.all(steps == -1)):
            raise ValueError("contrast path must follow contiguous bins in one direction")
    rt = 0.00831446261815324 * temperature_k
    if not np.isfinite(rt) or rt <= 0 or (windows is None) == (metadynamics is None):
        raise ValueError("require positive K and exactly one bias method")
    replica_uncertainty = None
    if overlap_only and (windows is None or contrast_bootstrap is not None):
        raise ValueError("overlap_only requires harmonic WHAM windows without bootstrap")
    if contrast_bootstrap is not None and (
        windows is None
        or path is None
        or type(blocks) is not int
        or not 4 <= blocks <= 32
        or len({row["center"] for row in windows}) != len(windows)
        or not 32 <= contrast_bootstrap["draws"] <= 256
        or not 0 <= contrast_bootstrap["seed"] < 2**32
        or len(windows) * (len(e) - 1) * contrast_bootstrap["draws"] > 100_000
    ):
        raise ValueError(
            "contrast_bootstrap requires one harmonic grid, a contrast path, 4-32 blocks, and a bounded draw budget"
        )
    if windows is not None:
        _check_windows(windows, temperature_k, cv_unit)
        if _histogram_cache is not None:
            if not 2 <= len(windows) <= 128 or len(e) * len(windows) > 100000:
                raise ValueError("require 2-128 windows and at most 100000 grid entries")
            _window_histograms(windows, e, period, blocks, _histogram_cache)
        replicated = len({row["center"] for row in windows}) < len(windows)
        if replica_pmf_tolerance_kj_mol is not None and (
            not replicated
            or overlap_only
            or not np.isfinite(replica_pmf_tolerance_kj_mol)
            or replica_pmf_tolerance_kj_mol < 0
        ):
            raise ValueError(
                "replica_pmf_tolerance_kj_mol requires a nonnegative tolerance and complete replica grids"
            )
        if overlap_only:
            starts, groups = (
                _replicate_grids(windows, e) if replicated else ([0, len(windows)], [windows])
            )
            return dict(
                pmf_computed=False,
                cv_unit=cv_unit,
                temperature_k=temperature_k,
                period=period,
                overlap_diagnostics=[
                    _overlap_report(group, e, period, min_overlap)
                    | dict(window_indices=list(range(start, stop)))
                    for group, (start, stop) in zip(groups, pairwise(starts), strict=True)
                ],
                scientific_qualification_passed=False,
            )
        if replicated:
            if type(reference_bin) is not int or not 0 <= reference_bin < len(e) - 1:
                raise ValueError("replicate harmonic estimation requires a common reference_bin")
            windows, replica_uncertainty = _replica_profiles(
                windows,
                e,
                rt,
                period,
                reference_bin,
                min_overlap,
                blocks,
                path,
                estimator,
                replica_pmf_tolerance_kj_mol,
            )
        logp, details = _solve_harmonic(windows, e, rt, period, min_overlap, estimator=estimator)
    else:
        if replica_pmf_tolerance_kj_mol is not None:
            raise ValueError("replica_pmf_tolerance_kj_mol requires harmonic replica grids")
        x = _samples(metadynamics, e, period)
        logw = np.asarray(metadynamics["rbias_kj_mol"], float) / rt
        if logw.shape != x.shape or not np.isfinite(logw).all():
            raise ValueError("require V(s,t)-c(t) for each sample")
        logw -= logsumexp(logw)
        bins = np.minimum(np.searchsorted(e, x, side="right") - 1, len(e) - 2)
        logp = np.full(len(e) - 1, -np.inf)
        np.logaddexp.at(logp, bins, logw)
        details = dict(
            method="metadynamics_reweighted", weight_ess=float(np.exp(-logsumexp(2 * logw)))
        )
    f = -rt * (logp - np.log(np.diff(e)))
    f -= np.min(f)
    if path is not None:
        difference, barrier = _contrast(f, path)
        details["path_contrast"] = dict(
            bins=path,
            difference_kj_mol=difference,
            barrier_kj_mol=barrier,
            empty_path_bins=[index for index in path if not np.isfinite(f[index])],
            definition="Last minus first PMF and maximum along the specified path minus the first bin",
        )
    if replica_uncertainty is not None:
        details["replica_uncertainty"] = replica_uncertainty
        details["point_estimate_weighting"] = "pooled samples at matching harmonic windows"
    elif blocks is not None or reference_bin is not None:
        if (
            type(blocks) is not int
            or not 2 <= blocks <= 32
            or type(reference_bin) is not int
            or not 0 <= reference_bin < len(f)
        ):
            raise ValueError("provide 2-32 blocks and a common zero-based reference bin")

        estimates = []
        for i in range(blocks):
            try:
                options = (
                    dict(windows=[_row_block(w, i, blocks) for w in windows])
                    if windows is not None
                    else dict(metadynamics=_row_block(metadynamics, i, blocks))
                )
                pmf = np.asarray(
                    profile(
                        edges,
                        temperature_k,
                        min_overlap=min_overlap,
                        period=period,
                        cv_unit=cv_unit,
                        estimator=estimator,
                        **options,
                    )["pmf_kj_mol"],
                    float,
                )
                if not np.isfinite(pmf[reference_bin]):
                    raise ValueError("reference bin missing from a block")
            except ValueError as exc:
                raise ValueError(f"free energy block {i + 1}: {exc}") from exc
            estimates.append(pmf - pmf[reference_bin])
        from scipy.stats import t

        sem = np.std(estimates, axis=0, ddof=1) / np.sqrt(blocks)
        width = sem * t.ppf(0.975, blocks - 1)
        delta = np.mean(estimates, axis=0)
        details.update(
            blocks=blocks,
            contributing_blocks=np.isfinite(estimates).sum(axis=0).tolist(),
            reference_bin=reference_bin,
            relative_pmf_kj_mol=[
                float(v) if np.isfinite(v) else None for v in f - f[reference_bin]
            ],
            relative_block_mean_kj_mol=[float(v) if np.isfinite(v) else None for v in delta],
            relative_sem_kj_mol=[float(v) if np.isfinite(v) else None for v in sem],
            relative_ci95_kj_mol=[
                [float(d - w), float(d + w)] if np.isfinite(w) else None
                for d, w in zip(delta, width, strict=True)
            ],
            interval_method="Student t for independent equal contiguous block differences from reference_bin",
        )
        if path is not None:
            details["path_contrast"]["time_blocks"] = _contrast_interval(estimates, path)
    if contrast_bootstrap is not None:
        details["path_contrast"]["bootstrap"] = _bootstrap_contrast(
            windows, e, rt, period, min_overlap, blocks, path, **contrast_bootstrap
        )
    return dict(
        **details,
        sample_origin="Supplied samples; model versus measured provenance and equilibration not independently verified",
        edges=e.tolist(),
        cv_unit=cv_unit,
        period=period,
        empty_bins=np.flatnonzero(~np.isfinite(logp)).tolist(),
        pmf_kj_mol=[float(y) if np.isfinite(y) else None for y in f],
        temperature_k=temperature_k,
        probability_mass=np.exp(logp).tolist(),
        normalization="Unit probability on supplied bins; PMF of probability density per CV unit, minimum shifted to zero",
        scientific_qualification_passed=False,
        limitations="PMF and confidence intervals omit correlation and Jacobian corrections. Solver convergence and connected histogram support do not establish sampling convergence.",
    )
