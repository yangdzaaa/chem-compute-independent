"""One-dimensional binned free energies with optional periodic collective variables."""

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


def _wham(windows, e, rt, period):
    if not 2 <= len(windows) <= 128 or len(e) * len(windows) > 100000:
        raise ValueError("require 2-128 windows and at most 100000 grid entries")
    centers = np.asarray([w["center"] for w in windows])
    k = np.asarray([w["k"] for w in windows])
    if not np.isfinite([centers, k]).all() or np.any(np.diff(centers) <= 0) or np.any(k <= 0):
        raise ValueError("order harmonic windows by center and use positive k")
    hist = np.array([np.histogram(_samples(w, e, period), e)[0] for w in windows])
    size = hist.sum(axis=1)[:, None]
    norm = hist / size
    overlap = np.minimum(norm[:-1], norm[1:]).sum(axis=1)
    if period:
        if centers[0] < e[0] or centers[-1] >= e[-1]:
            raise ValueError("periodic centers must lie in the half-open grid")
        overlap = np.append(overlap, np.minimum(norm[-1], norm[0]).sum())
    support = (hist > 0).astype(np.int32)
    components = connected_components((support @ support.T) > 0, directed=False)[0]
    if components > 1:
        raise ValueError(f"disconnected histogram overlap: {components} window groups")
    grid = (e[1:] + e[:-1]) / 2
    displacement = grid - centers[:, None]
    if period:
        displacement -= period * np.rint(displacement / period)
    with np.errstate(over="ignore", invalid="ignore"):
        u = k[:, None] * displacement**2 / (2 * rt)
    if not np.isfinite(u).all():
        raise ValueError("nonfinite dimensionless WHAM bias on the grid")
    counts = hist.sum(axis=0)
    coverage = dict(
        occupied_bins=int(np.count_nonzero(counts)),
        connected_windows=len(windows),
        windows_per_bin=support.sum(axis=0).tolist(),
    )
    logcounts = np.full(len(grid), -np.inf)
    np.log(counts, out=logcounts, where=counts > 0)
    offsets = np.zeros(len(windows))
    for iteration in range(1, 5001):
        logp = logcounts - logsumexp(np.log(size) + offsets[:, None] - u, axis=0)
        logp -= logsumexp(logp)
        updated = -logsumexp(logp - u, axis=1)
        if np.max(abs(updated - offsets)) < 1e-9:
            return logp, dict(
                method="binned_wham",
                iterations=iteration,
                neighbor_overlap=overlap.tolist(),
                coverage=coverage,
                counts=counts.tolist(),
                centers=centers.tolist(),
                force_constants_kj_mol_per_cv2=k.tolist(),
            )
        offsets = updated
    raise ValueError("WHAM did not converge within 5000 iterations")


def _check_windows(rows, temperature_k, unit):
    for row in rows:
        if row.get("temperature_k", temperature_k) != temperature_k:
            raise ValueError("window temperature mismatch")
        if row.get("cv_unit", unit) != unit:
            raise ValueError("window CV unit mismatch")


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
):
    if period is not None and (not np.isfinite(period) or period <= 0):
        raise ValueError("period must be finite and positive")
    if colvar_windows is not None:
        from chem_compute_md.trajectory_sources import colvar_restraint_windows

        if any(v is not None for v in (colvar, windows, metadynamics, trajectory_windows)):
            raise ValueError("supply exactly one data source")
        _check_windows(colvar_windows, temperature_k, cv_unit)
        rows, sources = colvar_restraint_windows(colvar_windows, time_range_ps, cv_unit, period)
        return {
            "sources": sources,
            "input_kind": "PLUMED_RESTRAINT_WINDOWS",
            **profile(
                edges,
                temperature_k,
                windows=rows,
                cv_unit=cv_unit,
                period=period,
                blocks=blocks,
                reference_bin=reference_bin,
                min_overlap=min_overlap,
            ),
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
            ),
        )
    if time_range_ps is not None and colvar is None:
        raise ValueError("time selection requires a timestamped source")
    if colvar is not None:
        from chem_compute_md.trajectory_sources import colvar_data

        if windows is not None or metadynamics is not None:
            raise ValueError("supply exactly one data source")
        values, source = colvar_data(colvar, time_range_ps, period)
        if cv_unit is not None and cv_unit != source["cv_unit"]:
            raise ValueError("COLVAR CV unit mismatch")
        return dict(
            source=source,
            input_kind="PLUMED_COLVAR",
            **profile(
                edges,
                temperature_k,
                metadynamics=values,
                period=period,
                cv_unit=source["cv_unit"],
                blocks=blocks,
                reference_bin=reference_bin,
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
    rt = 0.00831446261815324 * temperature_k
    if not np.isfinite(rt) or rt <= 0 or (windows is None) == (metadynamics is None):
        raise ValueError("require positive K and exactly one bias method")
    if windows is not None:
        _check_windows(windows, temperature_k, cv_unit)
        logp, details = _wham(windows, e, rt, period)
        if min(details["neighbor_overlap"]) < min_overlap:
            raise ValueError("neighbor overlap below requested threshold")
    else:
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
    if blocks is not None or reference_bin is not None:
        if (
            type(blocks) is not int
            or not 2 <= blocks <= 32
            or type(reference_bin) is not int
            or not 0 <= reference_bin < len(f)
        ):
            raise ValueError("provide 2-32 blocks and a common zero-based reference bin")

        def part(row, i):
            size, rem = divmod(len(row["samples"]), blocks)
            if not size or rem:
                raise ValueError("require complete equal blocks for each series")
            return {
                k: v[i * size : (i + 1) * size] if k in ("samples", "rbias_kj_mol") else v
                for k, v in row.items()
            }

        estimates = []
        for i in range(blocks):
            options = (
                dict(windows=[part(w, i) for w in windows])
                if windows is not None
                else dict(metadynamics=part(metadynamics, i))
            )
            pmf = np.asarray(
                profile(
                    edges,
                    temperature_k,
                    min_overlap=min_overlap,
                    period=period,
                    cv_unit=cv_unit,
                    **options,
                )["pmf_kj_mol"],
                float,
            )
            if not np.isfinite(pmf[reference_bin]):
                raise ValueError("reference bin missing from a block")
            estimates.append(pmf - pmf[reference_bin])
        from scipy.stats import t

        sem = np.std(estimates, axis=0, ddof=1) / np.sqrt(blocks)
        width = sem * t.ppf(0.975, blocks - 1)
        delta = np.mean(estimates, axis=0)
        details.update(
            blocks=blocks,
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
        limitations="PMF and confidence intervals omit correlation and Jacobian corrections. Numerical WHAM convergence and connected histogram support do not establish sampling convergence.",
    )
