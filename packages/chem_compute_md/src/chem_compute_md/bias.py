"""Nonperiodic one-dimensional binned free energies from equilibrated samples."""

import numpy as np
from scipy.special import logsumexp


def _samples(row, e):
    x = np.asarray(row["samples"], float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all() or x.min() < e[0] or x.max() > e[-1]:
        raise ValueError("require finite samples inside grid")
    return x


def _wham(windows, e, rt):
    if not 2 <= len(windows) <= 128 or len(e) * len(windows) > 100000:
        raise ValueError("require 2-128 windows and at most 100000 grid entries")
    centers = np.asarray([w["center"] for w in windows])
    k = np.asarray([w["k"] for w in windows])
    if not np.isfinite([centers, k]).all() or np.any(np.diff(centers) <= 0) or np.any(k <= 0):
        raise ValueError("order harmonic windows by center and use positive k")
    hist = np.array([np.histogram(_samples(w, e), e)[0] for w in windows])
    size = hist.sum(axis=1)[:, None]
    norm = hist / size
    overlap = np.minimum(norm[:-1], norm[1:]).sum(axis=1)
    if overlap.min() <= 0:
        raise ValueError("no adjacent histogram overlap")
    grid = (e[1:] + e[:-1]) / 2
    u = k[:, None] * (grid - centers[:, None]) ** 2 / (2 * rt)
    counts = hist.sum(axis=0)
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
                counts=counts.tolist(),
            )
        offsets = updated
    raise ValueError("WHAM did not converge within 5000 iterations")


def profile(
    edges,
    temperature_k,
    windows=None,
    metadynamics=None,
    blocks=None,
    reference_bin=None,
    colvar=None,
):
    if colvar is not None:
        from chem_compute_md.trajectory_sources import colvar_data

        if windows is not None or metadynamics is not None:
            raise ValueError("supply exactly one data source")
        values, source = colvar_data(colvar)
        return dict(
            source=source,
            **profile(
                edges,
                temperature_k,
                metadynamics=values,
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
    rt = 0.00831446261815324 * temperature_k
    if not np.isfinite(rt) or rt <= 0 or (windows is None) == (metadynamics is None):
        raise ValueError("require positive K and exactly one bias method")
    if windows is not None:
        logp, details = _wham(windows, e, rt)
    else:
        x = _samples(metadynamics, e)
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
            pmf = np.asarray(profile(edges, temperature_k, **options)["pmf_kj_mol"], float)
            if not np.isfinite(pmf[reference_bin]):
                raise ValueError("reference bin missing from a block")
            estimates.append(pmf - pmf[reference_bin])
        sem = np.std(estimates, axis=0, ddof=1) / np.sqrt(blocks)
        details.update(
            blocks=blocks,
            reference_bin=reference_bin,
            relative_sem_kj_mol=[float(v) if np.isfinite(v) else None for v in sem],
        )
    return dict(
        **details,
        edges=e.tolist(),
        pmf_kj_mol=[float(y) if np.isfinite(y) else None for y in f],
        scientific_qualification_passed=False,
        limitations="No autocorrelation correction, periodic wrapping, Jacobian correction or convergence assessment",
    )
