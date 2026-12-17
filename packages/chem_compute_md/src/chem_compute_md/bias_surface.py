"""Histogram free-energy surfaces over two collective variables."""

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.special import logsumexp
from scipy.stats import t

from chem_compute_md.bias import _harmonic_energy, _mbar_log_weights
from chem_compute_md.trajectory_sources import (
    colvar_segment_cache,
    colvar_surface,
    export_colvar_segment_cache,
)

MAX_CELLS = 4096
MAX_SAMPLES = 100_000


def _grid(spec):
    if len(spec) != 2 or len({axis["name"] for axis in spec}) != 2:
        raise ValueError("a surface needs two distinct collective-variable axes")
    edges = [np.asarray(axis["edges"], dtype=float) for axis in spec]
    periods = tuple(axis.get("period") for axis in spec)
    for axis, grid, period in zip(spec, edges, periods, strict=True):
        if (
            not axis["name"].strip()
            or axis["name"] == "time"
            or not axis["unit"].strip()
            or grid.ndim != 1
            or not 2 <= len(grid) <= 257
            or not np.isfinite(grid).all()
            or np.any(np.diff(grid) <= 0)
        ):
            raise ValueError(
                "surface axes require names, units and strictly increasing finite edges"
            )
        if period is not None and (
            not np.isfinite(period)
            or period <= 0
            or not np.isclose(period, grid[-1] - grid[0], rtol=1e-10, atol=0)
        ):
            raise ValueError("surface periodic axis must span exactly one period")
    shape = tuple(len(grid) - 1 for grid in edges)
    if np.prod(shape) > MAX_CELLS:
        raise ValueError("surface grid exceeds 4096 cells")
    return edges, periods, shape


def _samples(values, edges, periods, shape):
    points = np.array(values, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.isfinite(points).all():
        raise ValueError("surface needs finite pairs of CV values")
    indices = []
    for column, grid, period in zip(points.T, edges, periods, strict=True):
        if period is not None:
            column[:] = (column - grid[0]) % period + grid[0]
        if column.min() < grid[0] or column.max() > grid[-1]:
            raise ValueError("surface samples outside the declared CV grid")
        indices.append(np.minimum(np.searchsorted(grid, column, side="right") - 1, len(grid) - 2))
    return points, np.ravel_multi_index(indices, shape)


def _inputs(specs, axes, periods, time_range_ps, state, temperature_k, harmonic):
    cache = colvar_segment_cache(state) if state is not None else None
    rows, sources, seen = [], [], set()
    count = 0
    for spec in specs:
        if spec.get("temperature_k", temperature_k) != temperature_k:
            raise ValueError("surface window temperature mismatch")
        if ("colvar" in spec) == ("samples" in spec):
            raise ValueError("each surface source needs COLVAR or paired samples")
        if "colvar" in spec:
            if time_range_ps is None:
                raise ValueError("COLVAR surfaces require an explicit equilibrated time range")
            if "rbias_kj_mol" in spec:
                raise ValueError("read rbias only from the declared COLVAR column")
            row, source = colvar_surface(
                spec["colvar"],
                [axis["name"] for axis in axes],
                time_range_ps,
                periods,
                cache,
                reweight=not harmonic,
            )
            if seen.intersection(source["segment_sha256"]):
                raise ValueError("reused COLVAR segment across surface windows")
            seen.update(source["segment_sha256"])
            sources.append(source)
        else:
            if time_range_ps is not None or cache is not None:
                raise ValueError(
                    "surface time selection and cache require all sources to be COLVAR"
                )
            row = spec
        count += len(row["samples"])
        if count > MAX_SAMPLES:
            raise ValueError("surface exceeds 100000 samples")
        rows.append(row)
    return rows, sources, cache


def _solve(points, bins, shape, rt, periods, *, centers=None, force=None, bias=None):
    size = int(np.prod(shape))
    if centers is not None:
        counts = np.asarray([len(row) for row in points])
        if counts.sum() * (len(counts) + 1) > 2_000_000:
            raise ValueError("surface MBAR exceeds two million reduced-energy entries")
        support = np.array([np.bincount(row, minlength=size) > 0 for row in bins], dtype=np.int16)
        component_count, labels = connected_components(support @ support.T > 0, directed=False)
        if component_count > 1:
            groups = [np.flatnonzero(labels == label).tolist() for label in range(component_count)]
            raise ValueError(
                f"disconnected surface histogram overlap; window index groups {groups}"
            )
        coordinates = np.concatenate(points)
        energies = _harmonic_energy(coordinates[:, 0], centers[:, 0], force[:, 0], rt, periods[0])
        energies += _harmonic_energy(coordinates[:, 1], centers[:, 1], force[:, 1], rt, periods[1])
        weights, overlap = _mbar_log_weights(energies, counts, centers)
        details = dict(method="unbinned_mbar_surface", state_overlap=overlap)
    else:
        weights = bias / rt
        if not np.isfinite(weights).all():
            raise ValueError("nonfinite reduced rbias for surface")
        weights -= logsumexp(weights)
        details = dict(method="metadynamics_reweighted_surface")
    joined_bins = np.concatenate(bins)
    mass = np.full(size, -np.inf)
    np.logaddexp.at(mass, joined_bins, weights)
    details["weight_ess"] = float(np.exp(-logsumexp(2 * weights)))
    return mass.reshape(shape), details


def _pmf(mass, area, rt):
    density = -rt * (mass - np.log(area))
    return density - density.min()


def _nullable(values):
    return np.where(np.isfinite(values), values, None).tolist()


def _intervals(points, bins, shape, area, rt, periods, blocks, ref, estimator):
    if any(len(part) % blocks or len(part) < blocks for part in points):
        raise ValueError("surface intervals require complete equal blocks in each history")
    indices = [np.split(np.arange(len(row)), blocks) for row in points]
    values = []
    for index, parts in enumerate(zip(*indices, strict=True), 1):
        options = estimator
        if "bias" in options:
            options = estimator | dict(bias=estimator["bias"][parts[0]])
        try:
            mass, _ = _solve(
                [row[part] for row, part in zip(points, parts, strict=True)],
                [row[part] for row, part in zip(bins, parts, strict=True)],
                shape,
                rt,
                periods,
                **options,
            )
            pmf = _pmf(mass, area, rt)
            if not np.isfinite(pmf[ref]):
                raise ValueError("reference cell missing")
        except ValueError as exc:
            raise ValueError(f"free energy surface block {index}: {exc}") from exc
        values.append(pmf - pmf[ref])
    values = np.asarray(values)
    observed = np.isfinite(values)
    shared = observed.all(axis=0)
    differences = values[:, shared]
    spread = differences.std(axis=0, ddof=1) / np.sqrt(blocks) * t.ppf(0.975, blocks - 1)
    mean = differences.mean(axis=0)
    ci = np.full((*shape, 2), np.nan)
    ci[shared] = np.column_stack((mean - spread, mean + spread))
    intervals = np.empty(shape, dtype=object)
    intervals[:] = None
    for index in zip(*np.nonzero(shared), strict=True):
        intervals[index] = ci[index].tolist()
    return dict(
        blocks=blocks,
        contributing_blocks=observed.sum(axis=0).tolist(),
        relative_ci95_kj_mol=intervals.tolist(),
        method="Student t over independent equal contiguous block differences",
    )


def surface_profile(
    surface, temperature_k, *, blocks=None, time_range_ps=None, colvar_segment_state=None
):
    axes = surface["axes"]
    edges, periods, shape = _grid(axes)
    rt = 0.00831446261815324 * temperature_k
    if not np.isfinite(rt) or rt <= 0:
        raise ValueError("surface requires positive finite temperature in K")
    harmonic = "windows" in surface
    if harmonic == ("reweight" in surface):
        raise ValueError("provide exactly one of surface windows and reweight")
    specs = surface["windows"] if harmonic else [surface["reweight"]]
    if harmonic and not 2 <= len(specs) <= 32:
        raise ValueError("surface MBAR requires 2-32 windows")
    rows, sources, cache = _inputs(
        specs, axes, periods, time_range_ps, colvar_segment_state, temperature_k, harmonic
    )
    points, bins = zip(
        *[_samples(row["samples"], edges, periods, shape) for row in rows], strict=True
    )
    if harmonic:
        centers = np.asarray([row["center"] for row in specs], dtype=float)
        force = np.asarray([row["k"] for row in specs], dtype=float)
        if (
            centers.shape != (len(specs), 2)
            or force.shape != centers.shape
            or not np.isfinite([centers, force]).all()
            or np.any(force <= 0)
            or len(np.unique(centers, axis=0)) != len(specs)
        ):
            raise ValueError(
                "surface harmonic windows need distinct finite centers and two positive k values"
            )
        for column, grid, period in zip(centers.T, edges, periods, strict=True):
            if period is not None and (np.min(column) < grid[0] or np.max(column) >= grid[-1]):
                raise ValueError("surface periodic centers must lie in the half-open grid")
        estimator = dict(centers=centers, force=force)
    else:
        if "rbias_kj_mol" not in rows[0]:
            raise ValueError("surface reweighting requires rbias = V-c(t) for each pair")
        bias = np.asarray(rows[0]["rbias_kj_mol"], dtype=float)
        if bias.shape != (len(points[0]),) or not np.isfinite(bias).all():
            raise ValueError("surface reweighting requires one finite rbias for each pair")
        estimator = dict(bias=bias)
    area = np.outer(np.diff(edges[0]), np.diff(edges[1]))
    if not np.isfinite(area).all() or np.any(area <= 0):
        raise ValueError("surface cell areas must be positive and representable")
    mass, details = _solve(points, bins, shape, rt, periods, **estimator)
    pmf = _pmf(mass, area, rt)
    ref = surface.get("reference_cell")
    if blocks is not None or ref is not None:
        if (
            type(blocks) is not int
            or not 2 <= blocks <= 32
            or ref is None
            or len(ref) != 2
            or any(
                type(i) is not int or not 0 <= i < span for i, span in zip(ref, shape, strict=True)
            )
            or not np.isfinite(pmf[tuple(ref)])
        ):
            raise ValueError(
                "provide 2-32 blocks and an occupied zero-based surface reference cell"
            )
        details["block_uncertainty"] = _intervals(
            points, bins, shape, area, rt, periods, blocks, tuple(ref), estimator
        )
        details["relative_pmf_kj_mol"] = _nullable(pmf - pmf[tuple(ref)])
        details["reference_cell"] = ref
    return dict(
        **details,
        axes=axes,
        temperature_k=temperature_k,
        probability_mass=np.exp(mass).tolist(),
        pmf_kj_mol=_nullable(pmf),
        sources=sources,
        normalization="Unit mass on the declared grid, divided by each cell's two-CV area for the PMF",
        limitations="Exploratory surface. Weight ESS excludes time correlation and block intervals assume independence. No Jacobian correction.",
        scientific_qualification_passed=False,
        **({"colvar_segment_state": export_colvar_segment_cache(cache)} if cache else {}),
    )
