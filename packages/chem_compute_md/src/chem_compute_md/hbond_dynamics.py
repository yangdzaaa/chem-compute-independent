"""Discrete, conditional time correlations for individual D-H-A triples."""

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from chem_compute_md.time_statistics import residence_bounds, residence_error, residence_survival


def network_counts(
    contacts: dict[tuple[int, ...], NDArray[np.bool_]], frames: int
) -> NDArray[np.int_]:
    """Count edges and largest components of the observed donor-acceptor graph."""
    import networkx as nx

    if not contacts:
        return np.zeros((frames, 2), dtype=int)
    edges = list(contacts)
    result = np.empty((frames, 2), dtype=int)
    chunk = max(1, 2_000_000 // len(edges))
    for start in range(0, frames, chunk):
        rows = slice(start, start + chunk)
        packed = np.packbits(np.column_stack([mask[rows] for mask in contacts.values()]), axis=1)
        unique, frames_to_pattern = np.unique(packed, axis=0, return_inverse=True)
        values = np.zeros((len(unique), 2), dtype=int)
        for i, pattern in enumerate(unique):
            occupied = np.nonzero(np.unpackbits(pattern, count=len(edges)))[0]
            if not len(occupied):
                continue
            graph = nx.Graph()
            graph.add_edges_from(edges[j] for j in occupied)
            values[i] = len(occupied), max(map(len, nx.connected_components(graph)))
        result[rows] = values[frames_to_pattern.ravel()]
    return result


def geometry(spec: dict[str, Any]) -> dict[str, Any]:
    thresholds = {key: spec[key] for key in ("max_da_nm", "max_ha_nm", "max_dh_nm") if key in spec}
    angle = spec["min_angle_deg"]
    if (
        not {"max_da_nm", "max_ha_nm"}.intersection(thresholds)
        or any(not np.isfinite(value) or value <= 0 for value in thresholds.values())
        or not 0 <= angle <= 180
    ):
        raise ValueError(
            "hydrogen bonds require a positive D-A or H-A cutoff and angle in [0, 180]"
        )
    return dict(
        **thresholds,
        min_angle_deg=angle,
        distance_unit="nm",
        angle_vertex="hydrogen",
        image_reference="hydrogen",
    )


def validate_bonds(spec: dict[str, Any]) -> None:
    geometry(spec)
    triples = spec["triples"]
    if not triples or len({tuple(row) for row in triples}) != len(triples):
        raise ValueError("require nonempty, distinct hydrogen bond triples")
    lags = spec.get("dynamics_max_lag_frames")
    if lags is not None and (not 1 <= lags <= 128 or len(triples) * lags > 16384):
        raise ValueError(
            "density hydrogen correlations support 1-128 tick lags and 16384 triple-lags"
        )


def bond_present(
    x: NDArray[np.float64],
    box: NDArray[np.float64],
    triple: Sequence[int],
    spec: dict[str, Any],
    vectors: Callable[..., Any],
    *,
    measurements: dict[str, Any] | None = None,
) -> NDArray[np.bool_]:
    donor, hydrogen, acceptor = triple
    dh = vectors(x[:, donor] - x[:, hydrogen], box)
    ah = vectors(x[:, acceptor] - x[:, hydrogen], box)
    dh_radius, ha_radius = np.linalg.norm(dh, axis=1), np.linalg.norm(ah, axis=1)
    scale = dh_radius * ha_radius
    if np.any(scale == 0):
        raise ValueError("zero bond length")
    cosine = np.clip((dh * ah).sum(axis=1) / scale, -1, 1)
    present: NDArray[np.bool_] = cosine <= np.cos(np.deg2rad(spec["min_angle_deg"]))
    if "max_da_nm" in spec or measurements is not None:
        # The angle has already selected D and A relative to H. Wrapping
        # D-A again could pass the cutoff using a *different* acceptor.
        distance = np.linalg.norm(dh - ah, axis=1)
        if measurements is not None:
            measurements.update(da_nm=distance.tolist(), angle_deg=np.degrees(np.arccos(cosine)).tolist())
        if "max_da_nm" in spec:
            present &= distance <= spec["max_da_nm"]
    if "max_ha_nm" in spec:
        present &= ha_radius <= spec["max_ha_nm"]
    if "max_dh_nm" in spec:
        present &= dh_radius <= spec["max_dh_nm"]
    return present


def observed_pairs(mask, times, tick, limit):
    """Only exact lag endpoints. All saved observations in between must survive."""
    ticks = np.rint((times - times[0]) / tick).astype(np.int64)
    absent = np.cumsum(~mask, axis=0)
    for lag in range(limit + 1):
        end = np.searchsorted(ticks, ticks + lag)
        start = np.flatnonzero(end < len(times))
        start = start[ticks[end[start]] == ticks[start] + lag]
        stop = end[start]
        yield start, stop, mask[start] & (absent[start] == absent[stop])


def dynamics(mask, times, limit, tick=None, block_frames=None):
    transitions = np.diff(mask.astype(np.int8), prepend=0, append=0)
    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1)
    complete = (starts > 0) & (ends < len(mask))
    entries, exits = starts[complete], ends[complete]
    lengths = times[exits] - times[entries]
    origins = []
    survival = []
    intermittent = []
    alive = mask
    if tick is not None:
        for start, end, survived in observed_pairs(mask, times, tick, limit):
            count = int(mask[start].sum())
            origins.append(count)
            survival.append(int(survived.sum()) / count if count else None)
            intermittent.append(int((mask[start] & mask[end]).sum()) / count if count else None)
    for lag in range(limit + 1 if tick is None else 0):
        source = mask[: len(mask) - lag]
        if lag:
            alive = alive[:-1] & mask[lag:]
        count = int(source.sum())
        origins.append(count)
        survival.append(int(alive.sum()) / count if count else None)
        intermittent.append(int((source & mask[lag:]).sum()) / count if count else None)
    return dict(
        events=len(starts),
        rebindings=max(0, len(starts) - 1),
        left_censored=bool(mask[0]),
        right_censored=bool(mask[-1]),
        complete_events=len(lengths),
        mean_complete_residence_ps=float(lengths.mean()) if len(lengths) else None,
        mean_complete_residence_bounds_ps=residence_bounds(times, entries, exits),
        residence_survival=residence_survival(times, starts, ends),
        **(
            residence_error(times, entries, lengths, block_frames, elapsed=tick is not None)
            if block_frames is not None
            else {}
        ),
        time_occupancy=float(np.average(mask[:-1], weights=np.diff(times))),
        longest_observed_span_ps=float((times[ends - 1] - times[starts]).max())
        if len(starts)
        else None,
        occupied_origins=origins,
        continuous_survival=survival,
        intermittent_correlation=intermittent,
    )


def _summary(values: Any) -> dict[str, Any]:
    valid = [v for v in values if v is not None]
    return dict(
        contributing_replicas=len(valid),
        mean=float(np.mean(valid)) if valid else None,
        sem=float(np.std(valid, ddof=1) / np.sqrt(len(valid))) if len(valid) > 1 else None,
    )


def combine(runs: list[dict[str, Any]]) -> dict[str, Any]:
    streamed = runs[0].get("detail") == "hydrogen"
    if streamed:
        records = [r["hydrogen_residence"] for r in runs]
        grids = [bonds[0].get("lag_correlations", {}).get("lag_ps") for bonds in records]
        lag = grids[0]
        compatible = all(g == lag for g in grids)
    else:
        records = [r["hydrogen_bonds"] for r in runs]
        lag = runs[0]["hydrogen_dynamics"]["lag_ps"]
        compatible = all(
            len(lag) == len(other) and np.allclose(lag, other, rtol=1e-5, atol=1e-9)
            for r in runs[1:]
            for other in (r["hydrogen_dynamics"]["lag_ps"],)
        )
    triples = []
    names = ("donor", "hydrogen", "acceptor")
    for rows in zip(*records, strict=True):
        if streamed:
            stats = list(rows)
            summary: dict[str, Any] = dict(zip(names, rows[0]["triple"], strict=True))
        else:
            stats = [row["dynamics"] for row in rows]
            summary = {k: rows[0][k] for k in names}
        for key in ("mean_complete_residence_ps", "time_occupancy"):
            summary[key] = _summary([s[key] for s in stats])
        if compatible and lag is not None:
            if streamed:
                stats = [row["lag_correlations"] for row in rows]
            for key in ("continuous_survival", "intermittent_correlation"):
                summary[key] = [_summary(v) for v in zip(*(s[key] for s in stats), strict=True)]
        triples.append(summary)
    return dict(
        **(
            (dict(lag_ps=lag) if lag is not None else {})
            if compatible
            else dict(status="incompatible_lag_grids", per_replica_only=True)
        ),
        triples=triples,
        weighting="equal per contributing replica at each lag; no events joined across replicas",
    )
