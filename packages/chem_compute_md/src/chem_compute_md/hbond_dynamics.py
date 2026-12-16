"""Discrete, conditional time correlations for individual D-H-A triples."""

import numpy as np

from chem_compute_md.time_statistics import residence_bounds, residence_error, residence_survival


def network_counts(contacts, frames):
    """Count edges and largest components of the observed donor-acceptor graph."""
    import networkx as nx

    values = np.zeros((frames, 2), dtype=int)
    for i in range(frames):
        graph = nx.Graph()
        graph.add_edges_from(edge for edge, mask in contacts.items() if mask[i])
        values[i] = (
            graph.number_of_edges(),
            max(map(len, nx.connected_components(graph)), default=0),
        )
    return values


def bond_present(x, box, triple, spec, vectors):
    donor, hydrogen, acceptor = triple
    dh = vectors(x[:, donor] - x[:, hydrogen], box)
    ah = vectors(x[:, acceptor] - x[:, hydrogen], box)
    scale = np.linalg.norm(dh, axis=1) * np.linalg.norm(ah, axis=1)
    if np.any(scale == 0):
        raise ValueError("zero bond length")
    cosine = (dh * ah).sum(axis=1) / scale
    distance = np.linalg.norm(vectors(x[:, donor] - x[:, acceptor], box), axis=1)
    return (cosine <= np.cos(np.deg2rad(spec["min_angle_deg"]))) & (distance <= spec["max_da_nm"])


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


def _summary(values):
    valid = [v for v in values if v is not None]
    return dict(
        contributing_replicas=len(valid),
        mean=float(np.mean(valid)) if valid else None,
        sem=float(np.std(valid, ddof=1) / np.sqrt(len(valid))) if len(valid) > 1 else None,
    )


def combine(runs):
    lag = runs[0]["hydrogen_dynamics"]["lag_ps"]
    compatible = all(
        len(lag) == len(other) and np.allclose(lag, other, rtol=1e-5, atol=1e-9)
        for r in runs[1:]
        for other in (r["hydrogen_dynamics"]["lag_ps"],)
    )
    triples = []
    for rows in zip(*(r["hydrogen_bonds"] for r in runs), strict=True):
        stats = [row["dynamics"] for row in rows]
        summary = {k: rows[0][k] for k in ("donor", "hydrogen", "acceptor")}
        for key in ("mean_complete_residence_ps", "time_occupancy"):
            summary[key] = _summary([s[key] for s in stats])
        if compatible:
            for key in ("continuous_survival", "intermittent_correlation"):
                summary[key] = [_summary(v) for v in zip(*(s[key] for s in stats), strict=True)]
        triples.append(summary)
    return dict(
        **(
            dict(lag_ps=lag)
            if compatible
            else dict(status="incompatible_lag_grids", per_replica_only=True)
        ),
        triples=triples,
        weighting="equal per contributing replica at each lag; no events joined across replicas",
    )
