"""Bulk RDF and cumulative coordination from observed directed atom pairs."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from chem_compute_core.runtime_support import JsonDict
from numpy.typing import NDArray


def groups(selection: JsonDict, atoms: int) -> tuple[list[int], list[int], bool]:
    ref, neighbors = selection["reference"], selection["neighbors"]
    for group in (ref, neighbors):
        if (
            not group
            or len(set(group)) != len(group)
            or any(type(i) is not int or not 0 <= i < atoms for i in group)
        ):
            raise ValueError("require valid distinct atom indices in each RDF group")
    same = set(ref) == set(neighbors)
    if same and len(ref) < 2:
        raise ValueError("same-group RDF needs at least two atoms")
    if not same and set(ref).intersection(neighbors):
        raise ValueError("RDF groups must be identical or disjoint")
    return ref, ref if same else neighbors, same


def curves(
    edges: Any, counts: Any, pairs: int, nref: int, exposure: float, weight: float
) -> JsonDict:
    observed = np.asarray(counts)
    ideal = pairs * (4 * np.pi / 3 * np.diff(np.asarray(edges) ** 3)) * exposure
    if not np.isfinite(ideal).all() or (ideal <= 0).any() or not 0 < weight < np.inf:
        raise ValueError("RDF requires positive finite shell exposures and observation weight")
    return dict(
        ideal_pairs=ideal.tolist(),
        g_r=(observed / ideal).tolist(),
        coordination=(observed.cumsum() / (weight * nref)).tolist(),
    )


def first_minimum(rdf: JsonDict, cutoff: float | None) -> JsonDict:
    """Bracket the first interior post-peak trough, never choose a residence cutoff."""
    review: JsonDict = dict(
        requested_cutoff_nm=cutoff,
        scope="Unsmoothed frame-weighted g(r). Bin edges for sensitivity checks, not a "
              "confidence interval or a recommended shell. Check binning, pair counts and "
              "independent sampling. A supplied residence cutoff is not validated by this scan.",
    )
    edges, values = rdf["edges_nm"], rdf["g_r"]
    # Ignore zero differences so both ends of a flat extremum are preserved.
    slopes = np.diff(values)
    changes = np.flatnonzero(slopes)
    rising = slopes[changes] > 0
    peaks = np.flatnonzero(rising[:-1] & ~rising[1:])
    if not len(peaks):
        return dict(review, status="no_interior_peak")
    i = int(peaks[0])
    review["peak_range_nm"] = [edges[changes[i] + 1], edges[changes[i + 1] + 1]]
    minima = np.flatnonzero(~rising[i + 1:-1] & rising[i + 2:])
    if not len(minima):
        return dict(review, status="no_post_peak_rise")
    j = i + 1 + int(minima[0])
    start, stop = int(changes[j]) + 1, int(changes[j + 1]) + 1
    count = int(sum(rdf["pair_counts"][start:stop]))
    return dict(
        review, status="binned_trough" if count else "empty_trough",
        range_nm=[edges[start], edges[stop]], pair_count=count, g_r=values[start],
        coordination_at_edges=[rdf["coordination"][k - 1] for k in (start, stop)],
    )


def observe_population(
    state: JsonDict,
    occupancy: NDArray[np.int64],
    reference: Sequence[int],
    times: NDArray[np.float64] | None,
) -> None:
    """Retain only the sparse occupancy histogram and the final left-held state."""
    rows = state.setdefault("rows", {})
    offset = state.get("frames", 0)
    numbers, first, counts = np.unique(occupancy, return_index=True, return_counts=True)
    for number, flat, count in zip(numbers, first, counts, strict=True):
        frame, site = divmod(int(flat), len(reference))
        key = str(number)
        if key not in rows:
            rows[key] = dict(
                neighbors=int(number),
                site_frames=0,
                first_frame=offset + frame,
                first_reference=reference[site],
            )
        rows[key]["site_frames"] += int(count)
    state["frames"] = offset + len(occupancy)
    if times is not None:
        if "last_time" in state:
            dt = float(times[0]) - state["last_time"]
            for key, sites in state["last"].items():
                rows[key]["site_ps"] += sites * dt
        weights = np.repeat(np.diff(times), len(reference))
        elapsed = np.bincount(
            occupancy[:-1].ravel(), weights=weights, minlength=int(numbers[-1]) + 1
        )
        for number in numbers:
            row = rows[str(number)]
            row["site_ps"] = row.get("site_ps", 0.0) + float(elapsed[number])
        state["last_time"] = float(times[-1])
        state["last"] = {
            str(n): int(k)
            for n, k in zip(*np.unique(occupancy[-1], return_counts=True), strict=True)
        }


def summarize(
    stats: JsonDict,
    options: JsonDict,
    frames: int,
    sites: tuple[list[int], list[int], bool],
    duration: float | None,
) -> JsonDict:
    ref, neighbors, same = sites
    nref = len(ref)
    pairs = nref * (len(neighbors) - int(same))
    edges = np.asarray(options["rdf_edges_nm"], dtype=float)
    result = dict(
        edges_nm=edges.tolist(),
        reference=ref,
        neighbors=neighbors,
        same_group=same,
        ordered_pairs_per_frame=pairs,
        pair_counts=stats["hist"],
        sum_inverse_volume_nm3=stats["inverse_volume"],
        **curves(edges, stats["hist"], pairs, nref, stats["inverse_volume"], frames),
        counting="Directed pairs per reference. Self excluded; within identical groups each unordered pair counts twice. No bonded exclusions.",
        normalization="Observed pairs divided by shell volume times eligible ordered pairs times summed inverse volume. Full-cell homogeneous reference.",
        coordination_definition="Mean neighbors per reference atom up to each upper edge (exclusive except last, inclusive).",
    )
    result["first_minimum"] = first_minimum(result, options["rdf_sites"].get("coordination_cutoff_nm"))
    if "coordination_population" in stats:
        cutoff = options["rdf_sites"]["coordination_cutoff_nm"]
        counts = stats["coordination_population"]["rows"]
        rows = [dict(counts[k]) for k in sorted(counts, key=int)]
        for row in rows:
            row["probability"] = row["site_frames"] / (frames * nref)
            if duration:
                row["elapsed_probability"] = row["site_ps"] / (duration * nref)
        result["coordination_population"] = dict(
            cutoff_nm=cutoff,
            inclusive=bool(cutoff == edges[-1]),
            states=rows,
            note="Atom neighbors per reference, not molecules. First examples use zero-based retained frame and topology indices; not independent observations or residence times.",
        )
    if "neighbor_exchange" in stats:
        from .stream_residence import report_rdf_exchange

        result["neighbor_exchange"] = report_rdf_exchange(stats["neighbor_exchange"])
    if duration is not None:
        integral = stats["rdf_elapsed"]["integral"]
        result["elapsed"] = dict(
            duration_ps=duration,
            pair_time_ps=integral[:-1],
            integral_inverse_volume_ps_nm3=integral[-1],
            weighting="Left-held directed pair counts and inverse volume between saved observations.",
            **(
                curves(edges, integral[:-1], pairs, nref, integral[-1], duration)
                if duration > 0
                else dict(reason="zero_duration")
            ),
        )
    return result


def bounded_frames(
    *,
    times_ps: Any,
    xyz_nm: Any,
    boxes_nm: Any,
    stride: int,
    _step_lags_ps: Any,
    rdf_sites: JsonDict,
    rdf_edges_nm: list[float],
    extract: list[int] | None = None,
) -> JsonDict:
    """Use the same shell estimator on the existing bounded, declared-grid readers."""
    from .interface import _bins, _vectors
    from .joint_blocks import sampled_geometry_digest
    from .online import observe_rdf

    x = np.asarray(xyz_nm[::stride], dtype=np.float64)
    cell = np.asarray(boxes_nm[::stride], dtype=np.float64)
    times = np.asarray(times_ps[::stride], dtype=np.float64)
    if (
        not len(times)
        or not np.isfinite(x).all()
        or not np.isfinite(cell).all()
        or np.any(np.linalg.det(cell) <= 0)
    ):
        raise ValueError("native RDF requires retained finite periodic frames")
    sites = groups(rdf_sites, x.shape[1])
    stats: JsonDict = {}
    options = dict(rdf_edges_nm=rdf_edges_nm, rdf_sites=rdf_sites)
    exchange = rdf_sites.get("neighbor_exchange")
    duration = None
    if exchange:
        if stride != 1 or len(times) < 2 or not (np.diff(times) > 0).all():
            raise ValueError("native exchange requires at least two ordered frames and stride=1")
        # Elapsed RDF involves a per-frame histogram. Keep the same bin budget
        # as the chunked XDR reader, even for small systems with many frames.
        chunk = max(1, 250_000 // max(1, len(rdf_edges_nm) - 1))
        for start in range(0, len(times), chunk):
            part = slice(start, start + chunk)
            observe_rdf(stats, options, x[part], cell[part], sites, _vectors, _bins, times[part])
        duration = float(times[-1] - times[0])
    else:
        observe_rdf(stats, options, x, cell, sites, _vectors, _bins)
    result: JsonDict = dict(
        detail="rdf",
        rdf=summarize(stats, options, len(times), sites, duration),
        frames=len(times),
        time_range_ps=[float(times[0]), float(times[-1])],
        sampled_geometry_sha256=sampled_geometry_digest("", x, cell),
        limitations="Frame-weighted full-cell atom RDF. Bounded native reader (5 million atom positions before discard or stride), not streaming. No pair independence or equilibrium qualification.",
        scientific_qualification_passed=False,
    )
    if exchange:
        result.update(
            sampling_tick_ps=float(_step_lags_ps[1]),
            observed_duration_ps=duration,
            observed_time_range_ps=result["time_range_ps"],
        )
    if extract:
        if any(not 0 <= i < len(times) for i in extract) or len(extract) * x.shape[1] > 50000:
            raise ValueError("invalid frame index or extract exceeds 50000 atom positions")
        result["snapshots"] = [
            dict(
                frame=i,
                time_ps=float(times[i]),
                xyz_nm=x[i].tolist(),
                cell_nm=cell[i].tolist(),
                atom_indices=list(range(x.shape[1])),
                nm_to_angstrom=10,
            )
            for i in extract
        ]
    return result
