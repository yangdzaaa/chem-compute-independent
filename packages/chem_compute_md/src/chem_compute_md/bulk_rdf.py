"""Bulk RDF and cumulative coordination from observed directed atom pairs."""

from __future__ import annotations

from typing import Any

import numpy as np
from chem_compute_core.runtime_support import JsonDict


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
