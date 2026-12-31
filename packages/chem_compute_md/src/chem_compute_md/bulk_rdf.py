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
    shell_volume = 4 * np.pi / 3 * np.diff(edges**3)

    def curves(counts: Any, exposure: float, weight: float) -> JsonDict:
        observed = np.asarray(counts)
        ideal = pairs * shell_volume * exposure
        return dict(
            ideal_pairs=ideal.tolist(),
            g_r=(observed / ideal).tolist(),
            coordination=(observed.cumsum() / (weight * nref)).tolist(),
        )

    result = dict(
        edges_nm=edges.tolist(),
        reference=ref,
        neighbors=neighbors,
        same_group=same,
        ordered_pairs_per_frame=pairs,
        pair_counts=stats["hist"],
        sum_inverse_volume_nm3=stats["inverse_volume"],
        **curves(stats["hist"], stats["inverse_volume"], frames),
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
                curves(integral[:-1], integral[-1], duration)
                if duration > 0
                else dict(reason="zero_duration")
            ),
        )
    return result
