"""Bulk RDF and cumulative coordination from observed directed atom pairs."""

from __future__ import annotations

from collections import Counter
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


def site_summary(indices: list[int], top: Any, symbols: list[str] | None = None) -> list[JsonDict]:
    """Use the selected topology or the ordered symbols checked by a native reader."""
    sites: Counter[tuple[str | None, str, str | None]] = Counter()
    for index in indices:
        if top is None:
            if symbols is None:
                raise ValueError("missing ordered atom symbols")
            sites[(None, symbols[index], symbols[index])] += 1
        else:
            atom = top.atom(index)
            symbol = symbols[index] if symbols else atom.element.symbol if atom.element else None
            sites[(atom.residue.name, atom.name, symbol)] += 1
    return [
        dict(residue_name=residue, atom_name=name, element=element, count=count)
        for (residue, name, element), count in sites.items()
    ]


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
    options = dict(rdf_edges_nm=rdf_edges_nm)
    observe_rdf(stats, options, x, cell, sites, _vectors, _bins)
    result: JsonDict = dict(
        detail="rdf",
        rdf=summarize(stats, options, len(times), sites, None),
        frames=len(times),
        time_range_ps=[float(times[0]), float(times[-1])],
        sampled_geometry_sha256=sampled_geometry_digest("", x, cell),
        limitations="Frame-weighted full-cell atom RDF. Bounded native reader (5 million atom positions before discard or stride), not streaming. No pair independence or equilibrium qualification.",
        scientific_qualification_passed=False,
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
