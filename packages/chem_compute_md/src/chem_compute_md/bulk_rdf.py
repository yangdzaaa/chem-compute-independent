"""Bulk RDF and cumulative coordination from observed directed atom pairs."""

from __future__ import annotations

import hashlib
from collections import Counter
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


def _site(index: int, top: Any, symbols: list[str] | None) -> tuple[str | None, str, str | None]:
    if top is None:
        if symbols is None:
            raise ValueError("missing ordered atom symbols")
        return None, symbols[index], symbols[index]
    atom = top.atom(index)
    symbol = symbols[index] if symbols else atom.element.symbol if atom.element else None
    return atom.residue.name, atom.name, symbol


def resolve_groups(options: JsonDict, top: Any, symbols: list[str] | None = None) -> None:
    """Resolve exact topology labels once per replica, before pair work or resume hashing."""
    selection = options["rdf_sites"].copy()
    atoms = top.n_atoms if top is not None else len(symbols or [])
    if symbols is not None and len(symbols) != atoms:
        raise ValueError("topology_symbols must match atom count")
    for key in ("reference", "neighbors"):
        query = selection[key]
        if not isinstance(query, dict):
            continue
        if (
            not ("element" in query or "atom_name" in query)
            or set(query) - {"element", "atom_name", "residue_name", "expected_count"}
            or (top is None and ("atom_name" in query or "residue_name" in query))
        ):
            raise ValueError(
                "RDF selection requires atom_name or element; AIMD supports element only"
            )
        matches = []
        for i in range(atoms):
            residue, name, element = _site(i, top, symbols)
            if residue != query.get("residue_name", residue) or name != query.get(
                "atom_name", name
            ):
                continue
            if "element" in query and not element:
                raise ValueError("unknown topology element; select RDF atoms by name or indices")
            if element == query.get("element", element):
                matches.append(i)
        if not matches or query.get("expected_count", len(matches)) != len(matches):
            raise ValueError(
                f"RDF {key} matched {len(matches)} sites; check topology labels and expected_count"
            )
        selection[key] = matches
    options["rdf_sites"] = selection


def describe_groups(radial: JsonDict, selection: JsonDict, response: str) -> None:
    """Only abbreviate selector results in the reply, never analysis or archive data."""
    for key in ("reference", "neighbors"):
        if not isinstance(selection[key], dict):
            continue
        sites = radial[key]
        info = dict(
            selector=selection[key],
            matched_count=len(sites),
            first_indices=sites[:8],
            zero_based_indices_sha256=hashlib.sha256(np.asarray(sites, dtype="<i8")).hexdigest(),
        )
        if response == "compact" or (response == "auto" and len(sites) > 128):
            radial.pop(key)
            info["indices_omitted"] = True
            if "lammps_ids" in radial:
                ids = radial["lammps_ids"].pop(key)
                info["first_lammps_ids"] = ids[:8]
        radial.setdefault("resolved_groups", {})[key] = info


def site_summary(indices: list[int], top: Any, symbols: list[str] | None = None) -> list[JsonDict]:
    """Use the selected topology or the ordered symbols checked by a native reader."""
    sites = Counter(_site(index, top, symbols) for index in indices)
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
    options = dict(rdf_edges_nm=rdf_edges_nm, rdf_sites=rdf_sites)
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
