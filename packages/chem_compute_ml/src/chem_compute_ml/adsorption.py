"""Adsorption evidence v1. ASE indices, Å, eV. All chemical cutoffs are caller policy."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from itertools import combinations
from typing import TypedDict, cast

import ase
import numpy as np
from ase.data import covalent_radii
from ase.geometry import find_mic, get_distances
from ase.neighborlist import neighbor_list
from numpy.typing import NDArray
from scipy.linalg import orth
from scipy.sparse.csgraph import breadth_first_order, connected_components, minimum_spanning_tree

from chem_compute_ml.local_worker import _checkpoint_key, optimizer_constraints, ordered_geometry

_pairwise = cast(Callable[..., tuple[NDArray[np.float64], NDArray[np.float64]]], get_distances)


def _unit(v):
    v = np.asarray(v, float)
    if v.shape != (3,) or not np.isfinite(v).all() or not np.linalg.norm(v):
        raise ValueError("nonzero_direction_required")
    return v / np.linalg.norm(v)


def _group(ids: list[int], n: int) -> list[int]:
    if (
        not ids
        or any(type(i) is not int or not 0 <= i < n for i in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("expected_unique_zero_based_indices")
    return list(ids)


def groups(a, p):
    ads = _group(p["adsorbate_indices"], len(a))
    slab = sorted(set(range(len(a))) - set(ads))
    if not slab:
        raise ValueError("slab_required")
    layers = p.get("layers", [])
    if layers and (sorted(i for layer in layers for i in _group(layer, len(a))) != slab):
        raise ValueError("layers_must_partition_slab")
    top = _group(p.get("surface_indices", layers[-1] if layers else slab), len(a))
    if not set(top) <= set(slab):
        raise ValueError("surface_indices_outside_slab")
    return ads, slab, top, _unit(p.get("normal", np.cross(*a.cell[:2])))


def unwrap(a: ase.Atoms, ads: list[int]) -> NDArray[np.float64]:
    """Connect nearest images along a spanning tree rather than wrapping to the COM."""
    xyz = a.positions[ads].copy()
    if len(ads) > 1:
        # Same minimum-image routine as Atoms.get_all_distances, without
        # copying constraints or calculating pair norms a second time.
        vectors, distances = _pairwise(xyz, cell=a.cell, pbc=a.pbc)
        if not np.all(distances[np.triu_indices(len(ads), 1)]):
            raise ValueError("coincident_adsorbate_atoms")
        tree = minimum_spanning_tree(distances)
        order, parents = breadth_first_order(tree, 0, directed=False)
        for i in order[1:]:
            xyz[i] = xyz[parents[i]] + vectors[parents[i], i]
    return np.asarray(xyz, dtype=float)


def _image(a, ads, xyz):
    pbc = np.asarray(a.pbc) & [True, True, False]
    if not pbc.any():
        return None
    b = a[ads]
    b.set_constraint()
    b.positions[:] = xyz
    b.pbc = pbc
    # An image of the same atom supplies an upper bound, including for skew slabs.
    bound = min(np.linalg.norm(b.cell[pbc], axis=1))
    d, s = neighbor_list("dS", b, bound)
    return float(np.min(d[s.any(axis=1)], initial=bound))


def fragment_clearance(a, ads, fragments):
    """Keep whole-molecule self images separate from contacts between different fragments."""
    groups = [_group(g, len(a)) for g in fragments]
    if sorted(i for g in groups for i in g) != sorted(ads):
        raise ValueError("fragments_must_partition_adsorbate_indices")
    images = [_image(a, ids, unwrap(a, ids)) for ids in groups]
    pairs = []
    for i, j in combinations(range(len(groups)), 2):
        left, right = groups[i], groups[j]
        delta = a.positions[left, None] - a.positions[right]
        _, distances = find_mic(delta.reshape(-1, 3), a.cell, pbc=np.asarray(a.pbc) & [True, True, False])
        row, col = divmod(int(np.argmin(distances)), len(right))
        pairs.append(
            {"fragments": [i, j], "atoms": [left[row], right[col]], "mic_A": float(distances.min())}
        )
    return {
        "self_image_A": images,
        "between": pairs,
        "between_min_A": min((p["mic_A"] for p in pairs), default=None),
    }


def describe(a, p):
    ads, slab, top, n = groups(a, p)
    xyz = unwrap(a, ads)
    com = np.average(xyz, axis=0, weights=a.get_masses()[ads])
    surface = a.positions[top]
    lateral = np.asarray(a.pbc) & [True, True, False]
    if "surface_indices" in p and np.any(np.abs(a.cell[lateral] @ n) > 1e-10):
        # On a tilted facet, wrapping the guest but not its site shifts their
        # projected heights by a lattice vector. Use the local images of the
        # declared site; keep the slab's vacuum-direction image unchanged.
        surface = com + find_mic(surface - com, a.cell, lateral)[0]
    height = float(max(surface @ n))
    radii = covalent_radii[a.numbers]
    symbols = a.get_chemical_symbols()
    distances = a.get_all_distances(mic=True)
    ranges = p.get("ranges", {})
    contacts, bonds, substrate = [], [], []
    nearest = []

    def edge(i, j):
        d = float(distances[i, j])
        ratio = d / float(radii[i] + radii[j])
        pair = "-".join(sorted([symbols[i], symbols[j]]))
        bounds = p.get("pair_ranges", {}).get(f"{min(i, j)}-{max(i, j)}", ranges.get(pair))
        if bounds is not None:
            low, high = bounds
            if not 0 <= low < high:
                raise ValueError("invalid_normalized_pair_range")
        return {
            "atoms": [i, j],
            "distance_A": d,
            "ratio": ratio,
            "pair": pair,
            "state": "unknown"
            if bounds is None
            else "short"
            if ratio < low
            else "far"
            if ratio > high
            else "contact",
        }

    short = []
    unknown = set()
    missing = set()
    for pairs, destination in [
        (((i, j) for i in ads for j in slab), contacts),
        (combinations(sorted(ads), 2), bonds),
        (combinations(slab, 2), substrate),
    ]:
        for i, j in pairs:
            e = edge(i, j)
            if e["state"] == "contact":
                destination.append([i, j])
            elif e["state"] == "short":
                short.append(e)
            elif e["state"] == "unknown":
                unknown.add(e["pair"])
                missing.add(
                    "contacts"
                    if destination is contacts
                    else "bonds"
                    if destination is bonds
                    else "substrate"
                )
    for i in ads:
        nearest.append(edge(i, min(slab, key=lambda j: distances[i, j])))
    required = p.get("required_contacts", [])
    if any(i not in ads or j not in slab for i, j in required):
        raise ValueError("contacts_require_adsorbate_then_slab")
    lost = [pair for pair in required if edge(*pair)["state"] in ("short", "far")]
    anchors = sorted({i for i, j in contacts})
    offset = None
    if "site_A" in p:
        origin = np.mean(xyz[[ads.index(i) for i in anchors]], axis=0) if anchors else com
        delta = find_mic(origin - np.asarray(p["site_A"]), a.cell,
                         pbc=np.asarray(a.pbc) & [True, True, False])[0]
        offset = float(np.linalg.norm(delta - (delta @ n) * n))
    axis = p.get("axis")
    direction = _unit(xyz[ads.index(axis[1])] - xyz[ads.index(axis[0])]) if axis else None
    layers = []
    for ids in p.get("layers", []):
        heights = a.positions[ids] @ n
        mean = float(np.mean(heights))
        layers.append(
            {
                "indices": ids,
                "mean_A": mean,
                "corrugation_A": float(np.ptp(heights)),
                "spacing_A": mean - layers[-1]["mean_A"] if layers else None,
            }
        )
    internal = []
    for item in p.get("reference_coordinates", []):
        ids = _group(item["atoms"], len(a))
        value = float(
            {2: a.get_distance, 3: a.get_angle, 4: a.get_dihedral}[len(ids)](*ids, mic=True)
        )
        diff = value - item["value"]
        internal.append(
            {
                "atoms": ids,
                "value": value,
                "delta": (diff + 180) % 360 - 180 if len(ids) == 4 else diff,
                "unit": "A" if len(ids) == 2 else "deg",
            }
        )
    graph = np.zeros((len(ads), len(ads)))
    for i, j in bonds:
        graph[ads.index(i), ads.index(j)] = 1
    component_indices = None
    if "bonds" not in missing:
        size, labels = connected_components(graph, directed=False)
        component_indices = [[] for _ in range(size)]
        for index, label in zip(ads, labels, strict=True):
            component_indices[label].append(index)
    area = float(np.linalg.norm(np.cross(*a.cell[:2])))
    fragments = p.get("fragments", [ads])
    clearance = fragment_clearance(a, ads, fragments)
    count = p.get("molecule_count", len(fragments))
    if type(count) is not int or count < 1 or ("fragments" in p and count != len(fragments)):
        raise ValueError("inconsistent_molecule_count")
    return {
        "policy": p,
        "radius_source": f"ASE {ase.__version__} covalent_radii (Cordero et al.)",
        "normal": n.tolist(),
        "com_height_A": float(com @ n - height),
        "anchor_heights_A": {str(i): float(xyz[ads.index(i)] @ n - height) for i in anchors},
        "nearest": nearest,
        "min_distance_A": min(x["distance_A"] for x in nearest),
        "image_min_A": min((x for x in clearance["self_image_A"] if x is not None), default=None),
        "fragment_clearance": clearance,
        "fragment_contacts": [
            dict(
                indices=ids,
                coordination=sum(i in ids for i, _ in contacts) if "contacts" not in missing else None,
            )
            for ids in fragments
        ],
        "area_A2": area,
        "coverage_per_A2": count / area,
        "contacts": contacts,
        "contact_metrics": [edge(*pair) for pair in contacts],
        "anchors": anchors,
        "coordination": len(contacts) if "contacts" not in missing else None,
        "denticity": len(anchors) if "contacts" not in missing else None,
        "incomplete": sorted(missing),
        "lost_contacts": lost,
        "unexpected_contacts": [pair for pair in contacts if required and pair not in required],
        "unknown_pairs": sorted(unknown),
        "short": short,
        "bonds": bonds,
        "substrate_edges": substrate,
        "components": len(component_indices) if component_indices is not None else None,
        "component_indices": component_indices,
        "site_offset_A": offset,
        "axis": direction.tolist() if axis is not None else None,
        "tilt_deg": float(np.degrees(np.arccos(np.clip(direction @ n, -1, 1)))) if axis else None,
        "constraints": [c.todict()["name"] for c in a.constraints],
        # ASE sums the removed degrees of freedom of each constraint. Merge
        # redundant axis locks first, as in the active-force projection.
        "free_dof": int(3 * len(a) - sum(c.get_removed_dof(a) for c in optimizer_constraints(a))),
        "layers": layers,
        "internal_coordinates": internal,
    }


def compare_reference(reference, target, p, request):
    """Map every reference atom explicitly before deriving contacts and stable-slab displacement."""
    _, slab, _, _ = groups(target, p)
    mapping = _group(request["target_indices"], len(target))
    clean = bool(request.get("clean_slab"))
    expected = slab if clean else list(range(len(target)))
    if sorted(mapping) != expected or len(mapping) != len(reference):
        raise ValueError("reference_atom_mapping_incomplete")
    if not np.allclose(reference.cell, target.cell) or not np.array_equal(
        reference.pbc, target.pbc
    ):
        raise ValueError("reference_cell_or_boundary_mismatch")
    if not np.array_equal(reference.numbers, target.numbers[mapping]):
        raise ValueError("reference_elements_mismatch")
    mapped = target.copy()
    mapped.positions[mapping] = reference.positions
    if not clean:
        contacts = describe(mapped, p)["contacts"]
        p = {
            **p,
            "required_contacts": contacts
            + [pair for pair in p.get("required_contacts", []) if pair not in contacts],
        }
    review = trajectory(mapped, target, p, [])
    if clean:
        # The clean reference contained no fragment. Never report inferred adsorbate changes.
        return {
            "reference_kind": "clean_slab",
            "target_indices": mapping,
            "initial": {
                "substrate_edges": review["initial"]["substrate_edges"],
                "layers": review["initial"]["layers"],
            },
            "final": review["final"],
            "events": [{"changes": ["possible_reconstruction"]}]
            if review["initial"]["substrate_edges"] != review["final"]["substrate_edges"]
            else [],
            "substrate_drift_A": review["substrate_drift_A"],
            "substrate_rmsd_A": review["substrate_rmsd_A"],
            "layer_rmsd_A": review["layer_rmsd_A"],
            "retain_original_label": None,
        }
    return {**review, "reference_kind": "full", "target_indices": mapping}


def equivalence(frames, p):
    """Surface-preserving space-group operations of each representative's slab."""
    import spglib
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching

    tolerance = p["symprec_A"]
    for flag in ("preserve_adsorbate_order", "proper_rotations_only"):
        if flag in p and type(p[flag]) is not bool:
            raise ValueError(f"boolean_{flag}_required")
    if not 0 < tolerance < np.inf:
        raise ValueError("positive_symprec_A_required")
    # Both structures are matched using the representative's periodic images.
    # Use the same absolute cell check as trajectory, tightened for finer policies:
    # relative tolerances can admit a lattice shift larger than the match radius.
    cell_atol = min(1e-8, tolerance, p.get("slab_symprec_A", tolerance))
    groups_of_frames = []
    pending = set(range(len(frames)))
    while pending:
        i = min(pending)
        pending.remove(i)
        members = [i]
        groups_of_frames.append(members)
        a = frames[i]
        ads, slab, _, n = groups(a, p)
        fractional = a.get_scaled_positions(wrap=False)
        types = a.numbers.copy()
        types[ads] += len(covalent_radii)
        if p.get("preserve_adsorbate_order"):
            types[ads] = np.arange(len(ads)) + types.max() + 1
        sym = spglib.get_symmetry(
            (a.cell.array, fractional[slab], types[slab]),
            symprec=p.get("slab_symprec_A", tolerance),
        )
        if not sym:
            return {"status": "not_evaluated", "reason": "slab_symmetry_unknown"}
        # A single unmatched row rules out a bijection. Use the least frequent
        # adsorbate label and reciprocal-vector bounds, not rounded Cartesian
        # differences (which are unsafe for skewed periodic cells).
        counts = Counter(types[ads])
        anchor = min(ads, key=lambda k: counts[types[k]])
        same_label = np.flatnonzero(types == types[anchor])
        inverse = np.linalg.inv(a.cell.array)
        bound = tolerance * np.linalg.norm(inverse, axis=0)
        targets = {
            j: frames[j].positions[same_label] @ inverse
            for j in pending
            if np.array_equal(a.numbers, frames[j].numbers)
            and np.array_equal(a.pbc, frames[j].pbc)
            and np.allclose(a.cell, frames[j].cell, rtol=0, atol=cell_atol)
        }
        for rotation, shift in zip(sym["rotations"], sym["translations"], strict=True):
            if not targets:
                break
            if p.get("proper_rotations_only") and np.linalg.det(rotation) < 0:
                continue
            transform = np.linalg.solve(a.cell.array, rotation.T @ a.cell.array)
            if not np.allclose(n @ transform, n):
                continue
            positions = (fractional @ rotation.T + shift) @ a.cell.array
            origin = positions[anchor] @ inverse
            for j in sorted(targets):
                b = frames[j]
                delta = targets[j] - origin
                delta[:, a.pbc] -= np.rint(delta[:, a.pbc])
                slack = 1e-12 * (1 + np.abs(origin) + np.abs(targets[j]))
                if not np.any(np.all(np.abs(delta) <= bound + slack, axis=1)):
                    continue
                _, d = _pairwise(positions, b.positions, a.cell, a.pbc)
                limits = np.full(len(a), tolerance, dtype=float)
                limits[slab] = p.get("slab_symprec_A", tolerance)
                edges = csr_matrix((d <= limits[:, None]) & (types[:, None] == types))
                if (maximum_bipartite_matching(edges) >= 0).all():
                    pending.remove(j)
                    del targets[j]
                    members.append(j)
        # Match order depends on the order of space-group operations.
        members.sort()
    return {
        "status": "ok",
        "scope": "geometry only; no filtering",
        "symprec_A": tolerance,
        "groups": groups_of_frames,
        "duplicate_fraction": 1 - len(groups_of_frames) / len(frames),
    }


def _fit_transitions(rigid: list[list[str | int]], fitted: list[list[str | int]]) -> dict[str, object]:
    """Count pairs from distinct rigid groups without expanding a quadratic pair list."""
    labels = {key: i for i, group in enumerate(rigid) for key in group}
    size = len(labels)
    distinct_pairs = (size**2 - sum(len(g) ** 2 for g in rigid)) // 2
    merged = []
    converged_pairs = 0
    for group in fitted:
        counts = Counter(labels[key] for key in group)
        if len(counts) > 1:
            merged.append(group)
            converged_pairs += (len(group) ** 2 - sum(n**2 for n in counts.values())) // 2
    return {
        "sample_count": size,
        "rigid_duplicate_fraction": (size - len(rigid)) / size,
        "fitted_duplicate_fraction": (size - len(fitted)) / size,
        "merged_fitted_groups": merged,
        "distinct_rigid_pairs": distinct_pairs,
        "merged_pairs": converged_pairs,
        "merged_pair_fraction": converged_pairs / distinct_pairs if distinct_pairs else None,
    }


def fit_recheck(template, p, samples):
    """Audit rigid and fitted coordinates against exactly the same surface and atom order."""
    ads, _, _, _ = groups(template, p)
    ids = [row.get("candidate_id") for row in samples]
    if not ids or any(
        not ((type(key) is int and key >= 0) or (isinstance(key, str) and key and key.strip() == key))
        for key in ids
    ) or len(ids) != len(set(map(str, ids))):
        raise ValueError("fit_recheck_requires_unique_candidates")
    for sample in samples:
        if "adsorbate_indices" in sample and _group(sample["adsorbate_indices"], len(template)) != ads:
            raise ValueError("fit_adsorbate_order_mismatch")
    stages = {}
    for key in ("rigid_A", "fitted_A"):
        frames = []
        for row in samples:
            positions = np.asarray(row[key], dtype=float)
            if positions.shape != (len(ads), 3) or not np.isfinite(positions).all():
                raise ValueError("fit_coordinates_must_match_ordered_adsorbate_indices")
            frame = template.copy()
            frame.positions[ads] = positions
            if len(ads) > 1:
                _, distances = _pairwise(positions, cell=frame.cell, pbc=frame.pbc)
                if np.any(distances[np.triu_indices(len(ads), 1)] <= 1e-12):
                    raise ValueError("coincident_adsorbate_atoms")
            frames.append(frame)
        result = equivalence(frames, p)
        if result["status"] != "ok":
            return result
        stages[key] = [[ids[i] for i in g] for g in result["groups"]]
    membership = {key: i for i, g in enumerate(stages["fitted_A"]) for key in g}
    splits = [g for g in stages["rigid_A"] if len({membership[k] for k in g}) > 1]
    return {
        "status": "ok",
        "rigid_groups": stages["rigid_A"],
        "fitted_groups": stages["fitted_A"],
        "retain_split_groups": splits,
        "post_fit_duplicates": len(ids) - len(stages["fitted_A"]),
        **_fit_transitions(stages["rigid_A"], stages["fitted_A"]),
        "preserve_adsorbate_order": p.get("preserve_adsorbate_order", False),
        "proper_rotations_only": p.get("proper_rotations_only", False),
        "symprec_A": p["symprec_A"],
        "slab_symprec_A": p.get("slab_symprec_A", p["symprec_A"]),
        "scope": "geometry on a shared substrate, no energy or basin inference",
    }


def _stats(f, ids):
    norms = np.linalg.norm(f[ids], axis=1)
    return {
        "max": float(norms.max()),
        "atom": ids[int(norms.argmax())],
        "mean": float(norms.mean()),
        "rms": float(np.sqrt(np.mean(norms**2))),
        "std": float(norms.std()),
    }


class RigidForces(TypedDict):
    net: list[float]
    normal: float
    parallel: list[float]
    torque_eV: list[float]
    internal: list[list[float]]
    translation: list[list[float]]
    rotation: list[list[float]]
    internal_max: float
    residual_force: float
    residual_torque: float
    reconstruction_max: float


def rigid_splitter(
    a: ase.Atoms, ids: list[int], n: NDArray[np.float64],
) -> Callable[[NDArray[np.float64]], RigidForces]:
    """Reuse one unwrapped mass frame for each available set of Cartesian vectors."""
    m = a.get_masses()[ids, None]
    if not np.isfinite(m).all() or np.any(m <= 0):
        raise ValueError("positive_finite_adsorbate_masses_required")
    xyz = unwrap(a, ids)
    # Subtract a local origin before taking the weighted mean. Otherwise
    # translating the molecule by many cells can induce an artificial torque.
    xyz -= xyz[0].copy()
    rho = xyz - np.sum(m * xyz, axis=0) / m.sum()
    # The Gram matrix of these mass-weighted rotation modes is the inertia
    # tensor. Project directly using SVD: forming that tensor squares the
    # condition number for nearly linear adsorbates. Linear molecules have
    # just two rotation modes; single atoms have none.
    root_mass = np.sqrt(m)
    modes = root_mass * np.cross(np.eye(3)[:, None, :], rho)
    # Inertia eigenvalues are squared singular values. Preserve the relative
    # cutoff of np.linalg.pinv(inertia) rather than resolving weaker modes.
    basis = orth(modes.reshape(3, -1).T, rcond=np.sqrt(1e-15))

    def split(forces: NDArray[np.float64]) -> RigidForces:
        vectors = forces[ids]
        net = vectors.sum(axis=0)
        torque = np.cross(rho, vectors).sum(axis=0)
        translation = m * net / m.sum()
        centered = ((vectors - translation) / root_mass).ravel()
        rotation = root_mass * (basis @ (basis.T @ centered)).reshape(-1, 3)
        # Remove roundoff in the net force of a weakly resolved rotation.
        rotation -= m * rotation.sum(axis=0) / m.sum()
        internal = vectors - translation - rotation
        tangent = net - (net @ n) * n
        return {
            "net": net.tolist(),
            "normal": float(net @ n),
            "parallel": tangent.tolist(),
            "torque_eV": torque.tolist(),
            "internal": internal.tolist(),
            "translation": translation.tolist(),
            "rotation": rotation.tolist(),
            "internal_max": float(np.linalg.norm(internal, axis=1).max()),
            "residual_force": float(np.linalg.norm(internal.sum(axis=0))),
            "residual_torque": float(np.linalg.norm(np.cross(rho, internal).sum(axis=0))),
            "reconstruction_max": float(abs(internal + rotation + translation - vectors).max()),
        }

    return split


def rigid_fragments(
    a: ase.Atoms, ads: list[int], n: NDArray[np.float64], fragments: list[list[int]],
    raw: NDArray[np.float64], active: NDArray[np.float64],
) -> list[dict[str, object]]:
    if (
        any(not ids or any(type(i) is not int for i in ids) for ids in fragments)
        or sorted(i for ids in fragments for i in ids) != sorted(ads)
    ):
        raise ValueError("fragments_must_partition_adsorbate_indices")
    parts: list[dict[str, object]] = []
    for ids in fragments:
        fragment = rigid_splitter(a, list(ids), n)
        parts.append(dict(indices=list(ids), raw=fragment(raw), active=fragment(active)))
    return parts


def force_metrics(a, p, forces, *, active_forces=None):
    ads, slab, top, n = groups(a, p)
    raw = np.asarray(forces, float)
    if raw.shape != (len(a), 3) or not np.isfinite(raw).all():
        raise ValueError("invalid_atomic_forces")
    if active_forces is None:
        active = raw.copy()
        for constraint in optimizer_constraints(a):
            constraint.adjust_forces(a, active)
    else:
        active = np.asarray(active_forces, float)
        if active.shape != raw.shape or not np.isfinite(active).all():
            raise ValueError("invalid_active_atomic_forces")

    split = rigid_splitter(a, ads, n)

    def summarize(f):
        return dict(
            **split(f),
            forces=f.tolist(),
            all=_stats(f, list(range(len(a)))),
            adsorbate=_stats(f, ads),
            slab=_stats(f, slab),
            surface=_stats(f, top),
            layers=[_stats(f, ids) for ids in p.get("layers", [])],
        )

    r = summarize(raw)
    actions = []
    for k, value, action in [
        ("normal", r["normal"], "increase_height" if r["normal"] > 0 else "scan_before_lowering"),
        ("parallel", float(np.linalg.norm(r["parallel"])), "search_neighbor_sites"),
        ("torque_eV", float(np.linalg.norm(r["torque_eV"])), "resample_orientation"),
        ("internal", r["internal_max"], "review_conformer_and_bonds"),
        ("slab", r["slab"]["max"], "check_clean_slab_layers_and_constraints"),
    ]:
        limit = p.get("limits", {}).get(k)
        if limit is not None and abs(value) > limit:
            actions.append(
                {
                    "quantity": k,
                    "observed": value,
                    "caller_limit": limit,
                    "action": action,
                    "needs_dft": True,
                }
            )
    result = {
        "force_unit": "eV/A",
        "normal": n.tolist(),
        "raw": r,
        "active": summarize(active),
        "advice": actions,
    }
    if "fragments" in p:
        result["fragments"] = rigid_fragments(a, ads, n, p["fragments"], raw, active)
    return result


def endpoint_geometry_digest(initial, final):
    """Bind the reported path to the ordered start/end pair, not a frame number."""
    return _checkpoint_key([ordered_geometry(initial), ordered_geometry(final)])


def trajectory(initial, final, p, snapshots):
    if (
        initial.get_chemical_symbols() != final.get_chemical_symbols()
        or not np.allclose(initial.cell, final.cell, rtol=0, atol=1e-8)
        or not np.array_equal(initial.pbc, final.pbc)
    ):
        raise ValueError("trajectory_requires_same_atom_mapping_cell_and_periodicity")
    ads, slab, _, n = groups(initial, p)
    ref = describe(initial, p)
    previous = ref
    prev = initial.positions
    events = []
    step_max = []
    path = 0.0
    stable = _group(p.get("stable_indices", slab), len(initial))
    if not set(stable) <= set(slab):
        raise ValueError("stable_indices_must_be_in_slab")
    drift = np.zeros(3)
    aligned = np.zeros_like(prev)
    fmax = []
    changed = False
    separated = False
    identity_incomplete = "bonds" in ref["incomplete"]
    contact_history_complete = "contacts" not in ref["incomplete"]
    samples = list(snapshots)
    if not samples or not np.array_equal(samples[-1]["positions"], final.positions):
        samples.append({"positions": final.positions})
    for step, sample in enumerate(samples):
        a = initial.copy()
        a.positions[:] = sample["positions"]
        vectors, lengths = find_mic(a.positions - prev, a.cell, a.pbc)
        # Independent shortest images can straddle opposite sides of the
        # half-cell cut during rigid translation. As in VASP endpoint alignment,
        # unwrap the stable rows around one shift before averaging. Accumulate
        # relative increments, not a wrapped endpoint, to retain multi-step hops.
        anchor = vectors[stable[0]]
        relative, _ = find_mic(vectors[stable] - anchor, a.cell, a.pbc)
        translation, _ = find_mic(anchor + relative.mean(axis=0), a.cell, a.pbc)
        drift += translation
        aligned += find_mic(vectors - translation, a.cell, a.pbc)[0]
        # Raw path diagnostics remain in the original simulation frame.
        step_max.append(float(lengths.max()))
        path += float(np.linalg.norm(vectors))
        current = describe(a, p)
        contact_history_complete &= "contacts" not in current["incomplete"]
        if sample.get("active_max") is not None:
            value = sample["active_max"]
            if (not isinstance(value, (float, int, np.floating, np.integer)) or isinstance(value, bool)
                    or not np.isfinite(float(value)) or value < 0):
                raise ValueError("invalid_active_force_maximum")
            fmax.append(float(value))
        changes = []
        known_graphs = "bonds" not in previous["incomplete"] and "bonds" not in current["incomplete"]
        # Both frames use the same atom order and range policy. A missing
        # H-H criterion cannot erase an observed N-O edge change, but it
        # prevents counting connected components of the complete graph.
        broken = [e for e in previous["bonds"] if e not in current["bonds"]]
        formed = [e for e in current["bonds"] if e not in previous["bonds"]]
        if not known_graphs:
            identity_incomplete = True
            if "bonds" not in previous["incomplete"] or step == 0:
                changes.append("bond_evidence_gap")
        if broken or formed:
            changed = True
            if any(
                a[i].symbol == "H" for pair in broken for i in pair if any(i in e for e in formed)
            ):
                changes.append("possible_proton_transfer")
            if not known_graphs:
                changes.append("declared_bond_change")
            elif current["components"] > previous["components"]:
                separated = True
                changes.append("dissociation")
            elif separated and current["components"] < previous["components"]:
                changes.append("recombination")
            else:
                changes.append("connectivity_change")
        if (
            all("substrate" not in row["incomplete"] for row in (previous, current))
            and current["substrate_edges"] != previous["substrate_edges"]
        ):
            changes.append("possible_reconstruction")
        if all("contacts" not in row["incomplete"] for row in (previous, current)):
            if previous["contacts"] and not current["contacts"]:
                changes.append("contact_loss_check_desorption")
            elif previous["anchors"] != current["anchors"]:
                changes.append("anchor_switch")
            elif previous["contacts"] != current["contacts"]:
                changes.append("site_migration")
        if current["short"]:
            changes.append("possible_collapse")
        if changes:
            events.append(
                {
                    "frame": step if snapshots else None,
                    "changes": changes,
                    "broken": broken,
                    "formed": formed,
                    "before": previous["contacts"],
                    "after": current["contacts"],
                }
            )
        previous = current
        prev = a.positions
    # The first/last recorded force need not belong to the supplied endpoints.
    first_force = fmax[0] if (
        samples[0].get("active_max") is not None and np.array_equal(samples[0]["positions"], initial.positions)
    ) else None
    final_force = fmax[-1] if samples[-1].get("active_max") is not None else None
    shift = np.average(aligned[ads], axis=0, weights=a.get_masses()[ads])

    def rmsd(ids):
        return float(np.sqrt(np.mean(np.sum(aligned[ids] ** 2, axis=1))))

    return {
        "endpoint_pair_sha256": endpoint_geometry_digest(initial, final),
        "initial": ref,
        "final": previous,
        "events": events,
        "endpoint_graph_matches_initial": (
            previous["bonds"] == ref["bonds"]
            if all("bonds" not in row["incomplete"] for row in (ref, previous)) else None
        ),
        "endpoint_has_more_fragments": (
            previous["components"] > ref["components"]
            if None not in (previous["components"], ref["components"]) else None
        ),
        "endpoint_contact_state": (
            "unknown" if "contacts" in previous["incomplete"]
            else "contacted" if previous["contacts"] else "no_contact"
        ),
        "contact_history_complete": contact_history_complete,
        "retain_original_label": not (
            changed or identity_incomplete or previous["short"]
        ),
        "identity": "changed"
        if changed
        else "unknown"
        if identity_incomplete or previous["short"]
        else "graph_preserved",
        "substrate_drift_A": drift.tolist(),
        "substrate_rmsd_A": rmsd(slab),
        "layer_rmsd_A": [rmsd(ids) for ids in p.get("layers", [])],
        "adsorbate_rmsd_A": rmsd(ads),
        "site_migration_A": float(np.linalg.norm(shift - (shift @ n) * n)),
        "height_change_A": previous["com_height_A"] - ref["com_height_A"],
        "orientation_change_deg": float(
            np.degrees(np.arccos(np.clip(np.dot(ref["axis"], previous["axis"]), -1, 1)))
        )
        if ref["axis"] and previous["axis"]
        else None,
        "step_max_A": step_max if snapshots else None,
        "configuration_path_A": path if snapshots else None,
        "active_force_max_eV_A": fmax,
        "active_force_endpoints_eV_A": {"initial": first_force, "final": final_force},
        "force_drop_fraction": 1 - final_force / first_force
        if first_force is not None and final_force is not None and first_force > max(0, p.get("force_floor", 0))
        else None,
        "needs_dft": True,
    }
