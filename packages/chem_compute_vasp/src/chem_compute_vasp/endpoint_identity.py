"""Identity of a VASP endpoint under explicitly declared geometric checks.

Distances are observations, not bond orders or mechanistic assignments. Indices
refer to the ordered VASP rows. Surface contacts use the declared in-plane lattice
vectors (a and b for legacy reviews). Site equivalence is never inferred from element.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import TYPE_CHECKING

from chem_compute_core.energy_evidence import energy_evidence_issue, species_metric_issue
from chem_compute_core.runtime_support import JsonDict

from chem_compute_vasp.periodic_sampling import periodic_flags

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    import numpy as np
    from ase import Atoms
    from ase.cell import Cell
    from numpy.typing import NDArray


def surface_periodicity(spec: JsonDict) -> list[bool] | None:
    """Only an explicit physical slab declaration changes legacy MIC conventions."""
    if "surface_contact" not in spec or "periodic_boundary_flags" not in spec:
        return None
    flags = periodic_flags(spec["periodic_boundary_flags"])
    if flags is None or sum(flags) != 2:
        raise ValueError("surface_contact_requires_two_periodic_axes")
    return flags


def image_cell(cell: Cell | NDArray[np.float64], pbc: list[bool]) -> NDArray[np.float64]:
    """Keep actual translations; allow ASE to complete the orthogonal complement."""
    import numpy as np

    # ASE wraps in its completed basis before testing adjacent images.
    # A tilted vacuum row can put the nearest image outside that stencil.
    return np.where(np.asarray(pbc)[:, None], np.asarray(cell, dtype=float), 0.0)


def endpoint_images(
    vectors: NDArray[np.float64], cell: Cell | NDArray[np.float64], *, pbc: list[bool] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return MIC vectors and lengths without mixing vacuum shear into the image search."""
    from ase.geometry import find_mic

    axes = pbc if pbc is not None else [True, True, True]
    mic: Callable[
        [NDArray[np.float64], Cell | NDArray[np.float64], list[bool]], tuple[NDArray[np.float64], NDArray[np.float64]]
    ] = find_mic
    return mic(vectors, cell if all(axes) else image_cell(cell, axes), axes)


def image_distances(
    vectors: NDArray[np.float64], cell: Cell, *, in_plane: bool = False, pbc: list[bool] | None = None,
) -> NDArray[np.float64]:
    axes = pbc if pbc is not None else [True, True, not in_plane]
    return endpoint_images(vectors, cell, pbc=axes)[1]


def parent_geometry(raw: bytes, expected: object) -> JsonDict:
    """Check the exact inherited geometry before using child output evidence."""
    if expected is None:
        return {}
    if (not isinstance(expected, dict) or set(expected) != {"sha256", "bytes"}
            or not isinstance(expected["sha256"], str) or not re.fullmatch(r"[a-f0-9]{64}", expected["sha256"])
            or type(expected["bytes"]) is not int or expected["bytes"] <= 0):
        raise ValueError("vasp_parent_geometry_requires_output_sha256_and_bytes")
    if len(raw) != expected["bytes"] or hashlib.sha256(raw).hexdigest() != expected["sha256"]:
        raise ValueError("vasp_parent_geometry_poscar_bytes_mismatch")
    return {"child_input": "POSCAR", **expected}


def distance_roundoff(bound: float) -> float:
    """Allow a few binary last places for coordinate subtraction and the MIC norm.

    This does not estimate physical or printed-coordinate uncertainty. For example,
    translating a 2.3 Å separation to 10.3 - 8 moves it two ULPs above the cutoff.
    """
    if hasattr(math, "ulp"):
        return 8 * math.ulp(bound)
    # The recovery script also runs on Python 3.6-3.8. These bounds
    # are finite; zero and subnormals share the smallest binary64 spacing.
    exponent = math.frexp(bound)[1] - 53 if bound else -1074
    return 8 * math.ldexp(1.0, max(-1074, exponent))


def _distance_rows(
    frame: Atoms, centers: list[int], neighbors: list[int] | None = None, *, pbc: list[bool] | None = None,
) -> Iterator[NDArray[np.float64]]:
    """Batch MIC evaluations without allocating an all-atoms distance matrix."""
    targets = frame.positions if neighbors is None else frame.positions[neighbors]
    # ASE may expand every vector to 27 neighbouring images. Limit the
    # temporary array to 4096 vectors or one row for a larger structure.
    stride = max(1, 4096 // len(targets))
    for start in range(0, len(centers), stride):
        positions = frame.positions[centers[start:start + stride]]
        vectors = targets[None, :, :] - positions[:, None, :]
        lengths = image_distances(
            vectors.reshape(-1, 3), frame.cell, in_plane=neighbors is not None, pbc=pbc
        )
        yield from lengths.reshape(len(positions), len(targets))


def hydrogen_assignments(
    parent: Atoms, atoms: Atoms, rules: list[tuple[int, int, float]], *, pbc: list[bool] | None = None,
) -> Iterator[JsonDict]:
    centers = [h for h, _, _ in rules]
    previous = _distance_rows(parent, centers, pbc=pbc)
    for (h, owner, upper), current in zip(rules, _distance_rows(atoms, centers, pbc=pbc), strict=True):
        initial = current if parent is atoms else next(previous)
        yield _hydrogen_assignment(initial, current, h, owner, upper)


def _hydrogen_assignment(
    before: NDArray[np.float64], after: NDArray[np.float64], h: int, owner: int, upper: float,
) -> JsonDict:
    import numpy as np

    def nearest(distances: NDArray[np.float64]) -> tuple[int | None, float, float]:
        distances[h] = np.inf
        distance = float(np.min(distances))
        # Numerical ties must not depend on POSCAR row order.
        candidates = np.flatnonzero(np.isclose(distances, distance, atol=1e-8, rtol=0))
        index = int(candidates[0]) + 1 if len(candidates) == 1 else None
        return index, distance, float(distances[owner])

    current, distance, expected = nearest(after)
    prior, initial, expected_initial = (current, distance, expected) if before is after else nearest(before)
    limit = upper + distance_roundoff(upper)
    initially_bound = prior == owner + 1 and initial <= limit
    if distance > limit:
        state = "detached" if initially_bound else "owner_absent"
    elif current is None or (initial <= limit and prior is None):
        state = "ambiguous"
    elif current == owner + 1:
        state = "retained" if initially_bound else "owner_acquired"
    elif initially_bound and expected > limit:
        state = "transferred"
    else:
        state = "owner_mismatch"
    return {
        "h_1based": h + 1, "owner_1based": current if distance <= limit else None,
        "nearest_1based": current, "distance_ang": distance, "expected_owner_1based": owner + 1,
        "expected_distance_ang": expected, "initial_owner_1based": prior if initial <= limit else None,
        "initial_expected_distance_ang": expected_initial, "max_ang": upper, "state": state,
    }


def _indices(raw: object, size: int) -> list[int]:
    if (not isinstance(raw, list) or not raw
            or any(type(i) is not int or not 1 <= i <= size for i in raw)
            or len(set(raw)) != len(raw)):
        raise ValueError("endpoint_site_mapping_invalid")
    return sorted(raw)


def surface_contacts(parent: Atoms, atoms: Atoms, spec: JsonDict) -> JsonDict:
    import numpy as np

    config = spec["surface_contact"]
    pbc = surface_periodicity(spec) or [True, True, False]
    if not isinstance(config, dict) or config.keys() - {"max_distance_angstrom", "equivalent_sites_1based"}:
        raise ValueError("endpoint_contact_rule_invalid")
    distance = config.get("max_distance_angstrom")
    if isinstance(distance, bool) or not isinstance(distance, (float, int)):
        raise ValueError("endpoint_contact_distance_invalid")
    try:
        maximum = float(distance)
    except OverflowError as exc:
        raise ValueError("endpoint_contact_distance_invalid") from exc
    if not math.isfinite(maximum) or maximum <= 0:
        raise ValueError("endpoint_contact_distance_invalid")
    raw = spec.get("adsorbate_indices_1based")
    if not raw:
        return {"state": "mapping_missing"}
    ads = _indices(raw, len(atoms))
    slab = sorted(set(range(1, len(atoms) + 1)).difference(ads))
    if not slab:
        return {"state": "mapping_missing"}
    # The mapping describes one adsorbate. A set of disconnected fragments
    # cannot verify its identity, even when every index appears in a rule.
    internal = [(int(b["i_1based"]), int(b["j_1based"])) for b in spec.get("bonds", [])]
    internal.extend((int(r["h_1based"]), int(r["owner_1based"])) for r in spec.get("hydrogen_owners", []))
    equivalents = config.get("equivalent_sites_1based", [])
    if not isinstance(equivalents, list):
        raise ValueError("endpoint_equivalence_groups_invalid")
    grouped: dict[int, int] = {}
    for group in equivalents:
        sites = _indices(group, len(atoms))
        if (len(sites) < 2 or not set(sites).issubset(slab) or set(sites).intersection(grouped)
                or len({atoms[i-1].symbol for i in sites}) != 1):
            raise ValueError("endpoint_equivalence_groups_invalid")
        grouped.update(dict.fromkeys(sites, sites[0]))

    roundoff = distance_roundoff(maximum)

    def contacts(frame: Atoms) -> tuple[list[tuple[int, int]], float]:
        nearest = math.inf
        selected = [j - 1 for j in slab]
        pairs: list[tuple[int, int]] = []
        rows = _distance_rows(frame, [i - 1 for i in ads], selected, pbc=pbc)
        for i, distances in zip(ads, rows, strict=True):
            nearest = min(nearest, float(np.min(distances)))
            pairs.extend((i, slab[j]) for j in np.flatnonzero(distances <= maximum + roundoff))
        return pairs, nearest

    before, initial_min = contacts(parent)
    after, final_min = (before, initial_min) if parent is atoms else contacts(atoms)

    def classes(pairs: list[tuple[int, int]]) -> Counter[tuple[int, tuple[int, ...]]]:
        # One permutation of equivalent substrate sites must preserve all
        # anchors together. A shared site cannot split into two equivalent ones.
        anchors: dict[int, list[int]] = {}
        for i, j in pairs:
            anchors.setdefault(j, []).append(i)
        return Counter((grouped.get(j, j), tuple(indices)) for j, indices in anchors.items())

    if not before:
        state = "reference_unbound"
    elif not after:
        state = "desorbed"
    elif before == after:
        state = "retained"
    elif classes(before) == classes(after):
        state = "declared_equivalent"
    else:
        state = "coordination_migration"
    return {
        "state": state, "max_distance_angstrom": maximum,
        "initial_min_distance_angstrom": initial_min, "final_min_distance_angstrom": final_min,
        "cutoff_roundoff_angstrom": roundoff,
        "initial_pairs_1based": [list(pair) for pair in before],
        "final_pairs_1based": [list(pair) for pair in after],
        "equivalent_sites_1based": equivalents,
        "internal_graph_connected": len(ads) == 1 or _components(set(ads), internal) == 1,
        "adsorbate_indices_1based": ads, "pbc": pbc,
    }


def _components(indices: set[int], edges: list[tuple[int, int]]) -> int:
    # Also bundled for legacy recovery nodes without SciPy's DisjointSet.
    neighbors: dict[int, list[int]] = {i: [] for i in indices}
    for i, j in edges:
        if i in indices and j in indices:
            neighbors[i].append(j)
            neighbors[j].append(i)
    count = 0
    while neighbors:
        count += 1
        _, pending = neighbors.popitem()
        while pending:
            pending.extend(neighbors.pop(pending.pop(), []))
    return count


def classify_endpoint(geometry: JsonDict, spec: JsonDict, *, has_site_reference: bool = True) -> JsonDict:
    """Separate changed identity from missing evidence and numerical failures."""
    bonds = geometry.get("bonds", [])
    owners = geometry.get("hydrogen_assignments", [])
    contact = geometry.get("surface_contact", {})
    state = contact.get("state")
    model = spec.get("model_identity")
    alignment = spec.get("endpoint_alignment")
    changes: list[str] = []
    gaps: list[str] = []
    if "bonds" not in geometry:
        gaps.append("incompatible_geometry")
    if "explicit_frozen_parent_atom_mapping_required" in geometry["blockers"]:
        gaps.append("frozen_parent_mapping_missing")
    if "frozen_parent_reference_missing" in geometry["blockers"]:
        gaps.append("frozen_parent_reference_missing")
    if any(row["state"] == "transferred" for row in owners):
        changes.append("hydrogen_transfer")
    if any(row["state"] == "detached" for row in owners) or any(row["state"] == "broken" for row in bonds):
        # A broken ring edge or a hydrogen switching owners is not by itself
        # evidence of more fragments. Count only the declared connectivity.
        pairs = [(int(b["i_1based"]), int(b["j_1based"])) for b in bonds]
        initial = [pair for pair, b in zip(pairs, bonds, strict=True) if b["state"] in {"broken", "retained"}]
        final = [pair for pair, b in zip(pairs, bonds, strict=True) if b["state"] in {"formed", "retained"}]
        initial.extend((r["h_1based"], r["initial_owner_1based"]) for r in owners if r["initial_owner_1based"])
        final.extend((r["h_1based"], r["owner_1based"]) for r in owners if r["owner_1based"])
        indices = {i for pair in initial + final for i in pair}
        if _components(indices, final) > _components(indices, initial):
            changes.append("dissociation")
        else:
            changes.append("connectivity_change")
    if any(row["state"] in ("owner_absent", "owner_mismatch") for row in owners):
        changes.append("hydrogen_owner_mismatch")
    if any(row["state"] == "ambiguous" for row in owners):
        gaps.append("hydrogen_owner_ambiguous")
    if any(row["state"] == "owner_acquired" for row in owners):
        changes.append("hydrogen_owner_acquired")
    if any(row["state"] == "formed" for row in bonds):
        changes.append("bond_formed")
    if any(row["state"] == "out_of_range" for row in bonds):
        changes.append("bond_out_of_range")
    if state in {"desorbed", "coordination_migration"}:
        changes.append(state)
    if state in {"reference_unbound", "mapping_missing"}:
        gaps.append("surface_contact_" + state)
    if "bonds" in geometry and not bonds and not owners and not state:
        gaps.append("no_declared_species_checks")
    if state:
        if not has_site_reference:
            gaps.append("surface_site_reference_missing")
        if contact.get("internal_graph_connected") is False:
            gaps.append("incomplete_adsorbate_checks")
    elif (spec.get("adsorbate_indices_1based") or (isinstance(model, dict) and model.get("adsorbate_name"))
          or (isinstance(alignment, dict) and alignment.get("adsorbate_indices_1based"))):
        gaps.append("surface_contact_not_declared")
    classification = changes[0] if changes else "not_evaluated" if gaps else "intact"
    event_names = {"hydrogen_transfer": "possible_proton_transfer", "coordination_migration": "site_migration",
                   "desorbed": "contact_loss_check_desorption"}
    events = [event_names.get(change, change) for change in changes]
    events.extend(b for b in geometry["blockers"] if b.startswith(("chemical_bond_changed:", "hydrogen_owner_changed:")))
    return {
        "classification": classification, "changes": changes, "evidence_gaps": gaps,
        "events": events, "geometry_blockers": list(geometry["blockers"]),
        "original_species_status": "changed" if changes else "not_evaluated" if gaps else "declared_checks_passed",
        "retain_original_label": False if changes else None if gaps else not geometry["blockers"],
        "evidence_ceiling": "declared_endpoint_geometry_only",
    }


def check_metric_evidence(state: JsonDict) -> None:
    """Reject contradictory endpoint evidence before combining signed components."""
    name = state["state_id"]
    if issue := species_metric_issue(state):
        raise ValueError(f"{issue}:{name}")
    if issue := energy_evidence_issue(state):
        if "endpoint_identity" in state and issue in {"source_not_converged", "electronic_not_converged"}:
            raise ValueError(f"original_species_metric_ineligible:{name}")
        raise ValueError(f"{issue}:{name}")
