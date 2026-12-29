"""Identity of a VASP endpoint under explicitly declared geometric checks.

Distances are observations, not bond orders or mechanistic assignments. Indices
refer to the ordered VASP rows. Surface contacts use the two in-plane lattice
vectors, as in adsorption_policy. Site equivalence is never inferred from element.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import TYPE_CHECKING

from chem_compute_core.runtime_support import JsonDict

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    import numpy as np
    from ase import Atoms
    from ase.cell import Cell
    from numpy.typing import NDArray


def image_distances(vectors: NDArray[np.float64], cell: Cell, *, in_plane: bool = False) -> NDArray[np.float64]:
    from ase.geometry import find_mic

    # ASE accepts a batch of Cartesian vectors and returns one length per row.
    mic: Callable[
        [NDArray[np.float64], Cell, list[bool]], tuple[NDArray[np.float64], NDArray[np.float64]]
    ] = find_mic
    _, distances = mic(vectors, cell, [True, True, not in_plane])
    return distances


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


def _distance_rows(
    frame: Atoms, centers: list[int], neighbors: list[int] | None = None,
) -> Iterator[NDArray[np.float64]]:
    """Batch MIC evaluations without allocating an all-atoms distance matrix."""
    targets = frame.positions if neighbors is None else frame.positions[neighbors]
    # ASE may expand every vector to 27 neighbouring images. Limit the
    # temporary array to 4096 vectors or one row for a larger structure.
    stride = max(1, 4096 // len(targets))
    for start in range(0, len(centers), stride):
        positions = frame.positions[centers[start:start + stride]]
        vectors = targets[None, :, :] - positions[:, None, :]
        lengths = image_distances(vectors.reshape(-1, 3), frame.cell, in_plane=neighbors is not None)
        yield from lengths.reshape(len(positions), len(targets))


def hydrogen_assignments(
    parent: Atoms, atoms: Atoms, rules: list[tuple[int, int, float]],
) -> Iterator[JsonDict]:
    centers = [h for h, _, _ in rules]
    previous = _distance_rows(parent, centers)
    for (h, owner, upper), current in zip(rules, _distance_rows(atoms, centers), strict=True):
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
    initially_bound = prior == owner + 1 and initial <= upper
    if distance > upper:
        state = "detached" if initially_bound else "owner_absent"
    elif current is None or (initial <= upper and prior is None):
        state = "ambiguous"
    elif current == owner + 1:
        state = "retained" if initially_bound else "owner_acquired"
    elif initially_bound and expected > upper:
        state = "transferred"
    else:
        state = "owner_mismatch"
    return {
        "h_1based": h + 1, "owner_1based": current if distance <= upper else None,
        "nearest_1based": current, "distance_ang": distance, "expected_owner_1based": owner + 1,
        "expected_distance_ang": expected, "initial_owner_1based": prior if initial <= upper else None,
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

    def contacts(frame: Atoms) -> list[tuple[int, int]]:
        selected = [j - 1 for j in slab]
        pairs: list[tuple[int, int]] = []
        rows = _distance_rows(frame, [i - 1 for i in ads], selected)
        for i, distances in zip(ads, rows, strict=True):
            pairs.extend((i, slab[j]) for j in np.flatnonzero(distances <= maximum))
        return pairs

    before = contacts(parent)
    after = before if parent is atoms else contacts(atoms)

    def classes(pairs: list[tuple[int, int]]) -> Counter[tuple[int, int]]:
        return Counter((i, grouped.get(j, j)) for i, j in pairs)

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
        "initial_pairs_1based": [list(pair) for pair in before],
        "final_pairs_1based": [list(pair) for pair in after],
        "equivalent_sites_1based": equivalents,
        "internal_graph_connected": len(ads) == 1 or _components(set(ads), internal) == 1,
        "adsorbate_indices_1based": ads, "pbc": [True, True, False],
    }


def _components(indices: set[int], edges: list[tuple[int, int]]) -> int:
    from scipy.cluster.hierarchy import DisjointSet

    components = DisjointSet(indices)
    for i, j in edges:
        if i in indices and j in indices:
            components.merge(i, j)
    return int(components.n_subsets)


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
    keys = {"original_species_status", "retain_original_label", "endpoint_identity",
            "original_species_metric_eligible", "project_original_species_metric_eligible"}
    if keys.isdisjoint(state):
        return
    name = state["state_id"]
    endpoint = state.get("endpoint_identity")
    if (not isinstance(endpoint, dict) or endpoint.get("classification") != "intact"
            or endpoint.get("retain_original_label") is not True
            or endpoint.get("original_species_status") != "declared_checks_passed"
            or endpoint.get("changes") != [] or endpoint.get("evidence_gaps") != []
            or endpoint.get("geometry_blockers") != []):
        raise ValueError(f"target_species_changed_or_unverified:{name}")
    if (state.get("original_species_status", "declared_checks_passed") != "declared_checks_passed"
            or state.get("retain_original_label", True) is not True
            or state.get("original_species_metric_eligible") is not True
            or state.get("project_original_species_metric_eligible", True) is not True):
        raise ValueError(f"original_species_metric_ineligible:{name}")
    if "numerical_convergence" in state:
        convergence = state["numerical_convergence"]
        if (not isinstance(convergence, dict) or convergence.get("electronic") is not True
                or (convergence.get("ionic") is not None and convergence["ionic"] is not True)
                or (state.get("stage") == "relax" and convergence.get("ionic") is not True)):
            raise ValueError(f"original_species_metric_ineligible:{name}")
    if "endpoint_structure" in state:
        structure = state["endpoint_structure"]
        if (not isinstance(structure, dict) or structure.get("matches_output_frame") is not True
                or not structure.get("sha256") or structure["sha256"] != endpoint.get("source_poscar_sha256")):
            raise ValueError(f"endpoint_structure_mismatch:{name}")
