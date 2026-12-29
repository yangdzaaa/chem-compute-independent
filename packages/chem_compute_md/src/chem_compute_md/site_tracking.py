"""Binding-site coordinates on explicitly extracted, identity-checked frames."""

from collections.abc import Callable
from typing import Any

import numpy as np
from chem_compute_core.project_structure_surface import local_displacements, local_site_frame
from numpy.typing import NDArray


def track_sites(
    run: dict[str, Any],
    request: dict[str, Any],
    surface: list[int],
    molecules: list[dict[str, Any]],
) -> None:
    """Annotate snapshots only. Nearest anchors do not imply adsorption or transitions."""
    sites = request["sites"]
    snapshots = run.get("snapshots", [])
    if not snapshots or not 1 <= len(sites) <= 32 or len(snapshots) * len(sites) > 4096:
        raise ValueError("site_tracking requires 1-32 sites and at most 4096 frame-site pairs")
    names = request["expected_atom_names"]
    size = len(names)
    binding = request["binding_index"]
    axis = request.get("axis_index")
    target = request.get("representative_pair", {}).get("site_id")
    if type(binding) is not int or not 0 <= binding < size or binding in surface:
        raise ValueError("binding_index must be outside the surface")
    if axis is not None and (
        type(axis) is not int or not 0 <= axis < size or axis == binding or axis in surface
    ):
        raise ValueError("invalid axis_index")
    surface_atoms = set(surface)
    claimed: set[str] = set()
    for site in sites:
        label = site["site_id"]
        indices = site["binding_indices"]
        frame = site.get("frame_indices", [])
        if not label.strip() or label in claimed:
            raise ValueError("site_tracking requires unique site_id values")
        claimed.add(label)
        if not set(indices + frame) <= surface_atoms or (not frame and len(indices) != 1):
            raise ValueError(f"invalid surface site or missing local frame: {label}")
        if bool(frame) != ("outward_hint" in site):
            raise ValueError("provide frame_indices and outward_hint together")
    # A long end-to-end axis need not be the shortest periodic image.
    # Only connected, explicitly declared molecules can resolve that ambiguity.
    pair = request.get("representative_pair", {})
    relevant = set(pair.get("adsorbate_molecules", []) + pair.get("environment_molecules", []))
    bonded_axis = False
    for i, group in enumerate(run["molecules"]):
        if binding in group["atom_indices"] and axis in group["atom_indices"]:
            relevant.add(i)
            bonded_axis = True
    bonds = np.asarray(
        [
            bond
            for i, molecule in enumerate(molecules)
            if i in relevant
            for bond in molecule.get("bonds", [])
        ]
    )
    for snapshot in snapshots:
        actual = run.get("lammps_ids", snapshot["atom_serials"])
        ids = request.get("expected_ids")
        if (
            snapshot["atom_names"] != names
            or snapshot["atom_indices"] != list(range(size))
            or (ids is not None and (len(set(ids)) != size or actual != ids))
        ):
            raise ValueError(f"site_tracking identity mismatch at step {snapshot['step']}")
        xyz = np.asarray(snapshot["xyz_nm"])
        cell = snapshot["cell_nm"]
        if len(bonds):
            # The generic MIC routine may pick either image at an exact tie.
            # Such a choice cannot define the orientation of a bonded guest.
            for start in range(0, len(bonds), 1024):
                a, b = bonds[start : start + 1024].T
                try:
                    local_displacements(xyz[b] - xyz[a], cell, [True] * 3)
                except ValueError as exc:
                    raise ValueError(f"ambiguous bond at step {snapshot['step']}: {exc}") from exc
        unit = None
        if axis is not None:
            try:
                if bonded_axis:
                    whole = snapshot["whole_xyz_nm"]
                    vector = np.subtract(whole[axis], whole[binding])
                else:
                    vector = local_displacements([xyz[axis] - xyz[binding]], cell, [True] * 3)[0]
            except ValueError as exc:
                raise ValueError(f"axis at step {snapshot['step']}: {exc}") from exc
            length = np.linalg.norm(vector)
            if length <= 1e-12:
                raise ValueError(f"coincident axis and binding atoms at step {snapshot['step']}")
            unit = vector / length
        observations = []
        for site in sites:
            try:
                observations.append(_observe(xyz, cell, binding, unit, site, target))
            except ValueError as exc:
                raise ValueError(
                    f"site {site['site_id']} at step {snapshot['step']}: {exc}"
                ) from exc
        best = min(row["distance_nm"] for row in observations)
        nearest = [
            row["site_id"] for row in observations if abs(row["distance_nm"] - best) <= 1e-10
        ]
        snapshot["site_tracking"] = {
            "binding_index": binding,
            "binding_id": actual[binding],
            **({"axis_index": axis, "axis_unit_vector": unit.tolist()} if unit is not None else {}),
            **(
                {"axis_source": "bonded_path" if bonded_axis else "minimum_image"}
                if unit is not None
                else {}
            ),
            "identity_check": "names_and_ids" if ids is not None else "ordered_names_only",
            "nearest_site": nearest[0] if len(nearest) == 1 else None,
            "tied_sites": nearest if len(nearest) > 1 else [],
            "sites": observations,
            "scope": "extracted_frame_geometry_only",
        }


def _observe(
    xyz: np.ndarray,
    cell: list[list[float]],
    binding: int,
    unit: np.ndarray | None,
    site: dict[str, Any],
    target: str | None,
) -> dict[str, Any]:
    periodic = [True] * 3
    indices = site["binding_indices"]
    facet = None
    if "frame_indices" in site:
        facet = local_site_frame(
            xyz, cell, periodic, site["frame_indices"], indices, site["outward_hint"]
        )
        anchor = np.asarray(facet["site_centroid"])
    else:
        anchor = xyz[indices[0]]
    offset = local_displacements([xyz[binding] - anchor], cell, periodic)[0]
    row = {
        "site_id": site["site_id"],
        "binding_indices": indices,
        "distance_nm": float(np.linalg.norm(offset)),
        "displacement_nm": offset.tolist(),
    }
    if facet:
        basis = np.asarray([facet[k] for k in ("tangent", "bitangent", "surface_normal")])
        row["local_nm"] = (basis @ offset).tolist()
        if site["site_id"] == target:
            row["anchor_nm"] = anchor.tolist()
            row["local_axes"] = basis.tolist()
        if unit is not None:
            row["axis_cosine"] = float(np.clip(basis[2] @ unit, -1, 1))
    return row


def _pose_contact(
    frame: dict[str, Any],
    fixed: list[int],
    guest_groups: dict[int, int],
    ids: list[int | str],
    cutoff: float,
) -> dict[str, Any] | None:
    """Find a witness in the retained system. Shifts refer to the raw snapshot."""
    from itertools import product

    from ase.geometry import minkowski_reduce
    from scipy.spatial import cKDTree

    cell = np.asarray(frame["cell_nm"])
    xyz = np.asarray(frame["xyz_nm"])
    whole = np.asarray(frame["whole_xyz_nm"])
    reduce_cell: Callable[
        [NDArray[np.float64]], tuple[NDArray[np.float64], NDArray[np.int64]]
    ] = minkowski_reduce
    reduced, transform = reduce_cell(cell)
    guests = list(guest_groups)

    def witness(i: int, j: int, shift: np.ndarray, distance: float) -> dict[str, Any]:
        return dict(
            source_indices=[i, j], source_ids=[ids[i], ids[j]],
            periodic_shift=shift.tolist(), distance_nm=float(distance),
        )

    # Bound even an oversized cutoff by a guest's own image.
    contact = None
    shortest = float(np.linalg.norm(reduced[0]))
    if shortest < cutoff:
        contact = witness(guests[0], guests[0], transform[0], shortest)
        cutoff = shortest
    # Wrap in a reduced cell to bound the image search on skew boxes. A
    # separation below cutoff projects to at most cutoff / face_height
    # fractional units along each axis. Query one image at a time to avoid
    # building a full substrate-substrate neighbour list.
    inverse = np.linalg.inv(reduced)
    shells = np.ceil(cutoff * np.linalg.norm(inverse, axis=0)).astype(int)
    wraps = np.floor(xyz @ inverse).astype(int)
    wrapped = xyz - wraps @ reduced
    indices = fixed + guests
    tree = cKDTree(wrapped[indices])
    # Whole-molecule offsets distinguish a bond crossing a box boundary
    # from an actual contact with a neighbouring copy of the same molecule.
    images = np.rint((whole - xyz) @ np.linalg.inv(cell)).astype(int)
    for offset in product(*(range(-n, n + 1) for n in shells)):
        displacement = np.asarray(offset) @ reduced
        for i in guests:
            hits = tree.query_ball_point(wrapped[i] - displacement, cutoff, return_sorted=True)
            for index in hits:
                j = indices[index]
                shift = (wraps[i] - wraps[j] + offset) @ transform
                if guest_groups[i] == guest_groups.get(j) and np.array_equal(
                    shift, images[j] - images[i]
                ):
                    continue
                distance = float(np.linalg.norm(xyz[j] - xyz[i] + shift @ cell))
                if distance < cutoff:
                    contact = witness(i, j, shift, distance)
                    cutoff = distance
    return contact


def representative_pair(
    run: dict[str, Any], request: dict[str, Any], surface: list[int]
) -> dict[str, Any]:
    """Select an observed frame nearest the mean guest geometry in the local basis."""
    import hashlib

    from ase.data import atomic_numbers

    spec = request["representative_pair"]
    site = next((s for s in request["sites"] if s["site_id"] == spec["site_id"]), None)
    if site is None or "frame_indices" not in site:
        raise ValueError("representative_pair requires a named site with a local frame")
    frames = run["snapshots"]
    if len({s["joined_frame"] for s in frames}) != len(frames):
        raise ValueError("duplicate extract frames would bias representative_pair")
    elements = spec["elements"]
    ids = request.get("expected_ids")
    if (
        ids is None
        or len(elements) != len(ids)
        or not all(atomic_numbers.get(symbol) for symbol in elements)
    ):
        raise ValueError("representative_pair requires expected_ids and explicit ordered elements")
    numbers = bytes(atomic_numbers[symbol] for symbol in elements)
    evidence = "caller_declared"
    source_types = None
    if "openmm_binding" in run:
        if (
            run["openmm_binding"].get("atomic_numbers_sha256")
            != hashlib.sha256(numbers).hexdigest()
        ):
            raise ValueError("OpenMM elements differ or are missing: check export_final_frame")
        evidence = "openmm_atomic_numbers"
    elif "ordered_symbols_sha256" in run:
        if frames[0]["atom_names"] != elements:
            raise ValueError("AIMD elements disagree with representative_pair")
        evidence = "embedded_elements"
    elif "lammps_type_evidence" in run:
        typed = run["lammps_type_evidence"]
        if (
            typed["ordered_symbols_sha256"]
            != hashlib.sha256(" ".join(elements).encode()).hexdigest()
        ):
            raise ValueError("LAMMPS elements disagree with representative_pair")
        source_types = typed.get("ordered_types")
        evidence = "lammps_symbols"

    substrate = spec["substrate_indices"]
    guests = spec["adsorbate_molecules"]
    environment = spec.get("environment_molecules", [])
    groups = [m["atom_indices"] for m in run["molecules"]]
    selected = environment + guests
    if (
        not guests
        or len(set(selected)) != len(selected)
        or any(type(i) is not int or not 0 <= i < len(groups) for i in selected)
    ):
        raise ValueError("choose disjoint, valid molecule indices for representative_pair")
    if (
        not set(surface) <= set(substrate)
        or len(set(substrate)) != len(substrate)
        or any(type(i) is not int or not 0 <= i < len(ids) for i in substrate)
        or set(substrate).intersection(i for g in selected for i in groups[g])
    ):
        raise ValueError("representative_pair requires disjoint substrate and molecule roles")
    binding = request["binding_index"]
    bound = next((g for g in guests if binding in groups[g]), None)
    if bound is None or request.get("axis_index", binding) not in groups[bound]:
        raise ValueError("binding and axis atoms must belong to the same adsorbate molecule")
    if not np.isfinite(spec["max_distance_nm"]) or not spec["max_distance_nm"] > 0:
        raise ValueError("representative_pair requires positive max_distance_nm")
    cutoff = spec.get("min_contact_nm")
    tolerance = spec.get("duplicate_rmsd_nm")
    for field in ("min_contact_nm", "duplicate_rmsd_nm"):
        if field in spec and (not np.isfinite(spec[field]) or spec[field] <= 0):
            raise ValueError(f"representative_pair requires positive {field}")

    observations: list[tuple[dict[str, Any], dict[str, Any]]] = []
    guest_groups = {i: g for g in guests for i in groups[g]}
    guest_atoms = list(guest_groups)
    features = np.empty((len(frames), len(guest_atoms), 3), dtype=float)
    fixed = substrate + [i for g in environment for i in groups[g]]
    roots = [binding if g == bound else groups[g][0] for g in guests]
    for snapshot in sorted(frames, key=lambda f: f["joined_frame"]):
        tracking = snapshot["site_tracking"]
        screen: dict[str, Any] = {"eligible": False}
        tracking["pair_screen"] = screen
        if tracking["nearest_site"] != site["site_id"]:
            screen["reason"] = "tied_sites" if tracking["tied_sites"] else "wrong_site"
            continue
        row = next(r for r in tracking["sites"] if r["site_id"] == site["site_id"])
        if row["distance_nm"] > spec["max_distance_nm"]:
            screen["reason"] = "outside_distance"
            continue
        if cutoff is not None:
            contact = _pose_contact(snapshot, fixed, guest_groups, ids, cutoff)
            if contact:
                screen.update(reason="contact", **contact)
                continue
        anchor = np.asarray(row["anchor_nm"])
        basis = np.asarray(row["local_axes"])
        # The bonded graph already reconstructed each molecule. Translate
        # it as one unit rather than wrapping each atom independently.
        whole = snapshot["whole_xyz_nm"]
        anchors = np.asarray([snapshot["xyz_nm"][i] for i in roots])
        offsets = local_displacements(anchors - anchor, snapshot["cell_nm"], [True] * 3)
        local = np.asarray([
            basis @ (np.subtract(whole[i], whole[root]) + offset)
            for g, root, offset in zip(guests, roots, offsets, strict=True)
            for i in groups[g]
        ])
        if tolerance is not None and observations:
            delta = features[:len(observations)] - local
            distances = np.sqrt(np.einsum("ijk,ijk->i", delta, delta) / len(guest_atoms))
            matches = np.flatnonzero(distances <= tolerance)
            if len(matches):
                first = int(matches[0])
                screen.update(
                    reason="duplicate_pose", duplicate_of=observations[first][0]["joined_frame"],
                    rmsd_nm=float(distances[first]),
                )
                continue
        screen["eligible"] = True
        features[len(observations)] = local
        observations.append((snapshot, row))
    report = {
        "method": "local_guest_cartesian_mean_nearest.v1",
        "site_id": site["site_id"],
        "selected_frame_count": len(frames),
        "eligible_frame_count": len(observations),
        "max_distance_nm": spec["max_distance_nm"],
        **({"min_contact_nm": cutoff} if cutoff is not None else {}),
        **({"duplicate_rmsd_nm": tolerance} if tolerance is not None else {}),
        "scientific_qualification_passed": False,
        "scope": "observed geometry only; same-frame guest removal, no substrate relaxation",
    }
    if not observations:
        return dict(report, status="no_matching_frame")
    matrix = features[:len(observations)]
    errors = np.mean(np.sum((matrix - matrix.mean(axis=0)) ** 2, axis=2), axis=1)
    # Candidates are already sorted by source order, so exact ties take the earlier one.
    best = int(np.argmin(errors))
    frame, pose = observations[best]
    combined = fixed + guest_atoms
    anchor = np.asarray(pose["anchor_nm"])
    positions = np.array(frame["xyz_nm"], dtype=float)
    positions[guest_atoms] = matrix[best] @ np.asarray(pose["local_axes"]) + anchor
    if environment:
        whole = np.asarray(frame["whole_xyz_nm"])
        refs = [groups[g][0] for g in environment]
        offsets = local_displacements(positions[refs] - anchor, frame["cell_nm"], [True] * 3)
        for g, root, offset in zip(environment, refs, offsets, strict=True):
            positions[groups[g]] = whole[groups[g]] - whole[root] + anchor + offset
    positions *= 10

    def geometry(indices: list[int]) -> dict[str, Any]:
        return {
            "symbols": [elements[i] for i in indices],
            "positions_angstrom": positions[indices].tolist(),
            "cell_angstrom": (np.asarray(frame["cell_nm"]) * 10).tolist(),
            "pbc": [True] * 3,
            "source_indices": indices,
            "source_ids": [ids[i] for i in indices],
            **({"source_types": [source_types[i] for i in indices]} if source_types else {}),
        }

    return dict(
        report,
        status="selected",
        seed=frame["seed"],
        step=frame["step"],
        time_ps=frame["time_ps"],
        **({"openmm_binding": run["openmm_binding"]} if "openmm_binding" in run else {}),
        source_path=frame["source_path"],
        source_frame=frame["source_frame"],
        joined_frame=frame["joined_frame"],
        element_evidence=evidence,
        guest_rmsd_to_mean_nm=float(np.sqrt(errors[best])),
        anchor_nm=pose["anchor_nm"],
        local_axes=pose["local_axes"],
        guest_source_indices=guest_atoms,
        guest_local_nm=matrix[best].tolist(),
        binding_distance_nm=pose["distance_nm"],
        **({"axis_cosine": pose["axis_cosine"]} if "axis_cosine" in pose else {}),
        bare=geometry(fixed),
        adsorbed=geometry(combined),
        binding_output_index=combined.index(binding),
        substrate_count=len(substrate),
        molecule_roles=[
            dict(
                molecule_index=g,
                role="adsorbate" if g in guests else "environment",
                source_indices=groups[g],
            )
            for g in selected
        ],
        omitted_source_indices=sorted(set(range(len(ids))) - set(combined)),
    )
