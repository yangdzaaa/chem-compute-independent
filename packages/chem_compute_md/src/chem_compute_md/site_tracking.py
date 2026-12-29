"""Binding-site coordinates on explicitly extracted, identity-checked frames."""

from typing import Any

import numpy as np
from chem_compute_core.project_structure_surface import local_displacements, local_site_frame


def track_sites(run: dict[str, Any], request: dict[str, Any], surface: list[int]) -> None:
    """Annotate snapshots only. Nearest anchors do not imply adsorption or transitions."""
    sites = request["sites"]
    snapshots = run.get("snapshots", [])
    if not snapshots or not 1 <= len(sites) <= 32 or len(snapshots) * len(sites) > 4096:
        raise ValueError("site_tracking requires 1-32 sites and at most 4096 frame-site pairs")
    names = request["expected_atom_names"]
    size = len(names)
    binding = request["binding_index"]
    axis = request.get("axis_index")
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
        unit = None
        if axis is not None:
            try:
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
                observations.append(_observe(xyz, cell, binding, unit, site))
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
        if unit is not None:
            row["axis_cosine"] = float(np.clip(basis[2] @ unit, -1, 1))
    return row
