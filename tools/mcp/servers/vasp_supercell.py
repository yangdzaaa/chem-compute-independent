"""Regenerate one review-bound supercell from a small local recipe, never a cache."""

from __future__ import annotations

import hashlib
from pathlib import Path

from chem_compute_vasp.periodic_sampling import periodic_flags
from chem_mcp_shared import JsonDict

from servers.authorization import assert_no_reparse_path
from servers.structure_poscar import _parse_poscar_bytes


def expand(
    path: Path, matrix: list[list[int]], physical: object, expected: str | None,
) -> tuple[JsonDict, JsonDict]:
    from chem_compute_vasp.modeling.adapters import _determinant_3x3, _normalize_supercell_matrix
    from chem_compute_vasp.modeling.structures import LocalStructureSnapshot
    from chem_compute_vasp.modeling.transforms import (
        SupercellModelingRequest,
        build_supercell_candidate,
    )

    flags = periodic_flags(physical)
    if flags is None:
        raise ValueError("supercell_requires_parent_periodic_boundary_flags")
    transform = _normalize_supercell_matrix(tuple((a, b, c) for a, b, c in matrix))
    determinant = _determinant_3x3(transform)
    if determinant == 0 or any(abs(i) > 16 for row in transform for i in row):
        raise ValueError("supercell_matrix_invalid_or_outside_preview_budget")
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("supercell_parent_path_invalid")
    assert_no_reparse_path(Path(path.anchor), path)
    if not path.is_file() or path.stat().st_size > 8_000_000:
        raise ValueError("supercell_parent_unavailable_or_oversized")
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError("structure_identity_changed")
    parsed = _parse_poscar_bytes(content, allow_velocity_block=path.name.upper() == "CONTCAR")
    if len(parsed["atom_symbols"]) * abs(determinant) > 4096:
        raise ValueError("supercell_preview_exceeds_4096_atoms")
    masks = parsed["selective_flags"] or []
    if any(len(set(row)) > 1 for row in masks):
        raise ValueError("supercell_preview_requires_whole_atom_constraints")
    fixed = [i for i, row in enumerate(masks) if not any(row)]
    parent = LocalStructureSnapshot.from_payload(
        structure_id="poscar." + digest, lattice_angstrom=parsed["lattice"],
        species=parsed["atom_symbols"], fractional_coordinates=parsed["fractional"],
        pbc=(flags[0], flags[1], flags[2]), constraints=[fixed] if fixed else [],
    )
    request = SupercellModelingRequest(
        request_id=parent.structure_id, source_structure=parent, scaling_matrix=transform,
    )
    candidate = build_supercell_candidate(request)
    return candidate.model_dump(mode="json"), {
        "path": str(path), "source_sha256": digest, "parent_pbc": flags,
        "scaling_matrix": matrix, "output_sha256": candidate.output_sha256,
    }


def recommendation_source(arguments: JsonDict) -> tuple[JsonDict, JsonDict]:
    if any(key in arguments for key in ("candidate_manifest_path", "candidate_batch", "modeling_candidate")):
        raise ValueError("supercell_source_conflict")
    request = arguments.copy()
    source = Path(request["workdir"]).absolute() / request.pop("structure_path", "POSCAR")
    candidate, recipe = expand(
        source, request.pop("supercell_matrix"), request.pop("periodic_boundary_flags", None),
        request.pop("expected_structure_sha256", None),
    )
    return dict(request, modeling_candidate=candidate), recipe


def replay(arguments: JsonDict) -> tuple[JsonDict, JsonDict]:
    from servers.vasp_recommendations import _modeling_candidate

    if (
        any(key in arguments for key in ("poscar_content", "poscar_path", "adsorption_batch", "expected_batch_sha256"))
        or not arguments.get("expected_structure_sha256")
    ):
        raise ValueError("supercell_requires_single_pinned_source")
    request = arguments.copy()
    receipt = request.pop("supercell_source")
    candidate, actual = expand(
        Path(receipt["path"]), receipt["scaling_matrix"], receipt["parent_pbc"], receipt["source_sha256"],
    )
    if actual != receipt:
        raise ValueError("supercell_snapshot_changed")
    content, _, settings = _modeling_candidate(dict(request, modeling_candidate=candidate))
    if request.get("periodic_boundary_flags") != settings["periodic_boundary_flags"]:
        raise ValueError("supercell_periodic_boundary_flags_conflict")
    return dict(request, poscar_content=content.decode()), actual
