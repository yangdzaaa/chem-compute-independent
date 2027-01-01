"""Read-only handoff from a selected local defect builder receipt to VASP."""

from __future__ import annotations

from pathlib import Path

from chem_mcp_shared import JsonDict

from servers.authorization import assert_no_reparse_path
from servers.structure_poscar import (
    _parse_poscar_bytes,
    normalize_structure_order,
    remove_atom,
    replace_atom,
)
from servers.structure_source_artifacts import stable_json_hash


def _local_file(path: Path) -> Path:
    if ".." in path.parts:
        raise ValueError("defect_source_invalid_path")
    assert_no_reparse_path(Path(path.anchor), path)
    if not path.is_file() or path.stat().st_size > 8_000_000:
        raise ValueError("defect_source_missing_or_oversized")
    return path


def select(arguments: JsonDict) -> JsonDict:
    if any(key in arguments for key in (
        "structure_path", "expected_structure_sha256", "candidate_manifest_path", "modeling_candidate",
        "supercell_matrix", "candidate_batch", "fixed_layer_count", "slab_indices", "adsorbate_indices",
    )):
        raise ValueError("defect_source_selection_conflict")
    receipt = arguments["defect_source"]["builder_receipt"]
    if receipt["operation"] != "build_defect_candidate" or receipt["tool_backend"] != "chem-structure.local-builder":
        raise ValueError("defect_requires_local_builder_receipt")
    path = _local_file(Path(receipt["output_path"]).absolute())
    return dict(arguments, structure_path=str(path),
                expected_structure_sha256=receipt["output_hash"].removeprefix("sha256:"))


def bind(root: Path, source: JsonDict, content: bytes) -> JsonDict:
    """Replay the edit and element grouping on the verified parent, without writing."""
    import numpy as np

    receipt = source["builder_receipt"]
    params = receipt["operation_parameters"]
    kind = params["defect_type"]
    if kind not in ("substitution", "substitutional", "dopant", "vacancy"):
        raise ValueError("defect_receipt_requires_substitution_or_vacancy")
    path = _local_file(root / source["parent_path"])
    parent = _parse_poscar_bytes(path.read_bytes(), allow_velocity_block=path.name.upper() == "CONTCAR")
    parents = ["sha256:" + parent["source_poscar_sha256"]]
    if parents != receipt["parent_refs"]:
        raise ValueError("defect_parent_identity_changed")
    actual = _parse_poscar_bytes(content)
    payload = {"operation": receipt["operation"], "parents": parents,
               "output": "sha256:" + actual["source_poscar_sha256"], "parameters": params}
    if (receipt["output_hash"] != payload["output"]
            or receipt["builder_receipt_id"] != "structure-builder-receipt:" + stable_json_hash(payload)[:16]):
        raise ValueError("defect_builder_receipt_mismatch")
    site = params["site_index"]
    rows = list(range(len(parent["atom_symbols"])))
    if type(site) is not int or not 0 <= site < len(rows):
        raise ValueError("defect_invalid_parent_site")
    target = parent["atom_symbols"][site]
    if kind == "vacancy":
        removed_position = parent["cartesian"][site]
        remove_atom(parent, site)
        rows.pop(site)
    else:
        replace_atom(parent, site, params["dopant_symbol"])
    expected = normalize_structure_order(parent)
    if (any(expected[k] != actual[k] for k in ("symbols", "counts", "selective_flags"))
            or any(not np.allclose(expected[k], actual[k], rtol=1e-9, atol=1e-8)
                   for k in ("lattice", "cartesian"))):
        raise ValueError("defect_candidate_parent_geometry_or_flags_mismatch")
    mapping = [rows[i] for i in expected["source_indices"]]
    return {
        "operation": receipt["operation"], "builder_receipt_id": receipt["builder_receipt_id"],
        "source_structure_ref": str(path), "parent_sha256": parent["source_poscar_sha256"],
        **({"removed_position_angstrom": removed_position} if kind == "vacancy" else {}),
        "source_indices": mapping, "atom_order": "builder_output_to_parent_zero_based",
        "species_order": actual["symbols"], "source_run_verified": False,
        "defect": {"kind": kind, "site_index": site, "target_species": target,
                   "output_index": None if kind == "vacancy" else mapping.index(site),
                   "substitute_species": params.get("dopant_symbol")},
    }
