"""Bind adsorption endpoint diagnostics to generated atom maps and original files."""

from __future__ import annotations

import hashlib
import json
from io import StringIO
from pathlib import Path

from chem_mcp_shared import JsonDict

from servers.structure_poscar import _parse_poscar_bytes
from servers.structure_source_artifacts import stable_json_hash

from .structure_surface_identity import complete_source_indices


def _check_candidate_lineage(candidate: JsonDict, digest: str, masks: list[list[bool]]) -> None:
    """Verify the builder's independent role, parent and constraint declarations."""
    receipt = candidate["builder_receipt"]
    parents = receipt["parent_refs"]
    verified = candidate["constraint_verification"]
    if (
        receipt["operation"] != "build_adsorption_candidate"
        or receipt["output_hash"] != digest
        or len(parents) != 2
        or parents != candidate["lineage"]["parent_refs"]
        or verified["atom_count"] != len(masks)
        or verified["blockers"]
        or verified["checks"].get("selective_dynamics_roundtrip") != "pass"
        or any(value != "pass" for value in verified["checks"].values())
    ):
        raise ValueError("candidate_lineage_mismatch")
    rows = candidate["atom_identity_map"]
    for role, name, parent in (
        ("substrate", "slab", parents[0]),
        ("adsorbate", "adsorbate", parents[1]),
    ):
        group = [row for row in rows if row["role"] == role]
        if (
            not complete_source_indices(group)
            or candidate[role + "_indices"] != [row["poscar_index"] for row in group]
            or any(
                row["source_name"] != name
                or row["source_sha256"] != parent
                or row["source_element"] != row["element"]
                for row in group
            )
        ):
            raise ValueError("candidate_parent_mapping_mismatch")
    constrained = [i for i, flags in enumerate(masks) if not all(flags)]
    if (
        candidate["fixed_atom_indices"] != constrained
        or verified["fixed_atom_indices"] != constrained
        or candidate["fully_fixed_atom_indices"] != [i for i in constrained if not any(masks[i])]
        or candidate["partially_fixed_atom_indices"] != [i for i in constrained if any(masks[i])]
        or set(constrained).intersection(candidate["adsorbate_indices"])
    ):
        raise ValueError("candidate_constraint_summary_mismatch")


def bind_candidate(arguments: JsonDict, structure: JsonDict, reference: bytes | None) -> JsonDict:
    """Resolve roles by source digest, never by guessing from element names."""
    source = _parse_poscar_bytes(reference) if reference is not None else structure
    digest = "sha256:" + source["source_poscar_sha256"]
    manifest = json.loads(Path(arguments["candidate_manifest_path"]).read_bytes())
    if manifest.get("identity_schema") != "chem_compute.atom_identity_map.v1":
        raise ValueError("candidate_identity_schema_mismatch")
    candidates = [
        row
        for row in manifest["candidates"]
        if row["constraint_verification"]["poscar_sha256"] == digest
    ]
    if len(candidates) != 1:
        raise ValueError("candidate_manifest_requires_unique_poscar_match")
    candidate = candidates[0]
    verified = candidate["constraint_verification"]
    rows = candidate["atom_identity_map"]
    checksum = stable_json_hash({"poscar_sha256": digest, "atom_identity_map": rows})
    if (
        verified["status"] != "verified"
        or checksum != candidate["atom_identity_map_sha256"]
        or checksum != verified["atom_identity_map_sha256"]
    ):
        raise ValueError("candidate_atom_map_unverified")
    size = len(structure["atom_symbols"])
    request = arguments.get("reference")
    if request is None:
        mapping = list(range(size))
    elif request.get("clean_slab"):
        raise ValueError("candidate_requires_full_reference")
    else:
        mapping = request["target_indices"]
    if (
        len(rows) != size
        or len(source["atom_symbols"]) != size
        or any(type(i) is not int for i in mapping)
        or sorted(mapping) != list(range(size))
    ):
        raise ValueError("candidate_atom_mapping_incomplete")
    roles: dict[str, list[int]] = {"adsorbate": [], "substrate": []}
    fixed = []
    masks = source["selective_flags"] or [[True] * 3] * size
    _check_candidate_lineage(candidate, digest, masks)
    for i, row in enumerate(rows):
        j = mapping[i]
        if (
            type(row["poscar_index"]) is not int
            or row["poscar_index"] != i
            or row["role"] not in roles
            or row["element"] != source["atom_symbols"][i]
            or row["element"] != structure["atom_symbols"][j]
            or row["selective_dynamics"] != ["T" if flag else "F" for flag in masks[i]]
        ):
            raise ValueError("candidate_atom_identity_mismatch")
        roles[row["role"]].append(j)
        if not any(masks[i]):
            fixed.append(j)
    result = dict(arguments, _candidate_map_sha256=checksum)
    for key, expected in (
        ("adsorbate_indices", roles["adsorbate"]),
        ("slab_indices", roles["substrate"]),
        ("fixed_layer_indices", fixed),
    ):
        if arguments.get(key) is not None and sorted(arguments[key]) != sorted(expected):
            raise ValueError("candidate_group_mismatch:" + key)
        result[key] = expected
    return result


def classify_endpoint(
    comparison: JsonDict, reference: bytes, geometry: bytes, structure: JsonDict
) -> JsonDict:
    """Keep molecular connectivity separate from eligibility for the original adsorption label."""
    from chem_compute_vasp.calculation_analysis import compare_geometry_text

    mapping = comparison["target_indices"]
    original = reference.decode()
    if mapping != list(range(len(mapping))):
        # Align the reference rows (including Direct masks) before the existing VASP motion check.
        import numpy as np
        from ase.io import read, write

        stream = StringIO()
        write(stream, read(StringIO(original), format="vasp")[np.argsort(mapping)], format="vasp")
        original = stream.getvalue()
    motion = compare_geometry_text(original, geometry.decode(), {})
    events = []
    for event in comparison["events"]:
        events.extend(event["changes"])
        for i, j in event["broken"]:
            events.append(f"chemical_bond_changed:{i + 1}:{j + 1}")
            for h, owner in ((i, j), (j, i)):
                if structure["atom_symbols"][h] == "H" and structure["atom_symbols"][owner] != "H":
                    events.append(f"hydrogen_owner_changed:{h + 1}")
    changed = comparison["identity"] == "changed"
    known = comparison["identity"] == "graph_preserved"
    if (
        changed
        or set(events) - {"bond_evidence_gap"}
        or motion["blockers"]
        or comparison["endpoint_contact_state"] == "no_contact"
    ):
        retain = False
    elif known and comparison["contact_history_complete"] and comparison["initial"]["contacts"]:
        retain = True
    else:
        retain = None
    return dict(
        reference_sha256=hashlib.sha256(reference).hexdigest(),
        source_poscar_sha256=structure["source_poscar_sha256"],
        original_species_status="changed"
        if changed
        else "declared_checks_passed"
        if known
        else "not_evaluated",
        retain_original_label=retain,
        events=list(dict.fromkeys(events)),
        frozen_max_displacement_ang=motion.get("frozen_max_displacement_ang"),
        geometry_blockers=motion["blockers"],
        evidence_ceiling="mapped_geometry_only",
    )
