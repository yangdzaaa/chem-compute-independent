"""Bind adsorption endpoint diagnostics to generated atom maps and original files."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from io import StringIO
from pathlib import Path

from chem_mcp_shared import JsonDict

from servers.structure_poscar import _parse_poscar_bytes
from servers.structure_source_artifacts import stable_json_hash

from .structure_surface_identity import complete_source_indices, placement_frame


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


def _directed_site(candidate: JsonDict, source: JsonDict, mapping: list[int]) -> JsonDict | None:
    """Reconstruct the original anchor in source order, before any endpoint motion."""
    import numpy as np

    receipt = candidate["builder_receipt"]
    params = receipt["operation_parameters"]
    placement = params.get("placement")
    pose = candidate.get("placement")
    if placement is None and pose is None:
        return None
    if not isinstance(placement, dict) or not isinstance(pose, dict):
        raise ValueError("candidate_placement_missing")
    rows = candidate["atom_identity_map"]
    substrate, adsorbate = (
        [
            r["poscar_index"]
            for r in sorted(
                (r for r in rows if r["role"] == role), key=lambda r: r["source_atom_index"]
            )
        ]
        for role in ("substrate", "adsorbate")
    )
    sites = placement["site_indices"]
    vacancy = {}
    if "vacancy" in placement:
        record = placement["vacancy"]
        parent_indices = record["bare_to_parent_indices"]
        removed = record["parent_site_index"]
        payload = dict(operation=receipt["operation"], parents=receipt["parent_refs"],
                       output=receipt["output_hash"], parameters=params)
        if (sites != [] or pose.get("vacancy") != record or len(parent_indices) != len(substrate)
                or any(type(i) is not int for i in [*parent_indices, removed])
                or sorted([*parent_indices, removed]) != list(range(len(substrate) + 1))
                or receipt["builder_receipt_id"] != "structure-builder-receipt:" + stable_json_hash(payload)[:16]):
            raise ValueError("candidate_vacancy_mapping_mismatch")
        vacancy["vacancy"] = dict(record, substrate_indices_in_bare_order=[mapping[i] for i in substrate])

    index = placement["molecule_index"]
    if (
        params != candidate["lineage"]["operation_parameters"]
        or type(index) is not int
        or not 0 <= index < len(adsorbate)
        or not (vacancy or 1 <= len(sites) <= 4)
        or len(set(sites)) != len(sites)
        or any(type(i) is not int or not 0 <= i < len(substrate) for i in sites)
        or params["site_type"] != {0: "vacancy", 1: "top", 2: "bridge", 3: "hollow", 4: "hollow"}[len(sites)]
        or candidate["site_type"] != params["site_type"]
        or pose["height_reference"] != "binding_atom_above_site_centroid"
        or type(pose["index_base"]) is not int
        or pose["index_base"] != 0
        or pose["source_site_indices"] != sites
        or any(type(i) is not int for i in pose["source_site_indices"])
        or type(pose["binding_poscar_index"]) is not int
        or pose["binding_poscar_index"] != adsorbate[index]
        or type(pose["orientation"]["molecule_index"]) is not int
        or pose["orientation"]["molecule_index"] != index
        or pose["orientation"]["molecule_axis"] != placement["molecule_axis"]
        or pose["height_angstrom"] != params["height"]
    ):
        raise ValueError("candidate_placement_mapping_mismatch")
    frame = placement_frame(
        [source["cartesian"][i] for i in substrate],
        source["lattice"],
        placement,
        params["height"],
        candidate["surface_layer_analysis"]["slab_projection_origin_angstrom"],
    )
    normal, anchor = frame["surface_normal"], frame["site_centroid"]
    local = {}
    if "local_frame" in placement or "local_frame" in pose:
        saved = pose.get("local_frame")
        if (
            "local_frame" not in placement
            or not isinstance(saved, dict)
            or saved.keys() != frame.keys()
            or any(
                np.shape(saved[k]) != (3,) or not np.allclose(saved[k], v, atol=1e-7, rtol=0)
                for k, v in frame.items()
            )
        ):
            raise ValueError("candidate_placement_local_frame_mismatch")
        local = dict(
            reference_local_frame=frame,
            frame_indices=[
                mapping[substrate[i]] for i in placement["local_frame"]["frame_indices"]
            ],
        )
    orientation = pose["orientation"]
    if "azimuth_angles_deg" in placement or "azimuth_degrees" in orientation:
        if (
            not local or placement["direction"] != "surface_normal"
            or orientation.get("mode") != "local_site.v1"
            or orientation.get("molecule_tangent") != placement["molecule_tangent"]
            or placement.get("azimuth_angles_deg") != [orientation["azimuth_degrees"]]
        ):
            raise ValueError("candidate_placement_azimuth_mismatch")
        local["reference_azimuth_degrees"] = orientation["azimuth_degrees"]
    target = np.asarray(anchor) + np.asarray(normal) * params["height"]
    direction = placement["direction"]
    for field, reported, expected in (
        (
            "direction",
            pose["orientation"]["direction"],
            normal if direction == "surface_normal" else direction,
        ),
        ("centroid", pose["site_centroid_angstrom"], anchor),
        ("binding", pose["binding_position_angstrom"], target),
        ("geometry", source["cartesian"][adsorbate[index]], target),
    ):
        if np.shape(reported) != (3,) or not np.allclose(reported, expected, atol=1e-7, rtol=0):
            raise ValueError("candidate_placement_mismatch:" + field)
    return {
        **local, **vacancy,
        "bare_sha256": receipt["parent_refs"][0],
        "adsorbate_sha256": receipt["parent_refs"][1],
        "site_type": params["site_type"],
        "index_base": 0,
        "binding_index": mapping[adsorbate[index]],
        "substrate_indices": [mapping[substrate[i]] for i in sites],
        "reference_site_centroid_angstrom": anchor,
        "reference_binding_position_angstrom": target.tolist(),
    }


def _site_motion(
    source: JsonDict, structure: JsonDict, mapping: list[int], site: JsonDict
) -> JsonDict:
    """Separate site drift from binding-atom slip in a common periodic cell."""
    import numpy as np
    from chem_compute_core.project_structure_surface import local_displacements, surface_frame

    cell = source["lattice"]
    if not np.allclose(cell, structure["lattice"], atol=1e-7, rtol=0):
        return {"status": "unavailable", "reason": "cell_changed"}
    if "vacancy" in site:
        return {"status": "unavailable", "reason": "removed_site_has_no_substrate_atom_to_track"}
    indices = site["substrate_indices"] + [site["binding_index"]]
    reference = np.asarray(source["cartesian"])[np.argsort(mapping)]
    shifts = np.asarray(structure["cartesian"])[indices] - reference[indices]
    periodic = [True] * 3
    try:
        # Choose a common image around the first site atom. Wrapped
        # translations of a whole bridge must not look like deformation.
        drift = local_displacements(shifts[:1], cell, periodic)[0]
        relative = local_displacements(shifts - shifts[0], cell, periodic)
        center = relative[:-1].mean(axis=0)
        slip = local_displacements([relative[-1] - center], cell, periodic)[0]
    except ValueError as exc:
        return {"status": "unavailable", "reason": str(exc)}
    normal = np.asarray(
        site.get("reference_local_frame", {}).get("surface_normal", surface_frame(cell)[0])
    )
    height = float(slip @ normal)
    return {
        "status": "measured",
        "scope": "endpoint_displacement_only",
        "anchor_displacement_angstrom": (drift + center).tolist(),
        "anchor_max_motion_about_center_angstrom": float(
            np.max(np.linalg.norm(relative[:-1] - center, axis=1))
        ),
        "binding_relative_displacement_angstrom": slip.tolist(),
        "height_change_angstrom": height,
        "tangential_slip_angstrom": float(np.linalg.norm(slip - height * normal)),
    }


def _local_heights(structure: JsonDict, site: JsonDict, guest: list[int]) -> JsonDict:
    """Use the original facet normal, following the motion of its binding site."""
    import numpy as np
    from ase.data import atomic_masses, atomic_numbers
    from chem_compute_core.project_structure_surface import local_displacements

    frame = site["reference_local_frame"]
    motion = site.get("motion")
    if motion and motion["status"] != "measured":
        return {"status": "unavailable", "reason": motion["reason"]}
    center = np.asarray(frame["site_centroid"])
    if motion:
        center += motion["anchor_displacement_angstrom"]
    try:
        xyz = np.asarray(structure["cartesian"])[guest]
        anchor = xyz[guest.index(site["binding_index"])]
        cell = structure["lattice"]
        offsets = local_displacements(xyz - anchor, cell, [True] * 3)
        offsets += local_displacements([anchor - center], cell, [True] * 3)[0]
    except ValueError as exc:
        return {"status": "unavailable", "reason": str(exc)}
    heights = offsets @ frame["surface_normal"]
    weights = [atomic_masses[atomic_numbers[structure["atom_symbols"][i]]] for i in guest]
    return {
        "status": "measured",
        "basis": "reference_facet_normal_at_current_site",
        "min_height_angstrom": float(heights.min()),
        "binding_height_angstrom": float(heights[guest.index(site["binding_index"])]),
        "center_of_mass_height_angstrom": float(np.average(heights, weights=weights)),
    }


def _mapped_adsorbate(candidate: JsonDict, mapping: list[int]) -> JsonDict | None:
    """Compose the molecular row order with both POSCAR and endpoint permutations."""
    rows = sorted(
        (r for r in candidate["atom_identity_map"] if r["role"] == "adsorbate"),
        key=lambda r: r["source_atom_index"],
    )
    record = candidate.get("adsorbate_record")
    params = candidate["builder_receipt"]["operation_parameters"]
    if (
        record is None
        and "adsorbate_record_sha256" not in params
        and not any("source_record_sha256" in r for r in rows)
    ):
        return None  # Existing manifests carry only the original input row mapping.
    digest = stable_json_hash(record)
    if (
        not isinstance(record, dict)
        or params.get("adsorbate_record_sha256") != digest
        or params != candidate["lineage"]["operation_parameters"]
        or params.get("adsorbate_frame") != record["frame_index"]
        or any(
            r.get("source_record_sha256") != digest
            or r.get("source_frame") != record["frame_index"]
            or r["source_sha256"] != record["source_sha256"]
            for r in rows
        )
    ):
        raise ValueError("candidate_adsorbate_record_mismatch")
    targets = [mapping[r["poscar_index"]] for r in rows]

    def target(index: int) -> int:
        if type(index) is not int or not 0 <= index < len(targets):
            raise ValueError("candidate_adsorbate_record_index_invalid")
        return targets[index]

    result = {
        "frame_index": record["frame_index"],
        "source_sha256": record["source_sha256"],
        "source_to_target": targets,
        "record_sha256": digest,
        "donor_indices": None
        if record.get("donor_idx0") is None
        else [target(i) for i in record["donor_idx0"]],
    }
    if "declared_bonds" in record:
        result["declared_bond_pairs"] = [
            [target(b["source_index_i"]), target(b["source_index_j"])]
            for b in record["declared_bonds"]
        ]
        result["declared_bonds"] = [
            {
                "indices": pair,
                "bond_type": bond["bond_type"],
                "bond_order": bond["bond_order"],
                "stereo": bond["stereo"],
                "stereo_atoms": [target(i) for i in bond["stereo_atoms"]],
            }
            for pair, bond in zip(
                result["declared_bond_pairs"], record["declared_bonds"], strict=True
            )
        ]
    for key in ("charge", "spin_multiplicity", "sd_spin"):
        if key in record:
            result[key] = record[key]
    if parent := record.get("declared_parent"):
        result["declared_parent"] = {
            **parent,
            "target_rows": [
                {"target_index": i, "parent_index": j}
                for i, j in zip(targets, parent["output_to_source"], strict=True)
            ],
        }
    if props := record.get("atom_properties"):
        if len(props) != len(targets):
            raise ValueError("candidate_adsorbate_record_index_invalid")
        if "declared_bonds" in record and all("atom_map_number" in p for p in props):
            # CTAB map numbers can be sparse and are not coordinate row indices.
            # Chiral tags refer to the input graph's neighbour order.
            fields = (
                "atom_map_number",
                "isotope",
                "formal_charge",
                "radical_electrons",
                "chiral_tag",
            )
            result["source_ctab_atoms"] = [
                {
                    "source_index": i,
                    "target_index": targets[i],
                    **{key: prop[key] for key in fields if key in prop},
                }
                for i, prop in enumerate(props)
            ]
        if all("atom_id" in p for p in props):
            result["source_atom_ids"] = [p["atom_id"] for p in props]
        if all("parent_source_index" in p for p in props):
            result["parent_source_indices"] = [p["parent_source_index"] for p in props]
        if all("id" in p for p in props):
            result["source_ids"] = [p["id"] for p in props]
    return result


def bind_candidate(arguments: JsonDict, structure: JsonDict, reference: bytes | None) -> JsonDict:
    """Resolve roles by source digest, never by guessing from element names."""
    source = _parse_poscar_bytes(reference) if reference is not None else structure
    digest = "sha256:" + source["source_poscar_sha256"]
    manifest_bytes = Path(arguments["candidate_manifest_path"]).read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("identity_schema") != "chem_compute.atom_identity_map.v1":
        raise ValueError("candidate_identity_schema_mismatch")
    candidates = [
        (index, row)
        for index, row in enumerate(manifest["candidates"])
        if row["constraint_verification"]["poscar_sha256"] == digest
    ]
    if len(candidates) != 1:
        raise ValueError("candidate_manifest_requires_unique_poscar_match")
    manifest_index, candidate = candidates[0]
    # A copied POSCAR may match by content, but a registered path cannot
    # silently switch to a sibling's map. Never open paths from the manifest.
    supplied = arguments["reference"]["path"] if reference is not None else arguments.get("structure_path")
    if supplied is not None:
        source_path = os.path.abspath(supplied)
        for row in manifest["candidates"]:
            if row is candidate:
                continue
            for path in (row.get("path"), row.get("builder_receipt", {}).get("output_path")):
                if isinstance(path, str) and path and os.path.abspath(path) == source_path:
                    raise ValueError("candidate_manifest_path_digest_conflict")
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
    result = dict(
        arguments, _candidate_map_sha256=checksum, _manifest_index=manifest_index,
        _candidate_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
    )
    record = _mapped_adsorbate(candidate,mapping)
    if record:
        if (
            candidate.get("potcar_order") != source["symbols"]
            or candidate.get("species_counts") != source["counts"]
        ):
            raise ValueError("candidate_species_blocks_mismatch")
        result["_mapped_adsorbate"] = record
        if arguments.get("adsorbate_bond_pairs") is None and "declared_bond_pairs" in record:
            result["adsorbate_bond_pairs"] = record["declared_bond_pairs"]
    site = _directed_site(candidate, source, mapping)
    if site and reference is not None:
        site["motion"] = _site_motion(source, structure, mapping, site)
    if site and "reference_local_frame" in site:
        site["local_heights"] = _local_heights(structure, site, roles["adsorbate"])
    result["_directed_site"] = site
    for key, expected in (
        ("adsorbate_indices", roles["adsorbate"]),
        ("slab_indices", roles["substrate"]),
        ("fixed_layer_indices", fixed),
    ):
        if arguments.get(key) is not None and sorted(arguments[key]) != sorted(expected):
            raise ValueError("candidate_group_mismatch:" + key)
        # Coordinates supplied for fit_recheck use the caller's adsorbate order.
        if key != "adsorbate_indices" or arguments.get(key) is None:
            result[key] = expected
    return result


def _constraint_changes(aligned: str, geometry: bytes, mapping: list[int], blockers: list[str]):
    """Explain existing geometry blockers in reference and endpoint POSCAR numbering."""
    import numpy as np
    from ase.geometry import find_mic
    from ase.io import read
    from chem_compute_vasp.calculation_analysis import _geometry_tolerance
    from chem_compute_vasp.force_metrics import poscar_mask_text

    current = geometry.decode()
    before = np.asarray(poscar_mask_text(aligned, project_lattice=True))
    after = np.asarray(poscar_mask_text(current, project_lattice=True))
    moved = np.zeros_like(before)
    if "frozen_parent_coordinates_changed" in blockers:
        # Match compare_geometry_text: discard free Direct components *before*
        # taking periodic images, including in non-orthogonal simulation cells.
        start = read(StringIO(aligned), format="vasp")
        end = read(StringIO(current), format="vasp")
        delta = end.get_scaled_positions(wrap=False) - start.get_scaled_positions(wrap=False)
        tolerance = _geometry_tolerance({}, "frozen_tolerance_ang")
        for axes in np.unique(~before, axis=0):
            if axes.any():
                rows = np.flatnonzero(np.all(~before == axes, axis=1))
                _, distances = find_mic((delta[rows] * axes) @ end.cell.array, end.cell, pbc=axes)
                changed = rows[distances > tolerance]
                offset = delta[changed] - np.rint(delta[changed])
                moved[changed] = axes & (np.abs(offset) > 1e-12)

    def axis_names(flags):
        return [axis for axis, flag in zip("abc", flags, strict=True) if flag]

    return [
        {
            "reference_row_1based": i + 1,
            "target_row_1based": j + 1,
            "released_direct_axes": axis_names(~before[j] & after[j]),
            "newly_frozen_direct_axes": axis_names(before[j] & ~after[j]),
            "moved_frozen_direct_axes": axis_names(moved[j]),
        }
        for i, j in enumerate(mapping)
        if moved[j].any() or not np.array_equal(before[j], after[j])
    ]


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
    # Trajectory events check short pairs after each step, not in the reference.
    # A resolved initial clash need not change the observed contact graph.
    events = ["initial_short"] if comparison["initial"]["short"] else []
    for event in comparison["events"]:
        events.extend(event["changes"])
        for i, j in (*event["broken"], *event["formed"]):
            events.append(f"chemical_bond_changed:{i + 1}:{j + 1}")
            for h, owner in ((i, j), (j, i)):
                if structure["atom_symbols"][h] == "H" and structure["atom_symbols"][owner] != "H":
                    events.append(f"hydrogen_owner_changed:{h + 1}")
    changed = comparison["identity"] == "changed"
    known = comparison["identity"] == "graph_preserved"
    components: JsonDict = {}
    for stage in ("initial", "final"):
        groups = comparison[stage]["component_indices"]
        components[stage] = None if groups is None else [
            {
                "target_indices": group,
                "element_counts": dict(Counter(structure["atom_symbols"][i] for i in group)),
            }
            for group in groups
        ]
        for reason in ("lost_contacts", "unexpected_contacts", "uncontacted_fragments"):
            if comparison[stage].get(reason):
                events.append(f"{stage}_{reason}")
    if (
        changed
        or set(events) - {"bond_evidence_gap"}
        or motion["blockers"]
        or comparison["endpoint_contact_state"] == "no_contact"
    ):
        retain = False
    elif (
        known
        and comparison["contact_history_complete"]
        and comparison["initial"]["contacts"]
        and not comparison["final"].get("fragment_partition_missing")
        and not any(comparison[stage].get("interfragment_bond_candidates") for stage in ("initial", "final"))
    ):
        retain = True
    else:
        retain = None
    result = dict(
        reference_sha256=hashlib.sha256(reference).hexdigest(),
        source_poscar_sha256=structure["source_poscar_sha256"],
        original_species_status="changed"
        if changed
        else "declared_checks_passed"
        if known
        else "not_evaluated",
        retain_original_label=retain,
        mapped_components=components,
        events=list(dict.fromkeys(events)),
        frozen_max_displacement_ang=motion.get("frozen_max_displacement_ang"),
        geometry_blockers=motion["blockers"],
        evidence_ceiling="mapped_geometry_only",
    )
    if {"frozen_parent_coordinates_changed", "selective_dynamics_mask_changed"}.intersection(motion["blockers"]):
        result["constraint_changes"] = _constraint_changes(original, geometry, mapping, motion["blockers"])
    return result
