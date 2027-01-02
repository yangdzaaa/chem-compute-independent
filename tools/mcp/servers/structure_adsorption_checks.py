"""Adsorption preflight and existing geometry evidence checks."""

from __future__ import annotations

import hashlib
import math
import re
import tempfile
from collections import Counter
from io import StringIO
from pathlib import Path

from chem_compute_core.file_output import write_new_bytes
from chem_mcp_shared import (
    JsonDict,
    fetch_remote_file_snapshot,
    is_remote_sensitive_content_name,
    is_safe_remote_snapshot_basename,
    normalize_remote_target,
)

from servers.structure_adsorption_endpoints import bind_candidate, classify_endpoint
from servers.structure_geometry import (
    adsorption_height_summary,
    adsorption_key_bond_lengths,
    adsorption_measurement_frame,
    adsorption_periodic_representation,
    adsorption_vertical_layout,
    min_lateral_image_distance,
    nearest_adsorbate_slab_distance,
    selective_dynamics_summary,
)
from servers.structure_poscar import (
    _parse_poscar_bytes,
    parse_poscar,
    parse_potcar_symbols,
    strip_poscar_velocity_block,
)
from servers.structure_selective import (
    audit_selective_dynamics_policy,
    normalize_selective_dynamics_policy,
)
from servers.structure_source_artifacts import stable_json_hash


def _substrate_permutation(initial, target, mapping, slab):
    """Flag a second, site-preserving bijection, never substitute it for atom identity."""
    import numpy as np
    from ase.geometry import find_mic

    # Match trajectory's absolute cell precision. Do not infer correspondence
    # by proximity on a deformed slab or fit a symmetry/translation to it.
    tol = 1e-8
    if not np.allclose(initial.cell, target.cell, rtol=0, atol=tol):
        return []
    rows = [i for i, j in enumerate(mapping) if j in slab]
    sites = np.asarray([mapping[i] for i in rows])
    _, distances = find_mic(initial.positions[rows] - target.positions[sites], target.cell)
    changed = np.flatnonzero(distances > tol)
    if len(changed) < 2:
        return []
    alternatives = []
    for k in changed:
        i = rows[k]
        _, d = find_mic(target.positions[sites] - initial.positions[i], target.cell)
        matches = sites[(d <= tol) & (target.numbers[sites] == initial.numbers[i])]
        if len(matches) != 1:
            return []
        alternatives.append(int(matches[0]))
    if sorted(alternatives) != sorted(sites[changed]):
        return []
    return [
        dict(reference_index=rows[k], declared_target=mapping[rows[k]], coincident_target=other)
        for k, other in zip(changed, alternatives, strict=True)
    ]


def _validate_contacts(policy: JsonDict, slab: set[int]) -> None:
    count = policy.get("molecule_count", 1)
    if type(count) is not int or not 1 <= count <= len(policy["adsorbate_indices"]):
        raise ValueError("inconsistent_molecule_count")
    pairs = policy.get("required_contacts", [])
    if not isinstance(pairs, list):
        raise ValueError("invalid_required_contacts")
    seen = set()
    for pair in pairs:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(type(i) is not int for i in pair)
            or pair[0] not in policy["adsorbate_indices"]
            or pair[1] not in slab
            or tuple(pair) in seen
        ):
            raise ValueError("invalid_required_contacts")
        seen.add(tuple(pair))
    n = len(slab) + len(policy["adsorbate_indices"])
    for name in ("ranges", "pair_ranges"):
        for key, bounds in policy.get(name, {}).items():
            if (
                not isinstance(bounds, (list, tuple))
                or len(bounds) != 2
                or any(type(v) not in (float, int) or not math.isfinite(v) for v in bounds)
                or not 0 <= bounds[0] < bounds[1]
            ):
                raise ValueError("invalid_normalized_pair_range")
            if name == "pair_ranges":
                match = re.fullmatch(r"(0|[1-9][0-9]*)-([1-9][0-9]*)", key)
                if not match or not int(match[1]) < int(match[2]) < n:
                    raise ValueError("pair_ranges_require_sorted_zero_based_indices")


def _contact_evidence(detail: JsonDict, policy: JsonDict) -> None:
    """Compare to the declared pose separately from any reference-derived edges."""
    required = policy.get("required_contacts", [])
    if required:
        # compare_reference also tracks the reference's observed contacts. An
        # accidental contact already in that geometry is still unexpected.
        detail["unexpected_contacts"] = [
            pair for pair in detail["contacts"] if pair not in required
        ]
        detail["unresolved_contacts"] = [
            pair
            for pair in required
            if pair not in detail["contacts"] and pair not in detail["lost_contacts"]
        ]
        detail["declared_contacts"] = required
    if policy.get("molecule_count", 1) > 1 and "fragments" not in policy:
        # A count gives a density but does not define independent binding groups.
        detail["fragment_partition_missing"] = True
        detail["fragment_contacts"] = []
        return
    if len(detail["fragment_contacts"]) > 1:
        # The normalized pair ranges can connect two declared molecules even
        # when both bind to the slab and neither has an anomalously short pair.
        owner = {i: k for k, group in enumerate(detail["fragment_contacts"]) for i in group["indices"]}
        detail["interfragment_bond_candidates"] = [
            [i, j] for i, j in detail["bonds"] if owner[i] != owner[j]
        ]
    for fragment in detail["fragment_contacts"]:
        edges = [pair for pair in detail["contacts"] if pair[0] in fragment["indices"]]
        fragment["anchors"] = sorted({i for i, _ in edges})
        fragment["denticity"] = (
            None if fragment["coordination"] is None else len(fragment["anchors"])
        )
    detail["uncontacted_fragments"] = [
        fragment["indices"]
        for fragment in detail["fragment_contacts"]
        if fragment["coordination"] == 0
    ]


def _endpoint_reference(arguments: JsonDict, atom_count: int) -> JsonDict:
    """Bind by the caller's exact path, before resolving paths or grouping identical geometries."""
    reference = arguments["reference"]
    paths = reference["paths_by_structure"]
    if not arguments.get("candidate_manifest_path") or not isinstance(arguments.get("adsorption"), dict):
        raise ValueError("endpoint_references_require_manifest_and_adsorption")
    if not isinstance(paths, dict) or set(reference) - {"paths_by_structure", "same_order", "target_indices"}:
        raise ValueError("invalid_endpoint_reference_map")
    path = paths.get(arguments["structure_path"])
    if isinstance(path, dict):
        from chem_compute_ml.candidate_eligibility import is_identifier

        if set(reference) != {"paths_by_structure"} or set(path) - {"path", "candidate_id", "target_indices"}:
            raise ValueError("conflicting_endpoint_reference_map")
        if not is_identifier(path.get("candidate_id")):
            raise ValueError("endpoint_reference_requires_candidate_id")
        reference = path
        path = reference.get("path")
    if not isinstance(path, str) or not path.strip():
        raise ValueError("endpoint_reference_path_missing")
    if reference.get("same_order") is True and "target_indices" not in reference:
        mapping = list(range(atom_count))
    elif "same_order" not in reference and isinstance(reference.get("target_indices"), list):
        mapping = reference["target_indices"]
    else:
        raise ValueError("endpoint_reference_requires_same_order_or_target_indices")
    return {"path": path, "target_indices": mapping}


def _initial_frame(reference: bytes, atoms, mapping: list[int], pbc: list[bool]) -> JsonDict:
    """Keep original POSCAR order and images for the aligned-validation initial pin."""
    from chem_compute_ml.aligned_validation import digest

    if not isinstance(pbc, list) or len(pbc) != 3 or not all(type(x) is bool for x in pbc):
        raise ValueError("initial_frame_requires_explicit_pbc")
    parsed = _parse_poscar_bytes(reference, allow_velocity_block=True)
    initial = {
        "geometry": {
            "species": atoms.get_chemical_symbols(),
            "positions_angstrom": atoms.positions.tolist(),
            "cell_angstrom": atoms.cell.tolist(),
            "pbc": pbc,
        },
        "active_mask": parsed["selective_flags"] or [[True] * 3 for _ in atoms],
    }
    # compare_reference checked a full bijection. Validation indexes by DFT (target)
    # row, whereas target_indices indexes by initial row.
    inverse = [0] * len(mapping)
    for start, target in enumerate(mapping):
        inverse[target] = start
    return {
        "initial": {**initial, "mask_basis": "direct"},
        "initial_hash": digest(initial),
        "initial_atom_map": inverse,
    }


def structure_adsorption_preflight(arguments: JsonDict) -> JsonDict:
    structure_path = Path(str(arguments["structure_path"])).resolve()
    source = None
    try:
        source = structure_path.read_bytes()
        geometry = strip_poscar_velocity_block(source) if "adsorption" in arguments else source
        structure = _parse_poscar_bytes(source,allow_velocity_block=geometry!=source)
    except (OSError, ValueError) as exc:
        return {
            "status": "invalid",
            "structure_path": str(structure_path),
            "source_poscar_sha256": hashlib.sha256(source).hexdigest()
            if source is not None
            else None,
            "problems": [str(exc)],
            "warnings": [],
            "can_promote_to_success": False,
        }
    atom_count = len(structure["cartesian"])
    scientific_policy = arguments.get("adsorption_scientific_policy")
    if isinstance(scientific_policy, dict):
        arguments = dict(arguments)
        for field in ("adsorbate_indices", "slab_indices", "fixed_layer_indices"):
            arguments.setdefault(field, scientific_policy.get(field))
        arguments.setdefault("adsorbate_bond_pairs", scientific_policy.get("bond_pairs"))
    reference_bytes = None
    try:
        if "reference" in arguments:
            if "paths_by_structure" in arguments["reference"]:
                arguments = dict(arguments, reference=_endpoint_reference(arguments, atom_count))
            reference_bytes = Path(arguments["reference"]["path"]).read_bytes()
        if "candidate_manifest_path" in arguments:
            arguments = bind_candidate(arguments, structure, reference_bytes)
    except (OSError, KeyError, IndexError, TypeError, AttributeError, ValueError) as exc:
        return {
            "status": "invalid",
            "structure_path": str(structure_path),
            "source_poscar_sha256": structure["source_poscar_sha256"],
            # Preserve the existing batch preview error for a substituted
            # builder POSCAR. A mismatched endpoint reference is distinct.
            "problems": [
                "candidate_batch_manifest_row_mismatch"
                if reference_bytes is None and str(exc) == "candidate_manifest_path_digest_conflict"
                else "adsorption_mapping_invalid:" + str(exc)
            ],
            "warnings": [],
            "can_promote_to_success": False,
        }
    selective_policy = arguments.get("selective_dynamics_policy")
    normalized_policy = None
    if selective_policy is not None:
        normalized_policy, _policy_errors = normalize_selective_dynamics_policy(
            selective_policy, atom_count
        )
    policy_groups = (normalized_policy or {}).get("groups") or []
    policy_adsorbate_indices = [
        index
        for group in policy_groups
        if group["role"] == "adsorbate"
        for index in group["indices"]
    ]
    policy_slab_indices = [
        index
        for group in policy_groups
        if group["role"] != "adsorbate"
        for index in group["indices"]
    ]
    adsorbate_indices = [
        int(index) for index in (arguments.get("adsorbate_indices") or policy_adsorbate_indices)
    ]
    slab_indices = [int(index) for index in (arguments.get("slab_indices") or policy_slab_indices)]
    # VASP audit forwards None for missing options. An explicit zero is a real threshold.
    defaults = {
        "min_adsorbate_height": 0.8,
        "min_adsorbate_slab_distance": 0.8,
        "min_lateral_image_distance": 6.0,
        "min_vacuum_thickness": 12.0,
    }
    thresholds = {
        key: default if arguments.get(key) is None else float(arguments[key])
        for key, default in defaults.items()
    }
    require_selective = bool(arguments.get("require_selective_dynamics") or False)
    fixed_layer_indices = [int(index) for index in arguments.get("fixed_layer_indices") or []]
    problems = [
        f"invalid_{key}"
        for key, value in thresholds.items()
        if not math.isfinite(value) or (key != "min_adsorbate_height" and value < 0)
    ]
    warnings: list[str] = []
    review_reasons: list[str] = []
    if geometry != source:
        review_reasons.append("ionic_velocities_excluded_from_geometry_only")
    if len(adsorbate_indices) != len(set(adsorbate_indices)):
        problems.append("adsorbate_indices_duplicate")
    if len(slab_indices) != len(set(slab_indices)):
        problems.append("slab_indices_duplicate")
    if len(fixed_layer_indices) != len(set(fixed_layer_indices)):
        problems.append("fixed_layer_indices_duplicate")
    bad_indices = [
        index
        for index in adsorbate_indices + slab_indices + fixed_layer_indices
        if index < 0 or index >= atom_count
    ]
    if bad_indices:
        problems.append("atom_index_out_of_range")
    adsorbate_set = set(adsorbate_indices)
    slab_set = set(slab_indices)
    if adsorbate_set & slab_set:
        problems.append("adsorbate_slab_index_overlap")
    if not adsorbate_indices:
        review_reasons.append("adsorbate_indices_required_for_geometry_diagnostics")
    if not slab_indices:
        review_reasons.append("slab_indices_required_for_geometry_diagnostics")
    if problems:
        return {
            "status": "invalid",
            "structure_path": str(structure_path),
            "source_poscar_sha256": structure["source_poscar_sha256"],
            "problems": problems,
            "warnings": warnings,
            "atom_count": atom_count,
        }
    groups_available = bool(adsorbate_indices and slab_indices)
    unassigned_indices = (
        sorted(set(range(atom_count)) - adsorbate_set - slab_set) if groups_available else []
    )
    if groups_available and unassigned_indices:
        problems.append("atom_group_partition_incomplete")
    fixed_layer_set = set(fixed_layer_indices)
    if fixed_layer_set and groups_available and not fixed_layer_set.issubset(slab_set):
        problems.append("fixed_layer_indices_outside_slab")
    measured, vacuum = (
        adsorption_measurement_frame(structure) if groups_available else (structure, None)
    )
    height_summary = (
        adsorption_height_summary(measured, adsorbate_indices, slab_indices)
        if groups_available
        else {"min_height_above_slab": None, "max_slab_z": None, "min_adsorbate_z": None}
    )
    height = height_summary["min_height_above_slab"]
    local = (arguments.get("_directed_site") or {}).get("local_heights")
    if local and "candidate_manifest_path" in arguments:
        height_summary["screening_basis"] = "directed_site.local_heights"
        height = local.get("min_height_angstrom")
        if height is None:
            review_reasons.append("local_site_height_unavailable")
    if height is not None and height < thresholds["min_adsorbate_height"]:
        problems.append("adsorbate_too_close_to_slab")
    nearest_distance = (
        nearest_adsorbate_slab_distance(measured, adsorbate_indices, slab_indices)
        if groups_available
        else None
    )
    if nearest_distance is not None and nearest_distance < thresholds["min_adsorbate_slab_distance"]:
        problems.append("adsorbate_slab_distance_too_short")
    lateral_distance = (
        min_lateral_image_distance(structure, adsorbate_indices) if adsorbate_indices else None
    )
    if lateral_distance is not None and lateral_distance < thresholds["min_lateral_image_distance"]:
        problems.append("adsorbate_periodic_image_too_close")
    if vacuum is not None and vacuum < thresholds["min_vacuum_thickness"]:
        problems.append("slab_vacuum_too_thin")
    selective_summary = selective_dynamics_summary(structure, fixed_layer_indices)
    selective_summary["frozen_direct_axes"] = {
        str(i): [axis for axis, free in enumerate(mask) if not free]
        for i, mask in enumerate(structure["selective_flags"]) if not all(mask)
    }
    constraint_policy = arguments.get("selective_dynamics_policy")
    constraint_audit = None
    if constraint_policy is not None:
        constraint_audit = audit_selective_dynamics_policy(structure, constraint_policy)
        if constraint_audit["status"] != "PASS":
            problems.extend(constraint_audit["blockers"])
        if normalized_policy and (
            set(policy_adsorbate_indices) != adsorbate_set or set(policy_slab_indices) != slab_set
        ):
            problems.append("selective_dynamics_policy_role_mismatch")
        selective_summary["constraint_policy"] = constraint_audit
    if require_selective and not selective_summary["selective_dynamics"]:
        problems.append("selective_dynamics_missing")
    if fixed_layer_indices and selective_summary["unfixed_requested_indices"]:
        problems.append("fixed_layer_indices_not_fixed")
    if (
        arguments.get("fixed_layer_indices") is not None
        and not selective_summary["exact_fixed_mask"]
        and "candidate_manifest_path" not in arguments
    ):
        problems.append("fixed_layer_mask_mismatch")
    periodic_representation = (
        adsorption_periodic_representation(structure, adsorbate_indices)
        if adsorbate_indices
        else {"status": "unavailable", "reason": "explicit_adsorbate_indices_required"}
    )
    if periodic_representation.get("status") == "review":
        review_reasons.append("adsorbate_xy_coordinates_cross_periodic_boundary")
    layout = (
        adsorption_vertical_layout(structure, adsorbate_indices, slab_indices)
        if groups_available
        else {"status": "unavailable", "reason": "explicit_adsorbate_and_slab_indices_required"}
    )
    if layout.get("status") == "review":
        review_reasons.extend(str(item) for item in layout.get("review_reasons") or [])
    key_bond_lengths, bond_problems = adsorption_key_bond_lengths(
        measured,
        adsorbate_indices,
        arguments.get("adsorbate_bond_pairs"),
    )
    problems.extend(bond_problems)
    if adsorbate_indices and arguments.get("adsorbate_bond_pairs") is None:
        review_reasons.append("adsorbate_bond_pairs_not_provided")
    potcar_summary = None
    if arguments.get("potcar_path"):
        potcar_path = Path(str(arguments["potcar_path"])).resolve()
        try:
            potcar_summary = parse_potcar_symbols(potcar_path)
        except OSError:
            problems.append("potcar_unreadable")
        else:
            if potcar_summary["symbols"] != structure["symbols"]:
                problems.append("potcar_symbol_order_mismatch")
    result = {
        "status": "invalid" if problems else "review" if review_reasons else "ok",
        "can_promote_to_success": False,
        "structure_path": str(structure_path),
        "source_poscar_sha256": structure["source_poscar_sha256"],
        "atom_count": atom_count,
        "symbols": structure["symbols"],
        "counts": structure["counts"],
        "adsorbate_indices": adsorbate_indices,
        "slab_indices": slab_indices,
        "unassigned_indices": unassigned_indices,
        "height_summary": height_summary,
        "thresholds_angstrom": thresholds,
        "nearest_adsorbate_slab_distance": nearest_distance,
        "min_lateral_image_distance": lateral_distance,
        "vacuum_thickness": vacuum,
        "periodic_representation": periodic_representation,
        "vertical_layout": layout,
        "key_bond_lengths": key_bond_lengths,
        "selective_dynamics": selective_summary,
        "constraint_policy_audit": constraint_audit,
        "potcar_summary": potcar_summary,
        "problems": problems,
        "warnings": warnings,
        "review_reasons": list(dict.fromkeys(review_reasons)),
    }
    if reference_bytes is not None:
        result["reference_path"] = arguments["reference"]["path"]
    if "adsorption" in arguments and groups_available and not unassigned_indices:
        from ase.io import read
        from chem_compute_ml.adsorption import describe

        try:
            atoms = read(StringIO(geometry.decode()), format="vasp")
            if isinstance(atoms, list):
                raise ValueError("single_adsorption_geometry_required")
            # Match the same continuous image as the height and distance checks.
            # Use positions directly: displaying another image is not an ionic move.
            atoms.positions[:] = measured["cartesian"]
            policy = {**arguments["adsorption"], "adsorbate_indices": adsorbate_indices}
            if local and "candidate_manifest_path" in arguments:
                site = arguments["_directed_site"]
                policy.setdefault("normal", site["reference_local_frame"]["surface_normal"])
                if not policy.get("layers"):
                    policy.setdefault("surface_indices", site["substrate_indices"])
            _validate_contacts(policy, slab_set)
            if reference_bytes is not None:
                from chem_compute_ml.adsorption import compare_reference

                reference = arguments["reference"]
                initial_atoms = read(StringIO(reference_bytes.decode()), format="vasp")
                if isinstance(initial_atoms, list):
                    raise ValueError("single_adsorption_reference_required")
                if "initial_frame_pbc" in arguments:
                    original_atoms = initial_atoms.copy()
                initial_frame, _ = adsorption_measurement_frame(
                    {
                        "lattice": initial_atoms.cell.tolist(),
                        "cartesian": initial_atoms.positions.tolist(),
                    }
                )
                initial_atoms.positions[:] = initial_frame["cartesian"]
                if not reference.get("clean_slab"):
                    delta: Counter[str] = Counter(structure["atom_symbols"])
                    delta.subtract(initial_atoms.symbols)
                    if any(delta.values()):
                        result["reference_composition_delta"] = {
                            symbol: count for symbol, count in delta.items() if count
                        }
                comparison = compare_reference(initial_atoms, atoms, policy, reference)
                alternate = _substrate_permutation(initial_atoms, atoms, comparison["target_indices"], slab_set)
                if alternate:
                    # A real exchange and a mistaken map can have identical endpoints.
                    # Preserve the declared-map observations as conditional evidence.
                    result["reference_mapping_review"] = {
                        "status": "ambiguous", "index_base": 0, "alternate_slab_sites": alternate,
                        "under_declared_mapping": comparison, "reference_sha256": hashlib.sha256(reference_bytes).hexdigest(),
                        "next_check": "Check atom IDs or intermediate frames for substrate exchange "
                                      "versus reordered rows. No remapping was applied.",
                    }
                    result["review_reasons"].append("substrate_mapping_or_exchange_unresolved")
                    comparison["retain_original_label"] = None
                    if comparison["reference_kind"] == "full":
                        endpoint = result["endpoint_identity"] = dict(
                            reference_sha256=result["reference_mapping_review"]["reference_sha256"],
                            source_poscar_sha256=structure["source_poscar_sha256"],
                            original_species_status="not_evaluated", retain_original_label=None,
                            events=[], geometry_blockers=["substrate_mapping_or_exchange_unresolved"],
                            evidence_ceiling="unverified_mapping",
                        )
                    detail = describe(atoms, policy)
                else:
                    result["reference_comparison"] = comparison
                    detail = comparison["final"]
                _contact_evidence(detail, policy)
                if not alternate and comparison["reference_kind"] == "full":
                    _contact_evidence(comparison["initial"], policy)
                    endpoint = classify_endpoint(comparison, reference_bytes, geometry, structure)
                    result["endpoint_identity"] = endpoint
                    if "initial_frame_pbc" in arguments:
                        result["initial_frame"] = _initial_frame(
                            reference_bytes, original_atoms, comparison["target_indices"],
                            arguments["initial_frame_pbc"],
                        )
                    comparison["retain_original_label"] = endpoint["retain_original_label"]
                    problems.extend(endpoint["geometry_blockers"])
                    if endpoint["retain_original_label"] is not True:
                        result["review_reasons"].append("adsorption_state_not_confirmed")
                    initial = comparison["initial"]
                    if arguments.get("adsorbate_bond_pairs") is None and "bonds" not in initial["incomplete"]:
                        result["key_bond_lengths"], bond_errors = adsorption_key_bond_lengths(
                            measured, adsorbate_indices, initial["bonds"]
                        )
                        problems.extend(bond_errors)
                        result["review_reasons"].remove("adsorbate_bond_pairs_not_provided")
                    if problems:
                        result["status"] = "invalid"
                    elif not result["review_reasons"]:
                        result["status"] = "ok"
                if not alternate and (comparison["events"] or comparison["retain_original_label"] is False):
                    result["review_reasons"].append("reference_identity_review")
            else:
                detail = describe(atoms, policy)
                _contact_evidence(detail, policy)
            result["adsorption"] = detail
            declared = arguments.get("_mapped_adsorbate", {}).get("declared_bond_pairs")
            if declared is not None:
                # An unchanged geometry can already disagree with the input SD graph.
                baseline = (
                    comparison["initial"]
                    if reference_bytes is not None and comparison["reference_kind"] == "full"
                    else detail
                )
                expected = {tuple(sorted(pair)) for pair in declared}
                observed = {tuple(sorted(pair)) for pair in baseline["bonds"]}
                complete = "bonds" not in baseline["incomplete"]
                result["declared_graph_check"] = {
                    "status": "consistent" if complete and expected == observed else "review",
                    "missing_pairs": [list(pair) for pair in sorted(expected - observed)],
                    "extra_pairs": [list(pair) for pair in sorted(observed - expected)],
                    "comparison_complete": complete,
                }
                if not complete or expected != observed:
                    result["review_reasons"].append("declared_adsorbate_graph_unconfirmed")
                    if "endpoint_identity" in result:
                        comparison["retain_original_label"] = False
                        endpoint["retain_original_label"] = False
                        if endpoint["original_species_status"] != "changed":
                            endpoint["original_species_status"] = "not_evaluated"
            result["same_atom_lateral_repeat_A"] = lateral_distance
            result["min_lateral_image_distance"] = detail["image_min_A"]
            if (
                detail["image_min_A"] < thresholds["min_lateral_image_distance"]
                and "adsorbate_periodic_image_too_close" not in problems
            ):
                if arguments.get("min_lateral_image_distance") is not None:
                    problems.append("adsorbate_periodic_image_too_close")
                    result["status"] = "invalid"
                else:
                    result["review_reasons"].append(
                        "review_fragment_image_against_project_clearance"
                    )
            for key in (
                "lost_contacts",
                "unexpected_contacts",
                "short",
                "unknown_pairs",
                "uncontacted_fragments",
                "interfragment_bond_candidates",
                "fragment_partition_missing",
            ):
                if detail.get(key):
                    result["review_reasons"].append("adsorption_" + key)
            if result["review_reasons"] and result["status"] == "ok":
                result["status"] = "review"
        except (
            ValueError,
            IndexError,
            KeyError,
            TypeError,
            ZeroDivisionError,
            OSError,
            RuntimeError,
            AttributeError,
            OverflowError,
        ) as exc:
            result["problems"].append("adsorption_metrics_invalid:" + str(exc))
            result["status"] = "invalid"
    elif "reference" in arguments:
        result["problems"].append("reference_requires_adsorption_policy_and_groups")
        result["status"] = "invalid"
    if "initial_frame_pbc" in arguments and "initial_frame" not in result:
        result["initial_frame_unavailable"] = "requires_unambiguous_full_adsorption_reference"
    centering_policy = arguments.get("xy_centering_policy", "boundary_only")
    if centering_policy not in {"off", "boundary_only", "always"}:
        result["problems"].append("xy_centering_policy_invalid")
        result["status"] = "invalid"
        return result
    if centering_policy == "always" and (
        reference_bytes is not None or "candidate_manifest_path" in arguments
    ):
        result["review_reasons"].append("centering_requires_new_reference_binding")
        if result["status"] == "ok":
            result["status"] = "review"
    if (
        not problems and reference_bytes is None and "candidate_manifest_path" not in arguments
        and arguments.get("_adsorption_centering") is not False
        and centering_policy != "off"
        and (centering_policy == "always" or "adsorbate_xy_coordinates_cross_periodic_boundary" in review_reasons)
    ):
        from servers.vasp_adsorption_centering import centered_adsorption_preflight

        return centered_adsorption_preflight(arguments, result)
    if scientific_policy is not None:
        from chem_compute_vasp.adsorption_policy import assess_adsorption_policy

        try:
            parent_path = scientific_policy.get("parent_structure_path") if isinstance(scientific_policy, dict) else None
            admission = assess_adsorption_policy(
                source.decode(), scientific_policy,
                parent_poscar=Path(parent_path).read_bytes().decode() if parent_path else None,
                review=arguments.get("adsorption_scientific_review"),
            )
            result["adsorption_scientific_review"] = admission
            result["problems"].extend(admission["blockers"])
            for field in ("adsorbate_indices", "slab_indices", "fixed_layer_indices"):
                if set(arguments.get(field) or []) != set(scientific_policy.get(field) or []):
                    result["problems"].append("adsorption_policy_role_mismatch:" + field)
        except (ValueError, TypeError, OSError) as exc:
            result["problems"].append("adsorption_scientific_policy_invalid:" + str(exc))
        if result["problems"]:
            result["status"] = "invalid"
    elif arguments.get("adsorption_scientific_review") is not None:
        result["problems"].append("adsorption_scientific_policy_required")
        result["status"] = "invalid"
    if "candidate_manifest_path" in arguments:
        result["atom_identity_map_sha256"] = arguments["_candidate_map_sha256"]
        if result["status"] != "invalid" and not result.get("reference_mapping_review"):
            result["manifest_index"] = arguments["_manifest_index"]
            result["candidate_manifest_sha256"] = arguments["_candidate_manifest_sha256"]
        if arguments.get("_mapped_adsorbate"):
            result["mapped_adsorbate"] = arguments["_mapped_adsorbate"]
            result["potcar_order"] = structure["symbols"]
            result["species_counts"] = structure["counts"]
            result["requires_potential_and_incar_review"] = True
        if arguments.get("_directed_site"):
            result["directed_site"] = arguments["_directed_site"]
    return result


def _task_key(value: object) -> str:
    if type(value) is int and value >= 0:
        return str(value)
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError("invalid_review_task_id")
    return value


def _review_children(review: JsonDict) -> JsonDict:
    """Classify child checks only. Raw distances are not an identity decision."""
    from chem_compute_core.energy_evidence import endpoint_preserved

    parents = {_task_key(row["task_id"]): row for row in review["parents"]}
    if len(parents) != len(review["parents"]):
        raise ValueError("duplicate_parent")
    ready, hold = [], []
    # Reserve all referenced parent IDs, even when their evidence is missing.
    seen = set(parents) | {_task_key(child["parent_task_id"]) for child in review["cases"]}
    for child in review["cases"]:
        key = _task_key(child["task_id"])
        if key in seen:
            raise ValueError("duplicate_or_parent_child_id")
        seen.add(key)
        parent = parents.get(_task_key(child["parent_task_id"]), {})
        reason = parent.get("identity_review") or child.get("parent_identity_review")
        species = parent.get("original_species_status")
        # A mapped endpoint supplied directly from preflight may contradict
        # an earlier parent acceptance. It can veto, never confer, acceptance.
        endpoint = parent.get("endpoint_identity")
        mapped = endpoint if isinstance(endpoint, dict) else {}
        mapped_species = mapped.get("original_species_status")
        if parent.get("identity_valid") is False or "changed" in (species, mapped_species):
            reason = "parent_identity_changed"
        elif parent.get("reconstruction"):
            reason = reason or "parent_reconstruction_review"
        elif parent.get("retain_original_label", True) is not True or (
            "endpoint_identity" in parent and mapped.get("retain_original_label") is not True
        ):
            reason = reason or "parent_label_unconfirmed"
        elif (
            parent.get("identity_valid") is not True
            or ("original_species_status" in parent and species != "declared_checks_passed")
            or ("endpoint_identity" in parent and (
                mapped_species != "declared_checks_passed"
                or not endpoint_preserved(mapped, require_complete=False)
            ))
        ):
            reason = reason or "parent_identity_unconfirmed"
        if parent.get("numerically_accepted") is not True or reason:
            hold.append(
                {
                    "task_id": child["task_id"],
                    "parent_task_id": child["parent_task_id"],
                    "reason": reason or "parent_acceptance_unconfirmed",
                }
            )
        else:
            ready.append(child["task_id"])
    return {
        "eligible_for_child_checks": ready,
        "review_children": hold,
        "parent_count": len(parents),
        "can_promote_to_success": False,
    }


def _checked_batch_frame(row: JsonDict):
    """Supply symmetry labels only. Never use these scratch frames for chemistry or export."""
    from ase.data import covalent_radii
    from ase.io import read

    raw = Path(row["structure_path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["source_poscar_sha256"]:
        raise ValueError("adsorption_geometry_changed_since_preflight")
    geometry = strip_poscar_velocity_block(raw)
    flags = _parse_poscar_bytes(geometry)["selective_flags"] or [[True] * 3] * row["atom_count"]
    frame = read(StringIO(geometry.decode()), format="vasp")
    labels = tuple(zip(frame.numbers.tolist(), map(tuple, flags), strict=True))
    # equivalence and fit_recheck use .numbers only as integer spglib and
    # assignment labels. Equal elements with distinct masks must not swap.
    types = dict.fromkeys(labels)
    if len(types) != len(set(frame.numbers)):
        if len(types) >= len(covalent_radii):
            raise ValueError("too_many_distinct_symmetry_labels")
        codes = {label: i for i, label in enumerate(types, start=1)}
        frame.numbers[:] = [codes[label] for label in labels]
    return frame, labels


def _align_slab_origins(frames, slab: list[int], tolerance: float):
    """Rebase scratch frames only for a common, ordered, rigid slab shift."""
    import numpy as np
    from ase.geometry import find_mic

    atol = min(1e-8, tolerance)
    anchors = []
    for j, frame in enumerate(frames):
        for i in anchors:
            reference = frames[i]
            if not np.allclose(frame.cell, reference.cell, atol=atol, rtol=0):
                continue
            delta = frame.positions[slab] - reference.positions[slab]
            # The VASP surface branch explicitly uses a,b periodicity. A
            # wrapped atom may carry a different lattice translation.
            _, error = find_mic(delta - delta[0], frame.cell, pbc=[True, True, False])
            if max(error) > atol:
                continue
            shift, length = find_mic(delta[0], frame.cell, pbc=[True, True, False])
            if length > atol:
                frame.positions[:] -= shift
                yield j, i, shift.tolist()
            break
        else:
            anchors.append(j)


def _align_periodic_copies(rows, members, frames, tolerance):
    """Use a verified whole-cell preview only when its exact copy is also present."""
    import numpy as np
    from ase.geometry import find_mic

    copies = {}
    originals = []
    for i, indices in enumerate(members):
        row = rows[indices[0]]
        if "reference_path" in row:
            continue  # Never suppress physical motion in an endpoint comparison.
        periodic = row.get("adsorption_centering", {}).get(
            "original_periodic_representation", row.get("periodic_representation", {})
        )
        review = periodic.get("transform_review")
        if not review:
            continue
        if periodic["status"] == "ok":
            copies.setdefault(review["source_geometry_sha256"], i)
        elif periodic["status"] == "review":
            originals.append((i, review))
    # Only direct review -> unshifted target links. Never use an intermediate
    # transformed frame or propagate a match through a tolerance chain.
    for i, review in originals:
        j = copies.get(review["preview_geometry_sha256"])
        if j is None:
            continue
        source, target = frames[i], frames[j]
        shift = np.asarray(review["translation_cartesian_angstrom"])
        atol = min(1e-8, tolerance)
        if not np.allclose(source.cell, target.cell, rtol=0, atol=atol):
            continue
        _, residual = find_mic(target.positions - source.positions - shift, source.cell, [True, True, False])
        if max(residual) <= atol:
            source.positions[:] += shift
            yield dict(source_index=members[i][0], copy_index=members[j][0],
                       added_angstrom=shift.tolist(), scope="geometry only; recheck fields and absolute origins")


def _batch_equivalence(rows: list[JsonDict], policy: JsonDict, *, align_slab_origins: bool = False) -> JsonDict:
    """Keep original batch indices, including gaps, for advisory symmetry groups."""
    from chem_compute_ml.adsorption import equivalence

    partitions: dict[tuple, dict] = {}
    alignments = []
    periodic_copies = []
    skipped = {}
    groups = []
    for index, row in enumerate(rows):
        if row["status"] == "invalid" or "adsorption" not in row:
            skipped[index] = "adsorption_geometry_unavailable"
            continue
        if row.get("reference_mapping_review", {}).get("status") == "ambiguous":
            # Identical bytes cannot disambiguate exchanged atoms from a bad map.
            skipped[index] = "substrate_mapping_or_exchange_unresolved"
            continue
        try:
            if row.get("structure_representation") == "centered_in_memory":
                # The recheck hashes a translated preview, not the file on disk.
                # Compare original frames in their common slab origin and still
                # require both the preview and the original to match the receipt.
                centering = row["adsorption_centering"]
                preview = centering["files"]["POSCAR"]
                source = centering["original_periodic_representation"]["transform_review"]
                if source["source_poscar_sha256"] != preview["source_sha256"]:
                    raise ValueError("adsorption_geometry_changed_since_preflight")
                if not (
                    hashlib.sha256(preview["content"].encode()).hexdigest()
                    == preview["sha256"] == row["source_poscar_sha256"]
                ):
                    raise ValueError("adsorption_preview_changed_since_preflight")
                original = dict(row, source_poscar_sha256=preview["source_sha256"])
            else:
                original = row
            atoms, labels = _checked_batch_frame(original)
        except (ValueError, OSError, IndexError, RuntimeError) as exc:
            skipped[index] = str(exc)
            row["status"] = "invalid"
            row["problems"].append("adsorption_reread_failed")
            continue
        # Review flags depend on the starting pose and on wrapping. They
        # belong to the individual row, not the endpoint geometry class.
        slab = row["slab_indices"]
        if not align_slab_origins and row.get("reference_comparison", {}).get("target_indices"):
            # A mapped slab is a set of target rows, not a second atom order.
            # Keep the actual row labels (element and fixed axes) and mapping intact.
            slab = sorted(slab)
        key = (
            tuple(row["adsorbate_indices"]),
            tuple(slab),
            labels,
            row.get("mapped_adsorbate", {}).get("record_sha256"),
            row.get("directed_site", {}).get("bare_sha256"),
            tuple(row["adsorption"]["normal"]),
        )
        # Each path was checked separately. Only compare identical inputs once
        # in the quadratic distance/matching step, then restore all row indices.
        partition = partitions.setdefault(key, {})
        indices, _ = partition.setdefault(original["source_poscar_sha256"], ([], atoms))
        indices.append(index)
    for items in partitions.values():
        members, frames = zip(*items.values(), strict=True)
        try:
            # Use the same normal as the contact review, including local
            # facets. The default cell normal can identify the opposite face.
            first = rows[members[0][0]]
            if align_slab_origins:
                for j, anchor, shift in _align_slab_origins(frames, first["slab_indices"], policy["symprec_A"]):
                    alignments.extend(dict(index=k, origin_index=members[anchor][0], subtracted_angstrom=shift)
                                      for k in members[j])
            else:
                periodic_copies.extend(_align_periodic_copies(rows, members, frames, policy["symprec_A"]))
            report = equivalence(
                frames,
                {**policy, "adsorbate_indices": first["adsorbate_indices"], "normal": first["adsorption"]["normal"]},
            )
            if report["status"] != "ok":
                raise ValueError(report["reason"])
        except (TypeError, ValueError, RuntimeError, ArithmeticError, IndexError) as exc:
            for indices in members:
                skipped.update(dict.fromkeys(indices, str(exc)))
            continue
        groups.extend(sorted(j for i in group for j in members[i]) for group in report["groups"])
    groups.sort()
    evaluated = len(rows) - len(skipped)
    return {
        "status": "not_evaluated" if not evaluated else "partial" if skipped else "ok",
        "scope": "geometry only; no filtering",
        **({"slab_alignments": alignments} if align_slab_origins else {}),
        **({"periodic_copies": periodic_copies} if periodic_copies else {}),
        "symprec_A": policy["symprec_A"],
        "groups": groups,
        "evaluated_count": evaluated,
        "symmetry_input_count": sum(map(len, partitions.values())),
        "skipped": [{"index": i, "reason": skipped[i]} for i in sorted(skipped)],
        "duplicate_fraction": 1 - len(groups) / evaluated if evaluated else None,
    }


def _fit_template_binding(row: JsonDict, samples: list[JsonDict]) -> JsonDict:
    """Bind declarations to the reread template, including caller-specified row order."""
    expanded = [
        symbol
        for symbol, count in zip(row["symbols"], row["counts"], strict=True)
        for _ in range(count)
    ]
    binding = {
        "source_poscar_sha256": row["source_poscar_sha256"],
        "adsorbate_indices": row["adsorbate_indices"],
        "adsorbate_symbols": [expanded[i] for i in row["adsorbate_indices"]],
    }
    mapped = row.get("mapped_adsorbate")
    if mapped:
        binding["record_sha256"] = mapped["record_sha256"]
        targets = mapped["source_to_target"]
        parent = {target: index for index, target in enumerate(targets)}
        binding["source_atom_indices"] = [parent[i] for i in row["adsorbate_indices"]]
    counts = dict.fromkeys(binding, 0)
    for sample in samples:
        for key in ("source_poscar_sha256", "adsorbate_indices", "adsorbate_symbols",
                    "record_sha256", "source_atom_indices"):
            if key not in sample:
                continue
            value = sample[key]
            if key not in binding or value != binding[key] or (
                key in {"source_atom_indices", "adsorbate_indices"}
                and any(type(i) is not int for i in value)
            ):
                raise ValueError(f"fit_template_mismatch:{key}")
            counts[key] += 1
    return {**binding, "checked_declaration_counts": counts}


def _fit_candidate_bindings(binding: JsonDict, samples: list[JsonDict]) -> list[JsonDict]:
    """Pin the exact supplied rows, not their symmetry class or an inferred archive."""
    template = {k: v for k, v in binding.items() if k != "checked_declaration_counts"}
    receipts = []
    for sample in samples:
        candidate = sample["candidate_id"]
        receipt = {"candidate_id": candidate}
        for stage in ("rigid", "fitted"):
            origin_key = f"{stage}_origin"
            origin = sample.get(origin_key, "unspecified")
            if origin not in ("unspecified", "original", "reconstructed"):
                raise ValueError(f"invalid_fit_origin:{origin_key}")
            rows = [[float(x) for x in row] for row in sample[f"{stage}_A"]]
            key = f"{stage}_binding_sha256"
            digest = stable_json_hash(
                {
                    "template": template,
                    "candidate_id": candidate,
                    origin_key: origin,
                    f"{stage}_A": rows,
                }
            )
            if key in sample and sample[key] != digest:
                raise ValueError(f"fit_candidate_mismatch:{candidate}:{stage}")
            receipt[origin_key] = origin
            receipt[key] = digest
        receipts.append(receipt)
    return receipts


def structure_adsorption_batch_preflight(arguments: JsonDict) -> JsonDict:
    results = []
    extra = {}
    if "parent_review" in arguments:
        try:
            extra["parent_review"] = _review_children(arguments["parent_review"])
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            return {"status":"invalid","problems":[str(exc)]}
        if not arguments["structure_paths"]:
            return {"status":"review" if extra["parent_review"]["review_children"] else "ok", **extra}
    if not arguments["structure_paths"]:
        return {
            "status": "invalid",
            "problems": ["structure_paths_or_parent_review_required"],
            "geometry_ready_paths": [],
            "count": 0,
            "results": [],
        }
    # Count IDs only for the requested paths, including repeated path entries.
    reference = arguments.get("reference")
    refs = reference.get("paths_by_structure") if isinstance(reference, dict) else None
    bindings = [
        refs.get(str(path)) if isinstance(refs, dict) else None
        for path in arguments["structure_paths"]
    ]
    counts = Counter(
        row["candidate_id"] for row in bindings
        if isinstance(row, dict) and isinstance(row.get("candidate_id"), str)
    )
    for raw_path, binding in zip(arguments["structure_paths"], bindings, strict=True):
        item_args = dict(arguments)
        item_args["structure_path"] = str(raw_path)
        item_args.pop("structure_paths", None)
        row = structure_adsorption_preflight(item_args)
        if isinstance(binding, dict) and isinstance(binding.get("candidate_id"), str):
            key = binding["candidate_id"]
            row["candidate_id"] = key
            if counts[key] > 1:
                row["status"] = "invalid"
                row["problems"].append("duplicate_endpoint_candidate_id")
                row.pop("initial_frame", None)
                row.pop("manifest_index", None)
                row.pop("candidate_manifest_sha256", None)
        results.append(row)
    policy = arguments.get("adsorption", {})
    for key in ("symprec_A", "slab_symprec_A"):
        if key not in policy:
            continue
        value = policy[key]
        if type(value) not in (int, float) or not 0 < value < math.inf:
            extra.setdefault("problems", []).append(f"positive_{key}_required")
    for key in ("preserve_adsorbate_order", "proper_rotations_only"):
        if key in policy and type(policy[key]) is not bool:
            extra.setdefault("problems", []).append(f"boolean_{key}_required")
    if "fit_recheck" in arguments and not extra.get("problems"):
        from chem_compute_ml.adsorption import fit_recheck

        try:
            if (
                len(results) != 1
                or "adsorption" not in results[0]
                or results[0]["status"] == "invalid"
            ):
                raise ValueError("fit_recheck_requires_one_parsed_adsorption_template")
            if "symprec_A" not in policy:
                raise ValueError("fit_recheck_requires_symprec_A")
            binding = _fit_template_binding(results[0], arguments["fit_recheck"])
            # np.asarray(dtype=float) accepts boolean flags and numeric strings.
            # They must not turn into coordinates and change the duplicate groups.
            for sample in arguments["fit_recheck"]:
                for name in ("rigid_A", "fitted_A"):
                    coords = sample.get(name)
                    if not isinstance(coords, list) or any(
                        not isinstance(row, list)
                        or any(type(x) not in (int, float) for x in row)
                        for row in coords
                    ):
                        raise ValueError("fit_coordinates_must_match_ordered_adsorbate_indices")
            report = fit_recheck(
                _checked_batch_frame(results[0])[0],
                {**policy, "adsorbate_indices": results[0]["adsorbate_indices"]},
                arguments["fit_recheck"],
            )
            if report["status"] == "ok":
                report["candidate_bindings"] = _fit_candidate_bindings(binding, arguments["fit_recheck"])
                report["binding_scope"] = (
                    "Template, candidate ID and ordered Cartesian rows; origins are caller declarations, "
                    "not verified archive provenance."
                )
            extra["fit_recheck"] = {**report, **binding}
        except (ValueError, KeyError, TypeError, OSError, IndexError, RuntimeError, OverflowError) as exc:
            extra["problems"] = [str(exc)]
    if "symprec_A" in policy and not extra.get("problems"):
        extra["equivalence"] = _batch_equivalence(results, policy)
    consistency_summary = adsorption_batch_consistency_summary(results)
    return {
        **extra,
        "status": (
            "invalid"
            if extra.get("problems") or any(result["status"] == "invalid" for result in results)
            else "review"
            if any(result["status"] == "review" for result in results)
            or extra.get("parent_review", {}).get("review_children")
            else "ok"
        ),
        "count": len(results),
        "geometry_ready_paths": [
            result["structure_path"] for result in results if result["status"] == "ok"
        ],
        "invalid_paths": [
            result["structure_path"] for result in results if result["status"] == "invalid"
        ],
        "review_paths": [
            result["structure_path"] for result in results if result["status"] == "review"
        ],
        "consistency_summary": consistency_summary,
        "results": results,
    }


def structure_remote_adsorption_batch_preflight(arguments: JsonDict) -> JsonDict:
    mode = str(arguments.get("remote_fixture_mode") or "")
    if mode not in {"", "local_snapshot"}:
        raise ValueError("invalid_remote_fixture_mode")
    structure_filename = str(arguments.get("structure_filename") or "CONTCAR")
    if not is_safe_remote_snapshot_basename(structure_filename):
        raise ValueError("invalid_structure_filename")
    # Sensitive files are metadata only. Preserve the existing diagnostic
    # fallback, but never promote analysis of a substitute file to success.
    metadata_only = is_remote_sensitive_content_name(structure_filename)
    if metadata_only:
        structure_filename = "CONTCAR"
    target = (
        "local_snapshot"
        if mode
        else normalize_remote_target(str(arguments.get("target") or "default"))
    )
    workdirs = [str(workdir) for workdir in arguments.get("workdirs") or []]
    if not workdirs:
        raise ValueError("workdirs cannot be empty")
    max_file_bytes = int(arguments.get("remote_max_file_bytes") or 2_000_000)
    results: list[JsonDict] = []
    snapshot_root = Path(tempfile.mkdtemp(prefix="chem_compute_structure_remote_"))
    for index, remote_workdir in enumerate(workdirs):
        snapshot_dir = snapshot_root / f"{index:04d}_{safe_snapshot_name(remote_workdir)}"
        execution = snapshot_structure_remote_workdir(
            remote_workdir=remote_workdir,
            target=target,
            destination=snapshot_dir,
            filenames=[structure_filename, "POSCAR", "CONTCAR", "POTCAR"],
            max_file_bytes=max_file_bytes,
            fixture_mode=mode,
        )
        structure_path = snapshot_dir / structure_filename
        if not structure_path.exists() and ("structure_filename" not in arguments or metadata_only):
            structure_path = snapshot_dir / "POSCAR"
        snapshot_failed = execution.get("status") not in {"fixture", "completed"}
        if snapshot_failed or not structure_path.is_file():
            results.append(
                {
                    "status": "invalid",
                    "remote_workdir": remote_workdir,
                    "snapshot_workdir": str(snapshot_dir),
                    "execution": execution,
                    "problems": [
                        "structure_snapshot_failed" if snapshot_failed else "structure_file_missing"
                    ],
                    "evidence_paths": {
                        "remote_structure_path": join_remote_path(
                            remote_workdir, structure_filename
                        ),
                        "snapshot_structure_path": str(structure_path),
                    },
                }
            )
            continue
        model_type = normalize_structure_model_type(arguments, structure_path)
        if model_type in {"parent", "interface", "bulk"}:
            try:
                structure = parse_poscar(structure_path)
            except (ValueError, OSError) as exc:
                results.append(
                    {
                        "status": "invalid",
                        "remote_workdir": remote_workdir,
                        "snapshot_workdir": str(snapshot_dir),
                        "execution": execution,
                        "problems": [str(exc)],
                    }
                )
                continue
            potcar_path = snapshot_dir / "POTCAR"
            results.append(
                {
                    "status": "review",
                    "backend": "remote",
                    "target": target,
                    "model_type": model_type,
                    "adsorption_rules_applied": False,
                    "remote_workdir": remote_workdir,
                    "snapshot_workdir": str(snapshot_dir),
                    "execution": execution,
                    "structure_path": str(structure_path),
                    "source_poscar_sha256": structure["source_poscar_sha256"],
                    "atom_count": len(structure["cartesian"]),
                    "symbols": structure["symbols"],
                    "counts": structure["counts"],
                    "adsorbate_indices": [],
                    "slab_indices": [],
                    "problems": [],
                    "warnings": [
                        "adsorption_rules_skipped_for_non_adsorption_model",
                    ],
                    "evidence_paths": {
                        "remote_structure_path": join_remote_path(
                            remote_workdir, structure_path.name
                        ),
                        "snapshot_structure_path": str(structure_path),
                        "remote_potcar_path": join_remote_path(remote_workdir, "POTCAR"),
                        "snapshot_potcar_path": str(potcar_path) if potcar_path.exists() else None,
                    },
                }
            )
            continue
        atom_sets = explicit_adsorption_atom_sets(arguments)
        item_args = dict(arguments)
        item_args["structure_path"] = str(structure_path)
        item_args["adsorbate_indices"] = atom_sets["adsorbate_indices"]
        item_args["slab_indices"] = atom_sets["slab_indices"]
        item_args.pop("workdirs", None)
        item_args.pop("target", None)
        item_args.pop("remote_fixture_mode", None)
        item_args.pop("remote_max_file_bytes", None)
        item_args.pop("structure_filename", None)
        potcar_path = snapshot_dir / "POTCAR"
        if potcar_path.exists():
            item_args["potcar_path"] = str(potcar_path)
        preflight = structure_adsorption_preflight(item_args)
        if metadata_only:
            preflight.setdefault("review_reasons", []).append("metadata_only_structure_fallback")
            if preflight["status"] == "ok":
                preflight["status"] = "review"
        preflight["backend"] = "remote"
        preflight["target"] = target
        preflight["model_type"] = model_type
        preflight["adsorption_rules_applied"] = True
        preflight["remote_workdir"] = remote_workdir
        preflight["snapshot_workdir"] = str(snapshot_dir)
        preflight["execution"] = execution
        preflight.setdefault("adsorbate_indices", atom_sets["adsorbate_indices"])
        preflight.setdefault("slab_indices", atom_sets["slab_indices"])
        preflight["evidence_paths"] = {
            "remote_structure_path": join_remote_path(remote_workdir, structure_path.name),
            "snapshot_structure_path": str(structure_path),
            "remote_potcar_path": join_remote_path(remote_workdir, "POTCAR"),
            "snapshot_potcar_path": str(potcar_path) if potcar_path.exists() else None,
        }
        results.append(preflight)
    consistency_summary = adsorption_batch_consistency_summary(results)
    return {
        "status": "ok"
        if all(result["status"] in {"ok", "review"} for result in results)
        else "invalid",
        "backend": "remote",
        "target": target,
        "count": len(results),
        "invalid_workdirs": [
            result["remote_workdir"]
            for result in results
            if result["status"] != "ok" and result["status"] != "review"
        ],
        "consistency_summary": consistency_summary,
        "results": results,
    }


def snapshot_structure_remote_workdir(
    *,
    remote_workdir: str,
    target: str,
    destination: Path,
    filenames: list[str],
    max_file_bytes: int,
    fixture_mode: str,
) -> JsonDict:
    # The preferred name can also be a fallback; snapshot each file only once.
    filenames = list(dict.fromkeys(filenames))
    if fixture_mode == "local_snapshot":
        source = Path(remote_workdir).resolve()
        destination.mkdir(parents=True, exist_ok=True)
        copied = []
        for name in filenames:
            src = source / name
            if not is_safe_remote_snapshot_basename(name) or is_remote_sensitive_content_name(name):
                continue
            if not src.is_symlink() and src.is_file() and src.stat().st_size <= max_file_bytes:
                with src.open("rb") as stream:
                    data = stream.read(max_file_bytes + 1)
                if len(data) > max_file_bytes:
                    continue
                write_new_bytes(destination / name, data)
                copied.append(name)
        return {"status": "fixture", "mode": fixture_mode, "copied_files": copied}
    return fetch_remote_file_snapshot(
        source_workdir=remote_workdir,
        filenames=filenames,
        target=target,
        destination=destination,
        max_file_bytes=max_file_bytes,
        timeout_seconds=120,
        tool_id="remote-structure-snapshot",
    )


def normalize_structure_model_type(arguments: JsonDict, structure_path: Path) -> str:
    raw = str(arguments.get("model_type") or arguments.get("task_family") or "").strip().lower()
    normalized = re.sub(r"[^a-z0-9]+", "_", raw).strip("_")
    aliases = {
        "relax": "parent",
        "parent_relax": "parent",
        "interface_parent": "parent",
        "parent_interface": "parent",
        "bulk_relax": "bulk",
        "heterostructure": "interface",
        "ads": "adsorption",
    }
    if normalized:
        return aliases.get(normalized, normalized)
    path_text = str(structure_path).lower()
    if any(token in path_text for token in ["ads", "adsorption", "slab"]):
        return "adsorption"
    if any(token in path_text for token in ["parent", "bulk", "interface"]):
        return "parent"
    return "unknown"


def explicit_adsorption_atom_sets(arguments: JsonDict) -> JsonDict:
    adsorbate_indices = [int(index) for index in arguments.get("adsorbate_indices") or []]
    slab_indices = [int(index) for index in arguments.get("slab_indices") or []]
    return {"adsorbate_indices": adsorbate_indices, "slab_indices": slab_indices}


def safe_snapshot_name(remote_workdir: str) -> str:
    name = re.split(r"[\\/]", remote_workdir.rstrip("/\\"))[-1]
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name) or "task"


def join_remote_path(remote_workdir: str, filename: str) -> str:
    return remote_workdir.rstrip("/\\") + "/" + filename


def adsorption_batch_consistency_summary(results: list[JsonDict]) -> JsonDict:
    valid = [result for result in results if result["status"] == "ok"]
    review = [result for result in results if result["status"] == "review"]
    invalid = [result for result in results if result["status"] == "invalid"]
    parsed = [r for r in results if "symbols" in r and "atom_count" in r]
    complete = bool(parsed) and len(parsed) == len(results)
    element_orders = unique_lists(result["symbols"] for result in parsed)
    potcar_orders = unique_lists(
        result["potcar_summary"]["symbols"] for result in results if result.get("potcar_summary")
    )
    atom_counts = sorted({int(result["atom_count"]) for result in parsed})
    adsorbate_index_sets = unique_lists(result["adsorbate_indices"] for result in parsed)
    slab_index_sets = unique_lists(result["slab_indices"] for result in parsed)
    problem_counts: dict[str, int] = {}
    for result in results:
        for problem in result["problems"]:
            problem_counts[problem] = problem_counts.get(problem, 0) + 1
    return {
        "valid_count": len(valid),
        "review_count": len(review),
        "invalid_count": len(invalid),
        "element_orders": element_orders,
        "potcar_orders": potcar_orders,
        "atom_counts": atom_counts,
        "adsorbate_index_sets": adsorbate_index_sets,
        "slab_index_sets": slab_index_sets,
        "problem_counts": dict(sorted(problem_counts.items())),
        "consistent_element_order": complete and len(element_orders) == 1,
        "consistent_potcar_order": complete and len(potcar_orders) <= 1,
        "consistent_atom_count": complete and len(atom_counts) == 1,
    }


def unique_lists(values: object) -> list[list[object]]:
    unique = []
    seen = set()
    for value in values:
        item = list(value)
        key = tuple(item)
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique
