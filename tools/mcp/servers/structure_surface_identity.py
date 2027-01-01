"""Adsorption layer assignment, atom ordering and POSCAR constraint readback."""

from __future__ import annotations

import math
from pathlib import Path

from chem_compute_core.project_structure_surface import (
    DEFAULT_LAYER_TOLERANCE_ANGSTROM,
    periodic_normal_gap,
    surface_frame,
)
from chem_mcp_shared import JsonDict


def placement_frame(
    positions: list,
    cell: list,
    placement: JsonDict,
    height: float,
    origin: float,
) -> JsonDict:
    """Build and replay the same site from ordered source rows, not element labels."""
    import numpy as np
    from chem_compute_core.project_structure_surface import (
        local_displacements,
        local_site_frame,
        site_centroid,
    )

    sites = placement["site_indices"]
    if "vacancy" in placement:
        # A virtual site has no substrate atom. Use only its parent coordinate
        # and the same full-c unfolding as a directed atop placement.
        if sites or "local_frame" in placement:
            raise ValueError("candidate_vacancy_site_conflict")
        positions, sites = [placement["vacancy"]["removed_position_angstrom"]], [0]
    if "local_frame" not in placement:
        # POSCAR rounding can put a bottom-layer coordinate just below the
        # stored cut. Keep it on the same side within the replay tolerance.
        return dict(
            surface_normal=surface_frame(cell)[0],
            site_centroid=site_centroid(positions, cell, sites, origin=origin - 1e-7),
        )
    spec = placement["local_frame"]
    if not isinstance(spec, dict) or set(spec) != {"frame_indices", "outward_hint"}:
        raise ValueError("candidate_placement_local_frame_required")
    frame = local_site_frame(
        positions, cell, [True] * 3, spec["frame_indices"], sites, spec["outward_hint"]
    )
    displacement = height * np.asarray(frame["surface_normal"])
    nearest = local_displacements([displacement], cell, [True] * 3)[0]
    if not np.allclose(nearest, displacement, rtol=1e-10, atol=1e-10):
        raise ValueError("local_site_height_crosses_periodic_boundary")
    return frame


def normalize_adsorption_freeze_policy(raw_policy: object) -> JsonDict:
    if raw_policy is None:
        return {"mode": "preserve"}
    if not isinstance(raw_policy, dict):
        raise ValueError("freeze_policy must be an object")
    unknown = set(raw_policy) - {"mode", "layer_count", "layer_tolerance_angstrom"}
    if unknown:
        raise ValueError(f"unsupported freeze_policy fields: {', '.join(sorted(unknown))}")
    mode = raw_policy.get("mode")
    if mode not in {"preserve", "bottom_layers"}:
        raise ValueError("freeze_policy.mode must be 'preserve' or 'bottom_layers'")
    if mode == "preserve":
        if "layer_count" in raw_policy or "layer_tolerance_angstrom" in raw_policy:
            raise ValueError("preserve freeze_policy does not accept layer settings")
        return {"mode": "preserve"}
    layer_count = raw_policy.get("layer_count")
    if type(layer_count) is not int or layer_count < 1:
        raise ValueError("bottom_layers freeze_policy requires integer layer_count >= 1")
    raw_tolerance = raw_policy.get("layer_tolerance_angstrom", DEFAULT_LAYER_TOLERANCE_ANGSTROM)
    try:
        tolerance = float(raw_tolerance)
    except (TypeError, ValueError) as exc:
        raise ValueError("layer_tolerance_angstrom must be a positive finite number") from exc
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("layer_tolerance_angstrom must be a positive finite number")
    return {
        "mode": "bottom_layers",
        "layer_count": layer_count,
        "layer_tolerance_angstrom": tolerance,
    }


def infer_slab_layers(
    structure: JsonDict,
    substrate_indices: list[int],
    *,
    tolerance_angstrom: float,
) -> JsonDict:
    """Group substrate atoms into layers along the POSCAR's periodic surface normal."""
    normal, period = surface_frame(structure["lattice"])
    if not substrate_indices:
        raise ValueError("cannot identify slab layers without substrate atoms")
    atom_count = len(structure["cartesian"])
    if len(set(substrate_indices)) != len(substrate_indices) or any(
        index < 0 or index >= atom_count for index in substrate_indices
    ):
        raise ValueError("substrate indices must be unique and within the POSCAR atom range")
    vacuum_gap, origin, projection_by_source_index = periodic_normal_gap(
        structure["cartesian"],
        substrate_indices,
        normal,
        period,
        tolerance_angstrom=tolerance_angstrom,
    )
    ordered = sorted(projection_by_source_index.items(), key=lambda item: item[1])
    layers: list[JsonDict] = []
    layer_by_source_index: dict[int, int] = {}
    for atom_index, projection in ordered:
        if (
            not layers
            or projection - float(layers[-1]["projection_min_angstrom"]) > tolerance_angstrom
        ):
            layer_id = len(layers)
            layers.append(
                {
                    "layer_id": layer_id,
                    "source_atom_indices": [atom_index],
                    "projection_min_angstrom": projection,
                    "projection_max_angstrom": projection,
                    "projection_center_angstrom": projection,
                }
            )
        else:
            layer = layers[-1]
            indices = layer["source_atom_indices"]
            indices.append(atom_index)
            layer["projection_min_angstrom"] = min(
                float(layer["projection_min_angstrom"]), projection
            )
            layer["projection_max_angstrom"] = max(
                float(layer["projection_max_angstrom"]), projection
            )
            layer["projection_center_angstrom"] += (
                projection - layer["projection_center_angstrom"]
            ) / len(indices)
            layer_id = int(layer["layer_id"])
        layer_by_source_index[atom_index] = layer_id
    return {
        "surface_normal": normal,
        "normal_direction": "POSCAR c-positive",
        "periodic_normal_length_angstrom": period,
        "vacuum_gap_angstrom": vacuum_gap,
        "layer_tolerance_angstrom": tolerance_angstrom,
        "bottom_side": "first substrate layer after the largest periodic vacuum gap",
        "slab_projection_origin_angstrom": origin,
        "layers": layers,
        "layer_by_source_index": layer_by_source_index,
        "projection_by_source_index": projection_by_source_index,
    }


def adsorption_poscar_identity_map(
    normalized: JsonDict,
) -> tuple[list[JsonDict], list[int], list[int]]:
    identities = normalized.get("atom_identity") or []
    atom_symbols = normalized["atom_symbols"]
    if len(identities) != len(atom_symbols):
        raise ValueError("atom identity records must match the normalized POSCAR atom count")
    flags = normalized.get("selective_flags") or [[True, True, True] for _ in atom_symbols]
    if len(flags) != len(atom_symbols):
        raise ValueError("selective dynamics flags must match the normalized POSCAR atom count")
    identity_map = []
    adsorbate_indices = []
    fixed_indices = []
    for poscar_index, (identity, symbol, atom_flags) in enumerate(
        zip(identities, atom_symbols, flags, strict=True)
    ):
        role = identity.get("role")
        if role not in {"substrate", "adsorbate"}:
            raise ValueError(f"unsupported atom role in identity map: {role}")
        row = {
            "poscar_index": poscar_index,
            "role": role,
            "source_name": identity["source_name"],
            "source_sha256": identity["source_sha256"],
            "source_atom_index": int(identity["source_atom_index"]),
            "source_atom_count": int(identity["source_atom_count"]),
            "source_element": str(identity["source_element"]),
            "element": symbol,
            "selective_dynamics": ["T" if bool(value) else "F" for value in atom_flags],
        }
        if identity.get("layer_id") is not None:
            row["layer_id"] = int(identity["layer_id"])
        if "source_record_sha256" in identity:
            row["source_record_sha256"] = identity["source_record_sha256"]
            row["source_frame"] = identity["source_frame"]
        reasons = []
        if role == "substrate" and identity.get("freeze_policy_layer") is not None:
            reasons.append("bottom_layers_policy")
        if any(not bool(value) for value in atom_flags) and not reasons:
            reasons.append("source_selective_dynamics")
        if reasons:
            row["constraint_reasons"] = reasons
        identity_map.append(row)
        if role == "adsorbate":
            adsorbate_indices.append(poscar_index)
        if any(not bool(value) for value in atom_flags):
            fixed_indices.append(poscar_index)
    return identity_map, adsorbate_indices, fixed_indices


def read_poscar_selective_flag_tokens(path: Path, atom_count: int) -> tuple[bool, list[list[str]]]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 8:
        raise ValueError("POSCAR/CONTCAR has fewer than 8 lines")
    cursor = 7
    if not lines[cursor].strip().lower().startswith("s"):
        return False, []
    cursor += 2
    flag_tokens: list[list[str]] = []
    for index in range(atom_count):
        line_index = cursor + index
        if line_index >= len(lines):
            flag_tokens.append([])
            continue
        parts = lines[line_index].split()
        flag_tokens.append([token.upper() for token in parts[3:6]])
    return True, flag_tokens


def complete_source_indices(rows: list[JsonDict]) -> bool:
    """Each parent atom contributes exactly one row, including repeated elements."""
    count = len(rows)
    return (
        count > 0
        and all(
            type(row["source_atom_count"]) is int
            and row["source_atom_count"] == count
            and type(row["source_atom_index"]) is int
            for row in rows
        )
        and {row["source_atom_index"] for row in rows} == set(range(count))
    )


def verify_adsorption_poscar_roundtrip(
    *,
    normalized: JsonDict,
    parsed: JsonDict,
    poscar_path: Path,
    identity_map: list[JsonDict],
    freeze_policy: JsonDict,
    fixed_source_indices: set[int],
    layer_by_source_index: dict[int, int],
) -> JsonDict:
    blockers = []
    expected_symbols = normalized["atom_symbols"]
    actual_symbols = parsed["atom_symbols"]
    atom_count = len(expected_symbols)
    expected_identities = normalized.get("atom_identity") or []
    expected_flags = normalized.get("selective_flags") or [
        [True, True, True] for _ in range(atom_count)
    ]
    if len(expected_flags) != atom_count or any(len(flags) != 3 for flags in expected_flags):
        blockers.append("expected_selective_dynamics_shape_mismatch")
    if len(identity_map) != atom_count or [row["poscar_index"] for row in identity_map] != list(
        range(atom_count)
    ):
        blockers.append("atom_identity_map_index_mismatch")
    if len(expected_identities) != atom_count:
        blockers.append("atom_identity_source_map_mismatch")
    source_groups: dict[tuple[str, str], list[JsonDict]] = {}
    for row in identity_map:
        key = (str(row["source_name"]), str(row["source_sha256"]))
        source_groups.setdefault(key, []).append(row)
        poscar_index = int(row["poscar_index"])
        if (
            row["source_element"] != row["element"]
            or poscar_index < 0
            or poscar_index >= atom_count
            or (0 <= poscar_index < atom_count and row["element"] != expected_symbols[poscar_index])
            or row["selective_dynamics"]
            != (
                ["T" if value else "F" for value in expected_flags[poscar_index]]
                if 0 <= poscar_index < len(expected_flags)
                else []
            )
        ):
            blockers.append("atom_identity_source_element_mismatch")
        if poscar_index < len(expected_identities):
            expected_identity = expected_identities[poscar_index]
            if any(
                row[field] != expected_identity[identity_field]
                for field, identity_field in (
                    ("role", "role"),
                    ("source_name", "source_name"),
                    ("source_sha256", "source_sha256"),
                    ("source_atom_index", "source_atom_index"),
                    ("source_atom_count", "source_atom_count"),
                    ("source_element", "source_element"),
                )
            ):
                blockers.append("atom_identity_source_map_mismatch")
            expected_layer = expected_identity.get("layer_id")
            if expected_layer is not None and row.get("layer_id") != expected_layer:
                blockers.append("atom_identity_source_map_mismatch")
    for rows in source_groups.values():
        if not complete_source_indices(rows):
            blockers.append("atom_identity_source_index_mismatch")
    if actual_symbols != expected_symbols or len(parsed["cartesian"]) != atom_count:
        blockers.append("poscar_atom_order_mismatch")
    max_coordinate_error = 0.0
    if len(parsed["cartesian"]) == atom_count:
        max_coordinate_error = max(
            (
                abs(float(expected) - float(actual))
                for expected_row, actual_row in zip(
                    normalized["cartesian"], parsed["cartesian"], strict=True
                )
                for expected, actual in zip(expected_row, actual_row, strict=True)
            ),
            default=0.0,
        )
        if max_coordinate_error > 1e-7:
            blockers.append("poscar_coordinate_roundtrip_mismatch")
    actual_flags = parsed.get("selective_flags") or [[True, True, True] for _ in range(atom_count)]
    selective_present, raw_flag_tokens = read_poscar_selective_flag_tokens(poscar_path, atom_count)
    expected_selective = bool(normalized.get("selective_dynamics"))
    if freeze_policy["mode"] == "bottom_layers":
        expected_selective = True
    raw_flags_valid = (
        len(raw_flag_tokens) == atom_count
        and all(
            len(tokens) == 3 and all(token in {"T", "F"} for token in tokens)
            for tokens in raw_flag_tokens
        )
        if selective_present
        else not expected_selective and not raw_flag_tokens
    )
    raw_flags = (
        [[token == "T" for token in tokens] for tokens in raw_flag_tokens]
        if selective_present
        else [[True, True, True] for _ in range(atom_count)]
    )
    if (
        selective_present != expected_selective
        or not raw_flags_valid
        or len(actual_flags) != atom_count
        or actual_flags != expected_flags
        or raw_flags != expected_flags
    ):
        blockers.append("poscar_selective_dynamics_roundtrip_mismatch")

    substrate_indices = {
        int(row["poscar_index"]) for row in identity_map if row["role"] == "substrate"
    }
    adsorbate_indices = {
        int(row["poscar_index"]) for row in identity_map if row["role"] == "adsorbate"
    }
    if substrate_indices & adsorbate_indices or substrate_indices | adsorbate_indices != set(
        range(atom_count)
    ):
        blockers.append("atom_roles_do_not_partition_poscar")
    actual_fixed_indices = {
        index for index, flags in enumerate(actual_flags) if any(not bool(value) for value in flags)
    }
    if actual_fixed_indices - substrate_indices:
        blockers.append("non_substrate_atom_is_constrained")
    if freeze_policy["mode"] == "bottom_layers":
        expected_policy_fixed = {
            int(row["poscar_index"])
            for row in identity_map
            if row["role"] == "substrate" and int(row["source_atom_index"]) in fixed_source_indices
        }
        for poscar_index in expected_policy_fixed:
            if actual_flags[poscar_index] != [False, False, False]:
                blockers.append("selected_bottom_layer_atom_not_fully_fixed")
                break
        if actual_fixed_indices & adsorbate_indices:
            blockers.append("adsorbate_atom_is_constrained")
        for row in identity_map:
            if row["role"] == "substrate":
                expected_layer = layer_by_source_index.get(int(row["source_atom_index"]))
                if row.get("layer_id") != expected_layer:
                    blockers.append("substrate_layer_identity_mismatch")
                    break
    checks = {
        "identity_map_is_complete_and_ordered": "pass"
        if not any(issue.startswith("atom_identity_") for issue in blockers)
        else "fail",
        "elements_and_atom_order_roundtrip": "pass"
        if "poscar_atom_order_mismatch" not in blockers
        else "fail",
        "coordinates_roundtrip": "pass"
        if "poscar_coordinate_roundtrip_mismatch" not in blockers
        else "fail",
        "selective_dynamics_marker_roundtrip": "pass"
        if selective_present == expected_selective
        else "fail",
        "selective_dynamics_tokens_are_T_or_F": "pass" if raw_flags_valid else "fail",
        "selective_dynamics_roundtrip": "pass"
        if "poscar_selective_dynamics_roundtrip_mismatch" not in blockers
        else "fail",
        "all_constrained_atoms_are_substrate": "pass"
        if "non_substrate_atom_is_constrained" not in blockers
        else "fail",
    }
    if freeze_policy["mode"] == "bottom_layers":
        checks["bottom_layers_are_fully_fixed"] = (
            "pass"
            if not any(
                issue in blockers
                for issue in (
                    "selected_bottom_layer_atom_not_fully_fixed",
                    "substrate_layer_identity_mismatch",
                )
            )
            else "fail"
        )
        checks["adsorbate_remains_mobile"] = (
            "pass" if "adsorbate_atom_is_constrained" not in blockers else "fail"
        )
    return {
        "status": "verified" if not blockers else "blocked",
        "checks": checks,
        "blockers": sorted(set(blockers)),
        "atom_count": atom_count,
        "max_coordinate_error_angstrom": max_coordinate_error,
        "fixed_atom_indices": sorted(actual_fixed_indices),
    }
