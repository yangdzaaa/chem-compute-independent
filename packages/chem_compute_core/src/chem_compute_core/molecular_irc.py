"""Compare independently parsed, explicitly mapped IRC paths and optimized minima."""

from __future__ import annotations

import re
from bisect import bisect_left
from collections import Counter
from collections.abc import Callable
from itertools import pairwise
from typing import Any

import numpy as np
from ase import Atoms
from ase.build import minimize_rotation_and_translation
from ase.data import chemical_symbols, covalent_radii
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist

from .molecular_analysis import finite

ROLES = ("forward", "reverse", "reactant", "product")


def printed_path_frames(frames, frame_offsets, point_offsets, completion, role):
    """Use the origin and one geometry printed within each consecutive point."""
    bounds = [bisect_left(frame_offsets, offset) for offset in (*point_offsets, completion)]
    if bounds[0] == 0 or any(a == b for a, b in pairwise(bounds)):
        raise ValueError(role + "_point_geometry_missing")
    return [frames[end - 1] for end in bounds]


def continuation_seed(record: dict[str, Any], role: str, settings: dict[str, Any]) -> dict[str, Any]:
    """Check geometry and state before writing a fresh molecular input."""
    if record.get("energy_scope", "molecular") != "molecular" or not record["frames"]:
        raise ValueError("molecular_irc_seed_required")
    check_model(record["route"], settings["electronic_model"])
    check_spin(record, settings.get("spin_tolerance"))
    numbers, coordinates = record["frames"][-1]
    charge, multiplicity = record["state"]
    if len(numbers) < 2 or any(not 0 < z < len(chemical_symbols) for z in numbers):
        raise ValueError("invalid_irc_seed_atoms")
    geometry = np.asarray(coordinates)
    if geometry.shape != (len(numbers), 3) or not np.isfinite(geometry).all():
        raise ValueError("invalid_irc_seed_geometry")
    electrons = sum(numbers) - charge
    if not 1 <= multiplicity <= electrons + 1 or (electrons - multiplicity + 1) % 2:
        raise ValueError("invalid_electronic_state")
    if record.get("custom_isotopes"):
        raise ValueError("irc_seed_requires_explicit_isotope_input")
    model = settings["electronic_model"]
    if model["environment"] != "gas" and (
        not re.fullmatch(r"[A-Za-z][A-Za-z0-9-]{0,39}", model["environment"])
        or not model.get("solvation_model")
    ):
        raise ValueError("irc_seed_requires_named_solvent_and_model")
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9+*().,_-]{0,79}", model[key])
           for key in ("method", "basis")) or model["basis"].casefold() in {"gen", "genecp"}:
        raise ValueError("irc_seed_requires_named_method_and_basis")
    if role == "transition_state":
        modes = record["frequencies_cm1"]
        linear = np.linalg.matrix_rank(geometry - geometry.mean(axis=0), tol=1e-5) == 1
        cutoff = settings["min_imaginary_cm1"]
        if not finite(cutoff) or cutoff <= 0:
            raise ValueError("positive_imaginary_frequency_threshold_required")
        if (
            len(modes) != 3 * len(numbers) - (5 if linear else 6)
            or any(not finite(mode) or mode == 0 for mode in modes)
            or len([mode for mode in modes if mode < 0]) != 1
            or min(modes, default=0) > -cutoff
        ):
            raise ValueError("irc_seed_requires_one_confirmed_imaginary_frequency")
    return {
        "charge": charge, "multiplicity": multiplicity, "atomnos": numbers,
        "coordinates": "\n".join(
            f"{chemical_symbols[z]} {x:.10f} {y:.10f} {v:.10f}"
            for z, (x, y, v) in zip(numbers, coordinates, strict=True)
        ),
    }


def mode_recovery(reason: str) -> dict[str, Any]:
    if reason == "printed_imaginary_displacement_unavailable":
        action = "recover_ts_frequency_displacement"
    elif reason == "imaginary_displacement_frame_mismatch":
        action = "verify_ts_geometry_and_atom_map"
    else:
        action = "review_ts_mode_before_preparing_both_directions"
    return dict(action=action, roles=list(ROLES[:2]))


def _recovery(result, reason):
    if "missing_roles" in result:
        return [dict(
            action="collect_or_prepare_irc_direction" if role in ROLES[:2] else "collect_or_prepare_minimum",
            roles=[role],
        ) for role in result["missing_roles"]]
    if source := result.get("failed_source"):
        role = source["role"]
        if "revision_mismatch" in reason:
            action = "verify_collected_output_revision"
        elif reason.endswith("_orca_trajectory_evidence_required"):
            action = "collect_or_review_orca_direction_trajectory"
        elif any(marker in reason for marker in ("termination", "incomplete_or_mixed_path", "point_geometry_missing")):
            action = "check_output_or_prepare_replacement_for_role"
        else:
            action = "verify_role_input_and_output_evidence"
        return [dict(action=action, roles=[role], source=source)]
    if reason == "irc_endpoint_assignment_mismatch" or reason.endswith("_endpoint_not_unique"):
        return [dict(action="verify_endpoint_geometries_and_atom_maps", roles=list(ROLES))]
    if reason in {"irc_energy_scope_mismatch", "irc_layer_model_mismatch"}:
        return [dict(action="verify_shared_energy_scope_and_layer_model", roles=list(ROLES))]
    return []


def _rmsd(numbers: list[int], left: ArrayLike, right: ArrayLike) -> float:
    a, b = Atoms(numbers=numbers, positions=left), Atoms(numbers=numbers, positions=right)
    align: Callable[[Atoms, Atoms], None] = minimize_rotation_and_translation
    align(a, b)
    return float(np.sqrt(np.mean(np.sum((a.positions - b.positions) ** 2, axis=1))))


def check_optimization_tail(
    frames: list[tuple[list[int], list[list[float]]]], starts: list[int], energy_end: int,
) -> None:
    """A final orientation may repeat the evaluated structure, never silently replace it."""
    if not starts or starts[0] >= energy_end:
        raise ValueError("optimization_geometry_before_energy_required")
    if starts[-1] < energy_end:
        return
    evaluated = next(i for i in reversed(range(len(starts))) if starts[i] < energy_end)
    numbers, reference = frames[evaluated]
    for atoms, xyz in frames[evaluated + 1:]:
        if atoms != numbers or not _rmsd(numbers, reference, xyz) <= 1e-5:
            raise ValueError("optimization_unevaluated_geometry")


def molecular_bonds(numbers: list[int], xyz: ArrayLike, scale: float) -> list[list[int]]:
    """Use the same ordered, nonperiodic ASE covalent-radius screen as IRC."""
    radii = covalent_radii[numbers]
    pairs = np.triu_indices(len(numbers), 1)
    distances = pdist(xyz)
    if np.any(distances < 1e-6):
        raise ValueError("coincident_atoms")
    mask = distances <= scale * (radii[pairs[0]] + radii[pairs[1]])
    return [[int(i), int(j)] for i, j in zip(pairs[0][mask], pairs[1][mask], strict=True)]


def expected_bonds(params: dict[str, Any], role: str) -> list[list[int]]:
    edges = params["expected_bonds"][role]
    if any(len(edge) != 2 or any(type(i) is not int for i in edge) for edge in edges):
        raise ValueError(role + "_invalid_expected_bonds")
    return sorted(sorted(edge) for edge in edges)


def species_changes(
    numbers: list[int], expected: list[list[int]], observed_numbers: list[int], observed: list[list[int]],
) -> dict[str, object]:
    """Describe changes in mapped connectivity, without assigning a bond order or charge."""
    before, after = Counter(numbers), Counter(observed_numbers)
    if list(numbers) != list(observed_numbers):
        return {
            "status": "composition_changed" if before != after else "atom_order_changed",
            "balanced": before == after,
            "missing_atoms": {chemical_symbols[z]: n for z, n in (before - after).items()},
            "extra_atoms": {chemical_symbols[z]: n for z, n in (after - before).items()},
        }
    old = {(min(i, j), max(i, j)) for i, j in expected}
    new = {(min(i, j), max(i, j)) for i, j in observed}
    if old == new:
        return {"status": "same_connectivity", "balanced": True}

    def fragments(edges: set[tuple[int, int]]) -> tuple[list[list[int]], set[tuple[int, ...]]]:
        rows, cols = zip(*edges, strict=True) if edges else ((), ())
        graph = coo_matrix((np.ones(len(edges)), (rows, cols)), shape=(len(numbers), len(numbers)))
        count, labels = connected_components(graph, directed=False)
        components: list[list[int]] = [[] for _ in range(count)]
        for atom, label in enumerate(labels):
            components[label].append(atom)
        degrees = Counter((*rows, *cols))
        waters = {tuple(group) for group in components
                  if len(group) == 3 and sorted(numbers[i] for i in group) == [1, 1, 8]
                  and all(degrees[i] == (2 if numbers[i] == 8 else 1) for i in group)}
        return components, waters

    previous, water_before = fragments(old)
    current, water_after = fragments(new)
    water = water_after - water_before
    split = len(current) > len(previous)
    broken, formed = old - new, new - old
    # A change of contact at one common center can leave a molecule intact.
    # Report only the indices, never infer a surface site or an oxidation state.
    switching = len(broken) == len(formed) == 1 and set(next(iter(formed))).intersection(next(iter(broken)))
    return {
        "status": "water_formed" if water else "dissociated" if split else
                  "attachment_changed" if switching else "connectivity_changed",
        "balanced": True, "dissociated": split, "fragments": current,
        "broken_bonds": [list(edge) for edge in sorted(broken)],
        "formed_bonds": [list(edge) for edge in sorted(formed)],
        "new_water_atoms": [list(ids) for ids in sorted(water)],
    }


def check_spin(record: dict[str, Any], tolerance: float | None) -> dict[str, Any]:
    target = (record["state"][1] ** 2 - 1) / 4
    value = record.get("s2")
    result = dict(expected=target, observed=value, tolerance=tolerance)
    if "s2_before" in record:
        result["before_annihilation"] = record["s2_before"]
    if tolerance is not None and (
        not finite(tolerance)
        or tolerance < 0
        or any(
            not finite(v) or abs(v - target) > tolerance
            for v in (value, record.get("s2_before", value))
        )
    ):
        raise ValueError("spin_missing_or_outside_tolerance")
    return result


def check_isotopes(expected: list[float], record: dict[str, Any], mapping: list[int]) -> list[float]:
    observed = record.get("isotope_masses_amu")
    if observed is None or len(observed) != len(mapping):
        raise ValueError("printed_isotope_masses_required")
    masses = [observed[i] for i in mapping]
    if any(
        not finite(value) or abs(value - mass) > 0.01
        for value, mass in zip(masses, expected, strict=True)
    ):
        raise ValueError("mapped_isotope_masses_mismatch")
    return masses


def mapped_frames(
    record: dict[str, Any], mapping: list[int], numbers: list[int], role: str,
) -> NDArray[np.float64]:
    """Apply the caller's canonical-to-printed atom map to every selected frame."""
    n = len(numbers)
    if any(type(i) is not int for i in mapping) or sorted(mapping) != list(range(n)):
        raise ValueError(role + "_atom_map_not_bijective")
    frames = record["frames"]
    if not frames or (role in ROLES[:2] and len(frames) < 2):
        raise ValueError(role + "_frames_missing")
    if any(len(z) != n or [z[i] for i in mapping] != numbers for z, _ in frames):
        raise ValueError(role + "_atom_map_mismatch")
    xyz = np.asarray([coords for _, coords in frames], dtype=float)
    if xyz.shape != (len(frames), n, 3) or not np.isfinite(xyz).all():
        raise ValueError(role + "_invalid_frame")
    return xyz[:, mapping]


def check_minimum_modes(record: dict[str, Any], last: NDArray[np.float64], role: str) -> None:
    modes = record["frequencies_cm1"]
    linear = np.linalg.matrix_rank(last - last.mean(axis=0), tol=1e-5) == 1
    if len(modes) != 3 * len(last) - (5 if linear else 6) or any(
        not finite(v) or v <= 0 for v in modes
    ):
        raise ValueError(role + "_minimum_frequency_evidence_invalid")


def check_model(route: str, model: dict[str, Any]) -> None:
    def has(word: str) -> re.Match[str] | None:
        return re.search(r"(?<![\w+-])" + re.escape(word) + r"(?![\w+-])", route, re.I)

    if not all(isinstance(model[k], str) and model[k].strip() for k in ("method", "basis", "environment")):
        raise ValueError("explicit_electronic_model_required")
    if not has(model["method"]) or not has(model["basis"]):
        raise ValueError("method_or_basis_not_confirmed")
    if model["environment"] == "gas":
        if re.search(r"scrf|cpcm|smd|cosmo|solvent", route, re.I):
            raise ValueError("unexpected_solvation")
    elif not has(model["environment"]):
        raise ValueError("solvation_keywords_not_confirmed")
    else:
        solvents = re.findall(
            r'(?i)\b(?:Solvent\s*=\s*|(?:SMD|CPCM|COSMO)\s*\(\s*)["\']?([^"\',()\s]+)', route,
        )
        if len({value.casefold() for value in solvents}) > 1:
            raise ValueError("conflicting_solvation_keywords")
    if "solvation_model" in model:
        solvation = model["solvation_model"]
        if (model["environment"] == "gas" or not isinstance(solvation, str)
            or not solvation.strip() or not has(solvation)):
            raise ValueError("solvation_model_not_confirmed")


def stereo_sign(numbers, record, center):
    if type(center) is not int or not 0 <= center < len(numbers):
        raise ValueError("invalid_stereo_center")
    neighbors = sorted(j if i == center else i for i, j in record["bonds"] if center in (i, j))
    if len(neighbors) != 4 or len({numbers[j] for j in neighbors}) != 4:
        raise ValueError("four_distinct_ligand_elements_required")
    coords = np.asarray(record["last_angstrom"], dtype=float)
    directions = coords[neighbors] - coords[center]
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    volume = float(np.linalg.det(directions[:3] - directions[3]))
    if not finite(volume) or abs(volume) < 1e-4:
        raise ValueError("ambiguous_stereo_geometry")
    return 1 if volume > 0 else -1


PathReader = Callable[[dict[str, Any], str], dict[str, Any]]


def assess_paths(parameters: dict[str, Any], read: PathReader) -> dict[str, Any]:
    result: dict[str, Any] = {"status": "blocked", "scientifically_qualified": False, "records": {}, "blockers": []}
    try:
        _match(parameters, read, result)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        reason = str(error)
        result["blockers"].append(reason)
        if advice := _recovery(result, reason):
            result["recovery"] = advice
    return result


def irc_witnesses(member: dict[str, Any]) -> list[dict[str, Any]]:
    """Compact per-role evidence for revisiting a barrier without copying trajectories."""
    irc = member.get("irc")
    if not irc:
        return []
    records = dict(irc.get("records", {}))
    if failed := irc.get("failed_source"):
        records.setdefault(failed["role"], failed)
    rows = []
    for role, record in records.items():
        segment = record.get("segment", {})
        rows.append({
            "species": member["species"], "index": member["index"], "ts_path": member.get("path"),
            "ts_sha256": member.get("sha256"), "ts_segment_index": member.get("segment_index"),
            "role": role, "match": irc.get("assignment", {}).get(role),
            "status": irc["status"], "blockers": irc["blockers"],
            "segment_index": segment.get("segment_index", record.get("segment_index")),
            "segment_sha256": segment.get("segment_sha256"),
            **{k: irc[k] for k in ("max_rmsd_angstrom", "origin_rmsd_angstrom", "bond_scale") if k in irc},
            **{k: record[k] for k in (
                "path", "sha256", "atom_map", "rmsd_angstrom", "state", "spin_check", "frame_count",
                "echoed_candidate_id", "trajectory", "optimization",
            ) if k in record},
        })
    return rows


def verify_thermal_source(spec: dict[str, Any], record: dict[str, Any], role: str) -> None:
    """Validate caller pins on every use, including cached or shared parses."""
    if "expected_sha256" in spec and spec["expected_sha256"] != record["sha256"]:
        raise ValueError(role + "_source_revision_mismatch")
    if "expected_segment_sha256" in spec and (
        not spec["expected_segment_sha256"]
        or spec["expected_segment_sha256"] != record["segment"].get("segment_sha256")
    ):
        raise ValueError(role + "_segment_revision_mismatch")
    if "candidate_id" in spec and (
        not spec["candidate_id"] or spec["candidate_id"] != record.get("echoed_candidate_id")
    ):
        prefix = "" if role in ("frequency", "stationary") else role + "_"
        raise ValueError(prefix + "candidate_title_missing_or_mismatched")


def _match(params, read, result):
    import networkx as nx

    sources = params["sources"]
    if set(sources) != set(ROLES):
        if missing := [role for role in ROLES if role not in sources]:
            result["missing_roles"] = missing
        raise ValueError("both_paths_and_two_stationary_points_required")
    expected = params.get("expected_assignment")
    if expected is not None and (
        not isinstance(expected, dict) or set(expected) != set(ROLES[:2])
        or sorted(expected.values()) != sorted(ROLES[2:])
    ):
        raise ValueError("expected_assignment_requires_opposite_endpoints")
    numbers = params["atomnos"]
    n = len(numbers)
    isotopes = params.get("isotope_masses_amu")
    if isotopes is not None and (
        not isinstance(isotopes, list) or len(isotopes) != n
        or any(not finite(mass) or mass <= 0 for mass in isotopes)
    ):
        raise ValueError("invalid_isotope_mass_inventory")
    scale, limit = params["bond_scale"], params["max_rmsd_angstrom"]
    state = [params["charge"], params["multiplicity"]]
    if not all(finite(v) and v > 0 for v in (limit, scale)):
        raise ValueError("positive_bond_scale_and_rmsd_limit_required")
    if n < 2 or any(type(z) is not int or not 0 < z < len(covalent_radii) for z in numbers):
        raise ValueError("invalid_atomic_numbers")
    electrons = sum(numbers) - state[0]
    if (
        any(type(v) is not int for v in state)
        or not 1 <= state[1] <= electrons + 1
        or (electrons - state[1] + 1) % 2
    ):
        raise ValueError("invalid_electronic_state")
    result.update(
        atomnos=numbers,
        charge=state[0],
        multiplicity=state[1],
        bond_scale=scale,
        max_rmsd_angstrom=limit,
    )
    records = result["records"]
    if isotopes is not None:
        result["isotope_masses_amu"] = isotopes
    model = params.get("electronic_model")
    if model is not None:
        result["electronic_model"] = model
    for role in ROLES:
        spec = sources[role]
        result["failed_source"] = {
            "role": role, "path": spec["path"], "segment_index": spec.get("segment_index"),
        }
        mapping = spec["atom_map"]
        if any(type(i) is not int for i in mapping) or sorted(mapping) != list(range(n)):
            raise ValueError(role + "_atom_map_not_bijective")
        data = read(spec, role)
        result["failed_source"]["sha256"] = data["sha256"]
        verify_thermal_source(spec, data, role)
        if "expected_trajectory_sha256" in spec and (
            data.get("trajectory", {}).get("sha256") != spec["expected_trajectory_sha256"]
        ):
            raise ValueError(role + "_trajectory_revision_mismatch")
        if "optimization" in spec:
            reference, linked = spec["optimization"], data.get("optimization")
            if not linked or ("expected_sha256" in reference and linked.get("sha256") != reference["expected_sha256"]):
                raise ValueError(role + "_optimization_revision_mismatch")
            verify_thermal_source(reference, linked, "optimization")
        if model is not None:
            try:
                check_model(data["route"], model)
            except ValueError as exc:
                raise ValueError(f"{role}_{exc}") from exc
        if data["state"] != state:
            raise ValueError(role + "_state_mismatch")
        if isotopes is not None:
            data["mapped_isotope_masses_amu"] = check_isotopes(isotopes, data, mapping)
        data["spin_check"] = check_spin(data, params.get("spin_tolerance"))
        xyz = mapped_frames(data, mapping, numbers, role)
        del data["frames"]
        last = xyz[-1]
        records[role] = {
            **data,
            "atom_map": mapping,
            "frame_count": len(xyz),
            "last_angstrom": last.tolist(),
            "bonds": molecular_bonds(numbers, last, scale),
        }
        if role in ROLES[:2]:
            records[role]["first_angstrom"] = xyz[0].tolist()
            if params.get("check_initial_direction"):
                records[role]["second_angstrom"] = xyz[1].tolist()
        else:
            check_minimum_modes(data, last, role)
            edges = expected_bonds(params, role)
            if edges != records[role]["bonds"]:
                records[role]["connectivity_change"] = species_changes(
                    numbers, edges, numbers, records[role]["bonds"],
                )
                raise ValueError(role + "_expected_connectivity_mismatch")
    result.pop("failed_source")
    scopes = {record.get("energy_scope", "molecular") for record in records.values()}
    if len(scopes) != 1:
        raise ValueError("irc_energy_scope_mismatch")
    scope = scopes.pop()
    if scope == "oniom":
        models = {record.get("layer_model", "").casefold() for record in records.values()}
        if len(models) != 1 or not next(iter(models)):
            raise ValueError("irc_layer_model_mismatch")
        result["layer_model"] = records["forward"]["layer_model"]
    result["energy_scope"] = scope
    if len({(rec["sha256"], rec["segment"]["segment_index"], rec.get("path_direction"))
            for rec in records.values()}) != 4:
        raise ValueError("independent_sources_required")
    result["origin_rmsd_angstrom"] = _rmsd(
        numbers, records["forward"]["first_angstrom"], records["reverse"]["first_angstrom"]
    )
    if result["origin_rmsd_angstrom"] > limit:
        raise ValueError("path_origins_disagree")

    def connectivity(role):
        graph = nx.Graph()
        graph.add_nodes_from((i, {"z": z}) for i, z in enumerate(numbers))
        graph.add_edges_from(records[role]["bonds"])
        return graph

    if nx.is_isomorphic(
        connectivity("forward"),
        connectivity("reverse"),
        node_match=nx.algorithms.isomorphism.categorical_node_match("z", None),
    ):
        if (
            "stereo_center" not in params
            or records["forward"]["bonds"] != records["reverse"]["bonds"]
        ):
            raise ValueError("same_or_indistinguishable_endpoints")
        for rec in records.values():
            rec["stereo_sign"] = stereo_sign(numbers, rec, params["stereo_center"])
        if records["forward"]["stereo_sign"] == records["reverse"]["stereo_sign"]:
            raise ValueError("same_endpoint_stereochemistry")
    assignment = {}
    for direction in ROLES[:2]:
        path = records[direction]
        distances = {
            r: _rmsd(numbers, path["last_angstrom"], records[r]["last_angstrom"]) for r in ROLES[2:]
        }
        path["rmsd_angstrom"] = distances
        matches = [
            r
            for r, d in distances.items()
            if d <= limit
            and path["bonds"] == records[r]["bonds"]
            and path.get("stereo_sign") == records[r].get("stereo_sign")
        ]
        if len(matches) != 1:
            raise ValueError(direction + "_endpoint_not_unique")
        assignment[direction] = matches[0]
    if len(set(assignment.values())) != 2:
        raise ValueError("same_endpoint")
    if expected is not None and assignment != expected:
        result["observed_assignment"] = assignment
        raise ValueError("irc_endpoint_assignment_mismatch")
    result.update(status="matched", assignment=assignment, connectivity_change=species_changes(
        numbers, records["reactant"]["bonds"], numbers, records["product"]["bonds"],
    ))


def cartesian_imaginary_mode(
    data: dict[str, Any], mode_cm1: float, frame: tuple[list[int], list[list[float]]], order: list[int],
) -> tuple[int, NDArray[np.float64], NDArray[np.float64]]:
    """Find one printed Cartesian vector on precisely the reviewed stationary frame."""
    matches = [i for i, f in enumerate(data.get("vibfreqs", [])) if finite(f) and f < 0 and abs(f - mode_cm1) <= 0.1]
    displacements = data.get("vibdisps") or []
    coordinates = data.get("atomcoords") or []
    if len(matches) != 1 or len(displacements) != len(data.get("vibfreqs", [])) or not coordinates:
        raise ValueError("printed_imaginary_displacement_unavailable")
    numbers, xyz = frame
    parsed = np.asarray(coordinates[-1], dtype=float)
    vector = np.asarray(displacements[matches[0]], dtype=float)
    observed_elements = data.get("atomnos") or []
    if (
        vector.shape != parsed.shape or parsed.shape != np.shape(xyz)
        or len(observed_elements) != len(numbers)
        or [observed_elements[i] for i in order] != numbers
        or not np.isfinite(vector).all()
        or not np.allclose(parsed[order], xyz, rtol=0, atol=2e-5)
    ):
        raise ValueError("imaginary_displacement_frame_mismatch")
    norm = np.linalg.norm(vector)
    if norm <= 1e-12:
        raise ValueError("imaginary_displacement_direction_unavailable")
    return matches[0], parsed, vector


def check_initial_direction(
    data: dict[str, Any], mode_cm1: float, frame: tuple[list[int], list[list[float]]],
    order: list[int], path: dict[str, Any], limit: float,
) -> dict[str, Any]:
    """Compare the signed change in pair distances, independent of rigid orientation."""
    if not finite(limit) or not 0 < limit <= 1:
        raise ValueError("invalid_irc_mode_overlap_threshold")
    index, parsed, vector = cartesian_imaginary_mode(data, mode_cm1, frame, order)
    norm = np.linalg.norm(vector)
    step = 1e-4 * vector / norm
    direction = pdist((parsed + step)[order]) - pdist((parsed - step)[order])
    overlap = {}
    for role in ROLES[:2]:
        rec = path["records"][role]
        tangent = pdist(rec["second_angstrom"]) - pdist(rec["first_angstrom"])
        length = np.linalg.norm(direction) * np.linalg.norm(tangent)
        if length <= 1e-13:
            raise ValueError("irc_initial_pair_distance_direction_unavailable:" + role)
        overlap[role] = float(direction @ tangent / length)
    if overlap["forward"] * overlap["reverse"] > -(limit * limit) or min(map(abs, overlap.values())) < limit:
        raise ValueError("irc_initial_displacements_off_imaginary_mode")
    return {"signed_overlap": overlap, "min_abs_overlap": limit, "coordinates": "pair_distances",
            "frequency_cm1": mode_cm1, "source_mode_index": index,
            "source_frequency_cm1": data["vibfreqs"][index]}
