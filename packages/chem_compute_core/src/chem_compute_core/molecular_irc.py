"""Compare independently parsed, explicitly mapped IRC paths and optimized minima."""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.build import minimize_rotation_and_translation
from ase.data import covalent_radii
from scipy.spatial.distance import pdist

from .molecular_analysis import finite

ROLES = ("forward", "reverse", "reactant", "product")


def _rmsd(numbers, left, right):
    a, b = Atoms(numbers=numbers, positions=left), Atoms(numbers=numbers, positions=right)
    minimize_rotation_and_translation(a, b)
    return float(np.sqrt(np.mean(np.sum((a.positions - b.positions) ** 2, axis=1))))


def _graph(numbers, xyz, scale):
    radii = covalent_radii[numbers]
    pairs = np.triu_indices(len(numbers), 1)
    distances = pdist(xyz)
    if np.any(distances < 1e-6):
        raise ValueError("coincident_atoms")
    mask = distances <= scale * (radii[pairs[0]] + radii[pairs[1]])
    return np.column_stack(pairs)[mask].tolist()


def assess_paths(parameters, read):
    result = {"status": "blocked", "scientifically_qualified": False, "records": {}, "blockers": []}
    try:
        _match(parameters, read, result)
    except (ValueError, KeyError, IndexError, TypeError) as error:
        result["blockers"].append(str(error))
    return result


def _match(params, read, result):
    import networkx as nx

    sources = params["sources"]
    if set(sources) != set(ROLES):
        raise ValueError("both_paths_and_two_stationary_points_required")
    numbers = params["atomnos"]
    n = len(numbers)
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
    for role in ROLES:
        spec = sources[role]
        mapping = spec["atom_map"]
        if any(type(i) is not int for i in mapping) or sorted(mapping) != list(range(n)):
            raise ValueError(role + "_atom_map_not_bijective")
        data = read(spec, role)
        if data["state"] != state:
            raise ValueError(role + "_state_mismatch")
        frames = data.pop("frames")
        if not frames or (role in ROLES[:2] and len(frames) < 2):
            raise ValueError(role + "_frames_missing")
        if any(len(z) != n or [z[i] for i in mapping] != numbers for z, _ in frames):
            raise ValueError(role + "_atom_map_mismatch")
        xyz = np.asarray([coords for _, coords in frames], dtype=float)
        if xyz.shape != (len(frames), n, 3) or not np.isfinite(xyz).all():
            raise ValueError(role + "_invalid_frame")
        last = xyz[-1, mapping]
        records[role] = {
            **data,
            "atom_map": mapping,
            "frame_count": len(frames),
            "last_angstrom": last.tolist(),
            "bonds": _graph(numbers, last, scale),
        }
        if role in ROLES[:2]:
            records[role]["first_angstrom"] = xyz[0, mapping].tolist()
        else:
            modes = data["frequencies_cm1"]
            linear = np.linalg.matrix_rank(last - last.mean(axis=0), tol=1e-5) == 1
            if len(modes) != 3 * n - (5 if linear else 6) or any(
                not finite(v) or v <= 0 for v in modes
            ):
                raise ValueError(role + "_minimum_frequency_evidence_invalid")
            edges = params["expected_bonds"][role]
            if any(len(edge) != 2 or any(type(i) is not int for i in edge) for edge in edges):
                raise ValueError(role + "_invalid_expected_bonds")
            if sorted(sorted(edge) for edge in edges) != records[role]["bonds"]:
                raise ValueError(role + "_expected_connectivity_mismatch")
    if len({(rec["sha256"], rec["segment"]["segment_index"]) for rec in records.values()}) != 4:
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
        raise ValueError("same_or_indistinguishable_endpoints")
    assignment = {}
    for direction in ROLES[:2]:
        path = records[direction]
        distances = {
            r: _rmsd(numbers, path["last_angstrom"], records[r]["last_angstrom"]) for r in ROLES[2:]
        }
        path["rmsd_angstrom"] = distances
        matches = [
            r for r, d in distances.items() if d <= limit and path["bonds"] == records[r]["bonds"]
        ]
        if len(matches) != 1:
            raise ValueError(direction + "_endpoint_not_unique")
        assignment[direction] = matches[0]
    if len(set(assignment.values())) != 2:
        raise ValueError("same_endpoint")
    result.update(status="matched", assignment=assignment)
