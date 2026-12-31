"""Adsorbate-only constraints from an unambiguous set of support atoms."""

from __future__ import annotations

import math
from typing import Any, cast


def adsorbate_vibration_policy(
    bare: dict[str, Any], system: dict[str, Any], *, max_match_distance_angstrom: float,
    periodic_boundary_flags: list[bool] | None = None,
    adsorbate_indices: list[int] | None = None, slab_indices: list[int] | None = None,
    atom_indices_index_base: int = 1,
) -> dict[str, Any]:
    import numpy as np
    from ase.geometry import get_distances
    from scipy.optimize import linear_sum_assignment

    from chem_compute_vasp.periodic_sampling import periodic_flags

    if not math.isfinite(max_match_distance_angstrom) or max_match_distance_angstrom <= 0:
        raise ValueError("adsorbate_vibration_match_distance_invalid")
    bare_elements = bare["atom_symbols"]
    system_elements = system["atom_symbols"]
    if not 0 < len(bare_elements) < len(system_elements):
        raise ValueError("adsorbate_vibration_requires_extra_atoms")
    if not np.allclose(bare["lattice"], system["lattice"], rtol=0, atol=1e-6):
        raise ValueError("adsorbate_vibration_lattice_mismatch")

    pbc = periodic_flags(periodic_boundary_flags) or [True, True, True]
    _, distances = cast(Any, get_distances)(
        system["cartesian"], bare["cartesian"], cell=system["lattice"], pbc=pbc,
    )
    compatible = np.equal.outer(system_elements, bare_elements) & (
        distances <= max_match_distance_angstrom
    )
    ads = {i - atom_indices_index_base for i in adsorbate_indices or []}
    support = {i - atom_indices_index_base for i in slab_indices or []}
    atoms = set(range(len(system_elements)))
    if (atom_indices_index_base not in {0, 1} or ads & support
            or not (ads | support) <= atoms or len(support) > len(bare_elements)
            or len(ads) > len(atoms) - len(bare_elements)):
        raise ValueError("adsorbate_vibration_invalid_atom_roles")
    if len(support) == len(bare_elements):
        ads = atoms - support
    if ads:
        compatible[sorted(ads)] = False
    try:
        rows, cols = linear_sum_assignment(np.where(compatible, distances, np.inf))
    except ValueError as exc:
        if ads:
            raise ValueError("adsorbate_vibration_atom_roles_inconsistent_with_match") from exc
        raise ValueError("adsorbate_vibration_slab_match_incomplete") from exc
    matches = {
        int(i): (int(j), float(distances[i, j])) for i, j in zip(rows, cols, strict=True)
    }
    mobile = sorted(set(range(len(system_elements))) - matches.keys())
    # An unmatched atom with even one edge could replace that bare atom's
    # assigned partner. The mobile set then depends on the chosen matching.
    if compatible[mobile].any():
        raise ValueError("adsorbate_vibration_mobile_set_ambiguous")
    if not support <= matches.keys():
        raise ValueError("adsorbate_vibration_atom_roles_inconsistent_with_match")
    if system["selective_dynamics"] and any(
        not all(system["selective_flags"][i]) for i in mobile
    ):
        raise ValueError("adsorbate_vibration_mobile_atoms_already_constrained")
    return {
        "status": "candidate",
        "algorithm": "element_matched_unique_mobile_set.v2",
        "periodic_boundary_flags": pbc,
        "periodicity_declared": periodic_boundary_flags is not None,
        "expected_mode_count": 3 * len(mobile),
        "index_base": 0,
        "max_match_distance_angstrom": max_match_distance_angstrom,
        "slab_matches": [
            {"system_index": i, "bare_index": j, "distance_angstrom": distance}
            for i, (j, distance) in sorted(matches.items())
        ],
        "selective_dynamics_policy": {
            "groups": [
                {"name": "slab", "role": "support", "indices": sorted(matches), "constraint": "fixed"},
                {"name": "adsorbate", "role": "adsorbate", "indices": mobile, "constraint": "mobile"},
            ]
        },
        "incar_candidates": {"IBRION": 5},
    }
