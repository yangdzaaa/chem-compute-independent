"""Canonical component constraints mapped through stable source site IDs."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any, cast

from chem_compute_core.project_scientific import ScientificEditError, checked_constraints


def constraints_from_ase(atoms: Any, identifiers: list[str]) -> list[dict[str, Any]]:
    from ase.constraints import FixAtoms, FixCartesian, FixScaled

    result: dict[str, dict[str, Any]] = {}
    for item in atoms.constraints:
        if not isinstance(item, (FixAtoms, FixCartesian, FixScaled)):
            raise ScientificEditError("source_constraint_type_not_supported")
        basis = "fractional" if isinstance(item, FixScaled) else "cartesian"
        group_mask = [True, True, True] if isinstance(item, FixAtoms) else item.mask.tolist()
        for index in item.index:
            mask = group_mask
            identifier = identifiers[int(index)]
            previous = result.get(identifier)
            if (
                previous
                and previous["basis"] != basis
                and not all(previous["mask"])
                and not all(mask)
            ):
                raise ScientificEditError("mixed_constraint_bases_not_supported")
            if previous:
                mask = [a or b for a, b in zip(previous["mask"], mask, strict=True)]
            result[identifier] = {"site_id": identifier, "mask": mask, "basis": basis}
    return checked_constraints(list(result.values()), identifiers)


def apply_geometry_constraints(
    atoms: Any, constraints: list[dict[str, Any]], identifiers: list[str]
) -> None:
    import numpy as np
    from ase.constraints import FixAtoms, FixCartesian, FixScaled

    checked = checked_constraints(constraints, identifiers)
    indices = {identifier: i for i, identifier in enumerate(identifiers)}
    if (
        any(item["basis"] == "fractional" and not all(item["mask"]) for item in checked)
        and np.linalg.matrix_rank(atoms.cell.array) != 3
    ):
        raise ScientificEditError("fractional_constraints_require_full_rank_cell")
    result = []
    fixed = []
    for item in checked:
        index = indices[item["site_id"]]
        if all(item["mask"]):
            fixed.append(index)
        elif item["basis"] == "cartesian":
            result.append(cast(Any, FixCartesian)(index, mask=item["mask"]))
        else:
            result.append(cast(Any, FixScaled)(index, mask=item["mask"]))
    if fixed:
        result.append(cast(Any, FixAtoms)(indices=fixed))
    atoms.set_constraint(result)


def transformed_mask(mask: list[bool], transform: Any) -> list[bool] | None:
    """Map row-vector displacements through a nonsingular basis change.

    The allowed rows remain independent. They span a set of coordinate axes
    exactly when the number of active columns equals the number of free rows.
    A skew a/b plane can therefore still represent freezing Cartesian z.
    """
    import numpy as np

    free = np.logical_not(mask)
    rows = np.asarray(transform)[free]
    active = np.any(np.abs(rows) > 1e-12 * np.abs(rows).max(axis=1, keepdims=True), axis=0)
    if active.sum() != free.sum():
        return None
    return [not component for component in active]


def target_constraints(
    geometry: Mapping[str, Any], format: str
) -> tuple[list[dict[str, Any]], list[str]]:
    import numpy as np

    constraints = copy.deepcopy(geometry["constraints"])
    if not constraints:
        return [], []
    if format in {"xyz", "cif"}:
        return [], ["constraints_not_representable_in_target"]
    desired_basis = "fractional" if format == "vasp" else "cartesian"
    cell = np.asarray(geometry["cell"])
    retained = []
    transform = None
    for item in constraints:
        if item["basis"] != desired_basis and not all(item["mask"]):
            if transform is None:
                if np.linalg.matrix_rank(cell) != 3:
                    raise ScientificEditError("fractional_constraints_require_full_rank_cell")
                transform = cell if desired_basis == "cartesian" else np.linalg.inv(cell)
            mapped = transformed_mask(item["mask"], transform)
            if mapped is None:
                continue
            item["mask"] = mapped
        item["basis"] = desired_basis
        retained.append(item)
    losses = (
        []
        if len(retained) == len(constraints)
        else ["constraint_basis_not_representable_in_target"]
    )
    return retained, losses


def prepare_constrained_export(atoms: Any, output_type: str) -> None:
    """Apply an equivalent component basis before ASE can silently ignore flags."""
    if not atoms.constraints or output_type == "traj":
        return
    if output_type not in {"vasp", "extxyz"}:
        raise ScientificEditError("constraints_not_representable_in_target")
    ids = [str(i) for i in range(len(atoms))]
    constraints, losses = target_constraints(
        {"constraints": constraints_from_ase(atoms, ids), "cell": atoms.cell.array},
        output_type,
    )
    if losses:
        raise ScientificEditError(losses[0])
    apply_geometry_constraints(atoms, constraints, ids)


def verify_constrained_export(before: Any, after: Any, output_type: str) -> None:
    """Check each staged frame before it is published under the requested name."""
    import numpy as np

    if not (
        np.array_equal(before.numbers, after.numbers)
        and np.array_equal(before.pbc, after.pbc)
        and np.allclose(before.cell, after.cell, atol=1e-8, rtol=0)
        and np.allclose(before.positions, after.positions, atol=1e-8, rtol=0)
    ):
        raise ScientificEditError("constrained_geometry_round_trip_mismatch")
    if output_type == "traj":
        from ase.io.jsonio import encode

        if encode(before.constraints) != encode(after.constraints):
            raise ScientificEditError("constraint_round_trip_mismatch")
    else:
        ids = [str(i) for i in range(len(before))]
        if constraints_from_ase(before, ids) != constraints_from_ase(after, ids):
            raise ScientificEditError("constraint_round_trip_mismatch")
