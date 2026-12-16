"""Trajectory-level force calibration for independent labeled evaluation."""

import math
from collections import defaultdict
from typing import Annotated

from pydantic import Field, FiniteFloat, model_validator

from chem_compute_ml.mlp_fitting_data import MlpError, MlpInput, frame_groups


class ForceCalibration(MlpInput):
    coverage: Annotated[FiniteFloat, Field(gt=0, lt=1)]
    near_zero_ev_per_angstrom: Annotated[FiniteFloat, Field(gt=0)]
    coordination_cutoff_angstrom: Annotated[FiniteFloat, Field(gt=0, le=5)]
    force_bin_boundary_ev_per_angstrom: Annotated[FiniteFloat, Field(gt=0)]

    @model_validator(mode="after")
    def _ascending_force_boundaries(self):
        if self.near_zero_ev_per_angstrom >= self.force_bin_boundary_ev_per_angstrom:
            raise ValueError("near_zero limit must be below the force bin boundary")
        return self


def _independent_blocks(rows):
    from scipy.cluster.hierarchy import DisjointSet

    components = DisjointSet(range(len(rows)))
    owners = {}
    for index, (row, _) in enumerate(rows):
        for group in frame_groups(row):
            components.merge(index, owners.setdefault(group, index))
    groups = {}
    for component in components.subsets():
        splits = {rows[index][0].split for index in component}
        if len(splits) != 1:
            raise MlpError("mlp_calibration_cross_split_dependency")
        identity = (splits.pop(), min(component))
        groups.update(dict.fromkeys(component, identity))
    return groups


def _coverage(groups, coverage):
    from scipy.stats import binomtest

    admitted = defaultdict(list)
    unsupported = defaultdict(int)
    for (split, _), values in groups.items():
        if any(value is None for value in values):
            unsupported[split] += 1
        else:
            admitted[split].append(max(values))
    calibration = sorted(admitted["validation"])
    rank = math.ceil((len(calibration) + 1) * coverage)
    bound = calibration[rank - 1] if 1 <= rank <= len(calibration) else None
    test = admitted["test"]
    covered = sum(value <= bound for value in test) if bound is not None else None
    interval = None
    if covered is not None and test:
        confidence = binomtest(covered, len(test)).proportion_ci(0.95, method="exact")
        interval = [float(confidence.low), float(confidence.high)]
    return {
        "error_bound": bound,
        "calibration_groups": len(calibration),
        "test_groups": len(test),
        "unsupported_groups": dict(unsupported),
        "coverage_scope": "supported_test_groups",
        "coverage_status": (
            "insufficient_calibration_groups"
            if bound is None
            else "no_supported_test_groups"
            if not test
            else "conditional_on_support"
            if unsupported["test"]
            else "all_test_groups_supported"
        ),
        "test_coverage": None if covered is None or not test else covered / len(test),
        "test_coverage_95pct_interval": interval,
    }


def summarize_force_calibration(rows, records, spec):
    import numpy as np
    from ase.neighborlist import neighbor_list

    groups = defaultdict(lambda: defaultdict(list))
    blocks = _independent_blocks(rows)
    quantities = ("force_ev_per_angstrom", "energy_ev_per_atom", "stress_ev_per_angstrom3")
    strata = defaultdict(lambda: [0, 0, 0.0, 0, 0.0])
    for index, ((row, (atoms, _, reference, _)), record) in enumerate(
        zip(rows, records, strict=True)
    ):
        group = blocks[index]
        if record["status"] != "ok":
            for quantity in quantities:
                groups[quantity][group].append(None)
            continue
        forces = np.asarray(record["forces_ev_per_angstrom"])
        errors = np.linalg.norm(forces - reference, axis=1)
        actual_norms = np.linalg.norm(reference, axis=1)
        predicted_norms = np.linalg.norm(forces, axis=1)
        coordination = np.bincount(
            neighbor_list("i", atoms, spec.coordination_cutoff_angstrom), minlength=len(atoms)
        )
        energy = record.get("energy_error_ev_per_atom")
        groups["energy_ev_per_atom"][group].append(abs(energy) if energy is not None else None)
        groups["stress_ev_per_angstrom3"][group].append(record.get("stress_rmse_ev_per_angstrom3"))
        groups["force_ev_per_angstrom"][group].append(float(max(errors)))
        formula = atoms.get_chemical_formula()
        for i, symbol in enumerate(atoms.get_chemical_symbols()):
            norm = actual_norms[i]
            force_bin = (
                "near_zero"
                if norm < spec.near_zero_ev_per_angstrom
                else "below_boundary"
                if norm < spec.force_bin_boundary_ev_per_angstrom
                else "at_or_above_boundary"
            )
            for category, key in (
                ("element", symbol),
                ("composition", formula),
                ("structure_class", row.structure_class or "unknown"),
                ("trajectory", row.trajectory_id),
                ("force_bin", force_bin),
                ("coordination", str(coordination[i])),
            ):
                stat = strata[row.split, category, key]
                stat[0] += 1
                stat[2] += float(errors[i] ** 2)
                if norm < spec.near_zero_ev_per_angstrom:
                    stat[1] += 1
                if min(norm, predicted_norms[i]) >= spec.near_zero_ev_per_angstrom:
                    cosine = np.dot(forces[i], reference[i]) / (norm * predicted_norms[i])
                    stat[3] += 1
                    stat[4] += float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))

    coverage = {quantity: _coverage(groups[quantity], spec.coverage) for quantity in quantities}
    force = coverage["force_ev_per_angstrom"]
    return {
        "settings": spec.model_dump(mode="json"),
        "group": "connected_label_groups",
        "coverage_by_quantity": coverage,
        "evidence_kinds": sorted({row.source.evidence_kind for row, _ in rows}),
        **{key: value for key, value in force.items() if key != "error_bound"},
        "force_error_bound_ev_per_angstrom": force["error_bound"],
        "strata": [
            {
                "split": split,
                "category": kind,
                "key": key,
                "atoms": count,
                "near_zero_reference_atoms": near_zero,
                "force_vector_rmse_ev_per_angstrom": math.sqrt(error_sq / count),
                "direction_atoms": directions,
                "mean_angle_error_degrees": angle / directions if directions else None,
            }
            for (split, kind, key), (count, near_zero, error_sq, directions, angle) in sorted(
                strata.items()
            )
        ],
    }
