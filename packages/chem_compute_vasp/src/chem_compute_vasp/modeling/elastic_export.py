"""Portable elastic review tables, not an automatic exclusion or qualification rule."""

from __future__ import annotations

import csv
import hashlib
from io import StringIO
from typing import Any

import numpy as np

_COMPONENTS = ("xx", "yy", "zz", "yz", "xz", "xy")
_STRAINS = ("epsilon_xx", "epsilon_yy", "epsilon_zz", "gamma_yz", "gamma_xz", "gamma_xy")


def _voigt(tensor: Any, *, strain: bool = False) -> list[float]:
    matrix = np.asarray(tensor, dtype=float)
    scale = 2 if strain else 1
    return [*matrix.diagonal(), scale * matrix[1, 2], scale * matrix[0, 2], scale * matrix[0, 1]]


def elastic_tables(
    points: list[dict[str, Any]], analysis: dict[str, Any], *, plan_id: str = "", record_hash: str = "",
) -> dict[str, Any]:
    """Attach measured-minus-fit residuals without using them to delete or refit points."""
    design = np.asarray([_voigt(p["strain_tensor"], strain=True) for p in points[1:]])
    measured = np.asarray([_voigt(p["stress_change_gpa"]) for p in points[1:]])
    stiffness = np.asarray(analysis["voigt_stiffness_gpa"])
    residuals = measured - design @ stiffness.T
    review = {}
    table = StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow([
        "key", "structure_sha256", "outcar_sha256", "xml_sha256", *_STRAINS,
        *(f"stress_{name}_GPa" for name in _COMPONENTS),
        *(f"residual_{name}_GPa" for name in _COMPONENTS), "redundant_direction",
    ])
    for index, point in enumerate(points):
        prefix = [point[name] for name in ("key", "structure_sha256", "outcar_sha256", "xml_sha256")]
        stress = _voigt(point["stress_gpa"])
        if index == 0:
            writer.writerow([*prefix, *([0] * 6), *stress, *([""] * 7)])
            continue
        row = index - 1
        residual = residuals[row]
        redundant = bool(np.linalg.matrix_rank(np.delete(design, row, axis=0)) == 6)
        maximum = float(np.max(np.abs(residual)))
        point.update(
            max_abs_residual_gpa=maximum, residual_voigt_gpa=residual.tolist(),
            redundant_direction=redundant,
        )
        if redundant:
            review[point["key"]] = maximum
        writer.writerow([*prefix, *design[row], *stress, *residual, redundant])

    point_data = table.getvalue()
    digest = hashlib.sha256(point_data.encode()).hexdigest()
    matrix = StringIO()
    writer = csv.writer(matrix, lineterminator="\n")
    writer.writerow([
        "tensile_stress_component", *(f"C_{name}_GPa" for name in _STRAINS),
        "fit_input_sha256", "points_csv_sha256", "plan_id", "analysis_record_sha256",
    ])
    for name, values in zip(_COMPONENTS, stiffness, strict=True):
        writer.writerow([name, *values, analysis["input_sha256"], digest, plan_id, record_hash])
    return {
        "stiffness_csv": matrix.getvalue(), "points_csv": point_data, "points_csv_sha256": digest,
        "stress_components": list(_COMPONENTS), "strain_components": list(_STRAINS),
        "stress_review_order": sorted(review, key=review.__getitem__, reverse=True),
        "residual_definition": "host_subtracted_stress_minus_linear_fit_GPa",
        "review_limit": (
            "Only redundant directions are sorted. Check both signs and the host; "
            "a large residual does not identify a unique bad calculation."
        ),
    }
