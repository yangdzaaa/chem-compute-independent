"""Resolve declared label and prediction scales without converting observations."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

from chem_compute_ml.grouped_regression import missing_group_label

if TYPE_CHECKING:
    from chem_compute_ml.dataset_ops import DatasetSnapshot


def target_unit(unit: object, expected: str | None = None) -> str:
    """Preserve the declared scale. Only the two dimensionless names are equivalent."""
    if (
        not isinstance(unit, str) or not unit or unit != unit.strip()
        or not unit.isprintable() or missing_group_label(unit)
    ):
        raise ValueError("target unit must be explicit, nonempty and trimmed")
    if expected is not None and unit != expected and {unit, expected} != {"1", "dimensionless"}:
        raise ValueError(f"target unit mismatch: {expected!r} and {unit!r}, no implicit conversion")
    return expected or unit


def prediction_unit(data: Mapping[str, object], expected: str | None = None) -> str | None:
    """Acquisition scores and resource charges have independent units."""
    for key in ("unit", "target_unit", "prediction_unit"):
        if key in data:
            expected = target_unit(data[key], expected)
    if "uncertainty_unit" in data:
        # A stated uncertainty scale alone does not identify the predicted quantity.
        target_unit(data["uncertainty_unit"], expected)
    return expected


def validate_prediction_pool(
    rows: Iterable[Mapping[str, object]], *, target_column: str, model_unit: str | None,
    metrics: Mapping[str, float], objective_unit: str | None = None,
    excluded_attempts: bool = False,
    uncertainty_sources: Iterable[Mapping[str, object]] = (),
) -> None:
    # Legacy previews named their target-scale error metric explicitly in eV.
    if metrics.keys() & {"mae_ev", "rmse_ev"}:
        model_unit = target_unit("eV", model_unit)
    if objective_unit is not None and model_unit is not None:
        target_unit(model_unit, objective_unit)
    sigma_unit = objective_unit or model_unit
    for source in uncertainty_sources:
        if "uncertainty_unit" in source:
            sigma_unit = target_unit(source["uncertainty_unit"], sigma_unit)
    scale = objective_unit
    missing = False
    for row in rows:
        if "uncertainty_unit" in row:
            sigma_unit = target_unit(row["uncertainty_unit"], sigma_unit)
        if objective_unit is None and "prediction" not in row:
            # Legacy score-only rows may use "unit" for acquisition utility.
            continue
        if row.get("target_column", target_column) != target_column:
            raise ValueError("candidate target differs from model output target")
        if excluded_attempts and row.get("prediction") is None:
            # A failed row need not have a prediction. It still cannot
            # declare a conflicting scale. Ranking requires a finite value.
            prediction_unit(row, objective_unit)
            continue
        # A neighbouring row cannot supply missing evidence for this prediction.
        declared = prediction_unit(row, model_unit)
        if declared is not None:
            scale = target_unit(declared, scale)
        else:
            missing = True
    # Old score-only orderings had no physical objective and no unit metadata.
    if missing and scale is not None:
        raise ValueError("a declared prediction unit is required for every candidate")
    if sigma_unit is not None and scale is not None:
        target_unit(sigma_unit, scale)


def target_scale(
    snapshot: DatasetSnapshot, headers: tuple[str, ...], spec: Mapping[str, object], unit: str | None,
) -> tuple[str, str] | None:
    """Resolve only explicitly bound metadata or the literal target/target_unit pair."""
    recipe = snapshot.feature_recipe
    occupied = {
        recipe.target_column, *recipe.feature_columns, snapshot.split_strategy.split_column,
        *snapshot.group_columns,
    }
    if "unit_column" in spec:
        column = spec["unit_column"]
        if not isinstance(column, str) or not column.strip() or column not in headers:
            raise ValueError(f"unit_column must name an existing CSV column: {column!r}")
        if column in occupied:
            raise ValueError(f"unit_column must be separate metadata: {column!r}")
        if unit is None:
            raise ValueError("target_spec.unit_column requires target_spec.unit or model_output_contract.target_unit")
        return column, unit
    if unit and recipe.target_column == "target" and "target_unit" in headers and "target_unit" not in occupied:
        return "target_unit", unit
    return None


def check_target_scale(
    row: Mapping[str, str], scale: tuple[str, str] | None, record: int, split: str,
) -> None:
    if scale:
        column, expected = scale
        actual = row[column]
        try:
            target_unit(actual, expected)
        except ValueError as exc:
            detail = repr(actual[:64]) if actual.strip() else "missing"
            raise ValueError(
                f"CSV record {record} ({split}) {column}: expected {expected!r}, got {detail}; "
                "check the recorded scale and re-freeze; no implicit conversion"
            ) from exc
