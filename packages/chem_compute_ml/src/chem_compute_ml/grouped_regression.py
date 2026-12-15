"""In-memory scientific regression with out-of-group predictions."""

import hashlib
import json
import platform
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from chem_compute_ml.split_calibration import components, intervals


class _Record(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
        str_strip_whitespace=True,
        str_min_length=1,
    )


class Column(_Record):
    name: str
    unit: str
    source: str


class Candidate(_Record):
    sample_id: str
    values: list[float]


class Sample(Candidate):
    material_id: str
    parent_id: str
    label: float
    rotation_group: str | None = None
    split: Literal["train", "calibration", "test"] | None = None
    element: str | None = None
    species: str | None = None


class GroupedRegression(_Record):
    operation: Literal["grouped_regression_v1"]
    features: list[Column] = Field(min_length=1)
    target: Column
    rows: list[Sample] = Field(min_length=2)
    candidates: list[Candidate] = Field(default_factory=list)
    seed: int = Field(ge=0, le=4294967295)
    folds: int = Field(ge=2, le=10)
    trees: int = Field(default=64, ge=2, le=256)
    coverage: float | None = Field(default=None, gt=0, lt=1)
    verify_reload: bool = False
    export_model: bool = False


def _roundtrip(model, features, samples):
    import numpy as np
    import skops.io as sio

    # Only load bytes created in this call. No external archive is accepted.
    schema = [f.model_dump() for f in features]
    blob = sio.dumps(dict(model=model, features=schema))
    restored = sio.loads(blob, trusted=["sklearn.tree._tree.Tree"])
    values = np.asarray([s.values for s in samples])
    if restored["features"] != schema or not np.array_equal(
        model.predict(values), restored["model"].predict(values)
    ):
        raise ValueError("grouped_regression_reload_drift")
    return dict(
        identical_predictions=True,
        checked_rows=len(samples),
        format="skops",
        preprocessing="identity in declared order and units",
        persisted=False,
    )


def _metrics(rows):
    from sklearn.metrics import mean_absolute_error, root_mean_squared_error

    if not rows:
        return {"count": 0}
    y = [r["label"] for r in rows]
    pred = [r["prediction"] for r in rows]
    return dict(
        count=len(rows), mae=mean_absolute_error(y, pred), rmse=root_mean_squared_error(y, pred)
    )


def grouped_regression(raw, *, matrix_spec=None):
    import numpy as np
    import sklearn
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import GroupKFold

    batch = GroupedRegression.model_validate(raw)
    names = [c.name for c in batch.features]
    if len(set(names)) != len(names) or batch.target.name in names:
        raise ValueError("duplicate_feature_or_target_leakage")
    rows = batch.rows
    seen = set()
    for row in rows + batch.candidates:
        if row.sample_id in seen or len(row.values) != len(names):
            raise ValueError(f"duplicate_sample_or_wrong_feature_count: {row.sample_id}")
        seen.add(row.sample_id)
    ids = components(rows)
    independent = batch.coverage is not None
    if independent:
        if {r.split for r in rows} != {"train", "calibration", "test"} or any(
            not (r.rotation_group and r.element and r.species) for r in rows
        ):
            raise ValueError("independent_split_requires_three_sets_rotation_element_species")
        rows = [r for r in rows if r.split == "train"]
    elif any(r.split for r in rows):
        raise ValueError("explicit_splits_require_coverage")
    groups = components(rows)
    if len(set(groups)) < batch.folds:
        raise ValueError("insufficient_independent_material_parent_groups")
    x = np.array([r.values for r in rows])
    y = np.array([r.label for r in rows])
    model = RandomForestRegressor(n_estimators=batch.trees, random_state=batch.seed, n_jobs=1)

    def predict(train, samples):
        low, high = x[train].min(axis=0), x[train].max(axis=0)
        values = np.array([r.values for r in samples])
        votes = np.array([tree.predict(values) for tree in model.estimators_])
        return [
            dict(
                sample_id=r.sample_id,
                prediction=float(mean),
                tree_std=float(std),
                outside_features=[names[j] for j in np.flatnonzero((v < low) | (v > high))],
            )
            for r, v, mean, std in zip(
                samples, values, votes.mean(axis=0), votes.std(axis=0), strict=True
            )
        ]

    predictions = []
    folds = []
    for fold, (train, test) in enumerate(GroupKFold(batch.folds).split(x, y, groups)):
        held = [rows[i] for i in test]
        model.fit(x[train], y[train])
        results = predict(train, held)
        for r, i in zip(results, test, strict=True):
            r.update(
                fold=fold,
                group=groups[i],
                label=rows[i].label,
                material_id=rows[i].material_id,
                parent_id=rows[i].parent_id,
            )
        folds.append(dict(fold=fold, **_metrics(results)))
        predictions.extend(results)
    by_id = {r["sample_id"]: r for r in predictions}
    request = batch.model_dump(mode="json")
    if independent or batch.candidates or batch.verify_reload or batch.export_model:
        model.fit(x, y)
    result = dict(
        request=request,
        request_sha256=hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest(),
        python=platform.python_version(),
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        estimator="RandomForestRegressor",
        parameters=model.get_params(),
        split="GroupKFold on connected material_id or parent_id",
        folds=folds,
        predictions=[by_id[r.sample_id] for r in rows],
        metrics=_metrics(predictions),
        outside_range_metrics=_metrics([r for r in predictions if r["outside_features"]]),
        within_range_metrics=_metrics([r for r in predictions if not r["outside_features"]]),
        candidates=predict(np.arange(len(rows)), batch.candidates) if batch.candidates else [],
        interpretation="OOF metrics only. Candidates use all labels. Marginal feature ranges and tree spread are uncalibrated screening diagnostics.",
    )
    if independent:
        held = [(g, r) for g, r in zip(ids, batch.rows, strict=True) if r.split != "train"]
        predictions = predict(np.arange(len(rows)), [r for _, r in held])
        for (group, row), pred in zip(held, predictions, strict=True):
            pred.update(
                group=group,
                split=row.split,
                element=row.element,
                species=row.species,
                label=row.label,
            )
        calibration = intervals(
            [dict(split="train", element=r.element) for r in rows] + predictions, batch.coverage
        )
        if "radius" in calibration:
            for candidate in result["candidates"]:
                candidate.update(
                    lower=candidate["prediction"] - calibration["radius"],
                    upper=candidate["prediction"] + calibration["radius"],
                )
        result.update(
            calibration=calibration,
            test_metrics=_metrics([r for r in predictions if r["split"] == "test"]),
            split="Explicit train/calibration/test with material, parent and rotation isolation",
            interpretation="OOF metrics on training only. Final forest fits train only. Group maximum absolute residual intervals. Tree spread is uncalibrated.",
        )
    if batch.verify_reload:
        result["reload"] = _roundtrip(model, batch.features, batch.rows + batch.candidates)
    if batch.export_model:
        from chem_compute_ml.portable_forest import export

        export(model, result, batch, matrix_spec)
    json.dumps(result, allow_nan=False)
    return result
