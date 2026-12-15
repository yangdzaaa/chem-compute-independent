"""In-memory scientific regression with out-of-group predictions."""

import hashlib
import json
import platform
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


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


class GroupedRegression(_Record):
    operation: Literal["grouped_regression_v1"]
    features: list[Column] = Field(min_length=1)
    target: Column
    rows: list[Sample] = Field(min_length=2)
    candidates: list[Candidate] = Field(default_factory=list)
    seed: int = Field(ge=0, le=4294967295)
    folds: int = Field(ge=2, le=10)
    trees: int = Field(default=64, ge=2, le=256)


def _components(rows):
    from scipy.cluster.hierarchy import DisjointSet

    # A shared parent OR material joins records, including transitive overlaps.
    groups = DisjointSet(range(len(rows)))
    first = {}
    for i, row in enumerate(rows):
        for key in (("material", row.material_id), ("parent", row.parent_id)):
            groups.merge(i, first.setdefault(key, i))
    return [groups[i] for i in range(len(rows))]


def _metrics(rows):
    from sklearn.metrics import mean_absolute_error, root_mean_squared_error

    if not rows:
        return {"count": 0}
    y = [r["label"] for r in rows]
    pred = [r["prediction"] for r in rows]
    return dict(
        count=len(rows), mae=mean_absolute_error(y, pred), rmse=root_mean_squared_error(y, pred)
    )


def grouped_regression(raw):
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
    groups = _components(rows)
    if len(set(groups)) < batch.folds:
        raise ValueError("insufficient_independent_material_parent_groups")
    x = np.array([r.values for r in rows])
    y = np.array([r.label for r in rows])
    model = RandomForestRegressor(n_estimators=batch.trees, random_state=batch.seed, n_jobs=1)

    def predict(train, samples):
        model.fit(x[train], y[train])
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
    json.dumps(result, allow_nan=False)
    return result
