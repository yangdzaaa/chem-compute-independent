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
    reference: str | None = None
    settings_hash: str | None = None
    task_id: str | None = None
    source_sha256: str | None = Field(default=None, pattern="^[a-fA-F0-9]{64}$")
    material_class: str | None = None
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
    folds: int | None = Field(default=None, ge=2)
    leave_out_by: Literal["element", "material_class"] | None = None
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


def _strata(records):
    bins = {}
    for r in records:
        bins.setdefault((r["element"], r["species"]), []).append(r)
    reports = []
    for (element, species), items in bins.items():
        count = len({r["group"] for r in items})
        interval_stats = {}
        if all("lower" in r and "upper" in r for r in items):
            interval_stats = dict(
                empirical_coverage=sum(r["lower"] <= r["label"] <= r["upper"] for r in items)
                / len(items),
                mean_width=sum(r["upper"] - r["lower"] for r in items) / len(items),
            )
        reports.append(
            dict(
                **interval_stats,
                element=element,
                species=species,
                independent_groups=count,
                status="descriptive"
                if count >= 2 and element and species
                else "insufficient_support",
                **_metrics(items),
                baseline=dict(
                    method="training_median",
                    **_metrics([dict(r, prediction=r["baseline_prediction"]) for r in items]),
                ),
            )
        )
    return reports


def _check_groups(rows, field):
    sources = {}
    owners = {}
    partitions = {}
    for row in rows:
        if row.source_sha256:
            source = row.source_sha256.lower()
            if source in sources:
                raise ValueError(f"duplicate_source: {sources[source]} and {row.sample_id}")
            sources[source] = row.sample_id
        if not field:
            continue
        category = getattr(row, field)
        if (
            not category
            or category.lower() in {"unknown", "?", "n/a", "none"}
            or not row.rotation_group
            or not row.source_sha256
        ):
            raise ValueError(f"{row.sample_id}: require {field}, rotation_group and source_sha256")
        if field == "element":
            from ase.data import atomic_numbers

            if not atomic_numbers.get(category):
                raise ValueError(f"{row.sample_id}: invalid element {category}")
        for key in ("material_id", "parent_id", "rotation_group"):
            value = getattr(row, key)
            previous = owners.setdefault((key, value), row)
            if getattr(previous, field) != category:
                raise ValueError(
                    f"{key}={value} spans {field} categories: {previous.sample_id}={getattr(previous, field)}, {row.sample_id}={category}"
                )
        previous = partitions.setdefault(category, row)
        if previous.split != row.split:
            raise ValueError(
                f"{field}={category} split leakage: {previous.sample_id}={previous.split}, {row.sample_id}={row.split}"
            )


def _cv_splits(batch, rows, groups):
    from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

    if not batch.leave_out_by:
        if batch.folds is None or batch.folds > 10:
            raise ValueError("group_k_fold_requires_2_to_10_folds")
        if len(set(groups)) < batch.folds:
            raise ValueError("insufficient_independent_material_parent_groups")
        return GroupKFold(batch.folds).split(rows, groups=groups)
    categories = [getattr(row, batch.leave_out_by) for row in rows]
    counts = {}
    for category, group in zip(categories, groups, strict=True):
        counts.setdefault(category, set()).add(group)
    if len(counts) < 2:
        raise ValueError(f"insufficient_{batch.leave_out_by}_categories: {list(counts)}")
    if batch.folds is not None and batch.folds != len(counts):
        raise ValueError(
            f"folds={batch.folds} conflicts with {len(counts)} distinct training {batch.leave_out_by} categories"
        )
    for category, ids in counts.items():
        if len(ids) < 2:
            raise ValueError(
                f"insufficient independent groups for {batch.leave_out_by}={category}: {len(ids)}; require 2"
            )
    return LeaveOneGroupOut().split(rows, groups=categories)


def grouped_regression(raw, *, matrix_spec=None):
    import numpy as np
    import sklearn
    from sklearn.ensemble import RandomForestRegressor

    batch = GroupedRegression.model_validate(raw)
    names = [c.name for c in batch.features]
    if len(set(names)) != len(names) or batch.target.name in names:
        raise ValueError("duplicate_feature_or_target_leakage")
    rows = batch.rows
    contexts = {(r.settings_hash, r.reference) for r in rows}
    if len(contexts) != 1 or any(bool(a) != bool(b) for a, b in contexts):
        raise ValueError("mixed_or_incomplete_label_settings_or_reference")
    tasks = [r.task_id for r in rows if r.task_id]
    if tasks and (len(tasks) != len(rows) or len(set(tasks)) != len(tasks)):
        raise ValueError("duplicate_or_missing_label_task")
    seen = set()
    for row in rows + batch.candidates:
        if row.sample_id in seen or len(row.values) != len(names):
            raise ValueError(f"duplicate_sample_or_wrong_feature_count: {row.sample_id}")
        seen.add(row.sample_id)
    _check_groups(rows, batch.leave_out_by)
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
    for fold, (train, test) in enumerate(_cv_splits(batch, rows, groups)):
        held = [rows[i] for i in test]
        model.fit(x[train], y[train])
        results = predict(train, held)
        median = float(np.median(y[train]))
        for r, i in zip(results, test, strict=True):
            r.update(
                fold=fold,
                group=groups[i],
                label=rows[i].label,
                material_id=rows[i].material_id,
                parent_id=rows[i].parent_id,
                element=rows[i].element,
                species=rows[i].species,
                baseline_prediction=median,
            )
        summary = dict(fold=fold, **_metrics(results))
        if batch.leave_out_by:
            category = getattr(held[0], batch.leave_out_by)
            for prediction in results:
                prediction["held_out"] = category
            baseline = _metrics([dict(r, prediction=median) for r in results])
            summary.update(
                held_out=category,
                train_rows=len(train),
                test_rows=len(test),
                train_groups=len({groups[i] for i in train}),
                test_groups=len({groups[i] for i in test}),
                baseline=dict(method="training_median", value=median, **baseline),
            )
        folds.append(summary)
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
        oof_strata=_strata(predictions),
        label_context=dict(settings_hash=rows[0].settings_hash, reference=rows[0].reference)
        if rows[0].reference
        else None,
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
                baseline_prediction=float(np.median(y)),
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
            test_strata=_strata([r for r in predictions if r["split"] == "test"]),
            test_metrics=_metrics([r for r in predictions if r["split"] == "test"]),
            split="Explicit train/calibration/test with material, parent and rotation isolation",
            interpretation="OOF metrics on training only. Final forest fits train only. Group maximum absolute residual intervals. Tree spread is uncalibrated.",
        )
    if batch.leave_out_by:
        result.update(
            cv_method="LeaveOneGroupOut",
            leave_out_by=batch.leave_out_by,
            macro_mae=float(np.mean([fold["mae"] for fold in folds])),
            macro_baseline_mae=float(np.mean([fold["baseline"]["mae"] for fold in folds])),
            extrapolation_scope="Internal leave-category-out CV only. Counts use connected material, parent and rotation groups. Errors within folds are row-weighted.",
        )
        if not independent:
            result["split"] = "LeaveOneGroupOut by " + batch.leave_out_by
    if batch.verify_reload:
        result["reload"] = _roundtrip(model, batch.features, batch.rows + batch.candidates)
    if batch.export_model:
        from chem_compute_ml.portable_forest import export

        export(model, result, batch, matrix_spec)
    json.dumps(result, allow_nan=False)
    return result
