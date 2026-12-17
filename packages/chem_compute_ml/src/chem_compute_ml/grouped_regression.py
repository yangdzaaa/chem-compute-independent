"""In-memory scientific regression with out-of-group predictions."""

import hashlib
import json
import platform
from datetime import datetime
from itertools import islice
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from chem_compute_ml.split_calibration import components, intervals

ModelFamily = Literal["random_forest", "xgboost", "lightgbm", "catboost", "sisso", "pysr"]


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


class LabelEvidence(_Record):
    kind: Literal["dft", "electronic_structure", "mlp", "mkm"]
    method: str
    unit: str
    artifact_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    observation_id: str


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
    reference_available_at: str | None = None
    label_evidence: LabelEvidence | None = Field(default=None, exclude_if=lambda value: value is None)


class SymbolicOptions(_Record):
    operators: list[Literal["+", "-", "*", "/"]] = Field(min_length=1, max_length=4)
    iterations: int = Field(default=8, ge=1, le=25)
    max_complexity: int = Field(default=9, ge=3, le=15)
    training_rmse_tolerance: float = Field(default=0.0, ge=0)


class TuningOptions(_Record):
    """Bounded Optuna search performed inside each outer validation fold."""

    n_trials: int = Field(default=8, ge=1, le=64)
    inner_folds: int = Field(default=2, ge=2, le=5)
    seed: int = Field(default=0, ge=0, le=4294967295)
    timeout_seconds: float | None = Field(default=None, gt=0, le=300)
    prune_after_fold: bool = True
    study_name: str | None = None
    completed_trials: list[dict] = Field(default_factory=list, max_length=64)
    search_space: dict[str, list] = Field(default_factory=dict)


class GroupedRegression(_Record):
    select_k: int | None = Field(default=None, ge=1)
    permutation_repeats: int = Field(default=0, ge=0, le=100)
    operation: Literal["grouped_regression_v1"]
    features: list[Column] = Field(min_length=1)
    target: Column
    rows: list[Sample] = Field(min_length=2)
    candidates: list[Candidate] = Field(default_factory=list)
    seed: int = Field(ge=0, le=4294967295)
    folds: int | None = Field(default=None, ge=2)
    leave_out_by: Literal["element", "material_class", "parent_id", "material_id"] | None = None
    trees: int = Field(default=64, ge=2, le=256)
    coverage: float | None = Field(default=None, gt=0, lt=1)
    verify_reload: bool = False
    export_model: bool = False
    prospective_holdout: bool = False
    model_family: ModelFamily = Field(
        default="random_forest", exclude_if=lambda value: value == "random_forest"
    )
    symbolic: SymbolicOptions | None = Field(default=None, exclude_if=lambda value: value is None)
    export_bayesian_reference: bool = Field(default=False, exclude_if=lambda value: not value)
    tuning: TuningOptions | None = Field(default=None, exclude_if=lambda value: value is None)


def timestamp(value):
    try:
        result = datetime.fromisoformat(value)
        if result.utcoffset() is not None:
            return result
    except (TypeError, ValueError, OverflowError):
        pass
    raise ValueError("reference_timestamp_requires_timezone")


def _dataset_version(batch):
    partitions = {}
    times = {}
    for row in batch.rows:
        split = row.split or "grouped_cv"
        partitions.setdefault(split, []).append(row.model_dump(mode="json"))
        if row.reference_available_at is not None:
            times[row.sample_id] = timestamp(row.reference_available_at)
    historical = [row for row in batch.rows if row.split != "test"]
    held = [row for row in batch.rows if row.split == "test"]
    cutoff = None
    first_test = None
    status = "unverified"
    if historical and all(row.sample_id in times for row in historical):
        cutoff = max(times[row.sample_id] for row in historical)
        if held and all(row.sample_id in times for row in held):
            first_test = min(times[row.sample_id] for row in held)
            status = "prospective_timing_declared" if cutoff < first_test else "temporal_overlap"
    if batch.prospective_holdout and status != "prospective_timing_declared":
        raise ValueError("prospective_holdout_requires_nonoverlapping_label_times")
    parts = {
        split: dict(
            count=len(rows),
            sha256=hashlib.sha256(
                json.dumps(sorted(rows, key=lambda row: row["sample_id"]), sort_keys=True).encode()
            ).hexdigest(),
        )
        for split, rows in partitions.items()
    }
    return dict(
        sha256=hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest(),
        partitions=parts,
        timing=status,
        training_and_calibration_latest=cutoff.isoformat() if cutoff else None,
        test_earliest=first_test.isoformat() if first_test else None,
    )


def _roundtrip(model, features, samples, selected):
    import numpy as np
    import skops.io as sio

    # Only load bytes created in this call. No external archive is accepted.
    schema = [features[i].model_dump() for i in selected]
    blob = sio.dumps(dict(model=model, features=schema))
    restored = sio.loads(blob, trusted=["sklearn.tree._tree.Tree"])
    values = np.asarray([s.values for s in samples])[:, selected]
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


def label_provenance(batch):
    """Bind declared label rows separately from their descriptor sources."""
    from chem_compute_ml.matrix_regression import digest

    entries = [row.label_evidence for row in batch.rows]
    supplied = [row for row in entries if row is not None]
    if not supplied:
        return None
    if len(supplied) != len(entries) or any(
        not row.reference or not row.settings_hash for row in batch.rows
    ):
        raise ValueError("incomplete_label_provenance")
    cohort = {(row.kind, row.method, row.unit) for row in supplied}
    if len(cohort) != 1 or supplied[0].unit != batch.target.unit:
        raise ValueError("mixed_label_provenance_or_target_unit")
    if len({(row.artifact_sha256, row.observation_id) for row in supplied}) != len(supplied):
        raise ValueError("duplicate_label_observation")
    first = supplied[0]
    by_id = {row.sample_id: row.label_evidence.model_dump(mode="json") for row in batch.rows}
    return dict(
        kind=first.kind, method=first.method, unit=first.unit, observations=len(by_id),
        binding_sha256=digest(by_id), source_verified=False,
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
    if batch.leave_out_by in ("parent_id", "material_id"):
        if len(counts) < 3:
            raise ValueError("insufficient independent groups for " + batch.leave_out_by)
        return LeaveOneGroupOut().split(rows, groups=categories)
    for category, ids in counts.items():
        if len(ids) < 2:
            raise ValueError(
                f"insufficient independent groups for {batch.leave_out_by}={category}: {len(ids)}; require 2"
            )
    return LeaveOneGroupOut().split(rows, groups=categories)


def _build_regressor(batch, overrides=None):
    """Create a sklearn-compatible regressor without silently substituting a backend."""
    family = batch.model_family
    params = dict(overrides or {})
    if family == "random_forest":
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(
            n_estimators=batch.trees, random_state=batch.seed, n_jobs=1, **params
        )
    # PySR can provision a Julia runtime during import. Both symbolic workflows
    # need an explicit operator, unit and runtime contract before fitting.
    if family == "sisso" or (family == "pysr" and batch.symbolic is None):
        raise ValueError(f"symbolic_regression_requires_external_workflow:{family}")
    if family == "pysr":
        from chem_compute_ml.symbolic_regression import SymbolicRegressor

        return SymbolicRegressor(batch)
    try:
        if family == "xgboost":
            from xgboost import XGBRegressor

            return XGBRegressor(
                n_estimators=batch.trees,
                random_state=batch.seed,
                n_jobs=1,
                objective="reg:squarederror",
                device="cpu",
                enable_categorical=False,
                **params,
            )
        if family == "lightgbm":
            from lightgbm import LGBMRegressor

            return LGBMRegressor(
                n_estimators=batch.trees,
                random_state=batch.seed,
                n_jobs=1,
                verbosity=-1,
                device_type="cpu",
                **params,
            )
        if family == "catboost":
            from catboost import CatBoostRegressor

            return CatBoostRegressor(
                iterations=batch.trees,
                random_seed=batch.seed,
                thread_count=1,
                task_type="CPU",
                verbose=False,
                allow_writing_files=False,
                **params,
            )
    except (ImportError, OSError) as exc:
        raise ValueError(f"model_family_unavailable:{family}") from exc
    raise ValueError(f"model_family_unavailable:{family}")


def _tune_model(batch, x, y, groups, train_indices):
    """Tune only on an outer-fold training partition and return a replayable receipt."""
    if batch.tuning is None:
        return {}, None
    if batch.model_family in ("sisso", "pysr"):
        raise ValueError("tuning_requires_numeric_model_family")
    import time

    import numpy as np

    try:
        import optuna
    except (ImportError, OSError) as exc:
        raise ValueError("model_family_unavailable:optuna") from exc
    options = batch.tuning
    allowed = {
        "random_forest": {"max_depth", "min_samples_leaf", "max_features", "max_samples"},
        "xgboost": {"max_depth", "learning_rate", "subsample", "colsample_bytree", "min_child_weight"},
        "lightgbm": {"max_depth", "learning_rate", "num_leaves", "min_child_samples", "feature_fraction"},
        "catboost": {"depth", "learning_rate", "l2_leaf_reg", "random_strength", "bagging_temperature"},
    }[batch.model_family]
    if any(key not in allowed for key in options.search_space):
        raise ValueError("tuning_unknown_search_parameter")

    def values_for(name, trial):
        values = options.search_space.get(name)
        if values is None:
            defaults = {
                "max_depth": [3, 5, 8], "min_samples_leaf": [1, 2, 4],
                "max_features": [0.5, 1.0], "max_samples": [0.7, 1.0],
                "learning_rate": [0.03, 0.1], "subsample": [0.8, 1.0],
                "colsample_bytree": [0.8, 1.0], "min_child_weight": [1.0, 3.0],
                "num_leaves": [7, 15, 31], "min_child_samples": [5, 10, 20],
                "feature_fraction": [0.7, 1.0], "depth": [4, 6, 8],
                "l2_leaf_reg": [1.0, 3.0, 10.0], "random_strength": [0.0, 1.0],
                "bagging_temperature": [0.0, 1.0],
            }
            values = defaults[name]
        if not isinstance(values, list) or not values:
            raise ValueError("tuning_search_space_empty")
        if any(type(value) not in (int, float, str) or isinstance(value, bool) for value in values):
            raise ValueError("tuning_search_space_value_invalid")
        return trial.suggest_categorical(name, values)

    train_indices = np.asarray(train_indices, dtype=int)
    train_groups = [groups[i] for i in train_indices]
    unique_groups = sorted(set(train_groups), key=str)
    if len(unique_groups) < options.inner_folds:
        raise ValueError("tuning_insufficient_inner_groups")
    previous = [item for item in options.completed_trials if isinstance(item, dict) and item.get("state") == "COMPLETE"]
    sampler = optuna.samplers.TPESampler(seed=options.seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=1, n_warmup_steps=0)
    study = optuna.create_study(
        direction="minimize", sampler=sampler, pruner=pruner,
        study_name=options.study_name, load_if_exists=False,
    )
    from sklearn.model_selection import GroupKFold

    inner = list(GroupKFold(options.inner_folds).split(train_indices, groups=train_groups))
    trial_records = list(options.completed_trials)
    deadline = time.monotonic() + options.timeout_seconds if options.timeout_seconds else None
    defaults = {
        "random_forest": {"max_depth": [3], "min_samples_leaf": [1]},
        "xgboost": {"max_depth": [3], "learning_rate": [0.1]},
        "lightgbm": {"num_leaves": [15], "learning_rate": [0.1]},
        "catboost": {"depth": [6], "learning_rate": [0.1]},
    }[batch.model_family]
    for _trial_number in range(options.n_trials):
        if deadline and time.monotonic() >= deadline:
            break
        trial = study.ask()
        params = {name: values_for(name, trial) for name in options.search_space or defaults}
        errors = []
        try:
            for step, (inner_train, inner_test) in enumerate(inner):
                fit_rows = train_indices[inner_train]
                test_rows = train_indices[inner_test]
                candidate = _build_regressor(batch, params)
                candidate.fit(x[fit_rows], y[fit_rows])
                errors.append(float(np.mean(np.abs(candidate.predict(x[test_rows]) - y[test_rows]))))
                if options.prune_after_fold:
                    trial.report(float(np.mean(errors)), step)
                if options.prune_after_fold and trial.should_prune():
                    raise optuna.TrialPruned()
            value = float(np.mean(errors))
            study.tell(trial, value)
            trial_records.append(dict(number=trial.number, state="COMPLETE", value=value, params=params))
        except optuna.TrialPruned:
            study.tell(trial, state=optuna.trial.TrialState.PRUNED)
            trial_records.append(dict(number=trial.number, state="PRUNED", params=params))
        except Exception as exc:
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            trial_records.append(dict(number=trial.number, state="FAIL", params=params, error=str(exc)[:160]))
    complete = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    prior_best = min(previous, key=lambda item: float(item["value"])) if previous else None
    if not complete and prior_best is None:
        raise ValueError("tuning_no_completed_trials")
    if prior_best and (not complete or float(prior_best["value"]) <= study.best_value):
        best_params, best_value = prior_best["params"], float(prior_best["value"])
    else:
        best = study.best_trial
        best_params, best_value = best.params, best.value
    return dict(best_params=best_params, best_value=best_value, trial_count=len(trial_records),
                completed_trials=trial_records, inner_folds=options.inner_folds,
                seed=options.seed, objective="mean inner-group MAE", outer_labels_used=False,
                interrupted=bool(deadline and time.monotonic() >= deadline)), best_params


def _permutation(model, x, y, groups, names, repeats, seed):
    """Move entire held-out blocks. Never split or resize a parent family."""
    import numpy as np

    blocks = {}
    for i, group in enumerate(groups):
        blocks.setdefault(group, []).append(i)
    sizes = {}
    for block in blocks.values():
        sizes.setdefault(len(block), []).append(block)
    if any(len(bucket) < 2 for bucket in sizes.values()):
        return {}
    rng = np.random.default_rng(seed)

    def loss(values):
        errors = np.abs(model.predict(values) - y)
        return np.mean([errors[b].mean() for b in blocks.values()])

    base = loss(x)
    deltas = np.zeros((repeats, len(names)))
    for i in range(repeats):
        order = np.arange(len(y))
        for bucket in sizes.values():
            shuffled = rng.permutation(bucket)
            order[shuffled] = np.roll(shuffled, 1, axis=0)
        for j in range(len(names)):
            changed = x.copy()
            changed[:, j] = x[order, j]
            deltas[i, j] = loss(changed) - base
    return dict(zip(names, deltas.mean(axis=0).tolist(), strict=True))


def grouped_regression(raw, *, matrix_spec=None, _symbolic_worker=False):
    import numpy as np
    import sklearn

    batch = GroupedRegression.model_validate(raw)
    forest = batch.model_family == "random_forest"
    symbolic = batch.model_family == "pysr" and batch.symbolic is not None
    if batch.tuning is not None and batch.model_family in ("sisso", "pysr"):
        raise ValueError("tuning_requires_numeric_model_family")
    if not symbolic and batch.symbolic is not None:
        raise ValueError("symbolic_options_require_pysr")
    if batch.export_bayesian_reference and not batch.export_model:
        raise ValueError("bayesian_reference_requires_export_model")
    names = [c.name for c in batch.features]
    keys = {name.casefold() for name in names}
    if len(keys) != len(names) or keys.intersection(
        {batch.target.name.casefold(), "label", "target"}
    ):
        raise ValueError("duplicate_feature_or_target_leakage")
    if batch.select_k and batch.select_k > len(names):
        raise ValueError("select_k_exceeds_feature_count")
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
    lineage = label_provenance(batch)
    dataset_version = _dataset_version(batch)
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
    if np.unique(y).size > 1 and np.any(np.all(x == y[:, None], axis=0)):
        raise ValueError("label_copy_in_training_features")
    splits = _cv_splits(batch, rows, groups)
    if symbolic:
        if len(batch.rows) > 4096 or len(names) > 12:
            raise ValueError("symbolic_fit_exceeds_local_budget")
        splits = list(islice(splits, 7))
        if len(splits) > 6:
            raise ValueError("symbolic_fit_exceeds_local_budget")
    if symbolic and not _symbolic_worker:
        from chem_compute_ml.symbolic_regression import run_symbolic_worker

        return run_symbolic_worker(batch, matrix_spec)
    model = _build_regressor(batch)
    tuning_reports = []

    def fit(train):
        nonlocal model
        from sklearn.feature_selection import r_regression

        selected = list(range(len(names)))
        if batch.select_k:
            if len(train) < 2 or not np.ptp(y[train]):
                raise ValueError("insufficient_training_variation_for_selection")
            centered = x[train] - x[train].mean(axis=0)
            centered[:, np.ptp(x[train], axis=0) == 0] = 0
            scores = np.abs(r_regression(centered, y[train] - y[train].mean(), center=False))
            selected = np.argsort(-scores, kind="stable")[: batch.select_k].tolist()
        tuning, tuned_params = _tune_model(batch, x[:, selected], y, groups, train)
        if tuning is not None:
            tuning_reports.append(tuning)
            model = _build_regressor(batch, tuned_params)
        if symbolic:
            model.fit_selected(x[train][:, selected], y[train], selected)
        else:
            model.fit(x[train][:, selected], y[train])
        return selected

    def predict(train, samples):
        low, high = x[train].min(axis=0), x[train].max(axis=0)
        values = np.array([r.values for r in samples])
        if forest:
            votes = np.array([tree.predict(values[:, selected]) for tree in model.estimators_])
        else:
            votes = np.asarray([model.predict(values[:, selected])])
        if votes.ndim != 2 or votes.shape[1] != len(samples) or not np.isfinite(votes).all():
            raise ValueError("invalid_model_prediction")
        return [
            dict(
                sample_id=r.sample_id,
                prediction=float(mean),
                tree_std=float(std) if len(votes) > 1 else None,
                outside_features=[names[j] for j in np.flatnonzero((v < low) | (v > high))],
            )
            for r, v, mean, std in zip(
                samples, values, votes.mean(axis=0), votes.std(axis=0), strict=True
            )
        ]

    predictions = []
    folds = []
    for fold, (train, test) in enumerate(splits):
        held = [rows[i] for i in test]
        selected = fit(train)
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
        summary = dict(
            fold=fold,
            **_metrics(results),
            selected_features=[names[j] for j in selected],
            tied_predictions=len({p["prediction"] for p in results}) < len(results),
            train_rows=len(train),
            test_rows=len(test),
            train_groups=len({groups[i] for i in train}),
            test_groups=len({groups[i] for i in test}),
            baseline=dict(
                method="training_median",
                value=median,
                **_metrics([dict(r, prediction=median) for r in results]),
            ),
        )
        if batch.permutation_repeats:
            summary["delta_group_mae"] = _permutation(
                model,
                x[test][:, selected],
                y[test],
                [groups[i] for i in test],
                summary["selected_features"],
                batch.permutation_repeats,
                [batch.seed, fold],
            )
        if symbolic:
            summary["symbolic"] = model.report
        summary["support"] = (
            "descriptive"
            if min(summary["train_groups"], summary["test_groups"]) >= 2
            else "insufficient_support"
        )
        if batch.leave_out_by:
            category = getattr(held[0], batch.leave_out_by)
            for prediction in results:
                prediction["held_out"] = category
            summary["held_out"] = category
        folds.append(summary)
        predictions.extend(results)
    by_id = {r["sample_id"]: r for r in predictions}
    request = batch.model_dump(mode="json")
    final_fit = independent or batch.candidates or batch.verify_reload or batch.export_model or symbolic
    if final_fit:
        selected = fit(np.arange(len(rows)))
    parameters = model.get_params()
    if batch.model_family == "xgboost":
        # The native adapter defaults to NaN as the sentinel. Inputs are finite.
        parameters["missing"] = "NaN"
    result = dict(
        request=request,
        dataset_version=dataset_version,
        request_sha256=hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest(),
        python=platform.python_version(),
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        estimator=type(model).__name__,
        parameters=parameters,
        split="GroupKFold on connected material_id or parent_id",
        folds=folds,
        generalization_verified=False,
        baseline=_metrics([dict(r, prediction=r["baseline_prediction"]) for r in predictions]),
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
    if tuning_reports:
        result["tuning"] = tuning_reports
    if final_fit:
        result["selected_features"] = [names[j] for j in selected]
        result["training_bounds"] = [x.min(axis=0).tolist(), x.max(axis=0).tolist()]
    if lineage is not None:
        result["label_provenance"] = lineage
    if batch.permutation_repeats:
        result["importance_method"] = (
            "Held-out equal-size group swaps, equal group MAE, selected folds only. Fold SD is descriptive."
        )
        result["importance"] = []
        for name in names:
            vals = [f["delta_group_mae"][name] for f in folds if name in f["delta_group_mae"]]
            report = dict(
                feature=name,
                folds_selected=sum(name in f["selected_features"] for f in folds),
                folds_evaluated=len(vals),
                status="insufficient_support",
            )
            if len(vals) >= 2:
                report.update(
                    status="descriptive",
                    mean_delta_group_mae=float(np.mean(vals)),
                    fold_sd=float(np.std(vals, ddof=1)),
                    positive_folds=sum(v > 0 for v in vals),
                )
            result["importance"].append(report)
    deltas = [f["mae"] - f["baseline"]["mae"] for f in folds]
    result["fold_comparison"] = dict(
        mean_mae_delta=float(np.mean(deltas)),
        fold_sd=float(np.std(deltas, ddof=1)),
        improved_folds=sum(d < 0 for d in deltas),
        folds=len(folds),
        scope="Equal fold weight. Negative model minus median MAE favors model. Overlapping training sets preclude independent uncertainty estimates.",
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
    if not forest:
        from importlib.metadata import version

        result.update(
            model_family=batch.model_family,
            model_family_version=version(batch.model_family),
            uncertainty_basis="group_residual_calibration_only" if independent else "unavailable",
            interpretation="Point predictions. Empirical intervals require separate calibration groups.",
        )
    if symbolic:
        result["symbolic"] = model.report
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
    if batch.verify_reload and forest:
        result["reload"] = _roundtrip(
            model, batch.features, batch.rows + batch.candidates, selected
        )
    if batch.export_model or (batch.verify_reload and not forest):
        from chem_compute_ml.portable_forest import export

        export(model, result, batch, matrix_spec)
    json.dumps(result, allow_nan=False)
    return result
