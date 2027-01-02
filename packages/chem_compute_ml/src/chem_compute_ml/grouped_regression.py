"""In-memory scientific regression with out-of-group predictions."""

import hashlib
import json
import platform
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from datetime import datetime
from itertools import islice
from time import monotonic
from typing import Literal, Protocol

from chem_compute_core.runtime_support import JsonDict
from pydantic import BaseModel, ConfigDict, Field

from chem_compute_ml.candidate_eligibility import (
    MISSING_GROUP_LABELS as MISSING_GROUP_LABELS,
)
from chem_compute_ml.candidate_eligibility import ExactIdentifier, GroupKey
from chem_compute_ml.candidate_eligibility import missing_group_label as missing_group_label
from chem_compute_ml.split_calibration import components, intervals

ModelFamily = Literal["random_forest", "xgboost", "lightgbm", "catboost", "sisso", "sissopp", "pysr"]
SYMBOLIC_FAMILIES = {"sisso", "sissopp", "pysr"}
TuningChoice = int | float | Literal["sqrt", "log2"]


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
    descriptor_recipe_sha256: str | None = Field(
        default=None, pattern="^[a-f0-9]{64}$", exclude_if=lambda value: value is None,
        description="Per-column descriptor definition and method, independent of sample/file identity.",
    )


class Candidate(_Record):
    sample_id: GroupKey
    values: list[float]


class LabelEvidence(_Record):
    kind: Literal["dft", "electronic_structure", "mlp", "mkm"]
    method: str
    unit: str
    artifact_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    observation_id: GroupKey


class Sample(Candidate):
    sample_id: ExactIdentifier
    reference: str | None = None
    settings_hash: str | None = None
    task_id: ExactIdentifier | None = None
    source_sha256: str | None = Field(default=None, pattern="^[a-fA-F0-9]{64}$")
    structure_sha256: str | None = Field(
        default=None, pattern="^[a-f0-9]{64}$", exclude_if=lambda value: value is None,
    )
    electronic_observation_sha256: str | None = Field(
        default=None, pattern="^[a-f0-9]{64}$", exclude_if=lambda value: value is None,
    )
    material_class: str | None = None
    material_id: GroupKey
    parent_id: GroupKey
    label: float
    rotation_group: GroupKey | None = None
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


class SissoppReport(_Record):
    """One pinned SISSO++ training report, checked against a separately saved preview."""

    report_path: str
    expected_file_sha256: str = Field(pattern="^[a-f0-9]{64}$")
    expected_input_sha256: str = Field(pattern="^[a-f0-9]{64}$")
    evaluate_withheld: bool = False
    export_formula: bool = Field(default=False, description="Attach a portable checked final formula and labeled request.")
    include_predictions: bool = False


class SissoppInspection(_Record):
    """Inspect one zero-based grouped fold or the final training partition, without a worker."""

    partition: Literal["final"] | int = "final"
    include_inputs: bool = False
    report: SissoppReport | None = None


class SissoppOptions(_Record):
    operators: list[Literal["+", "-", "*", "/"]] = Field(min_length=1, max_length=4)
    max_rung: int = Field(default=1, ge=0, le=2)
    sis_features: int = Field(default=16, ge=1, le=64)
    max_models: int = Field(default=4, ge=1, le=8)
    fit_intercept: bool = False
    training_rmse_tolerance: float = Field(default=0.0, ge=0)


class TuningTrial(_Record):
    state: Literal["COMPLETE", "PRUNED", "FAIL"]
    params: dict[str, TuningChoice]
    fold_mae: list[float] = Field(max_length=5)
    error: str | None = None


class TuningStudy(_Record):
    study_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    trials: list[TuningTrial] = Field(max_length=64)


class TuningOptions(_Record):
    """Bounded Optuna search performed inside each outer validation fold."""

    n_trials: int = Field(default=8, ge=1, le=64)
    inner_folds: int = Field(default=2, ge=2, le=5)
    seed: int = Field(default=0, ge=0, le=4294967295)
    timeout_seconds: float | None = Field(default=None, gt=0, le=300)
    prune_after_fold: bool = True
    study_name: str | None = None
    completed_trials: list[dict] = Field(
        default_factory=list, max_length=64, deprecated=True,
        description="Unbound legacy logs are rejected. Use the per-study resume checkpoint.",
    )
    search_space: dict[str, list[TuningChoice]] = Field(default_factory=dict)
    resume: dict[str, TuningStudy] = Field(default_factory=dict, max_length=64)
    expected_resume_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")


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
    compare_baselines: bool = Field(
        default=False, exclude_if=lambda value: not value,
        description="Compare median, Ridge and 1NN on identical grouped folds before CSV follow-up.",
    )
    compare_training_mean: bool = Field(
        default=False, exclude_if=lambda value: not value,
        description="With compare_baselines, also compare the arithmetic mean of each fold's training labels.",
    )
    verify_reload: bool = False
    export_model: bool = False
    prospective_holdout: bool = False
    model_family: ModelFamily = Field(
        default="random_forest", exclude_if=lambda value: value == "random_forest"
    )
    symbolic: SymbolicOptions | None = Field(default=None, exclude_if=lambda value: value is None)
    sissopp: SissoppOptions | None = Field(default=None, exclude_if=lambda value: value is None)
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


_IDENTITY_FIELDS = (
    "sample_id", "source_sha256", "task_id", "material_id", "rotation_group", "parent_id",
)


def training_scope(batch: GroupedRegression) -> JsonDict:
    """Project exclusions from all partitions, before any train-only filtering."""
    axis = batch.leave_out_by
    seen = {
        field: sorted({
            value.lower() if field == "source_sha256" else value
            for row in batch.rows if (value := getattr(row, field))
        })
        for field in _IDENTITY_FIELDS
    }
    structures = {row.structure_sha256 for row in batch.rows if row.structure_sha256}
    if structures:
        seen["structure_sha256"] = sorted(structures)
    return dict(
        seen=seen,
        group_identity_complete=all(
            not missing_group_label(getattr(row, field))
            for row in batch.rows for field in _IDENTITY_FIELDS
        ),
        leave_out_by=axis,
        held_out_categories=sorted({
            getattr(row, axis)
            for row in batch.rows if axis and row.split in ("calibration", "test")
        }),
    )


def group_scope_digest(partitions: object, scope: JsonDict) -> str:
    """Commit the derived exclusion sets without changing existing dataset and fold IDs."""
    from chem_compute_ml.matrix_regression import digest

    return digest({
        "schema": "group_scope_v1",
        "partitions": partitions,
        "seen": scope["seen"],
        "complete": scope["group_identity_complete"],
        "axis": scope["leave_out_by"],
        "held": scope["held_out_categories"],
    })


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
        group_scope_sha256=group_scope_digest(parts, training_scope(batch)),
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


def _metrics(rows: list[JsonDict]) -> JsonDict:
    from sklearn.metrics import mean_absolute_error, root_mean_squared_error

    if not rows:
        return {"count": 0}
    y = [r["label"] for r in rows]
    pred = [r["prediction"] for r in rows]
    return dict(
        count=len(rows), mae=mean_absolute_error(y, pred), rmse=root_mean_squared_error(y, pred)
    )


def _group_error(rows: list[JsonDict]) -> JsonDict:
    """Compare with the same training-median baseline, giving each component one vote."""
    from statistics import fmean

    errors: dict[int, list[float]] = defaultdict(list)
    baseline: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        group, label = row["group"], row["label"]
        errors[group].append(abs(row["prediction"] - label))
        baseline[group].append(abs(row["baseline_prediction"] - label))
    if not errors:
        return {"groups": 0, "status": "unavailable"}
    return dict(
        groups=len(errors),
        group_mae=fmean(fmean(values) for values in errors.values()),
        baseline_group_mae=fmean(fmean(values) for values in baseline.values()),
        status="single_group_descriptive_only" if len(errors) == 1 else "descriptive",
    )


def _fit_baselines(x, y, held, results, keys, *, include_mean=False):
    """Use the same selected columns; neither scaling nor selection sees the held rows."""
    import numpy as np
    from scipy.spatial.distance import cdist
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    order = sorted(range(len(keys)), key=keys.__getitem__)
    scaler = StandardScaler().fit(x[order])
    reference = scaler.transform(x[order])
    query = scaler.transform(held)
    ridge = Ridge(alpha=1.0).fit(reference, y[order]).predict(query)
    mean = float(np.mean(y[order])) if include_mean else None
    # One distance vector at a time. Resolve exact ties by training ID.
    for row, vector, estimate in zip(results, query, ridge, strict=True):
        distances = cdist(vector[None, :], reference)[0]
        if not np.isfinite(distances).all() or not np.isfinite(estimate):
            raise ValueError("invalid_baseline_prediction")
        if mean is not None:
            row["training_mean_prediction"] = mean
        nearest = order[distances.argmin()]
        row.update(ridge_prediction=float(estimate), nearest_prediction=float(y[nearest]),
                   nearest_sample_id=keys[nearest])


def _train_neighbors(reference, query, results, sample_ids=None):
    """Measure descriptor proximity without fitting to held-out features or labels."""
    import numpy as np
    from scipy.spatial import cKDTree

    center = np.median(reference, axis=0)
    scale = np.ptp(reference, axis=0)
    scale[scale == 0] = 1
    tree = cKDTree((reference - center) / scale)
    distances, indices = tree.query((query - center) / scale)
    if not np.isfinite(distances).all():
        raise ValueError("nonfinite_train_neighbor_distance")
    for record, distance, index in zip(results, distances, indices, strict=True):
        record["nearest_train_distance"] = float(distance)
        record["nearest_train_similarity"] = 1 / (1 + float(distance))
        if sample_ids is not None:
            # One representative in a tie; not the standardized 1NN baseline.
            record["nearest_train_sample_id"] = sample_ids[index]


def _compare_baselines(comparison: JsonDict, predictions: list[JsonDict]) -> None:
    scores = {"training_median": comparison["baseline_group_mae"]}
    methods = ["ridge", "nearest"]
    if predictions and "training_mean_prediction" in predictions[0]:
        methods.append("training_mean")
    for method in methods:
        scores[method] = _group_error([
            dict(row, prediction=row[method + "_prediction"]) for row in predictions
        ])["group_mae"]
    comparison.update(
        baseline_group_mae_by_method=scores,
        baseline_policy="train_standardized_selected_ridge_alpha1_euclidean_1nn_id_tie_v1",
        best_baseline=min(scores, key=lambda key: scores[key]),
    )


def _test_transfer(
    tests: list[JsonDict], training: list[Sample], selected: list[str],
) -> list[JsonDict]:
    """Separate unseen elements from marginal extrapolation of final model inputs."""
    states = training_element_states(r.element for r in training)
    columns = set(selected)
    bins: dict[tuple[str, bool], list[JsonDict]] = defaultdict(list)
    for row in tests:
        status = states.get(row["element"], "unknown")
        row["unseen_training_element"] = None if status == "unknown" else status == "unseen"
        outside = [key for key in row["outside_features"] if key in columns]
        row["outside_selected_features"] = outside
        bins[status, bool(outside)].append(row)
    return [
        dict(
            unseen_training_element=None if status == "unknown" else status == "unseen",
            outside_selected_marginals=outside, rows=len(items), **_group_error(items),
        )
        for (status, outside), items in sorted(bins.items())
    ]


def _candidate_stability(winners: list[tuple[str, bool]]) -> JsonDict:
    if not winners:
        return {"status": "not_evaluated"}
    # An ID tie-break orders a page, but supplies no evidence for model stability.
    counts = Counter(key for key, tied in winners if not tied)
    most = min(counts, key=lambda key: (-counts[key], key)) if counts else None
    return dict(
        status="descriptive" if counts else "all_tied",
        folds=len(winners), modal_sample_id=most,
        modal_fraction=counts[most] / len(winners) if most is not None else None,
        tied_folds=sum(tie for _, tie in winners),
    )


def _strata(records: list[JsonDict]) -> list[JsonDict]:
    bins: dict[tuple[str | None, str | None], list[JsonDict]] = {}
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


GROUP_KEYS = ("material_id", "parent_id", "rotation_group")


class _GroupRow(Protocol):
    """Identity fields shared by samples and multiobjective membership rows."""

    sample_id: str
    source_sha256: str | None
    material_id: str
    parent_id: str
    rotation_group: str | None
    element: str | None
    material_class: str | None

    @property
    def split(self) -> str | None: ...


def reporting_atomic_numbers() -> dict[str, int]:
    """Optional diagnostic only. Element-based splits still require ASE."""
    try:
        from ase.data import atomic_numbers
    except ImportError:
        return {}
    return dict(atomic_numbers)


def training_element_states(
    elements: Iterable[str | None], atomic_numbers: dict[str, int] | None = None,
) -> dict[str | None, str]:
    """Only assert absence from a fit with complete, recognized element symbols."""
    symbols = reporting_atomic_numbers() if atomic_numbers is None else atomic_numbers
    supplied = set(elements)
    complete = bool(supplied) and all(e and symbols.get(e) for e in supplied)
    return {
        e: "seen" if e in supplied else "unseen"
        for e, number in symbols.items() if number and (complete or e in supplied)
    }


def _check_groups(rows: Iterable[_GroupRow], field: str | None) -> None:
    sources: dict[str, str] = {}
    owners: dict[tuple[str, str], _GroupRow] = {}
    partitions: dict[str, _GroupRow] = {}
    for row in rows:
        if row.source_sha256:
            source = row.source_sha256.lower()
            if source in sources:
                raise ValueError(f"duplicate_source: {sources[source]} and {row.sample_id}")
            sources[source] = row.sample_id
        if not field:
            for key in GROUP_KEYS:
                value = getattr(row, key)
                if value is not None and missing_group_label(value):
                    raise ValueError(f"{row.sample_id}: invalid_group_identity:{key}")
            continue
        category = getattr(row, field)
        if (
            missing_group_label(category)
            or any(missing_group_label(getattr(row, key)) for key in GROUP_KEYS)
            or not row.source_sha256
        ):
            raise ValueError(
                f"{row.sample_id}: require {field}, rotation_group and source_sha256"
                " with valid material_id and parent_id"
            )
        if field == "element":
            from ase.data import atomic_numbers

            if not atomic_numbers.get(category):
                raise ValueError(f"{row.sample_id}: invalid element {category}")
        for key in (*GROUP_KEYS, "structure_sha256"):
            value = getattr(row, key, None)
            if value is None:
                continue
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


MIN_CATEGORY_GROUPS = 2


def element_holdout_support(rows: list[Sample], groups: list[int]) -> JsonDict:
    """Structural prerequisites only; share grouping and category rules with leave-one-element-out."""
    members: dict[str, dict[int, list[str]]] = {}
    unknown = []
    for row, group in zip(rows, groups, strict=True):
        if not row.element:
            unknown.append(row.sample_id)
        else:
            members.setdefault(row.element, {}).setdefault(group, []).append(row.sample_id)
    missing = {k: MIN_CATEGORY_GROUPS - len(v) for k, v in members.items() if len(v) < MIN_CATEGORY_GROUPS}
    issues = []
    try:
        _check_groups(rows, "element")
    except ValueError as exc:
        issues.append(str(exc))
    except ImportError:
        issues.append("ase_required_for_element_split")
    if len(members) < 2:
        issues.append("insufficient_element_categories")
    if missing:
        issues.append("insufficient_independent_groups_per_element")
    return dict(
        status="insufficient" if issues else "group_counts_only", issues=issues,
        sample_groups={k: list(v.values()) for k, v in members.items()}, unknown_element_samples=unknown,
        missing_groups_by_element=missing, missing_element_categories=max(0, 2 - len(members)),
        minimum_groups_per_element=MIN_CATEGORY_GROUPS,
        scope="Current grouped_regression_v1 leave_out_by=element prerequisites, not a fit or validation. "
              "Verify source and site identities first. Count independent parent groups, not sites or aliases. "
              "Hold all sites of each element together; site interpolation cannot validate unseen metals.",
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
        if len(ids) < MIN_CATEGORY_GROUPS:
            raise ValueError(
                f"insufficient independent groups for {batch.leave_out_by}={category}: {len(ids)}; require {MIN_CATEGORY_GROUPS}"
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
    if family == "sissopp":
        from chem_compute_ml.sissopp_regression import SissoppRegressor

        return SissoppRegressor(batch)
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


def select_training_columns(x, y, select_k):
    import numpy as np
    from sklearn.feature_selection import r_regression

    if select_k is None:
        return list(range(x.shape[1]))
    if len(y) < 2 or not np.ptp(y):
        raise ValueError("insufficient_training_variation_for_selection")
    centered = x - x.mean(axis=0)
    centered[:, np.ptp(x, axis=0) == 0] = 0
    scores = np.abs(r_regression(centered, y - y.mean(), center=False))
    return np.argsort(-scores, kind="stable")[:select_k].tolist()


def fit_numeric_regressor(model, family, values, labels):
    if family in ("catboost", "lightgbm") and len(values) < 2:
        raise ValueError(f"insufficient_{family}_training_rows")
    if family == "catboost":
        import numpy as np

        # Some macOS builds terminate on invalid native fits during C++ unwinding.
        if np.all(labels == labels[0]):
            raise ValueError("catboost_constant_training_labels")
        if np.any(np.abs(values) > np.finfo(np.float32).max):
            raise ValueError("catboost_training_feature_outside_float32_range")
        quantized = values.astype(np.float32)
        if np.all(quantized == quantized[0]):
            raise ValueError("catboost_constant_training_features")
    return model.fit(values, labels)


class TuningInterrupted(ValueError):
    def __init__(self, checkpoint, work, reason="tuning_time_budget_exhausted"):
        super().__init__(reason)
        self.checkpoint = checkpoint
        self.sha256 = _tuning_digest(checkpoint)
        self.work = work


def _tuning_digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def fit_request(batch):
    """Canonical model request, independent of timeout or checkpoint transport."""
    data = batch.model_dump(mode="json")
    if "tuning" in data:
        options = data["tuning"]
        options.update(timeout_seconds=None, resume={}, expected_resume_sha256=None)
    return data


def _tuning_space(family, options):
    positive_unit = (0, 1, False, False)
    nonnegative = (0, 1000, True, False)
    rules = {
        "random_forest": {
            "max_depth": (1, 64, True, True), "min_samples_leaf": (1, 1024, True, True),
            "max_features": positive_unit, "max_samples": positive_unit,
        },
        "xgboost": {
            "max_depth": (1, 16, True, True), "learning_rate": positive_unit,
            "subsample": positive_unit, "colsample_bytree": positive_unit, "min_child_weight": nonnegative,
        },
        "lightgbm": {
            "max_depth": (1, 16, True, True), "learning_rate": positive_unit,
            "num_leaves": (2, 1024, True, True), "min_child_samples": (1, 1024, True, True),
            "feature_fraction": positive_unit,
        },
        "catboost": {
            "depth": (1, 10, True, True), "learning_rate": positive_unit, "l2_leaf_reg": nonnegative,
            "random_strength": nonnegative, "bagging_temperature": nonnegative,
        },
    }[family]
    defaults = {
        "random_forest": {"max_depth": [3], "min_samples_leaf": [1]},
        "xgboost": {"max_depth": [3], "learning_rate": [0.1]},
        "lightgbm": {"num_leaves": [15], "learning_rate": [0.1]},
        "catboost": {"depth": [6], "learning_rate": [0.1]},
    }[family]
    space = dict(sorted((options.search_space or defaults).items()))
    for name, values in space.items():
        if name not in rules:
            raise ValueError("tuning_unknown_search_parameter")
        low, high, inclusive, integer = rules[name]
        bounded = []
        for value in values:
            if family == "random_forest" and name in ("max_features", "max_samples", "min_samples_leaf"):
                bounded.append(
                    (isinstance(value, str) and name == "max_features")
                    or (type(value) is int and 1 <= value <= 1024)
                    or (type(value) is float and 0 < value <= 1)
                )
            else:
                bounded.append(
                    not isinstance(value, str) and (low <= value if inclusive else low < value)
                    and value <= high and (not integer or type(value) is int)
                )
        if not 1 <= len(values) <= 32 or len(set(values)) != len(values) or not all(bounded):
            raise ValueError(f"tuning_search_space_value_invalid:{name}")
    return space


def _tune_model(batch, rows, x, y, groups, partitions):
    """Use a separate, replayable Optuna study for each outer training partition."""
    from importlib.metadata import version

    import numpy as np
    from sklearn.model_selection import GroupKFold

    try:
        import optuna
    except (ImportError, OSError) as exc:
        raise ValueError("model_family_unavailable:optuna") from exc

    options = batch.tuning
    if "completed_trials" in options.model_fields_set and options.model_dump()["completed_trials"]:
        raise ValueError("tuning_unbound_trial_log: use the per-study tuning checkpoint")
    if len(partitions) > 64:
        raise ValueError("tuning_too_many_studies")
    checkpoint = {key: study.model_dump(mode="json") for key, study in options.resume.items()}
    if (
        bool(checkpoint) != bool(options.expected_resume_sha256)
        or (options.expected_resume_sha256 and options.expected_resume_sha256 != _tuning_digest(checkpoint))
        or checkpoint.keys() - partitions.keys()
    ):
        raise ValueError("tuning_checkpoint_mismatch")

    space = _tuning_space(batch.model_family, options)
    runtime = {name: version(name) for name in ("optuna", "scikit-learn", "numpy")}
    runtime.update(python=platform.python_version(), machine=platform.machine())
    if batch.model_family != "random_forest":
        from chem_compute_ml.portable_boosting import booster_version

        runtime[batch.model_family] = booster_version(batch.model_family)

    def partition_setup(scope, train):
        train_groups = np.asarray([groups[i] for i in train])
        if len(set(train_groups)) < options.inner_folds:
            raise ValueError(f"tuning_insufficient_inner_groups:{scope}")
        inner = list(GroupKFold(options.inner_folds).split(train, groups=train_groups))
        fingerprint = _tuning_digest(dict(
            revision="chem.ml.optuna.group_macro.v2", scope=scope, runtime=runtime,
            family=batch.model_family, model_seed=batch.seed, trees=batch.trees, select_k=batch.select_k,
            feature_columns=[col.model_dump(mode="json") for col in batch.features],
            target=batch.target.model_dump(mode="json"), space=space, seed=options.seed,
            prune_after_fold=options.prune_after_fold,
            training_rows=[rows[i].model_dump(mode="json") for i in train],
            connected_groups=train_groups.tolist(),
            inner_splits=[held.tolist() for _, held in inner],
        ))
        prior = checkpoint.get(scope)
        if prior and (prior["study_sha256"] != fingerprint or len(prior["trials"]) > options.n_trials):
            raise ValueError(f"tuning_study_mismatch:{scope}")
        return inner, train_groups, fingerprint

    def tell(study, trial, record, scope, *, replay=False):
        scores = record["fold_mae"]
        state = record["state"]
        if (
            len(scores) > options.inner_folds or any(score < 0 for score in scores)
            or (state == "COMPLETE" and len(scores) != options.inner_folds)
        ):
            raise ValueError(f"invalid_tuning_trial_scores:{scope}")
        if replay and options.prune_after_fold:
            for step in range(len(scores)):
                trial.report(float(np.mean(scores[:step + 1])), step)
        if state == "COMPLETE":
            study.tell(trial, float(np.mean(scores)))
        else:
            study.tell(trial, state=optuna.trial.TrialState[state])

    def ask(study):
        trial = study.ask()
        return trial, {name: trial.suggest_categorical(name, choices) for name, choices in space.items()}

    def group_mae(errors, held_groups):
        _, members = np.unique(held_groups, return_inverse=True)
        return float(np.mean(np.bincount(members, weights=errors) / np.bincount(members)))

    # Check every supplied checkpoint against its fold before fitting anything.
    contexts = {scope: partition_setup(scope, train) for scope, train in partitions.items()}
    deadline = monotonic() + options.timeout_seconds if options.timeout_seconds else None
    counts = dict(inner_fits=0, cached_fold_metrics=0, replayed_trials=0)
    reports = {}
    for scope, train in partitions.items():
        inner, train_groups, fingerprint = contexts[scope]
        entry = checkpoint.setdefault(scope, dict(study_sha256=fingerprint, trials=[]))
        records = entry["trials"]
        study = optuna.create_study(
            direction="minimize", sampler=optuna.samplers.TPESampler(seed=options.seed),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=1, n_warmup_steps=0),
            study_name=options.study_name,
        )
        observed = {}
        for previous in records:
            trial, params = ask(study)
            if params != previous["params"]:
                raise ValueError(f"tuning_trial_sequence_mismatch:{scope}")
            tell(study, trial, previous, scope, replay=True)
            for step, value in enumerate(previous["fold_mae"]):
                key = (tuple(params.values()), step)
                if observed.setdefault(key, value) != value:
                    raise ValueError(f"inconsistent_tuning_trial_replay:{scope}")
            counts["replayed_trials"] += 1

        baselines = []
        work = []
        for fit_indices, valid_indices in inner:
            fit, valid = train[fit_indices], train[valid_indices]
            held_groups = train_groups[valid_indices]
            med = np.median(y[fit])
            baselines.append(group_mae(np.abs(y[valid] - med), held_groups))
            work.append((fit, valid, held_groups))

        # A selector is fitted on each inner training set and reused across trials.
        prepared = {}
        for _ in range(len(records), options.n_trials):
            if deadline is not None and monotonic() >= deadline:
                raise TuningInterrupted(checkpoint, counts)
            trial, params = ask(study)
            errors = []
            state, error = "COMPLETE", None
            try:
                for step, (fit, valid, held_groups) in enumerate(work):
                    if deadline is not None and monotonic() >= deadline:
                        raise TuningInterrupted(checkpoint, counts)
                    key = (tuple(params.values()), step)
                    if key in observed:
                        mae = observed[key]
                        counts["cached_fold_metrics"] += 1
                    else:
                        if step not in prepared:
                            selected = select_training_columns(x[fit], y[fit], batch.select_k)
                            prepared[step] = x[fit][:, selected], x[valid][:, selected]
                        fit_x, valid_x = prepared[step]
                        candidate = _build_regressor(batch, params)
                        counts["inner_fits"] += 1
                        fit_numeric_regressor(candidate, batch.model_family, fit_x, y[fit])
                        mae = group_mae(np.abs(candidate.predict(valid_x) - y[valid]), held_groups)
                        if not np.isfinite(mae):
                            raise ValueError("nonfinite_tuning_metric")
                        observed[key] = mae
                    errors.append(mae)
                    if options.prune_after_fold:
                        trial.report(float(np.mean(errors)), step)
                        if trial.should_prune() and step + 1 < len(work):
                            state = "PRUNED"
                            break
            except TuningInterrupted:
                raise
            except Exception as exc:
                state, error = "FAIL", f"{type(exc).__name__}: {exc}"[:160]
            record = dict(params=params, fold_mae=errors, state=state, error=error)
            tell(study, trial, record, scope)
            records.append(record)
        trial_states = {name: sum(item["state"] == name for item in records) for name in (
            "COMPLETE", "PRUNED", "FAIL",
        )}
        if not trial_states["COMPLETE"]:
            raise TuningInterrupted(checkpoint, counts, f"tuning_no_completed_trials:{scope}")
        reports[scope] = dict(
            scope=scope, study_sha256=fingerprint, best_params=study.best_params, best_value=study.best_value,
            trial_count=len(records), trial_states=trial_states, inner_folds=options.inner_folds,
            inner_validation_rows=[len(valid) for _, valid, _ in work],
            inner_validation_groups=[len(set(groups)) for _, _, groups in work],
            inner_baseline_mae=float(np.mean(baselines)), seed=options.seed,
            objective="mean inner-fold group-macro MAE", outer_labels_used=False,
        )
    return reports, checkpoint, counts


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


def grouped_regression(
    raw, *, matrix_spec=None, _symbolic_worker=False, include_test_predictions=False,
    shared_groups=None, sissopp_inspection: SissoppInspection | None = None, report_bytes: bytes | None = None,
):
    import numpy as np
    import sklearn
    from numpy.typing import NDArray

    batch = GroupedRegression.model_validate(raw)
    if batch.compare_training_mean and not batch.compare_baselines:
        raise ValueError("compare_training_mean_requires_compare_baselines")
    forest = batch.model_family == "random_forest"
    pysr = batch.model_family == "pysr" and batch.symbolic is not None
    sissopp = batch.model_family == "sissopp"
    symbolic = pysr or sissopp
    if batch.tuning is not None and batch.model_family in SYMBOLIC_FAMILIES:
        raise ValueError("tuning_requires_numeric_model_family")
    if not pysr and batch.symbolic is not None:
        raise ValueError("symbolic_options_require_pysr")
    if sissopp != (batch.sissopp is not None):
        raise ValueError("sissopp_options_required_for_native_fit")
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
    if shared_groups is not None:
        # An unobserved bridge may merge components, never separate relatives
        # or put a calibration/test relative back into a training fold.
        assigned: dict[int, int] = {}
        family_splits: dict[int, str | None] = {}
        for local, row in zip(ids, rows, strict=True):
            family = shared_groups.get(row.sample_id)
            if family is None or assigned.setdefault(local, family) != family:
                raise ValueError("inconsistent_shared_component")
            if family_splits.setdefault(family, row.split) != row.split:
                raise ValueError("material_parent_or_rotation_leakage")
        ids = [assigned[local] for local in ids]
    # Direct requests can carry an electronic observation without the structure
    # hash that normally links its aliases in matrix exports. Require one
    # component even when two unrelated IDs happen to land in the same fold.
    observations: dict[str, int] = {}
    for row, group in zip(rows, ids, strict=True):
        observation = row.electronic_observation_sha256
        if observation and observations.setdefault(observation, group) != group:
            raise ValueError(f"electronic_observation_group_leakage: {row.sample_id}")
    independent = batch.coverage is not None
    if independent:
        if {r.split for r in rows} != {"train", "calibration", "test"} or any(
            not (r.rotation_group and r.element and r.species) for r in rows
        ):
            raise ValueError("independent_split_requires_three_sets_rotation_element_species")
        rows = [r for r in rows if r.split == "train"]
    elif any(r.split for r in rows):
        raise ValueError("explicit_splits_require_coverage")
    groups = components(rows) if shared_groups is None else [shared_groups[row.sample_id] for row in rows]
    x = np.array([r.values for r in rows])
    y = np.array([r.label for r in rows])
    if np.unique(y).size > 1 and np.any(np.all(x == y[:, None], axis=0)):
        raise ValueError("label_copy_in_training_features")
    if shared_groups is None:
        splits = _cv_splits(batch, rows, groups)
    else:
        # Sparse targets must keep links through subjects without this label.
        from sklearn.model_selection import LeaveOneGroupOut

        if len(set(groups)) < 3:
            raise ValueError("insufficient_training_groups")
        splits = LeaveOneGroupOut().split(rows, groups=groups)
    if symbolic:
        if len(batch.rows) > 4096 or len(names) > 12:
            raise ValueError("symbolic_fit_exceeds_local_budget")
        splits = list(islice(splits, 7))
        if len(splits) > 6:
            raise ValueError("symbolic_fit_exceeds_local_budget")
    if sissopp_inspection is not None:
        from chem_compute_ml.sissopp_regression import inspect_inputs

        if not sissopp:
            raise ValueError("sissopp_inspection_requires_sissopp")
        part = sissopp_inspection.partition
        if part != "final" and not 0 <= part < len(splits):
            raise ValueError("invalid_sissopp_partition")
        train = np.arange(len(rows)) if part == "final" else splits[part][0]
        selected = select_training_columns(x[train], y[train], batch.select_k)
        withheld = (
            [row for row in batch.rows if row.split == "test"] if part == "final"
            else [rows[i] for i in splits[part][1]]
        )
        inspected = inspect_inputs(
            batch, sissopp_inspection, [rows[i] for i in train], selected, x[train][:, selected], y[train],
            dataset_version, report_bytes, withheld,
        )
        if sissopp_inspection.report and sissopp_inspection.report.export_formula:
            from chem_compute_ml.matrix_regression import digest
            from chem_compute_ml.portable_forest import attach_artifact, versions

            if part != "final":
                raise ValueError("sissopp_export_requires_final_partition")
            request = fit_request(batch)
            keys = ("formula", "expression", "complexity", "native_report_sha256", "input_sha256",
                    "native_settings", "scope", "external_run_verified")
            selected_names = [names[i] for i in selected]
            report = dict(
                **{k: inspected[k] for k in keys}, selected_columns=selected_names, unit=batch.target.unit,
            )
            inspected.update(
                request=request, request_sha256=digest(request), selected_features=selected_names,
                training_bounds=[x.min(axis=0).tolist(), x.max(axis=0).tolist()],
                label_context=dict(settings_hash=rows[0].settings_hash, reference=rows[0].reference)
                if rows[0].reference else None,
                symbolic=report, model_family="sissopp",
            )
            if lineage is not None:
                inspected["label_provenance"] = lineage
            attach_artifact(dict(
                format="grouped_sissopp_formula_v1", preprocessing="ordered_numeric",
                versions=versions(), model_family="sissopp", symbolic=report,
            ), inspected, batch, matrix_spec)
        return inspected
    if pysr and not _symbolic_worker:
        from chem_compute_ml.symbolic_regression import run_symbolic_worker

        return run_symbolic_worker(batch, matrix_spec, include_test_predictions=include_test_predictions)
    final_fit = bool(independent or batch.candidates or batch.verify_reload or batch.export_model or symbolic)
    tuning_reports = {}
    if batch.tuning is not None:
        splits = list(islice(splits, 65))
        partitions = {f"fold:{fold}": train for fold, (train, _) in enumerate(splits)}
        if final_fit:
            partitions["final"] = np.arange(len(rows))
        tuning_reports, tuning_checkpoint, tuning_work = _tune_model(batch, rows, x, y, groups, partitions)

    symbolic_model = _build_regressor(batch) if symbolic else None

    def fit(train, scope):
        tuning = tuning_reports.get(scope)
        model = symbolic_model if symbolic else _build_regressor(
            batch, tuning["best_params"] if tuning else None
        )
        selected = select_training_columns(x[train], y[train], batch.select_k)
        if symbolic:
            model.fit_selected(x[train][:, selected], y[train], selected)
        else:
            fit_numeric_regressor(model, batch.model_family, x[train][:, selected], y[train])
        return model, selected

    def predict(train: NDArray[np.intp], samples: Sequence[Candidate]) -> list[JsonDict]:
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
    winners: dict[str, list[tuple[str, bool]]] = {"minimize": [], "maximize": []}
    for fold, (train, test) in enumerate(splits):
        held = [rows[i] for i in test]
        model, selected = fit(train, f"fold:{fold}")
        results = predict(train, held)
        # Same range scaling as feature_domain, fitted only on this fold.
        reference = x[train][:, selected]
        if batch.compare_baselines:
            _fit_baselines(reference, y[train], x[test][:, selected], results,
                           [rows[i].sample_id for i in train], include_mean=batch.compare_training_mean)
        _train_neighbors(reference, x[test][:, selected], results)
        if len(batch.candidates) > 1:
            estimates = predict(train, batch.candidates)
            for direction, sign in (("minimize", 1), ("maximize", -1)):
                best = min(estimates, key=lambda r: (sign * r["prediction"], r["sample_id"]))
                tied = sum(r["prediction"] == best["prediction"] for r in estimates) > 1
                winners[direction].append((best["sample_id"], tied))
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
    comparison = _group_error(predictions)
    threshold = comparison["baseline_group_mae"]
    if batch.compare_baselines:
        _compare_baselines(comparison, predictions)
        threshold = min(comparison["baseline_group_mae_by_method"].values())
    comparison.update(
        nearest_method="fold_train_range_scaled_euclidean_selected_features_v1",
        similarity_transform="1/(1+distance)",
        candidate_stability={key: _candidate_stability(items) for key, items in winners.items()},
        model_driven_expansion=(
            "stop_baseline_not_improved"
            if comparison["group_mae"] >= threshold
            else "requires_independent_evidence"
        ),
    )
    request = fit_request(batch)
    if shared_groups is not None:
        request["shared_groups"] = {row.sample_id: shared_groups[row.sample_id] for row in rows}
    if final_fit:
        model, selected = fit(np.arange(len(rows)), "final")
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
        split=(
            "LeaveOneGroupOut on shared components" if shared_groups is not None
            else "GroupKFold on connected material_id or parent_id"
        ),
        folds=folds,
        generalization_verified=False,
        group_validation=comparison,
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
        result.update(
            tuning=list(tuning_reports.values()),
            tuning_checkpoint=tuning_checkpoint,
            tuning_checkpoint_sha256=_tuning_digest(tuning_checkpoint),
            tuning_work=tuning_work,
        )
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
        tests = [row for row in predictions if row["split"] == "test"]
        test_x = np.asarray([r.values for _, r in held if r.split == "test"])[:, selected]
        train_ids = [r.sample_id for r in rows]
        _train_neighbors(x[:, selected], test_x, tests, train_ids)
        closest = min(tests, key=lambda t: (t["nearest_train_distance"], t["sample_id"]))
        result["test_neighbor_review"] = dict(
            train_sample_id=closest["nearest_train_sample_id"], test_sample_id=closest["sample_id"],
            distance=closest["nearest_train_distance"], similarity=closest["nearest_train_similarity"],
            method="train_range_scaled_euclidean_selected_features_v1",
            scope="Closest descriptor pair (one representative on ties). Check original structures and "
                  "parent aliases; descriptor similarity alone cannot establish identity or independence.",
        )
        if batch.compare_baselines:
            _fit_baselines(x[:, selected], y, test_x, tests, train_ids, include_mean=batch.compare_training_mean)
        result["test_transfer"] = _test_transfer(tests, rows, result["selected_features"])
        # A missing interval is not a missing point prediction. Keep the rows
        # available to independent explanations even without an exported model.
        if include_test_predictions or "tests" not in calibration:
            result["test_predictions"] = tests
        if "radius" in calibration:
            for candidate in result["candidates"]:
                candidate.update(
                    lower=candidate["prediction"] - calibration["radius"],
                    upper=candidate["prediction"] + calibration["radius"],
                )
        result.update(
            calibration=calibration,
            test_group_validation=_group_error(tests),
            test_strata=_strata(tests),
            test_metrics=_metrics(tests),
            split="Explicit train/calibration/test with material, parent and rotation isolation",
            interpretation="OOF metrics on training only. Final forest fits train only. Group maximum absolute residual intervals. Tree spread is uncalibrated.",
        )
        if batch.compare_baselines:
            _compare_baselines(result["test_group_validation"], tests)
    if not forest:
        from importlib.metadata import version

        result.update(
            model_family=batch.model_family,
            model_family_version=model.runtime["sissopp"] if sissopp else version(batch.model_family),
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
