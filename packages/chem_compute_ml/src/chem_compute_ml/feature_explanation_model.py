"""Tree fitting and prediction checks against existing grouped-regression receipts."""

import csv
import io
import json
from collections import Counter
from dataclasses import dataclass
from math import fsum, isfinite
from typing import Literal

from pydantic import Field, model_validator

from chem_compute_ml.feature_explanation_candidates import (
    CandidateContext,
    CandidatePair,
    CandidateRanking,
    DescriptorRatio,
    MultiModelRanking,
    multi_model_report,
    pair_report,
    ranking_report,
    ratio_evidence,
    training_label_basis,
)
from chem_compute_ml.grouped_regression import (
    Candidate,
    GroupedRegression,
    TuningStudy,
    _build_regressor,
    _check_groups,
    _cv_splits,
    _dataset_version,
    _Record,
    _tuning_digest,
    _tuning_space,
    fit_numeric_regressor,
    fit_request,
    label_provenance,
    select_training_columns,
)
from chem_compute_ml.matrix_regression import DescriptorMatrix, convert, digest
from chem_compute_ml.portable_boosting import FORMATS, booster_version, score_booster
from chem_compute_ml.portable_forest import export, predict, versions
from chem_compute_ml.regression_cache import RegressionCache
from chem_compute_ml.split_calibration import components

EXACT_SHAP_MAX_COLUMNS = 4
_INTERVENTIONAL_RELATIVE_TOLERANCE = 1e-6
_OBJECTIVE_PREDICTIONS = RegressionCache()


@dataclass
class Evaluation:
    name: int | str
    train: object
    held: object


class CandidateExplanation(_Record):
    candidates: list[Candidate] | None = Field(default=None, min_length=1, max_length=10000)
    feature_matrices: list[DescriptorMatrix] | None = Field(
        default=None, min_length=1, max_length=8
    )
    datasets: list[dict] | None = Field(default=None, min_length=1, max_length=8)
    contexts: dict[str, CandidateContext] = Field(default_factory=dict, max_length=10000)
    pairs: list[CandidatePair] = Field(default_factory=list, max_length=64)
    ratios: list[DescriptorRatio] = Field(default_factory=list, max_length=16)
    ranking: CandidateRanking | None = None
    multi_model_ranking: MultiModelRanking | None = None
    domain_policy: Literal["diagnostic", "supported_only"] = Field(
        default="diagnostic",
        description="With supported_only, withhold predictions and attributions outside descriptor support or for a declared element absent from the fit.",
    )

    @model_validator(mode="after")
    def check_input(self):
        if (self.candidates is None) == (self.feature_matrices is None):
            raise ValueError("candidate_explanation_requires_one_input_mode")
        if self.datasets is not None and (
            self.feature_matrices is None or len(self.datasets) != len(self.feature_matrices)
        ):
            raise ValueError("candidate_explanation_dataset_count_mismatch")
        count = len(self.candidates) if self.candidates is not None else sum(
            len(matrix.samples) for matrix in self.feature_matrices
        )
        if count > 10000:
            raise ValueError("candidate_explanation_maximum_10000_rows")
        if count > 1000 and (
            not self.multi_model_ranking or len(self.multi_model_ranking.models) != 2 or self.ranking
        ):
            raise ValueError("candidate_explanation_maximum_1000_rows")
        if any(pair.left == pair.right for pair in self.pairs) or len(
            {(pair.left, pair.right) for pair in self.pairs}
        ) != len(self.pairs):
            raise ValueError("candidate_pair_duplicate_or_self_pair")
        if self.ratios and not self.pairs:
            raise ValueError("candidate_ratios_require_pairs")
        if self.ranking and self.domain_policy == "supported_only":
            raise ValueError("candidate_ranking_requires_complete_diagnostic_pool")
        if self.multi_model_ranking and self.domain_policy == "supported_only":
            raise ValueError("multi_model_ranking_requires_complete_diagnostic_pool")
        return self

    def sample_ids(self):
        if self.candidates is not None:
            return [row.sample_id for row in self.candidates]
        return [sample_id for matrix in self.feature_matrices for sample_id in matrix.samples]


def read_batch(raw, reference):
    """Use the existing matrix identity join and restore a supplied receipt's input order."""
    import numpy as np

    matrix = None
    if raw.get("operation") == "matrix_regression_v1":
        raw, matrix = convert(raw)
    batch = GroupedRegression.model_validate(raw)
    if batch.model_family != "random_forest" and batch.model_family not in FORMATS:
        raise ValueError(f"feature_explanation_requires_tree_regressor:{batch.model_family}")
    if reference is not None and reference.get("matrix") is not None:
        supplied_matrix = reference["matrix"]
        keys = (
            "matrix_sha256",
            "dataset_sha256",
            "spec",
            "batch_hashes",
            "study_scope",
            "study_batches",
        )
        if (
            matrix is None
            or not isinstance(supplied_matrix, dict)
            or any(supplied_matrix.get(key) != matrix.get(key) for key in keys)
        ):
            raise ValueError("reference_matrix_drift")
    names = [column.name.casefold() for column in batch.features]
    if len(names) != len(set(names)) or {
        batch.target.name.casefold(),
        "label",
        "target",
    }.intersection(names):
        raise ValueError("duplicate_feature_or_target_leakage")
    if {
        "sample_id",
        "task_id",
        "material_id",
        "parent_id",
        "rotation_group",
        "source_sha256",
    }.intersection(names):
        raise ValueError("identity_column_in_features")
    if len(names) > 128 or len(batch.rows) > 20000:
        raise ValueError("explanation_matrix_limit: maximum 20000 rows and 128 features")
    if batch.select_k is not None and batch.select_k > len(names):
        raise ValueError("select_k_exceeds_feature_count")

    rows = batch.rows
    seen = set()
    for row in rows + batch.candidates:
        if row.sample_id in seen or len(row.values) != len(names):
            raise ValueError(f"duplicate_sample_or_wrong_feature_count: {row.sample_id}")
        seen.add(row.sample_id)
    if reference is not None:
        batch = _restore_reference_order(batch, reference)
        rows = batch.rows
        if reference.get("dataset_version") != _dataset_version(batch):
            raise ValueError("reference_dataset_version_drift")
    contexts = {(row.settings_hash, row.reference) for row in rows}
    if len(contexts) != 1 or any(
        bool(settings) != bool(reference) for settings, reference in contexts
    ):
        raise ValueError("mixed_or_incomplete_label_settings_or_reference")
    tasks = [row.task_id for row in rows if row.task_id]
    if tasks and (len(tasks) != len(rows) or len(set(tasks)) != len(tasks)):
        raise ValueError("duplicate_or_missing_label_task")
    _check_groups(rows, batch.leave_out_by)
    labels = label_provenance(batch)
    component_ids = components(rows)
    ids = {}
    for group, row in zip(component_ids, rows, strict=True):
        ids[group] = min(ids.get(group, row.sample_id), row.sample_id)
    groups = np.array([ids[group] for group in component_ids])
    values = np.asarray([row.values for row in rows], dtype=np.float64)
    targets = np.asarray([row.label for row in rows], dtype=np.float64)
    if np.max(np.abs(values)) > np.finfo(np.float32).max or np.max(np.abs(targets)) > 1e140:
        raise ValueError("numeric_range_exceeds_forest_explanation")
    return batch, matrix, values, targets, groups, labels


def _restore_reference_order(batch, reference):
    if not isinstance(reference.get("request"), dict) or not isinstance(
        reference.get("predictions"), list
    ):
        raise ValueError("invalid_grouped_regression_receipt")
    original = GroupedRegression.model_validate(reference["request"])
    if digest(original.model_dump(mode="json")) != reference.get("request_sha256"):
        raise ValueError("reference_request_digest_mismatch")
    expected = versions()
    if any(reference.get(key) != value for key, value in expected.items()):
        raise ValueError("reference_dependency_version_mismatch")
    if batch.model_family in FORMATS and (
        reference.get("model_family") != batch.model_family
        or reference.get("model_family_version") != booster_version(batch.model_family)
    ):
        raise ValueError("reference_dependency_version_mismatch")
    ranked = {row.sample_id: row for row in batch.rows}
    if set(ranked) != {row.sample_id for row in original.rows}:
        raise ValueError("reference_sample_membership_mismatch")
    ordered = batch.model_copy(update={"rows": [ranked[row.sample_id] for row in original.rows]})
    if fit_request(ordered) != fit_request(original):
        raise ValueError("reference_request_drift")
    return ordered


def evaluations(batch, groups, scope, *, comparison=None, descriptive=False):
    import numpy as np

    rows = batch.rows
    split = {row.split for row in rows}
    if split == {None} and batch.coverage is None:
        train = np.arange(len(rows))
    elif (
        split == {"train", "calibration", "test"}
        and batch.coverage is not None
        and all(row.rotation_group and row.element and row.species for row in rows)
    ):
        train = np.flatnonzero([row.split == "train" for row in rows])
    else:
        raise ValueError(
            "invalid_regression_partitions: explicit splits require train, calibration, test, coverage and identities"
        )

    if scope == "out_of_fold":
        train_rows = [rows[i] for i in train]
        if comparison is not None:
            categories = {getattr(row, comparison) for row in train_rows}
            if len(categories) > 64:
                raise ValueError(
                    f"comparison_fold_limit: {comparison} has {len(categories)} categories, maximum 64"
                )
            _check_groups(train_rows, comparison)
            batch = batch.model_copy(update={"leave_out_by": comparison, "folds": None})
        fold_count = (
            len({getattr(row, batch.leave_out_by) for row in train_rows})
            if batch.leave_out_by
            else batch.folds or 0
        )
        entries = len(train_rows) * fold_count
        if entries > 1_000_000:
            raise ValueError(
                f"explanation_split_budget_exceeded: index_entries={entries}, maximum=1000000"
            )
        splits = _cv_splits(batch, train_rows, components(train_rows))
        plans = [
            Evaluation(fold, train[fit], train[held]) for fold, (fit, held) in enumerate(splits)
        ]
    elif scope == "independent_test":
        if split == {None}:
            raise ValueError("independent_test_requires_explicit_test_groups")
        plans = [Evaluation("test", train, np.flatnonzero([row.split == "test" for row in rows]))]
    else:
        plans = [Evaluation("train", train, train)]

    if not descriptive and len({group for plan in plans for group in groups[plan.held]}) < 2:
        raise ValueError("insufficient_evaluation_groups: require at least two")
    for plan in plans:
        fit_groups = set(groups[plan.train])
        if len(fit_groups) < 2:
            raise ValueError(f"insufficient_training_groups: {plan.name} requires at least two")
        if scope != "training" and fit_groups.intersection(groups[plan.held]):
            raise ValueError(f"evaluation_group_leakage: {plan.name}")
    return plans


def check_held_labels(values, targets, groups, indices):
    """Reject an exact copy of held labels across multiple independent groups."""
    import numpy as np

    labels = targets[indices]
    if (
        len(set(groups[indices])) >= 2
        and np.unique(labels).size >= 2
        and np.any(np.all(values[indices] == labels[:, None], axis=0))
    ):
        raise ValueError("label_copy_in_held_features")


def tuning_replay(batch, groups, scope, reference, pin, plans):
    """Bind the selected parameters to the matching grouped-regression partition."""
    import numpy as np

    if batch.tuning is None:
        return {}
    if reference is None or pin is None:
        raise ValueError("tuned_explanation_requires_pinned_regression_receipt")
    options = batch.tuning
    outer_count = len(plans) if scope == "out_of_fold" else len(
        evaluations(batch, groups, "out_of_fold")
    )
    has_final = bool(batch.coverage is not None or batch.candidates or batch.verify_reload
                     or batch.export_model)
    reports = reference.get("tuning")
    checkpoint = reference.get("tuning_checkpoint")
    names = [f"fold:{i}" for i in range(outer_count)]
    if has_final:
        names.append("final")
    elif scope != "out_of_fold":
        raise ValueError("tuned_final_fit_missing: rerun grouped regression with export_model")
    if (
        not isinstance(reports, list) or len(reports) != len(names)
        or not isinstance(checkpoint, dict) or set(checkpoint) != set(names)
    ):
        raise ValueError("reference_tuning_partition_count_mismatch")
    if _tuning_digest(checkpoint) != reference.get("tuning_checkpoint_sha256"):
        raise ValueError("reference_tuning_checkpoint_digest_mismatch")
    space = _tuning_space(batch.model_family, options)
    selected = {}
    for plan in plans:
        index = plan.name if scope == "out_of_fold" else -1
        name = names[index]
        report = reports[index]
        study = TuningStudy.model_validate(checkpoint[name])
        if (
            not isinstance(report, dict)
            or report.get("scope") != name
            or report.get("study_sha256") != study.study_sha256
            or report.get("inner_folds") != options.inner_folds
            or report.get("seed") != options.seed
            or report.get("outer_labels_used") is not False
            or report.get("objective") != "mean inner-fold group-macro MAE"
            or report.get("trial_count") != len(study.trials)
            or len(study.trials) != options.n_trials
        ):
            raise ValueError(f"invalid_reference_tuning_report: {plan.name}")
        complete = []
        for number, trial in enumerate(study.trials):
            if (
                trial.params.keys() != space.keys()
                or any(v not in space[k] for k, v in trial.params.items())
                or any(v < 0 for v in trial.fold_mae)
                or len(trial.fold_mae) > options.inner_folds
            ):
                raise ValueError(f"invalid_reference_tuning_trial: {plan.name}")
            if trial.state == "COMPLETE":
                if len(trial.fold_mae) != options.inner_folds:
                    raise ValueError(f"invalid_reference_tuning_trial: {plan.name}")
                complete.append((float(np.mean(trial.fold_mae)), number, trial.params))
        if not complete:
            raise ValueError(f"invalid_reference_tuning_report: {plan.name}")
        score, number, params = min(complete)
        if report.get("best_params") != params or report.get("best_value") != score:
            raise ValueError(f"reference_tuning_best_trial_mismatch: {plan.name}")
        if scope != "out_of_fold":
            fitted = reference.get("parameters")
            if not isinstance(fitted, dict) or any(
                fitted.get(key) != value for key, value in params.items()
            ):
                raise ValueError("reference_final_model_parameter_drift")
        selected[plan.name] = dict(
            parameters=params,
            best_mean_inner_fold_group_macro_mae=score,
            trial_number=number,
            report_sha256=digest(report),
        )
    return selected


def fit_tree_regressor(batch, values, targets, columns, *, negative_control=False, params=None):
    import numpy as np

    if np.unique(targets).size < 2:
        raise ValueError("insufficient_training_label_variation")
    if not negative_control and np.any(np.all(values == targets[:, None], axis=0)):
        raise ValueError("label_copy_in_training_features")
    columns = list(columns)
    selected = [columns[i] for i in select_training_columns(values[:, columns], targets, batch.select_k)]
    model = _build_regressor(batch, params)
    fit_numeric_regressor(model, batch.model_family, values[:, selected], targets)
    return model, selected


def check_reference(reference, scope, fitted_rows, fitted_predictions, selected, names, plan):
    if reference is None:
        return 0
    if scope == "out_of_fold":
        records = reference["predictions"]
        folds = reference.get("folds", [])
        if not isinstance(folds, list) or any(not isinstance(fold, dict) for fold in folds):
            raise ValueError("invalid_reference_folds")
        expected = [fold.get("selected_features") for fold in folds if fold.get("fold") == plan]
        if expected != [[names[i] for i in selected]]:
            raise ValueError(f"reference_selection_drift: {plan}")
    else:
        artifact_predictions = reference.get("export_check", [])
        calibration = reference.get("calibration", {})
        if not isinstance(calibration, dict):
            raise ValueError("invalid_reference_calibration")
        if scope == "independent_test" and (
            "tests" in calibration or "test_predictions" in reference or "test_transfer" in reference
        ):
            records = calibration.get("tests", reference.get("test_predictions"))
            if not isinstance(records, list) or len(records) != len(fitted_rows):
                raise ValueError("incomplete_reference_test_predictions")
        else:
            records = artifact_predictions
            if not records:
                return 0
        if reference.get("selected_features") != [names[i] for i in selected]:
            raise ValueError("reference_final_selection_drift")
    _match_predictions(
        records, fitted_rows, fitted_predictions, plan if scope == "out_of_fold" else None
    )
    return len(fitted_rows)


def _match_predictions(records, rows, predictions, fold=None):
    import numpy as np

    if not isinstance(records, list) or any(
        not isinstance(record, dict) or not isinstance(record.get("sample_id"), str)
        for record in records
    ):
        raise ValueError("invalid_reference_predictions")
    by_id = {record.get("sample_id"): record for record in records}
    if len(records) != len(by_id):
        raise ValueError("duplicate_reference_prediction")
    for row, prediction in zip(rows, predictions, strict=True):
        record = by_id.get(row.sample_id, {})
        expected = record.get("prediction")
        if (
            type(expected) not in (int, float)
            or not isfinite(expected)
            or (fold is not None and (
                type(record.get("fold")) is not type(fold) or record["fold"] != fold
            ))
            or ("label" in record and (
                type(record["label"]) not in (int, float) or record["label"] != row.label
            ))
            or not np.isclose(prediction, expected, rtol=1e-12, atol=1e-12)
        ):
            raise ValueError(f"reference_prediction_drift: {row.sample_id}")


def check_portable(
    raw,
    batch,
    spec,
    reference,
    model,
    selected,
    bounds,
    expected,
    *,
    expected_pin=None,
    local=(),
    candidates=None,
    ranking_fit=None,
    cache_policy="bypass",
):
    """Replay the existing data-only format, cross-checking tree nodes and held predictions."""
    names = [column.name for column in batch.features]
    request = fit_request(batch)
    snapshot = dict(
        request=request,
        request_sha256=digest(request),
        training_bounds=[bound.tolist() for bound in bounds],
        selected_features=[names[i] for i in selected],
        label_context=dict(
            settings_hash=batch.rows[0].settings_hash, reference=batch.rows[0].reference
        )
        if batch.rows[0].reference
        else None,
    )
    if batch.tuning is not None:
        snapshot["tuning"] = reference["tuning"]
    forest = batch.model_family == "random_forest"
    export(model, snapshot, batch.model_copy(update={"export_model": True}), spec)
    native = snapshot["artifact"]
    supplied = reference is not None and "artifact" in reference
    artifact, pin = (
        (reference if supplied else snapshot).get("artifact"),
        (reference if supplied else snapshot).get("artifact_sha256"),
    )
    if not supplied:
        artifact = json.loads(json.dumps(artifact, allow_nan=False))
    if not isinstance(artifact, dict) or not isinstance(pin, str) or digest(artifact) != pin:
        raise ValueError("artifact_digest_mismatch")
    if expected_pin is not None and expected_pin != pin:
        raise ValueError("external_artifact_pin_mismatch")
    keys = (
        "trees",
        "dataset_version",
        "request_sha256",
        "features",
        "target",
        "matrix_spec",
        "selected_features",
        "training_bounds",
        "format",
        "versions",
        "preprocessing",
        "label_context",
        "replay_inputs",
        "electronic_scope",
        "seen",
        "training_median",
        "identity_bound",
        "leave_out_by",
        "held_out_categories",
        "feature_domain",
        "model_family",
        "native_format",
        "native_sha256",
    )
    if batch.tuning is not None:
        keys += ("tuning",)
    if any(artifact.get(key) != native.get(key) for key in (*keys, "label_provenance")):
        raise ValueError("portable_forest_refit_drift" if forest else "portable_booster_refit_drift")
    query = dict(
        operation="predict_grouped_v1",
        artifact=artifact,
        expected_sha256=pin,
        expected_dataset_sha256=native["dataset_version"]["sha256"],
    )
    if spec is None:
        query.update(
            features=request["features"],
            candidates=[dict(sample_id=row.sample_id, values=row.values) for row in batch.rows],
        )
    else:
        parts = [raw, *raw.get("additional_batches", [])]
        if raw.get("feedback"):
            # read_batch has validated each label against its source. Score
            # each distinct descriptor pool only once, including inline replays.
            parts = list({
                digest([part["feature_matrix"], part.get("dataset")]): part for part in parts
                if "reuse_descriptors_sha256" not in part
            }.values())
        query["feature_matrices"] = [part["feature_matrix"] for part in parts]
        if parts[0].get("dataset") is not None:
            query["datasets"] = [part["dataset"] for part in parts]
    if not forest:
        query["local_sample_ids"] = [record["sample_id"] for record in local]
    replay = predict(query)
    _match_predictions(replay["predictions"], batch.rows, expected)
    by_id = {row["sample_id"]: row["prediction"] for row in replay["predictions"]}
    values_by_id = {row.sample_id: row.values for row in batch.rows}
    native_local = {record["sample_id"]: record for record in replay.get("local_attribution", [])}
    component_checks = 0
    for record in local:
        sample_id = record["sample_id"]
        if record.get("method") == "tree_shap":
            record["portable_replay"] = dict(
                prediction=by_id[sample_id], attribution_status=(
                    "requires_training_background_and_fitted_tree"
                    if record.get("background") else "requires_fitted_tree_frequencies"
                )
            )
            continue
        if forest:
            path = portable_contributions(artifact["trees"], values_by_id[sample_id], by_id[sample_id])
        else:
            restored = native_local[sample_id]
            path = dict(
                restored, contributions=[restored["contributions"][name] for name in names],
                reconstructed=restored["prediction"] + restored["additivity_residual"],
            )
        original = [record["baseline"], *(record["contributions"][name] for name in names)]
        reloaded = [path["baseline"], *path["contributions"]]
        difference = max(abs(a - b) for a, b in zip(original, reloaded, strict=True))
        if difference > record["additivity_tolerance"]:
            raise ValueError(f"portable_local_contribution_drift: {sample_id}")
        record["portable_replay"] = dict(
            prediction=path["prediction"],
            reconstructed=path["reconstructed"],
            additivity_residual=path["additivity_residual"],
            max_component_difference=difference,
        )
        component_checks += 1
    return dict(
        status="predictions_and_tree_structure_checked" if forest else "native_model_replay_checked",
        artifact_sha256=pin,
        input="supplied_receipt" if supplied else "serialized_in_memory",
        rows=len(batch.rows),
        local_paths_checked=component_checks if forest else 0,
        **({} if forest else {"native_local_attributions_checked": component_checks}),
        format=native["format"],
        dataset_sha256=native["dataset_version"]["sha256"],
        independently_pinned=expected_pin is not None,
        origin_authenticated=False,
        candidates=_explain_candidates(candidates, artifact, names, query, ranking_fit, batch, cache_policy)
        if candidates
        else None,
    )


def _explain_candidates(request, artifact, names, replay_query, ranking_fit, batch, cache_policy):
    from ase.formula import Formula

    query = {
        key: replay_query[key]
        for key in ("operation", "artifact", "expected_sha256", "expected_dataset_sha256")
    }
    sources = {}
    if request.candidates is not None:
        query.update(
            features=artifact["features"],
            candidates=[row.model_dump() for row in request.candidates],
        )
        vectors = {row.sample_id: row.values for row in request.candidates}
    else:
        matrices = request.feature_matrices
        datasets = request.datasets or [None] * len(matrices)
        vectors = {}
        query["feature_matrices"] = matrices
        if request.datasets is not None:
            query["datasets"] = request.datasets
    trees = artifact.get("trees")
    if trees is None:
        query["local_sample_ids"] = request.sample_ids()
    predicted = predict(query)
    if request.feature_matrices is not None:
        for matrix, dataset in zip(matrices, datasets, strict=True):
            # Prediction has checked the matrix, dataset CSV, and ordered feature contract.
            values = (
                [[row[name] for name in names] for row in dataset["rows"]]
                if dataset
                else matrix.values
            )
            vectors.update(zip(matrix.samples, values, strict=True))
            metadata_by_id = _candidate_adsorption_metadata(dataset) if dataset else {}
            for source in matrix.provenance:
                sample_id = source["id"]
                metadata = metadata_by_id.get(sample_id, {})
                rotation = metadata.get("rotation_group")
                if rotation is not None and (not isinstance(rotation, str) or not rotation.strip()):
                    raise ValueError(f"candidate_context_source_mismatch: {sample_id}:rotation_group")
                sources[sample_id] = dict(
                    source_sha256=source["source_sha256"].lower(),
                    task_id=source.get("task_id"),
                    material_id=metadata.get("material_id"),
                    parent_id=metadata.get("parent_id"),
                    matrix_parent_id=metadata.get("parent_id"),
                    matrix_substrate_id=metadata.get("substrate_id"),
                    ordered_elements=metadata.get("ordered_elements"),
                    site_label=metadata.get("site_label"),
                    source_elements=sorted(
                        {
                            *(source["method"].get("species_order") or []),
                            *(metadata.get("ordered_elements") or []),
                            *(
                                symbol
                                for site in source["resolved_sites"]
                                for symbol in site.get("species", [])
                            ),
                        }
                    ),
                )
                if rotation is not None:
                    sources[sample_id]["rotation_group"] = rotation.strip()
    seen = artifact["seen"]
    seen_ids = set(seen["sample_id"])
    seen_links = {
        key: set(seen[key])
        for key in ("source_sha256", "task_id", "material_id", "parent_id", "rotation_group")
    }
    if set(request.contexts) - vectors.keys() or any(
        {pair.left, pair.right} - vectors.keys() for pair in request.pairs
    ):
        raise ValueError("candidate_context_or_pair_sample_missing")
    parent_material = {}
    rotation_parent = {}
    for sample_id, context in request.contexts.items():
        source = sources.setdefault(sample_id, {})
        for key in ("material_id", "parent_id", "rotation_group"):
            supplied = getattr(context, key)
            if supplied is None:
                continue
            if source.get(key) and source[key] != supplied:
                raise ValueError(f"candidate_context_source_mismatch: {sample_id}:{key}")
            source[key] = supplied
        if ordered := source.get("ordered_elements"):
            try:
                consistent = Formula(context.species, strict=True).count() == Counter(ordered)
            except ValueError:
                consistent = False
            if not consistent:
                raise ValueError(f"candidate_context_source_mismatch: {sample_id}:species")
        if elements := source.get("source_elements"):
            try:
                consistent = (
                    set(elements) <= Formula(context.composition, strict=True).count().keys()
                )
            except ValueError:
                consistent = False
            if not consistent:
                raise ValueError(f"candidate_context_source_mismatch: {sample_id}:composition")
        if context.element is not None:
            try:
                element_in_formula = context.element in Formula(
                    context.composition, strict=True
                ).count()
            except ValueError:
                element_in_formula = False
            if not element_in_formula:
                raise ValueError(f"candidate_element_not_in_composition: {sample_id}")
        if (
            parent_material.setdefault(context.parent_id, context.material_id)
            != context.material_id
        ):
            raise ValueError("candidate_parent_spans_materials")
        if context.rotation_group and (
            rotation_parent.setdefault(context.rotation_group, context.parent_id) != context.parent_id
        ):
            raise ValueError("candidate_rotation_spans_parents")
    for sample_id in vectors:
        if sample_id in seen_ids or any(
            (value.lower() if key == "source_sha256" else value) in seen_links[key]
            for key in seen_links
            if (value := sources.get(sample_id, {}).get(key))
        ):
            raise ValueError(f"candidate_overlaps_regression_evidence: {sample_id}")
    records = []
    input_hashes = {
        row["sample_id"]: row["values_sha256"] for row in predicted.get("input_links", ())
    }
    native_local = {record["sample_id"]: record for record in predicted.get("local_attribution", [])}
    if trees is not None:
        background = fsum(tree[0][4] for tree in trees) / len(trees)
        background_scope = "mean_tree_root_prediction"
    else:
        baselines = {record["baseline"] for record in native_local.values()}
        background = next(iter(baselines)) if len(baselines) == 1 else None
        background_scope = "native_tree_training_path_distribution"
    thermal_unverified = training_label_basis(artifact)["basis"] == "thermal_reference_unverified"
    training_rows = [row for row in batch.rows if row.split in (None, "train")]
    training_elements = Counter(row.element for row in training_rows if row.element)
    element_groups = {}
    for row, group in zip(training_rows, components(training_rows), strict=True):
        if row.element:
            element_groups.setdefault(row.element, set()).add(group)
    supported_strata = {(row.element, row.species) for row in training_rows} & {
        (row.element, row.species) for row in batch.rows if row.split == "calibration"
    }
    used_pairs = {sample for pair in request.pairs for sample in (pair.left, pair.right)}
    for row, domain in zip(predicted["predictions"], predicted["domain"], strict=True):
        sample_id = row["sample_id"]
        source = sources.get(sample_id, {})
        vector_sha = digest(vectors[sample_id])
        if input_hashes and input_hashes[sample_id] != vector_sha:
            raise ValueError(f"candidate_prediction_vector_mismatch: {sample_id}")
        calibrated = "lower" in row and "upper" in row
        in_support = domain["status"] == "inside"
        context = request.contexts.get(sample_id)
        element = context.element if context else None
        element_rows = training_elements.get(element, 0)
        unseen_element = element is not None and bool(training_elements) and not element_rows
        element_support = dict(
            element=element,
            identity_basis="candidate_context" if element is not None else "unavailable",
            status=("unseen_in_fit" if unseen_element else "represented_in_fit" if element_rows
                    else "unknown"),
            training_rows=element_rows if element is not None else None,
            training_groups=len(element_groups.get(element, ())) if element is not None else None,
        )
        withheld = request.domain_policy == "supported_only" and (not in_support or unseen_element)
        path = {}
        if not withheld and trees is not None and (len(vectors) <= 1000 or sample_id in used_pairs):
            path = portable_contributions(
                trees, vectors[sample_id], row["prediction"], background=background
            )
            path["contributions"] = dict(zip(names, path["contributions"], strict=True))
            path["method"] = "tree_path"
        elif not withheld and trees is None:
            local = native_local[sample_id]
            path = {key: value for key, value in local.items() if key not in {"domain", "sample_id"}}
            path["reconstructed"] = local["prediction"] + local["additivity_residual"]
        elif not withheld:
            path = dict(prediction=row["prediction"], attribution_status="select_candidate_pair")
        reference = artifact["label_context"]
        same_reference = (
            context is not None and reference is not None
            and context.reference == reference["reference"]
            and context.settings_hash == reference["settings_hash"]
        )
        show_interval = (
            calibrated and in_support and same_reference and not thermal_unverified
            and (element is None or (element, context.species) in supported_strata)
        )
        interval = dict(
            status="empirical" if show_interval
            else "descriptor_support_incomplete" if not in_support
            else "element_outside_training_coverage" if unseen_element
            else "training_thermal_reference_unverified" if calibrated and thermal_unverified
            else "candidate_calibration_reference_unverified" if calibrated and not same_reference
            else "candidate_calibration_stratum_unverified" if calibrated
            else "calibration_unavailable",
            lower=row["lower"] if show_interval else None,
            upper=row["upper"] if show_interval else None,
        )
        records.append(
            dict(
                sample_id=sample_id,
                **path,
                explanation_status=(
                    "withheld_descriptor_support" if withheld and not in_support
                    else "withheld_element_support" if withheld else "model_diagnostic"
                ),
                unit=predicted["target"]["unit"],
                source=source,
                material_identity="declared_unseen" if source.get("material_id") else "unverified",
                domain=domain,
                element_support=element_support,
                prediction_interval=interval,
                label_evidence="unavailable",
                feature_vector_sha256=vector_sha,
            )
        )
    by_sample = {record["sample_id"]: record for record in records}
    columns = {column["name"]: column["unit"] for column in artifact["features"]}
    ratios = ratio_evidence(request.ratios, {key: vectors[key] for key in used_pairs}, columns)
    pairs = [
        pair_report(pair, by_sample, request.contexts, artifact, ratios, columns)
        for pair in request.pairs
    ]
    ranking = None
    if request.ranking:
        def fit_alternates(plan, eligible):
            return ranking_fit(plan, {name: vectors[name] for name in eligible}, eligible)

        ranking = ranking_report(
            request.ranking, by_sample, request.contexts, artifact, fit_alternates
        )
    multi_model_ranking = None
    if request.multi_model_ranking:
        multi_model_input = None
        if request.feature_matrices is not None:
            multi_model_input = {
                "operation": "predict_grouped_v1",
                "feature_matrices": request.feature_matrices,
                "matrix_spec": artifact.get("matrix_spec"),
            }
            if request.datasets is not None:
                multi_model_input["datasets"] = request.datasets
        candidate_inputs_sha = digest([
            list(vectors.items()), predicted.get("input_links_sha256"),
            request.model_dump(mode="json", include={"feature_matrices", "datasets"}),
        ])

        def score_objective(objective_query):
            family = objective_query["artifact"].get("model_family")
            runtime = versions()
            if isinstance(family, str) and family in FORMATS:
                runtime[family] = booster_version(family)
            key = digest([
                candidate_inputs_sha, objective_query["expected_sha256"],
                objective_query.get("local_sample_ids"), runtime,
            ])
            prediction, _, _ = _OBJECTIVE_PREDICTIONS.resolve(
                key, lambda: predict(objective_query), cache_policy,
            )
            return prediction

        multi_model_ranking = multi_model_report(
            request.multi_model_ranking,
            vectors,
            request.contexts,
            artifact,
            score_objective,
            lambda trees, vector, prediction: portable_contributions(
                trees, vector, prediction
            ),
            multi_model_input,
            pairs=request.pairs,
            primary_records=by_sample,
            primary_prediction=predicted,
        )
    if len(vectors) > 1000:
        for row in records:
            if row["sample_id"] in used_pairs:
                continue
            if row["element_support"]["status"] == "unknown":
                row.pop("element_support")
            if row["prediction_interval"]["status"] == "calibration_unavailable":
                row.pop("prediction_interval")
            if not row["source"]:
                row.pop("source")
    return dict(
        scope="unlabelled_candidate_prediction",
        records=records,
        records_sha256=digest(records),
        domain_policy=request.domain_policy,
        feature_columns=artifact["features"],
        model_reference=dict(
            artifact_sha256=query["expected_sha256"],
            dataset_sha256=query["expected_dataset_sha256"],
            selected_features=artifact["selected_features"],
            final_tuned_parameters=(
                artifact["tuning"][-1]["best_params"] if batch.tuning is not None else None
            ),
        ),
        pairs=pairs,
        ranking=ranking,
        multi_model_ranking=multi_model_ranking,
        input_links_sha256=predicted.get("input_links_sha256"),
        background=dict(
            baseline=background,
            scope=background_scope,
            label_median=artifact["training_median"],
            unit=artifact["target"]["unit"],
            reference=artifact["label_context"],
            label_basis=training_label_basis(artifact),
        ),
        applicability="Training descriptor range and nearest-neighbor distance; new-material error is unassessed.",
        **({"omitted_candidate_evidence": {
            "element_support": "unknown", "prediction_interval": "calibration_unavailable",
            "source": "unavailable",
        }} if len(vectors) > 1000 else {}),
    )


def _candidate_adsorption_metadata(dataset):
    metadata = dataset["sample_metadata"]
    tagged = {
        key
        for key, row in metadata.items()
        if any(
            field in row
            for field in ("parent_id", "substrate_id", "species", "ordered_elements", "site_label")
        )
    }
    if not tagged:
        return metadata
    seen = set()
    for line in csv.DictReader(io.StringIO(dataset["observations_csv"], newline="")):
        key = line["sample_id"]
        if key not in tagged:
            continue
        row = metadata[key]
        species = row.get("species", [])
        if (
            not isinstance(species, list)
            or not all(isinstance(symbol, str) for symbol in species)
            or row.get("ordered_elements", []) != species
            or line.get("species") != ",".join(species)
            or any(
                line.get(field) != (row.get(field) or "")
                for field in (
                    "parent_id",
                    "site_label",
                    "substrate_id",
                )
            )
        ):
            raise ValueError(f"candidate_adsorption_metadata_mismatch: {key}")
        seen.add(key)
    if missing := tagged - seen:
        raise ValueError(f"candidate_adsorption_metadata_missing: {min(missing)}")
    return metadata


def local_contributions(model, values, selected, prediction):
    """Mean root value plus per-feature prediction changes on each tree's path."""
    import numpy as np

    row = np.asarray(values[selected], dtype=np.float32)
    contributions = np.zeros(len(values))
    base = 0.0
    for estimator in model.estimators_:
        tree = estimator.tree_
        estimates = tree.value[:, 0, 0]
        base += estimates[0]
        current = 0
        while tree.children_left[current] != -1:
            feature = tree.feature[current]
            go_left = float(row[feature]) <= tree.threshold[current]
            child = tree.children_left[current] if go_left else tree.children_right[current]
            contributions[selected[feature]] += estimates[child] - estimates[current]
            current = child
    base /= len(model.estimators_)
    contributions /= len(model.estimators_)
    return _check_additivity(base, contributions, prediction)


def tree_shap_contributions(model, values, selected, predictions, *, background=None):
    """Return TreeSHAP values using path frequencies or a training background."""
    import numpy as np

    try:
        from shap import ExactExplainer, TreeExplainer, maskers
    except (ImportError, OSError) as exc:
        raise ValueError("tree_shap_dependency_unavailable") from exc

    if background is None:
        explainer = TreeExplainer(model, feature_perturbation="tree_path_dependent")
        background_scope = "tree_path_dependent"
    else:
        # sklearn tree predictions cast features to float32 before threshold
        # comparison. Give the masker and native explainer those same values.
        background = np.asarray(background, dtype=np.float32)
        if background.ndim != 2 or not len(background) or background.shape[1] != len(selected):
            raise ValueError("tree_shap_background_shape_mismatch")
        if not np.isfinite(background).all():
            raise ValueError("tree_shap_background_nonfinite")
        masker = maskers.Independent(background, max_samples=len(background))
        explainer = TreeExplainer(model, data=masker, feature_perturbation="interventional")
        background_scope = "training_interventional"
    selected_values = values[:, selected]
    scores = np.asarray(explainer.shap_values(selected_values, check_additivity=False))
    bases = np.asarray(explainer.expected_value).reshape(-1)
    if scores.shape != selected_values.shape or bases.size != 1:
        raise ValueError("tree_shap_unexpected_regression_output")
    exact = None
    if background is not None and len(selected) <= EXACT_SHAP_MAX_COLUMNS:
        class TreeBackground(maskers.Independent):
            def invariants(self, x):
                # Close coordinates can still straddle a fitted split.
                return self.data == x

        exact_masker = TreeBackground(background, max_samples=len(background))
        exact = ExactExplainer(model.predict, exact_masker)(
            selected_values.astype(np.float32), max_evals=2 ** len(selected), silent=True
        )
        if exact.values.shape != scores.shape or exact.base_values.shape != (len(values),):
            raise ValueError("exact_shap_unexpected_regression_output")
    result = []
    tolerance = _INTERVENTIONAL_RELATIVE_TOLERANCE if background is not None else 1e-12
    for i, (score, prediction) in enumerate(zip(scores, predictions, strict=True)):
        base = float(bases[0])
        evidence = {"algorithm": "native_tree_shap", "baseline_scope": background_scope}
        if exact is not None:
            exact_base = float(exact.base_values[i])
            exact_score = exact.values[i]
            gap = max(abs(base - exact_base), float(np.max(np.abs(score - exact_score))))
            scale = max(1.0, abs(prediction), abs(exact_base) + np.abs(exact_score).sum())
            evidence["exact_comparison_max_difference"] = float(gap)
            native_residual = float(base + score.sum() - prediction)
            if not np.isfinite(gap) or not np.isfinite(native_residual):
                raise ValueError("nonfinite_tree_shap_output")
            if max(gap, abs(native_residual)) > tolerance * scale:
                base, score = exact_base, exact_score
                evidence["algorithm"] = "exact_coalition_fallback"
                evidence["native_additivity_residual"] = native_residual
        contributions = np.zeros(values.shape[1])
        contributions[selected] = score
        result.append(dict(
            _check_additivity(base, contributions, prediction, relative_tolerance=tolerance),
            **evidence,
        ))
    return result


def native_boosting_contributions(model, family, values, selected, predictions):
    """Use the backend's native SHAP output for a fitted boosting model."""
    import numpy as np

    values = np.asarray(values)
    if family == "xgboost":
        model = model.get_booster()
    elif family == "lightgbm":
        model = model.booster_
    scores = np.asarray(score_booster(model, family, values[:, selected], contributions=True))
    if scores.shape != (len(values), len(selected) + 1) or not np.isfinite(scores).all():
        raise ValueError("native_shap_unexpected_regression_output")
    result = []
    for prediction, score in zip(predictions, scores, strict=True):
        contributions = np.zeros(values.shape[1])
        contributions[selected] = score[:-1]
        result.append(
            dict(
                **_check_additivity(
                    float(score[-1]), contributions, prediction, relative_tolerance=2e-5
                ),
                baseline_scope="native_tree_training_path_distribution",
                method="native_tree_shap",
            )
        )
    return result


def _raw_interactions(model, family, values):
    if family == "xgboost":
        from xgboost import DMatrix

        scores = model.get_booster().predict(DMatrix(values, nthread=1), pred_interactions=True)
        return "xgboost_pred_interactions", scores, None
    if family == "catboost":
        from catboost import Pool

        scores = model.get_feature_importance(
            Pool(values), type="ShapInteractionValues", thread_count=1
        )
        return "catboost_shap_interaction_values", scores, model.get_scale_and_bias()[1]
    from shap import TreeExplainer

    fitted = model.booster_ if family == "lightgbm" else model
    explainer = TreeExplainer(fitted, feature_perturbation="tree_path_dependent")
    scores = explainer.shap_interaction_values(values)
    return "shap_tree_path_dependent", scores, explainer.expected_value


def local_interactions(model, family, values, selected, names, main):
    """Validate a square model-interaction decomposition against its main SHAP output."""
    import numpy as np

    try:
        source, raw, bias = _raw_interactions(model, family, values[:, selected])
        raw = np.asarray(raw)
    except (ImportError, OSError):
        return [dict(status="unavailable", reason="interaction_dependency_unavailable")] * len(main)
    except Exception as exc:
        return [
            dict(status="unavailable", reason="backend_interaction_failed", error_type=type(exc).__name__)
        ] * len(main)
    width = len(selected)
    padded = family in {"xgboost", "catboost"}
    side = width + int(padded)
    if raw.shape != (len(main), side, side) or not np.issubdtype(raw.dtype, np.floating):
        return [dict(status="unavailable", reason="unexpected_interaction_shape", algorithm=source)] * len(main)
    if family != "xgboost":
        bias = np.asarray(bias).reshape(-1)
        if bias.size != 1:
            return [dict(status="unavailable", reason="unexpected_interaction_baseline", algorithm=source)] * len(main)
    result = []
    for row, details in zip(raw, main, strict=True):
        tol = details["additivity_tolerance"]
        base = details["baseline"]
        target = np.asarray(details["contributions"])[selected]
        matrix = row[:width, :width]
        if not np.isfinite(row).all():
            result.append(dict(status="unavailable", reason="nonfinite_interactions", algorithm=source))
            continue
        if family == "catboost":
            # The border contains the model intercept. The path expectation
            # also includes weighted leaf values, so take it from ShapValues.
            intercept = float(bias[0])
            border_error = max(
                abs(row[-1, -1]), np.max(abs(row[-1, :-1] - intercept)),
                np.max(abs(row[:-1, -1] - intercept)),
            )
        elif family == "xgboost":
            border_error = max(
                abs(row[-1, -1] - base), np.max(abs(row[-1, :-1])),
                np.max(abs(row[:-1, -1])),
            )
        else:
            border_error = abs(float(bias[0]) - base)
        symmetry_error = float(np.max(abs(matrix - matrix.T)))
        row_error = float(np.max(abs(matrix.sum(axis=1, dtype=float) - target)))
        residual = float(base + matrix.sum(dtype=float) - details["prediction"])
        if not isfinite(border_error) or max(border_error, symmetry_error, row_error, abs(residual)) > tol:
            result.append(dict(status="unavailable", reason="interaction_decomposition_mismatch",
                               algorithm=source))
            continue
        result.append(dict(
            status="checked",
            algorithm=source,
            main_effect_diagonal={names[column]: float(matrix[i, i])
                                  for i, column in enumerate(selected)},
            pairs=[
                dict(features=[names[selected[i]], names[selected[j]]],
                     interaction=float(matrix[i, j]))
                for i in range(width) for j in range(i + 1, width)
            ],
            max_symmetry_error=symmetry_error,
            max_row_sum_error=row_error,
            additivity_residual=residual,
            baseline=base,
            **({"backend_model_intercept": intercept} if family == "catboost" else {}),
        ))
    return result


def portable_contributions(trees, values, prediction, *, background=None):
    """Attribute output using the validated portable nodes in original column coordinates."""
    import numpy as np

    row = np.asarray(values, dtype=np.float32)
    contributions = np.zeros(len(row))
    if background is None:
        background = fsum(nodes[0][4] for nodes in trees) / len(trees)
    for nodes in trees:
        current = 0
        while nodes[current][0] != -1:
            left, right, feature, threshold, parent = nodes[current]
            child = left if float(row[feature]) <= threshold else right
            contributions[feature] += nodes[child][4] - parent
            current = child
    return _check_additivity(background, contributions / len(trees), prediction)


def _check_additivity(base, contributions, prediction, *, relative_tolerance=1e-12):
    import numpy as np

    reconstructed = float(base + contributions.sum())
    residual = reconstructed - prediction
    tolerance = relative_tolerance * max(
        1.0, abs(prediction), abs(base) + np.abs(contributions).sum()
    )
    if not np.isfinite(residual) or abs(residual) > tolerance:
        raise ValueError(
            f"local_contribution_additivity_failed: residual={residual:.8g}, tolerance={tolerance:.8g}"
        )
    return dict(
        baseline=float(base),
        contributions=contributions.tolist(),
        prediction=float(prediction),
        reconstructed=reconstructed,
        additivity_residual=float(residual),
        additivity_tolerance=float(tolerance),
    )
