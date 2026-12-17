"""Forest fitting and prediction checks against existing grouped-regression receipts."""

import csv
import io
import json
from collections import Counter
from dataclasses import dataclass
from math import fsum

from pydantic import Field, model_validator

from chem_compute_ml.feature_explanation_candidates import (
    CandidateContext,
    CandidatePair,
    CandidateRanking,
    DescriptorRatio,
    pair_report,
    ranking_report,
    ratio_evidence,
    training_label_basis,
)
from chem_compute_ml.grouped_regression import (
    Candidate,
    GroupedRegression,
    _check_groups,
    _cv_splits,
    _dataset_version,
    _Record,
    label_provenance,
)
from chem_compute_ml.matrix_regression import DescriptorMatrix, convert, digest
from chem_compute_ml.portable_forest import export, predict, versions
from chem_compute_ml.split_calibration import components


@dataclass
class Evaluation:
    name: int | str
    train: object
    held: object


class CandidateExplanation(_Record):
    candidates: list[Candidate] | None = Field(default=None, min_length=1, max_length=1000)
    feature_matrices: list[DescriptorMatrix] | None = Field(
        default=None, min_length=1, max_length=8
    )
    datasets: list[dict] | None = Field(default=None, min_length=1, max_length=8)
    contexts: dict[str, CandidateContext] = Field(default_factory=dict, max_length=1000)
    pairs: list[CandidatePair] = Field(default_factory=list, max_length=64)
    ratios: list[DescriptorRatio] = Field(default_factory=list, max_length=16)
    ranking: CandidateRanking | None = None

    @model_validator(mode="after")
    def check_input(self):
        if (self.candidates is None) == (self.feature_matrices is None):
            raise ValueError("candidate_explanation_requires_one_input_mode")
        if self.datasets is not None and (
            self.feature_matrices is None or len(self.datasets) != len(self.feature_matrices)
        ):
            raise ValueError("candidate_explanation_dataset_count_mismatch")
        if (
            self.feature_matrices
            and sum(len(matrix.samples) for matrix in self.feature_matrices) > 1000
        ):
            raise ValueError("candidate_explanation_maximum_1000_rows")
        if any(pair.left == pair.right for pair in self.pairs) or len(
            {(pair.left, pair.right) for pair in self.pairs}
        ) != len(self.pairs):
            raise ValueError("candidate_pair_duplicate_or_self_pair")
        if self.ratios and not self.pairs:
            raise ValueError("candidate_ratios_require_pairs")
        return self


def read_batch(raw, reference):
    """Use the existing matrix identity join and restore a supplied receipt's input order."""
    import numpy as np

    matrix = None
    if raw.get("operation") == "matrix_regression_v1":
        raw, matrix = convert(raw)
    batch = GroupedRegression.model_validate(raw)
    if batch.model_family != "random_forest":
        raise ValueError(f"feature_explanation_requires_random_forest:{batch.model_family}")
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
    label_provenance(batch)
    groups = components(rows)
    ids = {}
    for group, row in zip(groups, rows, strict=True):
        ids[group] = min(ids.get(group, row.sample_id), row.sample_id)
    groups = np.array([ids[group] for group in groups])
    values = np.asarray([row.values for row in rows], dtype=np.float64)
    targets = np.asarray([row.label for row in rows], dtype=np.float64)
    if np.max(np.abs(values)) > np.finfo(np.float32).max or np.max(np.abs(targets)) > 1e140:
        raise ValueError("numeric_range_exceeds_forest_explanation")
    return batch, matrix, values, targets, groups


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
    ranked = {row.sample_id: row for row in batch.rows}
    if set(ranked) != {row.sample_id for row in original.rows}:
        raise ValueError("reference_sample_membership_mismatch")
    ordered = batch.model_copy(update={"rows": [ranked[row.sample_id] for row in original.rows]})
    if ordered != original:
        raise ValueError("reference_request_drift")
    return ordered


def evaluations(batch, groups, scope, *, comparison=None):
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

    if len({group for plan in plans for group in groups[plan.held]}) < 2:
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


def fit_forest(batch, values, targets, columns, *, negative_control=False):
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.feature_selection import r_regression

    if np.unique(targets).size < 2:
        raise ValueError("insufficient_training_label_variation")
    if not negative_control and np.any(np.all(values == targets[:, None], axis=0)):
        raise ValueError("label_copy_in_training_features")
    # Match grouped_regression's ordered identity preprocessing and training Pearson selector.
    # Its fold fit is internal. Receipt replay checks both the selection and predictions.
    selected = list(columns)
    if batch.select_k is not None:
        current = values[:, selected]
        centered = current - current.mean(axis=0)
        centered[:, np.ptp(current, axis=0) == 0] = 0
        scores = np.abs(r_regression(centered, targets - targets.mean(), center=False))
        ranked = np.argsort(-scores, kind="stable")[: batch.select_k]
        selected = [selected[i] for i in ranked]
    model = RandomForestRegressor(n_estimators=batch.trees, random_state=batch.seed, n_jobs=1)
    model.fit(values[:, selected], targets)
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
        test_predictions = calibration.get("tests", [])
        if scope == "training":
            records = artifact_predictions
        else:
            records = test_predictions or artifact_predictions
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

    if not isinstance(records, list) or any(not isinstance(record, dict) for record in records):
        raise ValueError("invalid_reference_predictions")
    by_id = {record.get("sample_id"): record for record in records}
    if len(records) != len(by_id):
        raise ValueError("duplicate_reference_prediction")
    for row, prediction in zip(rows, predictions, strict=True):
        record = by_id.get(row.sample_id, {})
        expected = record.get("prediction")
        if (
            type(expected) not in (int, float)
            or (fold is not None and record.get("fold") != fold)
            or ("label" in record and record["label"] != row.label)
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
):
    """Replay the existing data-only format, cross-checking tree nodes and held predictions."""
    names = [column.name for column in batch.features]
    request = batch.model_dump(mode="json")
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
    export(model, snapshot, batch, spec)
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
        "seen",
        "training_median",
        "identity_bound",
        "leave_out_by",
        "held_out_categories",
        "feature_domain",
    )
    if any(artifact.get(key) != native.get(key) for key in (*keys, "label_provenance")):
        raise ValueError("portable_forest_refit_drift")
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
        query["feature_matrices"] = [part["feature_matrix"] for part in parts]
        if parts[0].get("dataset") is not None:
            query["datasets"] = [part["dataset"] for part in parts]
    replay = predict(query)
    _match_predictions(replay["predictions"], batch.rows, expected)
    by_id = {row["sample_id"]: row["prediction"] for row in replay["predictions"]}
    values_by_id = {row.sample_id: row.values for row in batch.rows}
    path_count = 0
    for record in local:
        sample_id = record["sample_id"]
        if record.get("method") == "tree_shap":
            record["portable_replay"] = dict(
                prediction=by_id[sample_id], attribution_status="requires_fitted_tree_frequencies"
            )
            continue
        path = portable_contributions(artifact["trees"], values_by_id[sample_id], by_id[sample_id])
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
        path_count += 1
    return dict(
        status="predictions_and_tree_structure_checked",
        artifact_sha256=pin,
        input="supplied_receipt" if supplied else "serialized_in_memory",
        rows=len(batch.rows),
        local_paths_checked=path_count,
        format=native["format"],
        dataset_sha256=native["dataset_version"]["sha256"],
        independently_pinned=expected_pin is not None,
        origin_authenticated=False,
        candidates=_explain_candidates(candidates, artifact, names, query, ranking_fit)
        if candidates
        else None,
    )


def _explain_candidates(request, artifact, names, replay_query, ranking_fit):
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
                sources[sample_id] = dict(
                    source_sha256=source["source_sha256"],
                    task_id=source.get("task_id"),
                    material_id=metadata.get("material_id"),
                    parent_id=metadata.get("parent_id"),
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
    trees = artifact["trees"]
    background = fsum(tree[0][4] for tree in trees) / len(trees)
    thermal_unverified = training_label_basis(artifact)["basis"] == "thermal_reference_unverified"
    for row, domain in zip(predicted["predictions"], predicted["domain"], strict=True):
        sample_id = row["sample_id"]
        path = portable_contributions(
            trees, vectors[sample_id], row["prediction"], background=background
        )
        path["contributions"] = dict(zip(names, path["contributions"], strict=True))
        source = sources.get(sample_id, {})
        vector_sha = digest(vectors[sample_id])
        if input_hashes and input_hashes[sample_id] != vector_sha:
            raise ValueError(f"candidate_prediction_vector_mismatch: {sample_id}")
        calibrated = "lower" in row and "upper" in row
        in_support = domain["status"] == "inside"
        context = request.contexts.get(sample_id)
        reference = artifact["label_context"]
        same_reference = (
            context is not None and reference is not None
            and context.reference == reference["reference"]
            and context.settings_hash == reference["settings_hash"]
        )
        show_interval = calibrated and in_support and same_reference and not thermal_unverified
        interval = dict(
            status="empirical" if show_interval
            else "descriptor_support_incomplete" if not in_support
            else "training_thermal_reference_unverified" if calibrated and thermal_unverified
            else "candidate_calibration_reference_unverified" if calibrated
            else "calibration_unavailable",
            lower=row["lower"] if show_interval else None,
            upper=row["upper"] if show_interval else None,
        )
        records.append(
            dict(
                sample_id=sample_id,
                **path,
                unit=predicted["target"]["unit"],
                source=source,
                material_identity="declared_unseen" if source.get("material_id") else "unverified",
                domain=domain,
                prediction_interval=interval,
                label_evidence="unavailable",
                feature_vector_sha256=vector_sha,
            )
        )
    by_sample = {record["sample_id"]: record for record in records}
    used_pairs = {sample for pair in request.pairs for sample in (pair.left, pair.right)}
    ratios = ratio_evidence(request.ratios, {key: vectors[key] for key in used_pairs}, names)
    columns = {column["name"]: column["unit"] for column in artifact["features"]}
    pairs = [
        pair_report(pair, by_sample, request.contexts, artifact, ratios, columns)
        for pair in request.pairs
    ]
    ranking = None
    if request.ranking:
        alternates, bootstrap = ranking_fit(request.ranking, vectors)
        ranking = ranking_report(
            request.ranking, by_sample, alternates, request.contexts, artifact, bootstrap
        )
    return dict(
        scope="unlabelled_candidate_prediction",
        records=records,
        records_sha256=digest(records),
        pairs=pairs,
        ranking=ranking,
        input_links_sha256=predicted.get("input_links_sha256"),
        background=dict(
            baseline=background,
            label_median=artifact["training_median"],
            unit=artifact["target"]["unit"],
            reference=artifact["label_context"],
            label_basis=training_label_basis(artifact),
        ),
        applicability="Training descriptor range and nearest-neighbor distance; new-material error is unassessed.",
    )


def _candidate_adsorption_metadata(dataset):
    metadata = dataset["sample_metadata"]
    tagged = {
        key
        for key, row in metadata.items()
        if any(field in row for field in ("parent_id", "species", "ordered_elements", "site_label"))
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


def tree_shap_contributions(model, values, selected, predictions):
    """Use fitted-tree path frequencies as the reference distribution."""
    import numpy as np

    try:
        from shap import TreeExplainer
    except (ImportError, OSError) as exc:
        raise ValueError("tree_shap_dependency_unavailable") from exc

    explainer = TreeExplainer(model, feature_perturbation="tree_path_dependent")
    selected_values = values[:, selected]
    scores = np.asarray(explainer.shap_values(selected_values))
    bases = np.asarray(explainer.expected_value).reshape(-1)
    if scores.shape != selected_values.shape or bases.size != 1:
        raise ValueError("tree_shap_unexpected_regression_output")
    base = bases[0]
    contributions = np.zeros_like(values)
    contributions[:, selected] = scores
    return [
        _check_additivity(float(base), row, prediction)
        for row, prediction in zip(contributions, predictions, strict=True)
    ]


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


def _check_additivity(base, contributions, prediction):
    import numpy as np

    reconstructed = float(base + contributions.sum())
    residual = reconstructed - prediction
    tolerance = 1e-12 * max(1.0, abs(prediction), abs(base) + np.abs(contributions).sum())
    if not np.isfinite(residual) or abs(residual) > tolerance:
        raise ValueError("local_contribution_additivity_failed")
    return dict(
        baseline=float(base),
        contributions=contributions.tolist(),
        prediction=float(prediction),
        reconstructed=reconstructed,
        additivity_residual=float(residual),
        additivity_tolerance=float(tolerance),
    )
