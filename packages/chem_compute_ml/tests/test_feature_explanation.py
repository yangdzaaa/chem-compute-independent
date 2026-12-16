import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from chem_compute_ml.feature_explanation_model import local_contributions
from chem_compute_ml.feature_explanation_statistics import block_exchange, paired_effect
from chem_compute_ml.grouped_regression import grouped_regression
from chem_compute_ml.matrix_regression import convert, digest

from chem_compute_ml import feature_explanation as explanation


def regression(*, explicit=True):
    rng = np.random.default_rng(8141)
    rows = []
    for split, groups in (("train", 16), ("calibration", 6), ("test", 12)):
        if not explicit and split != "train":
            continue
        for group in range(groups):
            key = f"{split}-{group:02}"
            center = float(rng.uniform(-1.5, 1.5))
            for slot, species in enumerate(("CO", "O")):
                x = center + 0.05 * slot
                sample = f"{key}-{species}"
                rows.append(
                    dict(
                        sample_id=sample,
                        values=[x, -2 * x, float(rng.normal()), 1.0],
                        label=4 * x + 3,
                        material_id=key,
                        parent_id=key,
                        rotation_group=key,
                        source_sha256=digest(sample),
                        element=("Fe", "Ni")[group % 2],
                        species=species,
                        split=split if explicit else None,
                        reference="site energy relative to clean",
                        settings_hash="method-a",
                    )
                )
    return dict(
        operation="grouped_regression_v1",
        rows=rows,
        folds=2,
        seed=78,
        trees=10,
        features=[
            dict(name=name, unit="eV", source="synthetic analytic model")
            for name in ("signal", "collinear", "noise", "constant")
        ],
        target=dict(name="energy", unit="eV", source="synthetic linear relation"),
        coverage=0.8 if explicit else None,
    )


def request(batch=None, **overrides):
    return dict(
        regression=regression() if batch is None else batch,
        scope="independent_test",
        permutation_repeats=10,
        bootstrap_repeats=64,
        source_kind="synthetic",
        **overrides,
    )


def effect(report, kind, *features):
    return next(
        item
        for item in report["effects"]
        if item["kind"] == kind and item["features"] == list(features)
    )


def test_independent_joint_permutation_ablation_and_roundtrip():
    batch = regression()
    selected_id = "test-00-CO"
    report = explanation.explain_grouped_regression(
        request(
            batch,
            permutation_donors="within_element",
            local_sample_ids=[selected_id],
            replay_model=True,
        )
    )
    assert report["evaluation_scope"] == "independent_test"
    assert report["scope_evidence"]["claim_ceiling"] == "fitted_model_behavior"
    assert report["target_reference"] == "site energy relative to clean"
    assert (
        report["metrics"]["model"]["group_mae"] < report["metrics"]["training_median"]["group_mae"]
    )
    assert report["fold_reports"][0]["exchange"]["eligible_groups"] == 12
    joint = effect(report, "permutation", "signal", "collinear")
    assert joint["delta_group_mae"] > max(
        effect(report, "permutation", name)["delta_group_mae"]
        for name in ("signal", "collinear", "noise")
    )
    assert joint["interval"]["lower"] > 0
    assert joint["interval"]["status"] == "conditional_group_bootstrap"
    assert joint["cross_element_consistency"] == "positive_across_elements"
    assert effect(report, "ablation", "signal", "collinear")["delta_group_mae"] > 1.0
    assert effect(report, "permutation", "constant")["status"] == "no_perturbation_variation"
    (details,) = report["local"]
    assert details["sample_id"] == selected_id
    assert details["baseline"] + sum(details["contributions"].values()) == pytest.approx(
        details["prediction"]
    )
    assert details["contributions"]["constant"] == 0.0
    assert report["portable_replay"]["rows"] == len(batch["rows"])
    assert report["report_sha256"] == digest(
        {key: val for key, val in report.items() if key != "report_sha256"}
    )
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_out_of_fold_reuses_exact_receipt_with_shuffled_rows():
    batch = regression(explicit=False)
    batch.update(select_k=2, export_model=True)
    trained = grouped_regression(batch)
    trained["predictions"].reverse()
    shuffled = copy.deepcopy(batch)
    shuffled["rows"].reverse()
    options = dict(
        scope="out_of_fold",
        regression_receipt=trained,
        local_sample_ids=["train-00-CO"],
        compact=False,
        bootstrap_repeats=60,
    )
    report = explanation.explain_grouped_regression(dict(regression=shuffled, **options))
    assert report["scope_evidence"]["reference_prediction_rows_checked"] == len(batch["rows"])
    assert report["metrics"]["model"]["row_mae"] == pytest.approx(trained["metrics"]["mae"])
    assert report["regression_request_sha256"] == trained["request_sha256"]
    assert (
        effect(report, "permutation", "signal", "collinear")["interval"]["status"]
        == "descriptive_resampling_range"
    )
    assert all(
        not set(fold["training_ids"]) & set(fold["evaluation_ids"])
        for fold in report["fold_reports"]
    )
    trained["predictions"][0]["prediction"] += 0.05
    with pytest.raises(ValueError, match="reference_prediction_drift"):
        explanation.explain_grouped_regression(dict(regression=shuffled, **options))


def test_held_labels_and_extrapolation_do_not_change_fit():
    batch = regression()
    batch["select_k"] = 1
    sample = next(row for row in batch["rows"] if row["sample_id"] == "test-00-CO")
    sample["values"][2] = 400.0
    options = dict(local_sample_ids=[sample["sample_id"]], replay_model=True)
    first = explanation.explain_grouped_regression(request(batch, **options))
    assert first["local"][0]["outside_features"] == ["noise"]
    assert first["local"][0]["outside_selected_features"] == []
    assert first["metrics"]["outside_training_marginals"]["rows"] > 0
    for row in batch["rows"]:
        if row["split"] in ("test", "calibration"):
            row["label"] = row["values"][2] * 100
        if row["split"] == "test" and row is not sample:
            row["values"][2] = 400 * row["values"][0]
    changed = explanation.explain_grouped_regression(request(batch, **options))
    assert first["local"] == changed["local"]
    assert (
        first["fold_reports"][0]["correlation_sets"]
        == changed["fold_reports"][0]["correlation_sets"]
    )
    assert first["metrics"]["model"] != changed["metrics"]["model"]


def test_independent_receipt_checks_test_predictions_only():
    batch = regression()
    batch["export_model"] = True
    previous = grouped_regression(batch)
    report = explanation.explain_grouped_regression(request(batch, regression_receipt=previous))
    assert report["scope_evidence"]["reference_prediction_rows_checked"] == 24
    assert report["metrics"]["model"]["row_mae"] == pytest.approx(previous["test_metrics"]["mae"])
    previous["calibration"]["tests"][0]["prediction"] += 1
    with pytest.raises(ValueError, match="reference_prediction_drift: test-"):
        explanation.explain_grouped_regression(request(batch, regression_receipt=previous))


def test_leave_one_metal_out_records_disagreement_and_non_exchangeable_groups():
    batch = regression(explicit=False)
    batch["leave_out_by"] = "element"
    for row in batch["rows"]:
        if row["element"] == "Ni":
            row["label"] = -row["label"]
        if row["parent_id"] == "train-01":
            row["species"] = "CO"
    report = explanation.explain_grouped_regression(
        dict(
            regression=batch,
            scope="out_of_fold",
            permutation_donors="within_element",
        )
    )
    assert {
        item["exchange"]["excluded_groups"].get("ambiguous_row_roles", 0)
        for item in report["fold_reports"]
    } == {0, 1}
    assert (
        report["metrics"]["model"]["group_mae"] > report["metrics"]["training_median"]["group_mae"]
    )
    assert set(report["metrics"]["by_element"]) == {"Fe", "Ni"}


def test_block_exchange_aligns_members_and_excludes_unmatched_and_mixed_groups():
    species = ["top", "bridge", "bridge", "top", "top", "bridge", "bridge"]
    elements = ["Fe", "Fe", "Fe", "Fe", "Ni", "Fe", "Ni"]
    rows = [
        SimpleNamespace(sample_id=str(i), species=role, element=metal)
        for i, (role, metal) in enumerate(zip(species, elements, strict=True))
    ]
    exchange = block_exchange(rows, [0, 0, 1, 1, 2, 3, 3], {}, True)
    assert exchange.coverage["excluded_groups"] == {
        "no_compatible_donor": 1,
        "missing_or_mixed_element": 1,
    }
    (order,) = exchange.orders(1, 7)
    assert order.tolist() == [3, 2, 1, 0, 4, 5, 6]
    assert exchange.eligible.tolist() == [True] * 4 + [False] * 3


def test_bootstrap_shared_group_weights_and_analytic_local_decomposition():
    from sklearn.tree import DecisionTreeRegressor

    group = [0, 0, 0, 1, 2, 3, 4, 5]
    deltas = [8, 6, 4, 0, 0, 0, 0, 0]
    summary = paired_effect(deltas, group, 100, 0.9, 81, "independent_test")
    assert summary["delta_group_mae"] == 1.0
    assert summary["interval"]["lower"] == 0
    assert summary["interval"]["upper"] >= 2
    tree = DecisionTreeRegressor(max_depth=1).fit([[0], [1], [2], [3]], [0, 0, 4, 4])
    model = SimpleNamespace(estimators_=[tree])
    row = np.array([100, 3.0])
    local = local_contributions(model, row, [1], 4.0)
    assert local["baseline"] == 2.0
    assert local["contributions"] == [0.0, 2.0]
    with pytest.raises(ValueError, match="local_contribution_additivity_failed"):
        local_contributions(model, row, [1], 4.01)


@pytest.mark.parametrize(
    "fault, diagnostic",
    [
        ("parent", "material_parent_or_rotation_leakage"),
        ("rotation", "material_parent_or_rotation_leakage"),
        ("source", "duplicate_source"),
        ("label_copy", "label_copy_in_training_features"),
        ("one_test_group", "insufficient_evaluation_groups"),
        ("global_fit", "preprocessing_leakage"),
        ("causality", "Extra inputs are not permitted"),
        ("test_local", "out_of_scope_local_sample"),
    ],
)
def test_fault_injection(fault, diagnostic):
    batch = regression()
    train, test = batch["rows"][0], batch["rows"][-1]
    options = request(batch)
    field = {"parent": "parent_id", "rotation": "rotation_group", "source": "source_sha256"}.get(
        fault
    )
    if field:
        test[field] = train[field]
    elif fault == "label_copy":
        for row in batch["rows"]:
            row["values"][0] = row["label"]
    elif fault == "one_test_group":
        batch["rows"] = [
            row
            for row in batch["rows"]
            if row["split"] != "test" or row["parent_id"] == test["parent_id"]
        ]
    elif fault == "global_fit":
        options["feature_preparation"] = "global_prefit"
    elif fault == "causality":
        options["claim"] = "causal"
    else:
        options["local_sample_ids"] = [train["sample_id"]]
    with pytest.raises(ValueError, match=diagnostic):
        explanation.explain_grouped_regression(options)


def test_budget_cache_repeatability_content_and_version_invalidation(monkeypatch):
    cache = explanation.FeatureExplanationCache()
    batch = regression()
    options = request(batch)
    original_fit = explanation.fit_forest
    calls = []

    def observe(*args):
        calls.append(True)
        return original_fit(*args)

    monkeypatch.setattr(explanation, "fit_forest", observe)
    report = explanation.explain_grouped_regression(options, cache=cache)
    assert len(calls) <= report["budget"]["max_fit_count"]
    calls.clear()
    hit = explanation.explain_grouped_regression(options, cache=cache)
    assert hit == report
    hit["effects"].clear()
    assert explanation.explain_grouped_regression(options, cache=cache) == report
    assert calls == []
    with pytest.raises(ValueError, match="explanation_budget_exceeded"):
        explanation.explain_grouped_regression({**options, "max_work": 1}, cache=cache)
    assert calls == []
    batch["rows"][0]["values"][2] += 0.5
    changed = explanation.explain_grouped_regression(options, cache=cache)
    assert calls and changed["report_sha256"] != report["report_sha256"]
    calls.clear()
    runtime = explanation.versions()
    monkeypatch.setattr(explanation, "versions", lambda: {**runtime, "numpy": "version-changed"})
    rerun = explanation.explain_grouped_regression(options, cache=cache)
    assert calls and rerun["report_sha256"] != changed["report_sha256"]


def test_electronic_producer_matrix_and_data_only_forest_replay():
    path = Path(__file__).parent / "fixtures" / "dos_matrix_945907b1.json"
    matrix = json.loads(path.read_text())
    source = dict(
        operation="matrix_regression_v1",
        feature_matrix=matrix,
        labels=[
            dict(
                sample_id=row["id"],
                source_sha256=row["source_sha256"],
                task_id=row["task_id"],
                material_id=row["id"],
                parent_id=row["id"],
                rotation_group=row["id"],
                label=float(row["id"]) + 7.5,
                reference="relative to clean",
                settings_hash="method-a",
                element=row["resolved_sites"][0]["species"][0],
            )
            for row in reversed(matrix["provenance"])
        ],
        target=dict(name="energy", unit="eV", source="synthetic labels"),
        seed=17,
        trees=4,
        folds=2,
        export_model=True,
    )
    batch, meta = convert(source)
    previous = grouped_regression(batch, matrix_spec=meta["spec"])
    options = dict(
        regression=source,
        regression_receipt=previous,
        scope="training",
        source_kind="replay",
        replay_model=True,
        local_sample_ids=["2"],
    )
    report = explanation.explain_grouped_regression(options)
    assert report["matrix_evidence"]["matrix_sha256"] == digest(matrix)
    assert report["matrix_evidence"]["spec"]["reference"] == "E-E_F per sample"
    assert report["portable_replay"]["artifact_sha256"] == previous["artifact_sha256"]
    assert report["portable_replay"]["input"] == "supplied_receipt"
    assert report["scope_evidence"]["reference_prediction_rows_checked"] == 2
    assert report["local"][0]["prediction"] == previous["export_check"][1]["prediction"]
    previous["artifact"]["trees"][0][0][4] += 0.01
    previous["artifact_sha256"] = digest(previous["artifact"])
    with pytest.raises(ValueError, match="portable_forest_refit_drift"):
        explanation.explain_grouped_regression(options)
