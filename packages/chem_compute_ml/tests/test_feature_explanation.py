import copy
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from chem_compute_ml.feature_explanation_model import local_contributions, portable_contributions
from chem_compute_ml.feature_explanation_output import read_explanation_export
from chem_compute_ml.feature_explanation_statistics import (
    block_exchange,
    conditioning_strata,
    paired_effect,
    rank_stability,
)
from chem_compute_ml.grouped_regression import grouped_regression
from chem_compute_ml.matrix_regression import convert, digest

from chem_compute_ml import feature_explanation as explanation


def test_ranking_agreement_reports_reversal_and_sparse_overlap():
    def effect_(feature, first, second):
        return dict(
            kind="permutation",
            features=[feature],
            status="descriptive",
            delta_group_mae=first,
            by_fold=[
                dict(fold=0, status="descriptive", delta_group_mae=first),
                dict(fold=1, status="descriptive", delta_group_mae=second),
            ],
        )

    effects = [effect_(name, rank, -rank) for rank, name in enumerate("abc", 1)]
    opposite = [effect_(name, -rank, rank) for rank, name in enumerate("abc", 1)]
    result = rank_stability(
        effects, {"element": {"effects": opposite}, "parent_id": {"effects": opposite[:2]}}
    )["permutation"]
    assert result["spearman_range"] == [-1.0, -1.0]
    assert result["holdout_comparisons"]["element"] == dict(shared_effects=3, spearman=-1.0)
    assert result["holdout_comparisons"]["parent_id"] == dict(shared_effects=2, spearman=None)


def test_objective_discordance_excludes_ties_and_matches_exhaustive_pairs():
    from itertools import combinations

    from chem_compute_ml.feature_explanation_candidates import _discordance

    left = [0, 0, 1, 2, 1, 4, 2]
    right = [3, 4, 4, 0, 1, 1, 1]
    products = [
        (left[i] - left[j]) * (right[i] - right[j])
        for i, j in combinations(range(len(left)), 2)
    ]
    comparable = [value for value in products if value]
    assert _discordance(left, right) == (sum(v < 0 for v in comparable) / len(comparable), len(comparable))
    assert _discordance([0, 0], [1, 2]) == (None, 0)


def test_multi_model_ranking_keeps_units_contributions_and_pareto_conflicts(monkeypatch):
    from chem_compute_ml import feature_explanation_model as replay

    batch = regression()
    batch["export_model"] = True
    first = grouped_regression(batch)
    second_batch = copy.deepcopy(batch)
    second_batch["target"] = dict(name="free_energy", unit="kJ/mol", source="analytic")
    for row in second_batch["rows"]:
        row["label"] = -row["label"]
    second = grouped_regression(second_batch)
    prediction_calls = []
    original_predict = replay.predict

    def observe(raw):
        if raw["expected_sha256"] == second["artifact_sha256"]:
            prediction_calls.append("secondary")
        return original_predict(raw)

    monkeypatch.setattr(replay, "predict", observe)
    monkeypatch.setattr(replay, "_OBJECTIVE_PREDICTIONS", replay.RegressionCache())
    candidates = [
        dict(sample_id=f"candidate-{i}", values=[float(i) / 2, -float(i) / 2, 0.1, 1.0])
        for i in range(4)
    ]
    models = [
        dict(
            name="energy",
            artifact=first["artifact"],
            expected_artifact_sha256=first["artifact_sha256"],
            direction="lower",
        ),
        dict(
            name="free_energy",
            artifact=second["artifact"],
            expected_artifact_sha256=second["artifact_sha256"],
            direction="lower",
        ),
    ]
    options = dict(
        regression=batch,
        regression_receipt=first,
        expected_regression_receipt_sha256=digest(first),
        expected_artifact_sha256=first["artifact_sha256"],
        scope="training",
        replay_model=True,
        permutation_repeats=0,
        ablate=False,
        bootstrap_repeats=0,
        candidate_explanation=dict(
            candidates=candidates,
            multi_model_ranking=dict(models=models, k=2, degeneracy=0.1),
        ),
    )
    report = explanation.explain_grouped_regression(options)
    multi = report["portable_replay"]["candidates"]["multi_model_ranking"]
    assert multi["status"] == "descriptive"
    assert multi["aggregation"] == "pareto_only_no_unit_conversion"
    assert multi["target_units"] == {"energy": "eV", "free_energy": "kJ/mol"}
    assert multi["models"]["energy"]["contribution_status"] == "checked"
    assert prediction_calls == ["secondary"]
    shifted_analysis = explanation.explain_grouped_regression(dict(options, include_group_errors=True))
    assert shifted_analysis["analysis_sha256"] != report["analysis_sha256"]
    assert shifted_analysis["portable_replay"]["candidates"]["multi_model_ranking"] == multi
    assert prediction_calls == ["secondary"]
    assert multi["objective_conflicts"][0]["status"] == "conflicting"
    assert multi["relative_decomposition"][0]["status"] == "unit_or_reference_mismatch"
    assert multi["relative_decomposition"][0]["returned_records"] == 0
    assert multi["cohorts"][0]["status"] == "descriptive"
    assert all(
        row["pareto_rank"] is not None
        for row in multi["records"] if row["status"] == "eligible"
    )
    assert all(
        "energy" in row["internal_contributions"]
        for row in multi["records"] if row["status"] == "eligible"
    )
    conflict_artifact = copy.deepcopy(second["artifact"])
    conflict_artifact["label_context"]["reference"] = "unmatched-reference"
    conflict_models = copy.deepcopy(models)
    conflict_models[1]["artifact"] = conflict_artifact
    conflict_models[1]["expected_artifact_sha256"] = digest(conflict_artifact)
    conflict = explanation.explain_grouped_regression(
        dict(
            regression=batch,
            regression_receipt=first,
            expected_regression_receipt_sha256=digest(first),
            expected_artifact_sha256=first["artifact_sha256"],
            scope="training",
            replay_model=True,
            permutation_repeats=0,
            ablate=False,
            bootstrap_repeats=0,
            candidate_explanation=dict(
                candidates=candidates,
                multi_model_ranking=dict(models=conflict_models, k=2, degeneracy=0.1),
            ),
        )
    )
    conflict_report = conflict["portable_replay"]["candidates"]["multi_model_ranking"]
    assert conflict_report["status"] == "target_reference_conflict"
    assert all(row["pareto_rank"] is None for row in conflict_report["records"])
    broken = copy.deepcopy(models)
    broken[1]["expected_artifact_sha256"] = "f" * 64
    fallback = explanation.explain_grouped_regression(
        dict(
            regression=batch,
            regression_receipt=first,
            expected_regression_receipt_sha256=digest(first),
            expected_artifact_sha256=first["artifact_sha256"],
            scope="training",
            replay_model=True,
            permutation_repeats=0,
            ablate=False,
            bootstrap_repeats=0,
            candidate_explanation=dict(
                candidates=candidates,
                multi_model_ranking=dict(models=broken, k=2, degeneracy=0.1),
            ),
        )
    )
    degraded = fallback["portable_replay"]["candidates"]["multi_model_ranking"]
    assert degraded["status"] == "single_objective_only"
    assert degraded["successful_models"] == ["energy"]
    assert "free_energy" in degraded["failed_models"]

    for columns in (second["artifact"]["features"][::-1], second["artifact"]["features"][:-1]):
        wrong_artifact = dict(second["artifact"], features=columns)
        diagnostic = explanation.explain_grouped_regression(dict(
            options,
            candidate_explanation=dict(
                candidates=candidates,
                multi_model_ranking=dict(models=[
                    models[0], dict(models[1], artifact=wrong_artifact,
                                    expected_artifact_sha256=digest(wrong_artifact)),
                ], k=2, degeneracy=0.1),
            ),
        ))["portable_replay"]["candidates"]["multi_model_ranking"]
        assert diagnostic["failed_models"]["free_energy"]["reason"] == "multi_model_feature_contract_mismatch"
        assert diagnostic["pareto_front_ids"] == []

    same_models = copy.deepcopy(models)
    seed_variant = grouped_regression(dict(batch, seed=batch["seed"] + 1))
    same_models[1]["name"] = "alternate_seed"
    same_models[1]["artifact"] = seed_variant["artifact"]
    same_models[1]["expected_artifact_sha256"] = seed_variant["artifact_sha256"]
    same = explanation.explain_grouped_regression(
        dict(
            dict(
                regression=batch,
                regression_receipt=first,
                expected_regression_receipt_sha256=digest(first),
                expected_artifact_sha256=first["artifact_sha256"],
                scope="training",
                replay_model=True,
                permutation_repeats=0,
                ablate=False,
                bootstrap_repeats=0,
            ),
            candidate_explanation=dict(
                candidates=candidates,
                multi_model_ranking=dict(
                    models=same_models, k=2, degeneracy=0.1, relative_decomposition_limit=2,
                ),
            ),
        )
    )
    same_multi = same["portable_replay"]["candidates"]["multi_model_ranking"]
    assert same_multi["relative_decomposition"][0]["status"] == "checked"
    delta_rows = same_multi["relative_decomposition"][0]["records"]
    assert len(delta_rows) == 2
    assert any(abs(row["prediction_delta"]) > 1e-5 for row in delta_rows)
    assert all(
        abs(row["additivity_residual"]) <= row["additivity_tolerance"]
        for row in delta_rows
    )

    def missing_backend(raw):
        if raw["expected_sha256"] == second["artifact_sha256"]:
            raise ValueError("model_family_unavailable:testing")
        return original_predict(raw)

    monkeypatch.setattr(replay, "predict", missing_backend)
    partial = explanation.explain_grouped_regression(dict(options, cache_policy="bypass"))
    survivor = partial["portable_replay"]["candidates"]["multi_model_ranking"]
    assert survivor["failed_models"]["free_energy"]["reason"] == "model_family_unavailable:testing"
    assert survivor["records"][0]["objective_scores"]["energy"] == multi["records"][0]["objective_scores"]["energy"]


def test_metal_donor_scope_distinguishes_between_element_signal():
    batch = regression()
    for row in batch["rows"]:
        metal = 1.0 if row["element"] == "Fe" else 0.0
        row["values"][0] = metal
        row["values"][1] = metal
        row["label"] = 4.0 * metal + 2.0
    opts = request(
        batch, ablate=False, single_features=[], joint_features=[["signal", "collinear"]]
    )
    across = explanation.explain_grouped_regression(opts)
    within = explanation.explain_grouped_regression(dict(opts, permutation_donors="within_element"))
    assert effect(across, "permutation", "signal", "collinear")["delta_group_mae"] > 1
    assert (
        effect(within, "permutation", "signal", "collinear")["status"]
        == "no_perturbation_variation"
    )
    assert across["methods"]["permutation_estimand"] != within["methods"]["permutation_estimand"]


def test_reversed_independent_response_exposes_failure_of_learned_signal():
    batch = regression()
    batch["trees"] = 32
    for row in batch["rows"]:
        signal = row["values"][0]
        direction = -1.0 if row["split"] == "test" else 1.0
        row["label"] = 5.0 + 4.0 * direction * signal
        row["values"][2:] = [0.0, 1.0]
    options = request(batch, negative_control_repeats=12, negative_control_donors="all_groups")
    report = explanation.explain_grouped_regression(options)
    control = report["negative_control"]
    assert control["signal_check"] == "review_signal_or_leakage"
    assert control["interval"]["status"] == "conditional_group_bootstrap"
    assert control["delta_group_mae"] < 0
    assert effect(report, "permutation", "noise")["status"] == "no_perturbation_variation"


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


@pytest.mark.parametrize("family", ["random_forest", "xgboost", "lightgbm", "catboost"])
def test_shap_interactions_recover_exact_binary_coalitions(family, monkeypatch):
    from chem_compute_ml.grouped_regression import GroupedRegression, _build_regressor

    from chem_compute_ml import feature_explanation_model as explanations

    pytest.importorskip("shap" if family == "random_forest" else family, exc_type=ImportError)
    if family == "lightgbm":
        pytest.importorskip("shap", exc_type=ImportError)
    batch = GroupedRegression.model_validate(dict(regression(), model_family=family))
    # Fully crossed independent inputs with identical node cover under either split order.
    cells = np.array([[0., 0., 1.], [1., 0., 1.], [0., 1., 1.], [1., 1., 1.]])
    x = np.repeat(cells, 24, axis=0)
    y = x[:, 0] * x[:, 1] + .13 * x[:, 0] + 3.
    params = {
        "random_forest": {"bootstrap": False, "max_depth": 2},
        "xgboost": {"max_depth": 2},
        "lightgbm": {"min_child_samples": 2},
        "catboost": {"depth": 2, "bootstrap_type": "No", "random_strength": 0},
    }
    model = _build_regressor(batch, params[family])
    model.fit(x, y)
    prediction = model.predict(cells)
    selected = [0, 1, 2]
    names = ["first", "second", "constant"]
    if family == "random_forest":
        main = explanations.tree_shap_contributions(model, cells, selected, prediction)
    else:
        main = explanations.native_boosting_contributions(model, family, cells, selected, prediction)
    out = explanations.local_interactions(model, family, cells, selected, names, main)
    assert all(row["status"] == "checked" for row in out), out
    second_difference = float(prediction[3] - prediction[2] - prediction[1] + prediction[0])
    assert second_difference > 0.1
    for i, row in enumerate(out):
        # For independent balanced binary support, each off-diagonal term is
        # one half the second difference of the four coalition expectations.
        expected = (-1 if i in (1, 2) else 1) * second_difference / 8
        assert row["pairs"][0]["features"] == names[:2]
        assert row["pairs"][0]["interaction"] == pytest.approx(expected, abs=2e-6)
        assert all(pair["interaction"] == pytest.approx(0) for pair in row["pairs"][1:])
        assert row["main_effect_diagonal"]["constant"] == pytest.approx(0)
        assert abs(row["additivity_residual"]) <= main[i]["additivity_tolerance"]
    source, corrupted, bias = explanations._raw_interactions(model, family, cells)
    corrupted = np.asarray(corrupted).copy()
    corrupted[0, 0, 1] += 1
    monkeypatch.setattr(explanations, "_raw_interactions", lambda *_: (source, corrupted, bias))
    checked = explanations.local_interactions(model, family, cells, selected, names, main)
    assert checked[0]["reason"] == "interaction_decomposition_mismatch"
    assert checked[1:] == out[1:]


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


@pytest.mark.parametrize("field, value", [
    ("fold", True), ("label", True), ("prediction", float("inf")), ("sample_id", ["s"]),
])
def test_reference_replay_rejects_ambiguous_or_nonfinite_values(field, value):
    from types import SimpleNamespace

    from chem_compute_ml.feature_explanation_model import _match_predictions

    record = dict(sample_id="s", label=1.0, prediction=1.0, fold=1)
    record[field] = value
    with pytest.raises(ValueError, match="reference_prediction"):
        _match_predictions([record], [SimpleNamespace(sample_id="s", label=1.0)], [record["prediction"]], 1)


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


def test_group_error_pages_reconstruct_weighted_model_and_baseline_scores():
    batch = regression()
    opts = request(
        batch, include_group_errors=True, group_error_limit=5,
        evaluation_weights={"test-00-CO": 4}, ablate=False, show_cache_status=True,
    )
    opts.update(permutation_repeats=0, bootstrap_repeats=0)
    cache = explanation.FeatureExplanationCache()
    first = explanation.explain_grouped_regression(opts, cache=cache)
    page = first["group_errors"]
    rows = page["records"][:]
    assert page["unit"] == "eV" and page["page"]["total"] == 12
    for offset in (5, 10):
        assert page["page"]["next_offset"] == offset
        next_page = explanation.explain_grouped_regression(dict(
            opts, group_error_offset=offset, expected_analysis_sha256=first["analysis_sha256"],
        ), cache=cache)
        assert next_page["cache_status"] == "hit"
        page = next_page["group_errors"]
        rows.extend(page["records"])
    assert page["page"]["next_offset"] is None
    assert {row["fold"] for row in rows} == {"test"}
    assert sum(row["rows"] for row in rows) == 24
    for key, metric in (("model_mae", "model"), ("training_median_mae", "training_median")):
        assert np.mean([row[key] for row in rows]) == pytest.approx(
            first["metrics"][metric]["group_mae"]
        )
    first_labels = [r["label"] for r in batch["rows"] if r["sample_id"].startswith("test-00-")]
    median = float(np.median([r["label"] for r in batch["rows"] if r["split"] == "train"]))
    expected = (4 * abs(median - first_labels[0]) + abs(median - first_labels[1])) / 5
    assert rows[0]["training_median_mae"] == pytest.approx(expected)

    altered = copy.deepcopy(opts)
    altered["regression"]["rows"][-1]["label"] += 0.5
    with pytest.raises(ValueError, match="explanation_analysis_digest_mismatch"):
        explanation.explain_grouped_regression(
            dict(altered, expected_analysis_sha256=first["analysis_sha256"]), cache=cache
        )


def test_local_contribution_pages_preserve_analysis_pin():
    batch = regression()
    options = request(
        batch,
        local_sample_ids=["test-00-CO", "test-01-CO"],
        ablate=False,
        local_limit=1,
        show_cache_status=True,
    )
    first = explanation.explain_grouped_regression(options)
    assert first["local_page"] == dict(total=2, offset=0, returned=1, next_offset=1)
    second = explanation.explain_grouped_regression(dict(
        options,
        local_offset=1,
        expected_analysis_sha256=first["analysis_sha256"],
    ))
    assert second["local_page"] == dict(total=2, offset=1, returned=1, next_offset=None)
    assert second["local"][0]["sample_id"] == "test-01-CO"
    assert second["analysis_sha256"] == first["analysis_sha256"]


def test_explanation_stability_binds_background_drift_and_blind_groups():
    pytest.importorskip("shap", exc_type=ImportError)
    batch = regression(explicit=False)
    batch["folds"] = 4
    options = dict(
        regression=batch,
        scope="out_of_fold",
        local_sample_ids=["train-00-CO"],
        local_attribution="tree_shap",
        tree_shap_background="training_interventional",
        permutation_repeats=3,
        ablate=False,
        bootstrap_repeats=0,
        comparison_holdouts=["element"],
        compact=False,
    )
    result = explanation.explain_grouped_regression(options)
    summary = result["explanation_stability"]
    assert summary["model_seed"] == batch["seed"]
    assert summary["background"]["scopes"] == ["training_interventional"]
    assert summary["background"]["rows"] == [24]
    assert summary["background"]["sample_ids_sha256"]
    assert summary["feature_diagnostics"]["basis"] == "training partition in each fit"
    assert summary["distribution_drift"]["fold_outside_marginal_rows"]
    assert summary["blind_group_difference"]["evaluated_groups"] >= 2
    assert summary["blind_group_difference"]["holdout_axes"]["element"] == "descriptive"
    assert summary["causal_interpretation"] == "not_assessed"
    controls = dict(options, background_rows=5, background_comparison_seed=59)
    smaller = explanation.explain_grouped_regression(controls)
    (local,) = smaller["local"]
    (main,) = result["local"]
    assert local["prediction"] == main["prediction"]
    assert local["background"]["rows"] == 5
    revised = local["background_sensitivity"]
    assert revised["status"] == "compared" and revised["shared_rows"] < 5
    assert revised["max_abs_contribution_delta"] > 0
    assert abs(revised["additivity_residual"]) < 1e-5
    assert smaller["analysis_sha256"] != result["analysis_sha256"]
    same = explanation.explain_grouped_regression(dict(controls, background_comparison_seed=batch["seed"]))
    assert same["local"][0]["background_sensitivity"]["status"] == "same_membership"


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


def test_tree_shap_references_match_exact_two_feature_enumeration():
    pytest.importorskip("shap", exc_type=ImportError)
    from chem_compute_ml.feature_explanation_model import tree_shap_contributions
    from sklearn.tree import DecisionTreeRegressor

    train = [[0, 0], [0, 2], [2, 0], [2, 2], [2, 2], [2, 2]]
    model = DecisionTreeRegressor(max_depth=2, random_state=3).fit(train, [0, 2, 3, 8, 8, 8])
    point = np.asarray([[2.0, 2.0]])
    background = np.asarray(train, dtype=float)
    prediction = float(model.predict(point)[0])
    (actual,) = tree_shap_contributions(
        model, point, [0, 1], [prediction], background=background
    )

    def interventional(known):
        filled = background.copy()
        for index in known:
            filled[:, index] = point[0, index]
        return float(model.predict(filled).mean())

    tree = model.tree_

    def path_expectation(known, node=0):
        left, right = tree.children_left[node], tree.children_right[node]
        if left == right:
            return tree.value[node, 0, 0]
        feature = tree.feature[node]
        if feature in known:
            child = left if point[0, feature] <= tree.threshold[node] else right
            return path_expectation(known, child)
        counts = tree.weighted_n_node_samples
        return sum(
            counts[child] * path_expectation(known, child) for child in (left, right)
        ) / counts[node]

    def exact(value):
        return [
            0.5 * (value({feature}) - value(set()))
            + 0.5 * (value({0, 1}) - value({1 - feature}))
            for feature in range(2)
        ]

    assert actual["baseline_scope"] == "training_interventional"
    assert actual["algorithm"] == "native_tree_shap"
    assert actual["baseline"] == pytest.approx(interventional(set()))
    assert actual["contributions"] == pytest.approx(exact(interventional))
    assert actual["prediction"] == pytest.approx(prediction)
    (path,) = tree_shap_contributions(model, point, [0, 1], [prediction])
    assert path["baseline"] == pytest.approx(path_expectation(set()))
    assert path["contributions"] == pytest.approx(exact(path_expectation))
    assert path["contributions"] != pytest.approx(actual["contributions"])


def test_native_shap_drift_uses_small_exact_check_and_fails_closed_for_wider_models(monkeypatch):
    shap = pytest.importorskip("shap", exc_type=ImportError)
    from chem_compute_ml.feature_explanation_model import tree_shap_contributions
    from sklearn.tree import DecisionTreeRegressor

    original = shap.TreeExplainer.shap_values

    def corrupted(self, *args, **kwargs):
        scores = original(self, *args, **kwargs)
        # Preserve the sum while misallocating two contributions.
        scores[:, :2] += [1.0, -1.0]
        if scores.shape[1] > 4:
            scores[:, 0] += 1.0
        return scores

    monkeypatch.setattr(shap.TreeExplainer, "shap_values", corrupted)
    background = np.array([[0, 0], [0, 2], [2, 0], [2, 2]], dtype=float)
    model = DecisionTreeRegressor(max_depth=2).fit(background, [0, 2, 3, 5])
    point = background[-1:]
    (actual,) = tree_shap_contributions(
        model, point, [0, 1], model.predict(point), background=background
    )
    assert actual["algorithm"] == "exact_coalition_fallback"
    assert abs(actual["native_additivity_residual"]) < 1e-6
    assert actual["exact_comparison_max_difference"] > 0.9
    assert actual["contributions"] == pytest.approx([1.5, 1.0])

    expanded = np.pad(background, ((0, 0), (0, 3)))
    model = DecisionTreeRegressor(max_depth=2).fit(expanded, [0, 2, 3, 5])
    with pytest.raises(ValueError, match="local_contribution_additivity_failed"):
        tree_shap_contributions(
            model, expanded[-1:], list(range(5)), model.predict(expanded[-1:]),
            background=expanded,
        )


def test_exact_masking_distinguishes_near_equal_values_across_a_split():
    pytest.importorskip("shap", exc_type=ImportError)
    from chem_compute_ml.feature_explanation_model import tree_shap_contributions
    from sklearn.tree import DecisionTreeRegressor

    background = np.array([[1.0], [1.000003]])
    assert np.isclose(*background[:, 0])
    model = DecisionTreeRegressor(max_depth=1).fit(background, [1.0, 9.0])
    point = background[1:]
    (local,) = tree_shap_contributions(model, point, [0], model.predict(point), background=background)
    assert local["baseline"] == pytest.approx(5.0)
    assert local["contributions"] == pytest.approx([4.0])
    assert local["exact_comparison_max_difference"] < 1e-6


@pytest.mark.parametrize("family", ["xgboost", "lightgbm", "catboost"])
def test_boosting_native_explanation_and_reloaded_additivity(family, monkeypatch):
    pytest.importorskip(family, exc_type=ImportError)
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    from test_regression_chain import training

    batch = dict(training(), model_family=family)
    inputs, matrix = convert(batch)
    receipt = grouped_regression(inputs, matrix_spec=matrix["spec"]) | {"matrix": matrix}
    options = dict(
        regression=batch,
        regression_receipt=receipt,
        expected_regression_receipt_sha256=digest(receipt),
        expected_artifact_sha256=receipt["artifact_sha256"],
        scope="training",
        local_attribution="native_tree_shap",
        replay_model=True,
        local_sample_ids=["s0"],
        permutation_repeats=0,
        ablate=False,
        bootstrap_repeats=0,
    )
    report = explanation.explain_grouped_regression(options)
    (local,) = report["local"]
    assert local["method"] == "native_tree_shap"
    assert local["baseline_scope"] == "native_tree_training_path_distribution"
    assert abs(local["additivity_residual"]) <= local["additivity_tolerance"]
    assert local["portable_replay"]["max_component_difference"] <= local["additivity_tolerance"]


def test_interventional_background_is_training_fold_only():
    pytest.importorskip("shap", exc_type=ImportError)
    batch = regression()
    options = dict(
        regression=batch,
        scope="independent_test",
        local_sample_ids=["test-00-CO"],
        local_attribution="tree_shap",
        tree_shap_background="training_interventional",
        permutation_repeats=0,
        ablate=False,
        bootstrap_repeats=0,
    )
    report = explanation.explain_grouped_regression(options)
    (local,) = report["local"]
    assert local["baseline_scope"] == "training_interventional"
    assert abs(local["additivity_residual"]) <= local["additivity_tolerance"]
    for row in batch["rows"]:
        if row["split"] != "train" and row["sample_id"] != "test-00-CO":
            row["values"][2] += 800
            row["label"] += 50
    on_changed_holdout = explanation.explain_grouped_regression(options)
    assert on_changed_holdout["local"] == [local]
    assert on_changed_holdout["metrics"] != report["metrics"]


def test_metal_holdout_comparison_carries_its_own_background_and_rejects_parent_overlap():
    pytest.importorskip("shap", exc_type=ImportError)
    batch = regression(explicit=False)
    batch["folds"] = 4
    options = dict(
        regression=batch, scope="out_of_fold", comparison_holdouts=["element", "parent_id"],
        compact=False, permutation_repeats=3, bootstrap_repeats=0, ablate=False,
        local_sample_ids=["train-00-CO"], local_attribution="tree_shap",
        tree_shap_background="training_interventional",
    )
    result = explanation.explain_grouped_regression(options)
    (local,) = result["local"]
    metal = local["holdout_stability"]["element"]
    comparison = result["holdout_comparisons"]["element"]
    fold = comparison["fold_reports"][metal["fold"]]
    assert fold["held_out_category"] == "Fe"
    expected = sorted(fold["training_ids"], key=lambda sample: digest([batch["seed"], sample]))
    assert metal["background"]["sample_ids_sha256"] == digest(expected)
    assert metal["background"]["sample_ids_sha256"] != local["background"]["sample_ids_sha256"]
    assert metal["baseline_scope"] == "training_interventional"
    assert {row["element"] for row in batch["rows"] if row["sample_id"] in expected} == {"Ni"}
    assert metal["element_support"] == dict(
        status="unseen_in_fit", training_rows=0, training_groups=0
    )
    primary = result["fold_reports"][local["fold"]]
    assert metal["training_overlap"] == dict(
        primary_rows=len(primary["training_ids"]),
        comparison_rows=len(expected),
        shared_rows=len(set(primary["training_ids"]) & set(expected)),
    )

    contaminated = copy.deepcopy(batch)
    contaminated["rows"][2]["parent_id"] = contaminated["rows"][0]["parent_id"]
    after = explanation.explain_grouped_regression(dict(options, regression=contaminated))
    assert after["holdout_comparisons"]["element"]["status"] == "blocked"
    assert "spans element categories" in after["holdout_comparisons"]["element"]["reason"]
    assert after["local"][0]["holdout_stability"]["element"]["status"] == "blocked"


def test_correlated_proxy_attribution_does_not_identify_a_causal_feature():
    pytest.importorskip("shap", exc_type=ImportError)
    batch = regression()
    # Both columns observe latent z. The known generator reads z for the
    # label, so changing only the measured proxies leaves the label fixed.
    for row in batch["rows"]:
        z = row["values"][0]
        row["label"] = 4 * z + 3
    options = request(
        batch, local_attribution="tree_shap", tree_shap_background="training_interventional",
        local_sample_ids=["test-00-CO"], negative_control_repeats=5, ablate=False,
    )
    ordinary = explanation.explain_grouped_regression(options)
    changed = copy.deepcopy(batch)
    selected = next(row for row in changed["rows"] if row["sample_id"] == "test-00-CO")
    selected["values"][:2] = [1.4, -2.8]
    moved = explanation.explain_grouped_regression(dict(options, regression=changed))
    assert moved["local"][0]["prediction"] != ordinary["local"][0]["prediction"]
    assert ordinary["scope_evidence"]["claim_ceiling"] == "fitted_model_behavior"
    assert ordinary["scope_evidence"]["scientific_qualification"] == "not_assessed"
    assert ordinary["negative_control"]["signal_check"] == "original_labels_lower_error"
    assert effect(ordinary, "permutation", "signal", "collinear")["delta_group_mae"] > 0
    (local,) = ordinary["local"]
    (joint,) = local["joint_contributions"]
    assert joint["features"] == ["signal", "collinear"]
    assert joint["contribution_sum"] == pytest.approx(
        sum(local["contributions"][name] for name in joint["features"])
    )


def test_public_sklearn_diabetes_software_replay():
    pytest.importorskip("shap", exc_type=ImportError)
    from sklearn.datasets import load_diabetes

    data = load_diabetes(scaled=False)
    batch = dict(
        operation="grouped_regression_v1", folds=3, seed=3, trees=6,
        features=[
            dict(name=name, unit=unit, source="scikit-learn load_diabetes(scaled=False)")
            for name, unit in (("age", "years"), ("bmi", "kg/m^2"))
        ],
        target=dict(name="progression", unit="dataset scale", source="diabetes benchmark"),
        rows=[
            dict(sample_id=f"r{i}", material_id=f"r{i}", parent_id=f"r{i}",
                 values=[float(row[0]), float(row[2])], label=float(data.target[i]))
            for i, row in enumerate(data.data[:180])
        ],
    )
    report = explanation.explain_grouped_regression(dict(
        regression=batch, scope="out_of_fold", source_kind="replay",
        permutation_repeats=0, ablate=False, bootstrap_repeats=0,
        local_sample_ids=["r10"], local_attribution="tree_shap",
        tree_shap_background="training_interventional",
    ))
    (local,) = report["local"]
    assert local["unit"] == "dataset scale"
    assert report["fold_reports"][local["fold"]]["training_rows"] == 120
    assert local["background"]["rows"] == 100
    full = explanation.explain_grouped_regression(dict(
        regression=batch, scope="out_of_fold", source_kind="replay",
        permutation_repeats=0, ablate=False, bootstrap_repeats=0, compact=False,
        local_sample_ids=["r10"], local_attribution="tree_shap",
        tree_shap_background="training_interventional",
        expected_analysis_sha256=report["analysis_sha256"],
    ))
    fold = full["fold_reports"][local["fold"]]
    chosen = sorted(fold["training_ids"], key=lambda sample: digest([3, sample]))[:100]
    assert local["background"]["sample_ids_sha256"] == digest(chosen)
    assert set(chosen).isdisjoint(fold["evaluation_ids"])
    assert local["exact_comparison_max_difference"] >= 0
    assert abs(local["additivity_residual"]) <= local["additivity_tolerance"]
    assert report["scope_evidence"]["scientific_qualification"] == "not_assessed"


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
    original_fit = explanation.fit_tree_regressor
    calls = []

    def observe(*args, **kwargs):
        calls.append(True)
        return original_fit(*args, **kwargs)

    monkeypatch.setattr(explanation, "fit_tree_regressor", observe)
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
                label_evidence=dict(
                    kind="electronic_structure",
                    method="synthetic test labels",
                    unit="eV",
                    artifact_sha256=digest(["synthetic labels", row["id"]]),
                    observation_id=row["id"],
                ),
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
    assert report["label_provenance"] == previous["label_provenance"]
    assert not report["label_provenance"]["source_verified"]
    assert report["portable_replay"]["artifact_sha256"] == previous["artifact_sha256"]
    assert report["portable_replay"]["input"] == "supplied_receipt"
    assert report["scope_evidence"]["reference_prediction_rows_checked"] == 2
    assert report["local"][0]["prediction"] == previous["export_check"][1]["prediction"]
    previous["artifact"]["trees"][0][0][4] += 0.01
    previous["artifact_sha256"] = digest(previous["artifact"])
    with pytest.raises(ValueError, match="portable_forest_refit_drift"):
        explanation.explain_grouped_regression(options)


def test_comparison_strata_keep_external_labels_out_of_all_contrasts():
    batch = regression()
    options = dict(
        regression=batch,
        scope="out_of_fold",
        comparison_holdouts=["element", "material_id", "parent_id"],
        bootstrap_repeats=0,
        ablate=False,
        permutation_repeats=3,
        negative_control_repeats=3,
        compact=False,
        include_comparison_effects=True,
    )
    result = explanation.explain_grouped_regression(options)
    original = effect(result, "permutation", "signal", "collinear")
    assert original["cross_fold_consistency"]["status"] == "positive"
    assert len(original["by_fold"]) == 2
    assert result["negative_control"]["signal_check"] == "original_labels_lower_error"
    assert result["negative_control"]["groups"] == 16
    for category, count in [("element", 2), ("material_id", 16), ("parent_id", 16)]:
        result_section = result["holdout_comparisons"][category]
        assert len(result_section["fold_reports"]) == count
        for fold in result_section["fold_reports"]:
            assert not set(fold["training_ids"]) & set(fold["evaluation_ids"])
            assert all(
                sample.startswith("train-")
                for sample in fold["training_ids"] + fold["evaluation_ids"]
            )
        if category != "element":
            assert (
                effect(result_section, "permutation", "signal")["status"] == "insufficient_groups"
            )
    before_training = result["holdout_comparisons"]
    for row in batch["rows"]:
        if row["split"] != "train":
            row["label"] = row["values"][2] * 999
    modified = explanation.explain_grouped_regression(options)
    assert modified["holdout_comparisons"] == before_training
    assert modified["analysis_request_sha256"] != result["analysis_request_sha256"]


def test_comparison_reports_category_crossing_without_losing_primary():
    batch = regression(explicit=False)
    for row in batch["rows"]:
        if row["material_id"] == "train-01":
            row["material_id"] = "train-00"
    report = explanation.explain_grouped_regression(
        dict(
            regression=batch,
            scope="out_of_fold",
            comparison_holdouts=["element", "material_id", "parent_id"],
            permutation_repeats=0,
            bootstrap_repeats=0,
            ablate=False,
        )
    )
    assert report["metrics"]["model"]["groups"] == 15
    assert "spans element" in report["holdout_comparisons"]["element"]["reason"]
    assert "spans parent_id" in report["holdout_comparisons"]["parent_id"]["reason"]
    assert report["holdout_comparisons"]["material_id"]["status"] == "descriptive"


def test_conditioning_uses_training_ranges_and_preserves_matched_roles():
    train = np.array([[0.0], [1.0], [2.0], [3.0]])
    held = np.array([[0.2], [2.4], [2.8], [0.3], [4.0], [0.4]])
    strata, cuts = conditioning_strata(train, held, [0], 2)
    assert strata == [(0,), (1,), (1,), (0,), None, (0,)]
    assert cuts == [dict(minimum=0.0, maximum=3.0, cut_points=[1.5])]
    rare, cuts = conditioning_strata(
        np.array([[0.0], [0.0], [0.0], [1.0]]), np.array([[0.0], [1.0]]), [0], 2
    )
    assert rare == [(0,), (1,)] and cuts[0]["cut_points"] == [0.5]
    rows = [
        SimpleNamespace(sample_id=str(i), species=role, element="Fe")
        for i, role in enumerate(["C", "H", "H", "C", "H", "C"])
    ]
    exchange = block_exchange(rows, [0, 0, 1, 1, 2, 2], {}, True, strata=strata)
    assert exchange.coverage["excluded_groups"] == {"outside_conditioning_support": 1}
    (order,) = exchange.orders(1, 7)
    assert order.tolist() == [3, 2, 1, 0, 4, 5]


def test_conditional_permutation_has_explicit_coverage_and_distinct_effect():
    batch = regression()
    for row in batch["rows"]:
        row["values"][2] = -1 if row["element"] == "Fe" else 1
    for row in batch["rows"]:
        if row["material_id"] == "test-00":
            row["values"][2] = 10
    report = explanation.explain_grouped_regression(
        request(
            batch,
            conditional_on=["noise"],
            conditioning_bins=2,
            detail_fold="test",
        )
    )
    (fold,) = report["fold_reports"]
    assert fold["conditioning_bins"]["noise"]["maximum"] == 1
    assert fold["conditional_exchange"]["excluded_groups"] == {"outside_conditioning_support": 1}
    conditional = effect(report, "conditional_permutation", "signal", "collinear")
    assert conditional["groups"] == 11 and conditional["rows"] == 22
    assert conditional["delta_group_mae"] > 0
    assert conditional["interval"]["status"] == "conditional_group_bootstrap"
    assert not any(
        row["kind"] == "conditional_permutation" and "noise" in row["features"]
        for row in report["effects"]
    )


def test_conditional_donors_exclude_whole_group_when_only_target_descriptor_extrapolates():
    batch = regression()
    for row in batch["rows"]:
        row["values"][2] = -1.0 if row["element"] == "Fe" else 1.0
    # One member can match every training-defined condition bin but is an out-of-range donor.
    row = next(row for row in batch["rows"] if row["sample_id"] == "test-00-CO")
    row["values"][0] = 9.0
    report = explanation.explain_grouped_regression(
        request(
            batch,
            conditional_on=["noise"],
            detail_fold="test",
            evaluation_weights={"test-00-CO": 9.0},
        )
    )
    assert report["fold_reports"][0]["conditional_exchange"]["eligible_groups"] == 12
    regular = effect(report, "permutation", "signal", "collinear")
    conditional = effect(report, "conditional_permutation", "signal", "collinear")
    assert regular["rows"] == 24
    assert conditional["rows"] == 22 and conditional["groups"] == 11
    assert conditional["cross_fold_consistency"]["interval_directions"]["positive"] == 1
    (fold,) = conditional["by_fold"]
    assert fold["donor_support"]["outside_training_support_groups"] == 1
    assert fold["donor_support"]["realized_orders"] == 10


def test_out_of_fold_rejects_label_copy_limited_to_the_held_metal():
    batch = regression(explicit=False)
    batch["leave_out_by"] = "element"
    for row in batch["rows"]:
        if row["element"] == "Fe":
            row["values"][2] = row["label"]
    with pytest.raises(
        ValueError, match=r"label_copy_in_held_features|label_copy_in_training_features"
    ):
        explanation.explain_grouped_regression(
            dict(
                request(batch),
                scope="out_of_fold",
                comparison_holdouts=["parent_id"],
            )
        )


def test_metal_and_parent_holdouts_preserve_unsupported_conditional_and_control_folds():
    batch = regression(explicit=False)
    for row in batch["rows"]:
        role_value = 2.0 if row["species"] == "CO" else 7.0
        marker = float(row["element"] == "Ni")
        row.update(values=[marker, marker, marker, 1.0], label=role_value)
    report = explanation.explain_grouped_regression(
        dict(
            request(
                batch,
                conditional_on=["noise"],
                negative_control_repeats=5,
                local_sample_ids=["train-00-CO"],
                joint_features=[["signal", "collinear"]],
            ),
            scope="out_of_fold",
            comparison_holdouts=["element", "parent_id"],
            compact=False,
            include_comparison_effects=True,
        )
    )
    by_metal = report["holdout_comparisons"]["element"]
    by_parent = report["holdout_comparisons"]["parent_id"]
    assert {fold["held_out_category"] for fold in by_metal["fold_reports"]} == {"Fe", "Ni"}
    for fold in by_metal["fold_reports"]:
        assert fold["conditional_exchange"]["eligible_groups"] == 0
        assert fold["conditional_exchange"]["excluded_groups"] == {
            "outside_conditioning_support": 8
        }
        assert fold["negative_control"]["status"] == "no_variation_in_shuffled_labels"
    assert effect(by_metal, "conditional_permutation", "signal", "collinear")["covered_fits"] == 2
    assert effect(by_parent, "conditional_permutation", "signal")["status"] == "insufficient_groups"
    assert all(
        fold["evaluation_ids_sha256"] == digest(fold["evaluation_ids"])
        for fold in by_parent["fold_reports"]
    )
    (local,) = report["local"]
    assert local["prediction"] == pytest.approx(
        local["baseline"] + sum(local["contributions"].values())
    )
    assert local["holdout_stability"]["parent_id"]["status"] == "compared"


def test_negative_control_skips_when_training_blocks_cannot_exchange():
    batch = regression()
    for row in batch["rows"]:
        if row["material_id"] == "train-00":
            row["species"] = "O"
    report = explanation.explain_grouped_regression(request(batch, negative_control_repeats=5))
    assert report["negative_control"]["status"] == "insufficient_control_support"
    assert report["fold_reports"][0]["negative_control"]["realized_repeats"] == 0


def test_page_details_export_pin_and_corrupt_cache_recovery():
    cache = explanation.FeatureExplanationCache()
    opts = request(show_cache_status=True, effect_limit=2)
    first = explanation.explain_grouped_regression(opts, cache=cache)
    assert first["cache_status"] == "miss"
    assert len(first["effects"]) == first["effect_page"]["next_offset"] == 2
    full = explanation.explain_grouped_regression({**opts, "effect_limit": None}, cache=cache)
    second = explanation.explain_grouped_regression(
        {
            **opts,
            "effect_offset": 2,
            "detail_fold": "test",
            "expected_analysis_sha256": first["analysis_sha256"],
        },
        cache=cache,
    )
    assert second["cache_status"] == full["cache_status"] == "hit"
    assert second["analysis_sha256"] == full["analysis_sha256"] == first["analysis_sha256"]
    assert second["fold_reports"][0]["evaluation_ids"]
    assert {row["fold"] for row in second["effects"][0]["by_fold"]} == {"test"}
    assert [item["kind"] for item in second["effects"]] == [
        item["kind"] for item in full["effects"][2:4]
    ]
    final = explanation.explain_grouped_regression(
        {**opts, "effect_offset": full["effect_page"]["total"]}, cache=cache
    )
    assert final["effect_page"]["next_offset"] is None and final["effects"] == []
    with pytest.raises(ValueError, match="explanation_output_budget_exceeded"):
        explanation.explain_grouped_regression({**opts, "max_output_bytes": 1024}, cache=cache)
    with pytest.raises(ValueError, match="explanation_analysis_digest_mismatch"):
        explanation.explain_grouped_regression(
            {**opts, "expected_analysis_sha256": "b" * 64}, cache=cache
        )
    for format_ in ("json", "csv"):
        from hashlib import sha256

        result = explanation.explain_grouped_regression(
            {**opts, "export_format": format_}, cache=cache
        )
        export = result["export"]
        assert result["cache_status"] == "hit"
        assert sha256(export["content"].encode()).hexdigest() == export["sha256"]
        assert "delta_group_mae" in export["content"]
    (key,) = cache._reports
    _, checksum, payload_sha = cache._reports[key]
    cache._reports[key] = (b"truncated", checksum, payload_sha)
    recovered = explanation.explain_grouped_regression(opts, cache=cache)
    assert recovered == first
    assert (
        explanation.explain_grouped_regression({**opts, "cache_policy": "bypass"}, cache=cache)[
            "cache_status"
        ]
        == "bypassed"
    )


def test_external_receipt_and_portable_pins_reject_tampering():
    batch = regression()
    batch["export_model"] = True
    receipt = grouped_regression(batch)
    opts = request(
        batch,
        regression_receipt=receipt,
        replay_model=True,
        expected_regression_receipt_sha256=digest(receipt),
        expected_artifact_sha256=receipt["artifact_sha256"],
    )
    good = explanation.explain_grouped_regression(opts)
    assert good["portable_replay"]["independently_pinned"]
    receipt["artifact"]["seen"]["material_id"].append("tampered")
    receipt["artifact_sha256"] = digest(receipt["artifact"])
    with pytest.raises(ValueError, match="regression_receipt_digest_mismatch"):
        explanation.explain_grouped_regression(opts)
    with pytest.raises(ValueError, match="external_artifact_pin_mismatch"):
        explanation.explain_grouped_regression({**opts, "expected_regression_receipt_sha256": None})
    with pytest.raises(ValueError, match="portable_forest_refit_drift"):
        explanation.explain_grouped_regression(
            {**opts, "expected_regression_receipt_sha256": None, "expected_artifact_sha256": None}
        )


def test_concurrent_cache_shares_work_and_recovers_after_failure(monkeypatch):
    cache = explanation.FeatureExplanationCache()
    original_lookup = cache._lookup
    started, waiter_ready, finish = Event(), Event(), Event()
    computations = []

    def lookup(*args):
        outcome = original_lookup(*args)
        if outcome[0] is None and not outcome[2]:
            waiter_ready.set()
        return outcome

    def compute():
        computations.append(1)
        started.set()
        assert finish.wait(5)
        return {"nested": [1]}

    monkeypatch.setattr(cache, "_lookup", lookup)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(cache.resolve, "same", compute, "use")
        assert started.wait(5)
        second = pool.submit(cache.resolve, "same", compute, "use")
        assert waiter_ready.wait(5)
        finish.set()
        leader, leader_hash, leader_status = first.result(timeout=5)
        follower, follower_hash, follower_status = second.result(timeout=5)
    assert len(computations) == 1
    assert (leader_status, follower_status) == ("miss", "coalesced")
    assert leader == follower and leader_hash == follower_hash
    follower["nested"].clear()
    assert cache.resolve("same", compute, "use")[0] == leader

    def fail():
        raise ValueError("injected failure")

    with pytest.raises(ValueError, match="injected failure"):
        cache.resolve("failure", fail, "use")
    assert cache.resolve("failure", compute, "use")[2] == "miss"
    assert cache.resolve("same", compute, "refresh")[2] == "refreshed"


def test_fold_diagnostics_and_local_stability_for_duplicate_features():
    batch = regression(explicit=False)
    for row in batch["rows"]:
        row["values"][1] = row["values"][0]
    result = explanation.explain_grouped_regression(
        dict(
            regression=batch,
            scope="out_of_fold",
            comparison_holdouts=["element", "material_id"],
            local_sample_ids=["train-00-CO"],
            permutation_repeats=3,
            bootstrap_repeats=60,
            detail_fold=0,
            ablate=True,
        )
    )
    diagnostic = result["fold_reports"][0]["feature_diagnostics"]
    assert diagnostic["constant"] == ["constant"]
    assert diagnostic["duplicate_sets"] == [["signal", "collinear"]]
    joint = effect(result, "permutation", "signal", "collinear")
    assert joint["cross_fold_consistency"]["descriptive_fold_sd"] >= 0
    assert joint["by_fold"][0]["interval_status"] == "descriptive_resampling_range"
    assert effect(result, "ablation", "signal", "collinear")["delta_group_mae"] > 0
    (details,) = result["local"]
    assert {entry["status"] for entry in details["holdout_stability"].values()} == {"compared"}
    assert all(
        entry["max_contribution_delta"] >= 0 for entry in details["holdout_stability"].values()
    )


def test_portable_analytic_stump_and_stable_json_page():
    nodes = [[1, 2, 1, 0.5, 2.0], [-1, -1, -2, -2.0, 0.0], [-1, -1, -2, -2.0, 4.0]]
    assert portable_contributions([nodes], [99.0, 1.0], 4.0)["contributions"] == [0.0, 2.0]
    with pytest.raises(ValueError, match="local_contribution_additivity_failed"):
        portable_contributions([nodes], [99.0, 1.0], 4.1)
    cache = explanation.FeatureExplanationCache()
    opts = request(export_format="json", effect_limit=1, show_cache_status=True)
    cold = explanation.explain_grouped_regression(opts, cache=cache)
    warm = explanation.explain_grouped_regression(
        dict(opts, expected_analysis_sha256=cold["analysis_sha256"]), cache=cache
    )
    assert cold["export"] == warm["export"]
    assert cold["request_sha256"] != warm["request_sha256"]
    assert warm["cache_status"] == "hit"


def test_default_page_bounds_many_effects_and_detail_can_resume():
    batch = regression()
    for index in range(39):
        batch["features"].append(dict(name=f"extra-{index}", source="synthetic", unit="1"))
    for row in batch["rows"]:
        row["values"].extend([float(i) for i in range(39)])
    opts = request(batch)
    opts.update(permutation_repeats=1, bootstrap_repeats=0, ablate=False)
    first = explanation.explain_grouped_regression(opts)
    assert first["effect_page"]["next_offset"] == 32
    next_page = explanation.explain_grouped_regression(
        dict(opts, effect_offset=32, expected_analysis_sha256=first["analysis_sha256"])
    )
    assert len(first["effects"]) + len(next_page["effects"]) == first["effect_page"]["total"]
    assert next_page["effect_page"]["next_offset"] is None


def test_singleton_species_and_sparse_metal_strata_use_only_compatible_donors():
    rows = [
        SimpleNamespace(sample_id=str(i), species=species, element=metal)
        for i, (species, metal) in enumerate(
            [("H", "Fe"), ("O", "Fe"), ("H", "Fe"), ("O", "Ni"), ("N", "unknown")]
        )
    ]
    exchange = block_exchange(rows, list(range(5)), {}, True, strata=[(0,), (0,), (0,), (1,), (0,)])
    assert exchange.coverage["eligible_groups"] == 2
    assert exchange.coverage["groups_in_two_block_buckets"] == 2
    assert exchange.coverage["excluded_groups"] == {
        "no_compatible_donor": 2,
        "missing_or_mixed_element": 1,
    }
    ((order, multiplicity),) = exchange.weighted_orders(100, 9)
    assert multiplicity == 100
    assert order.tolist() == [2, 1, 0, 3, 4]


def test_held_only_label_copy_is_rejected_before_scoring():
    batch = regression()
    for row in batch["rows"]:
        if row["split"] == "test":
            row["values"][2] = row["label"]
    with pytest.raises(ValueError, match="label_copy_in_held_features"):
        explanation.explain_grouped_regression(request(batch))
    report = explanation.explain_grouped_regression(dict(regression=batch, scope="out_of_fold"))
    assert report["evaluation_scope"] == "out_of_fold"


def test_expensive_split_is_refused_before_expanding_fold_indices(monkeypatch):
    from chem_compute_ml import feature_explanation_model as model

    def unexpected(*args):
        pytest.fail("split generator must not run beyond index budget")

    monkeypatch.setattr(model, "_cv_splits", unexpected)
    rows = [SimpleNamespace(split=None, parent_id=str(i)) for i in range(1001)]
    batch = SimpleNamespace(rows=rows, leave_out_by="parent_id", coverage=None)
    with pytest.raises(ValueError, match="explanation_split_budget_exceeded"):
        model.evaluations(batch, np.arange(1001), "out_of_fold")


@pytest.mark.parametrize("format_", ["json", "csv"])
def test_page_pin_and_export_reject_wrong_page_or_modified_file(format_):
    opts = request(effect_limit=1, show_cache_status=True)
    first = explanation.explain_grouped_regression(opts)
    page_pin = first["page_sha256"]
    exported = explanation.explain_grouped_regression(
        dict(opts, export_format=format_, expected_page_sha256=page_pin)
    )
    verified = read_explanation_export(
        exported, expected_sha256=exported["export"]["sha256"], expected_page_sha256=page_pin
    )
    assert verified
    assert exported["cache_status"] == "hit"
    assert exported["page_sha256"] == page_pin
    with pytest.raises(ValueError, match="explanation_page_digest_mismatch"):
        explanation.explain_grouped_regression(
            dict(opts, effect_offset=1, expected_page_sha256=page_pin)
        )
    damaged = copy.deepcopy(exported)
    damaged["export"]["content"] += " "
    with pytest.raises(ValueError, match="explanation_export_digest_mismatch"):
        read_explanation_export(
            damaged, expected_sha256=exported["export"]["sha256"], expected_page_sha256=page_pin
        )


def test_cache_discard_coalesces_inflight_and_does_not_retain(monkeypatch):
    cache = explanation.FeatureExplanationCache()
    started, resume, discard_seen = Event(), Event(), Event()
    lookup = cache._lookup

    def observed(key, policy):
        item = lookup(key, policy)
        if policy == "discard":
            discard_seen.set()
        return item

    def compute():
        started.set()
        assert resume.wait(5)
        return {"value": 1}

    monkeypatch.setattr(cache, "_lookup", observed)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(cache.resolve, "key", compute, "use")
        assert started.wait(5)
        second = pool.submit(cache.resolve, "key", compute, "discard")
        assert discard_seen.wait(5)
        resume.set()
        assert first.result(timeout=5)[2] == "discarded"
        assert second.result(timeout=5)[2] == "coalesced"
    assert not cache._pending and not cache._discard_pending and not cache._reports
    assert cache.resolve("key", compute, "use")[2] == "miss"
    assert cache.resolve("key", compute, "discard")[2] == "discarded"
    assert not cache._reports


def test_cache_admits_wide_analysis_and_evicts_by_total_payload_bytes(monkeypatch):
    cache = explanation.FeatureExplanationCache()
    monkeypatch.setattr(cache, "_MAX_BYTES", 1024)
    medium = {"value": "q" * 300}
    large = {"value": "q" * 600}
    for key in ("first", "second"):
        assert cache.resolve(key, lambda: medium, "use")[2] == "miss"
    assert cache.resolve("first", lambda: medium, "use")[2] == "hit"
    assert cache.resolve("large", lambda: large, "use")[2] == "miss"
    assert list(cache._reports) == ["first", "large"]
    assert cache.resolve("large", lambda: large, "use") == (large, digest(large), "hit")
    assert cache.resolve("oversize", lambda: {"value": "q" * 1024}, "use")[2] == "result_too_large"
    assert list(cache._reports) == ["first", "large"]


def test_no_signal_feature_and_small_stratum_are_explicit():
    batch = regression()
    for row in batch["rows"]:
        row["values"] = [1.0, 0.0, 1.0, 0.0]
    report = explanation.explain_grouped_regression(request(batch, negative_control_repeats=3))
    assert effect(report, "permutation", "signal")["status"] == "no_perturbation_variation"
    assert set(report["fold_reports"][0]["feature_diagnostics"]["constant"]) == {
        "signal",
        "collinear",
        "noise",
        "constant",
    }
    assert report["negative_control"]["covered_fits"] == 1


def test_candidate_degeneracy_group_width_is_anchored_to_first_rank():
    from chem_compute_ml.feature_explanation_candidates import _near_degenerate_groups

    scores = {"a": -2.0, "b": -1.75, "c": -1.5, "d": -1.4}
    groups = _near_degenerate_groups(list(scores), scores, 0.3)
    assert groups == [
        dict(first_rank=1, last_rank=2, sample_ids=["a", "b"], span=0.25),
        dict(first_rank=3, last_rank=4, sample_ids=["c", "d"], span=pytest.approx(0.1)),
    ]


def test_joint_ablation_matched_fold_and_isolated_fit_failure(monkeypatch):
    batch = regression()
    opts = request(
        batch,
        single_features=[],
        joint_features=[["signal", "collinear"]],
        detail_fold="test",
        permutation_donors="within_element",
    )
    result = explanation.explain_grouped_regression(opts)
    joint = effect(result, "ablation_minus_permutation", "signal", "collinear")
    ablation = effect(result, "ablation", "signal", "collinear")
    permutation = effect(result, "permutation", "signal", "collinear")
    assert joint["groups"] == permutation["groups"] == ablation["groups"]
    assert joint["delta_group_mae"] == pytest.approx(
        ablation["delta_group_mae"] - permutation["delta_group_mae"]
    )
    original = explanation.fit_tree_regressor

    def failing(*args, **kwargs):
        if list(args[3]) == [2, 3]:
            raise ValueError("injected_reduced_fit")
        return original(*args, **kwargs)

    monkeypatch.setattr(explanation, "fit_tree_regressor", failing)
    refit = explanation.explain_grouped_regression(dict(opts, cache_policy="bypass"))
    matched = effect(refit, "ablation_minus_permutation", "signal", "collinear")
    assert matched["failed_fits"] == 1
    assert matched["by_fold"][0]["failure"] == "injected_reduced_fit"
    assert effect(refit, "permutation", "signal", "collinear")["groups"] == permutation["groups"]


def test_evaluation_weights_keep_groups_equal_and_do_not_change_prediction():
    from chem_compute_ml.feature_explanation_statistics import group_means

    values = np.array([0.0, 10.0, 20.0])
    groups = np.array([0, 0, 1])
    weights = np.array([1.0, 3.0, 100.0])
    assert group_means(values, groups, weights).tolist() == [7.5, 20.0]
    assert (
        paired_effect(values, groups, 0, 0.95, 3, "independent_test", weights=weights)[
            "delta_group_mae"
        ]
        == 13.75
    )

    sample = "test-00-CO"
    opts = request(local_sample_ids=[sample], replay_model=True, negative_control_repeats=3)
    baseline = explanation.explain_grouped_regression(opts)
    changed = explanation.explain_grouped_regression(dict(opts, evaluation_weights={sample: 9.0}))
    assert changed["local"] == baseline["local"]
    assert changed["metrics"]["model"]["row_mae"] == baseline["metrics"]["model"]["row_mae"]
    assert changed["metrics"]["model"]["group_mae"] != baseline["metrics"]["model"]["group_mae"]
    assert changed["analysis_sha256"] != baseline["analysis_sha256"]
    with pytest.raises(ValueError, match="evaluation_weights_out_of_scope"):
        explanation.explain_grouped_regression(dict(opts, evaluation_weights={"train-00-CO": 9.0}))


def test_csv_empty_pages_and_truncation_are_bound():
    from hashlib import sha256

    opts = request(export_format="csv", effect_limit=2)
    report = explanation.explain_grouped_regression(opts)
    empty = explanation.explain_grouped_regression(dict(opts, effect_offset=100))
    other = explanation.explain_grouped_regression(dict(opts, effect_offset=101))
    assert empty["export"]["sha256"] != other["export"]["sha256"]
    assert (
        read_explanation_export(
            empty,
            expected_sha256=empty["export"]["sha256"],
            expected_page_sha256=empty["page_sha256"],
        )
        == []
    )
    report["export"]["content"] = (
        "\r\n".join(report["export"]["content"].splitlines()[:-1]) + "\r\n"
    )
    report["export"]["sha256"] = sha256(report["export"]["content"].encode()).hexdigest()
    with pytest.raises(ValueError, match="explanation_export_row_count_mismatch"):
        read_explanation_export(
            report,
            expected_sha256=report["export"]["sha256"],
            expected_page_sha256=report["page_sha256"],
        )
