"""Extend the actual 945907b1 synthetic fixture into independent candidate families."""

import csv
import hashlib
import io
import json
from copy import deepcopy
from pathlib import Path

import pytest


def matrix(start, count, offset=0):
    m = json.loads((Path(__file__).parent / "fixtures/dos_matrix_945907b1.json").read_text())
    src = m["provenance"][0]
    m.update(provenance=[], samples=[], values=[], missing_reasons=[])
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    export = m["ml_export"]
    writer.writerow(export["excluded_columns"] + export["feature_columns"])
    for i in range(start, start + count):
        k = f"s{i}"
        sha = hashlib.sha256(k.encode()).hexdigest()
        m["samples"].append(k)
        m["values"].append([float(i + 1 - offset), 0.0, 1.0, 0.5])
        m["missing_reasons"].append([None] * 4)
        m["provenance"].append(
            dict(deepcopy(src), id=k, source_sha256=sha, task_id="job" + k, path=k + ".xml")
        )
        writer.writerow([k, "job" + k, sha, *m["values"][-1]])
    export.update(
        csv=output.getvalue(), sha256=hashlib.sha256(output.getvalue().encode()).hexdigest()
    )
    return m


def training():
    m = matrix(0, 9)
    labels = []
    for i, src in enumerate(m["provenance"]):
        k = src["id"]
        labels.append(
            dict(
                sample_id=k,
                source_sha256=src["source_sha256"],
                task_id=src["task_id"],
                material_id=k,
                parent_id=k,
                rotation_group=k,
                element=["Fe", "Fe", "Ni", "Ni", "Ag", "Ag", "Ag", "Cu", "Cu"][i],
                species="O",
                split="train" if i < 4 else "calibration" if i < 7 else "test",
                label=float(i),
                settings_hash="pbe-450",
                reference="clean+O",
            )
        )
    return dict(
        operation="matrix_regression_v1",
        feature_matrix=m,
        labels=labels,
        target=dict(name="delta_E", unit="eV", source="dft"),
        coverage=0.75,
        leave_out_by="element",
        export_model=True,
        seed=7,
        trees=8,
    )


@pytest.fixture
def call(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests")
    )
    from _mcp_router_helpers import load_chem_mcp_server

    def invoke(req):
        response = load_chem_mcp_server().chem_compute_call_tool(
            dict(
                server="ml-train",
                tool="ml_train_evaluate_predictions",
                arguments=dict(project_root=str(tmp_path), request=req),
                execution_mode="assist",
            )
        )
        assert response.get("result"), response.get("error")
        return response["result"]

    return invoke


def test_partitioned_train(call):
    req = training()
    ref = call(req)["receipt"]
    req["feature_matrix"] = matrix(0, 4)
    req["additional_batches"] = [dict(feature_matrix=matrix(4, 5), labels=req["labels"][4:])]
    req["labels"] = req["labels"][:4]
    replay = call(req)["receipt"]
    assert replay["artifact_sha256"] == ref["artifact_sha256"]
    assert replay["test_metrics"] == ref["test_metrics"]
    req["additional_batches"][0]["labels"][0]["parent_id"] = "s0"
    assert call(req)["status"] == "BLOCK"


def test_grid_replay(call):
    receipt = call(training())["receipt"]
    m = matrix(10, 2, 10)
    rows = [
        dict(
            id=s["id"],
            source_sha256=s["source_sha256"],
            site="metal",
            orbital="s",
            spin="combined",
            states=m["values"][i][0],
            center_ev=0.0,
            width_ev=1.0,
            near_fermi_states=0.5,
            grid_check=dict(
                points=5,
                coarse_points=3,
                metrics=["states", "center_ev", "width_ev"],
                delta=[-2.0, 0.0, 0.0],
            ),
        )
        for i, s in enumerate(m["provenance"])
    ]
    req = dict(
        operation="predict_grouped_v1",
        artifact=receipt["artifact"],
        expected_sha256=receipt["artifact_sha256"],
        feature_matrix=m,
        grid_rows=rows,
    )
    result = call(req)["receipt"]
    assert result["grid_sensitivity"][0]["delta_prediction"] != 0
    assert result["input_links"][0]["source_sha256"] == rows[0]["source_sha256"]
    plan = screening_request(call)["screen"]
    plan["rows"] = plan["rows"][:2]
    req["screen"] = plan
    sensitivity = call(req)["receipt"]["grid_sensitivity"]
    assert all("selection_changed" in r for r in sensitivity)
    rows[0]["source_sha256"] = "0" * 64
    assert call(req)["status"] == "BLOCK"


def test_replay_source_drift(call):
    receipt = call(training())["receipt"]
    request = dict(
        operation="predict_grouped_v1",
        artifact=receipt["artifact"],
        expected_sha256=receipt["artifact_sha256"],
        feature_matrix=matrix(0, 9),
    )
    assert call(request)["status"] == "ok"
    request["feature_matrix"] = matrix(0, 9, offset=1)
    assert "replay_input_drift" in call(request)["message"]


def test_calibrated_artifact(call):
    receipt = call(training())["receipt"]
    s = receipt["test_strata"][0]
    assert (s["element"], s["independent_groups"], s["baseline"]["mae"]) == ("Cu", 2, 6)
    assert receipt["artifact"]["calibration"]["radius"] == receipt["calibration"]["radius"]
    assert receipt["artifact"]["label_context"]["reference"] == "clean+O"
    assert len(receipt["oof_strata"]) == 2
    replay = call(
        dict(
            operation="predict_grouped_v1",
            artifact=receipt["artifact"],
            expected_sha256=receipt["artifact_sha256"],
            feature_matrix=matrix(10, 2),
        )
    )["receipt"]
    assert replay["predictions"][0]["upper"] == pytest.approx(
        replay["predictions"][0]["prediction"] + receipt["calibration"]["radius"]
    )
    assert receipt["calibration"]["test_groups"] == 2
    assert "group_coverage" in receipt["calibration"]


def test_acquisition_filters_linked_category_conflicts_before_selection(call):
    fit = call(training())["receipt"]
    pool = matrix(10, 5, offset=10)
    rows = [
        dict(sample_id=k, parent_id=k, rotation_group=k, material_id=k, cost=1,
             element="Fe", species="O") for k in pool["samples"]
    ]
    rows[0]["rotation_group"] = rows[1]["rotation_group"] = "shared"
    rows[1]["parent_id"] = rows[2]["parent_id"] = "linked"
    query = dict(operation="predict_grouped_v1", artifact=fit["artifact"],
                 expected_sha256=fit["artifact_sha256"], feature_matrix=pool,
                 acquisition=dict(rows=rows, count=5, budget=5, cost_unit="job",
                                  diversity_weight=0, outside="explore"))
    for label in ("Ni", "NaN", "Xx", "Cu", "Fe"):
        rows[1]["element"] = label
        for order in (rows, rows[::-1]):
            query["acquisition"]["rows"] = order
            plan = call(query)["receipt"]["acquisition"]
            chosen = {row["sample_id"] for row in plan["selected"]}
            if label == "Fe":
                assert plan["cost"] == 3 and not plan["excluded"]
                assert {"s13", "s14"} < chosen
            else:
                assert chosen == set(plan["random_baseline"]["selected"]) == {"s13", "s14"}
                assert plan["cost"] == 2 and sum(plan["excluded"].values()) == 3
                if label == "Ni":
                    assert plan["excluded"] == {"conflicting_group_category": 3}


def test_acquisition_feedback(call):
    req = training()
    original = call(req)["receipt"]
    pool = matrix(10, 5, offset=10)
    rows = [
        dict(
            sample_id=key,
            parent_id=key,
            rotation_group=key,
            material_id=key,
            cost=1,
            element="Fe",
            species="O",
        )
        for key in pool["samples"]
    ]
    rows[1]["parent_id"] = rows[0]["parent_id"]
    rows[2]["element"] = "Ag"
    rows[-1]["cost"] = 3
    query = dict(
        operation="predict_grouped_v1",
        artifact=original["artifact"],
        expected_sha256=original["artifact_sha256"],
        feature_matrix=pool,
        acquisition=dict(
            rows=rows, count=4, budget=2, cost_unit="job", diversity_weight=0.5, outside="explore"
        ),
    )
    plan = call(query)["receipt"]["acquisition"]
    assert len(plan["selected"]) == plan["cost"] == 2
    assert len({row["parent_id"] for row in plan["selected"]}) == 2
    assert plan["excluded"] == {"holdout_category_or_missing": 1}
    assert call(dict(query, compact=True))["receipt"]["acquisition"] == plan
    selected = plan["selected"][0]
    label = {
        k: selected[k]
        for k in (
            "sample_id",
            "source_sha256",
            "task_id",
            "material_id",
            "parent_id",
            "rotation_group",
            "element",
            "species",
        )
    }
    label.update(label=-1.5, split="train", reference="clean+O", settings_hash="pbe-450")
    req["additional_batches"] = [dict(feature_matrix=pool, labels=[label])]
    req["feedback"] = dict(plan=plan, expected_plan_sha256=plan["plan_sha256"])
    response = call(req)
    assert response.get("receipt"), response.get("message")
    updated = response["receipt"]
    assert updated["artifact_sha256"] != original["artifact_sha256"]
    assert updated["matrix"]["feedback"]["appended"] == [selected["sample_id"]]
    assert len(updated["matrix"]["feedback"]["pending"]) == 1
    assert call(req)["receipt"]["artifact_sha256"] == updated["artifact_sha256"]
    next_pool = matrix(20, 2, offset=20)
    next_rows = [
        dict(rows[0], sample_id=k, material_id=k, parent_id=k, rotation_group=k)
        for k in next_pool["samples"]
    ]
    next_query = dict(
        query,
        artifact=updated["artifact"],
        expected_sha256=updated["artifact_sha256"],
        feature_matrix=next_pool,
        acquisition=dict(query["acquisition"], rows=next_rows),
    )
    next_plan = call(next_query)["receipt"]["acquisition"]
    chosen = next_plan["selected"][0]
    incoming = dict(label, **{k: chosen[k] for k in label if k in chosen})
    second = dict(
        req,
        additional_batches=req["additional_batches"]
        + [dict(feature_matrix=next_pool, labels=[incoming])],
        feedback=dict(
            plan=next_plan, expected_plan_sha256=next_plan["plan_sha256"], previous=req["feedback"]
        ),
    )
    assert call(second)["receipt"]["matrix"]["feedback"]["appended"] == [chosen["sample_id"]]
    label["split"] = "test"
    assert "acquisition_feedback_source_or_split_mismatch" in call(req)["message"]
    label["split"] = "train"
    req["labels"][-1]["label"] += 1
    assert "acquisition_parent_request_mismatch" in call(req)["message"]


def test_acquisition_constraints_are_reported_before_pareto_selection(call):
    request = training()
    artifact = call(request)["receipt"]
    pool = matrix(10, 5, offset=10)
    rows = [
        dict(
            sample_id=key,
            parent_id=key,
            rotation_group=key,
            material_id=key,
            cost=1 if index != 3 else 2,
            element="Fe" if index < 4 else "Ni",
            species="O",
        )
        for index, key in enumerate(pool["samples"])
    ]
    query = dict(
        operation="predict_grouped_v1",
        artifact=artifact["artifact"],
        expected_sha256=artifact["artifact_sha256"],
        feature_matrix=pool,
        acquisition=dict(
            rows=rows,
            count=2,
            budget=3,
            cost_unit="job",
            diversity_weight=0.2,
            outside="explore",
            selection_mode="pareto",
            objectives={"prediction": "minimize", "cost": "minimize"},
            constraints=dict(
                max_cost=1,
                max_prediction=3.0,
                allowed_elements=["Fe"],
            ),
        ),
    )
    plan = call(query)["receipt"]["acquisition"]
    assert plan["cost"] <= 2
    assert plan["excluded"]["constraint_max_cost"] >= 1
    assert plan["excluded"]["constraint_element"] >= 1
    assert all(
        row["element"] == "Fe"
        and row["cost"] == 1
        and row["sample_id"] in {candidate["sample_id"] for candidate in rows}
        for row in plan["selected"]
    )


def test_acquisition_feedback_preserves_failed_and_running_without_new_labels(call):
    request = training()
    original = call(request)["receipt"]
    pool = matrix(10, 4, offset=10)
    rows = [
        dict(
            sample_id=key,
            parent_id=key,
            rotation_group=key,
            material_id=key,
            cost=1,
            element="Fe",
            species="O",
        )
        for key in pool["samples"]
    ]
    query = dict(
        operation="predict_grouped_v1",
        artifact=original["artifact"],
        expected_sha256=original["artifact_sha256"],
        feature_matrix=pool,
        acquisition=dict(
            rows=rows,
            count=3,
            budget=3,
            cost_unit="job",
            diversity_weight=0,
            outside="explore",
        ),
    )
    plan = call(query)["receipt"]["acquisition"]
    failed, running, pending = [row["sample_id"] for row in plan["selected"]]
    request["feedback"] = dict(
        plan=plan,
        expected_plan_sha256=plan["plan_sha256"],
        new_batches=0,
        outcomes=[
            dict(sample_id=failed, status="failed", reason="resource_limit"),
            dict(sample_id=running, status="running"),
        ],
    )
    updated = call(request)["receipt"]
    feedback = updated["matrix"]["feedback"]
    assert feedback["appended"] == []
    assert feedback["failed"] == {failed: "resource_limit"}
    assert feedback["running"] == [running]
    assert pending in feedback["pending"]
    assert feedback["statuses"] == {failed: "failed", running: "running"}
    assert updated["artifact_sha256"] == original["artifact_sha256"]


def test_temporal_feedback_and_dataset_version(call):
    request = training()
    request["prospective_holdout"] = True
    for row in request["labels"]:
        row["reference_available_at"] = {
            "train": "2026-01-01T10:00:00Z",
            "calibration": "2026-01-02T10:00:00Z",
            "test": "2026-01-05T10:00:00Z",
        }[row["split"]]
    fit = call(request)["receipt"]
    dataset = fit["dataset_version"]
    assert dataset["timing"] == "prospective_timing_declared"
    candidates = matrix(10, 4, offset=10)
    rows = [
        dict(
            sample_id=key,
            parent_id=key,
            rotation_group=key,
            material_id=key,
            element="Fe",
            species="O",
            cost=1,
        )
        for key in candidates["samples"]
    ]
    rows[0]["parent_id"] = "s8"
    rows[1]["rotation_group"] = rows[0]["rotation_group"]
    query = dict(
        operation="predict_grouped_v1",
        artifact=fit["artifact"],
        expected_sha256=fit["artifact_sha256"],
        expected_dataset_sha256=dataset["sha256"],
        feature_matrix=candidates,
        acquisition=dict(
            rows=rows,
            count=2,
            budget=2,
            cost_unit="job",
            diversity_weight=0.4,
            outside="explore",
            predicted_at="2026-01-03T00:00:00Z",
        ),
    )
    plan = call(query)["receipt"]["acquisition"]
    assert plan["excluded"]["linked_to_seen_or_holdout_family"] == 1
    assert {row["sample_id"] for row in plan["selected"]} == {"s12", "s13"}
    assert (
        "prediction_dataset_version_mismatch"
        in call(dict(query, expected_dataset_sha256="0" * 64))["message"]
    )
    choice, failed = plan["selected"]
    label = {
        k: choice[k]
        for k in (
            "sample_id",
            "source_sha256",
            "task_id",
            "material_id",
            "parent_id",
            "rotation_group",
            "element",
            "species",
        )
    }
    label.update(
        label=1.1,
        split="train",
        reference="clean+O",
        settings_hash="pbe-450",
        reference_available_at="2026-01-04T00:00:00Z",
    )
    request["additional_batches"] = [dict(feature_matrix=candidates, labels=[label])]
    request["feedback"] = dict(
        plan=plan,
        expected_plan_sha256=plan["plan_sha256"],
        expected_artifact_sha256=fit["artifact_sha256"],
        outcomes=[dict(sample_id=failed["sample_id"], status="failed", reason="scf")],
    )
    updated = call(request)["receipt"]
    assert updated["dataset_version"]["sha256"] != dataset["sha256"]
    assert updated["dataset_version"]["partitions"]["test"] == dataset["partitions"]["test"]
    assert updated["matrix"]["feedback"]["failed"] == {failed["sample_id"]: "scf"}
    request["feedback"]["expected_artifact_sha256"] = "0" * 64
    assert "acquisition_artifact_version_mismatch" in call(request)["message"]
    request["feedback"]["expected_artifact_sha256"] = fit["artifact_sha256"]
    label["reference_available_at"] = "2026-01-02T10:00:00Z"
    assert "acquisition_feedback_reference_predates_prediction" in call(request)["message"]
    label["reference_available_at"] = "2026-01-06T10:00:00Z"
    assert "prospective_holdout_requires_nonoverlapping_label_times" in call(request)["message"]


@pytest.mark.parametrize("family", ["xgboost", "lightgbm", "catboost"])
def test_optional_model_backends_fail_closed_when_uninstalled(call, family, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, family, None)
    result = call(dict(training(), model_family=family))
    assert result["status"] == "BLOCK"
    assert f"model_family_unavailable:{family}" in result["message"]


def test_optuna_tuning_is_inner_grouped_and_blind_to_outer_labels(call):
    pytest.importorskip("optuna", exc_type=ImportError)
    request = training()
    request["tuning"] = dict(
        n_trials=4,
        inner_folds=2,
        seed=19,
        search_space={"max_depth": [3, 6], "min_samples_leaf": [1, 2]},
    )
    tuned = call(request)["receipt"]
    assert len(tuned["tuning"]) >= 2
    for report in tuned["tuning"]:
        assert report["outer_labels_used"] is False
        assert report["inner_folds"] == 2
        assert report["trial_count"] <= 4
        assert report["best_params"]["max_depth"] in (3, 6)
        assert report["best_params"]["min_samples_leaf"] in (1, 2)
        assert report["objective"] == "mean inner-fold group-macro MAE"
    changed = deepcopy(request)
    for row in changed["labels"]:
        if row["split"] == "test":
            row["label"] += 10000
    changed_receipt = call(changed)["receipt"]
    assert [item["best_params"] for item in changed_receipt["tuning"]] == [
        item["best_params"] for item in tuned["tuning"]
    ]
    assert [item["best_value"] for item in changed_receipt["tuning"]] == [
        item["best_value"] for item in tuned["tuning"]
    ]
    assert changed_receipt["tuning_checkpoint_sha256"] == tuned["tuning_checkpoint_sha256"]
    resumed = deepcopy(changed)
    resumed["tuning"].update(
        resume=tuned["tuning_checkpoint"], expected_resume_sha256=tuned["tuning_checkpoint_sha256"],
    )
    resumed_receipt = call(resumed)["receipt"]
    assert resumed_receipt["tuning"] == tuned["tuning"]
    resumed["tuning"]["expected_resume_sha256"] = "0" * 64
    assert "tuning_checkpoint_mismatch" in call(resumed)["message"]
    resumed["tuning"]["expected_resume_sha256"] = tuned["tuning_checkpoint_sha256"]
    resumed["labels"][0]["label"] += 0.1
    assert "tuning_study_mismatch" in call(resumed)["message"]
    invalid = deepcopy(request)
    invalid["tuning"]["search_space"] = {"n_estimators": [2, 4]}
    assert "tuning_unknown_search_parameter" in call(invalid)["message"]
    symbolic = deepcopy(request)
    symbolic["model_family"] = "pysr"
    symbolic["symbolic"] = {"operators": ["+"], "iterations": 1, "max_complexity": 4}
    assert "tuning_requires_numeric_model_family" in call(symbolic)["message"]


def test_optuna_inner_selection_and_unequal_groups_match_independent_reference(call):
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import GroupKFold

    pytest.importorskip("optuna", exc_type=ImportError)
    rng = np.random.default_rng(535)
    group = np.repeat(np.arange(8), [1, 2, 4, 8, 1, 2, 4, 8])
    x = rng.normal(size=(len(group), 2))
    y = (1 + group % 2) * x[np.arange(len(x)), group % 2] + rng.normal(size=len(x))
    cols = ("x", "z")
    request = dict(
        operation="grouped_regression_v1",
        features=[dict(name=name, unit="1", source="fixture") for name in cols],
        target=dict(name="response", unit="eV", source="fixture"),
        rows=[
            dict(sample_id=f"r{i}", values=row.tolist(), label=float(label),
                 material_id=f"g{g}", parent_id=f"p{g}", rotation_group=f"p{g}")
            for i, (row, label, g) in enumerate(zip(x, y, group, strict=True))
        ],
        seed=3, trees=6, folds=2, select_k=1,
        tuning=dict(n_trials=1, inner_folds=2, search_space={"max_depth": [3]}),
    )
    receipt = call(request)["receipt"]
    selected_differed = False

    def select(index):
        return int(np.argmax(np.abs(np.corrcoef(x[index].T, y[index])[:2, 2])))

    for report, fold in zip(receipt["tuning"], range(2), strict=True):
        outer_held = [int(row["sample_id"][1:]) for row in receipt["predictions"] if row["fold"] == fold]
        outer = np.array(sorted(set(range(len(x))) - set(outer_held)))
        errors, median_errors = [], []
        for fit, valid in GroupKFold(2).split(outer, groups=group[outer]):
            fit, valid = outer[fit], outer[valid]
            j = select(fit)
            selected_differed |= j != select(outer)
            reg = RandomForestRegressor(n_estimators=6, max_depth=3, random_state=3, n_jobs=1)
            reg.fit(x[fit, j:j + 1], y[fit])
            predicted = reg.predict(x[valid, j:j + 1])
            bins = [group[valid] == g for g in np.unique(group[valid])]
            errors.append(np.mean([np.mean(np.abs(predicted[b] - y[valid][b])) for b in bins]))
            median_errors.append(np.mean([np.mean(np.abs(np.median(y[fit]) - y[valid][b])) for b in bins]))
        assert report["best_value"] == pytest.approx(np.mean(errors))
        assert report["inner_baseline_mae"] == pytest.approx(np.mean(median_errors))
    assert selected_differed


def test_optuna_partial_checkpoint_replays_sampler_without_refitting_trials(call, monkeypatch):
    from chem_compute_ml import grouped_regression as grouped

    pytest.importorskip("optuna", exc_type=ImportError)
    req = training()
    req["tuning"] = dict(n_trials=3, seed=7, search_space={"max_depth": [3, 5]})
    baseline = call(req)["receipt"]
    initial = deepcopy(req)
    initial["tuning"]["timeout_seconds"] = 1
    clock = iter((0, 0, 0, 0, 2))
    with monkeypatch.context() as patch:
        patch.setattr(grouped, "monotonic", lambda: next(clock))
        partial = call(initial)
    assert partial["status"] == "partial"
    assert not partial["training_executed"]
    checkpoint = partial["receipt"]
    assert len(checkpoint["tuning_checkpoint"]["fold:0"]["trials"]) == 1
    resumed = deepcopy(req)
    resumed["tuning"].update(
        resume=checkpoint["tuning_checkpoint"], expected_resume_sha256=checkpoint["tuning_checkpoint_sha256"],
    )
    after = call(resumed)["receipt"]
    assert after["tuning_checkpoint"] == baseline["tuning_checkpoint"]
    assert after["predictions"] == baseline["predictions"]
    assert after["calibration"] == baseline["calibration"]
    assert after["artifact_sha256"] == baseline["artifact_sha256"]
    assert after["tuning_work"]["replayed_trials"] == 1
    assert after["tuning_work"]["inner_fits"] == baseline["tuning_work"]["inner_fits"] - 2
    assert baseline["tuning_work"]["inner_fits"] < 3 * 3 * 2


def test_tuned_matrix_budget_feedback_keeps_holdouts_and_discards_stale_tuning(call):
    pytest.importorskip("optuna", exc_type=ImportError)
    req = training()
    req.update(select_k=1, tuning=dict(n_trials=3, seed=3, search_space={"max_depth": [3]}))
    extra = matrix(20, 4, offset=14)
    extra_labels = [
        dict(
            sample_id=src["id"], source_sha256=src["source_sha256"], task_id=src["task_id"],
            material_id=src["id"], parent_id=src["id"], rotation_group=src["id"],
            element="Fe" if index < 2 else "Ni", species="O", split="train",
            label=0.1 * (index + 2), reference="clean+O", settings_hash="pbe-450",
        )
        for index, src in enumerate(extra["provenance"])
    ]
    req["additional_batches"] = [dict(feature_matrix=extra, labels=extra_labels)]
    trained = call(req)
    assert "receipt" in trained, trained.get("message", trained)
    fit = trained["receipt"]
    assert fit["tuning_work"] == {"inner_fits": 6, "cached_fold_metrics": 12, "replayed_trials": 0}
    assert fit["calibration"]["status"] == "empirical"
    pool = matrix(10, 5, offset=10)
    rows = [
        dict(sample_id=key, parent_id=key, rotation_group=key, material_id=key,
             cost=cost, element=element, species="O")
        for key, cost, element in zip(
            pool["samples"], [2, 2, 1, 5, 1], ["Fe", "Fe", "Cu", "Ni", "Fe"], strict=True,
        )
    ]
    rows[1]["parent_id"] = "s8"
    rows[-1]["rotation_group"] = rows[2]["rotation_group"]
    query = dict(
        operation="predict_grouped_v1", artifact=fit["artifact"],
        expected_sha256=fit["artifact_sha256"], feature_matrix=pool,
        compact=True, interval_policy="supported_only",
        acquisition=dict(
            rows=rows, count=3, budget=2, cost_unit="job", diversity_weight=0,
            outside="explore", selection_mode="pareto", objectives=dict(prediction="minimize", cost="minimize"),
        ),
    )
    scoped = call(query)["receipt"]
    plan = scoped["acquisition"]
    (selected,) = plan["selected"]
    assert selected["sample_id"] == "s10"
    assert plan["cost"] == query["acquisition"]["budget"]
    assert plan["excluded"] == {
        "holdout_category_or_missing": 1, "linked_to_seen_or_holdout_family": 1,
        "over_initial_budget": 1, "seen_identity": 1,
    }
    label = {
        k: selected[k] for k in ("sample_id", "source_sha256", "task_id", "material_id",
                                  "parent_id", "rotation_group", "element", "species")
    } | dict(label=2.5, split="train", reference="clean+O", settings_hash="pbe-450")
    updated_request = dict(
        req, additional_batches=[*req["additional_batches"], dict(feature_matrix=pool, labels=[label])],
        feedback=dict(plan=plan, expected_plan_sha256=plan["plan_sha256"]),
    )
    stale = dict(updated_request, tuning=dict(
        req["tuning"], resume=fit["tuning_checkpoint"],
        expected_resume_sha256=fit["tuning_checkpoint_sha256"],
    ))
    assert "tuning_study_mismatch" in call(stale)["message"]
    updated = call(updated_request)["receipt"]
    assert updated["matrix"]["feedback"]["appended"] == ["s10"]
    for role in ("calibration", "test"):
        assert fit["dataset_version"]["partitions"][role] == updated["dataset_version"]["partitions"][role]
    assert fit["artifact_sha256"] != updated["artifact_sha256"]


def test_optuna_retain_failed_trial_and_resume_with_larger_budget(call, monkeypatch):
    from chem_compute_ml import grouped_regression as grouped

    pytest.importorskip("optuna", exc_type=ImportError)
    request = training()
    request["tuning"] = dict(n_trials=1, seed=7, search_space={"max_depth": [4]})

    def build_failure(*_, **__):
        raise ValueError("fixture backend failure")

    with monkeypatch.context() as patch:
        patch.setattr(grouped, "_build_regressor", build_failure)
        partial = call(request)
    assert partial["message"] == "tuning_no_completed_trials:fold:0"
    assert partial["status"] == "partial"
    checkpoint = partial["receipt"]
    failed, = checkpoint["tuning_checkpoint"]["fold:0"]["trials"]
    assert failed["state"] == "FAIL" and "fixture backend failure" in failed["error"]
    assert checkpoint["tuning_work"]["inner_fits"] == 0
    request["tuning"].update(
        n_trials=2, resume=checkpoint["tuning_checkpoint"],
        expected_resume_sha256=checkpoint["tuning_checkpoint_sha256"],
    )
    recovered = call(request)["receipt"]
    assert recovered["tuning"][0]["trial_states"] == {"COMPLETE": 1, "PRUNED": 0, "FAIL": 1}
    assert recovered["tuning_work"]["replayed_trials"] == 1


@pytest.mark.parametrize("family", ["xgboost", "lightgbm", "catboost"])
def test_optuna_tuning_reuses_boosted_backend(call, family):
    pytest.importorskip(family, exc_type=ImportError)
    request = dict(
        operation="grouped_regression_v1",
        features=[dict(name="descriptor", unit="eV", source="fixture")],
        target=dict(name="response", unit="eV", source="fixture"),
        seed=11,
        folds=3,
        rows=[
            dict(
                sample_id=f"r{i}", values=[float(i)], label=float(2 * i + i % 2),
                material_id=f"m{i}", parent_id=f"p{i}", rotation_group=f"p{i}",
            )
            for i in range(12)
        ],
    )
    request.update(
        model_family=family,
        tuning=dict(
            n_trials=2, inner_folds=2, seed=23,
            search_space={"learning_rate": [0.03, 0.1]}
            if family != "catboost" else {"depth": [4, 6]},
        ),
        export_model=True,
    )
    receipt = call(request)["receipt"]
    assert receipt["tuning"]
    assert receipt["artifact"]["tuning"] == receipt["tuning"]
    assert receipt["model_family"] == family
    assert receipt["reload"]["identical_predictions"]
    assert all(report["outer_labels_used"] is False for report in receipt["tuning"])


@pytest.mark.parametrize("family", ["xgboost", "lightgbm", "catboost"])
def test_boosted_backends_use_same_matrix_split_and_calibration(call, family):
    pytest.importorskip(family, exc_type=ImportError)
    result = call(dict(training(), model_family=family, export_model=False))["receipt"]
    assert result["model_family"] == family
    assert result["model_family_version"]
    assert result["calibration"]["status"] == "empirical"
    assert [fold["held_out"] for fold in result["folds"]] == ["Fe", "Ni"]
    assert result["test_metrics"]["count"] == 2
    assert all(row["tree_std"] is None for row in result["predictions"])
    assert "artifact" not in result
    saved = call(dict(training(), model_family=family, select_k=1))["receipt"]
    assert saved["reload"]["identical_predictions"]
    replay = dict(
        operation="predict_grouped_v1", artifact=saved["artifact"],
        expected_sha256=saved["artifact_sha256"], feature_matrix=matrix(0, 9),
        local_sample_ids=["s0", "s8"], page_size=4,
    )
    first = call(replay)["receipt"]
    assert first["model_family"] == family
    assert first["calibration"]["radius"] == saved["calibration"]["radius"]
    assert first["page"]["next_offset"] == 4
    for row in first["local_attribution"]:
        assert abs(row["additivity_residual"]) <= row["additivity_tolerance"]
        assert set(row["contributions"]) == {col["name"] for col in saved["artifact"]["features"]}
        assert row["domain"]["seen_id"]
    full = call({key: value for key, value in replay.items() if key != "page_size"})["receipt"]
    assert [(row["sample_id"], row["prediction"]) for row in full["predictions"]] == [
        (row["sample_id"], row["prediction"]) for row in saved["export_check"]
    ]
    tail = call(dict(
        replay, page_offset=8, expected_pool_sha256=first["page"]["pool_sha256"]
    ))["receipt"]
    assert tail["predictions"] == full["predictions"][8:]
    assert tail["page"]["prediction_sha256"] == first["page"]["prediction_sha256"]
    assert "prediction_pool_digest_mismatch" in call(
        dict(replay, expected_pool_sha256="0" * 64)
    )["message"]

    from chem_compute_ml.matrix_regression import digest

    tampered = deepcopy(saved["artifact"])
    tampered["native_model"] += " "
    assert "artifact_digest_mismatch" in call(dict(replay, artifact=tampered))["message"]
    assert "native_model_digest_mismatch" in call(
        dict(replay, artifact=tampered, expected_sha256=digest(tampered))
    )["message"]
    tampered = deepcopy(saved["artifact"])
    tampered["versions"][family] = "0.0.0"
    assert "dependency_version_mismatch" in call(
        dict(replay, artifact=tampered, expected_sha256=digest(tampered))
    )["message"]


@pytest.mark.parametrize("family", ["sisso", "pysr"])
def test_symbolic_regression_does_not_bootstrap_a_runtime(call, family, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "pysr", None)
    result = call(dict(training(), model_family=family, export_model=False))
    assert f"symbolic_regression_requires_external_workflow:{family}" in result["message"]


def test_optuna_skill_example_through_source_stdio(tmp_path, monkeypatch):
    from itertools import count

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    tool = "ml_train_evaluate_predictions"
    example = skill_example("chem-ml-real-compute-runbook", tool, case="optuna-grouped-tuning")
    request = example["request"]
    request["export_model"] = True
    request["rows"] = [
        dict(
            sample_id=f"r{i}", values=[float(i)], label=float(2 * i + i % 2),
            material_id=f"m{i}", parent_id=f"p{i}", rotation_group=f"p{i}",
            source_sha256=hashlib.sha256(f"r{i}".encode()).hexdigest(),
            task_id=f"task-{i}", element="Fe" if i < 6 else "Ni", species="O",
        )
        for i in range(12)
    ]
    source = start_mcp_server(
        "compute", env_overrides={
            "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
        }
    )
    sequence = count(2)
    try:
        initialize_mcp(source)
        assert "ml-train" in call_mcp_tool(
            source, "chem_compute_list_servers", {"compact": True}, next(sequence)
        )["servers"]
        schema = call_mcp_tool(source, "chem_compute_list_tools", {
            "server": "ml-train", "tool": tool, "detail": "full",
        }, next(sequence))
        assert "TuningOptions" in schema["tools"][0]["inputSchema"]["$defs"]
        response = call_mcp_tool(source, "chem_compute_call_tool", {
            "server": "ml-train", "tool": tool,
            "arguments": {"project_root": str(tmp_path), "request": request},
        }, next(sequence))["result"]
        assert response["status"] == "ok", response
        receipt = response["receipt"]
        assert receipt["tuning"][0]["outer_labels_used"] is False
        assert receipt["artifact"]["tuning"] == receipt["tuning"]
        exhausted = dict(request, tuning=dict(request["tuning"], timeout_seconds=1e-10))
        interrupted = call_mcp_tool(source, "chem_compute_call_tool", {
            "server": "ml-train", "tool": tool,
            "arguments": {"project_root": str(tmp_path), "request": exhausted},
        }, next(sequence))["result"]
        assert interrupted["status"] == "partial", interrupted
        checkpoint = interrupted["receipt"]
        resumed = dict(request, tuning=dict(
            request["tuning"], resume=checkpoint["tuning_checkpoint"],
            expected_resume_sha256=checkpoint["tuning_checkpoint_sha256"],
        ))
        replay = call_mcp_tool(source, "chem_compute_call_tool", {
            "server": "ml-train", "tool": tool,
            "arguments": {"project_root": str(tmp_path), "request": resumed},
        }, next(sequence))["result"]
        assert replay["receipt"]["artifact_sha256"] == receipt["artifact_sha256"]
    finally:
        source.terminate()
        source.wait(timeout=10)


def test_sissopp_dimensional_skill_pinned_native_and_formula_reload(tmp_path, monkeypatch):
    import os
    from itertools import count

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    exe = Path(os.environ.get("CHEM_COMPUTE_SISSOPP_EXECUTABLE", Path.home() / "Python/bin/sisso++"))
    if not exe.is_file():
        pytest.skip("SISSO++ v1.2.6 is not installed")
    tool = "ml_train_evaluate_predictions"
    request = skill_example("chem-ml-real-compute-runbook", tool, case="sissopp-grouped-fit")["request"]
    values = [(1, 3), (2, 1.5), (3, 5), (4, 2), (5, 6), (6, 3), (7, 1), (8, 8)]
    request["rows"] = [
        dict(sample_id=f"r{i}", values=list(pair), label=2.75 * pair[0] * pair[1],
             material_id=f"m{i}", parent_id=f"p{i}", rotation_group=f"rot{i}")
        for i, pair in enumerate(values)
    ]
    options = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path))

    def invoke(source, payload, number):
        return call_mcp_tool(source, "chem_compute_call_tool", {
            "server": "ml-train", "tool": tool,
            "arguments": {"project_root": str(tmp_path), "request": payload},
        }, number)["result"]

    sequence = count(2)
    source = start_mcp_server("compute", env_overrides=dict(
        options, CHEM_COMPUTE_SISSOPP_EXECUTABLE=str(exe), CHEM_COMPUTE_SISSOPP_SHA256="0" * 64,
    ))
    try:
        initialize_mcp(source)
        assert "ml-train" in call_mcp_tool(
            source, "chem_compute_list_servers", {"compact": True}, next(sequence),
        )["servers"]
        schema = call_mcp_tool(source, "chem_compute_list_tools", {
            "server": "ml-train", "tool": tool, "detail": "full",
        }, next(sequence))
        assert "SissoppOptions" in schema["tools"][0]["inputSchema"]["$defs"]
        failure = invoke(source, request, next(sequence))
        assert "sissopp_executable_digest_mismatch" in failure["message"]
    finally:
        source.terminate()
        source.wait(timeout=10)
    sequence = count(2)
    source = start_mcp_server("compute", env_overrides=dict(
        options, CHEM_COMPUTE_SISSOPP_EXECUTABLE=str(exe),
        CHEM_COMPUTE_SISSOPP_SHA256=hashlib.sha256(exe.read_bytes()).hexdigest(),
    ))
    try:
        initialize_mcp(source)
        fit = invoke(source, request, next(sequence))
        assert fit["status"] == "ok", fit.get("message", fit)
        fitted = fit["receipt"]
        assert fitted["model_family_version"] == "1.2.6"
        assert fitted["metrics"]["mae"] < 1e-10
        assert fitted["symbolic"]["native_settings"]["fix_intercept"]
        assert fitted["reload"]["identical_predictions"]
        tree = invoke(source, dict(
            request, model_family="random_forest", sissopp=None, trees=16,
        ), next(sequence))["receipt"]
        def assignments(rows):
            return [(r["sample_id"], r["fold"], r["group"]) for r in rows]

        assert assignments(fitted["predictions"]) == assignments(tree["predictions"])
        assert fitted["baseline"] == tree["baseline"]
        assert fitted["metrics"]["mae"] < tree["metrics"]["mae"]
        blocked = dict(request, sissopp=dict(request["sissopp"], fit_intercept=True))
        assert "sissopp_fitted_intercept_requires_dimensionless_target" in invoke(
            source, blocked, next(sequence),
        )["message"]
        blocked = dict(request, target=dict(request["target"], unit="K"))
        assert "no_dimensionally_valid_sissopp_descriptor" in invoke(source, blocked, next(sequence))["message"]
    finally:
        source.terminate()
        source.wait(timeout=10)
    source = start_mcp_server("compute", env_overrides=dict(
        options, CHEM_COMPUTE_SISSOPP_EXECUTABLE="", CHEM_COMPUTE_SISSOPP_SHA256="",
    ))
    try:
        initialize_mcp(source)
        report = invoke(source, dict(
            operation="predict_grouped_v1", features=request["features"], artifact=fitted["artifact"],
            expected_sha256=fitted["artifact_sha256"],
            candidates=[dict(sample_id="fresh", values=[3.5, 2.5]), dict(sample_id="outside", values=[32, 12])],
        ), 2)["receipt"]
        row, outside = report["predictions"]
        assert row["prediction"] == pytest.approx(2.75 * 3.5 * 2.5)
        assert report["domain"][1]["status"] == "outside"
        assert "lower" not in outside
    finally:
        source.terminate()
        source.wait(timeout=10)


@pytest.mark.parametrize("family", ["xgboost", "lightgbm", "catboost"])
def test_booster_skill_cross_process(tmp_path, monkeypatch, family):
    from itertools import count

    pytest.importorskip(family, exc_type=ImportError)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    tool = "ml_train_evaluate_predictions"
    options = {"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path)}

    def invoke(source, request, number):
        return call_mcp_tool(source, "chem_compute_call_tool", dict(
            server="ml-train", tool=tool, arguments=dict(project_root=str(tmp_path), request=request),
        ), number)["result"]

    request = skill_example("chem-ml-real-compute-runbook", tool, case="boosted-matrix")["request"]
    fixture = training()
    request.update(
        feature_matrix=fixture["feature_matrix"], labels=fixture["labels"], model_family=family
    )
    request["tuning"] = dict(
        n_trials=2, seed=23, search_space={"learning_rate": [0.03, 0.1]},
    )
    singleton = deepcopy(request)
    extra = matrix(20, 4, offset=17)
    extra_labels = [
        dict(
            fixture["labels"][0], sample_id=src["id"], source_sha256=src["source_sha256"],
            task_id=src["task_id"], material_id=src["id"], parent_id=src["id"],
            rotation_group=src["id"], element="Fe" if i < 2 else "Ni", label=0.5 * i + 6.5,
        )
        for i, src in enumerate(extra["provenance"])
    ]
    request["additional_batches"] = [dict(feature_matrix=extra, labels=extra_labels)]
    source = start_mcp_server("compute", env_overrides=options)
    sequence = count(2)
    try:
        initialize_mcp(source)
        assert "ml-train" in call_mcp_tool(
            source, "chem_compute_list_servers", {"compact": True}, next(sequence)
        )["servers"]
        schema = call_mcp_tool(source, "chem_compute_list_tools", dict(
            server="ml-train", tool=tool, detail="full",
        ), next(sequence))
        assert "expected_pool_sha256" in str(
            schema["tools"][0]["inputSchema"]["properties"]["request"]
        )
        if family in ("catboost", "lightgbm"):
            blocked = invoke(source, singleton, next(sequence))
            assert blocked["status"] == "partial", blocked
            trial = blocked["receipt"]["tuning_checkpoint"]["fold:0"]["trials"][0]
            assert f"insufficient_{family}_training_rows" in trial["error"]
        fit_result = invoke(source, request, next(sequence))
        assert fit_result["status"] == "ok", fit_result.get("message", fit_result)
        fit = fit_result["receipt"]
        assert fit["tuning"][-1]["scope"] == "final"
        unpinned = invoke(source, dict(
            operation="feature_explanation_v1", scope="out_of_fold", regression=request,
        ), next(sequence))
        assert "tuned_explanation_requires_pinned_regression_receipt" in unpinned["message"]
    finally:
        source.terminate()
        source.wait(timeout=10)

    replay = skill_example("chem-ml-real-compute-runbook", tool, case="boosted-replay")["request"]
    replay.update(
        artifact=fit["artifact"], expected_sha256=fit["artifact_sha256"],
        feature_matrix=fixture["feature_matrix"], local_sample_ids=["s8"], page_size=4,
    )
    source = start_mcp_server("compute", env_overrides=options)
    try:
        initialize_mcp(source)
        failure = invoke(source, dict(replay, expected_sha256="0" * 64), 2)
        assert "artifact_digest_mismatch" in failure["message"]
        from chem_compute_ml.matrix_regression import digest

        malformed = deepcopy(fit["artifact"])
        malformed["native_model"] = "{}" if family != "lightgbm" else "tree\n"
        malformed["native_sha256"] = hashlib.sha256(malformed["native_model"].encode()).hexdigest()
        failure = invoke(source, dict(
            replay, artifact=malformed, expected_sha256=digest(malformed)
        ), 5)
        assert f"invalid_{family}_regression_header" in failure["message"]
        first = invoke(source, replay, 3)["receipt"]
        assert first["page"]["next_offset"] == 4
        assert first["cache_status"] == "miss"
        second = invoke(source, dict(
            replay, page_offset=4, expected_pool_sha256=first["page"]["pool_sha256"],
            expected_prediction_sha256=first["page"]["prediction_sha256"],
            expected_analysis_sha256=first["page"]["analysis_sha256"],
        ), 4)["receipt"]
        assert second["cache_status"] == "hit"
        assert second["page"]["prediction_sha256"] == first["page"]["prediction_sha256"]
        assert [r["prediction"] for r in first["predictions"] + second["predictions"]] == [
            r["prediction"] for r in fit["export_check"][:8]
        ]
        (local,) = second["local_attribution"]
        assert local["sample_id"] == "s8"
        assert local["prediction"] == fit["export_check"][8]["prediction"]
        assert abs(local["additivity_residual"]) <= local["additivity_tolerance"]
        assert local["domain"]["status"] == "outside"
    finally:
        source.terminate()
        source.wait(timeout=10)


def test_catboost_json_replay_preserves_binary64_leaf_predictions_and_shap(tmp_path):
    import numpy as np

    catboost = pytest.importorskip("catboost", exc_type=ImportError)
    from chem_compute_ml.portable_boosting import export_booster, load_booster, replay_booster

    rng = np.random.default_rng(42)
    values = rng.normal(size=(192, 4))
    labels = rng.normal(size=len(values)) * np.pi
    model = catboost.CatBoostRegressor(
        iterations=31, depth=5, thread_count=1, random_seed=0, verbose=False,
        allow_writing_files=False,
    ).fit(values, labels)
    model.set_scale_and_bias(1.0, 0.6180339887498949)
    payload = export_booster(model, "catboost")
    raw = json.loads(payload)
    saved = [value for tree in raw["oblivious_trees"] for value in tree["leaf_values"]]
    np.testing.assert_array_equal(saved, model.get_leaf_values())
    native = tmp_path / "model.cbm"
    model.save_model(native)
    reference = catboost.CatBoostRegressor().load_model(native)
    restored = load_booster("catboost", payload, columns=4)
    chosen = [12, 4, 23]
    expected_shap = reference.get_feature_importance(
        catboost.Pool(values[chosen]), type="ShapValues", thread_count=1,
    )
    np.testing.assert_array_equal(restored.get_leaf_values(), reference.get_leaf_values())
    np.testing.assert_array_equal(restored.get_leaf_weights(), reference.get_leaf_weights())
    assert restored.get_borders() == reference.get_borders()
    assert restored.get_scale_and_bias() == reference.get_scale_and_bias()
    predictions, contributions = replay_booster("catboost", payload, values, chosen)
    np.testing.assert_array_equal(predictions, reference.predict(values))
    np.testing.assert_array_equal(contributions, expected_shap)


def test_lightgbm_native_shap_matches_two_feature_coalitions(call):
    lightgbm = pytest.importorskip("lightgbm", exc_type=ImportError)
    features = [
        dict(name="energy", unit="eV", source="fixture"),
        dict(name="distance", unit="Å", source="fixture"),
    ]
    rows = [
        dict(
            sample_id=f"r{i}", material_id=f"r{i}", parent_id=f"r{i}",
            values=[float(i % 16), float(i // 16)], label=1.3 * (i % 16) + 4.2 * (i // 16),
        )
        for i in range(128)
    ]
    fit = call(dict(
        operation="grouped_regression_v1", features=features, model_family="lightgbm",
        target=dict(name="response", unit="eV", source="fixture"), rows=rows,
        folds=2, seed=4, trees=8, export_model=True,
    ))["receipt"]
    vector = [13.5, 2.5]
    result = call(dict(
        operation="predict_grouped_v1", features=features, artifact=fit["artifact"],
        expected_sha256=fit["artifact_sha256"], candidates=[dict(sample_id="new", values=vector)],
        local_sample_ids=["new"],
    ))["receipt"]
    loaded = lightgbm.Booster(model_str=fit["artifact"]["native_model"])
    trees = [part["tree_structure"] for part in loaded.dump_model()["tree_info"]]

    def expectation(tree, known):
        if "leaf_value" in tree:
            return tree["leaf_value"]
        left, right = tree["left_child"], tree["right_child"]
        column = tree["split_feature"]
        if column in known:
            assert tree["decision_type"] == "<="
            return expectation(left if vector[column] <= tree["threshold"] else right, known)
        count_left = left.get("leaf_count", left.get("internal_count"))
        count_right = right.get("leaf_count", right.get("internal_count"))
        return (count_left * expectation(left, known) + count_right * expectation(right, known)) / (
            count_left + count_right
        )

    (local,) = result["local_attribution"]
    baseline, a, b, full = [
        sum(expectation(tree, known) for tree in trees) for known in (set(), {0}, {1}, {0, 1})
    ]
    assert local["baseline"] == pytest.approx(baseline)
    assert local["prediction"] == pytest.approx(full)
    assert local["contributions"]["energy"] == pytest.approx((a - baseline + full - b) / 2)
    assert local["contributions"]["distance"] == pytest.approx((b - baseline + full - a) / 2)
    assert all(abs(value) > 0.1 for value in local["contributions"].values())


def test_native_worker_cold_evidence_root_and_conflict(call, monkeypatch, tmp_path):
    pytest.importorskip("xgboost", exc_type=ImportError)
    fit = call(dict(training(), model_family="xgboost"))["receipt"]
    replay = dict(
        operation="predict_grouped_v1", artifact=fit["artifact"],
        expected_sha256=fit["artifact_sha256"], feature_matrix=matrix(10, 2),
    )
    root = tmp_path / "evidence"
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(root))
    assert not root.exists()
    first = call(replay)
    assert first.get("receipt"), first.get("message")
    assert root.is_dir() and not list(root.glob("chem-boost-replay-*"))
    conflict = tmp_path / "existing"
    conflict.write_text("preserve")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(conflict))
    assert "native_model_worker_evidence_root_invalid" in call(replay)["message"]
    assert conflict.read_text() == "preserve"


def test_native_worker_timeout_can_be_retried(call, monkeypatch):
    from subprocess import TimeoutExpired

    from chem_compute_ml import portable_boosting

    pytest.importorskip("xgboost", exc_type=ImportError)
    fit = call(dict(training(), model_family="xgboost"))["receipt"]
    replay = dict(
        operation="predict_grouped_v1", artifact=fit["artifact"],
        expected_sha256=fit["artifact_sha256"], feature_matrix=matrix(10, 2),
        cache_policy="use",
    )

    def timeout(command, **kwargs):
        raise TimeoutExpired(command, kwargs["timeout"])

    with monkeypatch.context() as patch:
        patch.setattr(portable_boosting.local_process, "run_local_process", timeout)
        assert "native_model_worker_timeout:xgboost" in call(replay)["message"]
    assert call(replay)["receipt"]["cache_status"] == "miss"
    assert call(replay)["receipt"]["cache_status"] == "hit"


def test_symbolic_formula_units_and_singularity():
    import numpy as np
    from chem_compute_ml.grouped_regression import Column
    from chem_compute_ml.symbolic_regression import _formula, evaluate_formula

    length = Column(name="r", unit="Å", source="geometry")
    force = Column(name="f", unit="eV/Å", source="reference")
    energy = Column(name="energy", unit="eV", source="reference")
    x = np.array([[2., 3.], [1., 0.]])
    assert evaluate_formula(
        ["product", ["column", 0], ["column", 1]], x, [length, force], energy
    ).tolist() == [6., 0.]
    with pytest.raises(ValueError, match="addition_dimension_mismatch"):
        evaluate_formula(["sum", ["column", 0], ["column", 1]], x, [length, force], energy)
    with pytest.raises(ValueError, match="nonfinite_symbolic_prediction"):
        scalar = Column(name="ratio", unit="1", source="reference")
        evaluate_formula(["power", ["column", 1], -1], x, [length, scalar], scalar)
    with pytest.raises(ValueError, match="nonfinite_symbolic_prediction"):
        evaluate_formula(
            _formula("x1 / x1", {"x1": 1}), x, [length, scalar], scalar,
        )


def test_dimensional_symbolic_skill_source_stdio(tmp_path, monkeypatch):
    import os

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    tool = "ml_train_evaluate_predictions"
    options = {"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path)}
    request = skill_example(
        "chem-ml-real-compute-runbook", tool, case="symbolic-dimensional"
    )["request"]
    request["rows"] = [
        dict(
            sample_id=f"r{i}", values=[float(i)], label=2.0 * i,
            material_id=f"m{i}", parent_id=f"p{i}", rotation_group=f"p{i}",
            split=split, element=elem, species="O", source_sha256=hashlib.sha256(str(i).encode()).hexdigest(),
        )
        for i, (split, elem) in enumerate(
            [("train", "Fe")] * 4 + [("train", "Ni")] * 4
            + [("calibration", "Cu")] * 3 + [("test", "Ag")] * 2, start=1
        )
    ]
    request.update(coverage=0.75, leave_out_by="element")

    def invoke(source, value, number):
        return call_mcp_tool(source, "chem_compute_call_tool", dict(
            server="ml-train", tool=tool, arguments=dict(project_root=str(tmp_path), request=value),
        ), number)["result"]

    source = start_mcp_server("compute", env_overrides=options)
    try:
        initialize_mcp(source)
        assert "ml-train" in call_mcp_tool(
            source, "chem_compute_list_servers", {"compact": True}, 2
        )["servers"]
        schema = call_mcp_tool(source, "chem_compute_list_tools", dict(
            server="ml-train", tool=tool, detail="full",
        ), 3)
        assert "SymbolicOptions" in schema["tools"][0]["inputSchema"]["$defs"]
        bad = dict(request, target=dict(request["target"], unit="meV"))
        assert "unsupported_symbolic_unit:meV" in invoke(source, bad, 4)["message"]
        result = invoke(source, request, 5)
        if not os.environ.get("PYTHON_JULIAPKG_PROJECT"):
            assert "pysr_requires_configured_offline_julia" in result["message"]
            return
        assert result["status"] == "ok", result
        fit = result["receipt"]
        assert fit["symbolic"]["runtime"]["julia_manifest_sha256"]
        assert fit["symbolic"]["unit"] == "eV"
        assert fit["test_metrics"]["mae"] < 1e-6
        assert [r["held_out"] for r in fit["folds"]] == ["Fe", "Ni"]
    finally:
        source.terminate()
        source.wait(timeout=10)

    source = start_mcp_server("compute", env_overrides=options | {"PYTHON_JULIAPKG_OFFLINE": "no"})
    try:
        initialize_mcp(source)
        replay = dict(
            operation="predict_grouped_v1", artifact=fit["artifact"],
            expected_sha256=fit["artifact_sha256"], features=request["features"],
            candidates=[dict(sample_id="new", values=[2.5])],
        )
        predictions = invoke(source, replay, 2)["receipt"]["predictions"]
        assert predictions[0]["prediction"] == pytest.approx(5.0, abs=1e-6)
    finally:
        source.terminate()
        source.wait(timeout=10)


def test_pareto_acquisition_preserves_group_and_budget_contract(call):
    request = training()
    artifact = call(request)["receipt"]
    pool = matrix(10, 5, offset=10)
    rows = [
        dict(sample_id=key, parent_id=key, rotation_group=key, material_id=key,
             cost=1, element="Fe", species="O")
        for key in pool["samples"]
    ]
    query = dict(
        operation="predict_grouped_v1", artifact=artifact["artifact"],
        expected_sha256=artifact["artifact_sha256"], feature_matrix=pool,
        acquisition=dict(
            rows=rows, count=2, budget=2, cost_unit="job", diversity_weight=0.2,
            outside="explore", selection_mode="pareto",
            objectives={"prediction": "minimize", "tree_std": "maximize", "cost": "minimize"},
        ),
    )
    rows[1]["parent_id"] = rows[0]["parent_id"]
    rows[-1]["cost"] = 20
    plan = call(query)["receipt"]["acquisition"]
    assert plan["selection_mode"] == "pareto"
    assert len(plan["pareto_front_ids"]) >= 1
    assert plan["cost"] == 2
    assert plan["random_baseline"]["count"] == 2
    assert plan["random_baseline"]["cost"] == 2
    assert len({row["parent_id"] for row in plan["selected"]}) == 2
    assert rows[-1]["sample_id"] not in plan["pareto_front_ids"]
    for verifier in ("optuna", "botorch"):
        pytest.importorskip(verifier, exc_type=ImportError)
        query["acquisition"]["front_verification"] = verifier
        checked = call(query)["receipt"]["acquisition"]
        assert checked["selected"] == plan["selected"]
        assert checked["front_verification"]["matching"]
    rows[0]["element"] = "unknown"
    blocked_family = call(query)["receipt"]["acquisition"]
    assert blocked_family["excluded"]["holdout_category_or_missing"] == 1
    assert blocked_family["excluded"]["linked_to_seen_or_holdout_family"] == 1
    assert {row["sample_id"] for row in blocked_family["selected"]} == {"s12", "s13"}


def test_pareto_fronts_match_exhaustive_dominance_with_ties():
    from chem_compute_ml.regression_acquisition import _pareto_ranks

    points = [(0, 3), (3, 0), (2, 2), (3, 3), (4, 4), (0, 3), (2, 4)]
    assert _pareto_ranks(list("abcdefg"), points) == dict(a=0, b=0, c=0, d=1, e=2, f=0, g=1)


def test_multiobjective_skill_front_feedback_and_blind_partition(tmp_path, monkeypatch):
    from itertools import count

    pytest.importorskip("botorch", exc_type=ImportError)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    tool = "ml_train_evaluate_predictions"
    options = {"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path)}
    server = start_mcp_server("compute", env_overrides=options)
    sequence = count(2)

    def invoke(request):
        return call_mcp_tool(server, "chem_compute_call_tool", dict(
            server="ml-train", tool=tool, arguments=dict(project_root=str(tmp_path), request=request),
        ), next(sequence))["result"]

    def receipt(request):
        response = invoke(request)
        assert response["status"] == "ok", response.get("message", response)
        return response["receipt"]

    try:
        initialize_mcp(server)
        assert "ml-train" in call_mcp_tool(
            server, "chem_compute_list_servers", {"compact": True}, next(sequence),
        )["servers"]
        schema = call_mcp_tool(server, "chem_compute_list_tools", {
            "server": "ml-train", "tool": tool, "detail": "full",
        }, next(sequence))
        assert "MultiobjectiveSelection" in schema["tools"][0]["inputSchema"]["$defs"]
        energy = training()
        energy["target"]["name"] = "energy"
        charge = deepcopy(energy)
        charge["target"] = dict(name="charge_transfer", unit="1", source="fixture population analysis")
        for row in energy["labels"]:
            row["label_evidence"] = dict(
                kind="mlp", method="fixture MLP energy head", unit="eV",
                artifact_sha256="a" * 64, observation_id=row["sample_id"],
            )
        for row in charge["labels"]:
            row.update(label=(row["label"] + 1.0) / 10, reference="clean partition", settings_hash="population")
            row["label_evidence"] = dict(
                kind="electronic_structure", method="fixture population analysis", unit="1",
                artifact_sha256="b" * 64, observation_id=row["sample_id"],
            )
        fit_request = skill_example("chem-ml-real-compute-runbook", tool, case="multiobjective-fit")["request"]
        fit_request["targets"] = [energy, charge]
        fitted = receipt(fit_request)
        assert fitted["blind_front"]["groups"] == 2
        assert fitted["blind_front"]["measured_front"] == ["s7", "s8"]
        assert fitted["blind_interval_coverage"]["groups"] == 2
        assert fitted["targets"]["energy"]["interval_summary"]["calibration_groups"] == 3
        assert fitted["bundle"]["models"]["energy"]["artifact"]["label_provenance"]["kind"] == "mlp"
        wrong_unit = deepcopy(fit_request)
        wrong_unit["targets"][0]["labels"][2]["label_evidence"]["unit"] = "eV/atom"
        assert "mixed_label_provenance_or_target_unit" in invoke(wrong_unit)["message"]
        leaked = deepcopy(fit_request)
        leaked["targets"][1]["labels"][-1]["parent_id"] = "changed"
        assert "multiobjective_incompatible_holdout" in invoke(leaked)["message"]
        pool = matrix(10, 5, offset=10)
        query = skill_example("chem-ml-real-compute-runbook", tool, case="multiobjective-selection")["request"]
        query.update(
            bundle=fitted["bundle"], expected_bundle_sha256=fitted["bundle_sha256"],
            feature_matrix=pool, compact=False, cache_policy="use",
        )
        query["selection"]["rows"] = [
            dict(sample_id=key, material_id=key, parent_id=key, rotation_group=key, cost=(5 if i == 4 else 2),
                 element="Fe", species="O")
            for i, key in enumerate(pool["samples"])
        ]
        query["selection"]["rows"][3]["element"] = "Cu"
        selected = receipt(query)
        assert selected["cache_status"] == "miss"
        plan = selected["plan"]
        assert plan["front_verification"]["matching"]
        assert plan["cost"] == 4
        assert plan["random_baseline"]["cost"] <= query["selection"]["budget"]
        assert plan["excluded"] == {"holdout_category_or_missing": 1, "over_initial_budget": 1}
        points = {row["sample_id"]: (
            row["predictions"]["energy"]["prediction"],
            -row["predictions"]["charge_transfer"]["prediction"],
        ) for row in selected["candidates"][:3]}
        expected = {
            key for key, point in points.items()
            if not any(other != point and all(a <= b for a, b in zip(other, point, strict=True))
                       for other in points.values())
        }
        assert set(plan["pareto_front_ids"]) == expected
        page = receipt(dict(query, expected_plan_sha256=plan["plan_sha256"], page_offset=1, page_size=2))
        assert page["cache_status"] == "hit"
        assert page["candidates"] == selected["candidates"][1:3]
        wrong = invoke(dict(query, expected_bundle_sha256="0" * 64))
        assert "multiobjective_bundle_digest_mismatch" in wrong["message"]
        conservative = deepcopy(query)
        conservative["selection"]["objectives"]["charge_transfer"]["score"] = "conservative"
        unknown = receipt(conservative)
        assert not unknown["plan"]["selected"]
        assert unknown["constraint_diagnostics"]["charge_transfer:interval_unavailable"] == 5
        repeated = deepcopy(query)
        duplicated = repeated["feature_matrix"]
        duplicated["values"][1] = list(duplicated["values"][0])
        exported = duplicated["ml_export"]
        lines = list(csv.reader(io.StringIO(exported["csv"])))
        lines[2][3:] = lines[1][3:]
        stream = io.StringIO(newline="")
        csv.writer(stream).writerows(lines)
        exported["csv"] = stream.getvalue()
        exported["sha256"] = hashlib.sha256(exported["csv"].encode()).hexdigest()
        assert "duplicate_feature_vector:s11" in invoke(repeated)["message"]
        comparison = receipt(dict(energy, trees=16))
        alternate = dict(artifact=comparison["artifact"], sha256=comparison["artifact_sha256"])
        disagreement_query = dict(query, disagreement=dict(target="energy", comparison=alternate))
        with_gaps = receipt(disagreement_query)
        standalone = receipt(dict(
            operation="predict_grouped_v1", artifact=alternate["artifact"],
            expected_sha256=alternate["sha256"], feature_matrix=pool,
        ))
        for row, reference in zip(with_gaps["candidates"], standalone["predictions"], strict=True):
            assert row["model_disagreement"] == abs(
                row["predictions"]["energy"]["prediction"] - reference["prediction"]
            )
        assert with_gaps["plan"]["disagreement"]["unit"] == "eV"
        assert with_gaps["plan"]["pareto_front_ids"] == plan["pareto_front_ids"]
        assert with_gaps["plan"]["plan_sha256"] != plan["plan_sha256"]
        incompatible = dict(
            disagreement_query, disagreement=dict(
                target="energy", comparison=fitted["bundle"]["models"]["charge_transfer"],
            ),
        )
        assert "multiobjective_disagreement_incompatible_models" in invoke(incompatible)["message"]
        server.terminate()
        server.wait(timeout=10)
        server = start_mcp_server("compute", env_overrides=options)
        initialize_mcp(server)
        replayed = receipt(disagreement_query)
        assert replayed["cache_status"] == "miss"
        assert replayed["plan"] == with_gaps["plan"]
        first, second = plan["selected"]
        key = first["sample_id"]
        label = dict(
            energy["labels"][0], label=1.2, sample_id=key, source_sha256=first["source_sha256"],
            task_id=first["task_id"], material_id=key, parent_id=key, rotation_group=key,
        )
        label["label_evidence"] = dict(energy["labels"][0]["label_evidence"], observation_id=key)
        followup = deepcopy(fit_request)
        followup["targets"][0]["additional_batches"] = [dict(feature_matrix=pool, labels=[label])]
        followup["feedback"] = dict(
            plan=plan, expected_plan_sha256=plan["plan_sha256"], new_batches={"energy": 1},
            outcomes={"charge_transfer": [
                dict(sample_id=key, status="failed", reason="budget cap"),
                dict(sample_id=second["sample_id"], status="disputed", reason="reference review"),
            ]},
        )
        updated = receipt(followup)
        assert updated["bundle"]["holdout_sha256"] == fitted["bundle"]["holdout_sha256"]
        assert updated["targets"]["energy"]["feedback"]["appended"] == [key]
        assert updated["targets"]["charge_transfer"]["missing"] == 1
        assert updated["targets"]["charge_transfer"]["feedback"]["failed"] == {key: "budget cap"}
        assert updated["targets"]["charge_transfer"]["feedback"]["disputed"] == {
            second["sample_id"]: "reference review",
        }
        assert updated["feedback_coverage"]["by_target"] == {
            "energy": {"completed": 1, "unreported": 1},
            "charge_transfer": {"failed": 1, "disputed": 1},
        }
        assert updated["feedback_coverage"]["completed_targets_per_candidate"] == {"0": 1, "1": 1}
        assert updated["bundle"]["models"]["charge_transfer"] == fitted["bundle"]["models"]["charge_transfer"]
        later = deepcopy(followup)
        later["targets"][1]["additional_batches"] = [dict(
            feature_matrix=pool, labels=[dict(
                label, label=0.28, reference="clean partition", settings_hash="population",
                label_evidence=dict(charge["labels"][0]["label_evidence"], observation_id=key),
            )],
        )]
        later["feedback"]["new_batches"]["charge_transfer"] = 1
        later["feedback"]["outcomes"]["charge_transfer"][0] = dict(sample_id=key, status="disputed")
        assert "acquisition_feedback_label_status_mismatch" in invoke(later)["message"]
        later["feedback"]["outcomes"]["charge_transfer"][0] = dict(sample_id=key, status="completed")
        arrived = receipt(later)
        assert arrived["targets"]["charge_transfer"]["missing"] == 0
        assert arrived["feedback_coverage"]["completed_targets_per_candidate"] == {"0": 1, "2": 1}
        assert arrived["bundle"]["holdout_sha256"] == fitted["bundle"]["holdout_sha256"]
        assert arrived["bundle"]["models"]["energy"] == updated["bundle"]["models"]["energy"]
        followup["targets"][0]["additional_batches"][0]["labels"][0]["parent_id"] = "forged"
        assert "acquisition_feedback_source_or_split_mismatch" in invoke(followup)["message"]
    finally:
        server.terminate()
        server.wait(timeout=10)


def test_multiobjective_bayesian_skill_batches_and_restarts(tmp_path, monkeypatch):
    from math import log
    from time import perf_counter

    pytest.importorskip("botorch", exc_type=ImportError)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    tool = "ml_train_evaluate_predictions"
    options = {
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
        "TORCH_EXTENSIONS_DIR": str(tmp_path / "torch_extensions"), "OMP_NUM_THREADS": "1",
    }
    energy = training()
    energy.update(export_bayesian_reference=True)
    energy["target"]["name"] = "energy"
    charge = deepcopy(energy)
    charge["target"] = dict(name="charge_transfer", unit="1", source="fixture population analysis")
    for row in charge["labels"]:
        row.update(label=row["label"] / 10, reference="clean partition", settings_hash="population")
    fit = skill_example("chem-ml-real-compute-runbook", tool, case="multiobjective-fit")["request"]
    fit["targets"] = [energy, charge]
    query = skill_example("chem-ml-real-compute-runbook", tool, case="multiobjective-bayesian")["request"]
    pool = matrix(10, 5, offset=10)
    query.update(feature_matrix=pool, cache_policy="use", compact=False)
    rows = query["selection"]["rows"]
    assert [row["sample_id"] for row in rows] == pool["samples"][:2]
    rows.extend(
        dict(sample_id=key, material_id=key, parent_id=key, rotation_group=key,
             cost=1, element="Cu" if i == 4 else "Fe", species="O")
        for i, key in enumerate(pool["samples"][2:], start=2)
    )

    for attempt in range(2):
        server = start_mcp_server("compute", env_overrides=options)

        def invoke(request, process=server):
            return call_mcp_tool(process, "chem_compute_call_tool", dict(
                server="ml-train", tool=tool, arguments=dict(project_root=str(tmp_path), request=request),
            ), 8)["result"]

        try:
            initialize_mcp(server)
            assert "ml-train" in call_mcp_tool(server, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
            schema = call_mcp_tool(server, "chem_compute_list_tools", {
                "server": "ml-train", "tool": tool, "detail": "full",
            }, 3)
            assert "MultiobjectiveBayesian" in schema["tools"][0]["inputSchema"]["$defs"]
            if attempt == 0:
                fitted = invoke(fit)["receipt"]
                query.update(bundle=fitted["bundle"], expected_bundle_sha256=fitted["bundle_sha256"])
                wrong = deepcopy(query)
                wrong["selection"]["bayesian"]["reference_point"].pop("energy")
                assert "multiobjective_bayesian_reference_targets_mismatch" in invoke(wrong)["message"]
                wrong["selection"]["bayesian"]["reference_point"] = {"energy": -4.0, "charge_transfer": 1.0}
                assert "multiobjective_bayesian_reference_requires_dominated_point" in invoke(wrong)["message"]
            response = invoke(query)
            assert response["status"] == "ok", response
            receipt = response["receipt"]
            assert receipt["cache_status"] == "miss"
            plan = receipt["plan"]
            assert plan["selection_mode"] == "bayesian"
            assert plan["method"] == "multiobjective_botorch_qlognehvi_v1"
            assert plan["bayesian"]["shared_training_points"] == 4
            assert len(plan["selected"]) == 2
            assert plan["cost"] <= query["selection"]["budget"]
            assert plan["excluded"] == {"holdout_category_or_missing": 1}
            assert [row["pending_selected_count"] for row in plan["selected"]] == [0, 1]
            assert {row["sample_id"] for row in plan["selected"]} <= set(pool["samples"][:-1])
            for row in plan["selected"]:
                assert row["log_expected_hypervolume_improvement_per_cost"] == pytest.approx(
                    row["log_expected_hypervolume_improvement"] - log(row["cost"])
                )
            if attempt == 0:
                first = plan
                page = invoke(dict(query, expected_plan_sha256=plan["plan_sha256"], page_size=1))["receipt"]
                assert page["cache_status"] == "hit"
                assert page["candidates"] == receipt["candidates"][:1]
                permuted = deepcopy(query)
                permuted["selection"]["rows"].reverse()
                reordered = invoke(permuted)["receipt"]["plan"]
                assert reordered["random_baseline"] == plan["random_baseline"]
                assert reordered["selected"] == plan["selected"]
                first_id, second_id = (row["sample_id"] for row in plan["selected"])
                second_alone = deepcopy(query)
                for row in second_alone["selection"]["rows"]:
                    if row["sample_id"] != second_id:
                        row["cost"] = second_alone["selection"]["budget"] + 1
                alone = invoke(second_alone)["receipt"]["plan"]["selected"]
                assert [row["sample_id"] for row in alone] == [second_id]
                assert first_id != second_id
                assert alone[0]["log_expected_hypervolume_improvement"] != pytest.approx(
                    plan["selected"][1]["log_expected_hypervolume_improvement"]
                )
                blind_changed = deepcopy(fit)
                blind_changed["targets"][0]["labels"][-1]["label"] += 100
                refitted = invoke(blind_changed)["receipt"]
                assert refitted["targets"]["energy"]["test_metrics"] != fitted["targets"]["energy"]["test_metrics"]
                altered = invoke(dict(
                    query, bundle=refitted["bundle"], expected_bundle_sha256=refitted["bundle_sha256"],
                ))["receipt"]["plan"]
                assert altered["bayesian"] == plan["bayesian"]
                assert altered["selected"] == plan["selected"]

                selected = plan["selected"][0]
                sample = selected["sample_id"]
                update = deepcopy(fit)
                label = {
                    field: selected[field] for field in (
                        "sample_id", "source_sha256", "task_id", "material_id", "parent_id",
                        "rotation_group", "element", "species",
                    )
                } | dict(label=1.2, split="train", settings_hash="pbe-450", reference="clean+O")
                update["targets"][0]["additional_batches"] = [dict(feature_matrix=pool, labels=[label])]
                update["feedback"] = dict(
                    plan=plan, expected_plan_sha256=plan["plan_sha256"], new_batches={"energy": 1},
                    outcomes={"charge_transfer": [dict(sample_id=sample, status="disputed", reason="review")]},
                )
                retrained = invoke(update)
                assert retrained["status"] == "ok", retrained
                assert retrained["receipt"]["targets"]["energy"]["feedback"]["appended"] == [sample]
                assert retrained["receipt"]["bundle"]["holdout_sha256"] == fitted["bundle"]["holdout_sha256"]

                from chem_compute_ml.matrix_regression import digest

                changed = deepcopy(update)
                altered = changed["feedback"]["plan"]
                altered.pop("plan_sha256")
                altered["cost"] += 1
                altered["plan_sha256"] = changed["feedback"]["expected_plan_sha256"] = digest(altered)
                rejected = invoke(changed)
                assert "acquisition_feedback_budget_mismatch" in rejected["message"]
                assert "receipt" not in rejected

                large = deepcopy(query)
                large["feature_matrix"] = matrix(100, 1000, offset=100)
                large["selection"].pop("bayesian")
                large["selection"]["rows"] = [
                    dict(sample_id=key, material_id=key, parent_id=key, rotation_group=key,
                         cost=1, element="Fe", species="O")
                    for key in large["feature_matrix"]["samples"]
                ]
                start = perf_counter()
                compact = invoke(dict(large, compact=True))["receipt"]
                cold = perf_counter() - start
                start = perf_counter()
                page = invoke(dict(
                    large, page_size=4, page_offset=996, expected_plan_sha256=compact["plan"]["plan_sha256"],
                ))["receipt"]
                warm = perf_counter() - start
                assert compact["cache_status"] == "miss"
                assert page["cache_status"] == "hit"
                assert page["plan"] == compact["plan"]
                assert [row["sample_id"] for row in page["candidates"]] == large["feature_matrix"]["samples"][-4:]
                bypassed = invoke(dict(
                    large, cache_policy="bypass", page_size=4, page_offset=996,
                ))["receipt"]
                assert bypassed["plan"] == page["plan"]
                assert bypassed["candidates"] == page["candidates"]
                full_front = deepcopy(large)
                full_front["selection"]["front_mode"] = "ids"
                full = invoke(dict(full_front, compact=True))["receipt"]
                front = full["plan"]["pareto_front_ids"]
                from chem_compute_ml.matrix_regression import digest

                assert compact["plan"]["pareto_front"] == {"count": len(front), "sha256": digest(front)}
                assert all(row["on_pareto_front"] == (row["sample_id"] in front) for row in page["candidates"])
                assert compact["plan"]["selected"] == full["plan"]["selected"]
                print(
                    f"1k Pareto rows cold={cold:.3f}s warm_page={warm:.3f}s "
                    f"full_front_bytes={len(json.dumps(full).encode())} "
                    f"summary_bytes={len(json.dumps(compact).encode())} page_bytes={len(json.dumps(page).encode())}"
                )
            else:
                assert first == plan
        finally:
            server.terminate()
            server.wait(timeout=10)


def test_multiobjective_conservative_constraints_use_both_interval_endpoints():
    from chem_compute_ml.multiobjective_regression import Objective, _objective_values

    objectives = {
        "energy": Objective(direction="minimize", score="conservative", maximum=3),
        "charge": Objective(direction="maximize", score="conservative", minimum=0.4),
    }
    scored = {
        "valid": {"energy": {"lower": 1.0, "upper": 2.5}, "charge": {"lower": 0.5, "upper": 0.8}},
        "straddles": {"energy": {"lower": 1.0, "upper": 3.5}, "charge": {"lower": 0.3, "upper": 0.8}},
        "missing": {"energy": {"prediction": 2.0}, "charge": {"lower": 0.5, "upper": 0.8}},
    }
    points, excluded = _objective_values(objectives, scored)
    assert points["valid"] == [2.5, -0.5]
    assert excluded == {
        "valid": [], "straddles": ["energy:above_maximum", "charge:below_minimum"],
        "missing": ["energy:interval_unavailable"],
    }


def test_multiobjective_all_target_coverage_uses_whole_groups():
    from types import SimpleNamespace

    from chem_compute_ml.multiobjective_regression import _blind_interval_coverage

    rows = [
        SimpleNamespace(sample_id=sample, parent_id=parent, split="test")
        for sample, parent in (("a", "first"), ("b", "first"), ("c", "second"))
    ]
    predictions = {
        "energy": {"a": {"covered": True}, "b": {"covered": False}, "c": {"covered": True}},
        "charge": {"a": {"covered": True}, "b": {"covered": True}, "c": {"covered": True}},
    }
    assert _blind_interval_coverage(predictions, rows)["covered_groups"] == 1
    predictions["charge"]["c"].clear()
    assert _blind_interval_coverage(predictions, rows) == {
        "status": "missing_target_intervals", "groups": 2, "missing_targets": ["charge"],
    }


def test_multiobjective_tuning_checkpoint_identifies_target_and_preserves_blind_fit(tmp_path, monkeypatch):
    pytest.importorskip("optuna", exc_type=ImportError)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    tool = "ml_train_evaluate_predictions"
    options = {"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path)}
    request = skill_example("chem-ml-real-compute-runbook", tool, case="multiobjective-fit")["request"]
    energy, charge = training(), training()
    energy["target"]["name"] = "energy"
    charge["target"].update(name="charge_transfer", unit="1")
    for row in charge["labels"]:
        row["label"] = (row["label"] + 1) / 10
    charge["tuning"] = dict(n_trials=2, seed=13, search_space={"max_depth": [3]})
    request["targets"] = [energy, charge]
    request["detail"] = True
    paused = deepcopy(request)
    paused["targets"][1]["tuning"]["timeout_seconds"] = 1e-12

    def invoke(server, data, serial):
        return call_mcp_tool(server, "chem_compute_call_tool", dict(
            server="ml-train", tool=tool, arguments=dict(project_root=str(tmp_path), request=data),
        ), serial)["result"]

    server = start_mcp_server("compute", env_overrides=options)
    try:
        initialize_mcp(server)
        response = invoke(server, paused, 2)
        assert response["status"] == "partial", response
        partial = response["receipt"]
        assert partial["target"] == "charge_transfer"
        finished = invoke(server, request, 3)
        assert finished["status"] == "ok", finished
        original = finished["receipt"]
    finally:
        server.terminate()
        server.wait(timeout=10)

    resumed = deepcopy(request)
    completed = original["targets"]["charge_transfer"]
    assert sum(len(study["trials"]) for study in completed["tuning_checkpoint"].values()) == 6
    resumed["targets"][1]["tuning"].update(
        resume=completed["tuning_checkpoint"], expected_resume_sha256=completed["tuning_checkpoint_sha256"],
    )
    server = start_mcp_server("compute", env_overrides=options)
    try:
        initialize_mcp(server)
        recovered = invoke(server, resumed, 2)
        assert recovered["status"] == "ok", recovered
        assert original["bundle_sha256"] == recovered["receipt"]["bundle_sha256"]
        assert recovered["receipt"]["targets"]["charge_transfer"]["tuning_work"]["inner_fits"] == 0
        changed = deepcopy(resumed)
        changed["targets"][1]["labels"][-1]["label"] += 10
        result = invoke(server, changed, 3)
        assert result["status"] == "ok", result
        blind = result["receipt"]
        assert blind["targets"]["charge_transfer"]["test_metrics"] != original["targets"]["charge_transfer"]["test_metrics"]
        assert blind["bundle"]["models"]["charge_transfer"]["artifact"]["tuning"] == (
            original["bundle"]["models"]["charge_transfer"]["artifact"]["tuning"]
        )
    finally:
        server.terminate()
        server.wait(timeout=10)


def test_bayesian_skill_log_ei_budget_and_feedback(tmp_path, monkeypatch):
    from itertools import count

    import numpy as np
    from scipy.stats import norm

    pytest.importorskip("botorch", exc_type=ImportError)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    tool = "ml_train_evaluate_predictions"
    options = {"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path)}
    source = start_mcp_server("compute", env_overrides=options)
    sequence = count(2)

    def invoke(request):
        return call_mcp_tool(source, "chem_compute_call_tool", dict(
            server="ml-train", tool=tool, arguments=dict(project_root=str(tmp_path), request=request),
        ), next(sequence))["result"]

    try:
        initialize_mcp(source)
        assert "ml-train" in call_mcp_tool(
            source, "chem_compute_list_servers", {"compact": True}, next(sequence)
        )["servers"]
        schema = call_mcp_tool(source, "chem_compute_list_tools", dict(
            server="ml-train", tool=tool, detail="full",
        ), next(sequence))
        assert "BayesianSelection" in schema["tools"][0]["inputSchema"]["$defs"]
        request = training()
        unprepared = invoke(request)["receipt"]
        request["export_bayesian_reference"] = True
        fit = invoke(request)["receipt"]
        reference = fit["artifact"]["bayesian_reference"]
        reps = reference["representatives"]
        assert {row["sample_id"] for row in reps} == {"s0", "s1", "s2", "s3"}
        query = skill_example(
            "chem-ml-real-compute-runbook", tool, case="bayesian-acquisition"
        )["request"]
        candidates = matrix(10, 4, offset=10)
        query.update(
            artifact=fit["artifact"], expected_sha256=fit["artifact_sha256"], feature_matrix=candidates,
        )
        rows = [
            dict(sample_id=k, parent_id=k, rotation_group=k, material_id=k, cost=1, element="Fe", species="O")
            for k in candidates["samples"]
        ]
        rows[0]["parent_id"] = "s8"
        rows[1]["rotation_group"] = rows[0]["rotation_group"]
        rows[-1]["cost"] = 2
        query["acquisition"]["rows"] = rows
        missing = invoke(dict(
            query, artifact=unprepared["artifact"], expected_sha256=unprepared["artifact_sha256"],
        ))
        assert "acquisition_bayesian_requires_exported_training_reference" in missing["message"]
        plan = invoke(query)["receipt"]["acquisition"]
        assert plan["cost"] == 3
        assert {row["sample_id"] for row in plan["selected"]} == {"s12", "s13"}
        assert plan["excluded"]["linked_to_seen_or_holdout_family"] == 1
        assert plan["bayesian"]["training_groups"] == 4

        center, scale = np.asarray(reference["center"]), np.asarray(reference["scale"])
        train = (np.asarray([row["values"] for row in reps]) - center) / scale
        y = np.asarray([row["label"] for row in reps])
        target = (y - y.mean()) / y.std()
        covariance = np.exp(-0.5 * np.sum((train[:, None] - train[None, :]) ** 2, axis=-1) / 0.5**2)
        covariance += 0.01 * np.eye(len(reps))
        by_candidate = dict(zip(candidates["samples"], candidates["values"], strict=True))
        for row in plan["selected"]:
            val = (by_candidate[row["sample_id"]] - center) / scale
            k = np.exp(-0.5 * np.sum((train - val) ** 2, axis=-1) / 0.5**2)
            mean = k @ np.linalg.solve(covariance, target)
            std = np.sqrt(1 - k @ np.linalg.solve(covariance, k))
            delta = target.min() - mean
            z = delta / std
            truth = np.log(delta * norm.cdf(z) + std * norm.pdf(z))
            assert row["log_expected_improvement"] == pytest.approx(truth, abs=1e-7)

        choice, failed = plan["selected"]
        label = {
            k: choice[k] for k in (
                "sample_id", "source_sha256", "task_id", "material_id", "parent_id", "rotation_group",
                "element", "species",
            )
        } | dict(label=1.1, split="train", reference="clean+O", settings_hash="pbe-450")
        request.update(
            additional_batches=[dict(feature_matrix=candidates, labels=[label])],
            feedback=dict(
                plan=plan, expected_plan_sha256=plan["plan_sha256"],
                outcomes=[dict(sample_id=failed["sample_id"], status="failed", reason="scf")],
            ),
        )
        updated = invoke(request)["receipt"]
        assert updated["dataset_version"]["partitions"]["test"] == fit["dataset_version"]["partitions"]["test"]
        assert len(updated["artifact"]["bayesian_reference"]["representatives"]) == 5
        assert updated["matrix"]["feedback"]["failed"] == {failed["sample_id"]: "scf"}
        assert invoke(request)["receipt"]["artifact_sha256"] == updated["artifact_sha256"]
        label["rotation_group"] = "s8"
        assert "acquisition_feedback_source_or_split_mismatch" in invoke(request)["message"]
    finally:
        source.terminate()
        source.wait(timeout=10)


def test_prediction_cache_corruption_and_pool_binding(call, monkeypatch):
    from chem_compute_ml.regression_cache import RegressionCache

    from chem_compute_ml import portable_forest

    cache = RegressionCache()
    monkeypatch.setattr(portable_forest, "_CACHE", cache)
    fit = call(training())["receipt"]
    query = dict(
        operation="predict_grouped_v1", artifact=fit["artifact"],
        expected_sha256=fit["artifact_sha256"], feature_matrix=matrix(10, 4, offset=10),
        page_size=2, cache_policy="use",
    )
    first = call(query)["receipt"]
    assert first["cache_status"] == "miss"
    second = call(dict(query, page_offset=2, expected_pool_sha256=first["page"]["pool_sha256"]))["receipt"]
    assert second["cache_status"] == "hit"
    assert [r["sample_id"] for r in second["predictions"]] == ["s12", "s13"]
    assert "prediction_pool_digest_mismatch" in call(
        dict(query, expected_pool_sha256="0" * 64)
    )["message"]
    key, = cache._reports
    payload, digest, checksum = cache._reports[key]
    cache._reports[key] = payload[:-1], digest, checksum
    repaired = call(query)["receipt"]
    assert repaired == first
    new_input = dict(query, feature_matrix=matrix(10, 4, offset=9))
    with monkeypatch.context() as patch:
        def unexpected(*args, **kwargs):
            pytest.fail("stale pool reached the model")

        patch.setattr(portable_forest, "_score_forest", unexpected)
        failure = call(dict(new_input, expected_pool_sha256=first["page"]["pool_sha256"]))
        assert "prediction_pool_digest_mismatch" in failure["message"]
    changed = call(new_input)["receipt"]
    assert changed["cache_status"] == "miss"
    assert changed["page"]["pool_sha256"] != first["page"]["pool_sha256"]


def test_stale_pool_owner_does_not_block_a_concurrent_valid_prediction(call, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from chem_compute_ml.regression_cache import RegressionCache

    from chem_compute_ml import portable_forest

    fit = call(training())["receipt"]
    query = dict(
        operation="predict_grouped_v1", artifact=fit["artifact"],
        expected_sha256=fit["artifact_sha256"], feature_matrix=matrix(10, 4, offset=10), page_size=2,
    )
    expected = portable_forest.predict(query)
    owner_ready, peer_waiting = Event(), Event()
    score = portable_forest._predict

    class ObservedCache(RegressionCache):
        def _lookup(self, key, policy):
            entry = super()._lookup(key, policy)
            if entry[0] is None and not entry[2]:
                peer_waiting.set()
            return entry

    def wait_on_owner(request, **kwargs):
        if request.expected_pool_sha256 == "0" * 64:
            owner_ready.set()
            assert peer_waiting.wait(5)
        return score(request, **kwargs)

    monkeypatch.setattr(portable_forest, "_predict", wait_on_owner)
    cache = ObservedCache()
    with ThreadPoolExecutor(max_workers=2) as workers:
        rejected = workers.submit(portable_forest.predict, dict(
            query, cache_policy="use", expected_pool_sha256="0" * 64,
        ), cache=cache)
        assert owner_ready.wait(5)
        valid = workers.submit(portable_forest.predict, dict(
            query, cache_policy="use", expected_pool_sha256=expected["page"]["pool_sha256"],
        ), cache=cache)
        with pytest.raises(ValueError, match="prediction_pool_digest_mismatch"):
            rejected.result(timeout=5)
        result = valid.result(timeout=5)
    assert result["predictions"] == expected["predictions"]
    assert result["page"] == expected["page"]


def test_supported_interval_skill_and_changed_result_pin(tmp_path, monkeypatch):
    from itertools import count

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    tool = "ml_train_evaluate_predictions"
    source = start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)})
    sequence = count(2)

    def invoke(request):
        return call_mcp_tool(source, "chem_compute_call_tool", {
            "server": "ml-train", "tool": tool,
            "arguments": {"project_root": str(tmp_path), "request": request},
        }, next(sequence))["result"]

    try:
        initialize_mcp(source)
        assert "ml-train" in call_mcp_tool(
            source, "chem_compute_list_servers", {"compact": True}, next(sequence)
        )["servers"]
        schema = call_mcp_tool(source, "chem_compute_list_tools", {
            "server": "ml-train", "tool": tool, "detail": "full",
        }, next(sequence))
        assert "IntervalContext" in schema["tools"][0]["inputSchema"]["$defs"]
        train = training()
        train.update(leave_out_by=None, folds=2)
        for label in train["labels"][4:7]:
            label["element"] = "Fe"
        fit = invoke(train)["receipt"]
        assert fit["artifact"]["interval_support"]["calibration"] == [["Fe", "O"]]
        replay = skill_example(
            "chem-ml-real-compute-runbook", tool, case="supported-intervals"
        )["request"]
        context = replay["interval_contexts"]["candidate-1"]
        replay.update(
            artifact=fit["artifact"], expected_sha256=fit["artifact_sha256"],
            feature_matrix=matrix(10, 3, offset=10), page_size=2,
            interval_contexts=dict(s10=context, s11=dict(context, element="Cu")),
        )
        first = invoke(replay)["receipt"]
        supported, withheld = first["predictions"]
        assert supported["interval_evidence"]["status"] == "empirical_radius"
        assert supported["upper"] - supported["lower"] == pytest.approx(2 * fit["calibration"]["radius"])
        assert withheld["interval_evidence"]["status"] == "withheld"
        assert "element_species_absent_from_train" in withheld["interval_evidence"]["reasons"]
        assert "lower" not in withheld
        continuation = dict(
            replay, page_offset=2, expected_pool_sha256=first["page"]["pool_sha256"],
            expected_prediction_sha256=first["page"]["prediction_sha256"],
        )
        changed = dict(continuation, interval_contexts={"s10": dict(context, reference="other")})
        assert "prediction_records_digest_mismatch" in invoke(changed)["message"]
        tail = invoke(continuation)["receipt"]["predictions"]
        assert tail[0]["interval_evidence"]["reasons"] == ["missing_candidate_context"]
    finally:
        source.terminate()
        source.wait(timeout=10)


def test_conformal_rank_uses_decimal_boundary():
    from chem_compute_ml.split_calibration import intervals

    calibration = [
        dict(split="calibration", group=i, element="Fe", prediction=0.0, label=float(i))
        for i in range(1, 100)
    ]
    test = dict(split="test", group=100, element="Ni", species="O", prediction=0.0, label=14.0)
    calibrated = intervals([*calibration, test], 0.14)
    assert calibrated["radius"] == 14.0
    assert calibrated["group_coverage"] == 1


def test_pareto_skill_example_through_source_stdio(tmp_path, monkeypatch):
    from importlib.util import find_spec
    from itertools import count

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    example = skill_example(
        "chem-ml-real-compute-runbook", "ml_train_evaluate_predictions", case="pareto-acquisition"
    )
    source = start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)})
    sequence = count(2)

    def invoke(request):
        return call_mcp_tool(source, "chem_compute_call_tool", {
            "server": "ml-train", "tool": "ml_train_evaluate_predictions",
            "arguments": dict(project_root=str(tmp_path), request=request),
        }, next(sequence))

    try:
        initialize_mcp(source)
        assert "ml-train" in call_mcp_tool(
            source, "chem_compute_list_servers", {"compact": True}, next(sequence)
        )["servers"]
        schema = call_mcp_tool(source, "chem_compute_list_tools", dict(
            server="ml-train", tool="ml_train_evaluate_predictions", detail="full"
        ), next(sequence))
        input_schema = schema["tools"][0]["inputSchema"]
        assert "model_family" in str(input_schema["properties"]["request"])
        assert "selection_mode" in input_schema["$defs"]["Acquisition"]["properties"]
        boosted = skill_example(
            "chem-ml-real-compute-runbook", "ml_train_evaluate_predictions", case="boosted-matrix"
        )["request"]
        trained_fixture = training()
        boosted.update(feature_matrix=trained_fixture["feature_matrix"], labels=trained_fixture["labels"])
        optional = invoke(boosted)["result"]
        if find_spec("xgboost") is not None:
            assert optional["receipt"]["model_family"] == "xgboost"
            assert optional["receipt"]["calibration"]["status"] == "empirical"
        else:
            assert "model_family_unavailable:xgboost" in optional["message"]
        artifact = invoke(training())["result"]["receipt"]
        pool = matrix(10, 3, offset=10)
        request = example["request"]
        request.update(
            artifact=artifact["artifact"], expected_sha256=artifact["artifact_sha256"],
            feature_matrix=pool,
        )
        request["acquisition"]["rows"] = [
            dict(sample_id=key, parent_id=key, rotation_group=key, material_id=key,
                 cost=1, element="Fe", species="O")
            for key in pool["samples"]
        ]
        original = deepcopy(request["acquisition"]["objectives"])
        request["acquisition"]["objectives"] = {"prediction": "minimize"}
        assert "acquisition_pareto_requires_two_objectives" in invoke(request)["result"]["message"]
        request["acquisition"]["objectives"] = original
        result = invoke(request)["result"]["receipt"]["acquisition"]
        assert result["selection_mode"] == "pareto"
        assert len(result["selected"]) == 2
        repeat = invoke(dict(request, compact=True))["result"]["receipt"]
        assert repeat["acquisition"] == result
        assert "predictions" not in repeat
        shap_example = skill_example(
            "chem-ml-real-compute-runbook", "ml_train_evaluate_predictions", case="tree-shap"
        )["request"]
        shap_example["regression"] = training()
        shap_example["local_sample_ids"] = []
        assert "tree_shap_requires_local_sample_ids" in invoke(shap_example)["result"]["message"]
        shap_example["local_sample_ids"] = ["s0"]
        shap_example["show_cache_status"] = True
        explanation = invoke(shap_example)["result"]
        if find_spec("shap") is None:
            assert "tree_shap_dependency_unavailable" in explanation["message"]
        else:
            assert "receipt" in explanation, explanation.get("message", repr(explanation))
            (row,) = explanation["receipt"]["local"]
            assert row["method"] == "tree_shap" and row["sample_id"] == "s0"
            assert abs(row["additivity_residual"]) <= row["additivity_tolerance"]
            first = explanation["receipt"]
            groups = first["group_errors"]
            assert groups["unit"] == first["target"]["unit"]
            assert groups["page"]["returned"] == groups["page"]["next_offset"] == 2
            assert first["budget"]["tree_shap_work"] > 0
            warmed = invoke(shap_example)["result"]["receipt"]
            assert warmed["cache_status"] == "hit" and warmed["local"] == [row]
            second = invoke(dict(
                shap_example, group_error_offset=groups["page"]["next_offset"],
                expected_analysis_sha256=first["analysis_sha256"],
            ))["result"]["receipt"]
            assert second["cache_status"] == "hit"
            assert {r["group"] for r in groups["records"]}.isdisjoint(
                r["group"] for r in second["group_errors"]["records"]
            )
            limited = dict(shap_example, max_work=first["budget"]["estimated_work"] - 1)
            assert "explanation_shap_budget_exceeded" in invoke(limited)["result"]["message"]
            fallback = invoke(dict(limited, local_attribution="tree_path"))["result"]["receipt"]
            assert fallback["local"][0]["prediction"] == row["prediction"]
            assert fallback["group_errors"] == groups
    finally:
        source.terminate()
        source.wait(timeout=10)


def test_joint_support_within_marginal_ranges():
    from types import SimpleNamespace

    from chem_compute_ml.feature_domain import feature_support, fit_feature_domain

    rows = [SimpleNamespace(values=[i, i], parent_id=str(i), split="train") for i in range(6)]
    model = fit_feature_domain(rows)
    report = [{"outside_features": []}, {"outside_features": []}]
    feature_support(model, [[2.5, 2.5], [0, 5]], report)
    assert [r["status"] for r in report] == ["inside", "outside"]


@pytest.mark.parametrize("field", ["reference", "settings_hash", "task_id"])
def test_binding(call, field):
    req = training()
    req["labels"][1][field] = "other"
    assert call(req)["status"] == "BLOCK"


@pytest.mark.parametrize("kind", ["dft", "electronic_structure", "mlp", "mkm"])
def test_matrix_label_provenance_survives_training_and_reload(call, kind):
    request = training()
    for label in request["labels"]:
        label["label_evidence"] = dict(
            kind=kind, method="study-reference", unit="eV",
            artifact_sha256="a" * 64, observation_id=label["sample_id"],
        )
    receipt = call(request)["receipt"]
    lineage = receipt["label_provenance"]
    assert lineage["kind"] == kind and lineage["observations"] == 9
    assert lineage["source_verified"] is False
    query = dict(operation="predict_grouped_v1", artifact=receipt["artifact"],
                 expected_sha256=receipt["artifact_sha256"], feature_matrix=matrix(20, 2))
    replay = call(query)
    assert replay["status"] == "ok", replay
    assert replay["receipt"]["training_label_provenance"] == lineage
    bad = deepcopy(request)
    bad["labels"][-1]["label_evidence"]["observation_id"] = "s0"
    assert "duplicate_label_observation" in call(bad)["message"]
    bad["labels"][-1]["label_evidence"]["unit"] = "kJ/mol"
    assert "mixed_label_provenance_or_target_unit" in call(bad)["message"]
    bad["labels"][-1].pop("label_evidence")
    assert "incomplete_label_provenance" in call(bad)["message"]


def screening_request(call):
    receipt = call(training())["receipt"]
    m = matrix(10, 6)
    rows = []
    for i, src in enumerate(m["provenance"]):
        key = src["id"]
        rows.append(
            dict(
                sample_id=key,
                source_sha256=src["source_sha256"],
                task_id=src["task_id"],
                comparison_group=str(i // 3),
                composition="FeO",
                element="Fe",
                species="O",
                parent_id=key,
                material_id=key,
                rotation_group=key,
                reference="clean+O",
                settings_hash="pbe-450",
                valid=True,
                dft_ev=[0, 0.005, 0.1][i % 3],
                converged=True,
            )
        )
    return dict(
        operation="predict_grouped_v1",
        artifact=receipt["artifact"],
        expected_sha256=receipt["artifact_sha256"],
        feature_matrix=m,
        screen=dict(rows=rows, k=1, degeneracy_ev=0.01, validity_rule="intact"),
    )


def test_screen_chain(call):
    req = screening_request(call)
    result = call(req)["receipt"]
    assert len(result["screens"]) == 2
    mixed = deepcopy(req)
    mixed["screen"]["rows"][0]["species"] = "other"
    assert call(mixed)["status"] == "BLOCK"
    assert result["observed_strata"][0]["mean_width"] == pytest.approx(
        2 * result["calibration"]["radius"]
    )
    req.pop("feature_matrix")
    req["feature_matrices"] = [matrix(10, 3), matrix(13, 3)]
    assert call(req)["receipt"]["predictions"] == result["predictions"]
    duplicate = deepcopy(req)
    duplicate["feature_matrices"][1] = matrix(10, 3)
    assert call(duplicate)["status"] == "BLOCK"
    blocked = deepcopy(req)
    blocked["feature_matrices"][1]["ml_export"]["status"] = "blocked"
    assert call(blocked)["status"] == "BLOCK"
    for screen in result["screens"]:
        assert len(screen["target_ids"]) == 2
        assert screen["top_k_recall"] == 1
        assert screen["false_elimination_rate"] == 0
        assert screen["independent_groups"] == 3
    req["compact"] = True
    summary = call(req)["receipt"]
    assert summary["input_links_sha256"] == result["input_links_sha256"]
    assert "input_links" not in summary and "domain" not in summary
    assert summary["domain_summary"]["outside_count"] == 6
    assert summary["screens"] == result["screens"] and "predictions" not in summary
    for field, value in [
        ("parent_id", "s0"),
        ("task_id", "job99"),
        ("reference", "other"),
        ("settings_hash", "other"),
        ("converged", False),
    ]:
        bad = deepcopy(req)
        bad["screen"]["rows"][0][field] = value
        assert call(bad)["status"] == "BLOCK"


def test_screen_rejects_reused_or_mismatched_reference_observation(call):
    train = training()
    label_source = "a" * 64
    for row in train["labels"]:
        row["label_evidence"] = dict(
            kind="dft", method="PBE", unit="eV",
            artifact_sha256=label_source, observation_id=row["sample_id"],
        )
    fit = call(train)["receipt"]
    screen = screening_request(call)
    screen.update(artifact=fit["artifact"], expected_sha256=fit["artifact_sha256"])
    assert "screen_missing_label_evidence:s10" in call(screen)["message"]
    for row in screen["screen"]["rows"]:
        row["label_evidence"] = dict(
            kind="dft", method="PBE", unit="eV",
            artifact_sha256=label_source, observation_id=row["sample_id"],
        )
    first, second, *_ = screen["screen"]["rows"]
    first["label_evidence"]["observation_id"] = "s8"
    assert "screen_label_observation_reused:s10" in call(screen)["message"]
    first["label_evidence"]["observation_id"] = second["sample_id"]
    assert "screen_label_observation_reused:s11" in call(screen)["message"]
    first["label_evidence"]["observation_id"] = first["sample_id"]
    first["label_evidence"]["unit"] = "kJ/mol"
    assert "screen_label_evidence_mismatch:s10" in call(screen)["message"]
    first["label_evidence"]["unit"] = "eV"
    result = call(screen)["receipt"]
    assert len(result["screens"]) == 2
    assert result["generalization_verified"] is False
    first_page = call(dict(screen, page_size=3))["receipt"]["page"]
    followup = dict(
        screen, page_size=3, page_offset=3,
        expected_prediction_sha256=first_page["prediction_sha256"],
        expected_analysis_sha256=first_page["analysis_sha256"],
    )
    assert call(followup)["status"] == "ok"
    first["dft_ev"] += 0.01
    assert "prediction_analysis_digest_mismatch" in call(followup)["message"]


def test_sampled_chain(call):
    req = screening_request(call)
    req["feature_matrix"] = matrix(10, 6, 10)
    plan = req["screen"]
    plan["draw"] = dict(seed=3, rejected_per_stratum=2)
    for row in plan["rows"]:
        row.update(comparison_group="same", valid=None, dft_ev=None)
    pending = call(req)["receipt"]["screens"][0]
    assert pending["false_elimination_rate"] is None
    assert len(pending["draw"]) == 2
    kept = pending["kept_ids"]
    for row in plan["rows"]:
        if row["sample_id"] in kept:
            row["valid"] = True
    assert "kept_only_no_rejected_validation" in call(req)["receipt"]["screens"][0]["limitations"]
    for i, item in enumerate(pending["draw"]):
        next(r for r in plan["rows"] if r["sample_id"] == item["candidate_id"])["valid"] = bool(i)
    result = call(req)["receipt"]["screens"][0]
    missed = (6 - len(kept)) / 2
    assert result["false_elimination_rate"] == pytest.approx(missed / (len(kept) + missed))
    assert result["standard_error"] > 0 and result["top_k_recall"] is None
    assert result["validated_groups"] == len(kept) + 2
    ci = result["false_elimination_interval"]
    assert ci["lower"] == pytest.approx(1 / (len(kept) + 1))
    assert ci["upper"] == pytest.approx((2 * missed - 1) / 5)
    assert not result["generalization_verified"]
