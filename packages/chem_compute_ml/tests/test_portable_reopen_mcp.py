"""Reopen actual fitted tree receipts through the public prediction route."""

from copy import deepcopy
from pathlib import Path

import pytest
from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.matrix_regression import digest
from packages.chem_compute_ml.tests.test_acquisition_continuation import workflow as workflow
from packages.chem_compute_ml.tests.test_acquisition_round_budget import Invoke, training

Workflow = tuple[Path, Invoke, Invoke, Invoke]


def _training() -> JsonDict:
    source = training()
    rows = []
    for i, label in enumerate(source["labels"]):
        row = dict(label, values=[1.0, float(i), float(i % 2)], label=float(i + 3 * (i % 2)))
        row["label_evidence"] = dict(
            kind="dft", method="synthetic-PBE", unit="eV", artifact_sha256=digest(i), observation_id=f"obs.{i}",
        )
        rows.append(row)
    columns = [dict(name=name, unit="1", source="synthetic") for name in ("constant", "index", "odd")]
    return dict(
        operation="grouped_regression_v1", rows=rows, features=columns, target=source["target"],
        select_k=2, leave_out_by="element", coverage=0.75, seed=7, trees=12, export_model=True,
    )


def _query(receipt: JsonDict) -> JsonDict:
    return dict(
        operation="predict_grouped_v1", expected_sha256=receipt["artifact_sha256"], artifact=receipt["artifact"],
        expected_dataset_sha256=receipt["dataset_version"]["sha256"], features=receipt["request"]["features"],
        candidates=[dict(sample_id="near", values=[1.0, 1.50000001, 1.0]),
                    dict(sample_id="far", values=[1.0, 32.0, 0.0])],
        local_sample_ids=["far", "near"], interval_policy="supported_only",
        interval_contexts={key: dict(element="Cu", species="O", reference="clean+O", settings_hash="pbe-450")
                           for key in ("near", "far")},
    )


def test_forest_local_replay_matches_independent_paths(workflow: Workflow) -> None:
    _, ml, _, _ = workflow
    request = _training()
    fit = ml(request)
    assert "receipt" in fit, str(fit)[:500]
    receipt = fit["receipt"]
    query = _query(receipt)
    result = ml(query)
    assert "receipt" in result, str(result)[:850]
    report = result["receipt"]
    contexts = report["local_model_context"]
    assert contexts["training_request_sha256"] == receipt["request_sha256"]
    assert contexts["dataset_sha256"] == query["expected_dataset_sha256"]
    assert contexts["label_context"] == receipt["artifact"]["label_context"]
    assert report["training_label_provenance"]["method"] == "synthetic-PBE"
    assert [r["sample_id"] for r in report["local_attribution"]] == ["far", "near"]
    first, second = report["local_attribution"]
    assert first["domain"]["status"] == "outside" and second["domain"]["status"] == "inside"
    assert second["held_out_category"] == "Cu"
    assert first["interval_evidence"]["status"] == second["interval_evidence"]["status"] == "withheld"
    _check_paths(request, query, report, contexts["selected_features"])
    paged = ml(dict(query, page_size=1, compact=True))["receipt"]
    assert paged["local_attribution"] == report["local_attribution"]
    for ids in (["near", "near"], ["missing"]):
        assert "invalid_local_prediction_sample_ids" in ml(dict(query, local_sample_ids=ids))["message"]
    wrong = deepcopy(query)
    wrong["artifact"]["selected_features"] = ["constant"]
    wrong["expected_sha256"] = digest(wrong["artifact"])
    assert "forest_split_outside_selected_features" in ml(wrong)["message"]
    wrong = deepcopy(query)
    wrong["features"][1]["unit"] = "eV"
    assert "preprocessing_mismatch" in ml(wrong)["message"]


def _check_paths(request: JsonDict, query: JsonDict, report: JsonDict, selected: list[str]) -> None:
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor

    names = [f["name"] for f in request["features"]]
    assert set(selected) == {"index", "odd"}
    fit = [row for row in request["rows"] if row["split"] == "train"]
    cols = [names.index(key) for key in selected]
    ref = RandomForestRegressor(n_estimators=request["trees"], random_state=request["seed"], n_jobs=1)
    ref.fit(np.array([row["values"] for row in fit])[:, cols], [row["label"] for row in fit])
    rows = {row["sample_id"]: row["values"] for row in query["candidates"]}
    for item in report["local_attribution"]:
        x = np.array([rows[item["sample_id"]]])[:, cols]
        expected = dict.fromkeys(names, 0.0)
        roots = []
        for estimator in ref.estimators_:
            path = estimator.decision_path(x).indices
            outputs = estimator.tree_.value[path, 0, 0]
            roots.append(outputs[0])
            for i, delta in zip(path[:-1], np.diff(outputs), strict=True):
                expected[selected[estimator.tree_.feature[i]]] += delta / request["trees"]
        assert item["method"] == "tree_path"
        assert item["feature_values"] == dict(zip(names, rows[item["sample_id"]], strict=True))
        assert item["baseline"] == pytest.approx(np.mean(roots))
        assert item["contributions"] == pytest.approx(expected)
        assert item["reconstructed"] == pytest.approx(ref.predict(x)[0])
        assert abs(item["additivity_residual"]) <= item["additivity_tolerance"]
