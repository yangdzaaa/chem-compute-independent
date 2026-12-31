"""An underpowered interval must not erase point evidence for new chemistry."""

from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from statistics import fmean, median

import pytest
from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.matrix_regression import digest
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_ml.tests.test_feature_explanation import regression
from packages.chem_compute_ml.tests.test_portable_reopen_mcp import _server


def _transfer() -> JsonDict:
    build: Callable[[], JsonDict] = regression
    batch = build()
    batch.update(coverage=0.95, select_k=1)
    batch["features"][0]["name"] = "d_center"
    batch["features"][1]["name"] = "correlated_proxy"
    for row in batch["rows"]:
        if row["split"] == "test":
            row["element"] = "Cu"
            row["label"] = 6 - row["label"]  # reverse the slope on a new element
            row["values"][2] = 400.0  # unselected nuisance, outside training
        if row["split"] == "calibration":
            row["element"] = "Cu"
    return batch


def test_held_element_explanation_without_calibration_radius(tmp_path: Path) -> None:
    request = skill_example(
        "chem-ml-real-compute-runbook", "ml_train_evaluate_predictions", case="grouped-explanation",
    )["request"]
    batch = _transfer()
    request.update(
        regression=batch, scope="independent_test", permutation_repeats=0, bootstrap_repeats=0,
        source_kind="synthetic", ablate=False, local_sample_ids=["test-00-CO"],
    )
    with _server(tmp_path) as ml:
        def explain(receipt: JsonDict) -> JsonDict:
            return ml(dict(request, regression_receipt=receipt, expected_regression_receipt_sha256=digest(receipt)))

        fit = ml(batch)["receipt"]
        assert fit["calibration"] == dict(status="insufficient_calibration_groups", calibration_groups=6)
        assert "artifact" not in fit and len(fit["selected_features"]) == 1
        tests = fit["test_predictions"]
        assert len(tests) == 24 and all("lower" not in r and "upper" not in r for r in tests)
        assert all(r["unseen_training_element"] and "noise" in r["outside_features"] for r in tests)
        center = median(row["label"] for row in batch["rows"] if row["split"] == "train")
        assert sum(item["rows"] for item in fit["test_transfer"]) == 24
        assert fit["test_transfer"] == [dict(
            unseen_training_element=True, outside_selected_marginals=False, rows=24,
            **fit["test_group_validation"],
        )]
        for item in fit["test_transfer"]:
            assert item["unseen_training_element"]
            subset = [r for r in tests if bool(r["outside_selected_features"]) == item["outside_selected_marginals"]]
            groups = {row["group"] for row in subset}
            assert len(subset) == item["rows"] and len(groups) == item["groups"]
            for metric, baseline in (("group_mae", False), ("baseline_group_mae", True)):
                expected = fmean(
                    fmean(abs(r["label"] - (center if baseline else r["prediction"]))
                          for r in subset if r["group"] == group)
                    for group in groups
                )
                assert item[metric] == pytest.approx(expected)

        result = explain(fit)
        assert "receipt" in result, str(result)[:500]
        report = result["receipt"]
        evidence = report["scope_evidence"]
        assert evidence["reference_prediction_rows_checked"] == 24
        assert evidence["reference_prediction_status"] == "matched"
        assert report["local"][0]["outside_selected_features"] == tests[0]["outside_selected_features"]
        test = fit["test_group_validation"]
        assert test["group_mae"] > test["baseline_group_mae"]
        assert test["group_mae"] == pytest.approx(report["metrics"]["model"]["group_mae"])
        assert test["baseline_group_mae"] == pytest.approx(report["metrics"]["training_median"]["group_mae"])

        changed = deepcopy(fit)
        changed["test_predictions"][0]["prediction"] += 1
        assert "reference_prediction_drift" in explain(changed)["message"]
        del changed["test_predictions"]
        assert "incomplete_reference_test_predictions" in explain(changed)["message"]
        del changed["test_transfer"]  # old, no model export or point records
        legacy = explain(changed)["receipt"]["scope_evidence"]
        assert legacy["reference_prediction_rows_checked"] == 0
        assert legacy["reference_prediction_status"] == "unavailable"

        # Isolate one extrapolating site. Sibling rows still belong to the
        # same parent; per-bin counts cannot be added as independent groups.
        far = deepcopy(batch)
        far.update(coverage=0.8)
        far["rows"][-1].update(values=[3.0, -6.0, 400.0, 1.0], label=-9.0)
        calibrated = ml(far)["receipt"]
        assert "test_predictions" not in calibrated
        assert calibrated["calibration"]["tests"][-1]["outside_selected_features"] == fit["selected_features"]
        inside, outside = calibrated["test_transfer"]
        assert inside["groups"] == 12 and inside["rows"] == 23
        assert outside["groups"] == outside["rows"] == 1
        assert outside["status"] == "single_group_descriptive_only"
        assert calibrated["test_group_validation"]["groups"] == 12
