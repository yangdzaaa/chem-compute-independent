"""The numeric and provenance checks must run at the public selection boundary."""

from copy import deepcopy
from random import Random
from statistics import pstdev

import numpy as np
import pytest
from chem_compute_ml.grouped_regression import GroupedRegression
from chem_compute_ml.matrix_regression import digest
from chem_compute_ml.regression_acquisition import AcquisitionFeedback
from chem_compute_ml.split_calibration import calibrate
from packages.chem_compute_ml.tests.test_grouped_regression import batch
from packages.chem_compute_ml.tests.test_regression_chain import (
    call as call,
)
from packages.chem_compute_ml.tests.test_regression_chain import matrix, screening_request, training
from packages.chem_compute_ml.tests.test_sparse_multiobjective import panel as panel
from packages.chem_compute_ml.tests.test_split_calibration import plan

from chem_compute_ml import portable_forest


@pytest.mark.parametrize("field", ["sample_id", "parent_id", "material_id", "rotation_group", "model_ref"])
def test_calibration_key_is_checked_before_normalization(field):
    data = plan()
    data["rows"][0][field] += " "
    with pytest.raises(ValueError, match="identifier"):
        calibrate(data)
    assert calibrate(plan())["models"][0]["radius"] == 3


def test_grouped_training_keys_are_stricter_than_unbound_preview_names():
    data = batch()
    assert GroupedRegression.model_validate(data).candidates[0].sample_id == "unknown"
    for bad in ("0\n", "unknown", "N/A"):
        data["rows"][0]["sample_id"] = bad
        with pytest.raises(ValueError, match="identifier"):
            GroupedRegression.model_validate(data)


@pytest.mark.parametrize("field", ["task_id", "material_id", "parent_id", "rotation_group", "observation_id"])
def test_sparse_join_does_not_strip_identity_before_binding(panel, call, field):
    row = panel["subjects"][0]
    if field == "observation_id":
        row = panel["layers"][0]["observations"][0]["label_evidence"]
    row[field] += "\n"
    assert "invalid_group_identity" in call(panel)["message"]


def test_matrix_label_task_id_is_not_trimmed_to_match_provenance(call):
    query = training()
    query["labels"][0]["task_id"] = query["feature_matrix"]["provenance"][0]["task_id"] + "\n"
    assert "identifier" in call(query)["message"]


@pytest.mark.parametrize("values", [
    [0.1] * 13,
    [-1e10 + x for x in (0, 1, -1, 0)],
    [1e8 + x for x in (0, 0, 1, 3)],
    [1e-190, -1e-190],
    [1e190, -1e190],
    [0.0],
])
def test_spread_matches_independent_population_statistic(values):
    forest = [[[-1, -1, -2, -2.0, v]] for v in values]
    x = np.zeros((3, 1))
    plain, omitted = portable_forest._score_forest(forest, x, 0)
    scored, std = portable_forest._score_forest(forest, x, 2)
    assert omitted is None
    np.testing.assert_array_equal(plain, scored)
    assert std.shape == (2,)
    np.testing.assert_allclose(std, pstdev(values), rtol=2e-15, atol=0)


def test_spread_exact_half_and_coarse_rows_across_blocks():
    # 256 trees and 4,097 candidates cross the vote-buffer boundary. The
    # coarser grid rows still receive means, but no extra uncertainties.
    leaves = [0.0, 1.0] * 128
    Random(482).shuffle(leaves)
    forest = [[[1, 2, 0, 0.5, 0.0], [-1, -1, -2, -2.0, y], [-1, -1, -2, -2.0, 3.0]]
              for y in leaves]
    values = np.zeros((8194, 1), dtype=np.float32)
    values[4097:] = 1
    means, std = portable_forest._score_forest(forest, values, 4097)
    np.testing.assert_array_equal(means[:4097], 0.5)
    np.testing.assert_array_equal(means[4097:], 3)
    assert std.shape == (4097,)
    np.testing.assert_array_equal(std, 0.5)
    with pytest.raises(ValueError, match="spread_rows"):
        portable_forest._score_forest(forest, values, len(values) + 1)


def test_zero_ceiling_invariant_under_energy_shift(call):
    model = call(training())["receipt"]["artifact"]
    m = matrix(10, 5, offset=10)
    rows = [dict(sample_id=k, parent_id=k, rotation_group=k, material_id=k, cost=1,
                 element="Fe", species="O") for k in m["samples"]]
    acquisition = dict(
        rows=rows, count=5, budget=5, cost_unit="job", diversity_weight=0, outside="explore",
        constraints={"max_tree_std": 0},
    )
    reference = None
    for shift in (0, 1e8, -1e10):
        art = deepcopy(model)
        for tree in art["trees"]:
            for node in tree:
                node[-1] += shift
        reply = call(dict(
            operation="predict_grouped_v1", artifact=art, expected_sha256=digest(art),
            feature_matrix=m, acquisition=acquisition,
        ))["receipt"]
        stats = [p["tree_std"] for p in reply["predictions"]]
        if reference is None:
            reference = stats
            assert 0 < stats.count(0) < len(stats)
        np.testing.assert_allclose(stats, reference, rtol=2e-15, atol=0)
        plan = reply["acquisition"]
        assert plan["cost"] == reference.count(0)
        assert {row["sample_id"] for row in plan["selected"]} == {
            k for k, s in zip(m["samples"], reference, strict=True) if s == 0
        }


def test_screen_group_limit_checked_before_inference(call, monkeypatch):
    request = screening_request(call)
    request["screen"]["k"] = 4  # Each of the two compositions has only three records.
    monkeypatch.setattr(portable_forest, "_score_forest", lambda *args: pytest.fail("scored"))
    assert "incomparable_screen_group" in call(request)["message"]


@pytest.mark.parametrize("bad", ["?", "N/A", "s0 ", "s\n0"])
def test_ids_do_not_normalize_during_feedback_or_scoring(call, panel, bad):
    fit = call(panel)["receipt"]
    high = fit["layers"]["high"]
    req = dict(operation="predict_grouped_v1", artifact=high["artifact"],
               expected_sha256=high["artifact_sha256"], features=fit["features"],
               candidates=[dict(sample_id=bad, values=[.82])])
    assert call(req)["status"] == "BLOCK"
    req["candidates"][0]["sample_id"] = "Na"
    assert call(req)["receipt"]["predictions"][0]["sample_id"] == "Na"
    panel["layers"][0]["observations"][0]["sample_id"] = bad
    assert call(panel)["status"] == "BLOCK"
    with pytest.raises(ValueError, match="identifier"):
        AcquisitionFeedback.model_validate(dict(
            plan={"method": "fixture"}, expected_plan_sha256="0" * 64,
            outcomes=[dict(sample_id=bad, status="running")],
        ))


def test_sparse_model_binds_final_seen_set_without_losing_held_families(panel, call):
    panel["subjects"][4]["split"] = "test"
    panel["subjects"][2]["parent_id"] = panel["subjects"][0]["parent_id"]
    fitted = call(panel)["receipt"]
    model = fitted["layers"]["high"]["artifact"]
    assert {"s2", "s4"} <= set(model["seen"]["sample_id"])
    query = dict(operation="predict_grouped_v1", artifact=model, expected_sha256=digest(model),
                 features=fitted["features"], candidates=[dict(sample_id="甲", values=[.82])])
    assert call(query)["receipt"]["group_scope_status"] == "matched"
    model["seen"]["sample_id"].remove("s2")
    query["expected_sha256"] = digest(model)
    assert "group_scope_mismatch" in call(query)["message"]
