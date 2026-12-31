"""Small-group extrapolation and selection with staggered responses."""

from copy import deepcopy

import pytest
from chem_compute_ml.matrix_regression import digest
from chem_compute_ml.multiobjective_regression import fit_multiobjective, predict_multiobjective
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_ml.tests.test_regression_chain import matrix, training


def _request(case):
    return skill_example("chem-ml-real-compute-runbook", "ml_train_evaluate_predictions", case=case)["request"]


def _inputs(*, small=True):
    fit = _request("multiobjective-fit")
    energy = training()
    energy["target"]["name"] = "energy"
    if small:
        energy.update(folds=2, leave_out_by=None)
        for label in energy["labels"][:4]:
            label["parent_id"] = label["element"]
    charge = deepcopy(energy)
    charge["target"] = dict(name="charge_transfer", unit="1", source="fixture population")
    for row in charge["labels"]:
        row.update(label=(row["label"] + 1.0) / 10, reference="fixture", settings_hash="charge")
    fit["targets"] = [energy, charge]
    return fit


def _selection(fitted, start=10, offset=10):
    query = _request("multiobjective-selection")
    query.update(
        feature_matrix=matrix(start, 5, offset=offset), bundle=fitted["bundle"],
        expected_bundle_sha256=fitted["bundle_sha256"], compact=False,
    )
    query["selection"].pop("front_verification")
    query["selection"]["rows"] = [
        dict(sample_id=key, material_id=key, parent_id=key, rotation_group=key,
             element="Fe", species="O", cost=2)
        for key in query["feature_matrix"]["samples"]
    ]
    return query


def test_two_training_groups_keep_unverified_domain_and_allow_explicit_exploration():
    fitted = fit_multiobjective(_inputs())
    for item in fitted["bundle"]["models"].values():
        domain = item["artifact"]["feature_domain"]
        assert domain == {"status": "insufficient_training_groups", "groups": 2}
    query = _selection(fitted)
    query["selection"].update(outside="exclude")
    excluded = predict_multiobjective(query)["plan"]
    assert not excluded["selected"]
    assert excluded["excluded"] == {"outside_or_unverified": 5}
    query["selection"].update(outside="explore", include_cost_in_front=True, front_mode="summary")
    receipt = predict_multiobjective(query)
    plan = receipt["plan"]
    assert len(plan["selected"]) == 2
    assert plan["cost"] <= query["selection"]["budget"]
    assert {row["domain"] for row in plan["selected"]} <= {"outside", "unverified"}
    assert any(row["on_pareto_front"] for row in receipt["candidates"])
    assert plan["plan_sha256"] == digest({k: v for k, v in plan.items() if k != "plan_sha256"})
    with pytest.raises(ValueError, match="multiobjective_prediction_plan_mismatch"):
        predict_multiobjective(dict(query, expected_plan_sha256=excluded["plan_sha256"]))
    with pytest.raises(ValueError, match="multiobjective_page_offset_out_of_range"):
        predict_multiobjective(dict(query, page_offset=5))


def test_staggered_labels_use_joint_train_bounds_and_target_proofs():
    fit = _inputs(small=False)
    initial = fit_multiobjective(fit)
    query = _selection(initial, offset=0)
    plan = predict_multiobjective(query)["plan"]
    new, pending = plan["selected"]
    charge = fit["targets"][1]
    identity = {key: new[key] for key in ("sample_id", "source_sha256", "task_id", "material_id",
                                        "parent_id", "rotation_group")}
    label = charge["labels"][0] | identity | {"label": 0.3}
    charge["additional_batches"] = [dict(feature_matrix=query["feature_matrix"], labels=[label])]
    fit["feedback"] = dict(
        plan=plan, expected_plan_sha256=plan["plan_sha256"], new_batches={"charge_transfer": 1},
        outcomes={"energy": [dict(sample_id=row["sample_id"], status="failed", reason="interrupted")
                             for row in (new, pending)]},
    )
    updated = fit_multiobjective(fit)
    assert updated["bundle"]["holdout_sha256"] == initial["bundle"]["holdout_sha256"]
    assert updated["feedback_coverage"]["completed_targets_per_candidate"] == {"0": 1, "1": 1}
    for change, reason in [
        ({"outcomes": {}}, "multiobjective_feedback_missing_target_status"),
        ({"new_batches": {"charge_transfer": -1}}, "multiobjective_invalid_target_feedback"),
    ]:
        with pytest.raises(ValueError, match=reason):
            fit_multiobjective(fit | {"feedback": fit["feedback"] | change})
    next_query = _selection(updated, start=20, offset=20)
    next_query["selection"]["diversity_weight"] = 1
    next_plan = predict_multiobjective(next_query)["plan"]
    assert next_plan["diversity_scaling"] == "pooled_training_range_v1"
    for field in ("dataset_sha256", "parent_request_sha256"):
        proofs = {key: values[field] for key, values in next_plan["targets"].items()}
        assert next_plan[field] == digest(proofs)
        assert len(set(proofs.values())) == 2

    def value(request, row):
        pool = request["feature_matrix"]
        return pool["values"][pool["samples"].index(row["sample_id"])][0]

    first, second = next_plan["selected"]
    # Only the first column varies. The calibration and test values never
    # determine the range. Only the first target alphabetically has new labels.
    width = value(query, new) - 1
    distance = abs(value(next_query, first) - value(next_query, second)) / width
    assert second["acquisition_score"] == pytest.approx(distance / (1 + distance))
    assert first["domain"] in ("outside", "inside")
    with pytest.raises(ValueError, match="multiobjective_feedback_plan_mismatch"):
        fit_multiobjective(fit | {"feedback": fit["feedback"] | {"expected_plan_sha256": "a" * 64}})


def test_joint_feedback_checks_the_whole_plan_before_projecting_targets():
    fit = _inputs(small=False)
    plan = predict_multiobjective(_selection(fit_multiobjective(fit), offset=0))["plan"]
    assert len(plan["selected"]) == 2
    outcomes = {
        name: [dict(sample_id=row["sample_id"], status="failed", reason="interrupted")
               for row in plan["selected"]]
        for name in plan["targets"]
    }

    def replay(changed):
        body = deepcopy(changed)
        body.pop("plan_sha256")
        checksum = digest(body)
        feedback = dict(plan=dict(body, plan_sha256=checksum), expected_plan_sha256=checksum, outcomes=outcomes)
        return fit_multiobjective(fit | {"feedback": feedback})

    assert replay(plan)["feedback_coverage"]["completed_targets_per_candidate"] == {"0": 2}
    for patch in (
        {"cost": plan["cost"] + 1}, {"cost_unit": "different"},
        {"selection_shortfall": -1}, {"selection_shortfall": False},
        {"parameters": dict(plan["parameters"], count=1)},
        {"parameters": dict(plan["parameters"], budget=plan["cost"] - 1)},
        {"parameters": dict(plan["parameters"], max_cost=0)},
        {"parameters": dict(plan["parameters"], cost_unit="other")},
        {"parameters": dict(plan["parameters"], rows=[])},
        {"parameters": {"predicted_at": None}},
    ):
        with pytest.raises(ValueError, match="acquisition_feedback_budget_mismatch"):
            replay(plan | patch)
    with pytest.raises(ValueError, match="multiobjective_feedback_plan_mismatch"):
        replay(plan | {"units": dict(plan["units"], energy="hartree")})
    with pytest.raises(ValueError, match="multiobjective_feedback_plan_mismatch"):
        replay(plan | {"targets": dict(plan["targets"], energy=None)})
    for field in ("dataset_sha256", "parent_request_sha256"):
        with pytest.raises(ValueError, match="multiobjective_feedback_plan_mismatch"):
            replay(plan | {field: "a" * 64})
    for key in ("predicted_at", "objectives"):
        incomplete = deepcopy(plan)
        incomplete["parameters"].pop(key)
        with pytest.raises(ValueError, match=r"feedback_(plan|budget)_mismatch"):
            replay(incomplete)
    with pytest.raises(ValueError, match="acquisition_feedback_duplicate_selection"):
        replay(plan | {"selected": [plan["selected"][0]] * 2,
                       "cost": 2 * plan["selected"][0]["cost"]})


def test_untrusted_bounds_and_unknown_objectives_do_not_generate_plans():
    fitted = fit_multiobjective(_inputs())
    query = _selection(fitted)
    with pytest.raises(ValueError, match="multiobjective_unknown_or_missing_objective"):
        predict_multiobjective(query | {"interval_contexts": {"unknown": {}}})
    models = fitted["bundle"]["models"]
    with pytest.raises(ValueError, match="multiobjective_disagreement_requires_distinct_models"):
        predict_multiobjective(query | {"disagreement": {"target": "energy", "comparison": models["energy"]}})
    with pytest.raises(ValueError, match="multiobjective_disagreement_digest_mismatch"):
        predict_multiobjective(query | {"disagreement": {
            "target": "energy", "comparison": models["energy"] | {"sha256": "a" * 64},
        }})
    with pytest.raises(ValueError, match="acquisition_prediction_predates_training_or_calibration"):
        predict_multiobjective(query | {"selection": query["selection"] | {"predicted_at": "2025-01-01T00:00:00Z"}})
    energy = models["energy"]
    energy["artifact"]["training_bounds"][0][0] = 999
    query["expected_bundle_sha256"] = digest(query["bundle"])
    with pytest.raises(ValueError, match="multiobjective_artifact_digest_mismatch"):
        predict_multiobjective(query)
    energy["sha256"] = digest(energy["artifact"])
    query["expected_bundle_sha256"] = digest(query["bundle"])
    with pytest.raises(ValueError, match="multiobjective_invalid_training_bounds"):
        predict_multiobjective(query)


def test_blind_front_requires_distinct_labels_and_independent_test_groups():
    inputs = _inputs()
    for target in inputs["targets"]:
        for row in target["labels"][-2:]:
            row["parent_id"] = "same-blind-parent"
    result = fit_multiobjective(inputs)
    for field in ("blind_front", "blind_interval_coverage"):
        assert result[field]["status"] == "insufficient_blind_groups"
        assert result[field]["groups"] == 1
    with pytest.raises(ValueError, match="multiobjective_blind_requires_all_directions"):
        fit_multiobjective(inputs | {"blind_objectives": {"energy": "minimize"}})
    inputs["targets"][1]["target"]["name"] = "ENERGY"
    with pytest.raises(ValueError, match="multiobjective_duplicate_target"):
        fit_multiobjective(inputs)


def test_shared_feature_conflict_identifies_target_sample_and_column():
    fit = _inputs()
    fit["targets"][1]["feature_matrix"] = matrix(0, 9, offset=-1)
    with pytest.raises(ValueError, match="multiobjective_shared_input_mismatch:charge_transfer:s0:metal/s/combined/states"):
        fit_multiobjective(fit)


def test_conservative_selection_uses_actual_candidate_not_another_elements_context(tmp_path):
    from packages.chem_compute_ml.tests.test_portable_reopen_mcp import _server

    train = _inputs(small=False)
    for target in train["targets"]:
        target.update(leave_out_by=None, folds=2)
        for row in target["labels"]:
            if row["split"] == "calibration":
                row["element"] = "Fe" if row["sample_id"] == "s4" else "Ni"
    with _server(tmp_path) as ml:
        fit = ml(train)["receipt"]
        query = _selection(fit)
        query["cache_policy"] = "use"
        plan = query["selection"]
        plan["rows"].reverse()
        plan.update(count=1, objectives=dict(
            energy=dict(direction="minimize", score="conservative"),
            charge_transfer=dict(direction="maximize"),
        ))
        context = dict(element="Fe", species="O", reference="clean+O", settings_hash="pbe-450")
        query["interval_contexts"] = dict(energy=dict(s10=context))
        matched = ml(query)["receipt"]
        assert matched["plan"]["selected"][0]["sample_id"] == "s10"
        energy = matched["candidates"][0]["predictions"]["energy"]
        assert energy["lower"] < energy["prediction"] < energy["upper"]
        plan["rows"][-1]["element"] = "Au"
        conflict = ml(query)["receipt"]
        assert not conflict["plan"]["selected"] and conflict["plan"]["cost"] == 0
        row = conflict["candidates"][0]["predictions"]["energy"]
        assert row["prediction"] == energy["prediction"] and not row.keys() & {"lower", "upper"}
        evidence = row["interval_evidence"]
        assert evidence["conflicting_fields"] == ["element"] and "selection_context_conflict" in evidence["reasons"]
        assert "energy:interval_unavailable" in conflict["candidates"][0]["diagnostics"]
        plan["objectives"]["energy"]["score"] = "point"
        point = ml(query)["receipt"]["plan"]
        assert point["selected"][0]["sample_id"] == "s10" and point["cost"] == 2
        assert point["selected_predictions"]["s10"]["energy"] == row
        plan["objectives"]["energy"]["score"] = "conservative"
        query["interval_contexts"]["energy"]["s11"] = context
        query["interval_contexts"]["charge_transfer"] = dict(s11=dict(context, reference="fixture", settings_hash="charge"))
        other = ml(query)["receipt"]["plan"]
        assert other["selected"][0]["sample_id"] == "s11"
        assert all("lower" in v for v in other["selected_predictions"]["s11"].values())
        # The one-target path receives acquisition directly, not joint selection.
        model = fit["bundle"]["models"]["energy"]
        plan["rows"][-1].update(element="Fe", species="CO")
        single = ml(dict(
            operation="predict_grouped_v1", artifact=model["artifact"], expected_sha256=model["sha256"],
            feature_matrix=query["feature_matrix"], interval_policy="supported_only",
            interval_contexts=query["interval_contexts"]["energy"],
            acquisition={k: plan[k] for k in ("count", "budget", "rows", "cost_unit", "outside", "diversity_weight")},
        ))["receipt"]
        first, second = single["predictions"][:2]
        assert first["interval_evidence"]["conflicting_fields"] == ["species"] and "upper" not in first
        assert second["interval_evidence"]["status"] == "empirical_radius"

        # Both metals are supported individually. Without a shared element,
        # conflicting per-target claims cannot grant either interval.
        plan["rows"][-1].pop("element")
        plan["rows"][-1]["species"] = "O"
        plan["objectives"]["charge_transfer"]["score"] = "conservative"
        charge = dict(context, reference="fixture", settings_hash="charge")
        query["interval_contexts"]["charge_transfer"] = dict(s10=charge)
        assert ml(query)["receipt"]["plan"]["selected"][0]["sample_id"] == "s10"
        charge["element"] = "Ni"
        conflict = ml(query)["receipt"]
        assert not conflict["plan"]["selected"]
        for pred in conflict["candidates"][0]["predictions"].values():
            assert pred["interval_evidence"]["reasons"] == ["cross_target_context_conflict"]
            assert "lower" not in pred and "upper" not in pred
