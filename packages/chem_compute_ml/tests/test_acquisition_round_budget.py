"""Budget and replay checks using isolated synthetic training and pool rows."""

from collections.abc import Callable
from copy import deepcopy

import pytest
from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.matrix_regression import digest
from packages.chem_compute_ml.tests import test_regression_chain as fixtures
from packages.chem_compute_ml.tests.test_regression_chain import call as call

Invoke = Callable[[JsonDict], JsonDict]
training: Callable[[], JsonDict] = fixtures.training
matrix: Callable[[int, int, int], JsonDict] = fixtures.matrix


def _query(call: Invoke) -> tuple[JsonDict, JsonDict]:
    request = training()
    request["labels"][0]["label"] = 15.0
    request["labels"][2]["label"] = 0.1
    fitted = call(request)["receipt"]
    pool = matrix(10, 5, 10)
    rows = [
        dict(
            sample_id=key, parent_id=key, material_id=key, rotation_group=key,
            element="Fe", species="O", cost=3 if i == 0 else 1,
        )
        for i, key in enumerate(pool["samples"])
    ]
    query = dict(
        operation="predict_grouped_v1", artifact=fitted["artifact"],
        expected_sha256=fitted["artifact_sha256"], feature_matrix=pool,
        acquisition=dict(
            rows=rows, count=2, budget=2, cost_unit="job", outside="explore",
            diversity_weight=0.65,
        ),
    )
    return request, query


def test_unaffordable_outlier_cannot_rescale_disagreement_against_diversity(call: Invoke) -> None:
    _, query = _query(call)
    implicit = call(query)["receipt"]["acquisition"]
    query["acquisition"]["constraints"] = {"max_cost": 2}
    explicit = call(query)["receipt"]["acquisition"]
    assert explicit["excluded"] == {"constraint_max_cost": 1}
    assert implicit["selected"] == explicit["selected"]
    assert len(implicit["selected"]) == implicit["cost"] == 2
    assert implicit["selected"][0]["acquisition_score"] == pytest.approx(0.35)
    assert "s10" not in implicit["random_baseline"]["selected"]


def test_outcome_only_feedback_revalidates_selected_charges_and_groups(call: Invoke) -> None:
    request, query = _query(call)
    query["acquisition"]["constraints"] = {"max_cost": 2}
    original = call(query)["receipt"]["acquisition"]
    key = original["selected"][0]["sample_id"]

    def replay(plan: JsonDict) -> JsonDict:
        plan.pop("plan_sha256")
        plan["plan_sha256"] = digest(plan)
        return call(dict(request, feedback=dict(
            plan=plan, expected_plan_sha256=plan["plan_sha256"], new_batches=0,
            outcomes=[dict(sample_id=key, status="running")],
        )))

    accepted = replay(deepcopy(original))["receipt"]
    assert accepted["matrix"]["feedback"]["running"] == [key]
    assert accepted["matrix"]["feedback"]["appended"] == []
    assert accepted["artifact_sha256"] == query["expected_sha256"]
    for patch in (
        {"budget": 1}, {"count": 1}, {"cost_unit": "minute"}, {"count": True},
    ):
        plan = deepcopy(original)
        plan["parameters"].update(patch)
        assert "acquisition_feedback_budget_mismatch" in replay(plan)["message"]
    for cost, total in ((1, 1), (True, 2), (0, 1), (-1, 0), (3, 4), (1, 2.0)):
        plan = deepcopy(original)
        plan["parameters"]["budget"] = 4
        plan["selected"][0]["cost"] = cost
        plan["cost"] = total
        assert "acquisition_feedback_budget_mismatch" in replay(plan)["message"]
    plan = deepcopy(original)
    plan["selected"][1]["parent_id"] = plan["selected"][0]["parent_id"]
    assert "acquisition_feedback_duplicate_selection" in replay(plan)["message"]
    plan["selected"][1]["parent_id"] = "?"
    assert "acquisition_feedback_missing_identity" in replay(plan)["message"]
    for field, reason in (
        ("artifact_sha256", "acquisition_artifact_version_mismatch"),
        ("parent_request_sha256", "acquisition_parent_request_mismatch"),
        ("dataset_sha256", "acquisition_parent_dataset_mismatch"),
    ):
        plan = deepcopy(original)
        del plan[field]
        assert reason in replay(plan)["message"]
    for field in ("source_sha256", "values_sha256"):
        plan = deepcopy(original)
        plan["selected"][0][field] = None
        assert "acquisition_feedback_missing_identity" in replay(plan)["message"]
    plan = deepcopy(original)
    plan.update(method="multiobjective_pareto_v1", parameters={"predicted_at": None})
    plan.pop("cost")
    plan.pop("cost_unit")
    assert "acquisition_feedback_budget_mismatch" in replay(plan)["message"]


def test_reentry_excludes_new_labels_and_linked_holdouts(call: Invoke) -> None:
    request, query = _query(call)
    rows = query["acquisition"]["rows"]
    rows[1].update(element="Cu", rotation_group="linked")
    rows[2].update(rotation_group="linked")
    plan = call(query)["receipt"]["acquisition"]
    assert {row["sample_id"] for row in plan["selected"]} == {"s13", "s14"}
    labels = []
    for row in plan["selected"]:
        identity = {key: row[key] for key in (
            "sample_id", "source_sha256", "task_id", "material_id", "parent_id",
            "rotation_group", "element", "species",
        )}
        labels.append(dict(
            identity, label=2.0, split="train", reference="clean+O", settings_hash="pbe-450",
        ))
    updated = call(dict(
        request, additional_batches=[dict(feature_matrix=query["feature_matrix"], labels=labels)],
        feedback=dict(plan=plan, expected_plan_sha256=plan["plan_sha256"]),
    ))["receipt"]
    assert not updated["matrix"]["feedback"]["pending"]
    repeated = call(dict(
        query, artifact=updated["artifact"], expected_sha256=updated["artifact_sha256"],
    ))["receipt"]["acquisition"]
    assert repeated["cost"] == 0 and not repeated["selected"]
    assert not repeated["random_baseline"]["selected"]
    assert repeated["excluded"] == {
        "seen_identity": 2, "holdout_category_or_missing": 1, "linked_to_seen_or_holdout_family": 1,
    }


def test_retry_with_reduced_budget_does_not_requeue_running_or_failed_rows(call: Invoke) -> None:
    request, query = _query(call)
    plan = call(query)["receipt"]["acquisition"]
    held = [row["sample_id"] for row in plan["selected"]]
    feedback = dict(
        plan=plan, expected_plan_sha256=plan["plan_sha256"], new_batches=0,
        outcomes=[dict(sample_id=held[0], status="running"), dict(sample_id=held[1], status="failed")],
    )
    updated = call(dict(request, feedback=feedback))["receipt"]
    query.update(artifact=updated["artifact"], expected_sha256=updated["artifact_sha256"])
    assert call(query)["receipt"]["acquisition"]["selected"] == plan["selected"]
    query["acquisition"].update(budget=1, exclude_candidates=held)
    retry = call(query)["receipt"]["acquisition"]
    assert retry["cost"] == len(retry["selected"]) == 1
    assert retry["selected"][0]["sample_id"] not in held
    assert set(retry["random_baseline"]["selected"]).isdisjoint(held)
    assert retry["excluded"] == {"excluded_candidate": 2}
    key = retry["selected"][0]["sample_id"]
    next_feedback = dict(
        plan=retry, expected_plan_sha256=retry["plan_sha256"], new_batches=0,
        outcomes=[dict(sample_id=key, status="running")], previous=feedback,
    )
    assert call(dict(request, feedback=next_feedback))["receipt"]["matrix"]["feedback"]["running"] == [key]
    retry["parameters"]["exclude_candidates"] = [key]
    retry.pop("plan_sha256")
    retry["plan_sha256"] = next_feedback["expected_plan_sha256"] = digest(retry)
    assert "acquisition_feedback_budget_mismatch" in call(dict(request, feedback=next_feedback))["message"]
    query["acquisition"]["exclude_candidates"] = ["absent"]
    assert "acquisition_unknown_exclusion" in call(query)["message"]


def test_same_pool_joint_reentry_honors_exclusions_and_keeps_siblings(call: Invoke) -> None:
    from packages.chem_compute_ml.tests.test_multiobjective_support import _inputs, _selection

    fit = _inputs(small=False)
    initial = call(fit)["receipt"]
    query = _selection(initial, offset=0)
    selection = query["selection"]
    for row in selection["rows"]:
        row["parent_id"] = "common-parent"
    plan = call(query)["receipt"]["plan"]
    failed, = [row["sample_id"] for row in plan["selected"]]
    previous = dict(
        plan=plan, expected_plan_sha256=plan["plan_sha256"],
        outcomes={target: [dict(sample_id=failed, status="failed")] for target in plan["targets"]},
    )
    updated = call(dict(fit, feedback=previous))["receipt"]
    assert updated["bundle_sha256"] == initial["bundle_sha256"]
    selection.update(exclude_candidates=[failed], budget=2, count=1)
    retry = call(query)["receipt"]["plan"]
    assert retry["excluded"] == {"excluded_candidate": 1}
    assert retry["cost"] == 2
    assert failed not in retry["pareto_front_ids"] + retry["random_baseline"]["selected"]
    key = retry["selected"][0]["sample_id"]
    assert key != failed
    feedback = dict(
        plan=retry, expected_plan_sha256=retry["plan_sha256"], previous=previous,
        outcomes={target: [dict(sample_id=key, status="running")] for target in retry["targets"]},
    )
    coverage = call(dict(fit, feedback=feedback))["receipt"]["feedback_coverage"]
    assert all(counts == {"running": 1} for counts in coverage["by_target"].values())
