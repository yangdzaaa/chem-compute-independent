"""Next-round handoff through ml_train_evaluate_predictions, without submitting work."""

import json
from collections.abc import Callable, Iterator
from copy import deepcopy
from itertools import count
from unittest import mock

import pytest
from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.matrix_regression import digest
from packages.chem_compute_core.tests._mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    skill_example,
    start_mcp_server,
)
from packages.chem_compute_ml.tests import test_multiobjective_support as joint
from packages.chem_compute_ml.tests.test_acquisition_round_budget import Invoke, _query, matrix
from packages.chem_compute_ml.tests.test_regression_chain import call as call

from chem_compute_ml import matrix_regression

_inputs: Callable[..., JsonDict] = joint._inputs
_selection: Callable[..., JsonDict] = joint._selection


def _same_pool(call: Invoke) -> tuple[JsonDict, JsonDict, JsonDict]:
    fit, query = _query(call)
    pool = query["feature_matrix"] = matrix(10, 9, 10)
    rows = [
        dict(sample_id=key, material_id=key, parent_id=key, rotation_group=key,
             element="Fe", species="O", cost=1)
        for key in pool["samples"]
    ]
    rows[-1].update(element="Cu", parent_id=rows[-2]["parent_id"])
    query["acquisition"].update(rows=rows, count=5, budget=8, exclude_candidates=["s16"])
    plan = call(query)["receipt"]["acquisition"]
    completed, failed, running, disputed, _ = plan["selected"]
    label = {k: completed[k] for k in (
        "sample_id", "source_sha256", "task_id", "material_id", "parent_id", "rotation_group",
    )}
    fit["additional_batches"] = [dict(feature_matrix=pool, labels=[dict(fit["labels"][0], **label)])]
    fit["feedback"] = dict(
        plan=plan, expected_plan_sha256=plan["plan_sha256"], next_round={},
        outcomes=[
            dict(sample_id=row["sample_id"], status=status)
            for row, status in ((failed, "failed"), (running, "running"), (disputed, "disputed"))
        ],
    )
    return fit, query, plan


def test_carry_statuses_and_cost_through_same_pool_reentry(call: Invoke) -> None:
    fit, query, plan = _same_pool(call)
    updated = call(fit)["receipt"]
    handoff = updated["next_round"]
    assert handoff == call(fit)["receipt"]["next_round"]
    assert handoff["status"] == "ready"
    assert handoff["remaining_budget"] == 3 and handoff["previous_planned_cost"] == 5
    assert handoff["model_sha256"] != query["expected_sha256"]
    selected = {row["sample_id"] for row in plan["selected"]}
    params = handoff["parameters"]
    assert set(params["exclude_candidates"]) == selected | {"s16"}
    retry = dict(query, acquisition=dict(params, rows=query["acquisition"]["rows"]))
    assert "continuation_model_pool_or_parameters_mismatch" in call(retry)["message"]
    retry.update(artifact=updated["artifact"], expected_sha256=updated["artifact_sha256"])
    second = call(retry)["receipt"]["acquisition"]
    expected = set(query["feature_matrix"]["samples"]) - selected - {"s16", "s17", "s18"}
    assert len(expected) == second["cost"] == 1
    assert {row["sample_id"] for row in second["selected"]} == set(second["random_baseline"]["selected"]) == expected
    assert second["excluded"]["holdout_category_or_missing"] == 1
    assert second["excluded"]["linked_to_seen_or_holdout_family"] == 1
    changes: tuple[JsonDict, ...] = ({"budget": 4}, {"exclude_candidates": []})
    for patch in changes:
        changed = dict(retry["acquisition"], **patch)
        assert "continuation_model_pool_or_parameters_mismatch" in call(dict(retry, acquisition=changed))["message"]
    row = retry["acquisition"]["rows"][-1]
    row["cost"] = 2
    assert "continuation_model_pool_or_parameters_mismatch" in call(retry)["message"]
    row["cost"] = 1

    last = dict(
        previous=fit["feedback"], plan=second, expected_plan_sha256=second["plan_sha256"], new_batches=0,
        outcomes=[dict(sample_id=next(iter(expected)), status="running")],
        next_round={"retry_failed": handoff["retryable_failed"], "count": 1},
    )
    continued = call(dict(fit, feedback=last))["receipt"]
    result = continued["next_round"]
    assert result["remaining_budget"] == 2
    assert result["released"] == [plan["selected"][1]["sample_id"]]
    again = dict(retry, acquisition=dict(result["parameters"], rows=query["acquisition"]["rows"]))
    third = call(again)["receipt"]["acquisition"]
    assert [row["sample_id"] for row in third["selected"]] == result["released"]
    altered = deepcopy(last)
    altered["previous"]["outcomes"][0]["status"] = "running"
    assert "previous_feedback_mismatch" in call(dict(fit, feedback=altered))["message"]

    # Repartition the initial training rows, then replay a partial label, a
    # status-only round and a completed retry. Never skip the old bindings.
    choice = third["selected"][0]
    identity = {key: choice[key] for key in (
        "sample_id", "task_id", "source_sha256", "material_id", "parent_id", "rotation_group",
    )}
    label = dict(fit["labels"][0], **identity)
    fit.update(
        feedback=dict(plan=third, expected_plan_sha256=third["plan_sha256"], previous=last),
        feature_matrix=matrix(0, 4, 0), labels=fit["labels"][:4],
        additional_batches=[
            dict(feature_matrix=matrix(4, 5, 0), labels=fit["labels"][4:]),
            *fit["additional_batches"], dict(feature_matrix=query["feature_matrix"], labels=[label]),
        ],
    )
    with mock.patch.object(matrix_regression, "electronic_features", wraps=matrix_regression.electronic_features) as read:
        full = call(fit)["receipt"]
    replay = full["matrix"]
    assert read.call_count == len(fit["additional_batches"]) + 1
    assert replay["feedback"]["partial_from"] == 1
    assert replay["feedback"]["completed"] == [choice["sample_id"]]
    assert len(replay["trainable_samples"]) == 11
    reuse = updated["matrix"]["feedback"]["descriptor_inputs"]["0"]
    batches = fit["additional_batches"]
    batches[-1] = dict(reuse, labels=[label])
    assert call(fit)["receipt"] == full
    explanation = call(dict(
        operation="feature_explanation_v1", regression=fit, regression_receipt=full,
        expected_regression_receipt_sha256=digest(full), expected_artifact_sha256=full["artifact_sha256"],
        scope="training", replay_model=True,
    ))
    assert explanation["receipt"]["portable_replay"]["rows"] == 11
    batches[1]["feature_matrix"]["provenance"][0]["path"] = "changed.xml"
    assert "missing_prior_feedback_descriptors_for_target" in call(fit)["message"]
    batches[1]["feature_matrix"]["provenance"][0]["path"] = "s10.xml"
    fit["additional_batches"][1]["labels"][0]["parent_id"] = "wrong"
    assert "acquisition_feedback_source_or_split_mismatch" in call(fit)["message"]


def test_refresh_is_inclusive_and_invalid_retry_does_not_discard_labels(call: Invoke) -> None:
    fit, query, plan = _same_pool(call)
    options = fit["feedback"]["next_round"]
    ledger = options["budget"] = {"cost_unit": "job", "total": 11, "spent": 6, "reserved": 3}
    updated = call(fit)["receipt"]
    assert updated["next_round"]["remaining_budget"] == 2
    completed, failed, running, disputed, pending = plan["selected"]
    for row in (completed, running, disputed, pending):
        options["retry_failed"] = [row["sample_id"]]
        blocked = call(fit)["receipt"]
        assert blocked["artifact_sha256"] == updated["artifact_sha256"]
        assert blocked["next_round"]["parameters"] is None
        assert blocked["next_round"]["reason"] == "retry_requires_all_failed"
    options.update(retry_failed=[failed["sample_id"]], count=2)
    next_input = call(fit)["receipt"]["next_round"]
    assert next_input["remaining_budget"] == 2
    params = next_input["parameters"]
    assert params["count"] == params["budget"] == 2
    retry = dict(query, acquisition=dict(params, rows=query["acquisition"]["rows"]),
                 artifact=updated["artifact"], expected_sha256=updated["artifact_sha256"])
    assert call(retry)["receipt"]["acquisition"]["cost"] == 2
    ledger["cost_unit"] = "GPU-minute"
    assert call(fit)["receipt"]["next_round"]["reason"] == "cost_unit_mismatch"
    ledger.update(cost_unit="job", reserved=6)
    stop = call(fit)["receipt"]["next_round"]
    assert stop["status"] == "budget_exhausted" and stop["parameters"] is None


@pytest.fixture(scope="module")
def rpc(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Invoke]:
    project = str(tmp_path_factory.mktemp("same-pool"))
    server = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": project, "CHEM_COMPUTE_EVIDENCE_ROOT": project,
    })
    seq = count(2)
    tool = "ml_train_evaluate_predictions"

    def invoke(request: JsonDict) -> JsonDict:
        result = call_mcp_tool(server, "chem_compute_call_tool", {
            "server": "ml-train", "tool": tool, "execution_mode": "assist",
            "arguments": {"project_root": project, "request": request},
        }, next(seq))["result"]
        assert isinstance(result, dict)
        assert not result["runner_dispatch_permitted"] and not result["side_effects_executed"]
        return result

    try:
        initialize_mcp(server)
        assert "ml-train" in call_mcp_tool(
            server, "chem_compute_list_servers", {"compact": True}, next(seq),
        )["servers"]
        schema = call_mcp_tool(server, "chem_compute_list_tools", {
            "server": "ml-train", "tool": tool, "detail": "full",
        }, next(seq))["tools"][0]["inputSchema"]["$defs"]
        for name in ("AcquisitionFeedback", "MultiobjectiveFeedback"):
            assert "next_round" in schema[name]["properties"]
        assert "reuse_descriptors_sha256" in schema["ReusedMatrixBatch"]["properties"]
        for name in ("Acquisition", "MultiobjectiveSelection"):
            assert "continuation" in schema[name]["properties"]
        yield invoke
    finally:
        server.terminate()
        server.wait(timeout=10)


def test_same_pool_example_against_real_schema(rpc: Invoke) -> None:
    sample = skill_example(
        "chem-ml-real-compute-runbook", "ml_train_evaluate_predictions", case="matrix-next-round",
    )["request"]
    fit, query = _query(rpc)
    plan = rpc(query)["receipt"]["acquisition"]
    sample.update(feature_matrix=fit["feature_matrix"], labels=fit["labels"])
    feedback = sample["feedback"]
    feedback.update(plan=plan, expected_plan_sha256=plan["plan_sha256"])
    for outcome, row in zip(feedback["outcomes"], plan["selected"], strict=True):
        outcome["sample_id"] = row["sample_id"]
    updated = rpc(sample)["receipt"]
    assert updated["artifact_sha256"] == query["expected_sha256"]
    handoff = updated["next_round"]
    assert handoff["remaining_budget"] == 2 and handoff["status"] == "ready"
    params = handoff["parameters"]
    assert params["budget"] == 2 and params["count"] == 1
    again = dict(query, acquisition=dict(params, rows=query["acquisition"]["rows"]))
    next_plan = rpc(again)["receipt"]["acquisition"]
    assert len(next_plan["selected"]) == 1
    assert next_plan["selected"][0]["sample_id"] not in params["exclude_candidates"]
    feedback["next_round"] = {}
    stop = rpc(sample)["receipt"]["next_round"]
    assert stop["status"] == "budget_exhausted" and stop["parameters"] is None


def test_joint_failures_charge_once_and_retry_only_unobserved_failed_candidates(rpc: Invoke) -> None:
    fit = _inputs(small=False)
    initial = rpc(fit)["receipt"]
    query = _selection(initial, offset=0)
    query["selection"].update(count=3, budget=9)
    plan = rpc(query)["receipt"]["plan"]
    complete, failed, running = plan["selected"]
    charge = fit["targets"][1]
    identity = {k: complete[k] for k in (
        "sample_id", "source_sha256", "task_id", "material_id", "parent_id", "rotation_group",
    )}
    charge["additional_batches"] = [dict(
        feature_matrix=query["feature_matrix"], labels=[dict(charge["labels"][0], **identity)],
    )]
    options = {"retry_failed": [failed["sample_id"]]}
    fit["feedback"] = dict(
        plan=plan, expected_plan_sha256=plan["plan_sha256"], new_batches={"charge_transfer": 1},
        outcomes=dict(
            energy=[dict(sample_id=r["sample_id"], status="failed") for r in plan["selected"]],
            charge_transfer=[dict(sample_id=failed["sample_id"], status="failed"),
                             dict(sample_id=running["sample_id"], status="running")],
        ), next_round=options,
    )
    updated = rpc(fit)["receipt"]
    assert updated["bundle"]["holdout_sha256"] == initial["bundle"]["holdout_sha256"]
    handoff = updated["next_round"]
    assert handoff["remaining_budget"] == 3 and handoff["previous_planned_cost"] == 6
    assert handoff["retryable_failed"] == [failed["sample_id"]]
    params = handoff["parameters"]
    assert set(params["exclude_candidates"]) == {complete["sample_id"], running["sample_id"]}
    retry = dict(query, bundle=updated["bundle"], expected_bundle_sha256=updated["bundle_sha256"],
                 selection=dict(params, rows=query["selection"]["rows"]))
    second = rpc(retry)["receipt"]["plan"]
    assert second["cost"] == 2
    assert set(second["pareto_front_ids"]).isdisjoint(params["exclude_candidates"])
    feedback = dict(
        previous=fit["feedback"], plan=second, expected_plan_sha256=second["plan_sha256"],
        outcomes={key: [dict(sample_id=second["selected"][0]["sample_id"], status="disputed")]
                  for key in second["targets"]}, next_round={},
    )
    again = rpc(dict(fit, feedback=feedback))["receipt"]
    assert again["next_round"]["remaining_budget"] == 1
    reuse = updated["targets"]["charge_transfer"]["feedback"]["descriptor_inputs"]["0"]
    row = second["selected"][0]
    label = dict(charge["labels"][0], **{k: row[k] for k in identity})
    rest = deepcopy(fit)
    rest["feedback"] = dict(
        feedback, new_batches={"charge_transfer": 1}, outcomes={"energy": feedback["outcomes"]["energy"]},
        next_round={"budget": dict(cost_unit=plan["cost_unit"], total=15, spent=6, reserved=2)},
    )
    batches = rest["targets"][1]["additional_batches"]
    batches.append(dict(feature_matrix=query["feature_matrix"], labels=[label]))
    inline = rpc(rest)["receipt"]
    size = len(json.dumps(rest))
    batches[-1] = dict(reuse, labels=[label])
    assert len(json.dumps(rest)) < size
    resumed = rpc(rest)["receipt"]
    assert resumed == inline
    next_query = dict(query, bundle=resumed["bundle"], expected_bundle_sha256=resumed["bundle_sha256"],
                      selection=dict(resumed["next_round"]["parameters"], rows=query["selection"]["rows"]))
    assert rpc(next_query)["receipt"]["plan"]["cost"] <= 7
    batches[-1]["reuse_descriptors_sha256"] = "0" * 64
    assert "missing_prior_feedback_descriptors_for_target" in rpc(rest)["message"]
    for row in (complete, running):
        options["retry_failed"] = [row["sample_id"]]
        assert rpc(fit)["receipt"]["next_round"]["reason"] == "retry_requires_all_failed"


def test_reentry_requires_fresh_time_after_the_appended_measurement(call: Invoke) -> None:
    fit, query = _query(call)
    for label in fit["labels"]:
        label["reference_available_at"] = "2025-07-01T10:00:00Z"
    original = call(fit)["receipt"]
    query.update(artifact=original["artifact"], expected_sha256=original["artifact_sha256"])
    query["acquisition"].update(budget=6, predicted_at="2025-07-03T00:00:00Z")
    plan = call(query)["receipt"]["acquisition"]
    complete = plan["selected"][0]
    identity = {k: complete[k] for k in (
        "sample_id", "source_sha256", "task_id", "material_id", "parent_id", "rotation_group",
    )}
    label = dict(fit["labels"][0], **identity)
    label["reference_available_at"] = "2025-07-05T00:00:00Z"
    fit["additional_batches"] = [dict(feature_matrix=query["feature_matrix"], labels=[label])]
    options: JsonDict = {}
    fit["feedback"] = dict(plan=plan, expected_plan_sha256=plan["plan_sha256"], next_round=options)
    assert call(fit)["receipt"]["next_round"]["reason"] == "fresh_prediction_time_required"
    options.update(predicted_at="2025-07-04T00:00:00Z")
    handoff = call(fit)["receipt"]["next_round"]
    assert handoff["reason"] == "prediction_time_before_training_or_unverified"
    options.update(predicted_at="2025-07-06T00:00:00Z")
    updated = call(fit)["receipt"]
    params = updated["next_round"]["parameters"]
    assert params["predicted_at"] == options["predicted_at"]
    again = dict(query, acquisition=dict(params, rows=query["acquisition"]["rows"]),
                 artifact=updated["artifact"], expected_sha256=updated["artifact_sha256"])
    assert call(again)["receipt"]["acquisition"]["cost"] <= params["budget"]
