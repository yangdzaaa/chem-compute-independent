"""Check the actual proposal boundary, including snapshot recovery and zero budget."""
from __future__ import annotations

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from chem_compute_core.durable_state import durable_state_payload_sha256
from test_ml_ranking_mcp import _call, input_request, ranking_arguments  # noqa: F401

RANK = "ml_train_rank_candidates"
RESTORE = "ml_train_validate_ranking"


@pytest.fixture
def budgeted(ranking_arguments):  # noqa: F811 - imported pytest fixture
    request = ranking_arguments["request"]
    request["top_k"] = 3
    request["round_budget"] = {
        "unit": "core_minute", "total": 10, "spent": 3, "reserved": 1,
        "max_new_parents": 2,
        "candidates": {
            "candidate.a": {"parent_ref": "a", "cost": 2},
            "candidate.b": {"parent_ref": "b", "cost": 4},
            "candidate.c": {"parent_ref": "c", "cost": 3},
        },
    }
    return ranking_arguments


def test_budget_applies_before_proposal_and_replay(tmp_path, budgeted):
    result = _call(tmp_path, RANK, budgeted)["result"]
    snapshot = result["snapshot"]
    bridge = snapshot["bridge"]
    assert bridge["ranked_candidate_refs"] == ["candidate.b", "candidate.a"]
    assert [p["candidate_ref"] for p in bridge["campaign_task_proposals"]] == bridge["ranked_candidate_refs"]
    assert bridge["round_decision"]["planned_cost"] == 6
    assert bridge["round_decision"]["remaining_after_plan"] == 0
    assert bridge["round_decision"]["skipped"] == {"insufficient_budget": 1}
    assert not result["side_effects_executed"]
    snapshot["request"]["round_budget"]["reserved"] = 0
    changed = _call(tmp_path, RESTORE, {"snapshot": snapshot, "snapshot_sha256": durable_state_payload_sha256(snapshot)})
    assert changed["result"]["status"] == "BLOCK"


@pytest.mark.parametrize(("patch", "reason"), [
    ({"reserved": 7}, "budget_exhausted"),
    ({"spent": 11}, "budget_exhausted"),
    ({"max_new_parents": 0}, "new_parent_limit"),
    ({"baseline": {"metric": "mae_ev", "direction": "minimize", "value": 0.1,
                   "evidence_ref": "validation.mean"}}, "baseline_not_improved"),
    ({"stability": {"previous_top": [["candidate.b"], ["candidate.b"]],
                    "independent_top": ["candidate.b"], "evidence_ref": "independent.dft"}},
     "ranking_confirmed"),
])
def test_stopped_round_never_exposes_dispatchable_work(tmp_path, budgeted, patch, reason):
    budgeted["request"]["round_budget"].update(patch)
    result = _call(tmp_path, RANK, budgeted)["result"]
    assert result["status"] == "BLOCK"
    bridge = result["snapshot"]["bridge"]
    assert bridge["round_decision"]["stop_reason"] == reason
    assert bridge["campaign_task_proposals"] == []
    assert not bridge["active_learning_rank_ready"]
    assert not bridge["external_evaluation_request_preview"]["candidate_refs"]
    assert not bridge["external_evaluation_request"]
    assert not result["runner_dispatch_permitted"]


def test_allow_known_parents_and_protect_holdouts(tmp_path, budgeted):
    budget = budgeted["request"]["round_budget"]
    budget.update(max_new_parents=0, known_parent_refs=["b"], held_out_parent_refs=["c"])
    budget["candidates"]["candidate.a"]["parent_ref"] = "b"
    budget["exclude_candidates"] = ["candidate.b"]
    result = _call(tmp_path, RANK, budgeted)["result"]
    assert result["snapshot"]["bridge"]["ranked_candidate_refs"] == ["candidate.a"]
    assert result["snapshot"]["bridge"]["round_decision"]["new_parent_refs"] == []


@pytest.mark.parametrize(("conditions", "expected"), [
    ({"mode": "minimize"}, ["a", "c", "b"]),
    ({"mode": "maximize"}, ["b", "c", "a"]),
    ({"mode": "target", "value": 0.25}, ["c", "a", "b"]),
    ({"mode": "interval", "lower": -1.0, "upper": 0.1}, ["c", "a", "b"]),
    ({"mode": "maximize", "max_uncertainty": 0.2}, ["c", "a"]),
    ({"mode": "maximize", "upper_limit": 0.0}, ["c", "a"]),
])
def test_budget_objective_preserves_acquisition_and_units(tmp_path, budgeted, conditions, expected):
    request = budgeted["request"]
    budget = request["round_budget"]
    budget.update(total=50, max_new_parents=3,
                  objective={"target_column": "target", "unit": "eV", **conditions})
    for record, value in zip(request["benchmark_payload"]["candidate_scores"], (-1.0, 2.0, 0.0), strict=True):
        record["prediction"] = value
    bridge = _call(tmp_path, RANK, budgeted)["result"]["snapshot"]["bridge"]
    assert bridge["ranked_candidate_refs"] == ["candidate." + ref for ref in expected]
    for proposal in bridge["campaign_task_proposals"]:
        assert proposal["prediction_provenance"]["round_budget_sha256"] == bridge["round_decision"]["budget_sha256"]
        assert proposal["selection_score"] == (0.7 if proposal["candidate_ref"] == "candidate.a" else 0.9)


@pytest.mark.parametrize("patch", [
    {"total": True}, {"reserved": -1}, {"spent": 1.2}, {"max_new_parents": "2"},
    {"candidates": {}}, {"exclude_candidates": ["wrong"]}, {"unit": " "},
    {"baseline": {"metric": "mae", "direction": "minimize", "value": 0.1, "evidence_ref": "v"}},
    {"baseline": {"metric": "mae_ev", "direction": "maximize", "value": 0.1, "evidence_ref": "v"}},
    {"objective": {"mode": "interval", "target_column": "target", "unit": "eV", "lower": 1, "upper": -1}},
    {"objective": {"mode": "target", "target_column": "target", "unit": "eV"}},
    {"objective": {"mode": "minimize", "target_column": "target", "unit": "eV"}},  # no predictions
])
def test_malformed_budget_never_falls_back_to_unbounded_ranking(tmp_path, budgeted, patch):
    budgeted["request"]["round_budget"].update(patch)
    result = _call(tmp_path, RANK, budgeted)
    assert result["result_status"] != "ok", result
    assert not (result.get("result") or {}).get("snapshot")


def test_budget_through_stdio_and_new_session(tmp_path, budgeted):
    example = skill_example("chem-ml-real-compute-runbook", RANK, case="budgeted-round", reference="feedback.md")
    example["project_root"] = str(tmp_path)
    example["evaluation_request"]["input_preview"] = budgeted["evaluation_request"]["input_preview"]
    assert example["evaluation_request"] == budgeted["evaluation_request"]

    def rpc(tool, arguments):
        with start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}) as p:
            initialize_mcp(p)
            return call_mcp_tool(p, "chem_compute_call_tool", {
                "server": "ml-train", "tool": tool, "execution_mode": "assist",
                "arguments": {"project_root": str(tmp_path), **arguments}}, 2)["result"]

    result = rpc(RANK, example)
    assert result["snapshot"]["bridge"]["round_decision"]["planned_cost"] == 7
    assert result["snapshot"]["bridge"]["ranked_candidate_refs"] == ["candidate.b", "candidate.c"]
    replay = rpc(RESTORE, {k: result[k] for k in ("snapshot", "snapshot_sha256")})
    assert replay["snapshot"] == result["snapshot"]


@pytest.mark.parametrize("linked", [True, False])
def test_verified_validation_group_scope_survives_round_replay(tmp_path, budgeted, linked):
    from test_ml_prediction_evaluation_mcp import FIXTURE, _training

    # Alternating shared structure and reaction IDs connect all four observations.
    request, _, submission = FIXTURE["_case"](tmp_path, linked=linked)
    training = _training(request, submission)
    training.update(benchmark_metric_targets={"rmse": 0.6}, metric_directions={"rmse": "lower_is_better"})
    budgeted["evaluation_request"] = training
    budgeted["request"]["benchmark_payload"]["metrics"] = training["metric_results"]
    result = _call(tmp_path, RANK, budgeted)["result"]
    snapshot = result["snapshot"]
    replay = {"snapshot": snapshot, "snapshot_sha256": result["snapshot_sha256"]}
    restored = _call(tmp_path, RESTORE, replay)["result"]["snapshot"]
    assert restored["bridge"]["ranked_candidate_refs"] == ["candidate.b", "candidate.a"]
    decision = restored["bridge"]["round_decision"]
    assert decision["stop_reason"] is None
    metrics = restored["request"]["training_preview"]["metric_evidence"]
    rmse = next(item for item in metrics if item["metric_name"] == "rmse")
    assert rmse["observed_value"] == 0.5
    assert rmse["meets_target"] is (None if linked else True)
    if linked:
        assert decision["validation_scope"] == rmse["validation_scope"] == "single_group_descriptive_only"
        rmse["meets_target"] = True
        forged = {"snapshot": restored, "snapshot_sha256": durable_state_payload_sha256(restored)}
        assert _call(tmp_path, RESTORE, forged)["result"]["status"] == "BLOCK"
    else:
        assert "validation_scope" not in decision
