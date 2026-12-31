"""A recovered ranking must use the same baseline inputs as a new request."""

from collections.abc import Callable
from pathlib import Path

from chem_compute_core.durable_state import durable_state_payload_sha256
from chem_compute_core.runtime_support import JsonDict
from test_ml_ranking_mcp import _call as invoke
from test_ml_ranking_mcp import ranking_arguments as ranking_arguments
from test_ml_round_budget_mcp import RANK, RESTORE
from test_ml_round_budget_mcp import budgeted as budgeted
from test_ml_training_preview_mcp import input_request as input_request

_call: Callable[[Path, str, JsonDict], JsonDict] = invoke


def test_reentry_preserves_spent_parent_slot_and_pending_sibling(
    tmp_path: Path, budgeted: JsonDict,
) -> None:
    budget = budgeted["request"]["round_budget"]
    budget["candidates"]["candidate.c"]["parent_ref"] = "b"
    budget.update(
        total=30, spent=7, reserved=1, max_new_parents=0,
        known_parent_refs=["b"], exclude_candidates=["candidate.b"],
    )
    result = _call(tmp_path, RANK, budgeted)["result"]
    bridge = result["snapshot"]["bridge"]
    assert bridge["ranked_candidate_refs"] == ["candidate.c"]
    assert bridge["round_decision"]["new_parent_refs"] == []
    assert bridge["round_decision"]["remaining_after_plan"] == 19
    budget.update(reserved=4, exclude_candidates=["candidate.b", "candidate.c"])
    result = _call(tmp_path, RANK, budgeted)["result"]
    bridge = result["snapshot"]["bridge"]
    assert result["status"] == "BLOCK" and not bridge["campaign_task_proposals"]
    assert bridge["round_decision"]["stop_reason"] == "new_parent_limit"
    assert bridge["round_decision"]["remaining_after_plan"] == 19
    assert not result["runner_dispatch_permitted"]


def test_baseline_requires_independent_evaluation_direction(tmp_path: Path, budgeted: JsonDict) -> None:
    evaluation = budgeted["evaluation_request"]
    evaluation.update(benchmark_metric_targets={}, metric_directions={})
    assert _call(tmp_path, RANK, budgeted)["result"]["status"] == "ok"
    budgeted["request"]["round_budget"]["baseline"] = dict(
        metric="mae_ev", direction="maximize", value=0.1, evidence_ref="validation.mean",
    )
    rejected = _call(tmp_path, RANK, budgeted)["result"]
    assert rejected["status"] == "BLOCK" and "snapshot" not in rejected
    assert "explicit evaluation metric direction" in rejected["message"]
    assert not rejected["runner_dispatch_permitted"]


def test_replayed_baseline_cannot_disagree_with_reported_metric(tmp_path: Path, budgeted: JsonDict) -> None:
    budgeted["request"]["round_budget"]["baseline"] = dict(
        metric="mae_ev", direction="minimize", value=0.3, evidence_ref="validation.mean",
    )
    snapshot = _call(tmp_path, RANK, budgeted)["result"]["snapshot"]
    assert snapshot["bridge"]["campaign_task_proposals"]
    snapshot["request"]["benchmark_payload"]["metrics"]["mae_ev"] = 0.8
    snapshot["bridge"]["benchmark_metrics"]["mae_ev"] = 0.8
    replay = _call(tmp_path, RESTORE, {
        "snapshot": snapshot, "snapshot_sha256": durable_state_payload_sha256(snapshot),
    })["result"]
    assert replay["status"] == "BLOCK" and "snapshot" not in replay
    assert any(
        "baseline metric must match" in error["msg"] for error in replay["validation_errors"]
    )
    assert not replay["runner_dispatch_permitted"]


def test_equal_baseline_stays_stopped_after_reopening(tmp_path: Path, budgeted: JsonDict) -> None:
    budgeted["request"]["round_budget"]["baseline"] = dict(
        metric="mae_ev", direction="minimize", value=0.2, evidence_ref="validation.mean",
    )
    result = _call(tmp_path, RANK, budgeted)["result"]
    replay = _call(tmp_path, RESTORE, {
        key: result[key] for key in ("snapshot", "snapshot_sha256")
    })["result"]
    assert replay["snapshot"] == result["snapshot"]
    for response in (result, replay):
        bridge = response["snapshot"]["bridge"]
        assert bridge["round_decision"]["stop_reason"] == "baseline_not_improved"
        assert bridge["round_decision"]["planned_cost"] == 0
        assert not bridge["campaign_task_proposals"] and not bridge["external_evaluation_request"]
        assert not response["runner_dispatch_permitted"]
