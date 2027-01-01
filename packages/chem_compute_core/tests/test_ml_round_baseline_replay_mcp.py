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


def test_stability_cannot_reuse_the_rankings_own_evidence(tmp_path: Path, budgeted: JsonDict) -> None:
    request = budgeted["request"]
    stability = dict(
        previous_top=[["candidate.b"], ["candidate.b"]],
        independent_top=["candidate.b"], evidence_ref="independent.dft",
    )
    request["source_refs"].append(stability["evidence_ref"])
    request["round_budget"]["stability"] = stability
    result = _call(tmp_path, RANK, budgeted)["result"]
    snapshot = result["snapshot"]
    assert snapshot["bridge"]["round_decision"]["stop_reason"] == "ranking_confirmed"
    preview = snapshot["request"]["training_preview"]
    for ref in (
        snapshot["bridge"]["evidence_record"]["evidence_id"], preview["benchmark_summary_ref"],
        preview["metric_evidence_record"]["evidence_id"],
        *(item["evidence_id"] for item in preview["metric_evidence"]),
        request["benchmark_payload"]["benchmark_id"], request["selection_criteria"][0]["evidence_refs"][0],
        preview["model_output_contract"]["model_artifact_ref"],
    ):
        stability["evidence_ref"] = ref
        rejected = _call(tmp_path, RANK, budgeted)["result"]
        assert rejected["status"] == "BLOCK" and "snapshot" not in rejected
        assert "independent" in rejected["message"]
        # Recreate a previously self-consistent stopped snapshot, not a stale budget digest.
        budget = snapshot["request"]["round_budget"]
        budget["stability"]["evidence_ref"] = ref
        snapshot["bridge"]["round_decision"]["budget_sha256"] = durable_state_payload_sha256(budget)
        replay = _call(tmp_path, RESTORE, {
            "snapshot": snapshot, "snapshot_sha256": durable_state_payload_sha256(snapshot),
        })["result"]
        assert replay["status"] == "BLOCK" and "snapshot" not in replay
        assert any("independent" in error["msg"] for error in replay["validation_errors"])


def test_imported_stability_rejects_file_ids_and_digests(tmp_path: Path) -> None:
    from runpy import run_path

    fixtures = run_path(str(
        Path(__file__).resolve().parents[2] / "chem_compute_ml/tests/test_candidate_predictions.py"
    ))
    source, _, submit = fixtures["candidate_case"](tmp_path)
    request, evaluation = fixtures["ranking_request"](source, submit)
    request.pop("training_preview")
    args = {"request": request, "evaluation_request": evaluation}
    rows = request["benchmark_payload"]["candidate_scores"]
    budget = request["round_budget"] = dict(
        unit="label", total=2, spent=0, reserved=0, max_new_parents=2,
        candidates={r["candidate_ref"]: dict(parent_ref=str(i), cost=1) for i, r in enumerate(rows)},
    )
    bridge = _call(tmp_path, RANK, args)["result"]["snapshot"]["bridge"]
    leader = bridge["ranked_candidate_refs"][:1]
    budget["stability"] = dict(
        previous_top=[leader, leader], independent_top=leader, evidence_ref="independent.dft",
    )
    snapshot = _call(tmp_path, RANK, args)["result"]["snapshot"]
    assert snapshot["bridge"]["round_decision"]["stop_reason"] == "ranking_confirmed"
    original = source["evaluation_receipt"]["request"]
    for ref in (
        source["prediction_artifact"]["sha256"], original["prediction_artifact"]["artifact_id"],
        original["prediction_artifact"]["sha256"], original["model_artifact"]["sha256"],
    ):
        budget["stability"]["evidence_ref"] = ref
        rejected = _call(tmp_path, RANK, args)["result"]
        assert rejected["status"] == "BLOCK" and "independent" in rejected["message"]
        saved = snapshot["request"]["round_budget"]
        saved["stability"]["evidence_ref"] = ref
        snapshot["bridge"]["round_decision"]["budget_sha256"] = durable_state_payload_sha256(saved)
        replay = _call(tmp_path, RESTORE, {
            "snapshot": snapshot, "snapshot_sha256": durable_state_payload_sha256(snapshot),
        })["result"]
        assert replay["status"] == "BLOCK" and "snapshot" not in replay
        assert any("independent" in error["msg"] for error in replay["validation_errors"])
