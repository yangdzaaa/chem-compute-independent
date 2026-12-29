"""Non-qualifying candidates must never become affordable calculation proposals."""
from copy import deepcopy

import pytest
from chem_compute_core.durable_state import durable_state_payload_sha256 as digest
from test_ml_known_label_exclusion_mcp import FIXTURE as helpers
from test_ml_known_label_exclusion_mcp import _enqueue_arguments
from test_ml_ranking_mcp import _call
from test_ml_round_budget_mcp import RANK, RESTORE
from test_ml_round_budget_mcp import budgeted as budgeted
from test_ml_round_budget_mcp import input_request as input_request
from test_ml_round_budget_mcp import ranking_arguments as ranking_arguments
from test_ml_round_target_units_mcp import _objective

from chem_compute_ml import MlPredictionProvenance

A, B, C = "candidate.a", "candidate.b", "candidate.c"


def _rank(project, request):
    result = _call(project, RANK, request)["result"]
    assert not result["runner_dispatch_permitted"] and not result["side_effects_executed"]
    return result


def _restore(project, result):
    snapshot = result["snapshot"]
    return _call(project, RESTORE, {"snapshot": snapshot, "snapshot_sha256": digest(snapshot)})["result"]


def _check(bridge, names):
    assert bridge["ranked_candidate_refs"] == names
    assert [p["candidate_ref"] for p in bridge["campaign_task_proposals"]] == names
    assert bridge["external_evaluation_request_preview"]["candidate_refs"] == names
    if names:
        assert bridge["external_evaluation_request"]["candidate_refs"] == names
    else:
        assert not bridge["external_evaluation_request"] and not bridge["active_learning_rank_ready"]


@pytest.mark.parametrize(("changes", "reason"), [
    ({"eligible": False}, "ineligible"),
    ({"status": "failed"}, "failed"),
    ({"blockers": ["failed"]}, "blocked"),
    ({"verified": False}, "unverified"),
    ({"converged": False}, "unconverged"),
    ({"valid": False}, "invalid"),
    ({"eligible": True, "status": "unverified"}, "unverified"),
    ({"eligible": True, "status": "ok", "blockers": ["bad"]}, "blocked"),
    ({"status": "ready", "verified": False}, "unverified"),
    ({"status": "in_progress"}, "unverified"),
    ({"eligible": "false"}, "unverified"),
    ({"eligible": 1}, "unverified"),
    ({"blockers": False}, "unverified"),
    ({"status": None}, "unverified"),
    ({"identity_refs": {"eligible": "false"}}, "ineligible"),
])
def test_skips_before_budget_stability_and_top_k(tmp_path, budgeted, changes, reason):
    req = _objective(budgeted, "eV", row_unit="eV")
    req["top_k"] = 1
    req["round_budget"]["stability"] = dict(
        previous_top=[[B], [B]], independent_top=[B], evidence_ref="previous",
    )
    req["benchmark_payload"]["candidate_scores"][1].update(changes)
    result = _rank(tmp_path, budgeted)
    bridge = result["snapshot"]["bridge"]
    _check(bridge, [C])
    assert bridge["eligibility_exclusions"] == {B: reason}
    decision = bridge["round_decision"]
    assert decision["skipped"] == {reason: 1}
    assert decision["planned_cost"] == 3 and decision["remaining_after_plan"] == 43
    assert decision["new_parent_refs"] == ["c"]
    assert _restore(tmp_path, result)["snapshot"] == result["snapshot"]
    del req["round_budget"]
    _check(_rank(tmp_path, budgeted)["snapshot"]["bridge"], [C])


def test_no_usable_candidates_no_spend_and_recovery(tmp_path, budgeted):
    req = _objective(budgeted, "eV", row_unit="eV")
    rows = req["benchmark_payload"]["candidate_scores"]
    for row in rows:
        row.update(eligible=False)
    failed = _rank(tmp_path, budgeted)
    assert failed["status"] == "BLOCK"
    bridge = failed["snapshot"]["bridge"]
    _check(bridge, [])
    decision = bridge["round_decision"]
    assert decision["stop_reason"] == "no_eligible_candidates"
    assert decision["planned_cost"] == 0 and decision["skipped"] == {"ineligible": 3}
    assert _restore(tmp_path, failed)["snapshot"] == failed["snapshot"]
    rows[2].update(eligible=True, status="ok", blockers=[], verified=True)
    restored = _rank(tmp_path, budgeted)
    _check(restored["snapshot"]["bridge"], [C])
    restored["snapshot"]["bridge"]["eligibility_exclusions"].clear()
    assert _restore(tmp_path, restored)["status"] == "BLOCK"


def test_ineligible_sibling_does_not_consume_parent_or_trigger_fallback(tmp_path, budgeted):
    req = _objective(budgeted, "eV", row_unit="eV")
    budget = req["round_budget"]
    budget.update(max_new_parents=1, total=7)
    budget["candidates"][C]["parent_ref"] = "b"
    rows = req["benchmark_payload"]["candidate_scores"]
    rows[1].update(status="failed")
    rows[1].pop("uncertainty")
    budget["objective"]["max_uncertainty"] = .2
    first = _rank(tmp_path, budgeted)["snapshot"]["bridge"]
    _check(first, [C])
    assert first["round_decision"]["new_parent_refs"] == ["b"]
    assert first["round_decision"]["remaining_after_plan"] == 0
    budget["held_out_parent_refs"] = ["b"]
    second = _rank(tmp_path, budgeted)["snapshot"]["bridge"]
    _check(second, [A])
    assert sum(second["round_decision"]["skipped"].values()) == 2
    assert second["round_decision"]["planned_cost"] == 2
    rows[1]["unit"] = "seconds"
    assert _rank(tmp_path, budgeted)["status"] == "BLOCK"


@pytest.fixture
def siblings(tmp_path):
    fixture = helpers["FIXTURE"]
    request, payload, case = fixture["candidate_case"](tmp_path)
    rows = helpers["_rows"](request)
    rows[0].update(status="failed", eligible="true", parent_ref="shared")
    rows[1].update(status="ok", eligible="true", parent_ref="shared")
    helpers["_pool"](request, payload, tmp_path, rows)
    req, evaluation = fixture["ranking_request"](request, case)
    req.pop("training_preview")
    args = {"request": req, "evaluation_request": evaluation}
    req["round_budget"] = dict(
        unit="labels", total=3, spent=0, reserved=0, max_new_parents=1,
        candidates={r["candidate_ref"]: dict(parent_ref="shared", cost=1) for r in rows},
    )
    return args, request, payload, rows


def test_file_flags_and_parent_survive_import_without_being_identity_columns(tmp_path, siblings):
    args, request, payload, rows = siblings
    req = args["request"]
    receipt = helpers["FIXTURE"]["import_candidates"](request)
    assert len(receipt.candidate_scores) == 2
    assert [c.candidate_ref for c in receipt.eligible_candidate_scores] == ["candidate.B"]
    assert receipt.candidate_scores[1].parent_ref == "shared"
    assert set(receipt.candidate_scores[1].identity_refs) == set(request["identity_columns"])
    result = _rank(tmp_path, args)
    bridge = result["snapshot"]["bridge"]
    _check(bridge, ["candidate.B"])
    assert bridge["eligibility_exclusions"] == {"candidate.A": "failed"}
    assert bridge["round_decision"]["skipped"] == {"failed": 1}
    assert bridge["round_decision"]["planned_cost"] == 1
    assert _restore(tmp_path, result)["snapshot"] == result["snapshot"]
    reattached = deepcopy(args)
    removed = reattached["request"].pop("candidate_predictions")
    reattached["request"]["benchmark_payload"]["candidate_scores"] = removed["candidate_scores"]
    assert _rank(tmp_path, reattached)["status"] == "BLOCK"
    # Even if only the full score table is transferred, the veto travels with the row.
    reattached["request"]["benchmark_payload"].pop("eligibility_exclusions")
    assert removed["candidate_scores"][0]["eligible"] is False
    _check(_rank(tmp_path, reattached)["snapshot"]["bridge"], ["candidate.B"])
    proposal = bridge["campaign_task_proposals"][0]
    provenance = deepcopy(proposal["prediction_provenance"])
    provenance["candidate_prediction_binding"]["candidate"] = removed["candidate_scores"][0]
    with pytest.raises(ValueError, match="ineligible predictions"):
        MlPredictionProvenance.model_validate(provenance)
    tampered = deepcopy(result)
    tampered["snapshot"]["request"]["candidate_predictions"]["eligibility_exclusions"].clear()
    assert _restore(tmp_path, tampered)["status"] == "BLOCK"
    req["round_budget"]["candidates"].pop("candidate.A")
    _check(_rank(tmp_path, args)["snapshot"]["bridge"], ["candidate.B"])
    req["round_budget"]["candidates"]["candidate.B"]["parent_ref"] = "renamed"
    assert _rank(tmp_path, args)["status"] == "BLOCK"
    rows[0].update(status="ok")
    helpers["_pool"](request, payload, tmp_path, rows)
    assert _restore(tmp_path, result)["status"] == "BLOCK"


def test_shared_parent_does_not_change_queue_identity_or_allow_duplicate(tmp_path, siblings, monkeypatch):
    args, request, _, _ = siblings
    evidence = tmp_path.parent / (tmp_path.name + "-evidence")
    evidence.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(evidence))
    ranked = _rank(tmp_path, args)
    enqueue = _enqueue_arguments(tmp_path, args, ranked)
    admitted = _call(tmp_path, "ml_train_enqueue_candidate", enqueue)["result"]
    assert admitted["queue_record_verified"] and not admitted["runner_dispatch_permitted"]
    spec = admitted["task"]["spec"]
    assert spec["task_payload"]["candidate_ref"] == "candidate.B"
    args["request"]["request_id"] += ".next"
    current = _rank(tmp_path, args)
    check = dict(
        snapshot=current["snapshot"], snapshot_sha256=current["snapshot_sha256"],
        queue_database_path=enqueue["queue_database_path"], campaign_id=enqueue["campaign_id"],
        graph_id=enqueue["graph_id"], engine_family=enqueue["engine_family"],
        queued_rankings=[dict(task_id=spec["task_id"], spec_sha256=digest(spec),
                              snapshot=ranked["snapshot"], snapshot_sha256=ranked["snapshot_sha256"])],
        match_policy=dict(method_profile_ref="method.ml.queued-identity-check.v1",
                          identity_columns=request["identity_columns"], excluded_states=["pending", "ready"],
                          source_refs=["source.synthetic.policy"]),
    )
    result = _call(tmp_path, "ml_train_check_queued_candidates",
                   dict(request=check, request_sha256=digest(check)))["result"]
    assert result["retained_candidate_refs"] == [] and not result["queue_mutation_performed"]
    assert result["excluded_proposal_ids"] == [
        current["snapshot"]["bridge"]["campaign_task_proposals"][0]["proposal_id"]
    ]


@pytest.mark.parametrize(("flags", "reason"), [
    ({"eligible": False}, "ineligible"),
    ({"blockers": ["failed"]}, "blocked"),
    ({"eligible": True, "status": "unverified"}, "unverified"),
    ({"status": "success", "converged": False}, "unconverged"),
])
def test_rehashed_file_flags_cannot_override_a_blocked_pool(tmp_path, flags, reason):
    fixture = helpers["FIXTURE"]
    request, payload, case = fixture["candidate_case"](tmp_path)
    first, second = payload["predictions"]
    first.update(flags)
    second.update(eligible=True, status="ok", verified=True, blockers=[])
    fixture["rewrite_candidates"](request, payload, tmp_path)
    req, evaluation = fixture["ranking_request"](request, case)
    req.pop("training_preview")
    args = dict(request=req, evaluation_request=evaluation)
    valid = _rank(tmp_path, args)
    _check(valid["snapshot"]["bridge"], ["candidate.B"])
    assert valid["snapshot"]["bridge"]["eligibility_exclusions"] == {"candidate.A": reason}
    rows = helpers["_rows"](request)
    rows[0].update(eligible="true", blockers="[]")
    rows[1].update(eligible="true", blockers='["dissociation"]')
    helpers["_pool"](request, payload, tmp_path, rows)
    assert _restore(tmp_path, valid)["status"] == "BLOCK"
    receipt = fixture["import_candidates"](request)
    assert not receipt.eligible_candidate_scores
    assert receipt.eligibility_exclusions == {"candidate.A": reason, "candidate.B": "blocked"}
    first["uncertainty"] = -1
    fixture["rewrite_candidates"](request, payload, tmp_path)
    with pytest.raises(ValueError, match="uncertainty"):
        fixture["import_candidates"](request)


def test_rejected_prediction_without_a_score_does_not_drop_a_valid_sibling(tmp_path, budgeted):
    request = _objective(budgeted, "eV", row_unit="eV")
    scores = request["benchmark_payload"]["candidate_scores"]
    scores[1] = dict(candidate_ref=B, status="failed")
    result = _rank(tmp_path, budgeted)
    _check(result["snapshot"]["bridge"], [C, A])
    assert result["snapshot"]["bridge"]["round_decision"]["planned_cost"] == 5
    scores[1]["status"] = "ok"
    assert _rank(tmp_path, budgeted)["status"] == "BLOCK"


def test_round_entry_enforces_eligibility_without_a_bridge(tmp_path, budgeted):
    from chem_compute_ml.round_budget import RoundBudget, select_round

    req = _objective(budgeted, "eV", row_unit="eV")
    ranked = req["benchmark_payload"]["candidate_scores"]
    ranked[1]["eligible"] = False
    selected, decision = select_round(
        RoundBudget.model_validate(req["round_budget"]), ranked, 3,
        req["benchmark_payload"]["metrics"], metric_directions={}, target_column="target",
        model_unit="eV", uncertainty_field="uncertainty",
    )
    assert [r["candidate_ref"] for r in selected] == [C, A]
    assert decision.skipped == {"ineligible": 1} and decision.planned_cost == 5


def test_rehashed_direct_snapshot_cannot_restore_disqualified_winner(tmp_path, budgeted):
    _objective(budgeted, "eV", row_unit="eV")
    result = _rank(tmp_path, budgeted)
    snapshot = result["snapshot"]
    _check(snapshot["bridge"], [B, C, A])
    assert "eligibility_exclusions" not in snapshot["bridge"]
    snapshot["request"]["benchmark_payload"]["candidate_scores"][1]["verified"] = False
    rejected = _restore(tmp_path, result)
    assert rejected["status"] == "BLOCK" and not rejected.get("snapshot")


def test_batch_hold_and_nested_negative_flags_override_positive_rows(tmp_path, budgeted):
    req = _objective(budgeted, "eV", row_unit="eV")
    payload = req["benchmark_payload"]
    payload["eligible"] = False
    result = _rank(tmp_path, budgeted)
    assert result["status"] == "BLOCK"
    _check(result["snapshot"]["bridge"], [])
    payload["eligible"] = True
    payload["candidate_scores"][1]["eligibility"] = {"verified": False}
    _check(_rank(tmp_path, budgeted)["snapshot"]["bridge"], [C, A])


def test_no_outsider_can_draw_budget(tmp_path, budgeted):
    req = _objective(budgeted, "eV", row_unit="eV")
    row = req["benchmark_payload"]["candidate_scores"][1]
    row["status"] = "failed"
    req["round_budget"]["candidates"]["outsider"] = dict(parent_ref="x", cost=1)
    assert _rank(tmp_path, budgeted)["status"] == "BLOCK"


def test_known_label_and_failed_are_independent_filters(tmp_path):
    fixture = helpers["FIXTURE"]
    request, payload, case = helpers["case"](tmp_path)
    request["known_label_exclusion"] = helpers["policy"]()
    payload["predictions"][1]["status"] = "failed"
    fixture["rewrite_candidates"](request, payload, tmp_path)
    req, evaluation = fixture["ranking_request"](request, case)
    req.pop("training_preview")
    receipt = req["candidate_predictions"]
    assert [r["candidate_ref"] for r in receipt["exclusions"]] == ["candidate.A"]
    assert receipt["eligibility_exclusions"] == {"candidate.B": "failed"}
    assert len(receipt["candidate_scores"]) == 2 and not req["benchmark_payload"]["candidate_scores"]
    result = _rank(tmp_path, dict(request=req, evaluation_request=evaluation))
    assert result["status"] == "BLOCK"
    _check(result["snapshot"]["bridge"], [])
    assert _restore(tmp_path, result)["snapshot"] == result["snapshot"]


@pytest.mark.parametrize("limited", [False, True])
def test_no_budget_or_slot_charged_for_missing_uncertainty(tmp_path, budgeted, limited):
    req = _objective(budgeted, "eV", row_unit="eV")
    budget = req["round_budget"]
    budget.update(total=8, max_new_parents=1)
    if limited:
        budget["objective"]["max_uncertainty"] = 0.2
    rows = req["benchmark_payload"]["candidate_scores"]
    rows[1].pop("uncertainty")
    result = _rank(tmp_path, budgeted)
    bridge = result["snapshot"]["bridge"]
    _check(bridge, [C])
    decision = bridge["round_decision"]
    assert decision["planned_cost"] == 3 and decision["remaining_after_plan"] == 1
    assert decision["new_parent_refs"] == ["c"]
    assert decision["skipped"] == {"missing_uncertainty": 1, "new_parent_limit": 1}
    assert _restore(tmp_path, result)["snapshot"] == result["snapshot"]


def test_failed_row_without_prediction_keeps_explicit_unit_checks(tmp_path, budgeted):
    req = _objective(budgeted, "eV", row_unit="eV")
    rows = req["benchmark_payload"]["candidate_scores"]
    rows[1].clear()
    rows[1].update(candidate_ref=B, status="failed", uncertainty_unit="seconds")
    assert _rank(tmp_path, budgeted)["status"] == "BLOCK"
    rows[1]["uncertainty_unit"] = "eV"
    _check(_rank(tmp_path, budgeted)["snapshot"]["bridge"], [C, A])
    for row in rows:
        row.update(eligible=False)
        row.pop("prediction", None)
    req["round_budget"]["objective"]["unit"] = "kJ/mol"
    assert not _rank(tmp_path, budgeted).get("snapshot")


@pytest.mark.parametrize("status", ["partial", "partial_failed"])
def test_partial_batch_requires_individual_success_and_never_overrides_a_hold(tmp_path, budgeted, status):
    req = _objective(budgeted, "eV", row_unit="eV")
    payload = req["benchmark_payload"]
    payload["status"] = status
    first, second, third = payload["candidate_scores"]
    first.update(status="ok")
    second.update(status="failed", acquisition=None, prediction=None, uncertainty=None)
    third.update(eligible=True)
    result = _rank(tmp_path, budgeted)
    bridge = result["snapshot"]["bridge"]
    _check(bridge, [A])
    assert bridge["eligibility_exclusions"] == {B: "failed", C: "unverified"}
    assert bridge["round_decision"]["planned_cost"] == 2
    payload["blockers"] = ["check batch"]
    _check(_rank(tmp_path, budgeted)["snapshot"]["bridge"], [])
    payload["blockers"] = []
    second["status"] = "ok"
    assert not _rank(tmp_path, budgeted).get("snapshot")


def test_unbudgeted_whitespace_cannot_alias_an_excluded_candidate(tmp_path, budgeted):
    req = _objective(budgeted, "eV", row_unit="eV")
    req.pop("round_budget")
    _, failed, other = req["benchmark_payload"]["candidate_scores"]
    failed.update(status="failed")
    other.update(candidate_ref=B + " ")
    assert _rank(tmp_path, budgeted)["status"] == "BLOCK"
