"""Budget and transferred observations use the same protected parent identities."""
from copy import deepcopy

import pytest
from test_ml_candidate_eligibility_mcp import A, B, C, _check, _rank, _restore
from test_ml_known_label_exclusion_mcp import FIXTURE as helpers
from test_ml_round_budget_mcp import budgeted as budgeted
from test_ml_round_budget_mcp import input_request as input_request
from test_ml_round_budget_mcp import ranking_arguments as ranking_arguments
from test_ml_round_target_units_mcp import _generic_metrics, _objective


@pytest.mark.parametrize("field", ["unit", "objective", "evidence_ref"])
def test_budget_units_and_stopping_evidence_need_real_identifiers(tmp_path, budgeted, field):
    _generic_metrics(budgeted)
    req = _objective(budgeted, "eV", row_unit="eV")
    budget = req["round_budget"]
    if field == "unit":
        budget["unit"] = "null"
    elif field == "evidence_ref":
        budget.update(baseline=dict(direction="minimize", metric="mae", value=0.3, evidence_ref="?"))
    else:
        _objective(budgeted, "NaN", row_unit="NaN")
    assert not _rank(tmp_path, budgeted).get("snapshot")


@pytest.mark.parametrize("token", ["?", "UNKNOWN", "None", "NaN", "n/a", "<NA>", "null"])
@pytest.mark.parametrize("place", ["candidates", "known_parent_refs", "held_out_parent_refs"])
def test_placeholders_do_not_create_a_cheap_shared_family(tmp_path, budgeted, token, place):
    budget = _objective(budgeted, "eV", row_unit="eV")["round_budget"]
    budget.update(max_new_parents=1)
    if place == "candidates":
        for item in budget["candidates"].values():
            item["parent_ref"] = token
    else:
        budget[place] = [token]
    result = _rank(tmp_path, budgeted)
    assert result["status"] == "BLOCK" and not result.get("snapshot")


@pytest.mark.parametrize("nested", [False, True])
def test_alias_conflict_and_repair(tmp_path, budgeted, nested):
    req = _objective(budgeted, "eV", row_unit="eV")
    budget = req["round_budget"]
    budget["held_out_parent_refs"] = ["Na"]
    row = req["benchmark_payload"]["candidate_scores"][1]
    ids = row.setdefault("identity_refs", {}) if nested else row
    ids["parent_id"] = "Na"
    assert not _rank(tmp_path, budgeted).get("snapshot")
    budget["candidates"][B]["parent_ref"] = "Na"
    ok = _rank(tmp_path, budgeted)
    _check(ok["snapshot"]["bridge"], [C, A])
    assert _restore(tmp_path, ok)["snapshot"] == ok["snapshot"]
    row["parent_ref"] = "na"
    assert not _rank(tmp_path, budgeted).get("snapshot")
    del req["round_budget"]
    assert not _rank(tmp_path, budgeted).get("snapshot")


@pytest.mark.parametrize(("flags", "reason"), [
    (dict(holdout=True), "held_out"),
    (dict(held_out=True), "held_out"),
    (dict(source_status="failed", status="ok"), "failed"),
    (dict(source_status="pending"), "unverified"),
    (dict(source_verified=False), "unverified"),
    (dict(source_blockers=["missing"]), "blocked"),
    (dict(electronic_converged=False), "unconverged"),
    (dict(scf_status="not_converged"), "unconverged"),
    (dict(identity_refs=dict(parent_id="unknown")), "unverified"),
    (dict(eligibility=dict(holdout=True)), "held_out"),
])
def test_skip_before_baseline_quota_and_stability(tmp_path, budgeted, flags, reason):
    req = _objective(budgeted, "eV", row_unit="eV")
    req["benchmark_payload"]["candidate_scores"][1].update(flags)
    budget = req["round_budget"]
    budget.update(total=7, max_new_parents=1, stability={
        "previous_top": [[B], [B]], "independent_top": [B], "evidence_ref": "previous"
    })
    result = _rank(tmp_path, budgeted)
    bridge = result["snapshot"]["bridge"]
    _check(bridge, [C])
    assert bridge["round_decision"]["planned_cost"] == 3
    assert bridge["eligibility_exclusions"] == {B: reason}
    assert _restore(tmp_path, result)["snapshot"] == result["snapshot"]


def test_failed_rotation_is_local_but_held_out_rotation_protects_its_parent(tmp_path, budgeted):
    req = _objective(budgeted, "eV", row_unit="eV")
    req["round_budget"]["candidates"][C]["parent_ref"] = "b"
    _, first, sibling = req["benchmark_payload"]["candidate_scores"]
    first.update(source_status="failed", parent_id="b")
    sibling.update(parent_ref="b", holdout=False, source_status="ok")
    _check(_rank(tmp_path, budgeted)["snapshot"]["bridge"], [C, A])
    first["holdout"] = True
    result = _rank(tmp_path, budgeted)
    _check(result["snapshot"]["bridge"], [A])
    assert result["snapshot"]["bridge"]["round_decision"]["planned_cost"] == 2
    req.pop("round_budget")
    _check(_rank(tmp_path, budgeted)["snapshot"]["bridge"], [A])


def test_nested_holdout_protects_rotations_even_when_source_failed(tmp_path, budgeted):
    req = _objective(budgeted, "eV", row_unit="eV")
    req["round_budget"]["candidates"][C]["parent_ref"] = "b"
    _, first, sibling = req["benchmark_payload"]["candidate_scores"]
    first.update(source_status="failed", identity_refs={"parent_id": "b", "holdout": "true"})
    sibling.update(parent_id="b")
    _check(_rank(tmp_path, budgeted)["snapshot"]["bridge"], [A])
    first.update(identity_refs={"parent_id": "b"}, holdout="?", held_out=True)
    _check(_rank(tmp_path, budgeted)["snapshot"]["bridge"], [A])


def test_partial_cost_manifest_does_not_drop_held_parent(tmp_path, budgeted):
    req = _objective(budgeted, "eV", row_unit="eV")
    costs = req["round_budget"]["candidates"]
    costs[C]["parent_ref"] = "b"
    req["benchmark_payload"]["candidate_scores"][1].update(parent_id="b", holdout=True)
    del costs[B]
    result = _rank(tmp_path, budgeted)
    bridge = result["snapshot"]["bridge"]
    _check(bridge, [A])
    assert bridge["eligibility_exclusions"] == {B: "held_out", C: "held_out"}
    assert bridge["round_decision"]["skipped"] == {"held_out": 2}
    assert _restore(tmp_path, result)["snapshot"] == result["snapshot"]
    costs[B] = {"parent_ref": "renamed", "cost": 1}
    assert not _rank(tmp_path, budgeted).get("snapshot")
    del costs[B]
    req["benchmark_payload"]["candidate_scores"][1]["parent_ref"] = "unknown"
    assert not _rank(tmp_path, budgeted).get("snapshot")


def test_pool_parent_alias_and_source_flags_survive_prediction_transfer(tmp_path):
    fixture = helpers["FIXTURE"]
    req, payload, case = fixture["candidate_case"](tmp_path)
    table = helpers["_rows"](req)
    for row in table:
        row.update(parent_id="Na", source_status="ok", holdout="false")
    table[0]["source_status"] = "failed"
    helpers["_pool"](req, payload, tmp_path, table)
    ranking, evaluation = fixture["ranking_request"](req, case)
    ranking.pop("training_preview")
    args = dict(request=ranking, evaluation_request=evaluation)
    rows = ranking["benchmark_payload"]["candidate_scores"]
    assert [r["candidate_ref"] for r in rows] == ["candidate.B"]
    assert rows[0]["parent_ref"] == "Na"
    assert set(rows[0]["identity_refs"]) == set(req["identity_columns"])
    ranking["round_budget"] = dict(
        unit="labels", total=3, spent=1, reserved=0, max_new_parents=2,
        candidates={r["candidate_ref"]: dict(parent_ref="Na", cost=1) for r in table},
    )
    result = _rank(tmp_path, args)
    _check(result["snapshot"]["bridge"], ["candidate.B"])
    renamed = deepcopy(args)
    renamed["request"]["round_budget"]["candidates"]["candidate.B"]["parent_ref"] = "other"
    assert not _rank(tmp_path, renamed).get("snapshot")
    table[0]["holdout"] = "true"
    helpers["_pool"](req, payload, tmp_path, table)
    assert _restore(tmp_path, result)["status"] == "BLOCK"
    assert not fixture["import_candidates"](req).eligible_candidate_scores
    table[0].update(source_status="ok", holdout="false")
    payload["predictions"][0]["source_status"] = "failed"
    helpers["_pool"](req, payload, tmp_path, table)
    assert [c.candidate_ref for c in fixture["import_candidates"](req).eligible_candidate_scores] == ["candidate.B"]
