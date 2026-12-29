"""End-to-end round objectives must compare one physical quantity at one scale."""

from copy import deepcopy
from pathlib import Path
from runpy import run_path

import pytest
from chem_compute_core.durable_state import durable_state_payload_sha256
from test_ml_ranking_mcp import _call
from test_ml_round_budget_mcp import RANK, RESTORE
from test_ml_round_budget_mcp import budgeted as budgeted
from test_ml_round_budget_mcp import input_request as input_request
from test_ml_round_budget_mcp import ranking_arguments as ranking_arguments


def _objective(args, unit, *, row_unit=None):
    request = args["request"]
    request["round_budget"].update(
        total=50, max_new_parents=3,
        objective=dict(mode="target", value=1.2, target_column="target", unit=unit),
    )
    for row, value in zip(
        request["benchmark_payload"]["candidate_scores"], (-1.0, 2.0, 0.0), strict=True,
    ):
        row["prediction"] = value
        if row_unit:
            row["unit"] = row_unit
    return request


def _generic_metrics(args):
    args["evaluation_request"].update(
        metrics=["mae"], metric_results={"mae": 0.2}, metric_directions={"mae": "lower_is_better"},
        benchmark_metric_targets={"mae": 0.25},
    )
    args["request"]["benchmark_payload"]["metrics"] = {"mae": 0.2}


def _blocked(result):
    assert result["status"] == "BLOCK" and not result.get("snapshot")
    assert not result["runner_dispatch_permitted"]
    assert "unit" in str([result.get("message"), result.get("validation_errors")])


@pytest.mark.parametrize("wrong", ["kJ/mol", "meV", "seconds", "eV/angstrom", "dimensionless"])
@pytest.mark.parametrize("row_unit", [None, "eV"])
def test_target_is_not_a_unit_conversion(tmp_path, budgeted, wrong, row_unit):
    _objective(budgeted, wrong, row_unit=row_unit)
    _blocked(_call(tmp_path, RANK, budgeted)["result"])
    budgeted["request"]["round_budget"]["objective"]["unit"] = "eV"
    bridge = _call(tmp_path, RANK, budgeted)["result"]["snapshot"]["bridge"]
    assert bridge["ranked_candidate_refs"] == ["candidate.b", "candidate.c", "candidate.a"]
    assert bridge["round_decision"]["unit"] == "core_minute"


@pytest.mark.parametrize(("declared", "objective"), [
    ("1", "dimensionless"), ("dimensionless", "1"), ("eV", "eV"), ("kJ/mol", "kJ/mol"),
    ("seconds", "seconds"),
])
def test_unit_contract_survives_snapshot_and_ignores_score_unit(
    tmp_path, budgeted, declared, objective,
):
    _generic_metrics(budgeted)
    request = _objective(budgeted, objective)
    request["benchmark_payload"]["score_unit"] = "dimensionless"
    budgeted["evaluation_request"]["model_output_contract"]["target_unit"] = declared
    result = _call(tmp_path, RANK, budgeted)["result"]
    snapshot = result["snapshot"]
    assert snapshot["request"]["training_preview"]["model_output_contract"]["target_unit"] == declared
    replay = {"snapshot": snapshot, "snapshot_sha256": result["snapshot_sha256"]}
    assert _call(tmp_path, RESTORE, replay)["result"]["snapshot"] == snapshot
    snapshot["request"]["round_budget"]["objective"]["unit"] = "eV/angstrom"
    replay["snapshot_sha256"] = durable_state_payload_sha256(snapshot)
    _blocked(_call(tmp_path, RESTORE, replay)["result"])


def test_label_unit_from_training_is_bound_before_and_after_replay(tmp_path, budgeted, input_request):
    _generic_metrics(budgeted)
    request = _objective(budgeted, "eV")
    source = deepcopy(input_request)
    source["target_spec"]["unit"] = "eV"
    prepared = _call(tmp_path, "ml_train_prepare_inputs", {"request": source})["result"]
    evaluation = budgeted["evaluation_request"]
    evaluation["input_preview"] = prepared["preview"]
    result = _call(tmp_path, RANK, budgeted)["result"]
    contract = result["snapshot"]["request"]["training_preview"]["model_output_contract"]
    assert contract["target_unit"] == "eV"
    request["round_budget"]["objective"]["unit"] = "seconds"
    _blocked(_call(tmp_path, RANK, budgeted)["result"])
    evaluation["model_output_contract"]["target_unit"] = "seconds"
    _blocked(_call(tmp_path, RANK, budgeted)["result"])


@pytest.mark.parametrize("field", ["unit", "prediction_unit", "target_unit", "uncertainty_unit"])
@pytest.mark.parametrize("invalid", ["kJ/mol", "unknown", "", 1, None])
def test_mixed_or_invalid_row_units_fail_before_filtering(tmp_path, budgeted, field, invalid):
    req = _objective(budgeted, "eV", row_unit="eV")
    req["round_budget"].update(held_out_parent_refs=["c"])
    req["round_budget"]["objective"]["max_uncertainty"] = 0.2
    req["benchmark_payload"]["candidate_scores"][-1][field] = invalid
    _blocked(_call(tmp_path, RANK, budgeted)["result"])


def test_missing_unit_requires_independent_evidence_for_each_prediction(tmp_path, budgeted):
    _generic_metrics(budgeted)
    req = _objective(budgeted, "eV")
    _blocked(_call(tmp_path, RANK, budgeted)["result"])
    rows = req["benchmark_payload"]["candidate_scores"]
    rows[0]["unit"] = "eV"
    _blocked(_call(tmp_path, RANK, budgeted)["result"])
    req["benchmark_payload"]["target_unit"] = "eV"
    assert _call(tmp_path, RANK, budgeted)["result"]["status"] == "ok"
    req["benchmark_payload"]["target_unit"] = "seconds"
    _blocked(_call(tmp_path, RANK, budgeted)["result"])
    del req["round_budget"]["objective"]
    del req["benchmark_payload"]["target_unit"]
    for row in rows:
        row.pop("unit", None)
        row.pop("prediction")
    assert _call(tmp_path, RANK, budgeted)["result"]["status"] == "ok"


def test_imported_model_predictions_override_neither_contract_nor_objective(tmp_path):
    fixtures = run_path(str(
        Path(__file__).resolve().parents[2] / "chem_compute_ml/tests/test_candidate_predictions.py"
    ))
    source, _, submit = fixtures["candidate_case"](tmp_path)
    request, evaluation = fixtures["ranking_request"](source, submit)
    request.pop("training_preview")
    args = {"request": request, "evaluation_request": evaluation}
    contract = evaluation["model_output_contract"]
    contract["target_unit"] = "seconds"
    _blocked(_call(tmp_path, RANK, args)["result"])
    contract.pop("target_unit")
    rows = request["benchmark_payload"]["candidate_scores"]
    request["round_budget"] = dict(
        unit="label", total=2, spent=0, reserved=0, max_new_parents=2,
        candidates={r["candidate_ref"]: dict(parent_ref=str(i), cost=1) for i, r in enumerate(rows)},
        objective=dict(mode="minimize", unit="kJ/mol", target_column=contract["target_column"]),
    )
    _blocked(_call(tmp_path, RANK, args)["result"])
    request["round_budget"]["objective"]["unit"] = source["target_unit"]
    result = _call(tmp_path, RANK, args)["result"]
    assert result["status"] == "ok"
    proposals = result["snapshot"]["bridge"]["campaign_task_proposals"]
    assert len(proposals) == 2
    assert all(
        p["prediction_provenance"]["candidate_prediction_binding"]["target_unit"] == "eV"
        for p in proposals
    )


def test_interval_target_unit_cannot_be_relabelled_by_candidate_import(tmp_path):
    tests = Path(__file__).resolve().parents[2] / "chem_compute_ml/tests"
    fixtures = run_path(str(tests / "test_candidate_predictions.py"))
    intervals = run_path(str(tests / "test_prediction_intervals.py"))
    request, payload, _ = fixtures["candidate_case"](tmp_path)
    interval_request, _, _ = intervals["_case"](tmp_path)
    receipt = intervals["_evaluate"](interval_request)
    request["evaluation_receipt"] = receipt.model_dump(mode="json")
    payload["evaluation_receipt_sha256"] = receipt.receipt_sha256
    request["target_unit"] = payload["target_unit"] = "kJ/mol"
    fixtures["rewrite_candidates"](request, payload, tmp_path)
    with pytest.raises(ValueError, match="target unit"):
        fixtures["import_candidates"](request)


@pytest.mark.parametrize("origin", ["parent_ref", "identity_refs"])
def test_budget_cannot_reassign_a_reserved_parent(tmp_path, budgeted, origin):
    req = _objective(budgeted, "eV", row_unit="eV")
    budget = req["round_budget"]
    budget["held_out_parent_refs"] = ["held"]
    row = req["benchmark_payload"]["candidate_scores"][1]
    row[origin] = "held" if origin == "parent_ref" else {"parent_ref": "held"}
    result = _call(tmp_path, RANK, budgeted)["result"]
    assert result["status"] == "BLOCK" and "parent_ref" in result["message"]
    assert "snapshot" not in result
    budget["candidates"]["candidate.b"]["parent_ref"] = "held"
    restored = _call(tmp_path, RANK, budgeted)["result"]["snapshot"]["bridge"]
    assert restored["ranked_candidate_refs"] == ["candidate.c", "candidate.a"]
    assert restored["round_decision"]["skipped"] == {"held_out": 1}
    assert restored["round_decision"]["planned_cost"] == 5


def test_new_parent_cap_and_exact_cost_hold_for_repeated_children_and_zero_target(tmp_path, budgeted):
    req = _objective(budgeted, "eV", row_unit="eV")
    budget = req["round_budget"]
    budget.update(max_new_parents=1, total=10, spent=4, reserved=1)
    budget["objective"].update(value=0.0, lower_limit=-1, upper_limit=0)
    budget["candidates"]["candidate.a"]["parent_ref"] = "c"
    snapshot = _call(tmp_path, RANK, budgeted)["result"]["snapshot"]
    bridge = snapshot["bridge"]
    assert bridge["ranked_candidate_refs"] == ["candidate.c", "candidate.a"]
    assert bridge["round_decision"]["new_parent_refs"] == ["c"]
    assert bridge["round_decision"]["remaining_after_plan"] == 0
    budget.update(spent=9)
    stop = _call(tmp_path, RANK, budgeted)["result"]["snapshot"]["bridge"]
    assert stop["round_decision"]["stop_reason"] == "budget_exhausted"
    assert not stop["campaign_task_proposals"] and not stop["ranked_candidate_refs"]


@pytest.mark.parametrize("field", ["target_unit", "prediction_unit", "uncertainty_unit"])
def test_prediction_schema_cannot_relabel_metric_or_label_units(tmp_path, budgeted, field):
    _objective(budgeted, "eV", row_unit="eV")
    budgeted["evaluation_request"]["model_output_contract"]["prediction_schema"][field] = "seconds"
    _blocked(_call(tmp_path, RANK, budgeted)["result"])


@pytest.mark.parametrize("budget", [False, True])
def test_direct_prediction_ordering_cannot_mix_physical_units(tmp_path, budgeted, budget):
    _generic_metrics(budgeted)
    req = _objective(budgeted, "eV", row_unit="eV")
    req["selection_criteria"][0]["score_field"] = "prediction"
    if budget:
        req["round_budget"].pop("objective")
    else:
        req.pop("round_budget")
    last = req["benchmark_payload"]["candidate_scores"][-1]
    last["unit"] = "seconds"
    _blocked(_call(tmp_path, RANK, budgeted)["result"])
    last["unit"] = "eV"
    valid = _call(tmp_path, RANK, budgeted)["result"]
    assert valid["snapshot"]["bridge"]["ranked_candidate_refs"] == [
        "candidate.b", "candidate.c", "candidate.a",
    ]
    del last["unit"]
    _blocked(_call(tmp_path, RANK, budgeted)["result"])
    for row in req["benchmark_payload"]["candidate_scores"]:
        row.pop("unit", None)
    assert _call(tmp_path, RANK, budgeted)["result"]["status"] == "ok"


@pytest.mark.parametrize("scope", ["row", "batch"])
def test_unit_match_does_not_license_a_different_target(tmp_path, budgeted, scope):
    req = _objective(budgeted, "eV", row_unit="eV")
    payload = req["benchmark_payload"]
    data = payload if scope == "batch" else payload["candidate_scores"][0]
    data["target_column"] = "different_observable"
    result = _call(tmp_path, RANK, budgeted)["result"]
    assert result["status"] == "BLOCK" and "target" in result["message"] and not result.get("snapshot")
    data["target_column"] = "target"
    assert _call(tmp_path, RANK, budgeted)["result"]["status"] == "ok"


def test_by_acquisition_keeps_score_scale_independent_of_supplied_predictions(tmp_path, budgeted):
    req = _objective(budgeted, "eV", row_unit="eV")
    req["round_budget"].pop("objective")
    req["benchmark_payload"]["score_unit"] = "dimensionless"
    rows = req["benchmark_payload"]["candidate_scores"]
    rows[1]["unit"] = "seconds"
    _blocked(_call(tmp_path, RANK, budgeted)["result"])
    rows[1]["unit"] = "eV"
    bridge = _call(tmp_path, RANK, budgeted)["result"]["snapshot"]["bridge"]
    assert bridge["ranked_candidate_refs"] == ["candidate.b", "candidate.c", "candidate.a"]
    for row in rows:
        row.pop("prediction")
        row["unit"] = "dimensionless"
    assert _call(tmp_path, RANK, budgeted)["result"]["status"] == "ok"


def test_preview_must_not_emit_an_unreplayable_inherited_unit(tmp_path, budgeted, input_request):
    _generic_metrics(budgeted)
    source = deepcopy(input_request)
    source["target_spec"]["unit"] = "eV"
    prepared = _call(tmp_path, "ml_train_prepare_inputs", {"request": source})["result"]
    evaluation = budgeted["evaluation_request"]
    evaluation["input_preview"] = prepared["preview"]
    schema = evaluation["model_output_contract"]["prediction_schema"]
    schema["uncertainty_unit"] = "meV"
    bad = _call(tmp_path, "ml_train_evaluation_preview", {"request": evaluation})["result"]
    assert bad["status"] == "BLOCK" and not bad.get("preview")
    schema["uncertainty_unit"] = "eV"
    good = _call(tmp_path, "ml_train_evaluation_preview", {"request": evaluation})["result"]
    assert good["status"] == "ok" and good["preview"]["model_output_contract"]["target_unit"] == "eV"
