"""Check the identity and numeric boundaries shared by imports and active learning."""
from __future__ import annotations

import json
import runpy
from pathlib import Path

import pytest
from chem_compute_ml.active_learning import _ranked_candidates, _validate_candidates
from chem_compute_ml.mlip_comparison import mlip_compare_model_agreement
from chem_compute_ml.round_budget import RoundBudget, select_round

import chem_compute_ml as ml

PREVIEW = runpy.run_path(str(Path(__file__).with_name("test_domain_chain_preview.py")))
TRANSFER = runpy.run_path(str(Path(__file__).with_name("test_known_label_exclusion.py")))
FILES = TRANSFER["FIXTURE"]
PANEL = runpy.run_path(str(Path(__file__).with_name("test_mlip_reference.py")))
FRAMES = runpy.run_path(str(Path(__file__).with_name("test_aligned_frames.py")))


@pytest.mark.parametrize("bad", ["N/A", "x\ny", " 0", 0, None])
def test_consensus_keeps_other_candidates_without_replacing_bad_ids(bad):
    args = PANEL["inputs"]()
    for row in args["result_rows"][:2] + args["dft_rows"][:1]:
        row.update(candidate_id=bad, structure="0")
    result = mlip_compare_model_agreement(args)
    assert result["status"] == "partial"
    comparison, = result["comparisons"]
    assert comparison["consensus_top_k_candidate_ids_including_boundary_ties"] == ["1", "2"]
    assert comparison["dft_check"]["status"] == "not_evaluated"

    audit = dict(
        composition="Si", model_version="M", dft_settings_hash="PBE", validity_rule="bound",
        k=1, degeneracy_ev=0, candidates=[
            dict(candidate_id=bad, kept=True, valid=True, dft_ev=0),
            dict(candidate_id="2", kept=False, valid=True, dft_ev=1),
        ],
    )
    rejected = mlip_compare_model_agreement(dict(result_rows=[], screens=[audit]))
    assert rejected["blockers"] == ["invalid_screening_design"]
    audit["candidates"][0]["candidate_id"] = "Na"
    assert mlip_compare_model_agreement(dict(result_rows=[], screens=[audit]))["status"] == "ok"


def test_legacy_structure_fallback_cannot_coerce_a_numeric_dft_id():
    args = PANEL["inputs"]()
    for row in args["result_rows"]:
        row["structure"] = row.pop("candidate_id")
    assert mlip_compare_model_agreement(args)["status"] == "ok"
    args["dft_rows"][0]["candidate_id"] = 0
    check = mlip_compare_model_agreement(args)["comparisons"][0]["dft_check"]
    assert check["status"] == "not_evaluated"


def test_only_aligned_group_with_unjoinable_ids_is_excluded():
    args = FRAMES["batch"]()
    other = FRAMES["batch"]()["aligned_frames"]
    for row in other:
        row["comparison_group"] = "表面.乙"
        row["candidate_id"] = "Na" if row["candidate_id"] == "0" else row["candidate_id"]
    args["aligned_frames"][0]["candidate_id"] = "N/A"
    args["aligned_frames"].extend(other)
    result = mlip_compare_model_agreement(args)
    assert result["aligned"]["excluded_groups"] == ["CuNO"]
    comparison, = result["comparisons"]
    assert comparison["comparison_group"] == "表面.乙"
    assert "Na" in comparison["consensus_top_k_candidate_ids_including_boundary_ties"]
    assert comparison["dft_check"]["status"] == "compared"


def _row(name="Na", **values):
    return {"candidate_ref": name, "score": 0, "uncertainty": 0, **values}


def _request(*rows, **overrides):
    data = PREVIEW["_benchmark_payload"]()
    data["candidate_scores"] = list(rows)
    return PREVIEW["_bridge_request"](benchmark_payload=data, top_k=len(rows), **overrides)


def _budget(**changes):
    return RoundBudget.model_validate({
        "unit": "labels", "total": 9, "spent": 2, "reserved": 1, "max_new_parents": 1,
        "candidates": {"Na": {"parent_ref": "结构.一", "cost": 2}}, **changes,
    })


@pytest.mark.parametrize("bad", ["N/A", "?", "uNkNown", "NaN", "a\nb", "a\tb", "a\u200bb", "x\ufe0f"])
def test_invalid_candidate_is_not_an_identity_even_if_withheld(bad):
    req = _request(_row(bad, eligible=False), _row("有效"))
    with pytest.raises(ValueError, match="candidate"):
        _validate_candidates(req.benchmark_payload, req.selection_criteria[0])
    with pytest.raises(ValueError):
        _ranked_candidates(req.benchmark_payload, 2)
    with pytest.raises(ValueError):
        _budget(candidates={bad: {"parent_ref": "Na", "cost": 2}})
    with pytest.raises(ValueError):
        _budget(stability={"independent_top": ("Na",), "previous_top": ((bad,), ("Na",)),
                           "evidence_ref": "独立复核"})


@pytest.mark.parametrize("column", ["candidate_ref", "structure_ref", "reaction_ref"])
def test_rehashed_input_and_prediction_still_need_original_identity(tmp_path, column):
    request, payload, _ = FILES["candidate_case"](tmp_path)
    rows = TRANSFER["_rows"](request)
    rows[0][column] = "N/A"
    if column == "candidate_ref":
        payload["predictions"][0]["candidate_ref"] = rows[0][column]
    TRANSFER["_pool"](request, payload, tmp_path, rows)
    with pytest.raises(ValueError, match="candidate"):
        FILES["import_candidates"](request)


@pytest.mark.parametrize("change", [
    {"score_field": "uncertainty"}, {"uncertainty_field": "score"},
    {"score_field": "absent", "uncertainty_field": "absent"},
    {"uncertainty_field": "prediction"}, {"uncertainty_field": " sigma"},
    {"uncertainty_field": "?"}, {"evidence_refs": ["unknown"]},
])
def test_uncertainty_requires_a_distinct_declared_field(change):
    criterion = PREVIEW["_selection_criteria"]()[0].model_dump()
    with pytest.raises(ValueError):
        ml.MlActiveLearningSelectionCriterion.model_validate({**criterion, **change})


@pytest.mark.parametrize("field", [
    "model_artifact_ref", "contract_id", "model_family", "training_profile_ref", "source_refs",
])
def test_unverified_model_source_cannot_create_registry_candidate_or_proposal(field):
    request = _request(_row())
    training = request.training_preview
    if field in ("contract_id", "model_artifact_ref"):
        contract = training.model_output_contract.model_copy(update={field: "N/A"})
        training = training.model_copy(update={"model_output_contract": contract})
    else:
        training = training.model_copy(update={field: ["?"] if field == "source_refs" else "?"})
    with pytest.raises(ValueError, match="identifier"):
        ml.build_ml_ranking_snapshot(request.model_copy(update={"training_preview": training}))


@pytest.mark.parametrize("reverse", [True, False])
def test_exact_keys_equal_values_and_zero_uncertainty_are_valid(reverse):
    ids = ["Na", "na", "NA", "氢 氧", "A", "\uff21"]
    rows = [_row(key, parent_ref="体系.一", identity_refs={"candidate_ref": key}) for key in ids]
    if reverse:
        rows.reverse()
    budget = _budget(candidates={k: dict(parent_ref="体系.一", cost=1) for k in ids})
    snapshot = ml.build_ml_ranking_snapshot(_request(*rows, round_budget=budget))
    bridge = snapshot.bridge
    assert bridge.ranked_candidate_refs == sorted(ids)
    assert bridge.round_decision.new_parent_refs == ("体系.一",)
    assert bridge.round_decision.planned_cost == 6
    assert all(p.uncertainty == p.selection_score == 0 for p in bridge.campaign_task_proposals)
    assert not bridge.model_registry_candidate.promotion_permitted
    assert ml.MlRankingSnapshot.model_validate_json(snapshot.model_dump_json()) == snapshot


def test_nested_ref_conflict_and_held_sibling_cannot_win():
    with pytest.raises(ValueError, match="candidate_ref"):
        ml.build_ml_active_learning_bridge(_request(_row(identity_refs={"candidate_ref": "NA"})))
    payload = {"candidate_scores": [
        _row("A", parent_ref="p", holdout=True),
        _row("B", identity_refs={"parent_id": "p"}, score=4),
        _row("C", parent_ref="q"),
    ]}
    assert _ranked_candidates(payload, 1) == ["C"]


def test_unknown_identity_is_isolated_and_criterion_sources_reach_the_proposal():
    request = _request(
        _row("bad", score=2, identity_refs={"structure_ref": "?"}),
        _row("Na", identity_refs={"structure_ref": "钠.1"}),
    )
    criterion = request.selection_criteria[0].model_copy(
        update={"evidence_refs": ("selection.evidence",)}
    )
    bridge = ml.build_ml_active_learning_bridge(
        request.model_copy(update={"selection_criteria": (criterion,)})
    )
    assert bridge.eligibility_exclusions == {"bad": "unverified"}
    assert bridge.ranked_candidate_refs == ["Na"]
    assert "selection.evidence" in bridge.campaign_task_proposals[0].evidence_refs


@pytest.mark.parametrize(("rows", "k"), [
    ([_row(), _row()], 2), ([_row()], 0), ([_row()], True), ([_row(uncertainty=-1)], 1),
    ([_row(uncertainty=True)], 1), ([_row(uncertainty=float("inf"))], 1),
    ([_row(identity_refs={"candidate_ref": "na"})], 1),
])
def test_direct_budget_entry_never_charges_unverified_input(rows, k):
    with pytest.raises(ValueError):
        select_round(_budget(), rows, k, {}, target_column="energy", metric_directions={},
                     uncertainty_field="uncertainty")


def test_missing_uncertainty_cannot_recommend_in_blocked_analysis():
    row = _row()
    del row["uncertainty"]
    bridge = ml.build_ml_active_learning_bridge(_request(row))
    assert bridge.blockers == ["candidate_uncertainty_required"]
    assert not bridge.registry_candidate and not bridge.campaign_task_proposals
    result = ml.analyze_ml_benchmark_preview(bridge)
    assert result.summary["best_candidate_ref"] is None
    assert "candidate_uncertainty_required" in result.gate_results[0].blockers


def test_top_k_checked_against_original_pool_not_eligible_subset(tmp_path):
    req, _, case = TRANSFER["case"](tmp_path)
    req["known_label_exclusion"] = TRANSFER["policy"]()
    data, _ = FILES["ranking_request"](req, case)
    data["round_budget"] = _budget(candidates={
        ref: dict(parent_ref="p", cost=1) for ref in ["candidate.A", "candidate.B"]
    }).model_dump(mode="json")
    request = ml.MlActiveLearningBridgeRequest.model_validate_json(json.dumps(data))
    bridge = ml.build_ml_active_learning_bridge(request)
    assert bridge.ranked_candidate_refs == ["candidate.B"]
    assert bridge.round_decision.skipped == {"known_frozen_label_key": 1}
    assert bridge.round_decision.planned_cost == 1
    with pytest.raises(ValueError, match="top_k"):
        ml.build_ml_active_learning_bridge(request.model_copy(update={"top_k": 3}))


def test_import_cannot_substitute_boolean_prediction_for_zero(tmp_path):
    req, payload, case = FILES["candidate_case"](tmp_path)
    payload["predictions"][0].update(prediction=0, uncertainty=0)
    FILES["rewrite_candidates"](req, payload, tmp_path)
    data, _ = FILES["ranking_request"](req, case)
    data["benchmark_payload"]["candidate_scores"][0]["prediction"] = False
    with pytest.raises(ValueError):
        ml.build_ml_active_learning_bridge(
            ml.MlActiveLearningBridgeRequest.model_validate_json(json.dumps(data))
        )


def test_replay_rechecks_both_original_files_and_recovers(tmp_path):
    req, _, case = FILES["candidate_case"](tmp_path)
    data, _ = FILES["ranking_request"](req, case)
    request = ml.MlActiveLearningBridgeRequest.model_validate_json(json.dumps(data))
    original = ml.build_ml_ranking_snapshot(request)
    encoded = original.model_dump_json()
    for name in ("pool.csv", "candidate-predictions.json"):
        path = tmp_path / name
        content = path.read_bytes()
        path.write_bytes(content + b" ")
        with pytest.raises(ValueError):
            ml.MlRankingSnapshot.model_validate_json(encoded)
        with pytest.raises(ValueError):
            ml.build_ml_ranking_snapshot(request)
        path.write_bytes(content)
        assert ml.MlRankingSnapshot.model_validate_json(encoded) == original


def test_reordered_custom_scores_respect_exact_uncertainty_ceiling():
    criterion = PREVIEW["_selection_criteria"]()[0].model_copy(
        update={"score_field": "采集", "uncertainty_field": "离散"}
    )
    records = [
        dict(candidate_ref="Na", 采集=2, 离散=0.25, prediction=0.0),
        dict(candidate_ref="Na.2", 采集=4, 离散=0.250001, prediction=0.0),
        dict(candidate_ref="Na.3", 采集=5, prediction=0.0),
    ]
    target = PREVIEW["_training_preview"]().model_output_contract.target_column
    for rows in (records, records[::-1]):
        req = _request(*rows, selection_criteria=(criterion,), round_budget=_budget(
            candidates={r["candidate_ref"]: dict(parent_ref="Na", cost=2) for r in rows},
            objective=dict(target_column=target, unit="eV", mode="minimize", max_uncertainty=.25),
        ))
        bridge = ml.build_ml_active_learning_bridge(req)
        assert bridge.ranked_candidate_refs == ["Na"]
        assert bridge.round_decision.planned_cost == 2
        assert bridge.round_decision.skipped == {"constraint": 1, "missing_uncertainty": 1}
        assert bridge.campaign_task_proposals[0].uncertainty == .25


@pytest.mark.parametrize("invalid", [
    {"prediction": False}, {"prediction": "0.01"}, {"uncertainty": 10**400},
    {"uncertainty_unit": "seconds"}, {"uncertainty": -1}, {"uncertainty": None},
])
def test_invalid_prediction_or_dispersion_cannot_be_hidden_by_score_only_selection(invalid):
    with pytest.raises(ValueError):
        ml.build_ml_active_learning_bridge(_request(_row(**invalid)))
    result = ml.build_ml_active_learning_bridge(
        _request(_row(unit="dimensionless", uncertainty_unit="eV"))
    )
    assert result.campaign_task_proposals[0].uncertainty == 0
