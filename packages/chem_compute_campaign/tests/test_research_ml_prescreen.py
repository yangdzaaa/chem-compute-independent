"""Screening is a local stage. Only its optimized structures enter a DFT handoff."""
from copy import deepcopy

import pytest
from chem_compute_campaign.autonomous_orchestration import orchestrate_autonomous_research
from chem_compute_campaign.autonomous_planning import (
    AutonomousResearchRequest,
    build_autonomous_research_plan,
    replan_autonomous_research,
)

from .test_adsorption_screening_workflow import fake_scoring, workflow_inputs


def _screen(tmp_path):
    source = workflow_inputs(tmp_path)
    return {
        "manifest": source["group"]["manifest"], "mode": "execute_local", "backend": "local_mlip",
        "local_mlip": {**source["models"][0]["local_mlip"], **source["relaxation"], "model_id": "mace"},
        "metric": "potential_energy", "unit": "eV", "top_k": 1,
        "tie_break": "score_ascending_candidate_id", "failure_policy": "fail_all",
        "receipt_ttl_seconds": 300,
    }


def _request(tmp_path, **scope):
    return AutonomousResearchRequest(
        research_question="用 MACE 对 2 个构型预优化后挑 1 个用 VASP 精修",
        available_resources={"project_root": str(tmp_path), **scope}, execute_requested=True,
    )


@pytest.mark.parametrize("problem", ["count", "model", "top_k", "other_source", "optimizer", "mode"])
def test_no_substitution_of_model_or_candidate_scope(tmp_path, problem):
    screen = _screen(tmp_path)
    other = {}
    if problem == "count":
        screen["manifest"]["candidates"].pop()
    if problem == "model":
        screen["local_mlip"]["model_id"] = "chgnet"
    if problem == "top_k":
        screen["top_k"] = 2
    if problem == "other_source":
        other = {"structure_path": "other.vasp"}
    if problem == "optimizer":
        screen["local_mlip"]["optimizer_id"] = "none"
    if problem == "mode":
        screen["mode"] = "preview"
    plan = build_autonomous_research_plan(_request(tmp_path, screening=screen, **other))
    assert not plan.steps
    assert plan.needs_information in (["screening_request_required"], ["screening_scope_conflict"])


@pytest.mark.parametrize("tamper", [None, "weights", "structure", "submitted"])
def test_only_validated_local_relaxation_is_reusable(tmp_path, tamper):
    screen = _screen(tmp_path)
    plan = build_autonomous_research_plan(_request(tmp_path))
    assert plan.needs_information == ["screening_request_required"]
    revised = replan_autonomous_research(
        plan, [{"request_id": plan.clarification_requests[0].request_id, "value": screen}],
    )
    assert revised.planning_status == "ready"
    assert len(revised.steps) == 1 and revised.steps[0].arguments == screen
    request = _request(tmp_path, screening=screen).model_copy(update={"steps": revised.steps})

    def invoke(name, arguments):
        assert name == "chem_compute_project_structure_screen"
        args = deepcopy(arguments)
        if tamper == "weights":
            args["local_mlip"]["weights_sha256"] = "f" * 64
        data = fake_scoring(args)
        if tamper == "structure":
            data["vasp_prepare_preview"]["selected_candidates"][0]["poscar_preview"] = "substituted"
        data["scheduler_submit_performed"] = tamper == "submitted"
        return data

    receipt = orchestrate_autonomous_research(request, invoke)
    if tamper:
        assert receipt.status == "blocked" and receipt.blockers == ["ml_dft_selection_unverified"]
        return
    assert receipt.status == "needs_information"
    assert receipt.information_requests == ["vasp_candidate_lifecycle_inputs_required"]
    result = receipt.completed_steps[0].result
    assert result["dft_handoff"]["selected_candidate_ids"] == ["candidate-0"]
    preview = result["vasp_prepare_preview"]
    initial = screen["manifest"]["candidates"][0]
    selected = preview["selected_candidates"][0]
    assert initial["structure_sha256"] != selected["structure_sha256"]
    assert selected["structure"] == preview["screening_receipt"]["candidate_scores"][0]["optimized_structure"]
