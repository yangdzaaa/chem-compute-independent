"""Contradictory receipts must not release a child or attribute another task's cost."""

import hashlib

import pytest
from chem_compute_campaign.result_cost import observed_attempt
from chem_compute_campaign.task_graph import (
    CampaignDagNodeResult,
    CampaignDagNodeSpec,
    schedule_multi_engine_campaign_dag,
)
from chem_compute_core.recovery_receipts import build_completion_output_receipt
from chem_compute_core.workflow_envelope import NextStageHandoff, OutputRef, output_refs_sha256

from chem_compute_campaign import workflow_recipe_registry as registry


def _node(name, dependencies=()):
    return CampaignDagNodeSpec(
        node_id=name,
        engine_family="vasp",
        owner_package="chem_compute_vasp",
        node_type="analysis",
        task_ref_id=f"task.{name}",
        task_ref_type="domain_task_plan",
        depends_on=dependencies,
    )


def test_an_explicit_foreign_task_and_matching_receipt_do_not_release_a_child():
    nodes = [_node("relax"), _node("freq", ("relax",))]

    def schedule(task, receipt_task=None):
        refs = ("outcar",)
        identity = dict(task_id=task, run_id="run", attempt_id="attempt")
        parent = CampaignDagNodeResult(
            node_id="relax", state="completed", evidence_refs=refs, **identity,
            completion_receipt=build_completion_output_receipt(
                **dict(identity, task_id=receipt_task or task), output_refs=refs
            ),
        )
        return schedule_multi_engine_campaign_dag(nodes, results=[parent])

    wrong = schedule("task.other")
    assert wrong.runnable_node_ids == ()
    assert wrong.nodes[0].blocked_by == ("dependency_completion_task_mismatch",)
    disguised = schedule("task.other", receipt_task="task.relax")
    assert disguised.runnable_node_ids == ()
    assert disguised.nodes[0].blocked_by == ("dependency_completion_task_mismatch",)
    assert schedule("task.relax").runnable_node_ids == ("freq",)


def test_repeated_edges_do_not_duplicate_dependency_counts():
    with pytest.raises(ValueError, match="duplicate"):
        schedule_multi_engine_campaign_dag([_node("a"), _node("b", ("a", "a"))])


def _invocation(tmp_path, action, predecessor, ref_id, arg, sha="a" * 64):
    recipe = registry.VASP_CANDIDATE_LIFECYCLE_RECIPE_ID
    tool = "chem_compute_project_" + action
    ref = OutputRef(
        workflow_id="w", recipe_id=recipe, stage_id=predecessor,
        attempt_id="p1", ref_id=ref_id, sha256=sha,
    )
    handoff = NextStageHandoff(
        workflow_id="w", recipe_id=recipe,
        predecessor_refs=(f"stage-receipt:w:{recipe}:{predecessor}:p1",),
        input_refs=(ref,), input_hash=output_refs_sha256([ref]),
        next_stage=action, next_tool=tool,
    )
    return registry.WorkflowStepInvocation(
        workflow_id="w", recipe_id=recipe, attempt_id="p2",
        stage=registry.WorkflowRecipeStage(
            stage_id=action, tool_name=tool, backend="remote", depends_on=(predecessor,),
        ),
        handoffs=(handoff,),
        arguments={
            "task_id": "task-a", "remote_workdir": "/fixture/task-a",
            "target": "fixture", "workdir": str(tmp_path), "local_dir": str(tmp_path),
            "submit_authorized": True, "artifact_names": ["OUTCAR"], "analysis_kind": "output",
            arg: ref.model_dump(mode="json"),
        },
    )


@pytest.mark.parametrize("problem", [
    {"job_id": True}, {"job_id": "101"}, {"task_id": "other"},
    {"submission_performed": False}, {"job_id": " "},
])
def test_conflicting_submit_acknowledgement_preserves_uncertain_execution(tmp_path, problem):
    request = _invocation(tmp_path, "submit", "prepare", "vasp-prepared-input:a", "prepared_input")
    submission = {"submission_performed": True, "job_id": "100"}
    result = dict(
        status="submitted", submit_executed=True, task_id="task-a",
        job_id="100", details={"submission": submission},
    )
    handler = registry._submit_vasp_candidate
    assert handler(request, lambda *_: result).state == "completed"
    submission.update(problem)
    blocked = handler(request, lambda *_: result)
    assert blocked.state == "blocked" and not blocked.output_refs
    assert blocked.execution_performed
    assert "workflow_vasp_submission_outcome_unknown_do_not_resubmit" in blocked.blockers


@pytest.mark.parametrize("conflict", [
    {"status": "failed"}, {"scheduler_accepted": False}, {"scheduler_accepted": 0},
    {"submission_uncertain": True},
    {"status": "uncertain", "submit_executed": False, "job_id": None},
    {"status": "uncertain", "submit_executed": False, "submission_uncertain": True,
     "job_id": None, "details": {}, "retry_permitted": False},
])
def test_uncertain_or_contradictory_submission_must_be_reconciled(tmp_path, conflict):
    request = _invocation(tmp_path, "submit", "prepare", "vasp-prepared-input:a", "prepared_input")
    result = dict(
        status="submitted", submit_executed=True, job_id="100",
        details={"submission": {"submission_performed": True, "job_id": "100"}},
    )
    blocked = registry._submit_vasp_candidate(request, lambda *_: result | conflict)
    assert blocked.state == "blocked" and not blocked.output_refs
    assert blocked.execution_performed and not blocked.scheduler_accepted
    assert "workflow_vasp_submission_outcome_unknown_do_not_resubmit" in blocked.blockers


@pytest.mark.parametrize("conflict", [
    {"scheduler": {"job_id": "101"}},
    {"scheduler": {"job_id": "100", "state": "RUNNING"}},
    {"status_evidence_complete": False}, {"scheduler_terminal_confirmed": False},
    {"task_id": "other"},
])
def test_status_cannot_mix_jobs_or_contradict_a_terminal_observation(tmp_path, conflict):
    request = _invocation(tmp_path, "status", "submit", "scheduler-job:100", "scheduler_job")
    result = dict(
        task_id="task-a", status="completed", job_id=100, status_evidence_complete=True,
        scheduler_terminal_confirmed=True, scheduler={"job_id": "100", "state": "COMPLETED"},
    )
    handler = registry._monitor_vasp_candidate
    assert handler(request, lambda *_: result).state == "completed"
    blocked = handler(request, lambda *_: dict(result, details=conflict))
    assert blocked.state == "blocked" and not blocked.output_refs


def test_no_cross_task_collection_or_parse_even_with_identical_bytes(tmp_path):
    path = tmp_path / "OUTCAR"
    path.write_bytes(b"fixture")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    collect = _invocation(
        tmp_path, "collect", "status", "scheduler-observation:100", "scheduler_observation"
    )
    artifact = dict(name="OUTCAR", local_sha256=sha, local_path=str(path))
    collection = dict(collection_status="completed", artifacts=[artifact], task_id="task-a")
    result = dict(status="collected", vasp_collection=collection)
    assert registry._collect_vasp_outputs(collect, lambda *_: result).state == "completed"
    collection["task_id"] = "other"
    blocked = registry._collect_vasp_outputs(collect, lambda *_: result)
    assert blocked.state == "blocked" and not blocked.output_refs
    parse = _invocation(tmp_path, "analyze", "collect", "artifact:OUTCAR", "collected_output", sha)
    parsed = dict(
        task_id="task-a", status="ok", output_parsed=True, output_origin="collected",
        analysis_result={"energy_ev": 0}, output_identity={"OUTCAR": {"sha256": sha}},
    )
    assert registry._analyze_vasp_outputs(parse, lambda *_: parsed).state == "completed"
    for change in (
        {"task_id": "other"}, {"output_parsed": False}, {"engine": "gaussian"},
        {"analysis_result": {"task_id": "other", "energy_ev": 0}},
    ):
        blocked = registry._analyze_vasp_outputs(parse, lambda *_, change=change: parsed | change)
        assert blocked.state == "blocked" and not blocked.output_refs


def test_transfer_mlip_and_analysis_require_consistent_nested_identities():
    row = dict(task_id="a", job_id="12", remote_workdir="/a", target="node")
    summary = {"transfer_seconds": 7, "transferred_bytes": 23}
    collection = dict(task_id="a", status="ok", result={"transfer_summary": summary})
    assert observed_attempt(dict(row, collection_receipt=collection))["transfer_s"] == 7
    for bad in ({"task_id": "b"}, {"job_id": 13}, {"target": "elsewhere"}):
        other = dict(collection, result=collection["result"] | bad)
        with pytest.raises(ValueError, match="identity_mismatch"):
            observed_attempt(dict(row, collection_receipt=other))
    mlip = dict(task_id="a", result=dict(
        task_id="b", integrity_passed=True, output_hash="a"*64, model_load_seconds=2,
    ))
    with pytest.raises(ValueError, match="mlip_receipt_cost_identity_mismatch"):
        observed_attempt(dict(row, mlip_output_hash="a"*64, mlip_receipt=mlip))
    analysis = dict(
        status="ok", task_id="a", output_parsed=True, engine="vasp",
        output_identity={"OUTCAR": {"sha256": "b"*64}}, analysis_result={},
        vasp_collection=dict(collection, result=dict(transfer_summary=summary, task_id="b")),
    )
    with pytest.raises(ValueError, match="analysis_receipt_mismatch"):
        observed_attempt(dict(row, analysis_receipt=analysis))
    analysis["vasp_collection"] = ["invalid"]
    with pytest.raises(ValueError, match="analysis_receipt_mismatch"):
        observed_attempt(dict(row, analysis_receipt=analysis))
    analysis["vasp_collection"] = dict(
        collection, result=dict(transfer_summary=summary, task_id="a", remote_workdir="/a")
    )
    restored = observed_attempt(dict(task_id="a", analysis_receipt=analysis))
    assert restored["remote_workdir"] == "/a"
    assert restored["transfer_s"] == 7 and restored["transfer_bytes"] == 23
