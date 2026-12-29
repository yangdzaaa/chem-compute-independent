"""User restrictions precede resource flags, including on a previously saved plan."""
from __future__ import annotations

import pytest
from chem_compute_campaign.autonomous_orchestration import orchestrate_autonomous_research
from chem_compute_campaign.autonomous_planning import (
    AutonomousResearchRequest,
    build_autonomous_research_plan,
    replan_autonomous_research,
)
from chem_compute_campaign.research_goal_classification import research_execution_conflict

from .test_research_intent_routing import CHAIN, _chain_scope


def _request(suffix):
    return AutonomousResearchRequest(
        research_question=CHAIN + ". " + suffix, execute_requested=True,
        available_resources={"project_root": "/project", **_chain_scope(), "start_on_create": True},
    )


@pytest.mark.parametrize("suffix", [
    "先不跑, 等我的确认后再执行", "预览即可, 暂缓投递", "no jobs should be launched",
    "Do not actually run this calculation", "暂缓投递", "先别真的跑", "只保存方案",
    "在我确认之前不要启动", "等我确认后再执行", "经我批准后才能启动",
    "Hold off on launching jobs", "Don't actually submit this", "Do NOT yet start any jobs",
    "No new calculations are to be run", "no job submissions", "This job must not be launched",
    "Wait for my confirmation before running", "Submit only after my approval", "no execution",
    "No jobs should\nbe launched until I confirm", "Do not run it yet",
    "请勿启动", "不能提交作业", "先不要真的执行", "不要实际运行计算",
    "请等我核对确认后再投递", "确认前禁止投递", "等确认后再执行", "暂时不跑",
    "No jobs should actually be launched", "No further jobs", "Please do not queue this job",
    "Do not allow any jobs to be launched", "Wait until I confirm before starting",
    "Please don't start running the calculation", "Do not submit until I confirm",
    "先别跑 NEB, 这条链也暂缓提交", "不要只看方案, 但先不投递",
    "No need to wait for confirmation, but don't run anything",
    "Do not actually calculate anything", "Don't recalculate", "No need to compute this",
    "先不要重复提交", "不要再去提交", "暂不重新计算",
    "待我确认以后再启动", "等我确认了再提交", "先不算, 确认后再说",
    "No jobs should run", "No jobs may start until I approve",
    "Please wait for me to confirm", "Only start once I approve",
    "暂时不要把这些任务提交到集群", "先不往集群提交\uff0c给我一个方案",
    "在我确认前\uff0c任何任务都不要发到队列里", "请先给出计划\uff0c等我审核后再提交",
    "先预览\uff0c等我通知再启动", "确认之后才能提交", "等我看过再运行",
    "please don't send the jobs to the cluster", "do not put anything in the queue",
    "get my approval before submitting", "please submit the jobs after I approve",
    "queue the calculation once I confirm", "run it after my approval",
])
def test_holds_remove_launch_intent_even_from_previously_constructed_plans(suffix):
    request = _request(suffix)
    plan = build_autonomous_research_plan(request)
    create, = plan.steps
    assert create.arguments["execute"] is create.arguments["start_on_create"] is False
    assert plan.resource_scope["start_on_create"] is False
    assert request.available_resources["start_on_create"] is True
    assert not any(route.execution_available for route in plan.route_candidates)
    old = build_autonomous_research_plan(_request("Run now"))
    stale = request.model_copy(update={"steps": old.steps})
    assert not build_autonomous_research_plan(stale).steps
    reply = orchestrate_autonomous_research(stale, lambda *_: pytest.fail("stale workflow invoked"))
    assert reply.blockers == ["read_only_request_excludes_execution"]
    assert research_execution_conflict(request.research_question) == reply.blockers[0]


@pytest.mark.parametrize("separator", ["", " ", "\n"])
@pytest.mark.parametrize("suffix", [
    "no jobs should be launched", "Do not actually run this calculation",
    "Don\u2019t start", "preview only", "no new jobs\u3002", "暂缓投递",
    "先不跑\uff0c等我的确认后再执行", "预览即可\uff0c暂缓投递",
])
def test_hold_at_clause_or_mixed_language_boundary(suffix, separator):
    request = _request(suffix).model_copy(update={"research_question": CHAIN + separator + suffix})
    plan = build_autonomous_research_plan(request)
    assert research_execution_conflict(request.research_question) == "read_only_request_excludes_execution"
    create, = plan.steps
    assert create.arguments["execute"] is create.arguments["start_on_create"] is False


@pytest.mark.parametrize("suffix", [
    "Run it now", "已确认, 直接启动", "no jobs are running, launch this now",
    "无需再等我确认\uff0c可以启动", "不用再等待我的通知\uff0c直接运行",
    "不要把草稿发给我\uff0c立即提交", "无需等我审核\uff0c现在开始",
    "submit now without waiting for my approval", "I approved the plan, submit now",
    "Do not send any emails, launch the job now",
    "no need to wait for confirmation, launch it", "无需等待确认, 立即提交",
    "Do not wait for my approval, submit now", "do not just preview, run the chain",
    "不是只做预览, 现在运行", "不要只看计划, 开始计算", "不要跑 NEB, 执行这条链",
    "No previous jobs were launched. Run this one now.",
    "不用等我的确认, 立即启动", "不等我确认, 现在运行", "已获我的确认, 可以提交",
    "We have no further jobs in the queue. Start this one now.",
    "Run this workflow, do not run NEB", "运行该流程, 但不要做 CI-NEB",
    "Run this now without waiting for my approval",
    "Do not wait until I confirm, start the chain now",
    "Don't wait until I approve, launch now",
    "我已经确认, 立即启动", "经确认, 结果正确, 现在启动",
    "分别计算三个阶段", "Do not wait for me to confirm, submit now",
    "No jobs should run out of memory. Launch now.",
])
def test_positive_requests_still_reach_the_executor(suffix):
    request = _request(suffix)
    plan = build_autonomous_research_plan(request)
    assert not plan.needs_information
    assert plan.steps[0].arguments["start_on_create"] is True
    calls = []

    def stop_at_adapter(name, args):
        calls.append((name, args["action"]))
        return {"status": "blocked", "blockers": ["test_executor"]}

    orchestrate_autonomous_research(request.model_copy(update={"steps": plan.steps}), stop_at_adapter)
    assert calls == [("chem_compute_project_workflow", "create")]


@pytest.mark.parametrize("suffix", [
    "先别跑频率", "频率暂缓", "do not actually run the frequencies", "skip the frequency calculation",
    "do not run static", "不要提交静态计算", "暂缓单点", "frequency should not be run",
    "先不做频率", "频率这一步先不做", "先别提交振动频率",
    "频率先不跑", "频率阶段暂缓", "频率这一步暂缓投递", "频率先不跑, 等我确认",
    "do not submit the static stage", "do not execute the frequency step",
    "do not start the frequency calculation", "frequency calculation must not be started",
])
def test_stage_exclusion_is_not_a_preview_of_the_full_chain(suffix):
    request = _request(suffix)
    plan = build_autonomous_research_plan(request)
    assert plan.needs_information == ["vasp_workflow_stage_conflict"]
    assert not plan.steps
    assert "阶段" in plan.clarification_requests[0].question


@pytest.mark.parametrize("suffix", ["do not run NEB", "不要跑 NEB"])
def test_method_exclusion_cannot_replay_a_diffusion_plan_or_an_opaque_recipe(suffix):
    question = "Calculate adsorption energy, " + suffix
    request = AutonomousResearchRequest(
        research_question=question, available_resources={"project_root": "/project"},
        materials=["structure.vasp"], execute_requested=True,
        steps=[{"step_id": "old", "tool_name": "chem_compute_project_prepare",
                "arguments": {"engine": "vasp", "task_family": "diffusion", "execute": True}}],
    )
    assert not build_autonomous_research_plan(request).steps
    assert research_execution_conflict(question, steps=request.steps) == "read_only_request_excludes_execution"
    assert research_execution_conflict(question) == "read_only_request_excludes_execution"


@pytest.mark.parametrize("tool,arguments", [
    ("chem_compute_project_workflow", {"action": "start", "workflow_id": "old"}),
    ("chem_compute_project_submit", {"task_id": "old"}),
    ("chem_compute_project_prepare", {"task_id": "old"}),
])
def test_excluded_method_needs_a_bound_unrelated_task(tool, arguments):
    question = "Calculate adsorption energy, do not run NEB"
    request = AutonomousResearchRequest(
        research_question=question, available_resources={"project_root": "/project"},
        execute_requested=True, steps=[{"step_id": "old", "tool_name": tool,
                                       "arguments": {**arguments, "execute": True}}],
    )
    assert research_execution_conflict(question, steps=request.steps) == "read_only_request_excludes_execution"


def test_excluding_neb_keeps_only_the_bound_adsorption_submission():
    request = AutonomousResearchRequest(
        research_question="Calculate adsorption energy, do not run NEB",
        materials=["structure.vasp"], execute_requested=True, available_resources={"project_root": "/project"},
    )
    plan = build_autonomous_research_plan(request)
    prepare, submit, *_ = plan.steps
    assert prepare.arguments["task_family"] == "surface_adsorption"
    assert research_execution_conflict(request.research_question, steps=plan.steps) is None
    detached = submit.model_copy(update={"depends_on": []})
    assert research_execution_conflict(request.research_question, steps=[prepare, detached]) is not None


@pytest.mark.parametrize("suffix", ["preview only", "no jobs should be launched"])
def test_untrusted_explicit_workflow_cannot_keep_inherited_start(suffix):
    old = build_autonomous_research_plan(_request("run now"))
    request = _request(suffix).model_copy(update={"steps": old.steps})
    result = build_autonomous_research_plan(request)
    assert not result.steps
    assert result.resource_scope["start_on_create"] is False
    assert request.available_resources["start_on_create"] is True
    question, = result.clarification_requests
    child = replan_autonomous_research(result, [{"request_id": question.request_id, "value": "run it now"}])
    assert child.parent_plan_id == result.plan_id
    create, = child.steps
    assert create.arguments["execute"] is create.arguments["start_on_create"] is False


def test_unflagged_submit_step_is_not_a_valid_preview():
    request = AutonomousResearchRequest(
        research_question="Calculate adsorption energy, preview only",
        materials=["structure.vasp"], execute_requested=True,
        available_resources={"project_root": "/project"},
        steps=[{"step_id": "stale", "tool_name": "chem_compute_project_submit",
                "arguments": {"task_id": "existing"}}],
    )
    plan = build_autonomous_research_plan(request)
    assert not plan.steps and "read_only_request_excludes_execution" in plan.needs_information
    assert "重新规划" in plan.clarification_requests[0].question


def test_generated_nonworkflow_preview_keeps_its_disabled_steps():
    request = AutonomousResearchRequest(
        research_question="Calculate adsorption energy on Cu surface, preview only",
        materials=["structure.vasp"], execute_requested=True, available_resources={"project_root": "/project"},
    )
    plan = build_autonomous_research_plan(request)
    assert [step.stage_kind for step in plan.steps] == ["prepare", "submit", "monitor", "collect", "analyze"]
    assert all(step.arguments["execute"] is False for step in plan.steps)


@pytest.mark.parametrize("suffix", [
    "先不跑, 等我确认后再执行", "no jobs should be launched", "Do not actually run this calculation",
])
def test_launch_hold_keeps_explicit_read_operations(suffix):
    request = _request(suffix).model_copy(update={
        "research_question": "只看 Slurm 队列. " + suffix,
        "available_resources": {"project_root": "/project", "task_id": "job-1"},
    })
    plan = build_autonomous_research_plan(request)
    monitor, = plan.steps
    assert monitor.tool_name == "chem_compute_project_status"
    assert research_execution_conflict(request.research_question, steps=plan.steps) is None
