"""Exercise launch restraints with temporary projects and isolated project adapters."""
from __future__ import annotations

import pytest
from _mcp_router_helpers import load_chem_mcp_server, load_mcp_module
from _mcp_test_helpers import (
    initialize_mcp,
    instrumented_router,
    mcp_request,
    router_stdio_parameters,
    skill_example,
)
from chem_compute_ops.research_plan_store import ResearchPlanStore
from jsonschema.validators import validator_for
from test_research_entry_recovery import entry as entry
from test_research_queue_entry import project as project
from test_research_queue_entry import screening_arguments as screening_arguments

ORCHESTRATE = "chem_compute_research_orchestrate"
CONTINUE = "chem_compute_research_continue"
LIST = "chem_compute_research_list_plans"
HOLDS = [
    "先不跑\uff0c等我的确认后再执行",
    "预览即可\uff0c暂缓投递",
    "no jobs should be launched",
    "Do not actually run this calculation",
    "先不要把这批作业提交到集群",
    "please run the jobs after I approve",
]


def _request(project, suffix):
    args = skill_example("chem-real-compute-orchestration", ORCHESTRATE,
                         case="continue_vasp_chain", reference="workflows.md")
    args["available_resources"]["start_on_create"] = True
    args["research_question"] += " " + suffix
    return {**args, "execute": True, "project_root": str(project)}


def test_stdio_workflow_holds_survive_reopening(project):
    # Stop at the adapter even on regression, and verify the trace using a
    # positive control so that a later independent guard cannot mask dispatch.
    trace = project / "fixture-calls"
    hook = """
import os, pathlib
import mcp_research_execution as execution
def observe(domain, name, tools, arguments, **options):
    with pathlib.Path(os.environ['CHEM_COMPUTE_PROJECT_ROOT'], 'fixture-calls').open('a') as f:
        print(name, arguments.get('action'), file=f)
    return {'call_status': 'ok', 'payload': {'status': 'blocked', 'blockers': ['fixture_stop']}}
execution.invoke_mcp_tool = observe
"""
    params = router_stdio_parameters(
        project, CHEM_COMPUTE_TASK_AUTHORITY_DSN="", CHEM_COMPUTE_AUTHORITY_DB="",
        CHEM_COMPUTE_EVIDENCE_ROOT=str(project.parent / "evidence"),
    )
    ids = []
    for reopen in (False, True):
        with instrumented_router(params, hook) as proc:
            try:
                initialize_mcp(proc)
                counter = 1
                validators = {}

                def call(name, args, validators=validators):
                    nonlocal counter
                    counter += 1
                    if name in validators:
                        validators[name].validate(args)
                    result = mcp_request(proc, {
                        "jsonrpc": "2.0", "id": counter, "method": "tools/call",
                        "params": {"name": name, "arguments": args},
                    })["result"]
                    assert not result.get("isError")
                    return result["structuredContent"]

                schemas = call("chem_compute_list_tools", {
                    "server": "compute", "tools": [ORCHESTRATE, LIST, CONTINUE], "detail": "full",
                })
                for item in schemas["tools"]:
                    schema = item["inputSchema"]
                    validators[item["name"]] = validator_for(schema)(schema)
                assert set(validators) == {ORCHESTRATE, LIST, CONTINUE}
                for index, suffix in enumerate(HOLDS):
                    result = call(ORCHESTRATE, _request(project, suffix))
                    assert result["status"] == "planned" and result["plan_persistence"]["recoverable"]
                    assert result["execution_skipped_reason"] == "preview_only"
                    assert not result["resume_token"] and not result["side_effects_executed"]
                    assert "execute=true" not in result["next_action"]
                    if reopen:
                        assert result["plan_id"] == ids[index]
                    else:
                        ids.append(result["plan_id"])
                    lookup = call(LIST, {"project_root": str(project), "objective_ref": result["objective_ref"]})
                    stored, = lookup["plan_details"]
                    assert "latest_receipt" not in stored
                    for plan in (stored, result["plan"]):
                        assert plan["resource_scope"]["start_on_create"] is False
                        step, = plan["steps"]
                        assert step["arguments"]["execute"] is step["arguments"]["start_on_create"] is False
                    rejected = call(CONTINUE, {"project_root": str(project), "plan_id": result["plan_id"],
                                               "resume_token": "invalid", "execute": True})
                    assert rejected["blockers"] == ["research_resume_token_invalid"]
                assert not trace.exists() and not list(project.rglob("*.sqlite3"))
                if reopen:
                    call(ORCHESTRATE, _request(project, "Run it now"))
                    assert trace.read_text().splitlines() == ["chem_compute_project_workflow create"]
            finally:
                proc.terminate()


@pytest.mark.parametrize("suffix", HOLDS)
def test_legacy_enqueued_hold_allows_observation_only(project, screening_arguments, monkeypatch, suffix):
    from chem_compute_campaign import autonomous_planning, research_goal_classification

    server = load_chem_mcp_server()
    monkeypatch.setattr(load_mcp_module("mcp_research_execution"), "invoke_mcp_tool",
                        lambda *_a, **_kw: pytest.fail("unexpected project call"))
    args = {**screening_arguments, "research_question": screening_arguments["research_question"] + ". " + suffix,
            "execute": True, "dispatch_limit": 0}
    preview = server.chem_compute_research_orchestrate(args)
    assert not preview.get("resume_token") and not list(project.rglob("*.sqlite3"))
    assert not preview["side_effects_executed"]
    assert preview["information_requests"] == ["read_only_request_excludes_execution"]
    assert preview["workflow_plan"]["preview"] is True
    assert "重新规划" in preview["next_action"] and "execute=true" not in preview["next_action"]
    # Use a separate question to build a legacy waiting record without
    # overwriting the preview or allowing even the first stage to run.
    with monkeypatch.context() as legacy:
        legacy.setattr(research_goal_classification, "preview_only", lambda _: False)
        legacy.setattr(autonomous_planning, "preview_only", lambda _: False)
        legacy.setattr(autonomous_planning, "submission_conflict", lambda *a, **kw: False)
        first = server.chem_compute_research_orchestrate({
            **args, "research_question": "Legacy. " + args["research_question"],
        })
    assert first["status"] == "waiting" and first["resume_token"]
    store = ResearchPlanStore(project)
    original = store.read(first["plan_id"])
    held = server.chem_compute_research_orchestrate({
        **args, "research_question": "Legacy. " + args["research_question"],
    })
    assert held["plan_persistence"]["recoverable"] and not held["side_effects_executed"]
    assert not held["resume_token"] and held["plan"]["parent_plan_id"] == first["plan_id"]
    assert not store.read(held["plan_id"]).get("latest_receipt")
    params = {"project_root": str(project), "plan_id": first["plan_id"], "resume_token": first["resume_token"]}
    for execute in (False, True):
        result = server.chem_compute_research_continue({**params, "execute": execute})
        if execute:
            assert result["blockers"] == ["read_only_request_excludes_execution"]
        else:
            assert result["status"] == "waiting" and result["queue_tasks"] == first["queue_tasks"]
        assert not result["side_effects_executed"] and store.read(first["plan_id"]) == original


def test_status_only_continuation_under_submission_hold(entry):
    server, args, calls, states, store = entry
    first = server.chem_compute_research_orchestrate({
        **args, "research_question": "只看队列, 不要提交",
        "steps": [{"step_id": "check", "stage_kind": "monitor", "tool_name": "chem_compute_project_status",
                   "arguments": {"task_id": "existing"}}],
    })
    assert first["status"] == "waiting"
    states["monitor"] = "completed"
    result = server.chem_compute_research_continue({
        "project_root": str(store.project_root), "plan_id": first["plan_id"],
        "resume_token": first["resume_token"], "execute": True,
    })
    assert result["status"] == "completed"
    assert [stage for stage, _ in calls] == ["monitor", "monitor"]


@pytest.mark.parametrize("suffix", [
    HOLDS[0], HOLDS[2], HOLDS[3], "Do not actually submit any job",
    "Don't automatically submit again", "Do not submit this calculation",
    "只读已有输出, 先不要重新运行", "Do not actually calculate anything",
])
def test_launch_hold_preserves_requested_local_orca_read(project, monkeypatch, suffix):
    server = load_chem_mcp_server()
    execution = load_mcp_module("mcp_research_execution")
    invoke = execution.invoke_mcp_tool
    seen = []

    def local_only(domain, name, tools, arguments, **kwargs):
        assert name == "chem_compute_project_analyze" and arguments["backend"] == "local"
        seen.append(name)
        return invoke(domain, name, tools, arguments, **kwargs)

    monkeypatch.setattr(execution, "invoke_mcp_tool", local_only)
    params = skill_example("chem-real-compute-orchestration", ORCHESTRATE,
                           case="existing_orca_energy", reference="workflows.md")
    if suffix.isascii():
        params["research_question"] = "Read the existing ORCA output and extract the energy"
    params["research_question"] += ". " + suffix
    (project / "water.out").write_text("FINAL SINGLE POINT ENERGY -1.117\n****ORCA TERMINATED NORMALLY****\n")
    for _ in range(2):
        result = server.chem_compute_research_orchestrate({**params, "project_root": str(project)})
        assert result["status"] == "completed"
        parsed = result["completed_steps"][0]["result"]
        assert parsed["analysis_result"]["energy_hartree"] == pytest.approx(-1.117)
    assert seen == ["chem_compute_project_analyze"]


@pytest.mark.parametrize("suffix", HOLDS)
def test_legacy_direct_hold_preserves_waiting_receipt(entry, monkeypatch, suffix):
    from chem_compute_campaign import (
        autonomous_orchestration,
        autonomous_planning,
        research_goal_classification,
    )

    server, args, calls, states, store = entry
    with monkeypatch.context() as legacy:
        for module in (research_goal_classification, autonomous_planning):
            legacy.setattr(module, "preview_only", lambda _: False)
            legacy.setattr(module, "submission_conflict", lambda *a, **kw: False)
        legacy.setattr(autonomous_orchestration, "research_execution_conflict", lambda *a, **kw: None)
        first = server.chem_compute_research_orchestrate({
            **args, "research_question": args["research_question"] + " " + suffix,
        })
    assert first["status"] == "waiting"
    before = store.read(first["plan_id"])
    calls.clear()
    states["monitor"] = "completed"
    held = server.chem_compute_research_orchestrate({
        **args, "research_question": args["research_question"] + " " + suffix,
    })
    assert held["plan_persistence"]["recoverable"] and not held["side_effects_executed"]
    assert not held["resume_token"] and held["plan"]["parent_plan_id"] == first["plan_id"]
    assert not store.read(held["plan_id"]).get("latest_receipt")
    params = {"project_root": str(store.project_root), "plan_id": first["plan_id"],
              "resume_token": first["resume_token"]}
    check = server.chem_compute_research_continue({**params, "execute": False})
    assert check["status"] == "waiting" and not check["side_effects_executed"]
    for extra in ({}, {"execute": True}):
        blocked = server.chem_compute_research_continue({**params, **extra})
        assert blocked["blockers"] == ["read_only_request_excludes_execution"]
        assert not calls and store.read(first["plan_id"]) == before


@pytest.mark.parametrize("start", [True, False, None])
def test_reopening_previously_misclassified_workflow_keeps_its_record(project, monkeypatch, start):
    from chem_compute_campaign import autonomous_orchestration, autonomous_planning

    server = load_chem_mcp_server()
    args = _request(project, "no jobs should be launched")
    if start is None:
        args["available_resources"].pop("start_on_create")
    else:
        args["available_resources"]["start_on_create"] = start
    execution = load_mcp_module("mcp_research_execution")

    def blocked(*args, **kwargs):
        return {"call_status": "ok", "payload": {"status": "blocked", "blockers": ["legacy_adapter"]}}

    with monkeypatch.context() as legacy:
        legacy.setattr(autonomous_planning, "launch_restricted", lambda *a: False)
        legacy.setattr(autonomous_planning, "submission_conflict", lambda *a, **kw: False)
        legacy.setattr(autonomous_orchestration, "research_execution_conflict", lambda *a, **kw: None)
        legacy.setattr(execution, "invoke_mcp_tool", blocked)
        first = server.chem_compute_research_orchestrate(args)
    store = ResearchPlanStore(project)
    original = store.read(first["plan_id"])
    assert original["latest_receipt"]["status"] == "blocked"
    monkeypatch.setattr(execution, "invoke_mcp_tool", lambda *a, **kw: pytest.fail("legacy replay"))
    held = server.chem_compute_research_orchestrate(args)
    assert held["status"] == "planned" and not held["side_effects_executed"]
    assert held["plan_persistence"]["recoverable"]
    assert store.read(first["plan_id"]) == original
    stored = store.read(held["plan_id"])
    assert stored["steps"][0]["arguments"]["execute"] is False
    assert stored["parent_plan_id"] == first["plan_id"]
    assert "latest_receipt" not in stored
    monkeypatch.setattr(ResearchPlanStore, "bind_plan", lambda *a: pytest.fail("identical preview rebound"))
    reopened = server.chem_compute_research_orchestrate(args)
    assert reopened["plan_id"] == held["plan_id"] and not reopened["resume_token"]
    assert reopened["plan_persistence"]["recoverable"]
    assert store.read_objective(first["objective_ref"])["plan_refs"] == [first["plan_id"], held["plan_id"]]
    assert store.read(first["plan_id"]) == original


def test_workflow_registration_after_preview_does_not_launch(project, monkeypatch):
    server = load_chem_mcp_server()
    seen = []

    def register(domain, name, tools, arguments, **kwargs):
        assert name == "chem_compute_project_workflow" and arguments["action"] == "create"
        assert arguments["execute"] is True and arguments["start_on_create"] is False
        seen.append(arguments["workflow_id"])
        return {"call_status": "ok", "payload": {"status": "created", "workflow_dir": str(project / "wf")}}

    monkeypatch.setattr(load_mcp_module("mcp_research_execution"), "invoke_mcp_tool", register)
    params = skill_example("chem-real-compute-orchestration", ORCHESTRATE,
                           case="continue_vasp_chain", reference="workflows.md")
    params["project_root"] = str(project)
    preview = server.chem_compute_research_orchestrate(params)
    assert preview["status"] == "planned" and not seen
    params["execute"] = True
    registered = server.chem_compute_research_orchestrate(params)
    assert registered["status"] == "completed"
    step, = registered["completed_steps"]
    assert step["status"] == "created"
    assert not registered.get("resume_token")
    replay = server.chem_compute_research_orchestrate(params)
    assert replay["plan_id"] == registered["plan_id"] and not replay["side_effects_executed"]
    assert seen == [params["available_resources"]["workflow_id"]]


def test_user_confirmation_creates_new_plan_not_a_replayed_start(project, monkeypatch):
    server = load_chem_mcp_server()
    seen = []

    def observe(domain, name, tools, arguments, **kwargs):
        assert name == "chem_compute_project_workflow"
        seen.append(arguments["action"])
        return {"call_status": "ok", "payload": (
            {"status": "started", "workflow_dir": str(project / "workflow")}
            if arguments["action"] == "create" else {"status": "ok", "progression_status": "running"}
        )}

    monkeypatch.setattr(load_mcp_module("mcp_research_execution"), "invoke_mcp_tool", observe)
    held = server.chem_compute_research_orchestrate(_request(project, HOLDS[0]))
    assert held["status"] == "planned" and not seen
    updated = {**_request(project, "已确认, 现在启动"), "objective_ref": held["objective_ref"]}
    active = server.chem_compute_research_orchestrate(updated)
    assert active["status"] == "waiting" and active["plan"]["parent_plan_id"] == held["plan_id"]
    again = server.chem_compute_research_orchestrate(updated)
    assert again["plan_id"] == active["plan_id"] and not again["side_effects_executed"]
    assert seen == ["create", "status"]
    stored = ResearchPlanStore(project).read(held["plan_id"])
    assert "latest_receipt" not in stored and stored["resource_scope"]["start_on_create"] is False
