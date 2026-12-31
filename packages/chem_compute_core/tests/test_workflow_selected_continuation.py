from __future__ import annotations

from pathlib import Path

import pytest
import test_research_queue_entry as queue_cases
from _mcp_router_helpers import load_chem_mcp_server
from chem_compute_ops.research_plan_store import ResearchPlanStore

project = queue_cases.project
screening_arguments = queue_cases.screening_arguments


def test_partial_workflow_resume_offers_only_selected_saved_stages(
    project, screening_arguments, monkeypatch,
):
    server = load_chem_mcp_server()
    tools = server.build_tools("compute")
    calls = []
    queue_cases._observe_tool_calls(server, monkeypatch, calls)

    def call(tool, arguments):
        reply = server.invoke_mcp_tool("compute", tool, tools, arguments, execution_mode="assist")
        assert reply["call_status"] == "ok", reply.get("error")
        return reply["payload"]

    def workflow(action, **kwargs):
        return call("chem_compute_project_workflow", {
            "workflow_id": "compare", "project_root": str(project), "action": action, **kwargs,
        })

    def enqueue(label, limit):
        result = call("chem_compute_research_orchestrate", {
            **screening_arguments, "research_question": screening_arguments["research_question"] + label,
            "execute": True, "dispatch_limit": limit,
        })
        assert result["status"] == "waiting"
        return result["plan_id"]

    first, second = enqueue(" A", 0), enqueue(" B", 1)
    assert not calls
    store = ResearchPlanStore(project)
    first_before = store.read(first)
    second_before = store.read(second)
    assert len(second_before["latest_receipt"]["stage_receipts"]) == 1
    created = workflow("create", plan_ids=[first, second], execute=True, max_seconds=600)
    assert created["status"] == "created"
    checkpoint = Path(created["workflow_dir"]) / "state.json"
    saved = checkpoint.read_bytes()
    assert workflow("pause_local", execute=True)["status"] == "local_operations_draining"
    assert workflow("stop", execute=True)["status"] == "stop_requested"
    monkeypatch.setattr("project_worker._start_workflow", lambda *a, **kw: pytest.fail("group launch"))
    for action in ("start", "resume"):
        for scope in ({"plan_ids": ["outside"]}, {"plan_ids": [second, second]},
                      {"branches": [{}]}, {"task_id": "unrelated"}):
            reply = workflow(action, **scope, execute=True)
            assert reply["blockers"] == ["workflow_selection_mismatch"]
            assert call(**reply["next_call"])["stop_requested"]

    def selection(execute):
        result = workflow("resume", plan_ids=[second], execute=execute)
        assert result["status"] == ("blocked" if execute else "planned")
        assert not result["side_effects_executed"] and result["unselected_count"] == 1
        row, = result["selected_plans"]
        assert row["plan_id"] == second
        return row

    preview = call(**selection(False)["next_call"])
    assert preview["status"] == "waiting" and not preview["side_effects_executed"]
    handoff = selection(True)["next_call"]
    assert store.read(second) == second_before
    assert not calls and handoff["arguments"]["dispatch_limit"] == 1
    completed = call(**handoff)
    assert completed["status"] == "completed"
    assert completed["stage_receipts"][0] == second_before["latest_receipt"]["stage_receipts"][0]
    assert call(**handoff)["status"] == "completed"
    assert len(calls) == 1
    assert selection(True) == {"plan_id": second, "status": "completed"}
    status = workflow("status")
    assert status["stop_requested"] and status["local_operations_paused"]
    assert store.read(first) == first_before and checkpoint.read_bytes() == saved


def test_selected_failed_plan_does_not_offer_an_old_waiting_token(project, screening_arguments):
    server = load_chem_mcp_server()
    from project_worker import workflow_control

    def queued(label):
        result = server.chem_compute_research_orchestrate({
            **screening_arguments, "research_question": screening_arguments["research_question"] + label,
            "execute": True, "dispatch_limit": 0,
        })
        return result["plan_id"]

    first, second = queued(" A"), queued(" B")
    key = {"project_root": str(project), "workflow_id": "interrupted"}
    workflow_control({**key, "action": "create", "plan_ids": [first, second],
                      "max_seconds": 600, "execute": True})
    store = ResearchPlanStore(project)
    latest = store.read(second)["latest_receipt"]
    store.write_receipt(second, {**latest, "status": "blocked", "blockers": ["interrupted_stage"]})
    response = workflow_control({**key, "action": "resume", "plan_ids": [second], "execute": False})
    plan, = response["selected_plans"]
    assert plan["status"] == "blocked" and plan["blockers"] == ["interrupted_stage"]
    assert "next_call" not in plan


def test_recipe_and_explicit_plan_reuse_the_same_completed_bindings(project, screening_arguments, monkeypatch):
    import json

    server = load_chem_mcp_server()
    from project_worker import tick_research, workflow_completion, workflow_control

    calls = []
    queue_cases._observe_tool_calls(server, monkeypatch, calls)
    recipe = {"recipe_batch": {
        "recipe_id": screening_arguments["recipe_id"],
        "shared_inputs": screening_arguments["recipe_inputs"], "items": [{}],
    }}

    def complete(workflow_id, selection, ticks):
        response = workflow_control({
            "project_root": str(project), "workflow_id": workflow_id, "action": "create",
            "max_seconds": 120, "execute": True, **selection,
        })
        directory = Path(response["workflow_dir"])
        state = json.loads((directory / "state.json").read_text())
        for _ in range(ticks):
            tick_research(directory, state)
        assert state["status"] == "completed"
        item, = state["branches"]
        assert item["wait_reason"] is None
        completion = workflow_completion(directory, state)
        assert completion["outcome"] == "completed_without_scientific_qualification"
        return item["result"], completion["branches"][0]

    original, branch = complete("original", recipe, 3)
    assert branch["objective_ref"] and branch["branch_ref"] and len(branch["stage_bindings"]) == 2
    plan_id = branch["plan_id"]
    store = ResearchPlanStore(project)
    before = store.read(plan_id)
    assert complete("reuse-recipe", recipe, 1) == (original, branch)
    assert complete("reuse-plan", {"plan_ids": [plan_id]}, 1) == (original, branch)
    assert len(calls) == 1 and store.read(plan_id) == before


@pytest.mark.parametrize("outcome", ["cancelled", "failed", "outcome_unknown"])
def test_terminal_queue_advice_only_continues_the_other_waiting_plan(project, monkeypatch, outcome):
    calls = []

    def adapter(invocation, _invoke):
        step = invocation.stage.stage_id
        calls.append((invocation.workflow_id, step))
        if step == "child" and invocation.workflow_id == first["plan_id"]:
            if outcome == "outcome_unknown":
                raise RuntimeError("fixture interrupted dispatch")
            return queue_cases._chain_fixture_receipt(invocation, state=outcome)
        return queue_cases._chain_fixture_receipt(invocation)

    recipe = queue_cases._install_chain_fixture(monkeypatch, stage_names=("parent", "child"), handler=adapter)
    server = load_chem_mcp_server()
    args = queue_cases._fixture_arguments(project, recipe)
    first = server.chem_compute_research_orchestrate(args)
    second = server.chem_compute_research_orchestrate({
        **args, "research_question": args["research_question"] + " comparison",
    })
    stopped = queue_cases._continue(server, project, first, execute=True)
    assert stopped["status"] == "blocked" and stopped["resume_token"] is None
    assert "child=" + outcome in stopped["next_action"]
    assert stopped["stage_bindings"][0]["output_refs"] == first["stage_bindings"][0]["output_refs"]
    assert not any(h["next_tool"] == "chem_compute_research_continue" for h in stopped["next_action_handoffs"])
    tools = server.build_tools("compute")
    lookup = stopped["next_call"]
    assert lookup["tool"] == "chem_compute_research_list_plans"
    reply = server.invoke_mcp_tool("compute", lookup["tool"], tools, lookup["arguments"])
    assert [p["plan_id"] for p in reply["payload"]["plans"]] == [first["plan_id"]]
    handoff, = second["next_action_handoffs"]
    advanced = server.invoke_mcp_tool("compute", handoff["next_tool"], tools, handoff["tool_arguments"])
    assert advanced["payload"]["status"] == "completed"
    assert "no continuation" in advanced["payload"]["next_action"]
    assert calls == [(first["plan_id"], "parent"), (second["plan_id"], "parent"),
                     (first["plan_id"], "child"), (second["plan_id"], "child")]
