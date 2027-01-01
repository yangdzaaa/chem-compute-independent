"""A changed question must not present a previous branch's answer as current."""
from copy import deepcopy
from pathlib import Path

from chem_compute_ops.research_plan_store import ResearchPlanStore

pytest_plugins = ["test_project_execution_flow"]


def test_reopen_changed_conformer_without_losing_evidence_or_executing_preview(project):
    server, params, _ = project
    tools = server.build_tools("compute")
    root = Path(params["project_root"])
    store = ResearchPlanStore(root)

    def call(name, **arguments):
        response = server.invoke_mcp_tool(
            "compute", "chem_compute_" + name, tools, {"project_root": str(root), **arguments},
            execution_mode="assist",
        )
        assert response["call_status"] == "ok", response.get("error")
        return response["payload"]

    branch = dict(branch_ref="compare", research_question_ref="q.energy")
    sibling = dict(branch_ref="barrier", research_question_ref="q.barrier")
    original = dict(branches=[dict(branch, question="Energy of A?"), dict(sibling, question="Barrier?")])
    request = dict(research_question="Analyze existing ORCA output for A",
                   available_resources={"project_root": str(root)}, scope_manifest=original, **branch)
    task = dict(task_id="sample-a", engine="orca", backend="local", log_path="a.out", execute=True)
    (root / "a.out").write_text("FINAL SINGLE POINT ENERGY -4.5\n****ORCA TERMINATED NORMALLY****\n")
    first = call("research_orchestrate", **request, execute=False, steps=[
        dict(step_id="read", stage_kind="analyze", tool_name="chem_compute_project_analyze", arguments=task),
    ])
    assert first["status"] == "planned"
    ref = first["objective_ref"]
    plan = store.read(first["plan"]["plan_id"])
    assert "latest_receipt" not in plan
    analysis = call("project_analyze", **task, **branch, objective_ref=ref)
    assert analysis["analysis_result"]["energy_hartree"] == -4.5
    review = dict(objective_ref=ref, objective_update_only=True)
    result = call("research_orchestrate", **request, **review, complete_objective=True, branch_updates=[
        dict(branch, status="answered", evidence_refs=[analysis["task_record_ref"]], conclusion="A = -4.5 Hartree"),
        dict(sibling, status="deferred", source="user", reason="Wait for endpoint structures."),
    ])
    previous = result["objective"]
    assert previous["objective_status"] == "completed"
    changed = deepcopy(request)
    changed["research_question"] = "Analyze existing ORCA output for B"
    changed["scope_manifest"]["branches"][0]["question"] = "Energy of B?"
    call("research_orchestrate", **changed, **review, goal_revision_source="user")
    reopened = call("research_list_plans", objective_ref=ref)
    objective = reopened["objective"]
    assert objective["objective_status"] == "active"
    state = objective["branch_states"]["compare"]
    assert state["status"] == "pending" and not state["evidence_refs"] and "conclusion" not in state
    assert not state.get("task_evidence")
    assert objective["branch_states"]["barrier"] == previous["branch_states"]["barrier"]
    saved = objective["scope_history"][-1]
    assert saved["scope_manifest"] == original and saved["goal_revision"] == 1
    assert saved["branch_states"]["compare"] == previous["branch_states"]["compare"]
    assert [t["task_id"] for t in reopened["tasks"]] == ["sample-a"]
    assert store.read(plan["plan_id"]) == plan
    assert reopened["plans"][0]["status"] == "planned"
    assert reopened["plans"][0]["goal_revision"] == 1
    assert reopened["plans"][0]["scope_manifest_changed"] and not reopened["plans"][0]["has_receipt"]
    assert reopened["objectives"][0]["revised_pending_branches"] == ["compare"]
    assert "execute=false" in reopened["next_action"] and "scope_history" in reopened["next_action"]
    assert not reopened["side_effects_executed"]
    overview = (root / "00_项目概览.md").read_text()
    assert "目标修订: 1" in overview and "无执行回执" in overview and "研究范围已变" in overview
    assert "Energy of B?" in overview and "A = -4.5 Hartree" not in overview
    blocked = call("research_orchestrate", **changed, **review, complete_objective=True)
    assert blocked["blockers"] == ["research_objective_unanswered_scope"]

    note = call("project_tasks", task_id="sample-a", view="annotate", note="Check A before comparing.")
    assert note["status"] == "recorded"
    after_note = call("research_list_plans", objective_ref=ref)
    assert after_note["tasks"][0]["previous_scope_index"] == 0
    assert after_note["objective"]["branch_states"]["compare"] == state
    repeated = call("project_analyze", **task)
    assert repeated["analysis_id"] == analysis["analysis_id"]
    assert store.read_objective(ref)["branch_states"]["compare"] == state

    # Same project and task name but newly measured bytes: show them as
    # unreviewed current evidence, without claiming an answer for B.
    (root / "a.out").write_text("FINAL SINGLE POINT ENERGY -3.5\n****ORCA TERMINATED NORMALLY****\n")
    revised = call("project_analyze", **task, **branch, objective_ref=ref)
    assert revised["analysis_result"]["energy_hartree"] == -3.5
    after = call("research_list_plans", objective_ref=ref)
    assert "previous_scope_index" not in after["tasks"][0]
    now = after["objective"]["branch_states"]["compare"]
    assert now["status"] == "in_progress" and not now["evidence_refs"]
    assert now["task_evidence"]["sample-a"]["analysis_id"] == revised["analysis_id"]
    assert after["objective"]["scope_history"][-1] == saved
    final = call("research_orchestrate", **changed, **review, complete_objective=True, branch_updates=[
        dict(branch, status="answered", evidence_refs=[analysis["task_record_ref"], revised["task_record_ref"]],
             conclusion="B = -3.5 Hartree; previous reference A = -4.5 Hartree"),
    ])
    assert final["objective"]["objective_status"] == "completed"


def test_only_changed_condition_needs_fresh_review(tmp_path):
    store = ResearchPlanStore(tmp_path)
    branches = [
        dict(branch_ref=name, research_question_ref="q." + name, question="Adsorption free energy?", temperature=298)
        for name in ("alpha", "beta")
    ]
    first = store.capture_objective("Compare two surfaces", scope_manifest=dict(branches=branches))
    ref = first["objective_ref"]
    answers = [dict(branch_ref=name, research_question_ref="q." + name, status="answered",
                    conclusion=name + " at 298 K", evidence_refs=[name + ".298"]) for name in ("alpha", "beta")]
    def observe(name, calculation, jobs):
        store.record_task_result(dict(
            objective_ref=ref, branch_ref=name, research_question_ref="q." + name,
            task_id="point-" + name, action="status", calculation_id=calculation,
            job_ids=jobs, status="running",
        ), "fixture:" + calculation)

    observe("alpha", "run1", ["401"])
    observe("beta", "run2", ["402"])
    reviewed = store.update_objective(ref, branch_updates=answers, complete=True)
    revised = dict(branches=[branches[1], dict(branches[0], temperature=400)])
    second = store.update_objective(ref, scope_manifest=revised)
    assert second["goal_revision"] == 1 and second["objective_status"] == "active"
    assert second["branch_states"]["beta"] == reviewed["branch_states"]["beta"]
    assert second["branch_states"]["alpha"]["status"] == "pending"
    assert list(second["scope_history"][0]["branch_states"]) == ["alpha"]
    observe("alpha", "run1", ["401"])
    observe("beta", "run3", ["403"])
    checked = store.read_objective(ref)["branch_states"]
    assert checked["alpha"]["status"] == "pending"
    assert checked["beta"]["task_evidence"]["point-beta"]["job_ids"] == ["403"]
    assert checked["beta"]["evidence_refs"] == ["beta.298"]
    observe("alpha", "run4", ["401"])
    current = store.read_objective(ref)["branch_states"]["alpha"]
    assert current["status"] == "in_progress"
    assert current["task_evidence"]["point-alpha"]["calculation_id"] == "run4"
    final = store.update_objective(ref, scope_manifest=revised, complete=True, branch_updates=[
        dict(answers[0], evidence_refs=["alpha.400"], conclusion="alpha at 400 K")
    ])
    assert final["objective_status"] == "completed" and len(final["scope_history"]) == 1
    assert final["branch_states"]["alpha"]["evidence_refs"] == ["alpha.400"]
