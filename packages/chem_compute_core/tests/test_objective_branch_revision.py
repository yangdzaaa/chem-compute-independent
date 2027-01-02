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


def test_reopened_project_respects_user_deferred_branches_without_hiding_diagnostics(project):
    server, params, _ = project
    tools = server.build_tools("compute")
    root = Path(params["project_root"])

    def call(name, **arguments):
        response = server.invoke_mcp_tool(
            "compute", "chem_compute_" + name, tools, {"project_root": str(root), **arguments},
            execution_mode="assist",
        )
        assert response["call_status"] == "ok", response.get("error")
        return response["payload"]

    def branch(name):
        return dict(branch_ref=name, research_question_ref="q." + name)

    request = dict(
        research_question="Stop the branch if the target bond breaks. No phonons this round.",
        available_resources={"project_root": str(root)}, execute=False, objective_update_only=True,
    )
    scope = dict(exclusions=["phonons this round"], branches=[
        dict(branch(key), question=question) for key, question in
        (("a", "Path A?"), ("b", "Path B?"), ("modes", "Phonon stability?"))
    ])
    ref = call("research_orchestrate", **request, scope_manifest=scope)["objective"]["objective_ref"]
    request["objective_ref"] = ref
    (root / "h2.inp").write_text("! HF STO-3G SP\n%maxcore 64\n* xyz 0 1\nH 0 0 0\nH 0 0 0.75\n*\n")
    prep = dict(engine="orca", backend="local", input_path="h2.inp", task_family="single_point",
                resources=dict(nodes=1, ntasks=1, mem="256M", partition="local", walltime="00:00:10"),
                execute=True, objective_ref=ref)
    # An input prepared before the stop still belongs to this branch after reopening by task ID alone.
    assert call("project_prepare", **prep, **branch("a"), task_id="prior")["status"] == "prepared"
    call("research_orchestrate", **request, branch_updates=[
        dict(branch("a"), status="deferred", source="user", reason="H-H beyond 1 A", evidence_refs=["a.xyz"]),
        dict(branch("modes"), status="deferred", source="user", reason="No phonons this round"),
    ])
    stopped = call("research_list_plans", objective_ref=ref)["objective"]["branch_states"]
    for key in ("a", "modes"):
        result = call("project_prepare", **prep, **branch(key), task_id="new-" + key)
        assert result["blockers"] == ["research_plan_branch_deferred"]
        assert not result["files_written"] and result["branch_ref"] == key
        assert "objective_update_only" in result["next_step"]
    preview = call("project_submit", task_id="prior", engine="orca", backend="local", execute=False)
    assert preview["blockers"] == ["research_plan_branch_deferred"] and not preview["can_submit"]
    assert call("project_prepare", **prep, **branch("b"), task_id="new-b")["status"] == "prepared"
    (root / "a.out").write_text("FINAL SINGLE POINT ENERGY -1.1\n****ORCA TERMINATED NORMALLY****\n")
    analysis = call("project_analyze", task_id="diagnostic", engine="orca", backend="local", log_path="a.out",
                    execute=True, objective_ref=ref, **branch("a"))
    assert analysis["analysis_result"]["energy_hartree"] == -1.1
    restored = call("research_list_plans", objective_ref=ref)["objective"]
    assert restored["branch_states"]["a"]["status"] == "deferred"
    assert restored["branch_states"]["a"]["evidence_refs"] == ["a.xyz"]
    call("research_orchestrate", **request, branch_updates=[
        dict(branch("a"), status="pending", source="user", reason="Resume A with corrected input"),
    ])
    assert call("project_prepare", **prep, **branch("a"), task_id="new-a")["status"] == "prepared"
    updated = call("research_list_plans", objective_ref=ref)["objective"]
    assert updated["branch_states"]["modes"] == stopped["modes"]
    assert updated["scope_manifest"]["exclusions"] == scope["exclusions"]


def test_deferred_branch_does_not_supersede_existing_dispatch_evidence(project):
    from chem_compute_ops.project_task_store import latest_task, project_task_call, save_task_event

    _, args, _ = project
    store = ResearchPlanStore(args["project_root"])
    branch = dict(branch_ref="a", research_question_ref="q.a")
    objective = store.capture_objective("Test candidate A", scope_manifest={
        "branches": [dict(branch, question="Candidate A?")],
    })
    ref = objective["objective_ref"]
    requests = {}
    for task, action, result in (
        ("known", "submit", {"status": "submitted", "job_id": "123"}),
        ("uncertain", "submit_intent", {"status": "started", "submission_uncertain": True}),
        ("unstarted", "prepare", {"status": "prepared"}),
    ):
        request = dict(args, task_id=task, objective_ref=ref, **branch)
        save_task_event(request, action=action, result=result)
        requests[task] = dict(project_root=args["project_root"], task_id=task, execute=True)
    store.update_objective(ref, branch_updates=[
        dict(branch, status="deferred", source="user", reason="No new jobs"),
    ])

    def forbidden(_arguments):
        raise AssertionError("No dispatch allowed")

    submit = project_task_call(forbidden, action_name="submit")
    assert submit(requests["known"])["submission_reused"]
    assert submit(requests["uncertain"])["next_action"] == "reconcile"
    original = latest_task(requests["unstarted"])
    assert submit(requests["unstarted"])["blockers"] == ["research_plan_branch_deferred"]
    assert latest_task(requests["unstarted"]) == original


def test_deferred_branch_cards_keep_evidence_and_only_replace_new_dispatch(project):
    import json

    from chem_compute_ops.project_task_store import (
        TaskIntegrations,
        save_task_event,
        task_integrations_scope,
    )

    server, params, _ = project
    tools = server.build_tools("compute")
    root = params["project_root"]
    store = ResearchPlanStore(root)
    a = dict(branch_ref="a", research_question_ref="question.a")
    b = dict(branch_ref="b", research_question_ref="question.b")
    scope = dict(branches=[dict(a, question="Path A?"), dict(b, question="Path B?")])
    ref, other = (store.capture_objective(title, scope_manifest=scope)["objective_ref"]
                  for title in ("Stop only the disconnected path", "Independent study"))

    def call(name="project_tasks", **arguments):
        reply = server.invoke_mcp_tool(
            "compute", "chem_compute_" + name, tools, dict(project_root=root, **arguments), execution_mode="assist",
        )
        assert reply["call_status"] == "ok"
        return reply["payload"]

    with task_integrations_scope(TaskIntegrations(thread_identity=lambda: "old")):
        for key, branch, goal in (("other", a, other), ("next", b, ref), ("stopped", a, ref)):
            save_task_event(dict(params, **branch, task_id=key, objective_ref=goal), action="prepare",
                            result=dict(status="prepared"))
    initial = call()
    assert all(row["next_action"] == "submit" for row in initial["tasks"])
    store.update_objective(ref, branch_updates=[dict(
        a, status="deferred", source="user", reason="H-H distance above limit", evidence_refs=["a.xyz"],
    )])
    held = call(if_task_version=initial["task_version"])
    plans = call("research_list_plans", objective_ref=ref)
    assert plans["objective"]["branch_states"]["a"]["evidence_refs"] == ["a.xyz"]
    context = call(view="compact", session_id="old")["hookSpecificOutput"]["additionalContext"]
    cards = json.loads(context.removeprefix("Chem Compute 持久任务恢复 "))
    for rows in (held["tasks"], plans["tasks"], cards, call(view="results", fields=["next_call"])["tasks"]):
        indexed = {row["task_id"]: row for row in rows}
        stopped = indexed["stopped"]
        assert stopped["next_action"] == "review" and stopped["stage"] == "prepared"
        assert stopped["branch_deferral"] == {"branch_ref": "a", "reason": "H-H distance above limit"}
        assert "research_plan_branch_deferred" in stopped["blockers"]
        assert indexed["next"]["next_action"] == "submit"
        if rows is not plans["tasks"]:
            assert indexed["other"]["next_action"] == "submit"
        if rows is not held["tasks"]:
            assert stopped["next_call"] == {"tool": "chem_compute_research_list_plans",
                                            "arguments": {"project_root": root, "objective_ref": ref}}
    for key, result, expected in (
        ("lost", dict(status="uncertain", submission_uncertain=True), "reconcile"),
        ("live", dict(status="submitted", job_id="230"), "monitor"),
        ("finished", dict(status="completed", job_ids=["231"], scheduler_terminal_confirmed=True), "collect"),
    ):
        save_task_event(dict(params, **a, task_id=key, objective_ref=ref),
                        action="status" if key == "finished" else "submit", result=result)
        assert call(task_id=key)["task"]["next_action"] == expected
    store.update_objective(ref, branch_updates=[dict(a, status="pending", source="user", reason="Resume A")])
    resumed = call(task_id="stopped")["task"]
    assert resumed["submission_state"] == "submit_ready" and "branch_deferral" not in resumed
