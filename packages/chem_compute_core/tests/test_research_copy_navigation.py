"""A copied project retains its plan history, not a shortcut back to another computer."""

import shutil

import pytest
from _mcp_router_helpers import load_chem_mcp_server, load_mcp_module


def test_reopen_copied_plan_from_compact_and_preview(tmp_path, monkeypatch):
    server = load_chem_mcp_server()
    old, new = (tmp_path / machine / "project" for machine in ("old", "new"))
    old.mkdir(parents=True)
    monkeypatch.delenv("CHEM_COMPUTE_TASK_AUTHORITY_DSN", raising=False)
    monkeypatch.setattr(
        load_mcp_module("project_background"), "current_sdk_monitor_thread", lambda: "fixture-session"
    )

    def use(root):
        records = root.parent / "records"
        if root == old:
            records.mkdir()
        monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(root))
        monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(records))

    def snapshot(root):
        return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    def preview(root, **kw):
        steps = [
            dict(step_id=key, stage_kind="monitor", tool_name="chem_compute_project_status",
                 arguments=dict(task_id=key, engine=engine))
            for key, engine in (("slab", "vasp"), ("gas", "orca"))
        ]
        steps.append(dict(step_id="review", stage_kind="analyze", tool_name="chem_compute_project_analyze",
                          arguments=dict(task_id="slab"), depends_on=["slab", "gas"]))
        result = server.chem_compute_research_orchestrate(dict(
            project_root=str(root), available_resources=dict(project_root=str(root)),
            research_question="汇总 VASP 吸附结构与 ORCA 气相参照, 先整理待处理任务",
            steps=steps, execute=False, **kw,
        ))
        assert result["status"] == "planned" and not result["side_effects_executed"]
        return result

    use(old)
    first = preview(old)
    original = snapshot(old)
    shutil.copytree(old, new)
    use(new)
    listed = server.chem_compute_research_list_plans(dict(project_root=str(new)))
    card, = listed["objectives"]
    assert card["details"]["project_root"] == str(new.resolve())
    tasks = server.build_tools("compute")["chem_compute_project_tasks"]
    compact = tasks.handler(dict(project_root=str(new), view="compact", session_id="fixture-session"))
    context = compact["hookSpecificOutput"]["additionalContext"]
    assert str(new.resolve()) in context and str(old.resolve()) not in context
    assert "execution_store_unavailable" in context
    query = dict(project_root=str(new), objective_ref=card["objective_ref"])
    missing = server.chem_compute_research_list_plans(query)
    assert missing["task_lookup_status"] == "execution_store_unavailable" and not missing["tasks"]
    assert not (new.parent / "records").exists()
    assert snapshot(new) == original
    with monkeypatch.context() as patch:
        patch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", "relative-invalid")
        rejected = server.chem_compute_research_list_plans(query)
        assert "evidence_root_invalid" in rejected["blockers"]
        refused = tasks.handler(dict(project_root=str(new), view="compact", session_id="fixture-session"))
        assert "evidence_root_invalid" in refused["blockers"]
    second = preview(new, objective_ref=card["objective_ref"])
    details = second["objective_context"]["details"]
    assert details["project_root"] == str(new.resolve())
    reopened = getattr(server, details["tool"])({k: v for k, v in details.items() if k != "tool"})
    assert reopened["objective"]["project_root"] == str(old.resolve())
    assert reopened["objective"]["active_plan_id"] == second["plan"]["plan_id"]
    plans = {p["plan_id"]: p for p in reopened["plan_details"]}
    assert set(plans) == {first["plan"]["plan_id"], second["plan"]["plan_id"]}
    assert all(p["steps"][-1]["depends_on"] == ["slab", "gas"] for p in plans.values())
    assert snapshot(old) == original


@pytest.mark.parametrize("case", ["explicit_step", "inherited_root", "queue"])
def test_copied_waiting_plan_is_a_receipt_not_local_execution(tmp_path, monkeypatch, case):
    from test_research_entry_recovery import entry
    from test_research_queue_entry import project, screening_arguments

    old = project.__wrapped__(tmp_path, monkeypatch)
    server, args, calls, _, store = entry.__wrapped__(old, monkeypatch)
    if case == "queue":
        args = {**screening_arguments.__wrapped__(old), "execute": True, "dispatch_limit": 0}
    else:
        nested = {"project_root": str(old)} if case == "explicit_step" else {}
        args["steps"] = [{
            "step_id": "watch", "stage_kind": "monitor", "tool_name": "chem_compute_project_status",
            "arguments": {"task_id": "sample", **nested},
        }]
    first = server.chem_compute_research_orchestrate(args)
    assert first["status"] == "waiting"
    calls.clear()
    new = tmp_path / "second" / old.name
    shutil.copytree(old, new)
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(new))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(new.parent / "absent"))

    def files():
        return {p: p.stat().st_mtime_ns for root in (old, new) for p in root.rglob("*")}

    before = files()
    listed = server.chem_compute_research_list_plans({"project_root": str(new)})
    item, = listed["plans"]
    params = {"project_root": str(new), "plan_id": item["plan_id"], "resume_token": item["resume_token"]}
    resume = server.chem_compute_research_continue
    original = store.read(first["plan_id"])
    with monkeypatch.context() as patch:
        def no_lock(*args):
            pytest.fail("no execution lock may be opened on a historical project copy")

        patch.setattr(type(store), "execution_lock", no_lock)
        invalid = resume({**params, "execute": False, "resume_token": "invalid"})
        assert invalid["blockers"] == ["research_resume_token_invalid"]
        viewed = resume({**params, "execute": False})
        assert viewed["status"] == "waiting" and viewed["historical_read_only"]
        assert viewed["plan_persistence"]["status"] == "saved" and not viewed["side_effects_executed"]
        evidence = "stage_bindings" if case == "queue" else "completed_steps"
        assert viewed[evidence] == original["latest_receipt"][evidence]
        assert not viewed["next_action_handoffs"]
        rejected = resume({**params, "execute": True})
        assert rejected["blockers"] == ["research_project_root_conflict"]
        assert not calls and files() == before and not (new.parent / "absent").exists()

    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(old))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    same = resume({**params, "project_root": str(old), "execute": False})
    assert same["status"] == "waiting" and not same.get("historical_read_only")
    assert store.read(first["plan_id"]) == original


def test_machine_status_queries_do_not_initialize_an_execution_store(tmp_path, monkeypatch):
    server = load_chem_mcp_server()
    project = tmp_path / "copy"
    project.mkdir()
    missing = tmp_path / "records"
    monkeypatch.delenv("CHEM_COMPUTE_TASK_AUTHORITY_DSN", raising=False)
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(project))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(missing))
    tools = server.build_tools("compute")

    def call(tool, args):
        reply = server.invoke_mcp_tool(
            "compute", "chem_compute_project_" + tool, tools,
            {"project_root": str(project), **args}, execution_mode="assist",
        )
        assert reply["call_status"] == "ok"
        return reply["payload"]

    queries = [
        ("tasks", {}), ("tasks", {"view": "results"}), ("tasks", {"view": "full"}),
        ("tasks", {"view": "history", "task_id": "sample"}),
        ("workflow", {"workflow_id": "sample"}),
    ]
    for tool, args in queries:
        result = call(tool, args)
        assert result["status"] == "blocked" and result["blockers"] == ["evidence_root_missing"]
        assert not missing.exists()

    missing.mkdir()
    for tool, args in queries[:3]:
        result = call(tool, args)
        assert result["status"] == "ok" and result["tasks"] == []
    assert call(*queries[-1])["blockers"] == ["workflow_not_found"]

    with monkeypatch.context() as denied:
        path_type = type(missing)
        stat = path_type.stat

        def inaccessible(path, *args, **kwargs):
            if path == missing:
                raise PermissionError("access denied")
            return stat(path, *args, **kwargs)

        denied.setattr(path_type, "stat", inaccessible)
        for tool, args in queries:
            result = call(tool, args)
            assert result["status"] == "blocked" and result["blockers"] == ["access denied"]
    assert not list(missing.iterdir()) and not list(project.iterdir())
