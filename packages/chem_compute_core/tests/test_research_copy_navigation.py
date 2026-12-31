"""A copied project retains its plan history, not a shortcut back to another computer."""

import shutil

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
