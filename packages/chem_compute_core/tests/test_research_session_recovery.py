"""Session changes and read-only research recovery using isolated project stores."""

import json
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

import pytest
from _mcp_router_helpers import load_chem_mcp_server, load_mcp_module
from _mcp_test_helpers import initialize_mcp, mcp_request, skill_example, start_mcp_server
from chem_compute_ops.research_plan_store import ResearchPlanStore
from jsonschema.validators import validator_for
from test_research_entry_recovery import entry as entry
from test_research_queue_entry import project as project
from test_research_queue_entry import screening_arguments as screening_arguments


def _resume(root, first, *, execute):
    return {
        "project_root": str(root), "plan_id": first["plan_id"],
        "resume_token": first["resume_token"], "execute": execute,
    }


def test_read_only_missing_plan_leaves_project_empty(tmp_path):
    server = load_chem_mcp_server()
    result = server.chem_compute_research_continue({
        "project_root": str(tmp_path), "plan_id": "research-plan." + "a" * 20,
        "resume_token": "absent", "execute": False,
    })
    assert result["blockers"] == ["research_plan_missing"]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("scope", [{"project_root": ""}, {"workspace_root": False}, {"project_root": []}])
def test_invalid_declared_scope_never_falls_back_to_environment(entry, scope):
    server, args, calls, _, store = entry
    reply = server.chem_compute_research_orchestrate({
        **args, "available_resources": {"target": "test", **scope},
    })
    assert reply["blockers"] == ["research_project_root_required"]
    assert not calls and not store.directory.exists()


def _monitor(arguments):
    return {"step_id": "monitor", "stage_kind": "monitor",
            "tool_name": "chem_compute_project_status", "arguments": arguments}


def test_blank_nested_root_never_reaches_project_adapter(entry):
    server, args, calls, _, _ = entry
    result = server.chem_compute_research_orchestrate({
        **args, "steps": [_monitor({"project_root": ""})],
    })
    assert result["status"] == "blocked" and "research_project_root_required" in result["blockers"]
    assert not calls


def test_home_alias_binds_overview_and_adapter_to_same_project(entry, tmp_path, monkeypatch):
    server, args, calls, _, _ = entry
    home = tmp_path / "home"
    intended = home / "work"
    unrelated = tmp_path / "~" / "work"
    for root in (intended, unrelated):
        root.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    args.update(project_root="~/work", available_resources={"project_root": "~/work"},
                steps=[_monitor({"project_root": "~/work"})])
    first = server.chem_compute_research_orchestrate(args)
    assert first["status"] == "waiting"
    assert not list(unrelated.iterdir())
    assert (intended / "00_项目概览.md").is_file()
    assert calls[0][1]["project_root"] == str(intended.resolve())
    assert ResearchPlanStore(intended).read(first["plan_id"])["latest_receipt"]["status"] == "waiting"


def test_single_explicit_monitor_observes_fresh_status(entry):
    server, args, calls, states, store = entry
    args["steps"] = [_monitor({"task_id": "check-1"})]
    first = server.chem_compute_research_orchestrate(args)
    assert first["status"] == "waiting"
    states["monitor"] = "completed"
    updated = server.chem_compute_research_orchestrate(args)
    assert updated["plan_id"] == first["plan_id"] and updated["status"] == "completed"
    assert [call[0] for call in calls] == ["monitor", "monitor"]
    assert all(call[1]["project_root"] == str(store.project_root) for call in calls)
    assert not updated["side_effects_executed"]


def test_observation_cannot_advance_direct_chain(entry):
    server, args, calls, states, store = entry
    first = server.chem_compute_research_orchestrate(args)
    assert first["status"] == "waiting"
    original = store.read(first["plan_id"])
    listing = server.chem_compute_research_list_plans({"project_root": str(store.project_root)})
    assert "execute=false" in listing["next_action"]
    states["monitor"] = "completed"
    calls.clear()
    params = _resume(store.project_root, first, execute=True)
    result = server.chem_compute_research_continue(params, observe_only=True)
    assert not calls
    assert result["status"] == "waiting" and not result["side_effects_executed"]
    assert store.read(first["plan_id"]) == original
    assert server.chem_compute_research_continue(params)["status"] == "completed"
    assert [call[0] for call in calls] == ["monitor", "collect", "analyze"]


def test_reclassified_direct_plan_preserves_last_receipt(entry, monkeypatch):
    from chem_compute_campaign import autonomous_orchestration, research_goal_classification

    server, args, calls, _, store = entry
    first = server.chem_compute_research_orchestrate(args)
    original = store.read(first["plan_id"])
    calls.clear()
    for module in (autonomous_orchestration, research_goal_classification):
        monkeypatch.setattr(module, "research_execution_conflict",
                            lambda _, **kw: "read_only_request_excludes_execution")
    result = server.chem_compute_research_continue(_resume(store.project_root, first, execute=True))
    assert "read_only_request_excludes_execution" in result["blockers"] and not calls
    assert store.read(first["plan_id"]) == original


@pytest.mark.parametrize(("question", "change_sibling"), [
    ("Cu screening, preview only", True), ("只看队列, 不要提交计算", False),
    ("Cu screening, no jobs should be launched", True), ("Cu screening, 先不跑", True),
])
def test_revised_read_only_goal_cannot_run_unchanged_branch(project, screening_arguments, question, change_sibling):
    server = load_chem_mcp_server()
    scope = {"branches": [{"branch_ref": "cu", "research_question_ref": "question.cu",
                           "question": "Cu screening"}]}
    first = server.chem_compute_research_orchestrate({
        **screening_arguments, "branch_ref": "cu", "scope_manifest": scope, "execute": True,
    })
    assert first["status"] == "waiting"
    if change_sibling:
        scope["branches"].append({"branch_ref": "ag", "research_question_ref": "question.ag",
                                  "question": "Ag screening"})
    updated = server.chem_compute_research_orchestrate({
        **screening_arguments, "objective_ref": first["objective_ref"],
        "scope_manifest": scope, "research_question": question,
        "objective_update_only": True, "execute": False,
    })
    assert updated["status"] == "saved"
    store = ResearchPlanStore(project)
    before = store.read(first["plan_id"])
    observed = server.chem_compute_research_continue(_resume(project, first, execute=False))
    assert observed["status"] == "waiting"
    stopped = server.chem_compute_research_continue(_resume(project, first, execute=True))
    assert stopped["status"] == "blocked" and "research_plan_scope_revised" in stopped["blockers"]
    assert store.read(first["plan_id"]) == before


def test_unavailable_input_does_not_roll_back_active_analysis(project, monkeypatch):
    server = load_chem_mcp_server()
    name = "chem_compute_research_orchestrate"
    request = skill_example("chem-real-compute-orchestration", name, case="existing_orca_energy",
                            reference="workflows.md")
    request["project_root"] = str(project)
    source = project / "water.out"
    store = ResearchPlanStore(project)
    bound = []
    bind = ResearchPlanStore.bind_plan

    def track(self, objective_ref, plan_id):
        bound.append(plan_id)
        bind(self, objective_ref, plan_id)

    monkeypatch.setattr(ResearchPlanStore, "bind_plan", track)
    for value in (-1.117, -1.247):
        source.write_text(f"FINAL SINGLE POINT ENERGY {value}\n****ORCA TERMINATED NORMALLY****\n")
        updated = server.chem_compute_research_orchestrate(request)
        assert updated["status"] == "completed"
    child = updated["plan_id"]
    bound.clear()
    repeated = server.chem_compute_research_orchestrate(request)
    assert repeated["plan_id"] == child and not repeated["side_effects_executed"]
    source.unlink()
    blocked = server.chem_compute_research_orchestrate(request)
    assert blocked["status"] == "blocked"
    assert store.read_objective(updated["objective_ref"])["active_plan_id"] == child
    assert not bound


def test_replanning_does_not_attach_old_request_to_revised_goal(tmp_path):
    server = load_chem_mcp_server()
    request = {"research_question": "Calculate adsorption energy on a Cu surface",
               "available_resources": {"project_root": str(tmp_path)}, "execute": False}
    first = server.chem_compute_research_orchestrate(request)
    assert first["information_requests"]
    updated = server.chem_compute_research_orchestrate({
        **request, "objective_ref": first["objective_ref"], "objective_update_only": True,
        "research_question": "Only inspect the existing ORCA output",
    })
    assert updated["status"] == "saved"
    store = ResearchPlanStore(tmp_path)
    before = store.read_objective(first["objective_ref"])
    reply = server.chem_compute_research_replan({
        "project_root": str(tmp_path), "parent_plan_id": first["plan_id"],
        "answers": [{"request_id": "clarification.materials_or_structure_source", "value": ["cu.vasp"]}],
    })
    assert reply["status"] == "blocked" and "research_plan_scope_revised" in reply["blockers"]
    assert store.read_objective(first["objective_ref"]) == before


def test_recipe_preview_retains_stage_evidence_on_storage_failure(project, screening_arguments, monkeypatch):
    def fail_write(*args):
        raise OSError("test save failure")

    monkeypatch.setattr(ResearchPlanStore, "write", fail_write)
    result = load_chem_mcp_server().chem_compute_research_orchestrate({
        **screening_arguments, "execute": False,
    })
    assert result["plan_persistence"]["recoverable"] is False
    assert result["status"] == "planned" and result["workflow_plan"]["preview"]
    assert len(result["stage_receipts"]) == 2 and all(s["preview"] for s in result["stage_receipts"])
    assert not result["side_effects_executed"] and not list(project.rglob("*.sqlite3"))


def test_post_dispatch_objective_read_failure_keeps_receipt(entry, monkeypatch):
    server, args, calls, _, store = entry
    original = ResearchPlanStore.read_objective

    def read(self, ref):
        if calls and calls[-1][0] == "monitor":
            raise OSError("offline after execution")
        return original(self, ref)

    monkeypatch.setattr(ResearchPlanStore, "read_objective", read)
    result = server.chem_compute_research_orchestrate(args)
    assert result["status"] == "waiting" and result["side_effects_executed"]
    assert result["resume_token"] == store.read(result["plan_id"])["latest_receipt"]["resume_token"]
    assert "research_objective_refresh_failed" in result["warnings"]
    assert "objective_context" not in result


def test_details_match_visible_summaries_and_isolate_unrelated_damage(tmp_path, monkeypatch):
    server = load_chem_mcp_server()
    args = {"project_root": str(tmp_path), "research_question": "Check Gaussian input", "execute": False}
    for index in range(3):
        created = server.chem_compute_research_orchestrate({
            **args, "available_resources": {"engine": "gaussian", "input_path": f"water{index}.gjf"},
        })
    query = {"project_root": str(tmp_path), "objective_ref": created["objective_ref"]}
    reads = []
    original_read = ResearchPlanStore.read

    def counted_read(self, plan_id):
        reads.append(plan_id)
        return original_read(self, plan_id)

    monkeypatch.setattr(ResearchPlanStore, "read", counted_read)
    page = server.chem_compute_research_list_plans({**query, "limit": 1})
    assert page["total"] == 3 and page["has_more"]
    assert len(reads) == len(set(reads))
    end = server.chem_compute_research_list_plans({**query, "cursor": page["next_cursor"]})
    assert len(end["plans"]) == 2 and not end["has_more"]
    assert [r["plan_id"] for r in end["plan_details"]] == [r["plan_id"] for r in end["plans"]]
    assert page["plans"][0] not in end["plans"]
    assert [record["plan_id"] for record in page["plan_details"]] == [page["plans"][0]["plan_id"]]
    empty = server.chem_compute_research_list_plans({**query, "status": "waiting"})
    assert empty["plan_details"] == empty["plans"] == []
    store = ResearchPlanStore(tmp_path)
    other = store.capture_objective("Separate question")
    store.path(other["objective_ref"]).write_text("corrupt")
    store.path(page["plans"][0]["plan_id"]).write_text("corrupt")
    stale = server.chem_compute_research_list_plans({**query, "cursor": page["next_cursor"]})
    assert stale["blockers"] == ["research_plan_cursor_stale"] and not stale["side_effects_executed"]
    result = server.chem_compute_research_list_plans(query)
    assert result["status"] == "ok" and result["skipped_records"] == 1
    assert len(result["plan_details"]) == len(result["plans"]) == 2
    assert [item["objective_ref"] for item in result["objectives"]] == [created["objective_ref"]]


def test_active_release_hint_follows_pointer_not_user_config(tmp_path, monkeypatch):
    discovery = load_mcp_module("mcp_discovery")
    release = tmp_path / "releases/a"
    runtime = release / "tools/mcp"
    runtime.mkdir(parents=True)
    state = tmp_path / "manager/active-release.json"
    state.parent.mkdir()
    monkeypatch.setattr(discovery, "RUNTIME_ROOT", runtime)
    monkeypatch.setenv("CHEM_COMPUTE_INSTALL_ROOT", str(release))
    monkeypatch.setenv("CHEM_COMPUTE_SHARED_SKILLS_ROOT", str(tmp_path / "shared"))
    monkeypatch.setattr(discovery, "runtime_server_version", lambda: "session-version")

    def discover():
        result = discovery.chem_compute_list_servers({"compact": True})
        assert result["server_version"] == "session-version"
        return result["session_binding"]

    def point_at(path: Path):
        state.write_text(json.dumps({"version": "chem.compute.active-release.v1", "current": {
            "release": str(path), "python": str(tmp_path / "python"),
            "manifest_sha256": "b" * 64, "release_id": "a" * 32,
        }}))

    point_at(release)
    assert discover()["status"] == "current_release"
    point_at(release.parent / "b")
    stale = discover()
    assert stale["status"] == "different_release" and stale["next_action"]
    assert str(tmp_path) not in json.dumps(stale)
    state.write_text("{}")
    assert discover()["status"] == "unverified"
    point_at(release)
    state.write_text(" " * (1024 * 1024) + state.read_text())
    assert discover()["status"] == "unverified"
    point_at(release)
    state.write_text(state.read_text().replace("b" * 64, "invalid"))
    assert discover()["status"] == "unverified"
    point_at(release)
    assert discover()["status"] == "current_release"


def test_missing_session_version_does_not_suggest_reconnecting():
    transition = load_mcp_module("runtime_parity").session_transition
    result = transition("  ", {"status": "ok", "server_version": "new"})
    assert result["status"] == "session_version_unverified"
    assert result["discovery_calls"] == [
        {"tool": "chem_compute_list_servers", "arguments": {"compact": True}},
    ]


@contextmanager
def _research_client(project):
    env = {
        "CHEM_COMPUTE_PROJECT_ROOT": str(project),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(project.parent / "evidence"),
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
        "CHEM_COMPUTE_AUTHORITY_DB": "",
    }
    with start_mcp_server("compute", env_overrides=env) as proc:
        try:
            version = initialize_mcp(proc)["result"]["serverInfo"]["version"]
            validators = {}
            request_id = 1

            def call(name, arguments):
                nonlocal request_id
                request_id += 1
                if name in validators:
                    validators[name].validate(arguments)
                result = mcp_request(proc, {
                    "jsonrpc": "2.0", "id": request_id, "method": "tools/call",
                    "params": {"name": name, "arguments": arguments},
                })["result"]
                assert not result.get("isError"), result.get("content")
                return result["structuredContent"]

            transition = load_mcp_module("runtime_parity").session_transition(
                "older", {"status": "ok", "server_version": version},
            )
            domains, page = [call(item["tool"], item["arguments"]) for item in transition["discovery_calls"]]
            assert domains["server_version"] == version
            assert 0 < len(page["tools"]) <= 16 and "inputSchema" not in page["tools"][0]
            names = ["chem_compute_research_orchestrate", "chem_compute_research_continue"]
            query = {"server": "compute", "tools": names, "detail": "full", "text_mode": "summary"}
            full = call("chem_compute_list_tools", {**query, "if_schema_version": "0" * 64})
            assert not full.get("not_modified")
            for item in full["tools"]:
                schema = item["inputSchema"]
                validators[item["name"]] = validator_for(schema)(schema)
            assert set(validators) == set(names)
            reuse = call("chem_compute_list_tools", {**query, "if_schema_version": full["schema_version"]})
            assert reuse["not_modified"] and not reuse["tools"]
            yield call
        finally:
            proc.terminate()


def _snapshot(root):
    return {p.relative_to(root): (p.stat().st_mtime_ns, sha256(p.read_bytes()).hexdigest())
            for p in root.rglob("*") if p.is_file()}


def test_stdio_resume_queue_across_sessions_without_repeating_emt(project, screening_arguments):
    with _research_client(project) as call:
        first = call("chem_compute_research_orchestrate", {**screening_arguments, "execute": True})
        assert first["status"] == "waiting"
        assert [task["state"] for task in first["queue_tasks"]] == ["completed", "ready"]
    name = "chem_compute_research_continue"
    with _research_client(project) as call:
        query = _resume(project, first, execute=False)
        original = _snapshot(project)
        for args in (query, {k: v for k, v in query.items() if k != "execute"}):
            observed = call(name, args)
            assert observed["status"] == "waiting" and not observed["side_effects_executed"]
            assert observed["queue_tasks"] == first["queue_tasks"]
            assert _snapshot(project) == original
        forward = {**query, "execute": True}
        final = call(name, forward)
        assert final["status"] == "completed" and not final["blockers"]
        stage = final["stage_receipts"][-1]
        assert stage["source_mode"] == "real.local" and stage["backend"] == "ase.emt"
        assert not stage["scientific_qualification_passed"]
        replayed = call(name, forward)
        assert replayed["queue_tasks"] == final["queue_tasks"]
        assert not replayed["side_effects_executed"]


def test_stdio_refresh_explicit_output_and_do_not_dispatch_preview(project):
    name = "chem_compute_research_orchestrate"

    def example(case):
        return {**skill_example("chem-real-compute-orchestration", name, case=case,
                                reference="workflows.md"), "project_root": str(project)}

    with _research_client(project) as call:
        chain = example("continue_vasp_chain")
        chain["research_question"] += " 只做预览"
        chain["available_resources"]["start_on_create"] = True
        preview = call(name, {**chain, "execute": True})
        assert preview["execution_skipped_reason"] == "preview_only" and not preview["resume_token"]
        operation = preview["plan"]["steps"][0]["arguments"]
        assert operation["execute"] is operation["start_on_create"] is False
        assert not (project / ".chem-compute/workbench/projection.json").exists()

        request = example("existing_orca_energy")
        log = project / "water.out"
        log.write_text("FINAL SINGLE POINT ENERGY -1.117\n****ORCA TERMINATED NORMALLY****\n")
        auto = call(name, request)
        step, = auto["plan"]["steps"]
        assert step["tool_name"] == "chem_compute_project_analyze"
        explicit = {**request, "steps": [step]}
        read = call(name, explicit)
        again = call(name, explicit)
        assert again["status"] == "completed" and not again["side_effects_executed"]
        assert again["plan_id"] == read["plan_id"]
        log.write_text("FINAL SINGLE POINT ENERGY -1.247\n****ORCA TERMINATED NORMALLY****\n")
        refreshed = call(name, explicit)
        assert refreshed["plan"]["parent_plan_id"] == read["plan_id"]
        parsed = refreshed["completed_steps"][0]["result"]
        assert parsed["output_identity"][log.name]["sha256"] == sha256(log.read_bytes()).hexdigest()
        assert parsed["analysis_result"]["energy_hartree"] == pytest.approx(-1.247)
