"""Offline task selection and verified retry with the original collection scope."""
import hashlib
from pathlib import Path

import pytest
from chem_compute_ops.project_task_store import latest_task, save_task_event

from chem_compute_ops import project_execution

pytest_plugins = ["test_project_execution_flow"]


def test_mixed_results_select_failed_partial_and_conflicting_then_retry_only_missing(project, monkeypatch):
    server, base, _ = project
    tools = server.build_tools("compute")
    root = base["project_root"]
    keys = ["failure", "absent", "good", "pending", "conflict", "live"]
    findings = ["partial_collection", "scheduler_failed", "reconcile"]

    def select(**kw):
        query = dict(project_root=root, view="results", task_ids=keys, fields=["review", "next_call"],
                     review_filter={"findings": findings})
        response = server.invoke_mcp_tool("compute", "chem_compute_project_tasks", tools,
                                          dict(query, **kw), execution_mode="assist")
        assert response["call_status"] == "ok"
        return response["payload"]

    contexts = {}
    for idx, name in enumerate(keys):
        if name == "absent":
            continue
        args = contexts[name] = dict(base, task_id=name, workdir=str(Path(root) / name),
                                     remote_workdir=base["remote_root"] + "/" + name)
        Path(args["workdir"]).mkdir()
        state = {"failure": "failed", "live": "running"}.get(name, "completed")
        save_task_event(args, action="status", result={
            "status": state, "job_id": str(200 + idx), "scheduler_terminal_confirmed": state != "running",
        })
    for name in ("failure", "good"):
        save_task_event(contexts[name], action="collect", result={
            "status": "collected", "output_origin": "collected",
            "output_identity": {"OUTCAR": {"sha256": "f" * 64, "bytes": 100}},
        })
    good = latest_task(contexts["good"])["event_id"]
    save_task_event(contexts["conflict"], action="reconcile", result={
        "status": "observed", "job_ids": ["204"], "scheduler_terminal_confirmed": False,
        "scheduler_exit_conflicts": {"204": {"reason": "completed_exit_not_zero", "exit_code": "0:9"}},
    })
    args = contexts["pending"]
    payload = {"OUTCAR": b"diagnostic", "CONTCAR": b"geometry"}
    transfers = []

    def transfer(**kw):
        files = [Path(path) for path in kw["expected_outputs"]]
        transfers.append([path.name for path in files])
        for path in files:
            if path.name == "CONTCAR" and len(transfers) == 1:
                continue
            path.write_bytes(payload[path.name])
        return {"status": "completed", "exit_code": 0}

    def manifest(_, names, *unused, **kwargs):
        return {k: (hashlib.sha256(payload[k]).hexdigest(), len(payload[k])) for k in names}

    runtime = project_execution.ProjectExecutionRuntime(executor=lambda **kw: pytest.fail("remote"), transfer=transfer)
    monkeypatch.setattr(runtime, "_manifest", manifest)
    monkeypatch.setattr(runtime, "observe", lambda *_: {"scheduler_terminal_confirmed": True})
    monkeypatch.setattr(project_execution, "local_command_path", lambda _: "offline")

    def collect(names):
        receipt = runtime.collect(dict(args, execute=True), names)
        save_task_event(args, action="collect", result=receipt)
        return receipt

    assert collect(list(payload))["status"] == "partial"
    assert collect(["OUTCAR"])["status"] == "collected"
    # Reopen without known task IDs. A result-event window alone would miss
    # interrupted jobs with no collection or analysis event.
    save_task_event(contexts["live"], action="status", result={
        "job_ids": ["205"], "status": "unknown", "blockers": ["remote_unreachable"],
    })
    question = "我只想把上周那批断掉的作业接着做\uff0c哪些已经有结果\uff0c不需要重算\uff1f"
    catalog = server.chem_compute_list_tools(dict(server="compute", query=question, detail="index"))
    lookup, = [row["name"] for row in catalog["tools"] if "view=results" in row["description"]]
    query = dict(project_root=root, view="results", limit=2, fields=["review", "next_call"])
    cards = {}
    while True:
        response = server.invoke_mcp_tool("compute", lookup, tools, query, execution_mode="assist")
        assert response["call_status"] == "ok"
        batch = response["payload"]
        for row in batch["tasks"]:
            assert row["task_id"] not in cards
            cards[row["task_id"]] = row
        if not batch["has_more"]:
            break
        query["cursor"] = batch["next_cursor"]
    assert cards["good"]["next_action"] == "analyze"
    assert cards["live"]["blockers"] == ["remote_unreachable"]
    assert cards["live"]["next_action"] == "monitor"
    assert cards["pending"]["next_action"] == "collect"
    assert cards["conflict"]["next_action"] == "reconcile"
    assert "scheduler_failed" in cards["failure"]["review"]["findings"]
    assert len(transfers) == 1

    page = select()
    assert page["missing_task_ids"] == ["absent"]
    assert page["selection"]["task_ids"] == ["failure", "pending", "conflict"]
    failed, pending, conflict = page["tasks"]
    assert failed["stage"] == "collected" and failed["scheduler_failure_stage"] == "failed"
    assert conflict["next_action"] == "reconcile"
    assert conflict["next_call"]["tool"] == "chem_compute_project_reconcile"
    assert conflict["next_call"]["arguments"]["task_id"] == "conflict"
    assert "next_call" not in pending
    scope = pending["review"]["collection"]
    assert scope["without_recorded_identity"] == ["CONTCAR"]
    assert scope["expected_names"] == sorted(payload)
    assert select(if_task_version=page["task_version"])["not_modified"]
    save_task_event(contexts["failure"], action="status", result={
        "status": "completed", "job_id": "200", "scheduler_terminal_confirmed": True,
    })
    updated = select(if_task_version=page["task_version"])
    assert updated["selection"]["task_ids"] == ["pending", "conflict"]
    assert collect(scope["expected_names"])["transfer_summary"]["reused_files"] == 1
    assert transfers == [["OUTCAR", "CONTCAR"], ["CONTCAR"]]
    assert select()["selection"]["task_ids"] == ["conflict"]
    assert latest_task(contexts["good"])["event_id"] == good


def test_native_projection_agrees_with_mcp_without_rejoining_latest_job(project, monkeypatch):
    from chem_compute_ops.project_application import ProjectApplication

    server, args, _ = project
    tools = server.build_tools("compute")
    root = args["project_root"]
    app = ProjectApplication(root, executor=lambda **kw: pytest.fail("remote"))
    ref = save_task_event(args, action="status", result={
        "status": "completed", "scheduler_terminal_confirmed": True, "job_id": "123",
    })
    save_task_event(args, action="status", result={
        "status": "running", "scheduler_terminal_confirmed": False, "job_id": "124",
        "scheduler_identity": {"job_id": "124"},
        "logs": [{"name": "fixture", "status": "observed", "text": "later-task" * 1024}],
    })
    current = app.call("tasks", {"view": "summary"})["tasks"][0]
    assert current["job_id"] == "124" and "cancel" in current["available_actions"]

    def compare(**query):
        response = server.invoke_mcp_tool("compute", "chem_compute_project_tasks", tools,
                                          dict(query, project_root=root), execution_mode="assist")
        assert response["call_status"] == "ok"
        native = app.call("tasks", query)
        assert native == response["payload"]
        return native

    monkeypatch.setattr(app, "task", lambda *_: pytest.fail("redundant latest-task lookup"))
    for view in ("summary", "results", "full"):
        old = compare(view=view, record_ref=ref)["task"]
        assert old["job_ids"] == ["123"] and "available_actions" not in old
        if view != "full":
            assert old["stage"] == "completed"
            assert old["next_call"]["tool"] == "chem_compute_project_tasks"
    for view in ("summary", "results"):
        query = dict(view=view, task_ids=[args["task_id"]], fields=["stage"])
        first = compare(**query)
        row = first["tasks"][0]
        assert row["job_ids"] == ["124"] and row["stage"] == "running"
        assert "logs" not in row and "missing_fields" not in row
        assert compare(**query, if_task_version=first["task_version"])["not_modified"]
