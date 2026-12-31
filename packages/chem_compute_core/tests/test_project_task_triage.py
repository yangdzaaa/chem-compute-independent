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
