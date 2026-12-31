from __future__ import annotations

import pytest
from _mcp_router_helpers import load_chem_mcp_server
from chem_compute_ops.project_task_store import latest_task, save_task_event
from chem_compute_ops.task_record_storage import task_record_ref
from test_project_usability import tool

pytest_plugins = ["test_project_execution_flow"]


@pytest.mark.parametrize("exit_code", ["1:0", "0:9", "", "unknown"])
def test_confirmed_allocation_requires_consistent_exit_after_history_reopen(project, exit_code):
    _, args, _ = project
    job = "123"
    path = args["remote_workdir"]
    stamp = "2026-12-16T10:05:01"
    key = {k: args[k] for k in ("project_root", "task_id")}
    save_task_event(args, action="submit", result={
        "status": "submitted", "job_id": job, "scheduler_identity": {
            "owner": "fixture", "job_id": job, "cluster": "fixture",
            "sluid": "s-1", "original_sluid": "s-1", "restarts": "0", "submit_time": stamp,
        },
    })

    def reconcile(code, state="COMPLETED"):
        output = (
            f"WORKDIR={path}\nACCOUNT_USER=fixture\n"
            "ACCOUNT_FIELDS=JobID,State,ExitCode,User,WorkDir,Submit,Cluster,SLUID,OriginalSLUID,Restarts\n"
            f"ACCOUNT|{job}|{state}|{code}|fixture|{path}|{stamp}|fixture|s-1|s-1|0\n"
        )
        run = tool("reconcile", lambda **_: {"status": "completed", "stdout": output})
        return run({**args, "execute": True})

    assert not reconcile("1:0", "RUNNING").get("scheduler_exit_conflicts")
    assert reconcile("0:0")["scheduler_terminal_confirmed"]
    old = task_record_ref(latest_task(args))
    result = reconcile(exit_code)
    assert result["accounting"][job]["exit_code"] == exit_code
    assert not result["scheduler_terminal_confirmed"] and not result["retry_permitted"]
    reason = "completed_exit_not_zero" if exit_code in {"1:0", "0:9"} else "completed_exit_unverified"
    server = load_chem_mcp_server()
    tools = server.build_tools("compute")

    def read(**request):
        reply = server.invoke_mcp_tool("compute", "chem_compute_project_tasks", tools, {**key, **request})
        return reply["payload"]["task"]

    def history(reference, recorded_action, current_action):
        snapshot = read(record_ref=reference)
        assert snapshot["historical"] and snapshot["history_is_authorization"] is False
        assert snapshot["job_ids"] == [job] and snapshot["task_id"] == key["task_id"]
        assert snapshot["next_action"] == "review" and snapshot["recorded_next_action"] == recorded_action
        follow = snapshot["next_call"]
        assert follow == {"tool": "chem_compute_project_tasks", "arguments": key}
        current = server.invoke_mcp_tool("compute", follow["tool"], tools, follow["arguments"])
        assert current["payload"]["task"]["next_action"] == current_action
        return snapshot

    changed = task_record_ref(latest_task(args))
    assert history(old, "collect", "reconcile")["stage"] == "completed"
    card = read()
    assert card["next_action"] == "reconcile"
    assert card["next_call"]["tool"] == "chem_compute_project_reconcile"
    assert card["stage"] != "completed" and reason in card["failure_codes"]
    assert card["scheduler_exit_conflicts"][job]["exit_code"] == exit_code
    assert read() == card
    reconcile(exit_code)
    assert task_record_ref(latest_task(args)) == changed

    # A status-only legacy receipt is not an allocation-level correction.
    save_task_event(args, action="status", result={
        "status": "completed", "job_ids": [job], "scheduler_terminal_confirmed": True,
    })
    assert read()["next_action"] == "reconcile"
    assert reconcile("0:0")["scheduler_terminal_confirmed"]
    assert read()["next_action"] == "collect"
    conflict = history(changed, "reconcile", "collect")
    assert conflict["scheduler_exit_conflicts"][job] == {"exit_code": exit_code, "reason": reason}
