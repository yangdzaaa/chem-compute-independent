"""A historical scheduler snapshot is evidence, not a current allocation match."""

import pytest
from chem_compute_ops.project_task_store import save_task_event

from .test_project_application import application as application
from .test_project_application import prepare_gaussian


@pytest.mark.parametrize(
    ("state", "change", "available"),
    [
        ("RUNNING", "directory", "cancel"),
        ("TIMEOUT", "submitted", "recover"),
        ("COMPLETED", "directory", "collect"),
    ],
)
def test_retained_observation_cannot_authorize_a_different_allocation(
    application, state, change, available
):
    app, runtime, *_ = application
    assert prepare_gaussian(app)["status"] == "prepared"
    key = {"task_id": "water"}
    args, _ = app.hydrate(key)
    path, stamp = args["remote_workdir"], "2026-11-27T12:00:00"
    directory, submitted = path, stamp
    save_task_event(
        args,
        action="submit",
        result={
            "status": "submitted",
            "job_id": "123",
            "scheduler_identity": {
                "job_id": "123",
                "owner": "fixture",
                "target": "fixture",
                "workdir": path,
                "submit_time": stamp,
            },
        },
    )

    def observe(**values):
        tool = values["tool_id"]
        assert tool in {"slurm-scontrol:123", "slurm-sacct:123"}
        output = (
            f"JobId=123 JobState={state} UserId=fixture(1000) WorkDir={directory} SubmitTime={submitted}"
            if "scontrol" in tool
            else f"JobID|State|WorkDir|User|Submit|\n123|{state}|{directory}|fixture|{submitted}|\n"
        )
        return {"status": "completed", "exit_code": 0, "stdout": output, "stderr": ""}

    runtime.executor = observe
    assert app.call("status", key)["scheduler_identity_verified"]
    first = app.call("tasks")["tasks"][0]
    assert available in first["available_actions"]
    previous = app.task("water")["last_observation"]
    if change == "directory":
        directory += "-other"
    else:
        submitted = "2026-11-27T13:00:00"
    issue = "scheduler_job_identity_mismatch"
    assert app.call("status", key)["blockers"] == [issue]
    runtime.executor = lambda **kwargs: pytest.fail("task review queried scheduler")
    assert app.task("water")["last_observation"] == previous
    for row in (app.call("tasks")["tasks"][0], app.call("tasks", {**key, "view": "full"})["task"]):
        scheduler = row["scheduler"]
        assert scheduler["stale"] and scheduler["state"] == state
        assert scheduler["identity_verified"] is False and scheduler["query_status"] == "unverified"
        assert "reconcile" in row["available_actions"]
        assert not {"cancel", "collect", "analyze", "recover"}.intersection(
            row["available_actions"]
        )
        assert row["task_card"]["next_action"] == "reconcile"
    assert app.call("tasks", {**key, "view": "results"})["task"]["next_action"] == "reconcile"
    card = app.call(
        "tasks", {**key, "view": "summary", "fields": ["next_call", "next_action", "failure_codes"]}
    )["task"]
    assert issue in card["failure_codes"]
    assert card["next_action"] == "reconcile"
    assert card["next_call"] == {
        "tool": "chem_compute_project_reconcile",
        "arguments": {"project_root": str(app.project_root), **key},
    }
    plan = app.call("reconcile", card["next_call"]["arguments"])
    assert plan["status"] == "planned" and plan["retry_permitted"] is False
    assert path in plan["remote_command"]

    def outage(**kwargs):
        return {"status": "failed", "exit_code": 255, "stdout": ""}

    runtime.executor = outage
    for _ in range(2):
        assert app.call("status", key)["blockers"] == ["scheduler_command_failed"]
        interrupted = app.call("tasks")["tasks"][0]
        assert interrupted["scheduler"]["last_attempt"]["blockers"] == ["scheduler_command_failed"]
        assert interrupted["scheduler"]["identity_verified"] is False
        assert interrupted["task_card"]["next_action"] == "reconcile"
        assert available not in interrupted["available_actions"]
        assert app.task("water")["last_observation"] == previous

    directory, submitted = path, stamp
    runtime.executor = observe
    assert app.call("status", key)["scheduler_identity_verified"]
    current = app.call("tasks")["tasks"][0]
    assert available in current["available_actions"]
    assert current["task_card"]["next_action"] == first["task_card"]["next_action"]
    runtime.executor = outage
    assert app.call("status", key)["status"] == "unknown"
    disconnected = app.call("tasks")["tasks"][0]
    assert disconnected["scheduler"]["query_status"] == "failed"
    assert issue not in disconnected["task_card"].get("failure_codes", [])
