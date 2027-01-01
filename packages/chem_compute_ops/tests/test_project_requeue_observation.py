"""A changed restart counter is not permission to use the prior allocation."""

import pytest
from chem_compute_ops.project_task_store import save_task_event
from chem_compute_ops.task_record_storage import task_record_ref

from .test_project_application import application as application
from .test_project_application import prepare_gaussian


@pytest.mark.parametrize("bound_counter", [True, False])
def test_array_requeue_after_timeout(application, bound_counter):
    app, runtime, *_ = application
    prepare_gaussian(app)
    key = {"task_id": "water"}
    args, _ = app.hydrate(key)
    path = args["remote_workdir"]
    stamp = "2026-01-01T12:00:00"
    job = "123_7"
    save_task_event(args, action="submit", result={
        "status": "submitted", "job_id": job,
        "scheduler_identity": {
            "job_id": job, "owner": "fixture", "cluster": "fixture", "workdir": path,
            "submit_time": stamp, "start_time": "2026-01-01T13:00:00",
            **({"sluid": "s-1", "original_sluid": "s-1", "restarts": "0"} if bound_counter else {}),
        },
    })
    calls = []
    directory = path

    def observe(**values):
        tool = values["tool_id"]
        calls.append(tool)
        assert tool in {"slurm-scontrol:123_7", "slurm-sacct:123_7"}
        output = (
            "JobId=293 ArrayJobId=123 ArrayTaskId=8 JobState=FAILED\n"
            f"JobId=292 ArrayJobId=123 ArrayTaskId=7 UserId=fixture(100) WorkDir={directory} "
            f"JobState={state} Restarts={restarts} RunTime={elapsed} SubmitTime={stamp} "
            f"StartTime=2026-01-01T{13 + 3 * restarts}:00:00"
        )
        return dict(status="completed", exit_code=0, stderr="", stdout=output if "scontrol" in tool else "")

    runtime.executor = observe
    state, restarts, elapsed = "TIMEOUT", 0, "02:00:00"
    assert app.call("status", key)["scheduler_terminal_confirmed"]
    old = task_record_ref(app.task("water"))
    state, restarts, elapsed = "PENDING", 1, "00:00:00"
    status = app.call("status", {**key, "include_logs": True})
    assert status["status"] == "unknown" and status["next_action"] == "reconcile"
    assert status["blockers"] == ["scheduler_restart_identity_mismatch"]
    task = app.call("tasks")["tasks"][0]
    assert task["scheduler"]["stale"]
    assert "reconcile" in task["available_actions"]
    assert not {"collect", "recover", "cancel", "analyze"}.intersection(task["available_actions"])
    assert task["task_card"]["next_action"] == "reconcile"
    assert calls == ["slurm-scontrol:123_7", "slurm-sacct:123_7", "slurm-scontrol:123_7"]
    if not bound_counter:
        return

    output = (
        f"WORKDIR={path}\nACCOUNT_USER=fixture\n123_7|{path}|{stamp}|123|7\n"
        "ACCOUNT_FIELDS=JobID,State,ExitCode,User,WorkDir,Submit,ArrayJobID,ArrayTaskID,Cluster,SLUID,OriginalSLUID,Restarts\n"
        f"ACCOUNT|123_7|RUNNING|0:0|fixture|{path}|{stamp}|123|7|fixture|s-2|s-1|1\n"
    )
    app.executor = lambda **_: dict(status="completed", exit_code=0, stdout=output, stderr="")
    assert app.call("reconcile", {**key, "execute": True})["verified_requeue_submit_times"] == {job: stamp}
    state, elapsed = "RUNNING", "00:01:00"
    assert app.call("status", key)["status"] == "running"
    current = app.call("tasks")["tasks"][0]
    assert current["stage"] == "running" and current["scheduler"]["elapsed"] == elapsed
    assert current["scheduler"]["job_id"] == job and not current.get("failure_diagnosis")
    assert "cancel" in current["available_actions"] and "collect" not in current["available_actions"]
    history = app.call("tasks", {**key, "record_ref": old, "view": "full"})["task"]
    assert history["scheduler_resources"][job]["state"] == "TIMEOUT"
    assert history["scheduler_resources"][job]["time"]["elapsed"] == "02:00:00"
    directory = path + "-other"
    assert app.call("status", key)["blockers"] == ["scheduler_job_identity_mismatch"]
