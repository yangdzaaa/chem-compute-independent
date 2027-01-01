"""A submitted cancellation and a confirmed allocation outcome are separate facts."""

import pytest
from chem_compute_ops.project_authorization import authorization_create_project_lease
from chem_compute_ops.project_task_store import save_task_event
from chem_compute_ops.task_record_storage import task_record_ref

from .test_project_application import application as application
from .test_project_application import prepare_gaussian


@pytest.mark.parametrize("acknowledged", [True, False])
def test_cancel_disconnect_and_terminal_readback(application, acknowledged):
    app, runtime, *_ = application
    lease = authorization_create_project_lease({
        **app.configuration, "lease_id": "lease.test.native", "ttl_seconds": 3600,
        "resource_budget": "nodes<=1; ntasks<=1; memory<=1GB", "walltime_budget": "00:01:00",
    })
    app.configuration["project_lease_path"] = lease["lease_path"]
    prepare_gaussian(app)
    key = {"task_id": "water"}
    args, _ = app.hydrate(key)
    stamp = "2026-01-01T12:00:00"
    path = args["remote_workdir"]
    job = "123_7"
    binding = dict(job_id=job, owner="fixture", workdir=path, submit_time=stamp)
    save_task_event(args, action="submit", result=dict(status="submitted", job_id=job, scheduler_identity=binding))
    requests = []
    state = "RUNNING"

    def scheduler(**request):
        tool = request["tool_id"]
        if tool == "scancel":
            requests.append(tool)
            if len(requests) == 1:
                return dict(status="failed", exit_code=65, stderr="JOB_OWNER_OR_WORKDIR_MISMATCH")
            return dict(status="completed", exit_code=0) if acknowledged else dict(status="unknown", stderr="lost")
        if tool == "squeue":
            return dict(status="completed", stdout=(
                f"WORKDIR={path}\nACCOUNT_USER=fixture\n{job}|{path}|{stamp}|123|7\n"
            ))
        assert tool in {"slurm-scontrol:123_7", "slurm-sacct:123_7"}
        output = (
            f"JobId=321 ArrayJobId=123 ArrayTaskId=7 JobState={state} WorkDir={path} "
            f"SubmitTime={stamp} UserId=fixture(1000) ExitCode=0:0 RunTime=00:02:00"
        )
        return dict(status="completed", exit_code=0, stdout=output if "scontrol" in tool else "")

    app.executor = runtime.executor = scheduler
    assert app.call("status", key)["status"] == "running"
    rejected = app.call("cancel", {**key, "execute": True})
    assert rejected["scheduler_request_sent"] is False
    assert "cancel" in app.call("tasks")["tasks"][0]["available_actions"]
    batch = dict(tasks=[{**key, "job_id": job}], execute=True)
    result = app.call("cancel", batch)["tasks"][0]
    expected = "cancel_requested" if acknowledged else "cancel_unconfirmed"
    assert result["status"] == expected
    old = task_record_ref(app.task("water"))
    assert app.call("cancel", batch)["tasks"][0]["next_action"] == "reconcile"
    assert len(requests) == 2
    assert app.call("status", key)["status"] == "running"
    listing = app.call("tasks")["tasks"][0]
    assert listing["stage"] == "running" and "cancel" not in listing["available_actions"]
    assert "reconcile" in listing["available_actions"]
    card = app.call("tasks", {**key, "view": "results"})["task"]
    assert card["pending_cancellations"][job]["status"] == expected
    assert card["next_action"] == ("monitor" if acknowledged else "reconcile")
    assert app.call("reconcile", {**key, "execute": True})["matching_active_job_ids"] == [job]
    assert app.call("tasks", key)["task"]["next_action"] == "monitor"
    state = "COMPLETED" if acknowledged else "CANCELLED"
    assert app.call("status", key)["status"] == state.lower()
    current = app.call("tasks", {**key, "view": "results"})["task"]
    assert "pending_cancellations" not in current
    assert current["stage"] == state.lower()
    historical = app.call("tasks", {**key, "record_ref": old, "view": "results"})["task"]
    assert historical["historical"] and historical["next_action"] == "review"
    assert historical["pending_cancellations"][job]["status"] == expected
    assert len(requests) == 2
    if not acknowledged:
        # The same job number and directory can belong to a different run.
        new_stamp = "2026-01-01T15:00:00"
        save_task_event(args, action="reconcile", result=dict(
            status="observed", job_ids=[job], scheduler_terminal_confirmed=False,
            scheduler_identity={**binding, "submit_time": new_stamp, "restarts": "1", "requeue_verified": True},
            verified_requeue_submit_times={job: new_stamp},
        ))
        assert "pending_cancellations" not in app.call("tasks", {**key, "view": "results"})["task"]
