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


def test_pending_estimates_are_not_observed_allocations(application):
    app, runtime, *_ = application
    prepare_gaussian(app)
    key = {"task_id": "water"}
    args, _ = app.hydrate(key)
    stamp = "2026-01-01T12:00:00"
    path = args["remote_workdir"]
    save_task_event(args, action="submit", result={
        "status": "submitted", "job_id": "77",
        "scheduler_identity": {"owner": "fixture", "workdir": path, "submit_time": stamp},
    })
    requested = "cpu=20,mem=10G,gres/gpu=1"
    allocated = "cpu=24,mem=12G,gres/gpu=1"

    def executor(**values):
        if values["tool_id"] == "slurm-sacct:77":
            return dict(status="completed", exit_code=0, stdout="")
        assert values["tool_id"] == "slurm-scontrol:77"
        output = (
            f"JobId=77 JobState={state} UserId=fixture(100) WorkDir={path} SubmitTime={stamp} "
            f"StartTime={start} EndTime={end} RunTime={elapsed} Reason={reason} "
            f"NumTasks=10 NumNodes=1 ReqTRES={requested} {details}"
        )
        return dict(status="completed", exit_code=0, stdout=output)

    runtime.executor = executor
    start, end = "2026-01-01T12:55:00", "2026-01-01T14:55:00"
    state, reason, elapsed, details = "PENDING", "Resources", "00:00:00", "NumCPUs=20 NodeList=(null)"
    pending = app.call("status", key)
    assert pending["status"] == "pending"
    assert "mem" not in pending["scheduler"]["jobs"]["lookup_by_job"]["77"]
    row = app.call("tasks")["tasks"][0]
    queue = row["scheduler"]
    assert queue["reason"] == "Resources"
    assert queue["requested"]["cpus"] == "20" and queue["requested"]["tres"] == requested
    assert queue["allocated"]["cpus"] == queue["allocated"]["tasks"] == "Not provided"
    assert queue["start_time"] == queue["end_time"] == "Not provided"
    assert row["scheduler_resources"]["77"]["time"]["estimated_start_utc"] == start + "Z"

    start, end = "2026-01-01T13:00:00", "2026-01-01T15:00:00"
    details = f"NumCPUs=24 NodeList=n1 AllocTRES={allocated}"
    state, reason, elapsed = "RUNNING", "None", "00:01:05"
    assert app.call("status", key)["status"] == "running"
    active = app.call("tasks")["tasks"][0]["scheduler"]
    assert active["allocated"]["cpus"] == "24" and active["allocated"]["tres"] == allocated
    assert active["start_time"] == start + "Z" and active["end_time"] == "Not provided"
    assert active["elapsed"] == elapsed

    state, reason, elapsed, end = "CANCELLED", "UserRequest", "00:03:00", "2026-01-01T13:03:00"
    assert app.call("status", key)["status"] == "cancelled"
    final = app.call("tasks")["tasks"][0]["scheduler"]
    assert final["elapsed"] == elapsed and final["end_time"] == end + "Z"
    assert final["reason"] == reason and final["allocated"]["tres"] == allocated


def test_controller_restart_spelling_and_missing_counter(application):
    app, runtime, *_ = application
    prepare_gaussian(app)
    key = {"task_id": "water"}
    args, _ = app.hydrate(key)
    stamp = "2026-01-01T12:00:00"
    path = args["remote_workdir"]
    save_task_event(args, action="submit", result={
        "status": "submitted", "job_id": "77",
        "scheduler_identity": {"owner": "fixture", "workdir": path, "submit_time": stamp, "restarts": "0"},
    })

    def executor(**values):
        assert values["tool_id"] == "slurm-scontrol:77"
        return dict(status="completed", exit_code=0, stdout=(
            f"JobId=77 JobState=RUNNING UserId=fixture(100) WorkDir={path} SubmitTime={stamp} {counter}"
        ))

    runtime.executor = executor
    for counter in ("Restarts=4294967294", "RestartCnt=4294967295", "RestartCnt=00"):
        assert app.call("status", key)["status"] == "running", counter
    counter = "RestartCnt=1"
    assert app.call("status", key)["next_action"] == "reconcile"
    assert "cancel" not in app.call("tasks")["tasks"][0]["available_actions"]


def test_selected_array_timeout_and_corrected_cause(application):
    app, runtime, *_ = application
    prepare_gaussian(app)
    key = {"task_id": "water"}
    args, _ = app.hydrate(key)
    job, path, stamp = "123_7", args["remote_workdir"], "2026-01-01T12:00:00"
    save_task_event(args, action="submit", result={
        "status": "submitted", "job_id": job,
        "scheduler_identity": {"job_id": job, "owner": "fixture", "submit_time": stamp, "workdir": path},
    })

    def observe(**values):
        output = (
            "JobId=293 ArrayJobId=123 ArrayTaskId=8 JobState=FAILED\n"
            f"JobId=292 ArrayJobId=123 ArrayTaskId=7 UserId=fixture(100) WorkDir={path} "
            f"JobState={state} SubmitTime={stamp} Restarts=0"
        )
        return dict(status="completed", exit_code=0, stderr="", stdout=output if "scontrol" in values["tool_id"] else "")

    runtime.executor = observe
    query = dict(view="results", review_filter={"findings": ["scheduler_timeout"]})
    refs = []
    for state in ("TIMEOUT", "TIMEOUT", "DEADLINE", "FAILED"):
        observed = app.call("status", key)
        assert observed["status"] == "failed" and observed["scheduler_terminal_confirmed"]
        assert observed["scheduler_states"] == [state]
        page = app.call("tasks", query)
        refs.append(task_record_ref(app.task("water")))
        if state == "FAILED":
            assert page["selection"]["matched"] == 0
        else:
            (card,) = page["tasks"]
            assert card["scheduler_failure_stage"] == card["stage"] == "timeout"
            assert card["review"]["scheduler_terminal_states"] == {job: state}
    assert refs[0] == refs[1] and refs[1] != refs[2] != refs[3]
    for ref, expected in zip(refs[1:3], ["TIMEOUT", "DEADLINE"], strict=True):
        old = app.call("tasks", dict(view="results", record_ref=ref))["task"]
        assert old["historical"] and old["review"]["scheduler_terminal_states"] == {job: expected}


@pytest.mark.parametrize("states", [["TIMEOUT", "FAILED"], ["TIMEOUT"], ["TIMEOUT+", "TIMEOUT"]])
def test_mixed_or_unconfirmed_children_not_promoted_to_all_timeout(application, states):
    app, *_ = application
    prepare_gaussian(app)
    args, _ = app.hydrate({"task_id": "water"})
    jobs = ["123_7", "123_8"]
    save_task_event(args, action="status", result={
        "status": "failed", "job_ids": jobs, "scheduler_identity_verified": True,
        "scheduler_terminal_confirmed": True, "scheduler_states": states,
    })
    row = app.call("tasks", {"task_id": "water", "view": "results"})["task"]
    assert row["stage"] == "failed" and "scheduler_timeout" not in row["review"]["findings"]
    if states == ["TIMEOUT", "FAILED"]:
        assert row["review"]["scheduler_terminal_states"] == {"123_7": "TIMEOUT", "123_8": "FAILED"}
    else:
        assert "scheduler_terminal_states" not in row["review"]
