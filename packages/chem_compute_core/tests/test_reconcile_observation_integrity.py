"""Exercise reconciliation with damaged receipts and valid same-directory jobs."""

import os
import subprocess

import pytest
from chem_compute_ops.project_task_store import latest_task, save_task_event
from chem_compute_ops.task_record_storage import SUBMIT_LOCK
from test_project_usability import tool

pytest_plugins = ["test_project_execution_flow"]
STAMP = "2026-12-01T08:00:00"


@pytest.mark.parametrize("receipt", [
    None, {"status": "completed", "exit_code": 255},
    {"status": "completed", "exit_code": 0, "timed_out": True},
    {"status": "completed", "stdout_truncated": True, "stdout": "SKIPPED_NOT_PENDING"},
])
def test_cancel_uncertain_receipt_keeps_action_reservation(project, receipt):
    from servers.authorization import authorization_create_project_lease
    from test_project_task_continuation import seed

    _, arguments, _ = project
    args = seed(arguments)
    lease = authorization_create_project_lease({
        **args, "engines": ["vasp"], "allowed_operations": ["cancel", "adjust_queue"],
        "resource_budget": "nodes<=1; ntasks<=2", "walltime_budget": "00:02:00", "ttl_seconds": 600,
    })
    calls = []

    def scheduler(**kwargs):
        calls.append(kwargs["tool_id"])
        return receipt

    request = {**args, "execute": True, "project_lease_path": lease["lease_path"]}
    first = tool("cancel", scheduler)(request)
    assert first["status"] == "cancel_unconfirmed" and first["scheduler_accepted"] is None
    assert first["next_action"] == "reconcile" and not first["retry_permitted"]
    blocked = tool("adjust_queue", scheduler)({**request, "partition": "free"})
    assert blocked["scheduler_request_sent"] is False and calls == ["scancel"]


def uncertain(args):
    save_task_event(args, action="submit", result={
        "status": "uncertain", "submission_uncertain": True,
        "scheduler_identity": {"owner": "fixture", "job_id": None,
                               "target": args["target"], "workdir": args["remote_workdir"],
                               "submission_received_at_utc": STAMP + "+00:00"},
    })


@pytest.mark.parametrize("damage", ["wrong_owner", "absent_owner", "nonzero", "timeout", "missing", "truncated"])
def test_failed_probe_keeps_uncertainty_and_persisted_intent(project, damage):
    _, args, _ = project
    uncertain(args)
    path = args["remote_workdir"]
    owner = "other" if damage == "wrong_owner" else "fixture"
    response = {
        "status": "completed", "exit_code": 1 if damage == "nonzero" else 0,
        "timed_out": damage == "timeout", "stdout_truncated": damage == "truncated",
        "stdout": f"WORKDIR={path}\nACCOUNT_USER={owner}\nLOCK_JOB=123\n123|{path}|{STAMP}\n",
    }
    if damage == "absent_owner":
        response["stdout"] = response["stdout"].replace(f"ACCOUNT_USER={owner}\n", "")
    result = tool("reconcile", lambda **_: None if damage == "missing" else response)({**args, "execute": True})
    assert result["status"] == "blocked" and result["submission_uncertain"]
    assert not result["retry_permitted"] and result["next_action"] == "reconcile"
    assert not latest_task(args)["job_ids"]


@pytest.mark.parametrize("state", ["PREEMPTED", "REVOKED", "COMPLETED+", "COMPLETED extra", "SPECIAL_EXIT"])
def test_transition_or_clipped_state_does_not_release_a_reservation(project, state):
    _, args, _ = project
    save_task_event(args, action="submit", result={"status": "submitted", "job_id": "123"})
    path = args["remote_workdir"]
    output = (f"WORKDIR={path}\nACCOUNT_USER=fixture\nLOCK_JOB=123\n"
              f"ACCOUNT|123|{state}|0:0|fixture|{path}|{STAMP}\n")
    result = tool("reconcile", lambda **_: {"status": "completed", "stdout": output})({**args, "execute": True})
    assert result["accounting"]["123"]["state"] == state
    assert not result["scheduler_terminal_confirmed"]
    assert not latest_task(args)["scheduler_terminal_confirmed"]


def test_lock_recovers_unknown_number_with_bound_owner_and_submit_time(project):
    _, args, _ = project
    uncertain(args)
    path = args["remote_workdir"]
    output = f"WORKDIR={path}\nACCOUNT_USER=fixture\nLOCK_JOB=123\n123|{path}|{STAMP}\n"
    result = tool("reconcile", lambda **_: {"status": "completed", "stdout": output})({**args, "execute": True})
    assert result["persistence_status"] == "saved"
    identity = latest_task(args)["scheduler_identity"]
    assert identity["job_id"] == "123" and identity["submit_time"] == STAMP
    assert identity["owner"] == "fixture" and identity["submit_time_clock"] == "UTC"


@pytest.mark.skipif(os.name == "nt", reason="Bash Slurm lock reader")
@pytest.mark.parametrize("value", [
    "123;cluster;666", "0", "123;" + "x" * 160, "123;cluster\n666", "123;cluster", "123",
])
def test_remote_lock_requires_one_valid_receipt(project, tmp_path, value):
    _, args, _ = project
    path = tmp_path.resolve() / "run"
    lock = path / SUBMIT_LOCK
    lock.mkdir(parents=True)
    (lock / "job-id").write_text(value + "\n")
    args.update(remote_root=str(tmp_path.resolve()), remote_workdir=str(path))
    uncertain(args)
    command = tool("reconcile", lambda **_: pytest.fail("preview must be local"))(args)["remote_command"]
    fixture = "id() { echo fixture; }\nsqueue() { :; }\nsacct() { :; }\n"
    result = subprocess.run(["bash", "-c", fixture + command],
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stderr
    assert ("LOCK_JOB=123\n" in result.stdout) == (value in {"123", "123;cluster"})
    assert "LOCK_JOB=0" not in result.stdout
