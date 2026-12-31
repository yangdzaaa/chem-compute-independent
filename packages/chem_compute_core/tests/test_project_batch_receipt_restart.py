"""The durable guard and independent batch must agree about lost acknowledgements."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from test_project_usability import tool

pytest_plugins = ["test_project_execution_flow"]


@pytest.mark.parametrize("receipt", [
    dict(scheduler_submit_attempted=True, scheduler_submit_outcome_known=False),
    dict(blockers=["scheduler_receipt_unconfirmed"]),
    dict(scheduler_submit_attempted=True, scheduler_submission_confirmed=False),
    dict(scheduler_request_sent=True, scheduler_submission_confirmed=False),
    dict(details={"submission": {"scheduler_submit_outcome_known": False}}),
])
def test_batch_resume_after_interrupted_acknowledgement(project, receipt):
    from project_host import project_task_call
    from project_tasks import latest_task, submission_reserved

    _, args, _ = project
    tasks = [dict(task_id=key, remote_workdir=f"{args['remote_root']}/calculations/Cu{i}_static_01")
             for i, key in enumerate(("ok", "lost", "timeout", "capacity"))]
    request = dict(args, execute=True, tasks=tasks)
    calls = Counter()
    entered, release = Event(), Event()

    def submit(values):
        key = values["task_id"]
        calls[key] += 1
        if key == "lost":
            entered.set()
            assert release.wait(10)
            return dict(status="blocked", **receipt)
        if key == "timeout":
            raise TimeoutError("connection interrupted")
        if key == "capacity" and calls[key] == 1:
            return dict(status="blocked", submission_attempted=False, submission_performed=False,
                        next_action="retry_when_project_capacity_available", retry_permitted=True)
        return dict(status="submitted", job_id="777" if key == "ok" else "778")

    def reopen():
        return tool("batch", None, facade=dict(
            prepare=lambda _: dict(status="prepared"), submit=project_task_call(submit, action_name="submit"),
        ))

    with ThreadPoolExecutor(max_workers=1) as executor:
        first = executor.submit(reopen(), request)
        try:
            assert entered.wait(10)
            concurrent = reopen()(dict(request, offset=1, limit=1))
            assert concurrent["progress"]["reconcile_task_ids"] == ["lost"]
        finally:
            release.set()
        result = first.result(timeout=10)
    assert result["progress"]["reconcile_task_ids"] == ["lost", "timeout"]
    lost = result["tasks"][1]["submission"]
    assert lost["submission_uncertain"] and lost["scheduler_request_sent"] is receipt.get("scheduler_request_sent")
    assert not lost["retry_permitted"] and lost["task_card"]["next_action"] == "reconcile"
    key = {**args, **tasks[1]}
    assert latest_task(key)["submission_uncertain"] and submission_reserved(key)
    assert not submission_reserved({**args, **tasks[3]})
    repeated = reopen()(request)
    assert repeated["progress"]["reused_task_ids"] == ["ok"]
    assert repeated["progress"]["incomplete_task_ids"] == ["lost", "timeout"]
    assert calls == {"ok": 1, "lost": 1, "timeout": 1, "capacity": 2}
    path = key["remote_workdir"]
    seen = f"WORKDIR={path}\nACCOUNT_USER=fixture\n779|{path}|2026-12-16T10:05:01\n"
    reconcile = tool("reconcile", lambda **_: {"status": "completed", "stdout": seen})
    check = dict(project_root=args["project_root"], task_id="lost", execute=True)
    assert reconcile(check)["retry_permitted"] is False
    assert latest_task(key)["submission_uncertain"]
    seen += "LOCK_JOB=779\n"
    assert reconcile(check)["persistence_status"] == "saved"
    assert latest_task(key)["job_ids"] == ["779"]
    assert not latest_task(key)["submission_uncertain"]
    resumed = reopen()(dict(request, offset=1, limit=1))
    assert resumed["progress"]["reused_task_ids"] == ["lost"]
    assert calls["lost"] == 1
    seen = (f"WORKDIR={path}\nACCOUNT_USER=fixture\nLOCK_JOB=779\n"
            f"ACCOUNT|779|COMPLETED|0:0|fixture|{path}|2026-12-16T10:05:01\n")
    assert reconcile(check)["persistence_status"] == "saved"
    listed = tool("tasks", None)(dict(project_root=args["project_root"], task_id="lost", view="results"))
    assert listed["task"]["next_action"] == "collect"
    assert listed["task"]["job_ids"] == ["779"]
