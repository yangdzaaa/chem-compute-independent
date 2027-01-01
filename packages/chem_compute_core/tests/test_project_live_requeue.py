"""Offline Slurm CLI: squeue SLUID is sacct OriginalSLUID, not its segment ID."""

import os
import shlex
import subprocess

import pytest
from chem_compute_ops.project_task_store import latest_task, save_task_event, task_review
from test_project_usability import tool

pytest_plugins = ["test_project_execution_flow"]


@pytest.mark.skipif(os.name != "posix", reason="Runs the generated Slurm shell with local stand-ins")
def test_live_requeue_after_timeout_and_resize(project, tmp_path):
    _, args, _ = project
    site = tmp_path / "site"
    work = site / "run"
    work.mkdir(parents=True)
    args.update(remote_root=str(site), remote_workdir=str(work))
    owner = subprocess.check_output(["id", "-un"], text=True).strip()
    job = "234_7"
    prior, current = "2026-01-02T10:00:00", "2026-01-02T11:00:00"
    save_task_event(args, action="submit", result=dict(
        status="submitted", job_id=job, scheduler_identity=dict(
            target=args["target"], workdir=str(work), owner=owner, job_id=job, submit_time=prior,
            cluster="site", sluid="one", original_sluid="one", restarts="0",
        ),
    ))
    old_result = dict(status="failed", scheduler_terminal_confirmed=True, job_ids=[job],
                      logs=[dict(name="OSZICAR", text="previous attempt")])
    save_task_event(args, action="status", result=old_result)
    old = latest_task(args)
    retired = f"{job}|TIMEOUT|0:9|{owner}|{work}|{prior}|site|0|one|one"
    live = f"{job}|RUNNING|0:0|{owner}|{work}|{current}|site|1|two-b|two"
    before_resize = f"{job}|RESIZING|0:0|{owner}|{work}|{current}|site|1|two|two"
    env = dict(os.environ, PATH=str(site) + os.pathsep + os.environ["PATH"],
               LINES=f"{live}\n{before_resize}\n{retired}", LIVE="two",
               QUEUE=f"{job}|{work}|{current}|234|7", CANCEL=f"{job}|{owner}|{work}|{current}")
    for program, script in {
        "squeue": '''case "$*" in
            *--Format=SLUID:*) echo "$LIVE";;
            *"%u"*) echo "$CANCEL";;
            *) echo "$QUEUE";;
        esac''',
        "sacct": '''if test "$1" = "--helpformat"; then echo "Cluster Restarts SLUID OriginalSLUID";
                   else echo "$LINES"; fi''',
        "scontrol": 'echo "ClusterName = site"',
        "scancel": 'echo "offline cancellation stub"',
    }.items():
        path = site / program
        path.write_text("#!/bin/sh\n" + script + "\n")
        path.chmod(0o700)

    def loopback(**request):
        assert request["tool_id"] == "squeue"
        plan = shlex.split(request["remote_command"])[-1]
        result = subprocess.run(["bash", "-c", plan], text=True, capture_output=True, env=env, check=True, timeout=10)
        return dict(status="completed", stdout=result.stdout)

    reconcile = tool("reconcile", loopback)
    for runs, live_id in ((live, "two"), (live + "\n" + retired, "other"),
                          (live + "\n" + retired, ""), (live.replace("|1|", "|0|") + "\n" + retired, "two")):
        env.update(LINES=runs, LIVE=live_id)
        reply = reconcile({**args, "execute": True})
        assert not reply["verified_requeue_submit_times"] and reply["next_action"] == "reconcile"
        assert latest_task(args)["scheduler_identity"] == old["scheduler_identity"]

    env.update(LINES=f"{live}\n{before_resize}\n{retired}", LIVE="two")
    verified = reconcile({**args, "execute": True})
    assert verified["verified_requeue_submit_times"] == {job: current}
    assert not verified["scheduler_terminal_confirmed"]
    record = latest_task(args)
    assert record["scheduler_identity"]["original_sluid"] == "two"
    assert record["scheduler_identity"]["sluid"] == "two-b"
    assert not record["last_observation"].get("logs")
    with pytest.raises(ValueError, match="task_context_changed"):
        save_task_event(args, action="status", result=old_result, expected_record=old)
    assert not reconcile({**args, "execute": True})["verified_requeue_submit_times"]
    assert not latest_task(args)["scheduler_terminal_confirmed"]
    command = tool("cancel", loopback)({**args, "job_id": job})["remote_command"]
    for run, allowed in (("one", False), ("two-b", False), ("two", True)):
        result = subprocess.run(["bash", "-c", command], text=True, capture_output=True,
                                env=dict(env, LIVE=run), timeout=10)
        assert ("offline cancellation stub" in result.stdout) == allowed
    # Another resize within the same live run changes only the accounting
    # segment. Its final row can precede either retired record.
    last = live.replace("two-b", "two-c").replace("RUNNING", "COMPLETED")
    split = live.replace("RUNNING", "RESIZING")
    save_task_event(args, action="supplement", result=dict(
        status="running", note="reviewed live run", labels={"run": "two"},
    ))
    assert task_review(latest_task(args))["labels"] == {"run": "two"}
    env.update(QUEUE="", LINES=f"{last}\n{split}\n{before_resize}\n{retired}")
    original = env["LINES"]
    env["LINES"] += "\n" + last.replace("two-c", "two-d")
    ambiguous = reconcile({**args, "execute": True})
    assert ambiguous["status"] == "blocked" and not ambiguous.get("scheduler_terminal_confirmed")
    assert latest_task(args)["scheduler_identity"]["sluid"] == "two-b"
    env["LINES"] = original
    final = reconcile({**args, "execute": True})
    assert not final["verified_requeue_submit_times"]
    assert final["scheduler_terminal_confirmed"]
    assert final["accounting"][job]["sluid"] == "two-c"
    assert latest_task(args)["scheduler_identity"]["sluid"] == "two-c"
    assert task_review(latest_task(args))["labels"] == {"run": "two"}
