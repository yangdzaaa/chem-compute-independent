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


def test_job_lookup_after_restart_keeps_prior_files_historical(project, monkeypatch):
    from _mcp_router_helpers import load_mcp_module

    server, args, _ = project
    job = "123"
    path = args["remote_workdir"]
    first = "2026-01-02T10:00:00"
    current = "2026-01-02T11:00:00"
    save_task_event(args, action="submit", result=dict(
        status="submitted", job_id=job, scheduler_identity=dict(
            owner="fixture", job_id=job, submit_time=first, cluster="site",
            sluid="one", original_sluid="one", restarts="0",
        ),
    ))
    save_task_event(args, action="status", result=dict(
        status="completed", scheduler_terminal_confirmed=True, job_ids=[job],
    ))
    digest = {"OUTCAR": {"sha256": "a" * 64, "bytes": 181}}
    save_task_event(args, action="collect", result=dict(
        status="collected", job_id=job, output_origin="collected", output_identity=digest,
    ))

    def scheduler(**request):
        assert request["tool_id"] == "squeue"
        return dict(status="completed", stdout=(
            f"WORKDIR={path}\nACCOUNT_USER=fixture\n{job}|{path}|{current}|{job}|N/A\n"
            "ACCOUNT_FIELDS=JobID,State,ExitCode,User,WorkDir,Submit,Cluster,SLUID,OriginalSLUID,Restarts\n"
            f"ACCOUNT|{job}|COMPLETED|0:0|fixture|{path}|{first}|site|one|one|0\n"
            f"ACCOUNT|{job}|RUNNING|0:0|fixture|{path}|{current}|site|two|one|1\n"
        ))

    monkeypatch.setattr(load_mcp_module("mcp_router_catalog"), "run_remote_process", scheduler)
    tools = server.build_tools("compute")

    def invoke(action, **values):
        reply = server.invoke_mcp_tool("compute", f"chem_compute_project_{action}", tools,
                                       dict(project_root=args["project_root"], **values), execution_mode="assist")
        assert reply["call_status"] == "ok", reply.get("error")
        return reply["payload"]

    def lookup():
        row, = invoke("tasks", view="results", job_ids=[job],
                      fields=["task_record_ref", "next_action", "next_call", "failure_codes"])["tasks"]
        return row

    prior = lookup()
    assert prior["next_action"] == "analyze"
    for issue in ("scheduler_restart_identity_mismatch", "remote_unreachable"):
        save_task_event(args, action="status", result=dict(status="unknown", job_ids=[job], blockers=[issue]))
        card = lookup()
        assert card["next_action"] == "reconcile", card
        assert "scheduler_restart_identity_mismatch" in card["failure_codes"]
        assert card["next_call"]["tool"] == "chem_compute_project_reconcile"
    result = invoke("reconcile", task_id=card["task_id"], execute=True)
    assert result["verified_requeue_submit_times"] == {job: current}, result
    assert lookup()["next_action"] == "monitor"
    record, = invoke("tasks", view="full", job_ids=[job], fields=["scheduler_identity", "output_identity"])["tasks"]
    assert record["scheduler_identity"]["sluid"] == "two" and not record["output_identity"]
    old = invoke("tasks", view="full", record_ref=prior["task_record_ref"],
                 fields=["scheduler_identity", "output_identity"])["task"]
    assert old["scheduler_identity"]["sluid"] == "one" and old["output_identity"] == digest

    def compare():
        row, = invoke("tasks", view="results", job_ids=[job],
                      seen_result_refs=[prior["task_record_ref"]], fields=["next_action"])["tasks"]
        return row["result_comparison"]["output"]

    assert compare() == "unavailable"
    # Same directory, same bytes and same job number, but a distinct attempt.
    save_task_event(args, action="status", result=dict(
        status="completed", scheduler_terminal_confirmed=True, job_ids=[job],
    ))
    save_task_event(args, action="collect", result=dict(
        status="collected", job_id=job, output_origin="collected", output_identity=digest,
    ))
    assert compare() == "not_in_baseline"
