"""Offline submission, scheduler observation and replay of allocation identity."""

import hashlib
import json
import os
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from chem_compute_ops.project_authorization import authorization_create_project_lease
from chem_compute_ops.project_task_store import latest_task
from test_project_usability import tool
from test_reconcile_observation_integrity import uncertain

from chem_compute_ops import project_execution as execution

pytest_plugins = ["test_project_execution_flow"]


def _stamp(seconds=0):
    return (datetime.now(UTC) + timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%S")


def _controller(args, stamp):
    return (f"JobId=123 JobState=COMPLETED WorkDir={args['remote_workdir']} "
            f"SubmitTime={stamp} UserId=fixture(1000) ExitCode=0:0")


@pytest.mark.parametrize("fault", [
    "stage_timeout", "stage_nonzero", "stage_truncated", "stderr_truncated", "owner_bool",
    "lost_dispatch", "missing_stage", "missing_exit", "bool_exit", "bad_size", "exception",
    "stage_blocked", "stage_duplicate", "stage_failed", "bad_digest", "repeated_reuse", "success",
])
def test_submission_cannot_advance_past_unconfirmed_stage(project, monkeypatch, fault):
    _, args, _ = project
    lease = authorization_create_project_lease(dict(
        args, engines=["vasp"], allowed_operations=["prepare", "submit"],
        resource_budget="nodes<=1; ntasks<=2", walltime_budget="00:02:00", ttl_seconds=600,
    ))
    args = dict(args, run_id="receipt-123", project_lease_path=lease["lease_path"], execute=True)
    root = Path(args["project_root"])
    content = b"synthetic input"
    (root / "INCAR").write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    record = {"preparation_plan": {"local_bundle_dir": str(root)}, "_prepared_contents": {"INCAR": content},
              "input_identity": {"INCAR": {"sha256": digest, "bytes": len(content)}}}
    calls = []

    def execute(**request):
        step = request["tool_id"]
        calls.append(step)
        ok = dict(status="completed", exit_code=0)
        if step == "project-owner":
            return dict(ok, stdout="fixture", exit_code=False if fault == "owner_bool" else 0)
        if step == "project_workbench_stage":
            if fault == "missing_stage":
                return None
            if fault == "exception":
                raise TimeoutError("interrupted")
            row = f"__CHEM_INPUT__\tINCAR\t{len(content)}\t{digest}\n"
            if fault == "missing_exit":
                return dict(status="completed", stdout=row)
            if fault == "bad_size":
                row = row.replace(str(len(content)), "9" * 5000, 1)
            if fault == "bad_digest":
                row = row.replace(digest, "0" * 64)
            if fault == "stage_duplicate":
                row *= 2
            if fault == "repeated_reuse":
                row += "__CHEM_INPUT_REUSED__ 0\n__CHEM_INPUT_REUSED__ 1\n"
            return dict(ok, stdout=row, stderr_truncated=fault == "stderr_truncated",
                        timed_out=fault == "stage_timeout", stdout_truncated=fault == "stage_truncated",
                        blockers=["scope_invalid"] if fault == "stage_blocked" else [],
                        failure_class="timeout" if fault == "stage_failed" else None,
                        exit_code={"stage_nonzero": 1, "bool_exit": False}.get(fault, 0))
        if step == "sbatch":
            if fault == "lost_dispatch":
                raise ConnectionError("lost dispatch receipt")
            return dict(ok, stdout="123\n")
        if step.startswith("slurm-"):
            raise TimeoutError("poll disconnected")
        raise AssertionError(step)

    runtime = execution.ProjectExecutionRuntime(executor=execute)
    monkeypatch.setattr(runtime, "check_prepared", lambda _: (None, record))
    result = runtime.submit(args, "#!/bin/bash\nset -euo pipefail\ntrue\n", ["output"])
    if fault not in ("lost_dispatch", "success"):
        assert "sbatch" not in calls
        assert result["status"] == "blocked" and not result.get("submit_executed")
        if fault != "owner_bool":
            assert not result["readback_verified"] and not result["input_identity"]
            if fault not in {"bad_size", "bad_digest", "stage_duplicate", "repeated_reuse"}:
                assert result["execution"]["execution_record"]["record"]["event"] == "failed"
        return
    assert calls.count("sbatch") == 1
    if fault == "lost_dispatch":
        assert result["submission_uncertain"] and result["next_action"] == "reconcile"
        assert not result["retry_permitted"]
    else:
        assert result["job_id"] == "123" and result["scheduler_accepted"]
        assert "submit_time" not in result["scheduler_identity"]
    assert not result["scientific_qualification_passed"]
    assert result["execution_record"]["status"] == "ok"
    path = Path(result["execution_record"]["record_path"])
    events = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["event"] for row in events] == ["started", "completed", "started",
                                                "failed" if fault == "lost_dispatch" else "completed"]
    assert events[0]["run_id"] != events[2]["run_id"] == "receipt-123"


@pytest.mark.parametrize("stamp", ["2001-01-01T00:00:00", "2099-01-01T00:00:00", "Unknown", "2026-02-30T10:00:00"])
def test_same_job_number_and_directory_cannot_capture_a_stale_allocation(project, monkeypatch, stamp):
    _, args, _ = project
    args = dict(args, job_ids=["123"], execute=True, include_logs=True)
    calls = []

    def execute(**request):
        calls.append(request["tool_id"])
        return dict(status="completed", exit_code=0,
                    stdout=_controller(args, stamp) if "scontrol" in calls[-1] else "")

    runtime = execution.ProjectExecutionRuntime(executor=execute)
    captured = runtime.capture_scheduler_identity(args, "123", owner="fixture")
    assert not captured.get("submit_time")
    monkeypatch.setattr(execution, "latest_task", lambda _: dict(
        scheduler_identity=captured, submission_uncertain=True,
    ))
    observed = runtime.observe(args, ["output"])
    assert observed["status"] == "unknown" and not observed["scheduler_terminal_confirmed"]
    assert observed["next_action"] == "reconcile" and not observed["retry_permitted"]
    assert "project-log-tail" not in calls
    stamp = _stamp()
    restored = runtime.observe(args, [])
    assert restored["scheduler_terminal_confirmed"] and restored["scheduler_identity"]["submit_time"] == stamp


@pytest.mark.parametrize("offset,allowed", [(-601, False), (-600, True), (600, True), (601, False)])
def test_binding_window_requires_a_known_utc_receipt_and_scheduler_time(offset, allowed):
    receipt = datetime(2026, 1, 2, tzinfo=UTC)
    submitted = (receipt + timedelta(seconds=offset)).strftime("%Y-%m-%dT%H:%M:%S")
    assert execution.matches_submission_window(receipt.isoformat(), submitted) is allowed
    assert not execution.matches_submission_window(None, submitted)
    assert not execution.matches_submission_window(receipt.isoformat(), None)
    assert not execution.matches_submission_window("2026-01-02T00:00:00", submitted)


@pytest.mark.parametrize("source", ["queue", "accounting"])
def test_lost_dispatch_lock_must_not_bind_an_old_job(project, source):
    _, args, _ = project
    uncertain(args)
    path = args["remote_workdir"]
    stamp = "2020-01-01T00:00:00"
    output = f"WORKDIR={path}\nACCOUNT_USER=fixture\nLOCK_JOB=123\n"
    output += (f"123|{path}|{stamp}\n" if source == "queue"
               else f"ACCOUNT|123|COMPLETED|0:0|fixture|{path}|{stamp}\n")
    result = tool("reconcile", lambda **_: dict(status="completed", stdout=output, exit_code=0))(
        dict(args, execute=True)
    )
    assert result["submission_uncertain"] and result["next_action"] == "reconcile"
    assert not result.get("scheduler_terminal_confirmed") and not latest_task(args)["job_ids"]


def test_observed_controller_and_accounting_owners_must_not_mix(project):
    _, args, _ = project
    stamp = _stamp()

    def execute(**request):
        if "scontrol" in request["tool_id"]:
            return dict(status="completed", exit_code=0, stdout=_controller(args, stamp))
        return dict(status="completed", exit_code=0, stdout=(
            "JobID|JobIDRaw|State|User|WorkDir|Submit|AllocCPUS|\n"
            f"123|123|COMPLETED|other|{args['remote_workdir']}|{stamp}|88|\n"
        ))

    result = execution.remote_slurm_monitor_snapshot(dict(args, job_ids=["123"], _executor=execute))
    assert not result["jobs"]["accounting_by_job"]["123"]
    assert result["jobs"]["lookup_by_job"]["123"]["UserId"] == "fixture(1000)"
    assert result["status"] == "partial"


@pytest.mark.skipif(os.name != "posix", reason="local POSIX workdir guard")
def test_manifest_identity_cannot_move_to_another_sibling(tmp_path):
    root = tmp_path.resolve()
    workdir = root / "task"
    other = root / "other"
    workdir.mkdir()
    other.mkdir()
    runtime = execution.ProjectExecutionRuntime()
    guard = runtime._remote_workdir_guard(dict(remote_root=str(root), remote_workdir=str(workdir)))

    def checked():
        return subprocess.run(
            ["bash", "--noprofile", "--norc", "-c", "set -eu\n" + guard + "\npwd -P"],
            cwd=root, check=False, text=True, capture_output=True, timeout=3,
        )

    assert checked().stdout.strip() == str(workdir)
    workdir.rename(root / "original")
    workdir.symlink_to(other, target_is_directory=True)
    blocked = checked()
    assert blocked.returncode != 0 and not blocked.stdout


@pytest.mark.parametrize("fault", ["wrong_scope", "none", "exception", "bad_hash", "nonzero", "ok"])
def test_discovered_lease_stage_closes_receipts_and_rechecks_each_attempt(project, fault):
    from chem_compute_ops.project_remote_inputs import stage_new_remote_files

    _, args, _ = project
    lease = authorization_create_project_lease(dict(
        args, engines=["vasp"], allowed_operations=["prepare"],
        resource_budget="nodes<=1; ntasks<=2", walltime_budget="00:02:00", ttl_seconds=600,
    ))
    args = dict(args, execute=True)
    if fault == "wrong_scope":
        args.update(remote_root="/scratch/project-copy", remote_workdir="/scratch/project-copy/task")
    source = Path(args["project_root"]) / "INCAR"
    source.write_bytes(b"x")
    calls = []

    def execute(**kwargs):
        calls.append(kwargs["tool_id"])
        if fault == "exception":
            raise ConnectionError()
        if fault == "none":
            return None
        digest = hashlib.sha256(b"y" if fault == "bad_hash" else b"x").hexdigest()
        return dict(status="completed", exit_code=int(fault == "nonzero"),
                    stdout=f"__CHEM_INPUT__\tINCAR\t1\t{digest}\n__CHEM_INPUT_REUSED__ 1\n")

    result = stage_new_remote_files(args, execute, {"INCAR": source}, engine="vasp", action="prepare_inputs")
    assert Path(lease["lease_path"]).exists()
    assert result["readback_verified"] is (fault == "ok"), result
    assert len(calls) == int(fault != "wrong_scope")
    if fault == "ok":
        assert result["transfer_summary"]["transferred_bytes"] == 0
        assert result["transfer_summary"]["reused_files"] == 1
    else:
        assert result["transfer_summary"]["reused_files"] == 0
        assert not result["input_identity"] and result["blockers"]


def test_lost_intent_with_old_lock_does_not_hide_another_running_job(project):
    from chem_compute_ops.project_task_store import save_task_event

    _, args, _ = project
    save_task_event(args, action="submit_intent", result={"status": "started", "submission_uncertain": True})
    before = latest_task(args)
    path = args["remote_workdir"]
    request = dict(project_root=args["project_root"], task_id=args["task_id"])
    header = f"WORKDIR={path}\nACCOUNT_USER=fixture\n"
    active = f"222|{path}|{_stamp()}\n"
    seen = header + "LOCK_JOB=111\n" + active + f"ACCOUNT|111|COMPLETED|0:0|fixture|{path}|{_stamp(-60)}\n"
    reconcile = tool("reconcile", lambda **_: dict(status="completed", stdout=seen, exit_code=0))
    conflict = reconcile(dict(request, execute=True))
    assert conflict["lock_job_id"] == "111" and conflict["competing_active_job_ids"] == ["222"]
    assert conflict["submission_uncertain"] and not conflict["retry_permitted"]
    assert latest_task(args) == before

    seen = header + "LOCK_JOB=222\n" + active
    assert reconcile(dict(request, execute=True))["persistence_status"] == "saved"
    row = tool("tasks", None)(dict(request, view="results"))["task"]
    assert row["job_ids"] == ["222"] and row["next_action"] == "monitor"


@pytest.mark.parametrize("stamp", ["2020-01-01T00:00:00", "Unknown", None])
def test_finished_lock_alone_must_not_resolve_a_later_intent(project, stamp):
    from chem_compute_ops.project_task_store import save_task_event

    _, args, _ = project
    save_task_event(args, action="submit_intent", result={"status": "started", "submission_uncertain": True})
    before = latest_task(args)
    path = args["remote_workdir"]
    header = f"WORKDIR={path}\nACCOUNT_USER=fixture\nLOCK_JOB=111\nACCOUNT|111|COMPLETED|0:0|fixture|{path}|"
    reconcile = tool("reconcile", lambda **_: dict(status="completed", stdout=header + (stamp or _stamp()) + "\n"))
    result = reconcile(dict(args, execute=True))
    if stamp is None:
        assert result["scheduler_terminal_confirmed"] and latest_task(args)["job_ids"] == ["111"]
    else:
        assert result["submission_uncertain"] and not result["retry_permitted"]
        assert result["next_action"] == "reconcile" and latest_task(args) == before
