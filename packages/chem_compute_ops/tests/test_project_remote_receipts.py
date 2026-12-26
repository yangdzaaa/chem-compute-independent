"""Isolated transport faults at the ordinary project execution boundary."""

import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
from chem_compute_ops.job_execution import submit_job_script
from chem_compute_ops.project_execution import ProjectExecutionRuntime

from chem_compute_ops import project_execution

from .test_project_application import application as application
from .test_project_application import prepare_gaussian


@pytest.mark.parametrize("execution", [
    None,
    {"status": "completed", "stdout": "123", "exit_code": 1},
    {"status": "completed", "stdout": "123", "exit_code": 0, "timed_out": True},
    {"status": "completed", "stdout": "0", "exit_code": 0},
    {"status": "completed", "stdout": "123;cluster;456", "exit_code": 0},
    {"status": "failed", "stdout": "123", "exit_code": 69,
     "stderr": "CHEM_COMPUTE_SUBMIT_BLOCKED:project_concurrency_limit_reached"},
    {"status": "failed", "stdout": "", "exit_code": 69, "stderr_truncated": True,
     "stderr": "CHEM_COMPUTE_SUBMIT_BLOCKED:project_concurrency_limit_reached"},
])
def test_contradictory_dispatch_receipts_require_reconciliation(execution):
    result = submit_job_script(
        target="fixture", workdir="/project/test", remote_root="/project",
        script="#!/bin/bash\nset -euo pipefail\ntrue\n", input_hashes={}, protected_outputs=[],
        timeout_seconds=30, executor=lambda **kwargs: execution,
    )
    assert result["status"] == "uncertain" and result["job_id"] is None
    assert result["submission_uncertain"] and result["next_action"] == "reconcile"
    assert not result["retry_permitted"]


def _observation(monkeypatch, *, identity=None, log=None, state="COMPLETED"):
    args = dict(target="fixture", job_ids=["123"], execute=True, remote_workdir="/project/task",
                remote_root="/project", include_logs=log is not None)
    expected = dict(owner="me", workdir="/project/task", job_id="123", target="fixture",
                    submit_time="2026-01-01T01:02:03")
    expected.update(identity or {})
    monkeypatch.setattr(project_execution, "latest_task", lambda _: {
        "scheduler_identity": expected, "submission_uncertain": True,
    })

    def run(**kwargs):
        if kwargs["tool_id"] == "project-log-tail":
            if isinstance(log, Exception):
                raise log
            return log
        output = (f"JobId=123 JobState={state} UserId=me(10) WorkDir=/project/task "
                  "SubmitTime=2026-01-01T01:02:03 Requeue=0")
        return {"status": "completed", "exit_code": 0,
                "stdout": output if "scontrol" in kwargs["tool_id"] else ""}

    return ProjectExecutionRuntime(executor=run).observe(args, ["stdout"])


@pytest.mark.parametrize("identity", [
    {"owner": "other"}, {"owner": None}, {"job_id": "124"}, {"workdir": "/project/old"},
    {"target": "other"}, {"submit_time": "2026-01-01T01:02:04"},
])
def test_lookup_does_not_clear_uncertainty_on_identity_mismatch(monkeypatch, identity):
    result = _observation(monkeypatch, identity=identity)
    assert not result["scheduler_terminal_confirmed"] and not result["scheduler_identity_verified"]
    assert result["submission_uncertain"]
    assert result["next_action"] == "reconcile" and not result["retry_permitted"]


def test_confirmed_preemption_ends_the_allocation_without_qualifying(monkeypatch):
    result = _observation(monkeypatch, state="PREEMPTED")
    assert result["status"] == "failed" and result["scheduler_terminal_confirmed"]
    assert not result["submission_uncertain"] and not result["scientific_qualification_passed"]


@pytest.mark.parametrize("receipt", [
    None, TimeoutError(), {"status": "completed", "exit_code": 0, "stdout": "me", "timed_out": True},
    {"status": "completed", "exit_code": 1, "stdout": "me"},
    {"status": "completed", "exit_code": 0, "stdout": "me", "stdout_truncated": True},
])
def test_incomplete_owner_observation_cannot_stage_or_submit(application, receipt):
    from chem_compute_ops.project_authorization import authorization_create_project_lease

    app, runtime, _, _ = application
    lease = authorization_create_project_lease({**app.configuration, "lease_id": "lease.test.native",
        "ttl_seconds": 3600, "resource_budget": "nodes<=1; ntasks<=1; memory<=1GB",
        "walltime_budget": "00:01:00"})
    app.configuration["project_lease_path"] = lease["lease_path"]
    assert prepare_gaussian(app)["status"] == "prepared"
    calls = []

    def read(**kwargs):
        calls.append(kwargs["tool_id"])
        if isinstance(receipt, Exception):
            raise receipt
        return receipt

    runtime.executor = read
    result = app.call("submit", {"task_id": "water", "execute": True})
    assert calls == ["project-owner"] and result["status"] == "blocked"
    assert result["blockers"] == ["remote_user_identity_unavailable"]


@pytest.mark.parametrize("log", [
    TimeoutError("lost log connection"),
    {"status": "completed", "exit_code": 0, "timed_out": True,
     "stdout": '{"schema":"chem.compute.log-tail.v1","files":[{"name":"stdout","status":"missing"}]}'},
    {"status": "completed", "exit_code": 0, "stdout": "{"},
    {"status": "completed", "exit_code": 0, "stdout_truncated": True,
     "stdout": '{"schema":"chem.compute.log-tail.v1","files":[{"name":"stdout","status":"missing"}]}'},
])
def test_lost_log_frame_preserves_confirmed_scheduler_result(monkeypatch, log):
    result = _observation(monkeypatch, log=log)
    assert result["scheduler_terminal_confirmed"] and result["status"] == "completed"
    assert result["logs"][0]["status"] == "unavailable"
    assert not result.get("progress_reused")


@pytest.mark.skipif(sys.platform == "win32", reason="remote log protocol uses POSIX descriptors")
def test_progress_cache_is_scoped_to_the_observed_allocation(tmp_path, monkeypatch):
    directory = tmp_path.resolve() / "task"
    directory.mkdir()
    (directory / "stdout").write_text("unchanged output\n")
    record = {"scheduler_identity": {
        "owner": "me", "job_id": "123", "submit_time": "2026-01-01T01:02:03",
    }}
    monkeypatch.setattr(project_execution, "latest_task", lambda _: record)
    started = "2026-01-01T01:03:04"

    def read(**kw):
        if kw["tool_id"] == "project-log-tail":
            command = shlex.split(kw["remote_command"])
            text = subprocess.run([sys.executable, *command[1:]], capture_output=True, text=True,
                                  timeout=5, check=True).stdout
        else:
            text = (f"JobId=123 JobState=RUNNING UserId=me(10) WorkDir={directory} "
                    f"SubmitTime=2026-01-01T01:02:03 StartTime={started}")
        return {"status": "completed", "exit_code": 0, "stdout": text}

    args = {"target": "fixture", "job_ids": ["123"], "remote_workdir": str(directory),
            "remote_root": str(directory.parent), "include_progress": True, "execute": True}
    runtime = ProjectExecutionRuntime(executor=read)
    first = runtime.observe(args, ["stdout"])
    record["last_observation"] = {**first, "progress": {"step": 10}}
    assert runtime.observe(args, ["stdout"])["progress_reused"]
    started = "2026-01-01T05:00:00"
    refreshed = runtime.observe(args, ["stdout"])
    assert not refreshed.get("progress_reused") and not refreshed["logs"][0]["reused"]


def _collection(application, monkeypatch, **manifest_overrides):
    app, runtime, _, _ = application
    prepare_gaussian(app)
    args, _ = app.hydrate({"task_id": "water", "execute": True})
    output = b"confirmed\n"
    manifest = {"schema_version": "chem.compute.remote-artifact-manifest.v1",
                "artifacts": [{"filename": "water.log", "sha256": hashlib.sha256(output).hexdigest(),
                               "byte_size": len(output)}]}
    result = {"status": "completed", "exit_code": 0, "stdout": json.dumps(manifest), **manifest_overrides}
    monkeypatch.setattr(runtime, "executor", lambda **kw: result)
    return runtime, args, output


@pytest.mark.parametrize("receipt", [{"stdout_truncated": True}, {"stdout": "{"}])
def test_manifest_failure_stops_before_transfer(application, monkeypatch, receipt):
    runtime, args, _ = _collection(application, monkeypatch, **receipt)
    monkeypatch.setattr(runtime, "transfer", lambda **kw: pytest.fail("unverified manifest"))
    result = runtime.collect(args, ["water.log"], require_terminal=False)
    assert result["status"] == "blocked" and not result.get("output_collected")


def test_incomplete_transfer_preserves_verified_bytes_and_rechecks_without_scp(application, monkeypatch):
    runtime, args, data = _collection(application, monkeypatch)
    calls = []

    def transfer(**kwargs):
        calls.append(kwargs["tool_id"])
        Path(kwargs["expected_outputs"][0]).write_bytes(data)
        return {"status": "failed", "exit_code": 255, "failure_class": "timeout"}

    monkeypatch.setattr(runtime, "transfer", transfer)
    result = runtime.collect(args, ["water.log"], require_terminal=False)
    assert result["status"] == "partial" and result["transfer"]["exit_code"] == 255
    assert result["transfer"]["timed_out"] is True
    assert result["integrity_passed"] and not result["scientific_qualification_passed"]
    assert Path(result["artifacts"][0]["local_path"]).read_bytes() == data
    retry = runtime.collect(args, ["water.log"], require_terminal=False)
    assert retry["status"] == "collected" and retry["artifacts"][0]["reused"]
    assert calls == ["scp"]


@pytest.mark.parametrize("fault", ["probe_failed", "staged_changed", "symlink", "missing_receipt"])
def test_second_probe_validates_final_publication(application, monkeypatch, fault):
    runtime, args, data = _collection(application, monkeypatch)
    manifest = runtime.executor
    staged = None

    def transfer(**kwargs):
        nonlocal staged
        staged = Path(kwargs["expected_outputs"][0])
        staged.write_bytes(data)
        if fault != "missing_receipt":
            return {"status": "completed", "exit_code": 0}

    def observe(**kwargs):
        if staged is not None:
            if fault == "probe_failed":
                raise TimeoutError
            if fault == "staged_changed":
                staged.write_bytes(b"x" * len(data))
            if fault == "symlink":
                staged.rename(staged.with_suffix(".other"))
                staged.symlink_to(staged.with_suffix(".other"))
        return manifest(**kwargs)

    monkeypatch.setattr(runtime, "executor", observe)
    monkeypatch.setattr(runtime, "transfer", transfer)
    result = runtime.collect(args, ["water.log"], require_terminal=False)
    if fault == "missing_receipt":
        assert result["status"] == "partial" and result["integrity_passed"]
        assert result["transfer"]["failure_class"] == "transfer_receipt_missing"
    else:
        assert result["status"] == "blocked"
        assert not (Path(args["workdir"]) / "water.log").exists()
        if fault == "probe_failed":
            assert result["blockers"] == ["artifact_manifest_unavailable"]


@pytest.mark.parametrize("race", ["reused", "pending"])
def test_replacement_during_collection_is_never_attested(application, monkeypatch, race):
    runtime, args, data = _collection(application, monkeypatch)
    workdir = Path(args["workdir"])
    destination = workdir / "water.log"
    existing = workdir / "stdout"
    existing.write_bytes(data)
    expected = hashlib.sha256(data).hexdigest()
    calls = []

    def manifest(_args, names, _maximum, **kwargs):
        calls.append(list(names))
        if len(calls) == 2:
            (existing if race == "reused" else destination).write_bytes(b"external edit")
        return {name: (expected, len(data)) for name in names}

    def transfer(**kwargs):
        assert len(kwargs["expected_outputs"]) == 1
        Path(kwargs["expected_outputs"][0]).write_bytes(data)
        return {"status": "completed", "exit_code": 0}

    monkeypatch.setattr(runtime, "_manifest", manifest)
    monkeypatch.setattr(runtime, "transfer", transfer)
    reply = runtime.collect(args, ["water.log", "stdout"], require_terminal=False)
    assert reply["status"] == "partial"
    assert len(reply["artifacts"]) == 1
    conflict = existing if race == "reused" else destination
    assert conflict.read_bytes() == b"external edit"
    assert conflict.name not in reply["output_identity"]
    assert "collected_output_conflict:" + conflict.name in reply["blockers"]
    assert not list(workdir.glob(".chem-collect-*"))


def test_large_transfer_is_verified_and_published_without_leaving_staging(application, monkeypatch):
    runtime, args, _ = _collection(application, monkeypatch)
    data = bytes(range(256)) * 16384 + b"x"
    digest = hashlib.sha256(data).hexdigest()

    def transfer(**kwargs):
        Path(kwargs["expected_outputs"][0]).write_bytes(data)
        return {"status": "completed", "exit_code": 0}

    monkeypatch.setattr(runtime, "_manifest", lambda *_a, **_kw: {"water.log": (digest, len(data))})
    monkeypatch.setattr(runtime, "transfer", transfer)
    reply = runtime.collect(args, ["water.log"], require_terminal=False)
    assert reply["status"] == "collected"
    assert (Path(args["workdir"]) / "water.log").read_bytes() == data
    assert not list(Path(args["workdir"]).glob(".chem-collect-*"))
