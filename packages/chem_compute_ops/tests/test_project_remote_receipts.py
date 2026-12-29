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
from chem_compute_ops.project_task_store import save_task_event

from chem_compute_ops import project_execution

from .test_project_application import application as application
from .test_project_application import prepare_gaussian


@pytest.mark.parametrize("execution", [
    None,
    {"status": "completed", "stdout": "123"},
    {"status": "completed", "stdout": 123, "exit_code": 0},
    {"status": "completed", "stdout": "123", "exit_code": False},
    {"status": "completed", "stdout": "123", "exit_code": 0, "stderr_truncated": True},
    {"status": "completed", "stdout": "123", "exit_code": 0, "scheduler_accepted": False},
    {"status": "completed", "stdout": "123;site", "exit_code": 0, "job_id": "456"},
    {"status": "completed", "stdout": "123", "exit_code": 0, "failure_class": "timeout"},
    {"status": "completed", "stdout": "123", "exit_code": 0, "target": "other"},
    {"status": "completed", "stdout": "123", "exit_code": 0, "stderr": "sbatch: error: failed"},
    {"status": "failed", "stdout": "", "exit_code": 69, "scheduler_request_sent": True,
     "stderr": "CHEM_COMPUTE_SUBMIT_BLOCKED:project_concurrency_limit_reached"},
    {"status": "failed", "stdout": "", "exit_code": 69, "failure_class": "timeout",
     "stderr": "CHEM_COMPUTE_SUBMIT_BLOCKED:project_concurrency_limit_reached"},
    {"status": "failed", "stdout": "", "exit_code": 69,
     "stderr": "sbatch: error: failed\nCHEM_COMPUTE_SUBMIT_BLOCKED:project_concurrency_limit_reached"},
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
    if execution and execution.get("job_id") == "456":
        assert set(result["unconfirmed_job_ids"]) == {"123", "456"}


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


@pytest.mark.parametrize("action", ["collect", "analyze"])
@pytest.mark.parametrize("finish", ["completed", "legacy"])
def test_partial_receipt_survives_observation_until_verified_retry(
    application, monkeypatch, action, finish,
):
    app, _, _, _ = application
    prepare_gaussian(app)
    args, _ = app.hydrate({"task_id": "water", "execute": True})
    save_task_event(args, action="submit", result={"status": "submitted", "job_id": "123"})
    observed = {"status": "completed", "scheduler_terminal_confirmed": True,
                "scheduler_states": ["COMPLETED"], "job_ids": ["123"]}
    monkeypatch.setattr(app, "_engine_action", lambda name, values: dict(observed))
    identity = {"water.log": {"sha256": "b" * 64, "bytes": 100}}
    result = {"output_identity": identity, "output_origin": "collected", "integrity_passed": True,
              "output_collected": True, "scheduler_terminal_confirmed": True}
    key = {"task_id": "water", "include_progress": False}
    if finish == "completed":
        save_task_event(args, action=action, result={
            **result, "status": "partial", "collect_executed": True, "collection_status": "partial",
        })
        for _ in range(2):
            monitor = app.call("monitor", key)
            assert monitor["monitor"]["collection"] == {"status": "partial", "output_identity_bound": True}
            assert monitor["next_action"] == "collect"
        result.update(collect_executed=True, collection_status="completed")
    save_task_event(args, action=action, result={
        **result, "status": "collected" if action == "collect" else "analyzed",
    })
    monitor = app.call("monitor", key)
    assert monitor["monitor"]["collection"] == {"status": "collected", "output_identity_bound": True}
    assert monitor["next_action"] == "analyze"
    listed = app.call("tasks", {"view": "summary"})["tasks"][0]
    assert "analyze" in listed["available_actions"]
    assert listed["stage"] == "collected"
    assert not monitor.get("scientific_qualification_passed")


def test_explicit_missing_transfer_client_never_falls_back_to_path(application, monkeypatch, tmp_path):
    runtime, args, _ = _collection(application, monkeypatch)
    monkeypatch.setenv("CHEM_COMPUTE_COMMAND_SCP", str(tmp_path / "unavailable-scp"))
    monkeypatch.setattr(runtime, "transfer", lambda **_: pytest.fail("unexpected fallback to PATH"))
    reply = runtime.collect(args, ["water.log"], require_terminal=False)
    assert reply["blockers"] == ["artifact_transfer_client_unavailable"]
    assert reply["next_action"] == "collect" and not reply.get("files_written")


@pytest.mark.parametrize("operation", ["collect", "analyze"])
@pytest.mark.parametrize("fault", ["client", "empty", "second_probe", "bad_status", "bad_failure", "missing_status",
                                   "false_skip"])
def test_failed_first_collection_retains_manifest_across_fresh_attempts(
    application, monkeypatch, tmp_path, operation, fault,
):
    app, _, _, _ = application
    runtime, args, data = _collection(application, monkeypatch)
    save_task_event(args, action="submit", result={"status": "submitted", "job_id": "123"})
    observed = {"water.log": (hashlib.sha256(data).hexdigest(), len(data)),
                "stdout": (hashlib.sha256(b"sidecar").hexdigest(), 7)}
    names = list(observed)
    reads = []

    def manifest(*_args, **_kwargs):
        reads.append(1)
        if fault == "second_probe" and len(reads) == 2:
            return {"status": "blocked", "blockers": ["artifact_manifest_unavailable"]}
        return dict(observed)

    def transfer(**kw):
        if fault == "empty":
            return {"status": "failed", "exit_code": 255}
        if fault == "bad_status":
            return {"status": ["completed"], "exit_code": 0}
        if fault == "bad_failure":
            return {"status": "failed", "failure_class": {"reason": "partial"}}
        if fault == "missing_status":
            return {"exit_code": 255}
        if fault == "false_skip":
            return {"status": "not_required"}
        for output in kw["expected_outputs"]:
            Path(output).write_bytes(data if Path(output).name == "water.log" else b"sidecar")
        return {"status": "completed", "exit_code": 0}

    monkeypatch.setattr(runtime, "_manifest", manifest)
    monkeypatch.setattr(runtime, "transfer", transfer)
    with monkeypatch.context() as patch:
        if fault == "client":
            patch.setenv("CHEM_COMPUTE_COMMAND_SCP", str(tmp_path / "no-client"))
        first = runtime.collect(args, names, require_terminal=False)
    assert first["status"] == "blocked" and not first.get("output_identity")
    assert first["collect_executed"] is (fault != "client")
    if fault in {"bad_status", "bad_failure", "missing_status", "false_skip"}:
        assert first["transfer"]["status"] == "failed"
        assert first["transfer"]["failure_class"] == "transfer_receipt_invalid"
    assert not (Path(args["workdir"]) / "water.log").exists()
    save_task_event(args, action=operation, result=first)
    with monkeypatch.context() as patch:
        patch.setattr(app, "_engine_action", lambda *_: {
            "status": "completed", "scheduler_terminal_confirmed": True, "scheduler_states": ["COMPLETED"],
        })
        snapshot = app._monitor_action(args)
    assert snapshot["monitor"]["collection"] == {
        "status": "interrupted", "output_identity_bound": False, "expected_count": 2,
    }
    assert snapshot["next_action"] == "collect"
    sidecar = observed.pop("stdout")
    retry = runtime.collect(args, names, require_terminal=False)
    assert retry.get("blockers") == ["artifact_missing_on_retry"]
    assert retry["missing_artifacts"] == ["stdout"] and retry["next_action"] == "collect"
    assert sorted(app.task("water")["incomplete_collection"]) == ["stdout", "water.log"]
    observed["stdout"] = sidecar
    fault = None
    recovered = runtime.collect(args, names, require_terminal=False)
    assert recovered["status"] == "collected"
    save_task_event(args, action=operation, result=recovered)
    assert not app.task("water").get("incomplete_collection")


@pytest.mark.parametrize("mode", ["legacy", "collect", "analyze"])
def test_partial_collection_survives_blocked_retry_and_narrower_read(application, monkeypatch, mode):
    from chem_compute_ops import project_application

    app, runtime, _, _ = application
    prepare_gaussian(app)
    args, _ = app.hydrate({"task_id": "water", "execute": True})
    save_task_event(args, action="submit", result={"status": "submitted", "job_id": "123"})
    identity = {"water.log": {"sha256": "b" * 64, "bytes": 100}}
    subset = {"output_identity": identity, "output_origin": "collected", "collect_executed": True}
    save_task_event(args, action="analyze" if mode == "analyze" else "collect", result={
        **subset, "status": "partial", "collection_status": "partial",
        **({"collection": {"expected_names": ["water.log", "stdout"]}} if mode != "analyze" else {}),
        "blockers": ["artifact_transfer_failed:stdout"],
    })
    if mode == "legacy":
        record = app.task("water")
        record.pop("incomplete_collection", None)
        record["operation_results"]["collect"].pop("collection", None)
        monkeypatch.setattr(project_application, "latest_task", lambda _: record)
    else:
        save_task_event(args, action="collect", result={
            "status": "blocked", "blockers": ["artifact_manifest_unavailable"],
        })
        # A narrower read of the already verified artifact is valid in its own
        # right. It cannot prove the earlier missing output was recovered.
        save_task_event(args, action="collect", result={
            **subset, "status": "collected", "collection_status": "completed",
        })
    monkeypatch.setattr(app, "_engine_action", lambda *_: {
        "status": "completed", "scheduler_terminal_confirmed": True, "scheduler_states": ["COMPLETED"],
    })
    monitor = app._monitor_action(args)
    assert monitor["monitor"]["collection"]["status"] == "partial"
    assert monitor["next_action"] == "collect"
    blocked = runtime.analyze(args, lambda *_: pytest.fail("partial output reached the parser"))
    assert blocked["blockers"] == ["collection_incomplete"]
    assert blocked["next_action"] == "collect" and not blocked.get("output_parsed")
    if mode != "legacy":
        listed = app.call("tasks", {"view": "summary"})["tasks"][0]
        assert "analyze" not in listed["available_actions"]
        assert "补齐" in listed["action_reasons"]["analyze"]
        assert listed["task_card"]["next_action"] == "monitor"
        save_task_event(args, action="monitor", result=monitor)
        after = app.call("tasks", {"view": "summary"})["tasks"][0]
        assert after["task_card"]["next_action"] == "collect"
        assert "next_call" not in after["task_card"]
        assert "collect" in after["available_actions"] and "analyze" not in after["available_actions"]
        save_task_event(args, action="reconcile", result={
            "status": "observed", "job_ids": ["123"], "scheduler_terminal_confirmed": False,
            "verified_requeue_submit_times": {"123": "2026-12-16T11:05:01"},
            "scheduler_identity": {"job_id": "123", "owner": "fixture", "restarts": "1"},
        })
        renewed = app.task("water")
        assert not renewed.get("incomplete_collection") and not renewed["output_identity"]


@pytest.mark.parametrize("status", ["failed", "timeout", "cancelled"])
def test_narrow_retry_does_not_turn_terminal_failure_into_completion(application, status):
    app, *_ = application
    prepare_gaussian(app)
    args, _ = app.hydrate({"task_id": "water", "execute": True})
    save_task_event(args, action="submit", result={"status": "submitted", "job_id": "123"})
    save_task_event(args, action="monitor", result={"status": status, "scheduler_terminal_confirmed": True})
    partial = {"output_identity": {"water.log": {"sha256": "b" * 64, "bytes": 100}},
               "output_origin": "collected", "collect_executed": True}
    save_task_event(args, action="collect", result={
        **partial, "status": "partial", "collection_status": "partial",
        "blockers": ["artifact_transfer_failed:stdout"],
    })
    save_task_event(args, action="collect", result={
        **partial, "status": "collected", "collection_status": "completed",
    })
    row = app.call("tasks", {"view": "summary"})["tasks"][0]
    assert row["stage"] == status and row["task_card"]["next_action"] == "review"
    assert "analyze" not in row["available_actions"]


@pytest.mark.parametrize("expire_after", ["scheduler", "manifest", "scp", "recheck", None])
def test_collection_shares_remote_deadline(application, monkeypatch, expire_after):
    runtime, args, data = _collection(application, monkeypatch)
    manifest = runtime.executor
    clock = 0.0
    calls = []

    def spend(step):
        nonlocal clock
        calls.append(step)
        clock += 1.0 if step == expire_after else 0.25

    def observe(*_args):
        spend("scheduler")
        return {"scheduler_terminal_confirmed": True}

    def read(**kwargs):
        assert kwargs["timeout_seconds"] == 1 - clock
        spend("recheck" if "manifest" in calls else "manifest")
        return manifest(**kwargs)

    def transfer(**kwargs):
        assert kwargs["timeout_seconds"] == 1 - clock
        spend("scp")
        Path(kwargs["expected_outputs"][0]).write_bytes(data)
        return {"status": "completed", "exit_code": 0}

    monkeypatch.setattr(project_execution, "monotonic", lambda: clock)
    monkeypatch.setattr(runtime, "observe", observe)
    monkeypatch.setattr(runtime, "executor", read)
    monkeypatch.setattr(runtime, "transfer", transfer)
    result = runtime.collect(dict(args, timeout_seconds=1), ["water.log"])
    steps = ["scheduler", "manifest", "scp", "recheck"]
    if expire_after:
        assert calls == steps[:steps.index(expire_after) + 1]
        assert result["status"] == "blocked" and result["timed_out"]
        assert not (Path(args["workdir"]) / "water.log").exists()
    else:
        assert calls == steps
        assert result["status"] == "collected"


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
