"""Exercise the Slurm observation through worker persistence and MCP replay."""

import os
from time import time
from types import SimpleNamespace

import pytest
import test_project_background as fixtures
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from jsonschema import validate

from chem_compute_ops import remote_slurm_monitor

background = fixtures.background


@pytest.mark.skipif(os.name == "nt", reason="Unix ps process receipt")
def test_recycled_worker_pid_with_longer_monitor_path_is_not_live(tmp_path, monkeypatch):
    import project_monitor_process as process

    directory = tmp_path / "monitor test"
    directory.mkdir()
    command = "/path with spaces/project_background.py"
    background._atomic_json(directory / "process.json", {
        "pid": os.getpid(), "command": command, "directory": str(directory),
    })
    result = SimpleNamespace(returncode=0, stdout=f"/bin/python {command} {directory}\n")
    monkeypatch.setattr(process.subprocess, "run", lambda *a, **kw: result)
    assert process._worker_is_alive(directory) is True
    result.stdout = f"/bin/python {command} {directory}.second\n"
    assert process._worker_is_alive(directory) is False


def test_worker_setup_failure_records_recoverable_interruption(tmp_path, monkeypatch):
    import project_monitor_worker as worker

    directory = tmp_path / "background-monitors" / "monitor.test"
    directory.mkdir(parents=True)
    state = fixtures.monitor_state()
    background._atomic_json(directory / "state.json", state)

    def fail():
        raise OSError("source temporarily missing")

    monkeypatch.setattr(worker, "_source_fingerprint", fail)
    monkeypatch.setattr(worker, "_dispatch_pending_wakeups", lambda *_: None)
    with pytest.raises(OSError):
        worker.run_worker(directory)
    failed = background._read_state(directory)
    assert failed["status"] == "failed" and failed["error"] == "worker_crash:OSError"
    assert failed["calculation_status"] == "unknown"
    assert len(background._load_events(directory)) == 1


def test_timed_out_transport_cannot_confirm_scheduler_completion():
    def run(**kwargs):
        body = "JobId=42 JobState=COMPLETED" if "scontrol" in kwargs["remote_command"] else ""
        return {"status": "completed", "exit_code": 0, "stdout": body, "timed_out": True}

    result = remote_slurm_monitor.remote_slurm_monitor_snapshot(
        {"target": "fixture", "job_ids": ["42"], "_executor": run}
    )
    assert result["jobs"]["lookup_by_job"]["42"] is None
    assert result["jobs"]["errors_by_job"]["42"]["failure_class"] == "scheduler_command_timeout"


@pytest.mark.parametrize("state", [
    "SPECIAL_EXIT", "REVOKED", "PREEMPTED", "COMPLETED+", "COMPLETED unexpected",
])
def test_controller_transition_does_not_stop_polling(tmp_path, state):
    directory = tmp_path / "background-monitors" / "monitor.test"
    directory.mkdir(parents=True)
    monitor = fixtures.monitor_state()
    monitor["settings"].update(monitor_kind="slurm", workdirs=[])
    monitor["terminal_jobs"] = {"41544": "COMPLETED"}
    updated = background.monitor_tick(directory, monitor, lambda _: fixtures.snapshot(job_state=state))
    assert not updated["terminal_jobs"]
    assert not any(e["event_type"] == "terminal" for e in background._load_events(directory))
    assert updated["status"] in {"running", "monitoring", "event_ready"}
    final = background.monitor_tick(directory, updated, lambda _: fixtures.snapshot(job_state="CANCELLED by 10"))
    assert final["terminal_jobs"] == {"41544": "CANCELLED"}


def test_duplicate_controller_records_cannot_be_resolved_by_one_accounting_row():
    def run(**kwargs):
        text = (
            "JobId=42 JobState=RUNNING\nJobId=42 JobState=COMPLETED\n"
            if "scontrol" in kwargs["remote_command"] else "JobID|State|ExitCode\n42|COMPLETED|0:0\n"
        )
        return {"status": "completed", "exit_code": 0, "stdout": text}

    result = remote_slurm_monitor.remote_slurm_monitor_snapshot(
        {"target": "fixture", "job_ids": ["42"], "_executor": run}
    )
    assert result["jobs"]["lookup_by_job"]["42"] is None
    assert result["jobs"]["errors_by_job"]["42"]["failure_class"] == "scheduler_job_duplicate"


def test_missing_job_count_restarts_after_transport_loss(tmp_path):
    state = fixtures.monitor_state()
    state["settings"].update(monitor_kind="slurm", workdirs=[])
    directory = tmp_path / "background-monitors" / state["monitor_id"]
    directory.mkdir(parents=True)

    def missing(_):
        frame = fixtures.snapshot()
        frame["jobs"]["lookup_by_job"] = {}
        frame["jobs"]["errors_by_job"] = {"41544": {"failure_class": "scheduler_job_not_found"}}
        return frame

    def disconnect(_):
        raise TimeoutError

    for provider in (missing, missing, disconnect, missing):
        background.monitor_tick(directory, state, provider)
    assert state["job_miss_counts"] == {"41544": 1}
    assert not any(e["event_type"] == "scheduler_mismatch" for e in background._load_events(directory))
    for _ in range(2):
        background.monitor_tick(directory, state, missing)
    events = [e for e in background._load_events(directory) if e["event_type"] == "scheduler_mismatch"]
    assert len(events) == 1 and events[0]["details"]["consecutive_missing_observations"] == 3


def test_skill_status_then_verified_snapshot_after_worker_disconnect(tmp_path, monkeypatch):
    project, evidence = tmp_path / "project", tmp_path / "evidence"
    project.mkdir()
    evidence.mkdir()
    env = {"CHEM_COMPUTE_PROJECT_ROOT": str(project), "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
           "CHEM_COMPUTE_TASK_AUTHORITY_DSN": ""}
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    tool = "chem_compute_background_monitor"
    state = fixtures.monitor_state()
    state.update(project_root=str(project), deadline=time() + 180)
    state["settings"].update(monitor_kind="slurm", workdirs=[])
    args = skill_example("chem-real-compute-orchestration", tool, case="inspect_interruption")
    args.update(project_root=str(project), monitor_id=state["monitor_id"])
    directory = background._monitor_directory(args, state["monitor_id"])
    directory.mkdir(parents=True)
    # A legacy live PID prevents automatic spawning. All samples are local.
    background._atomic_json(directory / "process.json", {"pid": os.getpid()})
    background.monitor_tick(directory, state, lambda _: fixtures.snapshot(job_state="SPECIAL_EXIT"))
    background._atomic_json(directory / "state.json", state)
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        assert call_mcp_tool(server, "chem_compute_list_servers", {"compact": True}, 2)["status"] == "ok"
        query = {"server": "compute", "tool": tool, "detail": "full"}
        schema = call_mcp_tool(server, "chem_compute_list_tools", query, 3)["tools"][0]["inputSchema"]
        validate(args, schema)
        result = call_mcp_tool(server, tool, args, 4)
        assert not result["monitor"]["terminal_jobs"]
        args.update(action="snapshot", snapshot_ref=result["latest_snapshot_ref"])
        validate(args, schema)
        verified = call_mcp_tool(server, tool, args, 5)
        assert verified["snapshot_sha256"] == result["monitor"]["last_snapshot_sha256"]
        assert verified["snapshot"]["jobs"]["lookup_by_job"]["41544"]["JobState"] == "SPECIAL_EXIT"
        assert not verified["can_promote_to_success"]
