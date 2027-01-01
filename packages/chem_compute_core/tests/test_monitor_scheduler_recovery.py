"""Exercise the Slurm observation through worker persistence and MCP replay."""

import json
import os
import subprocess
import sys
from time import time
from types import SimpleNamespace

import pytest
import test_project_background as fixtures
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from jsonschema import validate

from chem_compute_ops import remote_slurm_monitor

background = fixtures.background


@pytest.mark.parametrize("component,raw", [
    ("heartbeat", "{"), ("heartbeat", "[1]"), ("process", "{"), ("process", "null"),
    ("process", '["pid"]'), ("process", '{"pid":true}'),
])
def test_broken_liveness_metadata_preserves_status_without_restarting(
    tmp_path, monkeypatch, component, raw,
):
    import project_monitor_control as control
    import project_monitor_registration as registration

    project = tmp_path / "project"
    project.mkdir()
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(evidence))
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(project))
    monkeypatch.delenv("CHEM_COMPUTE_TASK_AUTHORITY_DSN", raising=False)
    state = fixtures.monitor_state()
    state["settings"].update(target="fixture.invalid", monitor_kind="slurm", workdirs=[])
    state["project_root"] = str(project)
    args = {"project_root": str(project), "monitor_id": state["monitor_id"]}
    directory = background._monitor_directory(args, state["monitor_id"])
    directory.mkdir(parents=True)
    (directory / "state.json").write_text(json.dumps(state))
    (directory / "process.json").write_text(json.dumps({"pid": os.getpid()}))
    (directory / (component + ".json")).write_text(raw)

    def never_restart(_directory):
        pytest.fail("a damaged worker receipt must not launch a duplicate observer")

    for module in (control, registration):
        monkeypatch.setattr(module, "_spawn_worker", never_restart)
    status = control.background_monitor_control(dict(args, action="status"))
    assert status["monitor"]["status"] == "monitoring" and not status["recent_events"]
    assert status["worker_heartbeat"] == {"status": "unknown"}
    recovery = control.background_monitor_control(dict(args, action="recover"))
    assert recovery["status"] == ("already_running" if component == "heartbeat" else "worker_status_unknown")
    startup = registration.recover_background_monitors(evidence)
    assert startup["restarted"] == 0
    assert bool(startup.get("errors")) == (component == "process")


@pytest.mark.skipif(os.name == "nt", reason="Unix ps process receipt")
@pytest.mark.parametrize("response", [
    SimpleNamespace(returncode=1, stdout=""), SimpleNamespace(returncode=0, stdout=" "),
    UnicodeDecodeError("utf8", b"\xff", 0, 1, "invalid receipt"),
])
def test_unavailable_process_command_cannot_establish_worker_exit(tmp_path, monkeypatch, response):
    import project_monitor_process as process

    directory = tmp_path / "observer"
    directory.mkdir()
    background._atomic_json(directory / "process.json", {
        "pid": os.getpid(), "command": "/worker/project_background.py", "directory": str(directory),
    })

    def unavailable(*args, **kwargs):
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(process.subprocess, "run", unavailable)
    assert process._worker_is_alive(directory) is None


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


@pytest.mark.parametrize("written", [False, True])
def test_crash_during_poll_preserves_committed_state_and_terminal_event_once(tmp_path, monkeypatch, written):
    import project_monitor_worker as worker

    directory = tmp_path / "background-monitors" / "monitor.test"
    directory.mkdir(parents=True)
    state = fixtures.monitor_state()
    state["source_sha256"] = worker._source_fingerprint()
    background.monitor_tick(directory, state, lambda _: fixtures.snapshot(job_state="RUNNING"))
    background._atomic_json(directory / "state.json", state)
    append = worker._append_events

    def terminal(_):
        return fixtures.snapshot(job_state="COMPLETED")

    def interrupt(*args):
        if written:
            append(*args)
        raise OSError("interrupted terminal observation")

    monkeypatch.setattr(worker, "_snapshot_provider", terminal)
    with monkeypatch.context() as fault:
        fault.setattr(worker, "_append_events", interrupt)
        with pytest.raises(OSError, match="interrupted terminal"):
            worker.run_worker(directory)
    failed = background._read_state(directory)
    assert failed["poll_count"] == 1 and failed["last_snapshot_sha256"] == state["last_snapshot_sha256"]
    assert failed["last_summary"] == state["last_summary"] and not failed.get("terminal_jobs")
    event = next(e for e in background._load_events(directory) if e["event_type"] == "worker_failed")
    assert not event.get("snapshot_ref")
    failed.update(status="monitoring")
    result = worker.monitor_tick(directory, failed, terminal)
    assert result["terminal_jobs"] == {"41544": "COMPLETED"}
    assert len([e for e in background._load_events(directory) if e["event_type"] == "terminal"]) == 1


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


@pytest.mark.parametrize("damage", ["none", "missing", "changed", "malformed"])
def test_interrupted_monitor_does_not_promote_an_uncommitted_snapshot(tmp_path, monkeypatch, damage):
    project, evidence = tmp_path / "project", tmp_path / "evidence"
    project.mkdir()
    evidence.mkdir()
    env = {"CHEM_COMPUTE_PROJECT_ROOT": str(project), "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
           "CHEM_COMPUTE_TASK_AUTHORITY_DSN": ""}
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    tool = "chem_compute_background_monitor"
    args = skill_example("chem-real-compute-orchestration", tool, case="inspect_interruption")
    args.update(project_root=str(project))
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        assert call_mcp_tool(server, "chem_compute_list_servers", {"compact": True}, 2)["status"] == "ok"
        query = {"server": "compute", "tool": tool, "detail": "full"}
        schema = call_mcp_tool(server, "chem_compute_list_tools", query, 3)["tools"][0]["inputSchema"]
        directory = background._monitor_directory(args, args["monitor_id"])
        directory.mkdir(parents=True)
        state = fixtures.monitor_state()
        state.update(project_root=str(project), last_snapshot_sha256="a" * 64)
        state["settings"].update(target="fixture.invalid", monitor_kind="slurm", workdirs=[])
        with subprocess.Popen([sys.executable, "-c", "pass"]) as child:
            child.wait(timeout=10)
        background._atomic_json(directory / "process.json", {"pid": child.pid})
        path = directory / "latest_snapshot.json"
        if damage in {"none", "changed"}:
            background.monitor_tick(directory, state, lambda _: {
                **fixtures.snapshot(job_state="RUNNING"), "target": state["settings"]["target"],
            })
        background._atomic_json(directory / "state.json", state)
        if damage == "changed":
            # Process died between publication of a new sample and its state receipt.
            background._atomic_json(path, fixtures.snapshot(job_state="COMPLETED"))
        if damage == "malformed":
            path.write_text('{"jobs":')
        validate(args, schema)
        status = call_mcp_tool(server, tool, args, 4)
        assert status["monitor"]["status"] == "failed", status
        assert status["monitor"]["calculation_status"] == "unknown"
        event = next(item for item in status["recent_events"] if item["event_type"] == "worker_failed")
        args.update(action="snapshot", event_id=event["event_id"])
        validate(args, schema)
        result = call_mcp_tool(server, tool, args, 5)
        if damage == "none":
            assert result["snapshot_sha256"] == state["last_snapshot_sha256"]
            assert result["snapshot"]["jobs"]["lookup_by_job"]["41544"]["JobState"] == "RUNNING"
        else:
            assert event.get("snapshot_sha256") is None and "snapshot_ref" not in event
            assert result["snapshot"] is None
        assert not result["can_promote_to_success"]


def test_numeric_array_alias_survives_disconnect_and_replays_exact_terminal(tmp_path, monkeypatch):
    """A real worker projection must retain the same member across controller eviction."""
    from test_remote_slurm_monitor import SACCT_HEADER, sacct_row, scontrol_row

    project, evidence = tmp_path / "project", tmp_path / "evidence"
    project.mkdir()
    evidence.mkdir()
    env = {"CHEM_COMPUTE_PROJECT_ROOT": str(project), "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
           "CHEM_COMPUTE_TASK_AUTHORITY_DSN": ""}
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    state = fixtures.monitor_state()
    state.update(project_root=str(project), deadline=time() + 300)
    state["settings"].update(target="fixture", monitor_kind="slurm", workdirs=[], job_ids=["127", "123_5"])
    tool = "chem_compute_background_monitor"
    args = dict(project_root=str(project), monitor_id=state["monitor_id"])
    directory = background._monitor_directory(args, state["monitor_id"])
    directory.mkdir(parents=True)

    def sample(member):
        def execute(*, tool_id, **kwargs):
            if "scontrol" in tool_id:
                if member is not None:
                    return dict(status="failed", exit_code=1, stdout="", stderr="Invalid job id specified")
                index = "4" if tool_id.endswith(":127") else "5"
                body = scontrol_row("127" if index == "4" else "128", "RUNNING", array_job_id="123", array_task_id=index)
            else:
                body = "\n".join([SACCT_HEADER, sacct_row(member, "COMPLETED", raw_job_id="127"),
                                  sacct_row("123_5", "COMPLETED", raw_job_id="128")])
            return dict(status="completed", exit_code=0, stdout=body)
        return lambda options: remote_slurm_monitor.remote_slurm_monitor_snapshot({**options, "_executor": execute})

    background.monitor_tick(directory, state, sample(None))
    assert state["last_summary"]["job_states"] == {"127": "RUNNING", "123_5": "RUNNING"}
    def disconnect(_):
        raise TimeoutError

    background.monitor_tick(directory, state, disconnect)
    background._atomic_json(directory / "state.json", state)
    state = background._read_state(directory)
    background.monitor_tick(directory, state, sample("123_6"))
    assert state["terminal_jobs"] == {"123_5": "COMPLETED"}
    background.monitor_tick(directory, state, sample("123_4"))
    assert state["terminal_jobs"] == {"127": "COMPLETED", "123_5": "COMPLETED"}
    assert state["completion_reason"] == "all_jobs_terminal"
    background._atomic_json(directory / "state.json", state)
    background._atomic_json(directory / "process.json", {"pid": os.getpid()})
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        events = call_mcp_tool(server, tool, dict(args, action="events"), 2)["events"]
        terminal = [e for e in events if e["event_type"] == "terminal"]
        assert sorted(e["details"]["job_id"] for e in terminal) == ["123_5", "127"]
        event = next(e for e in terminal if e["details"]["job_id"] == "127")
        replay = call_mcp_tool(server, tool, dict(args, action="snapshot", event_id=event["event_id"]), 3)
        row = replay["snapshot"]["jobs"]["lookup_by_job"]["127"]
        assert (row["ArrayJobId"], row["ArrayTaskId"], row["JobIdRaw"]) == ("123", "4", "127")
        assert not replay["can_promote_to_success"]


@pytest.mark.parametrize("conflict", [
    {"SchedulerJobId": "129"}, {"SchedulerJobId": None}, {"JobIdRaw": "129"}, {"JobId": "129"},
    {"ArrayJobId": "127"}, {"JobID": "123_5"}, {"ArrayTaskId": "1-4"},
])
def test_numeric_member_requires_unambiguous_scheduler_alias(tmp_path, conflict):
    state = fixtures.monitor_state()
    state["settings"].update(monitor_kind="slurm", workdirs=[], job_ids=["127"])
    row = dict(JobId="127", ArrayJobId="123", ArrayTaskId="4", SchedulerJobId="127", JobState="COMPLETED")
    row.update(conflict)
    background.monitor_tick(tmp_path, state, lambda _: {
        "status": "completed", "jobs": {"lookup_by_job": {"127": row}},
    })
    assert not state["terminal_jobs"]
    assert not state.get("slurm_array_members")
    assert not any(e["event_type"] == "terminal" for e in background._load_events(tmp_path))


def test_batch_tick_reads_history_once_and_sees_new_acknowledgements(tmp_path, monkeypatch):
    import monitor_storage
    from project_monitor_delivery import acknowledge_events

    directory = tmp_path / "background-monitors" / "monitor.test"
    directory.mkdir(parents=True)
    state = fixtures.monitor_state()
    ids = list(map(str, range(311, 360)))
    state["settings"].update(monitor_kind="slurm", workdirs=[], job_ids=ids)
    old = dict(event_id="old", event_type="progress", handled=True, dedupe_key="old",
               notification=dict(ever_suppressed=True, eligible=False))
    (directory / "events.jsonl").write_text(json.dumps(old) + "\n")
    rows = monitor_storage.rows
    scans = []
    calls = []

    def counted(path, component, **kwargs):
        if component in ("event:", "notification:") and kwargs.get("event_ids") is None:
            scans.append(component)
        return rows(path, component, **kwargs)

    def provider(arguments):
        calls.append(arguments["job_ids"])
        lookup = {key: dict(JobId=key, JobState="RUNNING" if index else "FAILED",
                            WorkDir=f"/calc/{key}") for index, key in enumerate(ids)}
        return dict(status="completed", jobs=dict(lookup_by_job=lookup), sources=[],
                    transport_receipt=dict(status="completed"))

    monkeypatch.setattr(monitor_storage, "rows", counted)
    for expected in ("event_ready", "monitoring"):
        scans.clear()
        background.monitor_tick(directory, state, provider)
        assert scans == ["event:", "notification:"]
        assert state["status"] == expected and state["suppressed_event_count"] == 1
        terminal, = [event for event in background._load_events(directory) if event["event_type"] == "terminal"]
        assert terminal["details"]["job_id"] == ids[0]
        if expected == "event_ready":
            acknowledge_events(directory, state, [terminal["event_id"]])
        else:
            assert terminal["handled"]
    assert calls == [ids, ids]


def test_skill_monitor_live_queue_blocks_stale_accounting_terminal(tmp_path, monkeypatch):
    from servers.remote_monitor_snapshot import remote_vasp_monitor_snapshot
    from test_project_mcp_remote import monitor_snapshot_frame as frame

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
    state["settings"].update(monitor_kind="vasp", workdirs=[])
    args = skill_example("chem-real-compute-orchestration", tool, case="inspect_interruption")
    args.update(project_root=str(project), monitor_id=state["monitor_id"])
    directory = background._monitor_directory(args, state["monitor_id"])
    directory.mkdir(parents=True)
    background._atomic_json(directory / "process.json", {"pid": os.getpid()})

    def observe(queue, accounting):
        return remote_vasp_monitor_snapshot({
            "target": "default", "job_ids": ["41544"],
            "fixture_stdout": (
                frame(source="queue", payload=queue)
                + frame(source="nodes", status="not_applicable")
                + frame(source="partitions", status="not_applicable")
                + frame(source="scontrol", key="41544", status="missing")
                + frame(source="sacct", key="41544", payload=accounting)
            ),
        })

    live = "41544|test|vasp|user|RUNNING|01:00|1|cn5|/work/run"
    header = "JobID|JobName|State|ExitCode|NodeList|WorkDir|Start|Submit\n"
    history = header + "41544|vasp|FAILED|1:0|cn5|/work/run|2025-01-02T01:00:00|2025-01-02T00:00:00"
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        for i, table in enumerate((header, history), 2):
            background.monitor_tick(directory, state, lambda _, table=table: observe(live, table))
            background._atomic_json(directory / "state.json", state)
            result = call_mcp_tool(server, tool, args, i)
            assert result["monitor"]["last_summary"]["queue"]["jobs"][0]["state"] == "RUNNING"
            assert not result["monitor"]["terminal_jobs"]
            assert not any(e["event_type"] == "terminal" for e in result["recent_events"])
        args.update(action="snapshot", snapshot_ref=result["latest_snapshot_ref"])
        jobs = call_mcp_tool(server, tool, args, 4)["snapshot"]["jobs"]
        assert jobs["lookup_by_job"]["41544"] is None
        assert jobs["accounting_by_job"]["41544"]["reconciliation_required"]
        assert jobs["errors_by_job"]["41544"]["retryable"]
    background.monitor_tick(directory, state, lambda _: observe("", history))
    assert state["terminal_jobs"] == {"41544": "FAILED"}
