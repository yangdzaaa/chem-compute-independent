"""Source MCP and a local-only transport. No SSH client or scheduler is invoked."""

import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest
from _mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    mcp_notification,
    mcp_request,
    skill_example,
    start_mcp_server,
)
from jsonschema import validate
from test_project_background import background, monitor_state
from test_project_background import monitor_context as monitor_context
from test_project_local_native import (
    COLLECT,
    MONITOR,
    PREPARE,
    RECONCILE,
    SUBMIT,
    _discover,
    _wait_for,
)

SKILL = "chem-real-compute-orchestration"
TARGET = "fixture.invalid"
REMOTE = "/scratch/project"

_CLIENT = r"""
import datetime, hashlib, os, shlex, subprocess, sys, time
from pathlib import Path
home = Path(os.environ["CHEM_TEST_LIFECYCLE"])
path = (home / "directory").read_text()
phase = (home / "phase").read_text()
args = sys.argv[1:]

def mark(step):
    with (home / "trace").open("a") as f:
        print(phase, step, file=f)

def lost():
    print("Connection reset by fixture peer port 22", file=sys.stderr)
    raise SystemExit(255)

if Path(sys.argv[0]).name == "scp":
    mark("unexpected unconfigured scp")
    sys.exit(91)
if Path(sys.argv[0]).name == "selected-scp":
    assert args[0] == "--"
    if phase == "slow":
        mark("copy")
        time.sleep(0.7)
    for item in args[1:-1]:
        parent, name = item.rsplit("/", 1)
        assert parent == "fixture.invalid:" + path and name in {"water.out", "stdout"}
        mark("download-" + name)
        dest = Path(args[-1])
        assert dest.resolve().is_relative_to(home / "evidence")
        if dest.is_dir():
            dest /= name
        if phase == "partial" and name == "stdout":
            lost()
        dest.write_bytes((home / "outputs" / name).read_bytes())
        if phase == "race" and name == "stdout":
            (home / "outputs" / name).write_bytes(b"x" * dest.stat().st_size)
    sys.exit()

assert Path(sys.argv[0]).name == "ssh" and args[-2] == "fixture.invalid"
cmd = args[-1]
if cmd == "bash -s":
    cmd = sys.stdin.read()
if cmd == "id -un":
    mark("owner")
    print("fixture")
elif "__CHEM_INPUT__" in cmd:
    mark("stage")
    data = (home / "project" / "water.inp").read_bytes()
    print("__CHEM_INPUT__", "water.inp", len(data), hashlib.sha256(data).hexdigest(), sep="\t")
    if phase == "stage_lost":
        lost()
    if phase == "stage_resume":
        print("__CHEM_INPUT_REUSED__ 1")
elif "sbatch_args=" in cmd:
    mark("dispatch")
    assert path in cmd
    (home / "stamp").write_text(datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%S"))
    if (home / "pause").exists():
        for _ in range(500):
            if not (home / "pause").exists():
                break
            time.sleep(0.02)
        mark("released")
    lost()
elif "LOCK_JOB=" in cmd:
    mark("reconcile")
    assert path in cmd
    print(f"WORKDIR={path}\nACCOUNT_USER=fixture\nLOCK_JOB=123")
    if phase == "lost":
        lost()
    stamp = (home / "stamp").read_text()
    if phase == "same_number_old_job":
        stamp = "2001-01-01T00:00:00"
    print(f"123|{path}|{stamp}")
elif "scontrol" in cmd:
    mark("observe")
    stamp = (home / "stamp").read_text()
    owner = "another" if phase == "mismatch" else "fixture"
    state = "RUNNING" if phase == "initial" else "COMPLETED"
    print(f"JobId=123 JobState={state} ExitCode=0:0 WorkDir={path} UserId={owner}(123) SubmitTime={stamp}")
    if phase == "offline":
        lost()
elif "sacct" in cmd:
    mark("accounting")
    lost()
elif "remote-artifact-manifest" in cmd:
    mark("manifest")
    if phase == "slow":
        time.sleep(0.6)
    assert path in cmd
    line = shlex.split(cmd)[-1].splitlines()[-1]
    prog = shlex.split(line)
    assert prog[0] == "python3" and "-c" in prog
    sys.exit(subprocess.run([sys.executable, *prog[1:]], cwd=home / "outputs").returncode)
else:
    mark("unexpected: " + cmd[:70])
    sys.exit(90)
"""


@pytest.fixture
def transport(tmp_path):
    home = tmp_path.resolve()
    for directory in ("project", "evidence", "outputs"):
        (home / directory).mkdir()
    (home / "project" / "water.inp").write_text(
        "! HF STO-3G SP\n%maxcore 64\n* xyz 0 1\nO 0 0 0\nH 0 0 0.95\nH 0.9 0 -0.3\n*\n"
    )
    for name in ("water.out", "stdout"):
        (home / "outputs" / name).write_bytes((name + " transport fixture\n").encode())
    (home / "trace").touch()
    (home / "phase").write_text("lost")
    (home / "directory").write_text("")
    client = home / "client"
    client.write_text(f"#!{sys.executable}\n" + _CLIENT)
    client.chmod(0o700)
    env = {
        "CHEM_TEST_LIFECYCLE": str(home), "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
        "CHEM_COMPUTE_PROJECT_ROOT": str(home / "project"),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(home / "evidence"),
        "CHEM_COMPUTE_EXECUTION_MODE": "assist",
        "PATH": str(home) + os.pathsep + os.environ["PATH"],
    }
    for name in ("ssh", "scp", "sftp"):
        (home / name).symlink_to(client)
        env["CHEM_COMPUTE_COMMAND_" + name.upper()] = str(home / name)
    (home / "selected-scp").symlink_to(client)
    env["CHEM_COMPUTE_COMMAND_SCP"] = str(home / "selected-scp")
    return home, env


def _call(server):
    initialize_mcp(server)
    schemas = _discover(server, [PREPARE, SUBMIT, RECONCILE, MONITOR, COLLECT])

    def call(name, args, seq):
        validate(args, schemas[name])
        return call_mcp_tool(server, name, args, seq)

    return call


@pytest.mark.skipif(os.name != "posix", reason="POSIX local executable fixture")
@pytest.mark.parametrize("interrupt", ["client", "transport", "stage"])
def test_interrupted_submit_monitor_and_collection(transport, interrupt):
    home, env = transport
    project = env["CHEM_COMPUTE_PROJECT_ROOT"]
    key = {"task_id": "water-test", "execute": True, "receipt_detail": "full"}
    location = {"target": TARGET, "remote_root": REMOTE, "project_root": project}
    trace = home / "trace"
    phase = home / "phase"
    with start_mcp_server("compute", env_overrides=env) as server:
        call = _call(server)
        query = dict(server="authorization", tool="authorization_create_project_lease")
        schema = call_mcp_tool(server, "chem_compute_list_tools", {**query, "detail": "full"}, 4)
        scope = dict(**location, engines=["orca"], allowed_operations=["prepare", "submit"],
                     resource_budget="nodes<=1; ntasks<=1; max_mem=256M", walltime_budget="00:02:00", ttl_seconds=600)
        validate(scope, schema["tools"][0]["inputSchema"])
        receipt = call_mcp_tool(server, "chem_compute_call_tool", {**query, "arguments": scope}, 5)
        assert receipt["result"]["status"] == "ok", receipt
        request = dict(**key, **location, engine="orca", backend="remote",
                       remote_workdir=REMOTE + "/calculations/water_test",
                       project_lease_path=receipt["result"]["lease_path"])
        prepared = call(PREPARE, dict(**request, input_path="water.inp", task_family="single_point",
                        resources=dict(nodes=1, ntasks=1, partition="cpu", mem="256M", walltime="00:01:00")), 6)
        assert prepared["status"] == "prepared", prepared
        (home / "directory").write_text(request["remote_workdir"])
        if interrupt == "stage":
            lease_path = Path(receipt["result"]["lease_path"])
            assert lease_path.resolve().is_relative_to(home / "evidence")
            original = lease_path.read_bytes()
            try:
                lease_path.write_bytes(original + b"target: other\n")
                damaged = call(SUBMIT, request, 16)
                assert damaged["status"] == "blocked" and not damaged.get("submit_executed"), damaged
                assert "stage" not in trace.read_text() and "dispatch" not in trace.read_text()
            finally:
                lease_path.write_bytes(original)
            phase.write_text("stage_lost")
            interrupted = call(SUBMIT, request, 17)
            assert interrupted["status"] == "blocked", interrupted
            assert "remote_input_staging_not_verified" in interrupted["blockers"]
            assert "dispatch" not in trace.read_text() and not interrupted.get("submit_executed")
            phase.write_text("stage_resume")
        if interrupt == "client":
            pause = home / "pause"
            pause.touch()
            try:
                mcp_notification(server, {"jsonrpc": "2.0", "id": 7, "method": "tools/call",
                                          "params": {"name": SUBMIT, "arguments": request}})
                _wait_for((home / "stamp").exists)
                server.kill()
                server.wait(timeout=10)
            finally:
                pause.unlink()
            _wait_for(lambda: "released" in trace.read_text())
        else:
            submitted = call(SUBMIT, request, 7)
            assert submitted.get("submission_uncertain") and not submitted["retry_permitted"], submitted
            phase.write_text("lost")
    with start_mcp_server("compute", env_overrides=env) as server:
        call = _call(server)
        example = skill_example(SKILL, RECONCILE, case="scheduler_receipt")
        example.update(task_id=key["task_id"])
        pending = call(RECONCILE, example, 4)
        assert pending["submission_uncertain"] and pending["next_action"] == "reconcile", pending
        if interrupt == "stage":
            assert trace.read_text().count(" stage\n") == 2
            phase.write_text("same_number_old_job")
            stale = call(RECONCILE, example, 15)
            assert stale["status"] == "blocked" and stale["submission_uncertain"], stale
            assert stale["next_action"] == "reconcile" and not stale.get("scheduler_terminal_confirmed")
        phase.write_text("recover")
        recovered = call(RECONCILE, example, 5)
        assert recovered["matching_active_job_ids"] == ["123"], (recovered, trace.read_text())
        assert recovered["persistence_status"] == "saved"
        phase.write_text("offline")
        monitor = skill_example(SKILL, MONITOR, case="one_shot_non_vasp_monitor")
        monitor.update(**example, project_root=project, include_logs=False, include_progress=False)
        failed = call(MONITOR, monitor, 6)
        assert failed["status"] == "unknown" and not failed["scheduler_terminal_confirmed"], failed
        assert failed["job_ids"] == ["123"] and not failed["submission_uncertain"]
        phase.write_text("mismatch")
        conflict = call(COLLECT, key, 7)
        assert conflict["status"] == "blocked" and "download-" not in trace.read_text(), conflict
        if interrupt == "transport":
            phase.write_text("slow")
            timed = call(COLLECT, dict(key, timeout_seconds=1), 12)
            assert timed["status"] == "blocked", (timed, trace.read_text())
            assert trace.read_text().count("slow manifest") <= 1
            assert not (Path(prepared["workdir"]) / "water.out").exists()
        phase.write_text("partial")
        partial = call(COLLECT, key, 8)
        assert partial["status"] == "partial", (partial, trace.read_text())
        assert list(partial["output_identity"]) == ["water.out"]
        assert partial["next_action"] == "collect"
        tasks = "chem_compute_project_tasks"
        card = call_mcp_tool(server, tasks, {"task_id": key["task_id"]}, 13)["task"]
        assert card["next_action"] == "collect" and "next_call" not in card, card
        pending_file = home / "outputs" / "stdout"
        saved = pending_file.read_bytes()
        pending_file.unlink()
        missing = call(COLLECT, key, 9)
        assert missing["status"] == "blocked" and missing["next_action"] == "collect", missing
        pending_file.write_bytes(saved)
        if interrupt == "client":
            # Identical filename and length must not hide a new remote generation.
            original = home / "outputs" / "water.out"
            local = Path(prepared["workdir"]) / original.name
            verified = original.read_bytes()
            original.write_bytes(b"x" * len(verified))
            phase.write_text("conflict")
            changed = call(COLLECT, key, 16)
            assert "collected_output_conflict:water.out" in changed["blockers"], changed
            assert local.read_bytes() == verified and "conflict download-" not in trace.read_text()
            original.write_bytes(verified)
            phase.write_text("race")
            race = call(COLLECT, key, 17)
            assert "remote_outputs_changed_during_collection" in race["blockers"], race
            assert not (local.parent / "stdout").exists() and local.read_bytes() == verified
            assert pending_file.read_bytes() == b"x" * len(saved)
        for seq in (10, 11):
            observed = call(MONITOR, monitor, seq)
            assert observed["monitor"]["collection"] == {"status": "partial", "output_identity_bound": True}
            assert observed["next_action"] == "collect"
    with start_mcp_server("compute", env_overrides=env) as server:
        call = _call(server)
        phase.write_text("finish")
        complete = call(COLLECT, key, 4)
        assert complete["status"] == "collected", complete
        assert complete["collection_status"] == "completed" and complete["integrity_passed"]
        observed = call(MONITOR, monitor, 5)
        assert observed["monitor"]["collection"]["status"] == "collected"
        assert observed["next_action"] == "analyze"
        card = call_mcp_tool(server, tasks, {"task_id": key["task_id"]}, 14)["task"]
        assert card["next_action"] == "analyze", card
        assert not complete["scientific_qualification_passed"]
        for name in ("water.out", "stdout"):
            expected = (home / "outputs" / name).read_bytes()
            assert (Path(prepared["workdir"]) / name).read_bytes() == expected
            assert complete["output_identity"][name]["sha256"] == hashlib.sha256(expected).hexdigest()
        assert trace.read_text().count("dispatch") == 1
        assert trace.read_text().count("download-water.out") == 1
        assert trace.read_text().count("finish download-stdout") == 1
        assert "unexpected" not in trace.read_text()


@pytest.mark.parametrize(("overrides", "error"), [
    ({"project_root": "/unrelated"}, "monitor_renewal_binding_mismatch"),
    ({"max_seconds": True}, "monitor_max_seconds_out_of_range"),
    ({"max_seconds": 119}, "monitor_max_seconds_out_of_range"),
    ({"max_seconds": 604801}, "monitor_max_seconds_out_of_range"),
    ({"target": "different.invalid"}, "monitor_renewal_only_accepts_max_seconds"),
])
def test_invalid_renewal_keeps_expired_record(monitor_context, monkeypatch, overrides, error):
    project, _ = monitor_context
    state = monitor_state()
    state["settings"]["poll_seconds"] = 120
    state.update(status="expired", task_complete=False, completion_reason="deadline_reached",
                 deadline=time.time() - 60, project_root=str(project.resolve()))
    args = dict(project_root=state["project_root"], monitor_id=state["monitor_id"],
                action="recover", max_seconds=3600)
    directory = background._monitor_directory(args, state["monitor_id"])
    directory.mkdir(parents=True)
    background._atomic_json(directory / "state.json", state)
    monkeypatch.setattr("project_monitor_control._spawn_worker", lambda _: pytest.fail("unexpected renewal"))
    with pytest.raises(ValueError, match=error):
        background.background_monitor_control({**args, **overrides})
    assert background._read_state(directory) == state


@pytest.mark.skipif(os.name != "posix", reason="POSIX detached worker process fixture")
@pytest.mark.parametrize("notice_failed", [False, True])
def test_expired_observer_extends_only_its_observation_window(transport, monkeypatch, notice_failed):
    home, env = transport
    env["CODEX_APP_RUNTIME_CLI_PATH"] = str(home / "client")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    project = env["CHEM_COMPUTE_PROJECT_ROOT"]
    tool = "chem_compute_background_monitor"
    state = monitor_state()
    status = skill_example(SKILL, tool, case="inspect_interruption")
    status.update(project_root=project, monitor_id=state["monitor_id"])
    day = 86400
    end = time.time() - 120
    wake_on = ["monitor_completed"] if notice_failed else []
    settings = background._validated_start({
        "target": TARGET, "monitor_kind": "slurm", "job_ids": ["123"], "poll_seconds": 60,
        "max_seconds": 3 * day, "codex_thread_id": "thread.fixture", "wake_on": wake_on, "delivery_mode": "queue",
    })
    state.update(
        settings=settings, project_root=project, deadline=end,
        source_sha256=background._source_fingerprint(), notification_policy_version=1,
        settings_revision=0, codex_wakeup={"enabled": True, "thread_id": "thread.fixture",
            "cli_path": env["CODEX_APP_RUNTIME_CLI_PATH"], "wake_on": wake_on},
    )
    directory = background._monitor_directory(status, state["monitor_id"])
    directory.mkdir(parents=True)
    (home / "stamp").write_text("2026-01-01T00:00:01")
    (home / "directory").write_text(REMOTE + "/calculations/water_test")
    phase = home / "phase"
    trace = home / "trace"
    background._atomic_json(directory / "state.json", state)

    def snapshot(args):
        result = background._snapshot_provider(args)
        result["observed_at"] = datetime.fromtimestamp(when, UTC).isoformat()
        return result

    monkeypatch.setattr("project_monitor_delivery._queue", lambda *_: {"status": "failed"})
    # Advance the injected poll clock, retaining real snapshots, state and events.
    for index, step in enumerate(("initial", "offline", "initial", "expired")):
        phase.write_text(step)
        when = end - (3 - index) * day
        state = background.monitor_tick(directory, background._read_state(directory), snapshot, now=when)
        background._save_worker_state(directory, state)
        if step == "initial":
            assert state["last_summary"]["job_states"] == {"123": "RUNNING"}
            assert not state["consecutive_observation_failures"]
            last_valid = state["last_valid_sampled_at"]
        elif step == "offline":
            assert state["consecutive_observation_failures"] == 1
            assert state["last_valid_sampled_at"] == last_valid and not state.get("terminal_jobs")
    if notice_failed:
        for _ in range(2):
            state = background.monitor_tick(directory, state, snapshot, now=end + 1)
            background._save_worker_state(directory, state)
        assert state["failed_attempt_count"] == 3
    status_before = "delivery_failed" if notice_failed else "expired"
    assert state["status"] == status_before and not state["task_complete"] and state["poll_count"] == 3
    assert "expired observe" not in trace.read_text()
    events = background._load_events(directory)
    assert sum(event["details"].get("reason") == "deadline_reached" for event in events) == 1, events
    saved = [e["event_id"] for e in events]
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        schema = _discover(server, [tool])[tool]

        def recover(seq, **options):
            args = dict(status, action="recover", **options)
            validate(args, schema)
            return call_mcp_tool(server, tool, args, seq)

        assert call_mcp_tool(server, tool, status, 4)["monitor"]["status"] == status_before
        assert recover(5)["status"] == "not_recoverable"
        assert recover(6, max_seconds=day, job_ids=["999"])["status"] != "recovered"
        assert background._read_state(directory)["deadline"] == end
        phase.write_text("reconnect")
        try:
            before = time.time()
            renewal = skill_example("chem-real-compute-orchestration", tool, case="renew_expired_observation")
            assert renewal["action"] == "recover" and renewal["max_seconds"] == day
            resumed = recover(7, max_seconds=renewal["max_seconds"])
            assert resumed["status"] == "recovered", resumed
            assert resumed["monitor_id"] == state["monitor_id"] and not resumed["remote_job_changed"]
            _wait_for(lambda: background._read_state(directory)["status"] == "completed")
            current = call_mcp_tool(server, tool, status, 8)["monitor"]
            assert current["failed_attempt_count"] == (3 if notice_failed else 0)
            assert current["terminal_jobs"] == {"123": "COMPLETED"} and current["recovery_count"] == 1
            assert before + day <= current["deadline"] <= time.time() + day
            assert current["poll_count"] == 4 and current["wake_count"] == 0
            assert current["settings"] == dict(settings, max_seconds=day)
            assert recover(9, max_seconds=day)["status"] == "not_recoverable"
            events = background._load_events(directory)
            assert [event["event_id"] for event in events[:len(saved)]] == saved
            assert sum(e["event_type"] == "terminal" for e in events) == 1
            assert trace.read_text().count("reconnect observe") == 1
            assert "dispatch" not in trace.read_text()
        finally:
            if background._read_state(directory)["status"] in {"monitoring", "running", "starting"}:
                call_mcp_tool(server, tool, dict(status, action="stop"), 10)


@pytest.mark.skipif(os.name != "posix", reason="POSIX detached worker process fixture")
def test_bound_worker_switches_delivery_in_place_on_stdio(transport, monkeypatch):
    home, env = transport
    env["CODEX_APP_RUNTIME_CLI_PATH"] = str(home / "client")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    (home / "stamp").write_text("2026-01-01T00:00:01")
    (home / "directory").write_text(REMOTE + "/calculations/water_test")
    (home / "phase").write_text("initial")
    tool = "chem_compute_background_monitor"
    project = env["CHEM_COMPUTE_PROJECT_ROOT"]
    with start_mcp_server("compute", env_overrides={**env, "CHEM_COMPUTE_PROJECT_ROOT": ""}) as server:
        initialize_mcp(server)
        schema = _discover(server, [tool])[tool]

        def call(seq, args, owner="thread.fixture"):
            validate(args, schema)
            response = mcp_request(server, {
                "jsonrpc": "2.0", "id": seq, "method": "tools/call",
                "params": {"name": tool, "arguments": args, "_meta": {"threadId": owner}},
            })
            return json.loads(response["result"]["content"][0]["text"])

        started = call(11, dict(
            action="start", target=TARGET, project_root=project, monitor_kind="slurm", job_ids=["123"],
            max_seconds=60, poll_seconds=15, wake_on=[],
        ))
        assert started["status"] == "started" and started["delivery_mode"] == "auto"
        monitor_id = started["monitor_id"]
        directory = Path(started["monitor_dir"])
        key = dict(project_root=project, monitor_id=monitor_id)
        try:
            _wait_for(lambda: background._read_state(directory)["poll_count"] >= 1)
            status = dict(key, action="status")
            before = call(12, status)
            update = skill_example(SKILL, tool, case="update_delivery_mode")
            update.update(key)
            refused = call(13, update, owner="another")
            assert "monitor_update_thread_mismatch" in refused["blockers"]
            receipt = call(14, update)
            assert receipt["status"] == "updated" and receipt["delivery_mode"] == "direct"
            _wait_for(lambda: background._read_state(directory)["poll_count"] >= 2)
            after = call(15, status)
            assert before["worker_heartbeat"]["pid"] == after["worker_heartbeat"]["pid"] == started["pid"]
            assert after["monitor"]["settings"] == dict(before["monitor"]["settings"], delivery_mode="direct")
            assert after["monitor"]["deadline"] == before["monitor"]["deadline"]
            assert after["monitor"]["sdk_resume_binding"]["thread_id"] == "thread.fixture"
            (home / "phase").write_text("reconnect")
            update.pop("project_root")
            assert call(16, dict(update, delivery_mode="queue"))["delivery_mode"] == "queue"
            _wait_for(lambda: background._read_state(directory)["status"] == "completed")
            final = call(17, status)["monitor"]
            assert final["delivery_mode"] == "queue" and final["wake_count"] == 0
            assert final["terminal_jobs"] == {"123": "COMPLETED"}
            assert "dispatch" not in (home / "trace").read_text()
        finally:
            if background._read_state(directory)["status"] in {"starting", "monitoring", "running"}:
                call(18, dict(key, action="stop"))
                _wait_for(lambda: background._read_state(directory)["status"] == "stopped")


@pytest.mark.skipif(os.name != "posix", reason="POSIX detached worker process fixture")
def test_interrupted_live_observer_resumes_once_and_preserves_terminal_evidence(transport, monkeypatch):
    home, env = transport
    env["CODEX_APP_RUNTIME_CLI_PATH"] = str(home / "client")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    tool = "chem_compute_background_monitor"
    state = monitor_state()
    project = env["CHEM_COMPUTE_PROJECT_ROOT"]
    status = skill_example(SKILL, tool, case="inspect_interruption")
    status.update(project_root=project, monitor_id=state["monitor_id"])
    settings = background._validated_start({
        "target": TARGET, "monitor_kind": "slurm", "job_ids": ["123"], "poll_seconds": 15,
        "max_seconds": 60, "codex_thread_id": "thread.fixture", "wake_on": [],
    })
    state.update(
        settings=settings, deadline=time.time() + 60, project_root=project,
        source_sha256=background._source_fingerprint(), settings_revision=0, notification_policy_version=1,
        codex_wakeup={"enabled": True, "thread_id": "thread.fixture",
                      "cli_path": env["CODEX_APP_RUNTIME_CLI_PATH"], "wake_on": []},
    )
    directory = background._monitor_directory(status, state["monitor_id"])
    directory.mkdir(parents=True)
    (home / "stamp").write_text("2026-01-01T00:00:01")
    (home / "directory").write_text(REMOTE + "/calculations/water_test")
    (home / "phase").write_text("initial")
    background._atomic_json(directory / "state.json", state)
    with subprocess.Popen(
        [sys.executable, str(Path(background.__file__).resolve()), str(directory)],
        cwd=directory, stdin=subprocess.DEVNULL,
    ) as worker:
        try:
            background._atomic_json(directory / "process.json", {"pid": worker.pid})
            _wait_for(lambda: background._read_state(directory).get("poll_count"))
            before = background._read_state(directory)
            assert before["last_summary"]["job_states"] == {"123": "RUNNING"}, before
        finally:
            worker.kill()
            worker.wait(timeout=10)
    (home / "phase").write_text("reconnect")
    with start_mcp_server("compute", env_overrides=env) as server:
        try:
            initialize_mcp(server)
            schema = _discover(server, [tool])[tool]
            validate(status, schema)
            _wait_for(lambda: background._read_state(directory).get("poll_count") == 2)
            result = call_mcp_tool(server, tool, status, 4)
            current = result["monitor"]
            assert current["status"] == "completed", current
            assert current["recovery_count"] == 1 and current["wake_count"] == 0
            assert current["terminal_jobs"] == {"123": "COMPLETED"}
            terminal = [e for e in result["recent_events"] if e["event_type"] == "terminal"]
            assert len(terminal) == 1 and not terminal[0]["details"]["scientific_success"]
            request = dict(status, action="snapshot", snapshot_ref=terminal[0]["snapshot_ref"])
            validate(request, schema)
            snapshot = call_mcp_tool(server, tool, request, 5)
            assert snapshot["snapshot_sha256"] == current["last_snapshot_sha256"]
            assert snapshot["snapshot_sha256"] != before["last_snapshot_sha256"]
            replay = call_mcp_tool(server, tool, dict(status, action="recover"), 6)
            assert replay["status"] == "not_recoverable"
            assert (home / "trace").read_text().count(" observe") == 2
        finally:
            if background._read_state(directory)["status"] not in {"completed", "failed"}:
                call_mcp_tool(server, tool, dict(status, action="stop"), 7)
