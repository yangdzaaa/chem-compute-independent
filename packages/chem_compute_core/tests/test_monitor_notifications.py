from __future__ import annotations

import hashlib
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))

import project_background as background
import test_project_background as background_fixtures
import test_project_scheduler_receipts as receipts
from test_project_background import monitor_state, snapshot, start_arguments

monitor_context = background_fixtures.monitor_context
task_postgres = receipts.task_postgres


@pytest.mark.parametrize("postgres", [False, True])
def test_stdio_recovers_expired_monitor_and_acknowledges_once(tmp_path, monkeypatch, request, postgres):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    if postgres:
        request.getfixturevalue("task_postgres")
    project = tmp_path / "project"
    evidence = tmp_path / "evidence"
    project.mkdir()
    evidence.mkdir()
    env = {
        "CHEM_COMPUTE_PROJECT_ROOT": str(project),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
        "CODEX_APP_RUNTIME_CLI_PATH": sys.executable,
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": os.environ["CHEM_COMPUTE_TASK_AUTHORITY_DSN"] if postgres else "",
        "CHEM_COMPUTE_TASK_AUTHORITY_SCHEMA": os.environ["CHEM_COMPUTE_TASK_AUTHORITY_SCHEMA"] if postgres else "",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    tool = "chem_compute_background_monitor"
    args = skill_example("chem-real-compute-orchestration", tool, case="update_slurm_poll")
    args.update(project_root=str(project))
    state = monitor_state()
    state.update(
        deadline=time.time() - 60, project_root=str(project),
        source_sha256=background._source_fingerprint(), settings_revision=0, notification_policy_version=1,
        settings=background._validated_start({
            "target": "default", "monitor_kind": "slurm", "job_ids": ["100_0"],
            "codex_thread_id": "thread.test", "wake_on": [],
        }),
        codex_wakeup={"enabled": True, "thread_id": "thread.test", "cli_path": sys.executable, "wake_on": []},
    )
    directory = background._monitor_directory(args, state["monitor_id"])
    directory.mkdir(parents=True)
    background._atomic_json(directory / "state.json", state)
    background._atomic_json(directory / "process.json", {"pid": os.getpid()})
    # Simulate the live legacy PID record. The replacement worker's deadline
    # has already expired, so it can never poll a real site or send a wakeup.
    with start_mcp_server("compute", env_overrides=env) as process:
        background._atomic_json(directory / "process.json", {"pid": process.pid})
        initialize_mcp(process)
        result = call_mcp_tool(process, tool, args, 2)
        assert result["status"] == "updated", result
        assert background._read_state(directory)["settings"]["poll_seconds"] == 45
        check = skill_example("chem-real-compute-orchestration", tool, case="inspect_interruption")
        check.update(project_root=str(project), monitor_id="absent")
        missing = call_mcp_tool(process, tool, check, 3)
        assert missing["blockers"] == ["monitor_not_found"]
        assert missing["monitor_authority"] == ("postgresql" if postgres else "sqlite")
        assert missing["next_action"] == "check_project_evidence_and_authority"
    base = {"project_root": str(project), "monitor_id": state["monitor_id"]}
    with (start_mcp_server("compute", env_overrides=env) as process,
          start_mcp_server("compute", env_overrides=env) as peer):
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(initialize_mcp, (process, peer)))
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            latest = background._read_state(directory)
            if latest["status"] in {"expired", "failed"}:
                break
            time.sleep(0.1)
        assert latest["status"] == "expired", latest
        assert latest["recovery_count"] == 1
        assert not latest["task_complete"] and not latest["poll_count"]
        pending = {**base, "action": "events", "unhandled_only": True}
        events = call_mcp_tool(process, tool, pending, 2)["events"]
        assert len(events) == 1
        ack = {**base, "action": "acknowledge", "event_ids": [events[0]["event_id"]]}
        for server in (peer, process):
            assert call_mcp_tool(server, tool, ack, 3)["status"] == "acknowledged"
        assert call_mcp_tool(process, tool, pending, 5)["events"] == []


def test_array_poll_stores_one_snapshot_and_reads_history_once_for_append(tmp_path, monkeypatch):
    import monitor_storage

    writes, scans = [], []
    write, rows = monitor_storage.write, monitor_storage.rows

    def record_write(directory, component, *args, **kwargs):
        if component.startswith("snapshot-"):
            writes.append(component)
        return write(directory, component, *args, **kwargs)

    def record_scan(directory, component, **kwargs):
        if component == "event:":
            scans.append(component)
        return rows(directory, component, **kwargs)

    monkeypatch.setattr(monitor_storage, "write", record_write)
    monkeypatch.setattr(monitor_storage, "rows", record_scan)
    ids = [f"41544_{i}" for i in range(32)]
    state = monitor_state()
    state["settings"].update(monitor_kind="slurm", job_ids=ids, workdirs=[])
    observed = snapshot()
    observed["progress"] = []
    observed["jobs"]["lookup_by_job"] = {
        key: {"JobId": key, "JobState": "COMPLETED"} for key in ids
    }
    background.monitor_tick(tmp_path, state, lambda _: observed)
    assert len(writes) == 1
    assert len(scans) <= 4
    events = background._load_events(tmp_path)
    assert {event["details"]["job_id"] for event in events} == set(ids)
    assert len({event["snapshot_ref"] for event in events}) == 1


def test_late_worker_keeps_completed_state(tmp_path):
    import project_monitor_worker as worker

    state = monitor_state()
    state.update(status="completed", source_sha256="older-version")
    background._atomic_json(tmp_path / "state.json", state)
    worker.run_worker(tmp_path)
    assert background._read_state(tmp_path) == state


def test_monitor_history_spans_pages_without_losing_the_oldest_event(tmp_path):
    import monitor_storage

    for n in range(1001):
        monitor_storage.write(
            tmp_path, f"event:{n}", {"event_id": str(n), "recorded_at_ns": n, "dedupe_key": str(n)},
        )
    assert not background._append_event(tmp_path, {"event_id": "copy", "dedupe_key": "0"})
    assert [e["event_id"] for e in background._load_events(tmp_path, limit=2)] == ["999", "1000"]
    exact = background._load_events(tmp_path, event_ids=["0", "999"])
    assert [e["event_id"] for e in exact] == ["0", "999"]


def quiet_state(**options):
    state = monitor_state(stall_after=3)
    state["settings"].update(
        __import__("monitor_notifications").notification_settings({"notification_profile": "quiet_science", **options})
    )
    state["codex_wakeup"] = {
        "enabled": True, "thread_id": "thread.test", "cli_path": "/usr/bin/codex",
    }
    state["project_root"] = "/tmp/Cu111项目"
    return state


@pytest.fixture
def queue_calls(monkeypatch):
    calls = []

    def queue(command, **_kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout="queued", stderr="")

    monkeypatch.setattr(__import__('subprocess'), "run", queue)
    return calls


def test_twenty_healthy_checkpoints_never_wake(tmp_path, queue_calls):
    state = quiet_state()
    for index in range(21):
        observed = snapshot()
        observed["jobs"]["lookup_by_job"]["41544"].update(
            WorkDir=state["settings"]["workdirs"][0], allocation_epoch="allocation.1",
        )
        observed["progress"][0].update(
            resolved_workdir=state["settings"]["workdirs"][0],
            files={"CONTCAR": {"size": 100, "mtime_epoch_seconds": index + 1}},
            oszicar_tail=f"{index + 1} F= -10.0",
        )
        background.monitor_tick(tmp_path, state, lambda _args, observed=observed: observed)
    assert queue_calls == []
    assert state["sampled_count"] == 21
    assert state["suppressed_event_count"] == 20
    assert state["wake_count"] == 0


def test_transient_fatal_marker_is_silent_and_persistent_marker_wakes_once(tmp_path, queue_calls):
    state = quiet_state()
    def abnormal(_args):
        value = snapshot(fatal_markers=[{"marker": "BRMIX", "source_refs": ["progress:run:OUTCAR"]}])
        value["progress"] = []
        return value
    for _ in range(2):
        background.monitor_tick(tmp_path, state, abnormal)
    assert queue_calls == []
    background.monitor_tick(tmp_path, state, lambda _args: snapshot())
    for _ in range(3):
        background.monitor_tick(tmp_path, state, abnormal)
    assert len(queue_calls) == 1
    for _ in range(3):
        background.monitor_tick(tmp_path, state, abnormal)
    background.monitor_tick(tmp_path, state, lambda _args: snapshot())
    assert len(queue_calls) == 1


def test_terminal_message_explains_unknown_convergence_in_chinese(tmp_path, queue_calls):
    state = quiet_state(display_name="Cu111四层模型结构优化")
    background.monitor_tick(tmp_path, state, lambda _args: snapshot(job_state="COMPLETED"))
    assert len(queue_calls) == 1
    message = queue_calls[0][5]
    assert message.startswith("Cu111四层模型结构优化")
    assert "计算已结束" in message
    assert "收敛尚未确认" in message
    assert "下一步" in message
    assert "技术引用" in message
    assert "请调用后台监视工具" not in message


def test_partial_convergence_failure_keeps_readable_per_job_status(tmp_path, queue_calls):
    state = quiet_state()
    state["settings"]["job_ids"].append("41545")
    observed = snapshot()
    observed["status"] = "partial"
    observed["jobs"]["lookup_by_job"]["41545"] = {"JobId": "41545", "JobState": "COMPLETED"}
    observed["sources"] = [{
        "source_id": "convergence:" + state["settings"]["workdirs"][0],
        "status": "failed", "required": False,
        "error": {"failure_class": "convergence_evidence_unavailable"},
    }]
    for _ in range(3):
        background.monitor_tick(tmp_path, state, lambda _args: observed)
    messages = "\n".join(command[5] for command in queue_calls)
    assert "41544：正在运行" in messages  # noqa: RUF001 - Chinese notification punctuation
    assert "41545：计算已结束" in messages  # noqa: RUF001
    assert "收敛证据" in messages
    assert "调度状态仍可读取" in messages
    assert "暂无有效采样" not in messages
    assert state["last_status_sampled_at"]


def test_unreadable_scheduler_does_not_refresh_last_valid_status_sample(tmp_path, queue_calls):
    state = quiet_state()
    background.monitor_tick(tmp_path, state, lambda _args: snapshot())
    timestamp = state["last_status_sampled_at"]
    observed = snapshot()
    observed.update(status="failed", observed_at="2026-12-01T08:00:00Z", jobs={})
    observed["transport_receipt"] = {"status": "failed"}
    background.monitor_tick(tmp_path, state, lambda _args: observed)
    assert state["last_status_sampled_at"] == timestamp


@pytest.mark.parametrize(("kind", "intent", "expected"), [
    ("vasp", "routine", "quiet_science"), ("slurm", "routine", "quiet_end"),
    ("vasp", "short", "quiet_end"), ("vasp", "at_risk", "balanced"),
    ("vasp", "diagnostic", "debug"), ("vasp", "milestones", "milestones"),
    ("slurm", "queue", "queue_watch"),
])
def test_agent_auto_selection_is_explicit_and_persistable(kind, intent, expected):
    settings = __import__("monitor_notifications").notification_settings({"monitoring_intent": intent}, monitor_kind=kind)
    assert settings["notification_profile"] == "auto"
    assert settings["effective_notification_profile"] == expected
    assert settings["notification_reason"]


def test_three_configured_stalled_observations_wake_once(tmp_path, queue_calls):
    state = quiet_state(stalled_min_consecutive=3)
    for _ in range(5):
        background.monitor_tick(tmp_path, state, lambda _args: snapshot())
    assert len(queue_calls) == 1
    background.monitor_tick(tmp_path, state, lambda _args: snapshot(job_state="COMPLETED"))
    assert len(queue_calls) == 2
    assert state["queued_count"] == 2 and state["wake_count"] == 0


def test_pending_output_does_not_count_as_stall_then_running_stall_wakes(
    tmp_path, queue_calls
):
    state = quiet_state(stalled_min_consecutive=3)
    for _ in range(5):
        background.monitor_tick(
            tmp_path, state, lambda _args: background_fixtures.snapshot(job_state="PENDING")
        )
    assert queue_calls == []
    assert state.get("trend_history") == {}

    for _ in range(2):
        background.monitor_tick(tmp_path, state, lambda _args: background_fixtures.snapshot())
    assert queue_calls == []
    background.monitor_tick(tmp_path, state, lambda _args: background_fixtures.snapshot())
    assert len(queue_calls) == 1
    assert any(
        event["event_type"] == "stalled"
        for event in background._load_events(tmp_path)
    )


def test_threshold_notification_snapshot_is_the_confirming_observation(
    monitor_context, queue_calls
):
    project, evidence = monitor_context
    state = quiet_state(abnormal_min_consecutive=3)
    state["project_root"] = str(project)
    state["monitor_id"] = "monitor.qualifying-snapshot"
    directory = evidence / "background-monitors" / state["monitor_id"]
    directory.mkdir(parents=True)
    background._atomic_json(directory / "state.json", state)
    first_digest = None
    last_digest = None
    for sample_number in range(1, 4):
        state["sampled_count"] = sample_number
        observed = snapshot(fatal_markers=[{"marker": "BRMIX", "source_refs": ["progress:run:OUTCAR"]}])
        observed["progress"] = []
        observed["observation_number"] = sample_number
        digest = hashlib.sha256(background._json_bytes(observed)).hexdigest()
        first_digest = first_digest or digest
        last_digest = digest
        event = {
            "event_id": f"abnormal-{sample_number}", "monitor_id": state["monitor_id"],
            "event_type": "abnormal", "severity": "error", "observed_at": str(sample_number),
            "dedupe_key": "same-abnormal-episode", "snapshot_sha256": digest,
            "details": {"marker": "BRMIX", "source_ref": "progress:run:OUTCAR"}, "handled": False,
        }
        __import__("monitor_notifications").apply_notification_policy(state, [event], now=float(sample_number))
        background._append_event(directory, event, observed)

    events = background._load_events(directory)
    assert len(events) == 1
    assert events[0]["notification"]["eligible"] is True
    assert events[0]["notification"]["consecutive_observations"] == 3
    assert events[0]["first_snapshot_sha256"] == first_digest
    assert events[0]["snapshot_sha256"] == last_digest
    result = background.background_monitor_control({
        "action": "snapshot", "project_root": str(project),
        "monitor_id": state["monitor_id"], "event_id": events[0]["event_id"],
    })
    assert result["snapshot"]["observation_number"] == 3


def test_status_latest_snapshot_ref_can_be_read_directly(monitor_context):
    project, evidence = monitor_context
    monitor_id = "monitor.latest-snapshot"
    directory = evidence / "background-monitors" / monitor_id
    directory.mkdir(parents=True)
    state = monitor_state()
    state.update(monitor_id=monitor_id, status="completed", project_root=str(project))
    observed = {"status": "completed", "sample": "latest", "can_promote_to_success": False}
    digest = hashlib.sha256(background._json_bytes(observed)).hexdigest()
    state["last_snapshot_sha256"] = digest
    background._atomic_json(directory / "state.json", state)
    background._atomic_json(directory / "latest_snapshot.json", observed)

    status = background.background_monitor_control({
        "action": "status", "project_root": str(project), "monitor_id": monitor_id,
    })
    result = background.background_monitor_control({
        "action": "snapshot", "project_root": str(project), "monitor_id": monitor_id,
        "snapshot_ref": status["latest_snapshot_ref"],
    })

    assert result["status"] == "ok"
    assert result["snapshot_sha256"] == digest
    assert result["snapshot"] == observed


def test_suppressed_event_count_includes_acknowledged_events(monitor_context):
    project, evidence = monitor_context
    state = quiet_state(notification_profile="custom", wake_on=[])
    state["project_root"] = str(project)
    state["monitor_id"] = "monitor.suppressed-count"
    directory = evidence / "background-monitors" / state["monitor_id"]
    directory.mkdir(parents=True)
    background._atomic_json(directory / "state.json", state)
    observed = snapshot(fatal_markers=[{"marker": "BRMIX", "source_refs": ["progress:run:OUTCAR"]}])
    observed["progress"] = []
    background.monitor_tick(directory, state, lambda _args: observed)
    event_id = background._load_events(directory)[0]["event_id"]
    request = {"project_root": str(project), "monitor_id": state["monitor_id"]}
    before = background.background_monitor_control({**request, "action": "status"})["monitor"]
    assert before["suppressed_event_count"] == 1
    background.background_monitor_control({
        **request, "action": "acknowledge", "event_ids": [event_id],
    })
    after = background.background_monitor_control({**request, "action": "status"})["monitor"]
    assert after["suppressed_event_count"] == 1


def test_slurm_updates_accept_stored_defaults_without_enabling_vasp(monitor_context, monkeypatch):
    project, evidence = monitor_context
    monkeypatch.setattr("project_monitor_registration._spawn_worker", lambda _: 99999)
    monkeypatch.setattr("project_monitor_config._codex_cli_path", lambda: "/usr/bin/codex")
    args = {"action": "start", "monitor_kind": "slurm", "project_root": str(project),
            "target": "site-a", "job_ids": ["41544"], "codex_thread_id": "thread.test"}
    first = background.background_monitor_control(args)
    directory = evidence / "background-monitors" / first["monitor_id"]
    request = {"action": "update", "project_root": str(project), "monitor_id": first["monitor_id"]}
    result = background.background_monitor_control({**request, "poll_seconds": 40, "wake_on": []})
    assert result["status"] == "updated"
    state = background._read_state(directory)
    assert state["settings"]["poll_seconds"] == 40
    assert state["codex_wakeup"]["wake_on"] == state["settings"]["wake_on"] == []
    with pytest.raises(ValueError, match="slurm_monitor_does_not_accept_vasp_progress_options"):
        background.background_monitor_control({**request, "stall_after": 5})
    background.background_monitor_control({**request, "job_ids": ["41545"]})
    conflict = background.background_monitor_control(args)
    assert conflict["status"] == "failed" and conflict["reason"] == "monitor_registration_binding_changed"
    assert conflict["monitor_id"] == first["monitor_id"]


def test_monitor_does_not_complete_metadata_for_new_jobs_from_inflight_poll(monitor_context, monkeypatch):
    project, evidence = monitor_context
    monkeypatch.setattr("project_monitor_registration._spawn_worker", lambda _: 99999)
    started = background.background_monitor_control(start_arguments(project, codex_thread_id=""))
    directory = evidence / "background-monitors" / started["monitor_id"]
    state = background._read_state(directory)
    monkeypatch.setenv("CODEX_THREAD_ID", "thread.other")
    monkeypatch.setattr("project_monitor_config._codex_cli_path", lambda: "/usr/bin/codex")

    def update_while_sampling(_args):
        background.background_monitor_control({
            "action": "update", "project_root": str(project), "monitor_id": started["monitor_id"],
            "job_ids": ["41545"], "workdirs": ["/home/gengzi/yzw/zzh/relax-2"],
        })
        return snapshot(job_state="COMPLETED")

    background.monitor_tick(directory, state, update_while_sampling)
    background._save_worker_state(directory, state)
    updated = background._read_state(directory)
    assert updated["settings"]["job_ids"] == ["41545"]
    assert not updated["settings"]["codex_thread_id"]
    assert not updated.get("terminal_jobs")
    assert updated["status"] in {"monitoring", "running", "starting"}
    assert not background._load_events(directory)


def test_acknowledged_delivery_is_not_pending_or_failed(tmp_path):
    state = quiet_state()
    state.update(status="delivery_pending", delivery_deadline=time.time() + 60)
    background._append_event(tmp_path, {"event_id": "a", "event_type": "terminal",
                                        "dedupe_key": "a", "handled": True})
    assert background._finish_delivery_if_settled(tmp_path, state) == "completed"


def test_acknowledging_after_worker_loss_does_not_send_the_event_first(monitor_context, monkeypatch, queue_calls):
    project, evidence = monitor_context
    state = quiet_state()
    directory = evidence / "background-monitors" / state["monitor_id"]
    directory.mkdir(parents=True)
    background._atomic_json(directory / "state.json", state)
    monkeypatch.setattr("project_monitor_process._worker_is_alive", lambda _: False)
    background._append_event(directory, {"event_id": "old", "event_type": "terminal", "dedupe_key": "old"})
    receipt = background.background_monitor_control({
        "action": "acknowledge", "project_root": str(project), "monitor_id": state["monitor_id"],
        "event_ids": ["old"],
    })
    assert receipt["status"] == "acknowledged" and not queue_calls
    assert background._load_events(directory)[0]["handled"] is True


def test_retry_window_only_reports_a_finish_timestamp_when_settled(tmp_path):
    state = quiet_state()
    state.update(status="delivery_pending", delivery_deadline=time.time() + 60)
    background._append_event(tmp_path, {"event_id": "retry", "event_type": "terminal", "dedupe_key": "retry"})
    assert background._finish_delivery_if_settled(tmp_path, state) == "delivery_pending"
    assert not state.get("delivery_finished_at")


def test_status_summarizes_large_trends_without_discarding_worker_history(monitor_context):
    project, evidence = monitor_context
    directory = evidence / "background-monitors" / "monitor.test"
    directory.mkdir(parents=True)
    state = monitor_state()
    state.update(status="completed", trend_history={"/calc": [{"observation_sha256": "a" * 64}] * 128})
    background._atomic_json(directory / "state.json", state)
    receipt = background.background_monitor_control({
        "project_root": str(project), "monitor_id": "monitor.test", "action": "status",
    })["monitor"]
    assert receipt.get("trend_sample_counts") == {"/calc": 128}
    assert "trend_history" not in receipt
    assert background._read_state(directory)["trend_history"] == state["trend_history"]


def test_idle_worker_sees_stop_without_loading_full_state_each_second(monitor_context, monkeypatch):
    import project_monitor_worker as worker

    project, evidence = monitor_context
    state = monitor_state()
    state.update(source_sha256=background._source_fingerprint(), settings_revision=0)
    directory = evidence / "background-monitors" / state["monitor_id"]
    directory.mkdir(parents=True)
    background._atomic_json(directory / "state.json", state)
    intervals = []
    reads = []
    read = worker._stored_json

    def inspect(path):
        if intervals and path.name == "state.json":
            reads.append(path)
        return read(path)

    def step(seconds):
        intervals.append(seconds)
        if len(intervals) == 5:
            result = background.background_monitor_control({
                "action": "stop", "project_root": str(project), "monitor_id": state["monitor_id"],
            })
            assert result["status"] == "stop_requested"

    monkeypatch.setattr(worker, "_snapshot_provider", lambda _: snapshot())
    monkeypatch.setattr(worker, "_stored_json", inspect)
    monkeypatch.setattr(worker, "time", SimpleNamespace(time=time.time, sleep=step))
    worker.run_worker(directory)
    persisted = background._read_state(directory)
    assert persisted["status"] == "stopped" and persisted["poll_count"] == 1
    assert intervals == [1] * 5 and len(reads) <= 1


def test_recovery_does_not_follow_a_registry_parent_symlink(tmp_path, monkeypatch):
    import monitor_storage

    root = tmp_path / "evidence"
    root.mkdir()
    other = tmp_path / "outside" / "background-monitors" / "monitor.test"
    other.mkdir(parents=True)
    (root / "linked").symlink_to(other.parents[1], target_is_directory=True)
    background._atomic_json(other / "state.json", monitor_state())
    paths = [root / "linked" / "background-monitors" / "monitor.test"]
    monkeypatch.setattr(monitor_storage, "registered_directories", lambda _: paths)
    spawns = []
    monkeypatch.setattr("project_monitor_registration._spawn_worker", lambda d: spawns.append(d) or 42)
    assert background.recover_background_monitors(root)["scanned"] == 0
    assert not spawns


def test_unallocated_cancellation_alert_has_no_scientific_success_or_old_output(tmp_path, queue_calls):
    state = quiet_state()
    value = convergence_snapshot(tmp_path, state, job_state="CANCELLED")
    value["jobs"]["lookup_by_job"]["41544"].update(NodeList="None assigned", ElapsedRaw="0", ExitCode="0:0")
    background.monitor_tick(tmp_path, state, lambda _: value)
    assert len(queue_calls) == 1
    assert "分配节点前" in queue_calls[0][5] and "需检查输出" not in queue_calls[0][5]
    event, = background._load_events(tmp_path)
    assert event["details"]["allocation_status"] == "cancelled_before_start"
    assert event["details"]["allocation_epoch"] is None and event["details"]["exit_code"] is None


def test_requeued_job_failure_is_not_cooled_by_previous_allocation(tmp_path, queue_calls):
    state = quiet_state()
    state["settings"]["job_ids"].append("41545")
    for epoch in ("attempt1", "attempt2"):
        observed = snapshot(job_state="FAILED")
        observed["jobs"]["lookup_by_job"]["41544"]["allocation_epoch"] = epoch
        background.monitor_tick(tmp_path, state, lambda _, s=observed: s)
    assert len(queue_calls) == 2


def test_update_keeps_identity_deadline_snapshot_and_delivery_state(monitor_context, monkeypatch):
    project, evidence = monitor_context
    monkeypatch.setattr(__import__('project_monitor_control'), "_spawn_worker", lambda _: 99999)
    monkeypatch.setattr(__import__('project_monitor_registration'), "_spawn_worker", lambda _: 99999)
    monkeypatch.setattr(__import__('project_monitor_config'), "_codex_cli_path", lambda: "/usr/bin/codex")
    started = background.background_monitor_control(start_arguments(project, codex_thread_id="thread.test"))
    directory = evidence / "background-monitors" / started["monitor_id"]
    original = background._read_state(directory)
    original.update(last_snapshot_sha256="original-snapshot", sampled_count=12, poll_count=12)
    original["notification_state"] = {"conditions": {"abnormal|monitor": {"count": 2}}}
    background._atomic_json(directory / "state.json", original)
    result = background.background_monitor_control({
        "action": "update", "project_root": str(project), "monitor_id": started["monitor_id"],
        "notification_profile": "balanced", "poll_seconds": 180, "cooldown_seconds": 100,
    })
    updated = background._read_state(directory)
    assert result["status"] == "updated"
    assert updated["monitor_id"] == original["monitor_id"]
    assert updated["deadline"] == original["deadline"]
    assert updated["last_snapshot_sha256"] == original["last_snapshot_sha256"]
    assert updated["notification_state"] == original["notification_state"]
    assert updated["settings"]["job_ids"] == original["settings"]["job_ids"]
    assert updated["settings"]["codex_thread_id"] == original["settings"]["codex_thread_id"]
    assert updated["settings"]["effective_notification_profile"] == "balanced"
    # A worker that was sampling with the old state cannot overwrite the update.
    original["sampled_count"] += 1
    background._save_worker_state(directory, original)
    persisted = background._read_state(directory)
    assert persisted["settings"]["poll_seconds"] == 180
    assert persisted["settings"]["cooldown_seconds"] == 100
    assert persisted["sampled_count"] == 13
    assert [path.name for path in evidence.joinpath("background-monitors").iterdir() if path.is_dir()] == [started["monitor_id"]]


def test_update_reconciles_job_membership_in_place_and_keeps_binding(monitor_context, monkeypatch):
    project, evidence = monitor_context
    monkeypatch.setattr(__import__('project_monitor_control'), "_spawn_worker", lambda _: 99999)
    monkeypatch.setattr(__import__('project_monitor_registration'), "_spawn_worker", lambda _: 99999)
    started = background.background_monitor_control(start_arguments(project))
    directory = evidence / "background-monitors" / started["monitor_id"]
    original = background._read_state(directory)
    original["terminal_jobs"] = {"41544": "COMPLETED"}
    background._atomic_json(directory / "state.json", original)

    result = background.background_monitor_control({
        "action": "update",
        "project_root": str(project),
        "monitor_id": started["monitor_id"],
        "job_ids": ["41544", "41545", "41545"],
        "workdirs": ["/home/gengzi/yzw/zzh/relax", "/home/gengzi/yzw/zzh/relax-2"],
    })
    updated = background._read_state(directory)
    assert result["status"] == "updated"
    assert updated["monitor_id"] == original["monitor_id"]
    assert updated["deadline"] == original["deadline"]
    assert updated["settings"]["job_ids"] == ["41544", "41545"]
    assert updated["settings"]["workdirs"] == [
        "/home/gengzi/yzw/zzh/relax", "/home/gengzi/yzw/zzh/relax-2"
    ]
    assert updated["terminal_jobs"] == {"41544": "COMPLETED"}
    assert [path.name for path in evidence.joinpath("background-monitors").iterdir() if path.is_dir()] == [started["monitor_id"]]


def test_directory_rebind_invalidates_current_evidence_but_not_event_history(monitor_context, monkeypatch):
    project, evidence = monitor_context
    monkeypatch.setattr(__import__("project_monitor_registration"), "_spawn_worker", lambda _: 99999)
    request = start_arguments(project, wake_on=[], job_ids=["41544", "41545"])
    started = background.background_monitor_control(request)
    selector = {"project_root": str(project), "monitor_id": started["monitor_id"]}
    directory = evidence / "background-monitors" / started["monitor_id"]
    state = background._read_state(directory)
    observed = snapshot(job_state="COMPLETED")
    background.monitor_tick(directory, state, lambda _: observed)
    assert state["terminal_jobs"] == {"41544": "COMPLETED"}
    state.update(scientific_convergence={"41544": {"met": True}},
                 first_scf_observations={"41544": 3}, job_miss_counts={"41544": 1})
    background._atomic_json(directory / "state.json", state)
    control = background.background_monitor_control
    control(dict(selector, action="update", poll_seconds=20))
    before = control(dict(selector, action="status"), read_only=True)
    assert before["monitor"]["last_summary"]
    latest = dict(selector, action="snapshot", snapshot_ref=before["latest_snapshot_ref"])
    assert control(latest, read_only=True)["snapshot"] == observed
    event_id = background._load_events(directory, limit=None)[0]["event_id"]
    control(dict(selector, action="update", workdirs=[request["workdirs"][0] + "-other"]))
    current = control(dict(selector, action="status"), read_only=True)
    for field in ("last_summary", "last_valid_sampled_at", "last_status_sampled_at", "last_snapshot_sha256",
                  "terminal_jobs", "scientific_convergence", "first_scf_observations", "job_miss_counts"):
        assert not current["monitor"].get(field), field
    assert current["latest_snapshot_ref"] is None
    with pytest.raises(ValueError, match="monitor_snapshot_missing"):
        control(latest, read_only=True)
    event = control(dict(selector, action="snapshot", event_id=event_id), read_only=True)
    assert event["snapshot"] == observed
    assert current["monitor"]["deadline"] == before["monitor"]["deadline"]
    assert current["monitor"]["sampled_count"] == 1


def test_completed_monitor_rejects_scope_change_but_keeps_receipt(monitor_context, monkeypatch):
    project, evidence = monitor_context
    monkeypatch.setattr(__import__("project_monitor_registration"), "_spawn_worker", lambda _: 99999)
    control = background.background_monitor_control
    request = start_arguments(project, wake_on=[])
    started = control(request)
    selector = {"project_root": str(project), "monitor_id": started["monitor_id"]}
    directory = evidence / "background-monitors" / started["monitor_id"]
    state = background._read_state(directory)
    background.monitor_tick(directory, state, lambda _: snapshot(job_state="COMPLETED"))
    assert state["status"] == "completed"
    background._atomic_json(directory / "state.json", state)
    with pytest.raises(ValueError, match="monitor_membership_inactive"):
        control(dict(selector, action="update", queue_workdir_prefix=request["workdirs"][0]))
    control(dict(selector, action="update", poll_seconds=20))
    current = control(dict(selector, action="status"), read_only=True)
    assert current["monitor"]["status"] == "completed"
    assert current["monitor"]["last_snapshot_sha256"] == state["last_snapshot_sha256"]


def test_poll_cannot_cross_two_membership_changes(monitor_context, monkeypatch):
    project, evidence = monitor_context
    monkeypatch.setattr(__import__("project_monitor_registration"), "_spawn_worker", lambda _: 99999)
    request = start_arguments(project, wake_on=[])
    started = background.background_monitor_control(request)
    directory = evidence / "background-monitors" / started["monitor_id"]
    state = background._read_state(directory)

    def during_read(_args):
        for jobs in (["41545"], request["job_ids"]):
            background.background_monitor_control(dict(
                project_root=str(project), monitor_id=started["monitor_id"], action="update", job_ids=jobs,
            ))
        return snapshot(job_state="COMPLETED")

    background.monitor_tick(directory, state, during_read)
    assert not state.get("last_snapshot_sha256") and not state.get("terminal_jobs")
    assert state["poll_count"] == 0
    background.monitor_tick(directory, state, lambda _: snapshot())
    assert state["last_summary"]["job_states"] == {"41544": "RUNNING"}
    assert state["poll_count"] == 1


def test_submission_monitor_never_adopts_a_different_task_binding(monitor_context, monkeypatch):
    import project_monitor_registration as registration

    project, _ = monitor_context
    monkeypatch.setattr(registration, "_spawn_worker", lambda _: 99999)
    monkeypatch.setattr("project_monitor_config._codex_cli_path", lambda: "/usr/bin/codex")
    args = start_arguments(project, _submission_followup=True, codex_thread_id="thread.test",
                           task_ref="task:first")
    first = registration._start(args)
    assert registration._start(args)["registration_reused"] is True
    for changes in (dict(task_ref="task:other"), dict(remote_root="/home"), dict(task_ref="")):
        reply = registration._start(dict(args, **changes))
        assert reply["monitor_id"] == first["monitor_id"]
        assert reply["reason"] == "monitor_registration_binding_changed"
        assert not reply["registration_reused"]


@pytest.mark.parametrize("field", ["remote_workdir", "target", "calculation_id", "engine", "remote_root"])
def test_recover_compares_each_job_to_its_own_task_record(monkeypatch, field):
    from project_monitor_registration import _recovery_binding_error

    from chem_compute_ops import project_task_store

    bound = {
        name: dict(task_id=name, calculation_id=name, job_ids=[job],
                   context=dict(target="target", remote_root="/data", remote_workdir="/data/" + name, engine="vasp"))
        for name, job in (("a", "1"), ("b", "2"))
    }
    current = {k: dict(v, context=dict(v["context"])) for k, v in bound.items()}
    monkeypatch.setattr(project_task_store, "read_task_record", lambda ref, _: bound[ref])
    monkeypatch.setattr(project_task_store, "latest_task", lambda args: current[args["task_id"]])
    state = dict(project_root="/project", settings=dict(
        submission_followup=True, target="target", job_ids=["1", "2"], task_refs=["a", "b"],
    ))
    assert _recovery_binding_error(state) is None
    if field == "remote_workdir":
        current["a"]["context"][field], current["b"]["context"][field] = "/data/b", "/data/a"
    elif field == "calculation_id":
        current["a"][field] = "replacement"
    else:
        bound["a"]["context"][field] = "other"
    assert _recovery_binding_error(state) == "monitor_task_identity_mismatch"


def test_mode_update_does_not_extend_deadline(monitor_context, monkeypatch):
    project, evidence = monitor_context
    monkeypatch.setattr(__import__('project_monitor_control'), "_spawn_worker", lambda _: 99999)
    monkeypatch.setattr(__import__('project_monitor_registration'), "_spawn_worker", lambda _: 99999)
    started = background.background_monitor_control(start_arguments(project))
    directory = evidence / "background-monitors" / started["monitor_id"]
    deadline = background._read_state(directory)["deadline"]
    with pytest.raises(ValueError, match="immutable_fields"):
        background.background_monitor_control({
            "action": "update", "project_root": str(project), "monitor_id": started["monitor_id"],
            "max_seconds": 1000,
        })
    assert background._read_state(directory)["deadline"] == deadline


def convergence_snapshot(tmp_path, state, *, job_state="RUNNING"):
    from chem_compute_vasp.monitor_convergence import EVIDENCE_SCHEMA

    workdir = state["settings"]["workdirs"][0]
    observed = snapshot(job_state=job_state)
    observed["jobs"]["lookup_by_job"]["41544"].update(
        WorkDir=workdir, StartTime="2026-11-01T00:00:00Z", allocation_epoch="allocation.1",
    )
    observed["progress"] = []
    observed["convergence_evidence"] = {workdir: {
        "schema": EVIDENCE_SCHEMA, "workdir": workdir, "status": "observed",
        "outcar_mtime": time.time(), "outcar_sha256": "a" * 64,
        "input_texts": {"INCAR": "EDIFF=1e-5\nIBRION=-1\nNSW=0"},
        "electronic": {"cycles": 1, "all_cycles_converged": True, "last_cycle_converged": True},
        "normal_termination": True, "error_markers": [],
    }}
    return observed


@pytest.mark.parametrize("pending", ["PENDING", "REQUEUED", "REQUEUE_HOLD"])
def test_queued_retry_cannot_inherit_previous_run_evidence(tmp_path, queue_calls, pending):
    state = quiet_state(abnormal_min_consecutive=1)
    path = state["settings"]["workdirs"][0]
    value = convergence_snapshot(tmp_path, state, job_state=pending)
    value["fatal_markers"] = [{"marker": "BRMIX", "source_refs": [f"progress:{path}:OUTCAR"]}]
    value["progress"] = [dict(snapshot()["progress"][0], resolved_workdir=path)]
    background.monitor_tick(tmp_path, state, lambda _: value)
    assert state["scientific_convergence"]["41544"]["status"] == "unknown"
    assert state["scientific_convergence"]["41544"]["allocation_epoch"] is None
    assert not state["last_summary"]["scientific_progress"]
    assert not background._load_events(tmp_path) and not queue_calls


@pytest.mark.parametrize("postgres", [False, True])
def test_long_monitor_does_not_accumulate_stalls_across_restarts_or_clock_rewind(tmp_path, queue_calls, postgres, request):
    from datetime import UTC, datetime, timedelta

    if postgres:
        request.getfixturevalue("task_postgres")
    tmp_path = tmp_path / "background-monitors" / "monitor.test"
    tmp_path.mkdir(parents=True)
    state = quiet_state(stalled_min_consecutive=3)
    path = state["settings"]["workdirs"][0]
    start = datetime.now(UTC)

    def sample(step, epoch, size):
        data = snapshot(observed_at=(start + timedelta(seconds=step)).isoformat())
        data["jobs"]["lookup_by_job"]["41544"]["allocation_epoch"] = epoch
        data["progress"][0]["files"]["OUTCAR"]["size"] = size
        background.monitor_tick(tmp_path, state, lambda _: data)

    for step in range(150):
        sample(step, "old", step)
    assert len(state["trend_history"][path]) == 128
    sample(150, "old", 149)
    sample(151, "new", 149)
    assert len(state["trend_history"][path]) == 1
    sample(151, "new", 149)
    sample(120, "new", 149)
    assert len(state["trend_history"][path]) == 1
    assert not queue_calls
    sample(121, "new", 149)
    sample(122, "new", 149)
    assert len(queue_calls) == 1


def test_registry_scanned_once_across_projects_and_pages(tmp_path, monkeypatch):
    import monitor_storage

    for index in range(3):
        (tmp_path / "projects" / str(index) / "background-monitors").mkdir(parents=True)
    calls = []

    def page(scope, *, after_entity_id, limit):
        assert scope == monitor_storage.REGISTRY_SCOPE
        calls.append(after_entity_id)
        offset = int(after_entity_id or -1) + 1
        return [SimpleNamespace(key=SimpleNamespace(entity_id=str(i)),
                                payload={"monitor_dir": str(tmp_path / "background-monitors" / str(i))})
                for i in range(offset, min(offset + limit, 1001))]

    monkeypatch.setenv("CHEM_COMPUTE_TASK_AUTHORITY_DSN", "test-registry")
    monkeypatch.setattr(monitor_storage, "store", lambda *_a, **_kw: SimpleNamespace(read_scope_page=page))
    result = background.recover_background_monitors(str(tmp_path))
    assert result["status"] == "ok" and calls == [None, "999"]


@pytest.mark.parametrize("ending", ["COMPLETED", "FAILED", "TIMEOUT"])
def test_convergence_then_terminal_coalesces_only_success(tmp_path, queue_calls, ending):
    state = quiet_state()
    for _ in range(2):
        background.monitor_tick(tmp_path, state, lambda _args: convergence_snapshot(tmp_path, state))
    assert len(queue_calls) == 1
    background.monitor_tick(tmp_path, state, lambda _args: convergence_snapshot(tmp_path, state, job_state=ending))
    assert len(queue_calls) == (1 if ending == "COMPLETED" else 2)
    assert {e["event_type"] for e in background._load_events(tmp_path)} == {"scientific_converged", "terminal"}


def test_convergence_and_end_in_one_sample_produce_one_message(tmp_path, queue_calls):
    state = quiet_state()
    background.monitor_tick(tmp_path, state, lambda _args: convergence_snapshot(tmp_path, state, job_state="COMPLETED"))
    assert len(queue_calls) == 1
    assert "本阶段收敛已确认" in queue_calls[0][5]


def test_completed_scheduler_alone_and_stale_allocation_cannot_prove_convergence(tmp_path, queue_calls):
    state = quiet_state()
    value = convergence_snapshot(tmp_path, state, job_state="COMPLETED")
    value["convergence_evidence"][state["settings"]["workdirs"][0]]["outcar_mtime"] = 1
    background.monitor_tick(tmp_path, state, lambda _args: value)
    assert state["scientific_convergence"]["41544"]["status"] == "unknown"
    assert all(e["event_type"] != "scientific_converged" for e in background._load_events(tmp_path))


@pytest.mark.parametrize("conflict", ["two_jobs", "different_job", "scheduler_error", "new_input", "truncated"])
def test_monitor_never_promotes_ambiguous_completion(tmp_path, queue_calls, conflict):
    state = quiet_state()
    path = state["settings"]["workdirs"][0]
    value = convergence_snapshot(tmp_path, state, job_state="COMPLETED")
    jobs = value["jobs"]["lookup_by_job"]
    evidence = value["convergence_evidence"][path]
    if conflict == "two_jobs":
        jobs["41545"] = dict(jobs["41544"], JobId="41545")
    elif conflict == "different_job":
        jobs["41544"]["JobId"] = "41545"
    elif conflict == "scheduler_error":
        value["jobs"]["errors_by_job"] = {"41544": "allocation_mismatch"}
    elif conflict == "new_input":
        evidence["file_mtime"] = {"INCAR": time.time(), "POSCAR": 1}
    else:
        evidence["outcar_size"] = 5000
        value["progress"] = [dict(workdir=path, resolved_workdir=path, path_status="observed",
                                  files={"OUTCAR": dict(path_status="observed", resolved_path=path + "/OUTCAR",
                                                        size=100, mtime_epoch_seconds=int(evidence["outcar_mtime"]))})]
    background.monitor_tick(tmp_path, state, lambda _: value)
    assert state["scientific_convergence"]["41544"]["status"] == "unknown"
    assert all(e["event_type"] != "scientific_converged" for e in background._load_events(tmp_path))


@pytest.mark.parametrize("conflict", ["target", "job", "workdir", "error"])
def test_conflicting_terminal_observation_waits_for_reconciliation(tmp_path, queue_calls, conflict):
    state = quiet_state()
    state["settings"]["target"] = snapshot()["target"]
    state["terminal_jobs"] = {"41544": "COMPLETED"}
    value = snapshot(job_state="COMPLETED")
    if conflict == "target":
        value["target"] = "other-site"
    elif conflict == "error":
        value["jobs"]["errors_by_job"]["41544"] = {"failure_class": "scheduler_job_identity_mismatch"}
    else:
        key = "WorkDir" if conflict == "workdir" else "JobId"
        value["jobs"]["lookup_by_job"]["41544"][key] = "/unrelated" if key == "WorkDir" else "41545"
    background.monitor_tick(tmp_path, state, lambda _: value)
    assert not state["terminal_jobs"] and state.get("completion_reason") != "all_jobs_terminal"
    assert not state["last_summary"]["job_states"].get("41544")
    events = background._load_events(tmp_path)
    assert any(event["event_type"] == "scheduler_mismatch" for event in events)
    assert all(event["event_type"] != "terminal" for event in events)
    background.monitor_tick(tmp_path, state, lambda _: snapshot(job_state="COMPLETED"))
    assert state["terminal_jobs"] == {"41544": "COMPLETED"}


def test_failed_delivery_remains_retryable_under_notification_policy(tmp_path, monkeypatch):
    state = quiet_state(abnormal_min_consecutive=1)
    results = iter((
        SimpleNamespace(returncode=1, stdout="", stderr="queue rejected"),
        SimpleNamespace(returncode=0, stdout="queued", stderr=""),
    ))
    monkeypatch.setattr(__import__('subprocess'), "run", lambda *args, **kwargs: next(results))
    value = snapshot(fatal_markers=[{"marker": "BRMIX"}])
    background.monitor_tick(tmp_path, state, lambda _args: value)
    assert state["wake_count"] == 0
    assert state["delivery_status"] == "failed" and state["failed_attempt_count"] == 1
    background._dispatch_pending_wakeups(tmp_path, state)
    assert state["queued_count"] == 1 and state["wake_count"] == 0
    assert background._dispatch_pending_wakeups(tmp_path, state) is None


def test_debug_can_wake_for_each_distinct_checkpoint(tmp_path, queue_calls):
    state = quiet_state(notification_profile="debug")
    for index in range(4):
        value = snapshot()
        workdir = state["settings"]["workdirs"][0]
        value["jobs"]["lookup_by_job"]["41544"].update(WorkDir=workdir, allocation_epoch="one")
        value["progress"][0].update(resolved_workdir=workdir, files={"CONTCAR": {"size": 10, "mtime_epoch_seconds": index}}, oszicar_tail=f"{index + 1} F= -10")
        background.monitor_tick(tmp_path, state, lambda _args, value=value: value)
    assert len(queue_calls) == 3


@pytest.mark.parametrize("notify_recovery", [False, True])
def test_recovery_message_is_opt_in_and_abnormal_recurrence_is_cooled(tmp_path, queue_calls, notify_recovery):
    state = quiet_state(abnormal_min_consecutive=1, recovery_notifications=notify_recovery)

    def abnormal(_args):
        value = snapshot(fatal_markers=[{"marker": "BRMIX"}])
        value["progress"] = []
        return value

    background.monitor_tick(tmp_path, state, abnormal)
    background.monitor_tick(tmp_path, state, lambda _args: snapshot())
    background.monitor_tick(tmp_path, state, abnormal)
    assert len(queue_calls) == (2 if notify_recovery else 1)
    # Read back from the DB as after restart; successful deliveries still block duplicates.
    background._atomic_json(tmp_path / "state.json", state)
    restored = background._read_state(tmp_path)
    background.monitor_tick(tmp_path, restored, abnormal)
    assert restored["queued_count"] == len(queue_calls) and restored["wake_count"] == 0


def test_suppressed_terminal_after_convergence_settles_delivery_window(tmp_path, queue_calls):
    state = quiet_state()
    state["settings"].update(submission_followup=True, codex_thread_id="thread.test")
    background.monitor_tick(tmp_path, state, lambda _args: convergence_snapshot(tmp_path, state))
    background.monitor_tick(tmp_path, state, lambda _args: convergence_snapshot(tmp_path, state, job_state="COMPLETED"))
    assert state["status"] == "completed"
    assert len(queue_calls) == 1


def test_convergence_transport_batches_remain_bounded():
    from servers import remote_monitor_snapshot as remote

    workdirs = [f"/scratch/project/calculations/model_relax_{index:02}" for index in range(8)]
    batches = remote._monitor_request_batches(
        ["123"], workdirs, 32, include_parser_files=False, include_convergence_evidence=True,
    )
    assert [path for _, paths in batches for path in paths] == workdirs
    for jobs, paths in batches:
        command = remote.build_remote_vasp_monitor_snapshot_script(jobs, paths, 32, include_convergence_evidence=True)
        assert len(remote.quote_linux(command).encode("utf-8")) + 128 <= remote.MONITOR_REMOTE_COMMAND_MAX_CHARS


def test_concurrent_updates_merge_and_keep_handled_events(monitor_context, monkeypatch, queue_calls):
    project, evidence = monitor_context
    monkeypatch.setattr(__import__('project_monitor_control'), "_spawn_worker", lambda _: 99999)
    monkeypatch.setattr(__import__('project_monitor_registration'), "_spawn_worker", lambda _: 99999)
    monkeypatch.setattr(__import__('project_monitor_control'), "_worker_is_alive", lambda _: True)
    monkeypatch.setattr(__import__('project_monitor_process'), "_worker_is_alive", lambda _: True)
    monkeypatch.setattr(__import__('project_monitor_registration'), "_worker_is_alive", lambda _: True)
    monkeypatch.setattr(__import__('project_monitor_config'), "_codex_cli_path", lambda: "/usr/bin/codex")
    started = background.background_monitor_control(start_arguments(project, codex_thread_id="thread.test"))
    directory = evidence / "background-monitors" / started["monitor_id"]
    state = background._read_state(directory)
    background.monitor_tick(directory, state, lambda _args: snapshot(job_state="COMPLETED"))
    background._save_worker_state(directory, state)
    event_id = background._load_events(directory)[0]["event_id"]
    common = {"project_root": str(project), "monitor_id": started["monitor_id"]}
    background.background_monitor_control({**common, "action": "acknowledge", "event_ids": [event_id]})
    original_deadline = state["deadline"]
    with ThreadPoolExecutor(max_workers=2) as workers:
        futures = [workers.submit(background.background_monitor_control, {**common, "action": "update", **change}) for change in (
            {"cooldown_seconds": 42}, {"poll_seconds": 45},
        )]
        assert all(future.result()["status"] == "updated" for future in futures)
    restored = background._read_state(directory)
    assert restored["settings"]["cooldown_seconds"] == 42
    assert restored["settings"]["poll_seconds"] == 45
    assert restored["settings_revision"] == 2
    assert restored["deadline"] == original_deadline
    assert background._load_events(directory)[0]["handled"] is True
    assert background._dispatch_pending_wakeups(directory, restored) is None
    status = background.background_monitor_control({**common, "action": "status"})["monitor"]
    assert status["sampled_count"] == 1
    assert status["wake_count"] == 1
    assert status["last_sampled_at"]
    assert status["last_notified_at"]
    assert status["effective_notification_profile"] == "quiet_science"
    assert len(queue_calls) == 1


def test_accounting_start_time_keeps_convergence_and_terminal_on_same_allocation(tmp_path, queue_calls):
    from servers.remote_cluster import parse_sacct_jobs

    state = quiet_state()
    value = convergence_snapshot(tmp_path, state)
    job = value["jobs"]["lookup_by_job"]["41544"]
    job.pop("allocation_epoch")
    background.monitor_tick(tmp_path, state, lambda _args: value)
    ended = convergence_snapshot(tmp_path, state, job_state="COMPLETED")
    workdir = state["settings"]["workdirs"][0]
    ended["jobs"]["lookup_by_job"]["41544"] = parse_sacct_jobs(
        "JobID|State|WorkDir|Start|Submit|\n41544|COMPLETED|" + workdir + "|2026-11-01T00:00:00Z|2026-10-31T23:59:00Z|"
    )[0]
    background.monitor_tick(tmp_path, state, lambda _args: ended)
    assert len(queue_calls) == 1


def test_nullable_and_nested_scientific_profile_refs_resolve():
    from jsonschema import Draft202012Validator

    control_schema = background.background_monitor_tools()[0].input_schema
    assert "snapshot_ref" in control_schema["properties"]
    Draft202012Validator(control_schema).validate({"action": "update", "scientific_profile": None})
    schema = {"type": "object", "properties": {"monitor_options": background.submission_monitor_options_schema()}}
    profile = {
        "profile_id": "vasp.intact-adsorbate-identity", "profile_version": "1.0.0",
        "task_intent": "Keep H2 intact", "workdir": "/scratch/run",
        "adsorbate_atoms": [{"index": 0, "element": "H"}, {"index": 1, "element": "H"}],
        "required_bonds": [{"atom_i": 0, "atom_j": 1, "max_distance_angstrom": 1.0, "evidence_ref": "intent"}],
        "evidence_refs": [{"evidence_id": "intent", "evidence_kind": "user_intent", "citation": "H2 input", "scope": "one run", "version_or_date": "2026-11-27"}],
    }
    Draft202012Validator(schema).validate({"monitor_options": {"scientific_profile": profile}})



@pytest.mark.parametrize("ending", ["FAILED", "CANCELLED", "requeued", "advancing"])
def test_recovery_requires_observed_output_in_same_running_allocation(tmp_path, queue_calls, ending):
    state = quiet_state(abnormal_min_consecutive=1, recovery_notifications=True)
    path = "/calc/sample"
    state["settings"]["workdirs"] = [path]

    def poll(label):
        terminal = label in {"FAILED", "CANCELLED"}
        value = snapshot(job_state=label if terminal else "RUNNING")
        value["jobs"]["lookup_by_job"]["41544"].update(
            WorkDir=path, allocation_epoch="next" if label == "requeued" else "first",
        )
        value["progress"][0].update(workdir=path, outcar_tail="DAV: 5")
        if label == "bad" or terminal:
            value["fatal_markers"] = [{"marker": "BRMIX", "source_refs": [f"progress:{path}:outcar_tail"]}]
            value["progress"][0]["outcar_tail"] = "BRMIX"
        if label == "offline":
            value.update(status="failed", transport_receipt={"status": "failed"}, progress=[])
            value["jobs"]["lookup_by_job"]["41544"] = None
        if label == "missing_tail":
            value["progress"][0].pop("outcar_tail")
        background.monitor_tick(tmp_path, state, lambda _: value)

    def recoveries():
        return [e for e in background._load_events(tmp_path) if e["event_type"] == "recovered"]

    poll("bad")
    assert len(queue_calls) == 1
    if ending not in {"FAILED", "CANCELLED"}:
        poll("offline")
        poll("missing_tail")
        assert not recoveries() and not state.get("terminal_jobs")
        background._atomic_json(tmp_path / "state.json", state)
        state = background._read_state(tmp_path)
    poll(ending)
    if ending == "advancing":
        poll(ending)
        assert len(recoveries()) == 1 and len(queue_calls) == 2
    else:
        assert not recoveries()
        if ending != "requeued":
            assert state["terminal_jobs"] == {"41544": ending}


def test_stall_recovery_waits_for_actual_progress(tmp_path, queue_calls):
    state = quiet_state(stalled_min_consecutive=3, recovery_notifications=True)
    for label in ("steady", "steady", "steady", "unavailable", "steady", "advanced"):
        sample = snapshot()
        sample["jobs"]["lookup_by_job"]["41544"]["allocation_epoch"] = "same"
        if label == "unavailable":
            sample["progress"] = []
        if label == "advanced":
            sample["progress"][0]["oszicar_tail"] = "2 F= -10.1"
        background.monitor_tick(tmp_path, state, lambda _, sample=sample: sample)
        events = [e for e in background._load_events(tmp_path) if e["event_type"] == "recovered"]
        assert len(events) == int(label == "advanced")
    assert len(queue_calls) == 2
