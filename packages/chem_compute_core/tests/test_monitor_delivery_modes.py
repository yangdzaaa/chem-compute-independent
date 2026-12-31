"""Delivery guarantees for a monitor bound to one existing Codex thread."""
from __future__ import annotations

import asyncio
import os
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))

import monitor_notifications as notifications
import project_background as background
import project_monitor_codex as codex
import project_monitor_delivery as delivery
import project_monitor_handoff as handoff
import test_project_background as fixtures
from project_monitor_values import sdk_monitor_thread_binding

monitor_context = fixtures.monitor_context


@pytest.fixture
def monitor(monitor_context, monkeypatch):
    project, _ = monitor_context
    args = {"monitor_id": "monitor.test", "project_root": str(project)}
    directory = background._monitor_directory(args, args["monitor_id"])
    directory.mkdir(parents=True)
    monkeypatch.setenv("CODEX_APP_RUNTIME_CLI_PATH", sys.executable)
    monkeypatch.setenv(codex.SOCKET_ENV, str(directory / "unavailable.sock"))
    state = fixtures.monitor_state()
    settings = background._validated_start({
        "target": "default", "monitor_kind": "slurm", "job_ids": ["123"],
        "codex_thread_id": "thread.test", "notification_profile": "debug",
    })
    state.update(
        project_root=str(project), settings=settings, notification_policy_version=1,
        codex_wakeup={"enabled": True, "thread_id": "thread.test", "cli_path": sys.executable},
    )
    background._atomic_json(directory / "state.json", state)
    monkeypatch.setattr("project_monitor_process._worker_is_alive", lambda _: True)
    monkeypatch.setattr("project_monitor_control._worker_is_alive", lambda _: True)
    return args, directory, state


def emit(directory, kind, eid, *, eligible=True):
    assert background._append_event(directory, {
        "monitor_id": "monitor.test", "event_id": eid, "event_type": kind, "details": {},
        "observed_at": "2026-12-31T00:00:01+00:00", "dedupe_key": eid,
        "notification": {"eligible": eligible, "scope": eid, "episode": 1},
    })


def test_submission_and_control_modes_have_one_schema_and_default(monitor):
    _, _, state = monitor
    assert state["settings"]["delivery_mode"] == "auto"
    schema = background.submission_monitor_options_schema()["properties"]["delivery_mode"]
    assert schema["default"] == "auto" and set(schema["enum"]) == {"auto", "direct", "queue"}
    assert background.background_monitor_tools()[0].input_schema["properties"]["delivery_mode"] == schema
    for value in ("", "all", False, {}, None):
        with pytest.raises(ValueError, match="delivery_mode"):
            notifications.notification_settings({"delivery_mode": value})


def test_queue_resume_warning_is_not_acknowledgement(monitor, monkeypatch):
    args, directory, state = monitor
    emit(directory, "checkpoint_updated", "checkpoint")
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: calls.append(cmd) or SimpleNamespace(
        returncode=0, stdout="queued", stderr="Warning: could not resume thread",
    ))
    r = delivery._dispatch_pending_wakeups(directory, state)
    assert r["status"] == "queued" and r["resume_warning"]
    assert state["wake_count"] == 0 and state["queued_count"] == 1
    assert state["awaiting_acknowledgement"] and r["resume_status"] == "failed"
    assert delivery._dispatch_pending_wakeups(directory, state) is None and len(calls) == 1
    for _ in range(2):
        receipt = background.background_monitor_control(dict(args, action="acknowledge", event_ids=["checkpoint"]))
        assert receipt["status"] == "acknowledged"
    status = background.background_monitor_control(dict(args, action="status"))
    assert status["monitor"]["wake_count"] == 1
    assert status["monitor"]["delivery_status"] == "acknowledged"
    assert status["monitor"]["queued_count"] == 1
    assert not status["monitor"]["awaiting_acknowledgement"]


@pytest.mark.parametrize("fresh", [True, False])
def test_worker_loss_after_attempt_never_sends_a_second_copy(monitor, monkeypatch, fresh):
    _, directory, state = monitor
    emit(directory, "terminal", "terminal")
    from project_monitor_store import _append_wakeup_receipt, _load_wakeup_receipts
    from project_monitor_values import _utc_now

    _append_wakeup_receipt(directory, dict(
        status="attempting", batch_id="old", attempt_id="one", event_ids=["terminal"],
        attempted_at=_utc_now() if fresh else "2001-01-01T00:00:00+00:00",
    ))
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_k: pytest.fail("blind retransmission"))
    state.update(status="delivery_pending", delivery_deadline=time.time()+90)
    assert delivery._dispatch_pending_wakeups(directory, state) is None
    assert delivery._finish_delivery_if_settled(directory, state) == "delivery_uncertain"
    assert delivery._latest_attempts(directory)[0]["status"] == "uncertain"
    assert delivery._dispatch_pending_wakeups(directory, state) is None
    assert [row["status"] for row in _load_wakeup_receipts(directory)] == ["attempting", "uncertain"]


def test_mixed_events_keep_policy_and_recovery_does_not_repeat(monitor, monkeypatch):
    args, directory, state = monitor
    sent = []
    urgent = {"terminal", "walltime_budget_risk", "scientific_converged", "stalled",
              "scientific_identity_violation_persistent", "worker_failed", "scf_consecutive_failures"}
    routine = {"scheduler_state_changed", "checkpoint_updated", "neb_images_advanced"}
    for kind in sorted(routine | urgent):
        emit(directory, kind, kind)
    emit(directory, "abnormal", "suppressed", eligible=False)
    monkeypatch.setattr(delivery, "send_direct", lambda thread, msg, _: sent.append((thread, msg)) or {
        "status": "steered", "turn_id": "existing",
    })
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: sent.append((cmd[3], cmd[5])) or
                        SimpleNamespace(returncode=0, stdout="queued", stderr=""))
    delivery._dispatch_pending_wakeups(directory, state)
    assert [thread for thread, _ in sent] == ["thread.test"] * 2
    assert all("suppressed" not in text for _, text in sent)
    first, second = delivery._latest_attempts(directory)
    assert first["status"] == "steered" and set(first["event_ids"]) == urgent
    assert second["status"] == "queued" and set(second["event_ids"]) == routine
    assert state["wake_count"] == 0 and state["unacknowledged_event_count"] == len(urgent | routine)
    with sdk_monitor_thread_binding("thread.other"):
        with pytest.raises(ValueError, match="thread_mismatch"):
            background.background_monitor_control(dict(args, action="acknowledge", event_ids=["terminal"]))
        with pytest.raises(ValueError, match="thread_mismatch"):
            background.background_monitor_control(dict(args, action="update", delivery_mode="queue"))
    control = background.background_monitor_control
    with sdk_monitor_thread_binding("thread.test"):
        control(dict(args, action="acknowledge", event_ids=["terminal"]))
        assert control(dict(args, action="status"))["monitor"]["wake_count"] == 0
        assert not control(dict(args, action="events", event_ids=["terminal"]))["events"]
        query = dict(args, action="events", event_ids=["terminal"], unhandled_only=False)
        event, = control(query)["events"]
        assert event["acknowledged_by_thread_id"] == "thread.test"
        control(dict(args, action="acknowledge", event_ids=sorted(urgent)))
        status = control(dict(args, action="status"))["monitor"]
        assert status["wake_count"] == 1 and status["unacknowledged_event_count"] == len(routine)
        update = control(dict(args, action="update", delivery_mode="direct"))
    assert update["settings"] == dict(state["settings"], delivery_mode="direct")
    restored = background._read_state(directory)
    assert delivery._dispatch_pending_wakeups(directory, restored) is None
    assert len(sent) == 2


@pytest.mark.parametrize("fault", ["timeout", "disconnect", "signal", "resume_failed", "empty", "unknown"])
def test_unconfirmed_queue_does_not_redeliver_after_restart(monitor, monkeypatch, fault):
    args, directory, state = monitor
    emit(directory, "terminal", "expiry")
    calls = []

    def send(command, **kw):
        calls.append(command)
        if fault == "timeout":
            raise subprocess.TimeoutExpired(command, 30)
        error = {
            "resume_failed": "Warning: failed to resume", "empty": "",
            "unknown": "failed while formatting result", "signal": "queue failed",
        }.get(fault, "connection reset")
        return SimpleNamespace(returncode=-15 if fault == "signal" else 1, stdout="", stderr=error)

    monkeypatch.setattr(subprocess, "run", send)
    state.update(status="delivery_pending", completion_reason="deadline_reached", task_complete=False)
    receipt = delivery._dispatch_pending_wakeups(directory, state)
    assert receipt["fallback_reason"] == "codex_app_server_socket_unavailable"
    assert receipt["status"] == "uncertain" and receipt["transport"] == "queue"
    assert delivery._finish_delivery_if_settled(directory, state) == "delivery_uncertain"
    assert "delivery_finished_at" not in state
    background._atomic_json(directory / "state.json", state)
    assert delivery._dispatch_pending_wakeups(directory, background._read_state(directory)) is None
    assert len(calls) == 1 and calls[0][3] == "thread.test"
    background.background_monitor_control(dict(args, action="acknowledge", event_ids=["expiry"]))
    settled = background.background_monitor_control(dict(args, action="status"))["monitor"]
    assert settled["status"] == "expired" and not settled["task_complete"]
    assert settled["last_wakeup"]["transport_status"] == "uncertain"
    assert settled["delivery_status"] == "acknowledged" and settled["wake_count"] == 1
    assert settled["delivery_finished_at"] and settled["uncertain_count"] == 0


def test_old_worker_must_report_support_before_hot_switch(monitor, monkeypatch):
    args, directory, state = monitor
    state["settings"].pop("delivery_mode")
    background._atomic_json(directory / "state.json", state)
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", args["project_root"])
    control = background.background_monitor_control
    result = control(dict(args, action="update", poll_seconds=100))
    assert result["delivery_mode"] == "queue" and "delivery_mode" not in result["settings"]
    request = dict(action="update", monitor_id=args["monitor_id"], delivery_mode="direct")
    assert control(request)["status"] == "worker_upgrade_required"
    from project_monitor_store import _write_heartbeat

    _write_heartbeat(directory, state)
    background._atomic_json(directory / "process.json", {"pid": os.getpid()+1})
    assert control(request)["status"] == "worker_upgrade_required"
    background._atomic_json(directory / "process.json", {"pid": os.getpid()})
    assert control(request)["delivery_mode"] == "direct"
    assert background._read_state(directory)["settings"] == dict(result["settings"], delivery_mode="direct")


def test_binding_conflict_never_invokes_either_transport(monitor, monkeypatch):
    _, directory, state = monitor
    state["sdk_resume_binding"] = {"thread_id": "different"}
    emit(directory, "terminal", "end")
    monkeypatch.setattr(delivery, "send_direct", lambda *_: pytest.fail("wrong thread"))
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_k: pytest.fail("fallback to wrong thread"))
    result = delivery._dispatch_pending_wakeups(directory, state)
    assert result["status"] == "failed" and result["failure_class"] == "codex_thread_binding_mismatch"


@pytest.mark.skipif(os.name != "posix", reason="Local Codex Unix-socket transport")
@pytest.mark.parametrize(("scenario", "expected"), [
    ("active", "steered"), ("idle", "started"), ("notLoaded", "queued"),
    ("reject", "queued"), ("close", "uncertain"), ("timeout", "uncertain"),
    ("wrong_turn", "uncertain"), ("wrong_thread", "failed"),
])
def test_local_server_contract_and_disconnects(monitor, monkeypatch, scenario, expected):
    from aiohttp import web

    _, directory, state = monitor
    emit(directory, "terminal", "final")
    requested, queued = [], []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: queued.append(cmd) or
                        SimpleNamespace(returncode=0, stdout="queued", stderr=""))
    monkeypatch.setattr(codex, "DIRECT_TIMEOUT_SECONDS", 0.5 if scenario == "timeout" else 5)

    async def handler(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        async for message in ws:
            data = message.json()
            method = data["method"]
            requested.append(data)
            result = {}
            if method == "initialized":
                continue
            if method == "thread/read":
                phase = scenario if scenario in {"idle", "notLoaded"} else "active"
                tid = "another" if scenario == "wrong_thread" else "thread.test"
                result = {"thread": {"id": tid, "status": {"type": phase}}}
            if method == "thread/turns/list":
                result = {"data": [{"id": "busy", "status": "inProgress"}]}
            if method in {"turn/start", "turn/steer"}:
                if scenario == "close":
                    await ws.close()
                    break
                if scenario == "timeout":
                    continue
                if scenario == "reject":
                    await ws.send_json({"id": data["id"], "error": {"code": -32601}})
                    continue
                result = ({"turn": {"id": "new", "status": "inProgress"}} if method == "turn/start"
                          else {"turnId": "other" if scenario == "wrong_turn" else "busy"})
            await ws.send_json({"method": "thread/status/changed", "params": {}})
            await ws.send_json({"id": data["id"], "result": result})
        return ws

    async def exercise(root):
        app = web.Application()
        app.router.add_get("/", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            path = root / "owner.sock"
            await web.UnixSite(runner, str(path)).start()
            alias = root / "control.sock"
            alias.symlink_to(path)
            monkeypatch.setenv(codex.SOCKET_ENV, str(alias))
            assert codex.control_socket() == path
            receipt = await asyncio.to_thread(delivery._dispatch_pending_wakeups, directory, state)
            if expected != "failed":
                assert await asyncio.to_thread(delivery._dispatch_pending_wakeups, directory, state) is None
            return receipt
        finally:
            await runner.cleanup()

    with tempfile.TemporaryDirectory(dir="/tmp") as root:
        receipt = asyncio.run(exercise(Path(root).resolve()))
    assert receipt["status"] == expected
    assert state["wake_count"] == 0
    assert len(queued) == int(expected == "queued")
    assert requested[2]["method"] == "thread/read" and requested[2]["params"] == {"threadId": "thread.test"}
    actions = [r for r in requested if r["method"].startswith("turn/")]
    if scenario in {"notLoaded", "wrong_thread"}:
        assert not actions
    else:
        assert len(actions) == 1
        action, = actions
        assert action["params"]["threadId"] == "thread.test"
        assert action["params"]["clientUserMessageId"] == receipt["attempt_id"]
        assert "event_ids=final" in action["params"]["input"][0]["text"]
        if scenario == "idle":
            assert action["method"] == "turn/start" and receipt["turn_id"] == "new"
        else:
            assert action["method"] == "turn/steer" and action["params"]["expectedTurnId"] == "busy"
    if queued:
        assert queued[0][3] == "thread.test" and queued[0][-2] == "--remote"
        assert receipt["fallback_reason"]


@pytest.mark.skipif(os.name != "posix", reason="Local Codex Unix-socket transport")
@pytest.mark.parametrize("reason", [
    None, "codex_app_server_unavailable", "codex_thread_not_active_or_idle",
])
def test_in_band_message_is_private_and_single_use(monitor, monkeypatch, reason):
    args, directory, state = monitor
    state["sdk_resume_binding"] = {"thread_id": "thread.test"}
    if reason:
        monkeypatch.setattr(delivery, "send_direct", lambda *_: {"fallback_reason": reason})
    emit(directory, "terminal", "alert")
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_k: pytest.fail("duplicate queue"))
    monkeypatch.setattr(handoff, "OFFER_SECONDS", 3)
    with tempfile.TemporaryDirectory(dir="/tmp") as root, ThreadPoolExecutor(max_workers=2) as pool:
        monkeypatch.setattr(handoff.tempfile, "gettempdir", lambda: root)
        monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", root)
        future = pool.submit(delivery._dispatch_pending_wakeups, directory, state)
        assert handoff.take_for_reply("another.thread") is None
        until = time.monotonic() + 2
        message = None
        while not message and time.monotonic() < until:
            message = handoff.take_for_reply("thread.test")
            if not message:
                time.sleep(0.01)
        receipt = future.result(timeout=5)
        assert message and "event_ids=alert" in message
        assert handoff.take_for_reply("thread.test") is None and not list(Path(root).iterdir())
        assert receipt["transport"] == "mcp_response" and receipt["status"] == "uncertain"
        assert delivery._dispatch_pending_wakeups(directory, state) is None
    background._atomic_json(directory / "state.json", state)
    with pytest.raises(ValueError, match="thread_mismatch"):
        background.background_monitor_control(dict(args, action="acknowledge", event_ids=["alert"]))
    with sdk_monitor_thread_binding("thread.test"):
        background.background_monitor_control(dict(args, action="acknowledge", event_ids=["alert"]))
    result = background.background_monitor_control(dict(args, action="status"))["monitor"]
    assert result["wake_count"] == 1 and result["last_wakeup"]["transport"] == "mcp_response"


@pytest.mark.skipif(os.name != "posix", reason="Unix-socket path checks")
def test_untrusted_endpoint_never_receives_a_message(monkeypatch):
    with tempfile.TemporaryDirectory(dir="/tmp") as root, socket.socket(socket.AF_UNIX) as endpoint:
        path = Path(root) / "test.sock"
        monkeypatch.setenv(codex.SOCKET_ENV, str(path))
        endpoint.bind(str(path))
        path.parent.chmod(0o777)
        try:
            assert codex.control_socket() is None and not codex.queue_target()
        finally:
            path.parent.chmod(0o700)
        loop = path.parent / "loop"
        loop.symlink_to(loop)
        monkeypatch.setenv(codex.SOCKET_ENV, str(loop))
        assert codex.control_socket() is None


def test_control_socket_only_supports_direct_registration(monitor, monkeypatch):
    monkeypatch.setattr("project_monitor_config._codex_cli_path", lambda: None)
    monkeypatch.setattr("project_monitor_config.control_socket", lambda: Path("/private/fixture"))
    args = dict(target="test", monitor_kind="slurm", job_ids=["125"], codex_thread_id="fixture")
    assert background._validated_start(dict(args, delivery_mode="direct"))["codex_cli_path"] is None
    for mode in ("auto", "queue"):
        with pytest.raises(ValueError, match="monitor_codex_cli_unavailable"):
            background._validated_start(dict(args, delivery_mode=mode))


@pytest.mark.parametrize("first_result", ["queued", "failed", "uncertain"])
def test_explicit_renewal_has_its_own_deadline_receipt(monitor, monkeypatch, first_result):
    """An old expiry must not absorb its replacement or exhaust its send budget."""
    args, directory, state = monitor
    state["settings"].update(delivery_mode="queue", cooldown_seconds=3600, wake_on=["monitor_completed"],
                             job_ids=["123", "124"])
    state.update(deadline=time.time() - 1)
    sent = []

    def queue(*_):
        sent.append(True)
        return {"status": first_result}

    monkeypatch.setattr(delivery, "_queue", queue)
    monkeypatch.setattr("project_monitor_control._worker_is_alive", lambda _: False)
    monkeypatch.setattr("project_monitor_control._spawn_worker", lambda _: 123)
    control = background.background_monitor_control
    renewal = dict(args, action="recover", max_seconds=180)

    def expire(current):
        result = background.monitor_tick(
            directory, current, lambda _: pytest.fail("deadline must not poll"), now=current["deadline"] + 1,
        )
        background._atomic_json(directory / "state.json", result)
        return result

    state = expire(state)
    if first_result == "failed":
        state = expire(expire(state))
        assert state["status"] == "delivery_failed" and len(sent) == 3
    else:
        assert len(sent) == 1
    first, = control(dict(args, action="events"))["events"]
    assert first["details"]["remaining_job_ids"] == ["123", "124"]
    if first_result == "uncertain":
        assert control(renewal)["status"] == "not_recoverable"
    if first_result != "failed":
        control(dict(args, action="acknowledge", event_ids=[first["event_id"]]))
    assert control(dict(args, action="recover"))["status"] == "not_recoverable"
    resumed = control(renewal)
    assert resumed["status"] == "recovered" and not resumed["remote_job_changed"]
    first_result = "queued"
    prior = len(sent)
    restored = background._read_state(directory)
    restored["terminal_jobs"] = {"123": "FAILED"}
    second = expire(restored)
    assert second["status"] == "expired" and len(sent) == prior + 1
    assert second["last_event_id"] != first["event_id"]
    # Replaying the same deadline after an interrupted state write remains idempotent.
    second.update(status="starting", recovery_count=3)
    expire(second)
    assert len(sent) == prior + 1
    history = control(dict(args, action="events", unhandled_only=False))["events"]
    assert len(history) == 2
    assert history[0]["details"] == first["details"]
    assert history[1]["details"]["remaining_job_ids"] == ["124"]
    assert history[1]["notification"]["eligible"]
