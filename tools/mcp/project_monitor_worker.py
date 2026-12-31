"""Polling and advancing existing persisted monitors through explicit stages."""
from __future__ import annotations

import hashlib
import time
import uuid
from pathlib import Path

from chem_mcp_shared import JsonDict
from monitor_notifications import apply_notification_policy
from project_monitor_delivery import (
    _dispatch_pending_wakeups,
    _finish_delivery_if_settled,
    _refresh_notification_delivery,
)
from project_monitor_events import _candidate_events, _snapshot_summary, _vasp_scientific_progress
from project_monitor_observation import (
    _apply_convergence_evidence,
    _apply_scientific_profile,
    _snapshot_provider,
    reconcile_monitor_jobs,
)
from project_monitor_process import _block_changed_worker, _source_fingerprint, _worker_failure_key
from project_monitor_store import (
    _append_events,
    _append_lifecycle_event,
    _atomic_json,
    _file_lock,
    _load_events,
    _read_state,
    _reload_monitor_settings,
    _save_worker_state,
    _stored_json,
    _suppressed_event_count,
    _write_heartbeat,
)
from project_monitor_values import (
    DELIVERY_RETRY_INTERVAL_SECONDS,
    MONITOR_RESUME_VERSION,
    RECOVERY_ACTIVE_STATES,
    TERMINAL_DELIVERY_GRACE_SECONDS,
    TERMINAL_STATES,
    _json_bytes,
    _state_name,
    _utc_now,
)
from servers.remote_monitor_snapshot import DEFAULT_MONITOR_LINES


def monitor_tick(
    directory: Path,
    state: JsonDict,
    snapshot_provider,
    *,
    now: float | None = None,
) -> JsonDict:
    now = time.time() if now is None else now
    _reload_monitor_settings(directory, state)
    _refresh_notification_delivery(directory, state)
    if (
        state.get("stop_requested") is True or (directory / "stop").exists()
        or (_stored_json(directory / "state.json") or {}).get("stop_requested")
    ):
        state.update(status="stopped", stop_requested=True, updated_at=_utc_now())
        return state
    if state.get("status") == "delivery_pending":
        _dispatch_pending_wakeups(directory, state)
        _finish_delivery_if_settled(directory, state, now=now)
        return state
    settings = state["settings"]
    observation_revision = state.get("observation_revision")
    needs_delivery_window = settings.get("monitor_kind") == "slurm" or (
        (settings.get("submission_followup") or settings.get("delivery_mode"))
        and settings.get("codex_thread_id")
    )
    if now >= float(state["deadline"]):
        # A worker restart replays the same window. Only an explicit renewal
        # gets a fresh event, notification cooldown and acknowledgement.
        marker = f"renewal:{state['renewal_count']}" if state.get("renewal_count") else ""
        key = f"{state['monitor_id']}|monitor_completed|deadline"
        if marker:
            key += "|" + marker
        event = {
            "event_id": uuid.uuid4().hex,
            "monitor_id": str(state["monitor_id"]),
            "event_type": "monitor_completed",
            "severity": "info",
            "observed_at": _utc_now(),
            "dedupe_key": hashlib.sha256(key.encode()).hexdigest(),
            "details": {
                "reason": "deadline_reached",
                **({"marker": marker} if marker else {}),
                "poll_count": state.get("poll_count", 0),
                "remaining_job_ids": sorted(
                    set(state["settings"]["job_ids"])
                    - set((state.get("terminal_jobs") or {}).keys())
                ),
                "task_complete": False,
            },
            "handled": False,
        }
        apply_notification_policy(state, [event], now=now)
        _append_lifecycle_event(directory, state, event)
        state["suppressed_event_count"] = _suppressed_event_count(directory)
        final_status = "delivery_pending" if needs_delivery_window else "expired"
        state.update(
            status=final_status,
            completion_reason="deadline_reached",
            task_complete=False,
            last_event_id=event["event_id"],
            updated_at=_utc_now(),
        )
        if final_status == "delivery_pending":
            state["delivery_deadline"] = now + TERMINAL_DELIVERY_GRACE_SECONDS
        _dispatch_pending_wakeups(directory, state)
        _finish_delivery_if_settled(directory, state, now=now)
        return state
    arguments = {
        **state["settings"],
        "timeout_seconds": min(
            300, max(30, int(settings["poll_seconds"])), max(1, int(float(state["deadline"]) - now)),
        ),
    }
    if state["settings"].get("monitor_kind", "vasp") == "vasp":
        arguments.update(
            _adaptive_sampling=True,
            include_parser_files=False,
            include_structure_files=bool(state["settings"].get("scientific_profile")),
            lines=DEFAULT_MONITOR_LINES,
            include_convergence_evidence=bool(settings.get("notification_policy_version")),
        )
    try:
        snapshot = snapshot_provider(arguments)
        if not isinstance(snapshot, dict):
            raise TypeError("monitor_snapshot_result_invalid")
    except Exception as exc:
        snapshot = {"status": "failed", "error": {"failure_class": type(exc).__name__}}
    # The remote read may span a control request. Never publish stale evidence
    # or declare the new job set terminal from a poll of the previous set.
    if (directory / "stop").exists() or (_stored_json(directory / "state.json") or {}).get("stop_requested"):
        state.update(status="stopped", stop_requested=True, updated_at=_utc_now())
        return state
    if _reload_monitor_settings(directory, state) and observation_revision != state.get("observation_revision"):
        return state
    snapshot = reconcile_monitor_jobs(
        state["settings"], snapshot,
        array_members=state.setdefault("slurm_array_members", {}) if settings.get("monitor_kind") == "slurm" else None,
    )
    if state["settings"].get("monitor_kind", "vasp") == "vasp":
        _apply_scientific_profile(state, snapshot)
        snapshot["scientific_progress"] = _vasp_scientific_progress(
            snapshot, state["settings"], previous_summary=state.get("last_summary"),
        )
        if settings.get("notification_policy_version"):
            _apply_convergence_evidence(state, snapshot)
    serialized = _json_bytes(snapshot)
    snapshot_sha256 = hashlib.sha256(serialized).hexdigest()
    _atomic_json(directory / "latest_snapshot.json", snapshot)
    state["poll_count"] = int(state.get("poll_count") or 0) + 1
    state["sampled_count"] = state["poll_count"]
    state["last_snapshot_sha256"] = snapshot_sha256
    state["last_observed_at"] = snapshot.get("observed_at") or _utc_now()
    state["last_sampled_at"] = state["last_observed_at"]
    summary = _snapshot_summary(snapshot)
    # Scientific evidence can be partial while every exact scheduler state is
    # readable. Keep that useful observation independently of full-snapshot health.
    if (
        summary.get("transport_status") == "completed"
        and state["settings"]["job_ids"]
        and all(summary["job_states"].get(job_id) not in {None, "", "UNKNOWN"}
                for job_id in state["settings"]["job_ids"])
    ):
        state["last_status_sampled_at"] = state["last_sampled_at"]
        if snapshot.get("status") == "completed":
            state["last_valid_sampled_at"] = state["last_sampled_at"]
    state["last_snapshot_status"] = snapshot.get("status")
    if snapshot.get("status") in {"failed", "partial", "blocked"}:
        state["consecutive_observation_failures"] = int(state.get("consecutive_observation_failures") or 0) + 1
    else:
        state["consecutive_observation_failures"] = 0
    candidates = _candidate_events(state, snapshot, snapshot_sha256)
    apply_notification_policy(state, candidates, now=now, snapshot=snapshot)
    state["last_summary"] = summary
    terminal_jobs = state.setdefault("terminal_jobs", {})
    lookup = (snapshot.get("jobs") or {}).get("lookup_by_job") or {}
    # A missing lookup is not proof of completion. Clear any cached terminal
    # observation so a later allocation or accounting result must be observed.
    for requested_job_id in state["settings"]["job_ids"]:
        record = lookup.get(requested_job_id)
        if record is None or _state_name(record) not in TERMINAL_STATES:
            terminal_jobs.pop(str(requested_job_id), None)
    for event in candidates:
        if event["event_type"] == "terminal":
            job_id = str(event["details"].get("job_id") or "")
            if job_id:
                terminal_jobs[job_id] = event["details"].get("scheduler_state")
    requested_job_ids = set(state["settings"]["job_ids"])
    terminal_event_detected = bool(requested_job_ids) and requested_job_ids.issubset(
        terminal_jobs
    )
    emitted = _append_events(directory, candidates, snapshot)
    if emitted:
        state["last_event_id"] = emitted[-1]["event_id"]
    state["updated_at"] = _utc_now()
    unhandled_events = _load_events(directory, limit=None)
    state["suppressed_event_count"] = _suppressed_event_count(directory, unhandled_events)
    has_unhandled_events = any(not event.get("handled") and (event.get("notification") or {}).get("eligible", True) for event in unhandled_events)
    if terminal_event_detected:
        state["completion_reason"] = "all_jobs_terminal"
        if needs_delivery_window:
            state["status"] = "delivery_pending"
            state["delivery_deadline"] = now + TERMINAL_DELIVERY_GRACE_SECONDS
        else:
            state["status"] = "completed"
    elif has_unhandled_events:
        state["status"] = "event_ready"
    elif float(state["deadline"]) <= now + int(state["settings"]["poll_seconds"]):
        state["status"] = "running"
    else:
        state["status"] = "monitoring"
    wakeup = _dispatch_pending_wakeups(directory, state)
    if wakeup is not None:
        state["last_wakeup"] = wakeup
    _finish_delivery_if_settled(directory, state, now=now)
    return state


def _sdk_resume_thread(state: JsonDict) -> str | None:
    binding = state.get("sdk_resume_binding")
    settings = state.get("settings")
    wakeup = state.get("codex_wakeup")
    if not all(isinstance(value, dict) for value in (binding, settings, wakeup)):
        return None
    thread_id = binding.get("thread_id")
    if (
        not isinstance(thread_id, str)
        or not thread_id
        or thread_id != settings.get("codex_thread_id")
        or thread_id != wakeup.get("thread_id")
        or wakeup.get("enabled") is not True
    ):
        return None
    return thread_id


def run_worker(directory: Path) -> None:
    with _file_lock(directory / "worker.lock"):
        state = _read_state(directory)
        if state.get("status") not in RECOVERY_ACTIVE_STATES:
            return
        try:
            _write_heartbeat(directory, state)
            fingerprint = _source_fingerprint()
            if fingerprint != state.get("source_sha256"):
                binding = state.get("sdk_resume_binding")
                if (
                    _sdk_resume_thread(state)
                    and binding.get("version") == MONITOR_RESUME_VERSION
                    and state["settings"].get("monitor_kind") in {"slurm", "vasp"}
                ):
                    state.update(source_sha256=fingerprint, updated_at=_utc_now())
                    _save_worker_state(directory, state)
                else:
                    _block_changed_worker(directory, state)
                    return
            while True:
                revision = state.get("settings_revision")
                state = monitor_tick(directory, state, _snapshot_provider)
                _write_heartbeat(directory, state)
                if state.get("status") == "delivery_pending":
                    delivery_status = _finish_delivery_if_settled(directory, state)
                    if delivery_status == "delivery_pending":
                        _save_worker_state(directory, state)
                        if state["status"] == "stopped":
                            return
                        time.sleep(DELIVERY_RETRY_INTERVAL_SECONDS)
                        continue
                _save_worker_state(directory, state)
                if state["status"] not in RECOVERY_ACTIVE_STATES:
                    return
                if revision != state.get("settings_revision"):
                    continue
                interval = int(state["settings"]["poll_seconds"])
                for _ in range(interval):
                    if (
                        _reload_monitor_settings(directory, state)
                        or (directory / "stop").exists()
                        or time.time() >= float(state["deadline"])
                    ):
                        break
                    time.sleep(1)
        except BaseException as exc:
            # monitor_tick mutates state before persisting its events. A
            # failed poll cannot become the new checkpoint via this handler.
            state = _read_state(directory)
            error = f"worker_crash:{type(exc).__name__}"
            event = {
                "event_id": uuid.uuid4().hex,
                "monitor_id": str(state["monitor_id"]),
                "event_type": "worker_failed",
                "severity": "error",
                "observed_at": _utc_now(),
                "dedupe_key": _worker_failure_key(state, error),
                "details": {"failure_class": error},
                "handled": False,
            }
            _append_lifecycle_event(directory, state, event)
            state.update(interrupted_monitor_status=state["status"], calculation_status="unknown",
                         status="failed", error=error, last_event_id=event["event_id"], updated_at=_utc_now())
            wakeup = _dispatch_pending_wakeups(directory, state)
            if wakeup is not None:
                state["last_wakeup"] = wakeup
            _save_worker_state(directory, state)
            raise
