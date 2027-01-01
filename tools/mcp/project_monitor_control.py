"""Existing monitor status, update, stop and snapshot tool actions."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path

import monitor_storage
from chem_mcp_shared import JsonDict
from monitor_notifications import NOTIFICATION_FIELDS, validate_delivery_mode
from project_monitor_config import _monitor_directory, _validated_start
from project_monitor_delivery import _refresh_notification_delivery, acknowledge_events
from project_monitor_process import (
    _finalize_requested_stop,
    _refresh_worker_state,
    _spawn_worker,
    _worker_is_alive,
)
from project_monitor_registration import (
    _recovery_binding_error,
    _start,
    recover_background_monitors,
)
from project_monitor_review import assess_events
from project_monitor_store import (
    _append_registry_event,
    _atomic_json,
    _file_lock,
    _load_events,
    _observation_changed,
    _read_state,
    _reload_monitor_settings,
    _stored_json,
    _suppressed_event_count,
    _worker_receipt,
)
from project_monitor_values import (
    MAX_RUNTIME_SECONDS,
    _json_bytes,
    _parse_utc_timestamp,
    _recoverable_monitor,
    _recovering_status,
    _utc_now,
    current_sdk_monitor_thread,
)
from servers.authorization import EVIDENCE_ROOT_ENV, configured_authorization_context


def _resolve_delivery_update(arguments: JsonDict, monitor_id: str) -> JsonDict:
    """Find an existing binding without inferring a project from the server cwd."""
    root = os.environ.get("CHEM_COMPUTE_PROJECT_ROOT")
    if root and Path(root).is_absolute():
        return {**arguments, "project_root": root}
    thread = current_sdk_monitor_thread()
    base = Path(os.environ.get(EVIDENCE_ROOT_ENV) or "")
    if not (thread and arguments.keys() == {"action", "monitor_id", "delivery_mode"}
            and base.is_absolute() and base.is_dir() and base.resolve() == base
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", monitor_id)):
        raise ValueError("monitor_project_root_required")
    # Probe the exact ID only. Never follow a link, read another monitor,
    # create a project, or choose among multiple matches.
    scopes = [base]
    projects = base / "projects"
    if not projects.is_symlink() and projects.is_dir():
        scopes.extend(child for child in projects.iterdir() if re.fullmatch("[0-9a-f]{16}", child.name))
    matches = []
    for scope in scopes:
        parent = scope / "background-monitors"
        path = parent / monitor_id
        if not scope.is_symlink() and not parent.is_symlink() and path.is_dir() and path.resolve() == path:
            matches.append(path)
    if len(matches) != 1:
        raise ValueError("monitor_project_root_required")
    state = _read_state(matches[0])
    if ((state.get("sdk_resume_binding") or {}).get("thread_id") != thread
            or (state.get("codex_wakeup") or {}).get("thread_id") != thread
            or not state.get("project_root") or state.get("monitor_id") != monitor_id):
        raise ValueError("monitor_update_binding_mismatch")
    resolved = {**arguments, "project_root": state["project_root"]}
    context = configured_authorization_context(resolved, create_directories=False)
    if Path(context["evidence_root"]) != matches[0].parent.parent:
        raise ValueError("monitor_update_binding_mismatch")
    return resolved


def _update_monitor(directory: Path, arguments: JsonDict) -> JsonDict:
    allowed = {
        *NOTIFICATION_FIELDS,
        "wake_on",
        "poll_seconds",
        "scientific_profile",
        "stall_after",
        "walltime_minimum_loops",
        # Job membership can be reconciled in place.  The monitor identity,
        # thread binding and deadline stay attached to this worker.
        "job_ids",
        "workdirs",
        "queue_workdir_prefix",
        "remote_root",
    }
    unexpected = set(arguments) - allowed - {"action", "monitor_id", "project_root", "evidence_root"}
    if unexpected:
        raise ValueError("monitor_update_immutable_fields:" + ",".join(sorted(unexpected)))
    with _file_lock(directory / "wakeup.lock"), _file_lock(directory / "settings.lock"):
        state = _read_state(directory)
        if state.get("stop_requested"):
            return {"status": state["status"], "monitor_id": state["monitor_id"], "stop_requested": True}
        if not state.get("notification_policy_version") and _worker_is_alive(directory) is not False:
            return {"status": "worker_upgrade_required", "monitor_id": state["monitor_id"],
                    "reason": "正在运行的旧版进程不支持热更新; 保留其控制与读取, 升级工作进程后可使用同一监视器 ID。"}
        changes = {key: value for key, value in arguments.items() if key in allowed}
        thread = current_sdk_monitor_thread()
        bound = (state.get("codex_wakeup") or {}).get("thread_id")
        if "delivery_mode" in changes and thread and bound and bound != thread:
            raise ValueError("monitor_update_thread_mismatch")
        if ("delivery_mode" in changes and "delivery_mode" not in state["settings"]
                and _worker_is_alive(directory) is not False):
            # A new worker may be running with an unchanged legacy state.
            heartbeat = _worker_receipt(directory / "heartbeat.json") or {}
            process = _worker_receipt(directory / "process.json") or {}
            if not (heartbeat.get("supports_delivery_mode") is True
                    and heartbeat.get("monitor_id") == state["monitor_id"]
                    and type(process.get("pid")) is int and process["pid"] == heartbeat.get("pid")):
                return {"status": "worker_upgrade_required", "monitor_id": state["monitor_id"],
                        "reason": "尚未确认当前进程支持切换投递方式。保留原监控和作业。"}
        settings = _updated_settings(state["settings"], changes)
        observation_changed = _observation_changed(state["settings"], settings)
        if observation_changed:
            if state["status"] not in {"starting", "monitoring", "running", "event_ready"}:
                raise ValueError("monitor_membership_inactive")
            if reason := _recovery_binding_error(
                {**state, "settings": settings}, evidence_root=directory.parent.parent,
            ):
                raise ValueError(reason)
        revision = int(state.get("settings_revision") or 0) + 1
        _atomic_json(directory / "settings.json", {
            "revision": revision, "settings": settings, "updated_at": _utc_now(),
            "observation_revision": (
                revision if observation_changed else state.get("observation_revision", 0)
            ),
        })
        _reload_monitor_settings(directory, state)
        state["updated_at"] = _utc_now()
        _atomic_json(directory / "state.json", state)
        _append_registry_event(directory, action="updated")
        return {
            "status": "updated", "monitor_id": state["monitor_id"], "settings_revision": revision,
            "delivery_mode": settings.get("delivery_mode", "queue"),
            "deadline": datetime.fromtimestamp(state["deadline"], UTC).isoformat(),
            "settings": settings, "worker_reload": "next_poll_or_sleep_check",
            "remote_job_changed": False,
        }


def _updated_settings(previous: JsonDict, changes: JsonDict) -> JsonDict:
    if changes.keys() == {"delivery_mode"}:
        # Do not re-resolve executable paths or reselect policy defaults.
        mode = validate_delivery_mode(changes["delivery_mode"])
        if mode != "direct" and previous.get("codex_thread_id") and not previous.get("codex_cli_path"):
            raise ValueError("monitor_codex_cli_unavailable")
        return {**previous, "delivery_mode": mode}
    merged = {**previous, **changes}
    # Persisted options include VASP defaults even for Slurm-only workers.
    # Validate explicit overrides but do not replay those derived fields.
    if merged.get("monitor_kind") == "slurm":
        for field in ("stall_after", "walltime_minimum_loops"):
            if field not in changes:
                merged.pop(field, None)
    # An explicitly unbound registration must not adopt the updating process's chat.
    merged["codex_thread_id"] = merged.get("codex_thread_id") or ""
    for field in ("job_ids", "workdirs"):
        values = merged.get(field)
        if isinstance(values, list):
            merged[field] = list(dict.fromkeys(str(value).strip() for value in values))
    # Re-select profile defaults only when policy selection changes, never replay old events.
    if ("notification_profile" in changes or (
        "monitoring_intent" in changes and merged.get("notification_profile") != "custom"
    )) and "wake_on" not in changes:
        merged.pop("wake_on", None)
        for field in ("abnormal_min_consecutive", "stalled_min_consecutive", "identity_violation_min_consecutive", "cooldown_seconds", "notification_reason"):
            if field not in changes:
                merged.pop(field, None)
    elif "wake_on" in changes and "notification_profile" not in changes:
        merged["notification_profile"] = "custom"
    original_max = merged["max_seconds"]
    merged["max_seconds"] = max(original_max, merged.get("poll_seconds", 180))
    settings = _validated_start(merged)
    settings["max_seconds"] = original_max
    if previous.get("submission_followup"):
        settings["submission_followup"] = True
    if "delivery_mode" not in merged:
        # A policy update cannot upgrade a running legacy executable.
        settings.pop("delivery_mode", None)
    return settings


def _explicit_renewal(state: JsonDict, arguments: JsonDict) -> bool:
    """Only an explicit, bounded recover can reopen an expired observation."""
    # Failure to deliver an expiry notice must not strand an unfinished job.
    # An uncertain notification still requires acknowledgement before renewal.
    if state.get("status") not in {"expired", "delivery_failed"} or "max_seconds" not in arguments:
        return False
    if state.get("completion_reason") != "deadline_reached" or state.get("task_complete") is not False:
        return False
    if set(arguments) - {"action", "monitor_id", "project_root", "evidence_root", "max_seconds"}:
        raise ValueError("monitor_renewal_only_accepts_max_seconds")
    if (state.get("monitor_id") != arguments.get("monitor_id")
            or state.get("project_root") != str(Path(arguments["project_root"]).resolve())):
        raise ValueError("monitor_renewal_binding_mismatch")
    duration = arguments["max_seconds"]
    minimum = max(60, state["settings"]["poll_seconds"])
    if type(duration) is not int or not minimum <= duration <= MAX_RUNTIME_SECONDS:
        raise ValueError("monitor_max_seconds_out_of_range")
    return True


def _event_ids(arguments: JsonDict) -> list[str]:
    ids = arguments.get("event_ids")
    if (not isinstance(ids, list) or not 1 <= len(ids) <= 100
            or any(not isinstance(key, str) or not key.strip() for key in ids)
            or len(ids) != len(set(ids))):
        raise ValueError("monitor_event_ids_required_or_invalid")
    return ids


def background_monitor_control(arguments: JsonDict, *, read_only: bool = False) -> JsonDict:
    action = str(arguments.get("action") or "").strip().lower()
    if "review_samples" in arguments and action != "assess_events":
        raise ValueError("monitor_review_action_required")
    if read_only and action not in {"status", "snapshot", "assess_events"}:
        raise ValueError("read_only_monitor_action_required")
    if action == "start":
        return _start(arguments)
    if action == "recover_all":
        if "project_root" not in arguments:
            return recover_background_monitors(arguments.get("evidence_root"))
        from servers.authorization import configured_authorization_context

        if not str(arguments["project_root"] or "").strip():
            raise ValueError("monitor_project_root_required")
        context = configured_authorization_context(arguments, create_directories=False)
        return recover_background_monitors(
            context["evidence_root"], project_root=str(context["project_root"]),
        )
    monitor_id = str(arguments.get("monitor_id") or "")
    if action == "update" and "project_root" not in arguments:
        arguments = _resolve_delivery_update(arguments, monitor_id)
    directory = _monitor_directory(arguments, monitor_id)
    state = _read_state(directory)
    if action == "assess_events":
        return assess_events(directory, state, arguments)
    if action == "update":
        if (state.get("monitor_id") != monitor_id or (
            state.get("project_root") and state["project_root"] != str(Path(arguments["project_root"]).resolve())
        )):
            raise ValueError("monitor_update_binding_mismatch")
        return _update_monitor(directory, arguments)
    # Detecting a dead worker can dispatch pending wakeups. Acknowledge
    # under the delivery lock before any later status check can send them.
    if action not in {"recover", "stop", "acknowledge"} and not read_only:
        state = _refresh_worker_state(directory, state)
    if action == "recover":
        if state.get("status") == "delivery_uncertain":
            _refresh_notification_delivery(directory, state)
        if not _recoverable_monitor(state) and not _explicit_renewal(state, arguments):
            return {
                "status": "not_recoverable",
                "monitor_id": monitor_id,
                "monitor_status": state.get("status"),
                "can_promote_to_success": False,
            }
        with _file_lock(directory / "recovery.lock"):
            alive = _worker_is_alive(directory)
            state = _read_state(directory)
            if state.get("status") == "delivery_uncertain":
                _refresh_notification_delivery(directory, state)
            if state.get("project_root") and state["project_root"] != str(Path(arguments["project_root"]).resolve()):
                raise ValueError("monitor_recovery_binding_mismatch")
            renew = _explicit_renewal(state, arguments)
            if not _recoverable_monitor(state) and not renew:
                return {
                    "status": "not_recoverable",
                    "monitor_id": monitor_id,
                    "monitor_status": state.get("status"),
                    "can_promote_to_success": False,
                }
            if alive or (alive is None and _worker_receipt(directory / "process.json") is not None):
                return {
                    "status": "already_running" if alive else "worker_status_unknown",
                    "monitor_id": monitor_id,
                    "monitor_status": state.get("status"),
                    "can_promote_to_success": False,
                }
            if _finalize_requested_stop(directory, state):
                return {"status": "stopped", "monitor_id": monitor_id, "remote_job_touched": False}
            if reason := _recovery_binding_error(state, evidence_root=directory.parent.parent):
                return {"status": "blocked", "monitor_id": monitor_id, "reason": reason,
                        "can_promote_to_success": False}
            renewal = {}
            if renew:
                previous = state["deadline"]
                state["renewal_count"] = int(state.get("renewal_count") or 0) + 1
                state["settings"]["max_seconds"] = arguments["max_seconds"]
                state["deadline"] = time.time() + arguments["max_seconds"]
                for key in ("completion_reason", "delivery_deadline", "transport_finished_at", "delivery_finished_at", "task_complete"):
                    state.pop(key, None)
                renewal = {"previous_deadline": previous, "deadline": state["deadline"],
                           "remote_job_changed": False}
            try:
                state.update(
                    status=_recovering_status(state),
                    updated_at=_utc_now(),
                    recovery_count=int(state.get("recovery_count") or 0) + 1,
                )
                _atomic_json(directory / "state.json", state)
                pid = _spawn_worker(directory)
            except OSError as exc:
                state.update(interrupted_monitor_status=state["status"], status="failed",
                             error=f"worker_restart_failed:{type(exc).__name__}", updated_at=_utc_now())
                _atomic_json(directory / "state.json", state)
                return {"status": "failed", "monitor_id": monitor_id, "error": state["error"]}
            _append_registry_event(directory, action="recovered", pid=pid)
            return {"status": "recovered", "monitor_id": monitor_id, "pid": pid,
                    "can_promote_to_success": False, **renewal}
    if action == "status":
        history = None if read_only else _load_events(directory, limit=None)
        attempts = _refresh_notification_delivery(directory, state, history=history)
        state["delivery_mode"] = state["settings"].get("delivery_mode", "queue")
        if attempts:
            state["last_wakeup"] = attempts[-1]
        heartbeat = _worker_receipt(directory / "heartbeat.json") or {}
        process = _worker_receipt(directory / "process.json") or {}
        stamp = _parse_utc_timestamp(heartbeat.get("heartbeat_at"))
        evidence: JsonDict = {"status": "unknown"}
        if (stamp and heartbeat.get("monitor_id") == monitor_id
                and type(process.get("pid")) is int and 0 < process["pid"] < 2**31
                and type(heartbeat.get("pid")) is int
                and heartbeat.get("pid") == process["pid"]):
            # Use the worker's poll interval and snapshot timeout as the
            # observation window. An overdue heartbeat is not proof of exit.
            age = (datetime.now(UTC) - stamp).total_seconds()
            poll = int(state["settings"]["poll_seconds"])
            window = poll + min(300, max(30, poll))
            evidence = {"status": "overdue" if age > window else "recent" if age >= 0 else "unknown",
                        "age_seconds": age, "expected_within_seconds": window,
                        "heartbeat_at": heartbeat["heartbeat_at"], "pid": heartbeat["pid"]}
        latest = "chem-monitor://" + monitor_id + "/latest" if state.get("last_snapshot_sha256") else None
        if read_only:
            return {
                "status": "ok",
                "monitor": state,
                "monitor_authority": monitor_storage.authority_backend(),
                "worker_heartbeat": evidence,
                "latest_snapshot_ref": latest,
                "can_promote_to_success": False,
            }
        assert history is not None
        # These samples are private input to the stall detector. Retain them
        # in storage and send just the per-directory counts over MCP.
        series = state.pop("trend_history", {})
        state["trend_sample_counts"] = {path: len(samples) for path, samples in series.items()}
        state["suppressed_event_count"] = _suppressed_event_count(directory, history)
        state["effective_notification_profile"] = state["settings"].get("effective_notification_profile", "legacy")
        return {
            "status": "ok",
            "monitor": state,
            "monitor_authority": monitor_storage.authority_backend(),
            "worker_heartbeat": evidence,
            "recent_events": history[-10:],
            "recent_wakeups": attempts[-10:],
            "latest_snapshot_ref": latest,
            "can_promote_to_success": False,
        }
    if action == "events":
        limit = arguments.get("limit", 100)
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("monitor_event_limit_out_of_range")
        unhandled_only = arguments.get("unhandled_only", True) is not False
        event_ids = _event_ids(arguments) if "event_ids" in arguments else None
        events = _load_events(directory, limit=None if unhandled_only else limit, event_ids=event_ids)
        if unhandled_only:
            events = [event for event in events if not event.get("handled")][-limit:]
        return {"status": "ok", "monitor_id": monitor_id, "events": events, "can_promote_to_success": False}
    if action == "snapshot":
        snapshot_ref = arguments.get("snapshot_ref")
        if snapshot_ref is not None:
            prefix = "chem-monitor://" + monitor_id + "/"
            if not isinstance(snapshot_ref, str) or not snapshot_ref.startswith(prefix):
                raise ValueError("monitor_snapshot_ref_invalid")
            reference_value = snapshot_ref[len(prefix):]
            if reference_value == "latest":
                expected_hash = str(state.get("last_snapshot_sha256") or "")
                if not expected_hash:
                    raise ValueError("monitor_snapshot_missing")
                snapshot_path = directory / "latest_snapshot.json"
            elif re.fullmatch(r"[0-9a-f]{64}", reference_value):
                expected_hash = reference_value
                snapshot_path = directory / f"snapshot-{expected_hash}.json"
            else:
                raise ValueError("monitor_snapshot_ref_invalid")
            snapshot = _stored_json(snapshot_path)
            recovered = False
            # An event can retain the exact committed sample independently
            # of the mutable latest pointer. Never search for an older event
            # or mask a corrupt, conflicting or linked latest file.
            if (reference_value == "latest" and snapshot is None
                    and not snapshot_path.exists() and not snapshot_path.is_symlink()
                    and re.fullmatch(r"[0-9a-f]{64}", expected_hash)):
                snapshot_path = directory / f"snapshot-{expected_hash}.json"
                snapshot = _stored_json(snapshot_path)
                snapshot_ref = prefix + expected_hash
                recovered = True
            if snapshot is None or snapshot_path.is_symlink():
                raise ValueError("monitor_snapshot_missing")
            digest = hashlib.sha256(_json_bytes(snapshot)).hexdigest()
            if not expected_hash or digest != expected_hash:
                raise ValueError("monitor_snapshot_hash_mismatch")
            return {
                "status": "ok",
                "snapshot_ref": snapshot_ref,
                **({"recovered_from_event_snapshot": True} if recovered else {}),
                "snapshot_sha256": digest,
                "snapshot": snapshot,
                "can_promote_to_success": False,
            }
        event_id = str(arguments.get("event_id") or "")
        events = _load_events(directory, event_ids=[event_id])
        event = next((item for item in events if item.get("event_id") == event_id), None)
        if event is None:
            raise ValueError("monitor_event_id_unknown")
        expected_hash = event.get("snapshot_sha256")
        if expected_hash is None:
            return {
                "status": "ok",
                "event_id": event_id,
                "snapshot": None,
                "details": event.get("details") or {},
                "can_promote_to_success": False,
            }
        snapshot_name = str(event.get("snapshot_path") or f"snapshot-{expected_hash}.json")
        snapshot_path = directory / snapshot_name
        if snapshot_path.parent != directory or not re.fullmatch(
            r"snapshot-[0-9a-f]{64}\.json", snapshot_name
        ):
            raise ValueError("monitor_snapshot_path_invalid")
        snapshot = _stored_json(snapshot_path)
        if snapshot is None or snapshot_path.is_symlink():
            raise ValueError("monitor_snapshot_missing")
        digest = hashlib.sha256(_json_bytes(snapshot)).hexdigest()
        if digest != expected_hash:
            raise ValueError("monitor_snapshot_hash_mismatch")
        return {
            "status": "ok",
            "event_id": event_id,
            "snapshot_sha256": digest,
            "snapshot_ref": event.get("snapshot_ref"),
            **({"first_snapshot_sha256": event["first_snapshot_sha256"]}
               if event.get("first_snapshot_sha256") else {}),
            "snapshot": snapshot,
            "can_promote_to_success": False,
        }
    if action == "acknowledge":
        event_ids = _event_ids(arguments)
        acknowledge_events(directory, state, event_ids)
        return {"status": "acknowledged", "monitor_id": monitor_id, "event_ids": event_ids}
    if action == "stop":
        with _file_lock(directory / "recovery.lock"):
            alive = _worker_is_alive(directory)
            with _file_lock(directory / "wakeup.lock"), _file_lock(directory / "settings.lock"):
                state = _read_state(directory)
                if not _recoverable_monitor(state):
                    return {"status": state.get("status"), "monitor_id": monitor_id, "stop_requested": False}
                if state["status"] == "failed" or alive is False:
                    state["stop_requested"] = True
                    _finalize_requested_stop(directory, state)
                    return {"status": "stopped", "monitor_id": monitor_id, "remote_job_touched": False}
                if monitor_storage.legacy_worker_storage(directory):
                    (directory / "stop").touch(exist_ok=True)
                else:
                    # Wake sleepers through the same small component as setting
                    # changes. Older workers continue to watch the state receipt.
                    _atomic_json(directory / "settings.json", {
                        "revision": state.get("settings_revision", 0),
                        "settings": state["settings"],
                        "stop_requested": True,
                        "updated_at": _utc_now(),
                    })
                    state.update(status="stop_requested", stop_requested=True, updated_at=_utc_now())
                    _atomic_json(directory / "state.json", state)
        return {"status": "stop_requested", "monitor_id": monitor_id, "remote_job_touched": False}
    raise ValueError("monitor_action_invalid")


def _guarded(arguments: JsonDict) -> JsonDict:
    try:
        return background_monitor_control(arguments)
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as exc:
        return {"status": "blocked", "blockers": [str(exc)], "can_promote_to_success": False,
                **monitor_storage.lookup_hint(str(exc))}
    except Exception as exc:
        return {
            "status": "failed",
            "blockers": [f"background_monitor_handler_exception:{type(exc).__name__}"],
            "can_promote_to_success": False,
        }
