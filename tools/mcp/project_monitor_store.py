"""Monitor state, immutable snapshots, event deduplication and heartbeat persistence."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
import uuid
from pathlib import Path

import monitor_storage
from chem_mcp_shared import JsonDict
from monitor_notifications import POLICY_VERSION
from project_monitor_values import MONITOR_SCHEMA, _json_bytes, _utc_now


def _atomic_json(path: Path, value: object) -> None:
    if not isinstance(value, dict):
        raise ValueError("monitor_storage_object_required")
    monitor_storage.write(path.parent, path.name, value)


def _stored_json(path: Path):
    return monitor_storage.read(path.parent, path.name)


def _worker_receipt(path: Path) -> JsonDict | None:
    """Only an absent PID receipt is the pre-spawn crash window. Damage is unknown."""
    try:
        value = _stored_json(path)
    except monitor_storage.DurableStateIntegrityError:
        raise
    except (OSError, ValueError):
        return {}
    if value is None and not path.exists() and not path.is_symlink():
        return None
    return value if isinstance(value, dict) else {}


@contextlib.contextmanager
def _file_lock(path: Path, *, blocking: bool = True):
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            if not os.fstat(stream.fileno()).st_size:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK, 1)
            except PermissionError as exc:
                if not blocking:
                    raise BlockingIOError("monitor_lock_busy") from exc
                raise
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _append_registry_event(directory: Path, *, action: str, pid: int | None = None) -> None:
    """Append a small durable index entry; monitor state remains authoritative."""
    with _file_lock(directory.parent / "registry.lock"):
        entry = {
            "monitor_id": directory.name,
            "monitor_dir": str(directory),
            "action": action,
            "pid": pid,
            "recorded_at": _utc_now(),
        }
        monitor_storage.registry(directory, entry)


def _load_wakeup_receipts(directory: Path) -> list[JsonDict]:
    path = directory / "wakeup_receipts.jsonl"
    receipts = monitor_storage.rows(directory, "delivery:")
    for line in (path.read_text(encoding="utf-8", errors="replace").splitlines() if path.is_file() else []):
        with contextlib.suppress(json.JSONDecodeError):
            value = json.loads(line)
            if isinstance(value, dict):
                receipts.append(value)
    unique = {hashlib.sha256(_json_bytes(item)).hexdigest(): item for item in receipts}
    return sorted(unique.values(), key=lambda item: (
        str(item.get("recorded_at") or item.get("attempted_at") or ""),
        str(item.get("finished_at") or ""),
    ))


def _append_wakeup_receipt(directory: Path, receipt: JsonDict) -> None:
    monitor_storage.write(directory, "delivery:" + str(time.time_ns()) + ":" + uuid.uuid4().hex, receipt)


def _read_state(directory: Path) -> JsonDict:
    state_path = directory / "state.json"
    state = _stored_json(state_path)
    if state is None or state_path.is_symlink():
        raise ValueError("monitor_not_found")
    if not isinstance(state, dict) or state.get("schema_version") != MONITOR_SCHEMA:
        raise ValueError("monitor_state_version_unsupported")
    _reload_monitor_settings(directory, state)
    return state


def _observation_changed(old: JsonDict, new: JsonDict) -> bool:
    return any(old.get(key) != new.get(key) for key in (
        "target", "monitor_kind", "remote_root", "queue_workdir_prefix", "workdirs", "job_ids", "scientific_profile",
    ))


def _reset_observation(state: JsonDict, new: JsonDict, *, missed_change: bool) -> None:
    """Keep history and delivery receipts, never publish them as the new selection."""
    old = state["settings"]
    # Adding jobs/directories can retain scheduler facts for existing jobs.
    # A replaced directory or skipped binding change breaks that continuity.
    continuous = (
        not missed_change
        and all(old.get(k) == new.get(k) for k in ("target", "monitor_kind", "remote_root", "queue_workdir_prefix"))
        and set(old.get("workdirs") or ()).issubset(new.get("workdirs") or ())
    )
    requested = set(new["job_ids"])
    retained = requested & set(old["job_ids"]) if continuous else set()
    state["terminal_jobs"] = {
        job: value for job, value in (state.get("terminal_jobs") or {}).items() if job in retained
    }
    if "slurm_array_members" in state:
        state["slurm_array_members"] = {
            job: member for job, member in state["slurm_array_members"].items() if job in retained
        }
    if state.get("completion_reason") == "all_jobs_terminal" and not requested.issubset(state["terminal_jobs"]):
        for field in ("completion_reason", "delivery_deadline", "transport_finished_at", "delivery_finished_at", "task_complete"):
            state.pop(field, None)
        state["status"] = "monitoring"
    for field in (
        "scientific_monitoring", "trend_history", "trend_allocations", "first_scf_observations",
        "scientific_convergence", "job_miss_counts", "last_summary", "last_snapshot_status",
        "last_observed_at", "last_valid_sampled_at", "last_status_sampled_at",
    ):
        state.pop(field, None)
    state.update(last_snapshot_sha256=None, last_sampled_at=None, consecutive_observation_failures=0)
    if isinstance(state.get("notification_state"), dict):
        state["notification_state"].pop("conditions", None)


def _reload_monitor_settings(directory: Path, state: JsonDict) -> bool:
    """Read only the independent settings component, avoiding worker/update lost writes."""
    update = _stored_json(directory / "settings.json")
    if update is not None and not isinstance(update, dict):
        raise ValueError("monitor_settings_invalid")
    if not update:
        return False
    if update.get("stop_requested"):
        state["stop_requested"] = True
    if int(update["revision"]) <= int(state.get("settings_revision") or 0):
        return bool(update.get("stop_requested"))
    old, new = state["settings"], update["settings"]
    previous = int(state.get("settings_revision") or 0)
    changed = _observation_changed(old, new)
    # Readers may skip several updates during a remote call, including A -> B -> A.
    revision = int(update.get("observation_revision", update["revision"] if changed else 0))
    if changed or revision > previous:
        _reset_observation(state, new, missed_change=revision > previous + 1)
        state["observation_revision"] = revision
    state.update(settings=new, settings_revision=update["revision"])
    state["notification_policy_version"] = POLICY_VERSION
    if isinstance(state.get("codex_wakeup"), dict):
        state["codex_wakeup"]["wake_on"] = update["settings"]["wake_on"]
    return True


def _save_worker_state(directory: Path, state: JsonDict) -> None:
    with _file_lock(directory / "settings.lock"):
        _reload_monitor_settings(directory, state)
        persisted = _stored_json(directory / "state.json") or {}
        if persisted.get("stop_requested"):
            state.update(status="stopped", stop_requested=True)
        _atomic_json(directory / "state.json", state)


def _write_heartbeat(directory: Path, state: JsonDict) -> None:
    """Persist liveness separately from state so restarts have an audit trail."""
    heartbeat = {
        "monitor_id": str(state.get("monitor_id") or directory.name),
        "pid": os.getpid(),
        "heartbeat_at": _utc_now(),
        "supports_delivery_mode": True,
        "status": state.get("status"),
        "poll_count": state.get("poll_count", 0),
    }
    _atomic_json(directory / "heartbeat.json", heartbeat)


def _load_events(
    directory: Path, *, limit: int | None = 100, event_ids: list[str] | None = None,
) -> list[JsonDict]:
    path = directory / "events.jsonl"
    selected = set(event_ids) if event_ids is not None else None
    rows = monitor_storage.rows(directory, "event:", event_ids=event_ids)
    known = {item.get("event_id") for item in rows}
    for line in (path.read_text(encoding="utf-8", errors="replace").splitlines() if path.is_file() else []):
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (isinstance(item, dict) and item.get("event_id") not in known
                and (selected is None or item.get("event_id") in selected)):
            rows.append(item)
            known.add(item.get("event_id"))
    handled = set()
    receipts = directory / "handled.jsonl"
    if receipts.is_file():
        for line in receipts.read_text(encoding="utf-8", errors="replace").splitlines():
            with contextlib.suppress(json.JSONDecodeError):
                item = json.loads(line)
                if isinstance(item, dict) and item.get("event_id"):
                    handled.add(str(item["event_id"]))
    decisions = {
        str(row["event_id"]): row
        for row in monitor_storage.rows(directory, "notification:", event_ids=event_ids)
    }
    for item in rows:
        item["handled"] = item.get("handled", False) or item.get("event_id") in handled
        if decision := decisions.get(str(item.get("event_id"))):
            item["notification"] = decision
            if decision.get("qualification_snapshot_sha256"):
                item["first_snapshot_sha256"] = decision.get("first_snapshot_sha256")
                item["snapshot_sha256"] = decision["qualification_snapshot_sha256"]
                item["snapshot_ref"] = (
                    "chem-monitor://" + directory.name + "/" + item["snapshot_sha256"]
                )
    rows.sort(key=lambda item: (
        str(item.get("observed_at") or ""), item.get("recorded_at_ns", 0),
        str(item.get("event_id") or ""),
    ))
    return rows if limit is None else rows[-limit:]


def _suppressed_event_count(directory: Path, events: list[JsonDict] | None = None) -> int:
    if events is None:
        events = _load_events(directory, limit=None)
    return sum(
        bool((event.get("notification") or {}).get("ever_suppressed"))
        for event in events
    )


def _append_event(
    directory: Path, event: JsonDict, snapshot: JsonDict | None = None
) -> bool:
    emitted, _ = _append_events(directory, [event], snapshot)
    return bool(emitted)


def _append_lifecycle_event(directory: Path, state: JsonDict, event: JsonDict) -> None:
    """An interrupted poll can leave latest ahead of the committed state."""
    expected = state.get("last_snapshot_sha256")
    snapshot = None
    if expected:
        try:
            latest = _stored_json(directory / "latest_snapshot.json")
            if isinstance(latest, dict) and hashlib.sha256(_json_bytes(latest)).hexdigest() == expected:
                snapshot = latest
        except monitor_storage.DurableStateIntegrityError:
            raise
        except (OSError, ValueError):
            # A damaged legacy snapshot cannot suppress the worker receipt.
            pass
    event["snapshot_sha256"] = expected if snapshot is not None else None
    _append_event(directory, event, snapshot)


def _append_events(
    directory: Path, events: list[JsonDict], snapshot: JsonDict | None = None
) -> tuple[list[JsonDict], list[JsonDict]]:
    """Return newly emitted events and this poll's merged rows for counts only."""
    if not events:
        return [], _load_events(directory, limit=None)
    if snapshot is not None:
        digest = hashlib.sha256(_json_bytes(snapshot)).hexdigest()
        if any(event.get("snapshot_sha256") != digest for event in events):
            raise ValueError("monitor_event_snapshot_hash_mismatch")
    # Acknowledgements update handled flags independently of event appends.
    # Keep them serialized with this read/merge; delivery still rechecks under
    # wakeup.lock after releasing both locks.
    with _file_lock(directory / "events.lock"), _file_lock(directory / "handled.lock"):
        history = _load_events(directory, limit=None)
        emitted = _append_locked(directory, history, events, snapshot)
        # _append_locked updates promoted notification decisions in place.
        history.extend(emitted)
        return emitted, history


def _append_locked(
    directory: Path, history: list[JsonDict], events: list[JsonDict], snapshot: JsonDict | None
) -> list[JsonDict]:
    by_key: dict[str, JsonDict] = {}
    terminal: dict[tuple[str, str], JsonDict] = {}

    def index(item: JsonDict) -> None:
        if key := item.get("dedupe_key"):
            by_key.setdefault(key, item)
        if item.get("event_type") == "terminal":
            details = item.get("details") or {}
            terminal[details.get("job_id"), details.get("scheduler_state")] = item

    for item in history:
        index(item)
    emitted = []
    saved = False
    for event in events:
        previous = by_key.get(event["dedupe_key"])
        details = event.get("details") or {}
        # Accounting may omit the epoch after reconnect. Keep known restarts distinct.
        if (not previous and event.get("event_type") == "terminal"
                and details.get("detail_source") == "sacct"):
            prior = terminal.get((details.get("job_id"), details.get("scheduler_state")))
            # sacct commonly lacks the controller's Restarts counter. A known
            # start from another allocation still takes precedence over source.
            if prior and (not details.get("allocation_epoch") or
                          details["allocation_epoch"] == prior["details"].get("allocation_epoch")):
                previous = prior
        if not saved and snapshot is not None and (
            not previous or (
                (event.get("notification") or {}).get("eligible")
                and not (previous.get("notification") or {}).get("eligible")
            )
        ):
            monitor_storage.write(
                directory, f"snapshot-{event['snapshot_sha256']}.json", snapshot, immutable=True,
            )
            saved = True
        notification = event.pop("notification", None)
        previous_notification = (previous or {}).get("notification") or {}
        if previous:
            event["event_id"] = previous["event_id"]
        if notification is not None:
            if previous_notification.get("eligible") is True:
                # Once an event qualified for notification, later samples must
                # not downgrade it or move its evidence to a weaker observation.
                notification["eligible"] = True
                notification["reason"] = previous_notification.get("reason", "selected")
                for key in ("qualification_snapshot_sha256", "first_snapshot_sha256"):
                    if previous_notification.get(key):
                        notification[key] = previous_notification[key]
            elif previous and notification["eligible"]:
                first_snapshot = previous.get("snapshot_sha256")
                if first_snapshot:
                    notification["first_snapshot_sha256"] = first_snapshot
                if snapshot is not None:
                    notification["qualification_snapshot_sha256"] = event["snapshot_sha256"]
            elif previous_notification.get("qualification_snapshot_sha256"):
                notification["qualification_snapshot_sha256"] = previous_notification[
                    "qualification_snapshot_sha256"
                ]
                notification["first_snapshot_sha256"] = previous_notification.get(
                    "first_snapshot_sha256"
                )
            notification.update(
                event_id=event["event_id"],
                ever_suppressed=not notification["eligible"]
                or bool(previous_notification.get("ever_suppressed")),
            )
            if notification != previous_notification:
                monitor_storage.write(directory, "notification:" + event["event_id"], notification)
            if previous:
                previous["notification"] = notification
            event["notification"] = notification
        if previous:
            continue
        event["recorded_at_ns"] = time.time_ns()
        event.pop("snapshot_path", None)
        if snapshot is not None:
            event["snapshot_ref"] = "chem-monitor://" + directory.name + "/" + event["snapshot_sha256"]
        monitor_storage.write(
            directory, "event:" + event["event_id"],
            {key: value for key, value in event.items() if key != "notification"}, immutable=True,
        )
        index(event)
        emitted.append(event)
    return emitted
