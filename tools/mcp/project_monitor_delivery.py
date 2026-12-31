"""Existing notification selection, delivery attempts and acknowledgement settlement."""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import monitor_storage
from chem_mcp_shared import JsonDict
from monitor_notifications import (
    DIRECT_EVENTS,
    SUBMITTED,
    WAKEUP_EVENT_TYPES,
    readable_wakeup,
    record_delivery,
)
from project_monitor_codex import queue_target, send_direct
from project_monitor_handoff import offer_to_reply
from project_monitor_store import (
    _append_wakeup_receipt,
    _file_lock,
    _load_events,
    _load_wakeup_receipts,
    _reload_monitor_settings,
    _stored_json,
)
from project_monitor_values import (
    MAX_WAKEUP_ATTEMPTS,
    WAKEUP_ATTEMPT_LEASE_SECONDS,
    WAKEUP_TIMEOUT_SECONDS,
    _parse_utc_timestamp,
    _utc_now,
    current_sdk_monitor_thread,
)


def _codex_wakeup_message(
    monitor_id: str,
    project_root: str,
    evidence_directory: str,
    event_ids: list[str],
    event_types: list[str],
    *,
    state: JsonDict,
    events: list[JsonDict] | None = None,
) -> str:
    if events is None:
        events = [event for event in _load_events(Path(evidence_directory), limit=None) if event.get("event_id") in event_ids]
        if not events:
            events = [{"event_id": value, "event_type": event_types[min(index, len(event_types) - 1)], "details": {}} for index, value in enumerate(event_ids) if event_types]
    return readable_wakeup({**state, "monitor_id": monitor_id, "project_root": project_root}, events)


def _current_notice(state: JsonDict, event: JsonDict) -> bool:
    """Preserve old expiries in history without retrying or charging them to a new window."""
    if event.get("event_type") != "monitor_completed" or not state.get("renewal_count"):
        return True
    return (event.get("details") or {}).get("marker") == f"renewal:{state['renewal_count']}"


def _dispatch_pending_wakeups(
    directory: Path, state: JsonDict, *, event_id: str | None = None,
) -> JsonDict | None:
    binding = state.get("codex_wakeup")
    if not isinstance(binding, dict) or not binding.get("enabled"):
        return None
    with _file_lock(directory / "wakeup.lock"):
        if (directory / "stop").exists() or (_stored_json(directory / "state.json") or {}).get("stop_requested"):
            return None
        _reload_monitor_settings(directory, state)
        configured_wake_on = (state.get("settings") or {}).get("wake_on")
        wake_on = (
            WAKEUP_EVENT_TYPES - {"scientific_converged", "recovered"}
            if configured_wake_on is None
            else frozenset(str(value) for value in configured_wake_on)
        )
        if not wake_on:
            return None
        history = _load_events(directory, limit=None)
        events = [
            event
            for event in history
            if not event.get("handled") and _current_notice(state, event)
            and (event_id is None or event.get("event_id") == event_id)
            and event.get("event_type") in wake_on
            and event.get("event_id")
            and (event.get("notification") or {}).get("eligible", True)
        ]
        if not events:
            return None
        protected: set[str] = set()
        failures: Counter[str] = Counter()
        for receipt in _latest_attempts(directory, recover_incomplete=True):
            if receipt.get("status") == "failed":
                failures.update(map(str, receipt["event_ids"]))
            else:
                # Includes uncertain and interrupted attempts. The send may
                # have succeeded just before the worker lost its receipt.
                protected.update(map(str, receipt.get("event_ids", [])))
        mode = (state.get("settings") or {}).get("delivery_mode", "queue")
        batches: dict[str, list[JsonDict]] = {"direct": [], "queue": []}
        for event in events:
            eid = str(event["event_id"])
            if eid in protected or failures[eid] >= MAX_WAKEUP_ATTEMPTS:
                continue
            direct = mode == "direct" or (mode == "auto" and event["event_type"] in DIRECT_EVENTS)
            batch = batches["direct" if direct else "queue"]
            if len(batch) < 100:
                batch.append(event)
        sent = [
            _deliver_batch(directory, state, binding, mode, route, pending, failures)
            for route, pending in batches.items() if pending
        ]
        if not sent:
            return None
        _refresh_notification_delivery(directory, state, history=history)
        return sent[-1]


def _queue(binding: JsonDict, message: str, directory: Path) -> JsonDict:
    if not binding.get("cli_path"):
        return {"status": "failed", "failure_class": "monitor_codex_cli_unavailable"}
    command = [str(binding["cli_path"]), "queue", "--thread", str(binding["thread_id"]),
               "--message", message, "--resume", *queue_target()]
    try:
        result = subprocess.run(
            command, cwd=directory, capture_output=True, text=True, errors="replace",
            timeout=WAKEUP_TIMEOUT_SECONDS, check=False,
        )
    except subprocess.TimeoutExpired:
        return {"status": "uncertain", "failure_class": "codex_queue_timeout"}
    except OSError as exc:
        return {"status": "failed", "failure_class": f"codex_queue_{type(exc).__name__}"}
    output = f"{result.stdout or ''}\n{result.stderr or ''}".lower()
    warning = "resum" in output and any(w in output for w in ("warn", "fail", "unable", "could not", "error"))
    if result.returncode == 0:
        status = "queued"
    elif result.returncode > 0 and not warning and "queued" not in output and (
        output.strip() in {"failed", "queue failed", "queue rejected"}
        or output.lstrip().startswith((
            "error: unexpected argument", "error: unrecognized subcommand",
            "error: the following required arguments were not provided",
        ))
    ):
        status = "failed"
    else:
        # An unexplained failure can happen after the server accepted the
        # message (for example while reporting the result). Never replay it.
        status = "uncertain"
    return {
        "status": status, "returncode": result.returncode, "resume_warning": warning,
        "resume_status": "failed" if warning else "unconfirmed",
    }


def _deliver_batch(
    directory: Path, state: JsonDict, binding: JsonDict, mode: str, route: str,
    pending: list[JsonDict], failures: Counter[str],
) -> JsonDict:
    event_ids = [str(event["event_id"]) for event in pending]
    event_types = sorted({str(event["event_type"]) for event in pending})
    message = _codex_wakeup_message(
        str(state["monitor_id"]), str(state.get("project_root") or ""), str(directory),
        event_ids, event_types, state=state, events=pending,
    )
    receipt: JsonDict = {
        "batch_id": hashlib.sha256(
            f"{state['monitor_id']}|{'|'.join(sorted(event_ids))}".encode()
        ).hexdigest(),
        "attempt_id": uuid.uuid4().hex,
        "monitor_id": str(state["monitor_id"]),
        "thread_id": str(binding["thread_id"]),
        "delivery_mode": mode, "route": route, "transport": route,
        "event_ids": event_ids, "event_types": event_types,
        "attempt_numbers": {eid: failures[eid] + 1 for eid in event_ids},
        "attempted_at": _utc_now(), "status": "attempting",
        "notification_items": [
            {"scope": event["notification"]["scope"], "episode": event["notification"]["episode"],
             "event_type": event["event_type"], "details": {
                 key: (event.get("details") or {}).get(key)
                 for key in ("job_id", "allocation_epoch", "scheduler_state")
             }}
            for event in pending if event.get("notification")
        ],
        "notified_at_epoch": time.time(),
    }
    _append_wakeup_receipt(directory, receipt)
    if any(
        item.get(key) is not None and item[key] != receipt["thread_id"]
        for item, key in ((state.get("settings") or {}, "codex_thread_id"),
                          (state.get("sdk_resume_binding") or {}, "thread_id"))
    ):
        receipt.update(status="failed", failure_class="codex_thread_binding_mismatch")
    elif route == "direct":
        receipt.update(send_direct(receipt["thread_id"], message, receipt["attempt_id"]))
        if (
            receipt.get("fallback_reason") in {
                "codex_app_server_socket_unavailable", "codex_app_server_unavailable",
                "codex_thread_not_active_or_idle",
            }
            and (state.get("sdk_resume_binding") or {}).get("thread_id") == receipt["thread_id"]
        ):
            receipt.update(offer_to_reply(receipt["thread_id"], message, receipt["attempt_id"]) or {})
    if receipt["status"] == "attempting" and (route == "queue" or receipt.get("fallback_reason")):
        receipt.update(_queue(binding, message, directory), transport="queue")
    if receipt["status"] == "attempting":
        receipt.update(status="uncertain", failure_class="codex_missing_confirmation")
    receipt["finished_at"] = _utc_now()
    _append_wakeup_receipt(directory, receipt)
    return receipt


def _latest_attempts(directory: Path, *, recover_incomplete: bool = False) -> list[JsonDict]:
    """An attempt and its final receipt share attempted_at, regardless of DB order."""
    latest_by_attempt: dict[str, JsonDict] = {}
    for receipt in _load_wakeup_receipts(directory):
        batch_id = str(receipt.get("batch_id") or "")
        if not batch_id:
            continue
        key = str(receipt.get("attempt_id") or "") or (
            f"{batch_id}|{receipt.get('attempted_at') or ''}"
        )
        previous = latest_by_attempt.get(key)
        if previous is None or str(receipt.get("finished_at") or "") >= str(
            previous.get("finished_at") or ""
        ):
            latest_by_attempt[key] = receipt
    # A crash between issuing a mutation and writing its reply cannot prove
    # non-delivery. Never consume the retry budget for an unknown outcome.
    for receipt in latest_by_attempt.values():
        if receipt.get("status") == "attempting":
            stamp = _parse_utc_timestamp(receipt.get("attempted_at"))
            if recover_incomplete or stamp is None or (datetime.now(UTC) - stamp).total_seconds() > WAKEUP_ATTEMPT_LEASE_SECONDS:
                receipt.update(status="uncertain", failure_class="codex_attempt_interrupted")
                if recover_incomplete:
                    # Only the next sender, under wakeup.lock, can prove
                    # there is no previous sender still recording its reply.
                    receipt["finished_at"] = _utc_now()
                    _append_wakeup_receipt(directory, receipt)
    return list(latest_by_attempt.values())


def _delivery_attempts_by_event(directory: Path) -> dict[str, list[JsonDict]]:
    grouped: dict[str, list[JsonDict]] = {}
    for receipt in _latest_attempts(directory):
        for event_id in receipt.get("event_ids") or []:
            grouped.setdefault(str(event_id), []).append(receipt)
    return grouped


def _finish_delivery_if_settled(
    directory: Path, state: JsonDict, *, now: float | None = None
) -> str:
    if state.get("status") != "delivery_pending":
        return str(state.get("status") or "unknown")
    now = time.time() if now is None else now
    binding = state.get("codex_wakeup") or {}
    wake_on = set((state.get("settings") or {}).get("wake_on") or [])
    selected = [] if not wake_on else [
        event
        for event in _load_events(directory, limit=None)
        if not event.get("handled") and _current_notice(state, event)
        and event.get("event_type") in wake_on and event.get("event_id")
        and (event.get("notification") or {}).get("eligible", True)
    ]
    if not binding.get("enabled"):
        outcome = "delivery_failed"
    else:
        attempts_by_event = _delivery_attempts_by_event(directory)
        pending = False
        uncertain = False
        exhausted = False
        for event in selected:
            receipts = attempts_by_event.get(str(event["event_id"]), [])
            statuses = [str(item.get("status") or "") for item in receipts]
            if SUBMITTED.intersection(statuses):
                continue
            if "uncertain" in statuses or "attempting" in statuses:
                uncertain = True
                continue
            failed_count = sum(status == "failed" for status in statuses)
            if failed_count >= MAX_WAKEUP_ATTEMPTS:
                exhausted = True
            else:
                pending = True
        if pending and now < float(state.get("delivery_deadline") or 0):
            outcome = "delivery_pending"
        elif pending or exhausted:
            outcome = "delivery_failed"
        elif uncertain:
            outcome = "delivery_uncertain"
        else:
            outcome = (
                "expired"
                if state.get("completion_reason") == "deadline_reached"
                else "completed"
            )
    state["status"] = outcome
    if outcome == "delivery_pending":
        state.pop("transport_finished_at", None)
        state.pop("delivery_finished_at", None)
    else:
        state["transport_finished_at"] = _utc_now()
        if outcome == "delivery_uncertain" or state.get("awaiting_acknowledgement"):
            state.pop("delivery_finished_at", None)
        else:
            state["delivery_finished_at"] = state["transport_finished_at"]
    state["updated_at"] = _utc_now()
    return outcome


def acknowledge_events(
    directory: Path, state: JsonDict, event_ids: list[str], *, workflow: bool = False,
) -> None:
    """Acknowledge only existing events on the original binding, without triggering a send."""
    thread = current_sdk_monitor_thread()
    bound = (state.get("codex_wakeup") or {}).get("thread_id")
    original = (state.get("sdk_resume_binding") or {}).get("thread_id")
    if ((original and (thread != original or bound != original)) or (thread and bound and thread != bound)
            or (workflow and (not bound or thread != bound))):
        raise ValueError("monitor_acknowledge_thread_mismatch")
    legacy_worker = not workflow and monitor_storage.legacy_worker_storage(directory)
    with _file_lock(directory / "wakeup.lock"), _file_lock(directory / "handled.lock"):
        known = {str(item.get("event_id")): item for item in _load_events(directory, event_ids=event_ids)}
        if set(event_ids) - known.keys():
            raise ValueError("monitor_event_id_unknown")
        for event_id in event_ids:
            event = known[event_id]
            if not event.get("handled"):
                event.update(handled=True, handled_at=_utc_now(), delivery_status="acknowledged")
                if thread:
                    event["acknowledged_by_thread_id"] = thread
                monitor_storage.write(directory, "event:" + event["event_id"], event)
                if legacy_worker:
                    with (directory / "handled.jsonl").open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps({
                            "event_id": event["event_id"], "handled_at": event["handled_at"],
                        }) + "\n")


def _refresh_notification_delivery(
    directory: Path, state: JsonDict, *, history: list[JsonDict] | None = None,
    event_id: str | None = None,
) -> list[JsonDict]:
    """Project explicit acknowledgements without replacing the transport evidence."""
    attempts = _latest_attempts(directory)
    if event_id is not None:
        attempts = [row for row in attempts if event_id in (row.get("event_ids") or [])]
    if history is None:
        selected = {eid for row in attempts if row.get("status") != "failed" for eid in row.get("event_ids", [])}
        history = _load_events(directory, limit=None, event_ids=sorted(selected)) if selected else []
    handled = {
        str(item["event_id"]): item.get("handled_at") for item in history if item.get("handled")
    }
    submitted = []
    acknowledged = []
    pending = set()
    for receipt in attempts:
        if receipt.get("status") == "attempting" and state.get("status") == "delivery_uncertain":
            receipt.update(status="uncertain", failure_class="codex_attempt_interrupted")
        record_delivery(state, receipt)
        status = receipt.get("status")
        if status in SUBMITTED:
            submitted.append(receipt)
        elif status not in {"uncertain", "attempting"}:
            continue
        event_ids = set(receipt.get("event_ids") or [])
        remaining = event_ids.difference(handled)
        if event_ids and not remaining:
            receipt.update(
                status="acknowledged", transport_status=status,
                acknowledged_at=max(str(handled[eid] or "") for eid in event_ids) or None,
            )
            acknowledged.append(receipt)
        else:
            pending.update(remaining)
    counts = Counter(row.get("transport_status", row["status"]) for row in attempts)
    state.update(
        wake_count=len(acknowledged), queued_count=counts["queued"], steered_count=counts["steered"],
        started_count=counts["started"], submitted_count=len(submitted),
        uncertain_count=sum(row["status"] == "uncertain" for row in attempts),
        transport_uncertain_count=counts["uncertain"], failed_attempt_count=counts["failed"],
        awaiting_acknowledgement=bool(pending), unacknowledged_event_count=len(pending),
        delivery_status=attempts[-1]["status"] if attempts else "none",
        last_notified_at=max((row.get("finished_at") or row.get("attempted_at") or "" for row in submitted), default=None),
        last_acknowledged_at=max((row["acknowledged_at"] or "" for row in acknowledged), default=None),
    )
    if pending:
        state.pop("delivery_finished_at", None)
    elif acknowledged and state.get("status") in {"delivery_uncertain", "completed", "expired"}:
        if state["status"] == "delivery_uncertain":
            state["status"] = "expired" if state.get("completion_reason") == "deadline_reached" else "completed"
        if state["last_acknowledged_at"]:
            state["delivery_finished_at"] = state["last_acknowledged_at"]
    return attempts
