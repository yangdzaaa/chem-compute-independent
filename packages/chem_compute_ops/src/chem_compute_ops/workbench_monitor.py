"""Bounded, read-only observation of jobs already bound to project history."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from chem_compute_core.durable_state import (
    DurableStateKey,
    DurableStateWriteRequest,
    DurableStateWriteStatus,
)
from chem_compute_core.local_process import process_is_alive

from ._file_lock import project_file_lock
from .workbench_service import list_project_tasks, monitor_run, utc_now

if TYPE_CHECKING:
    from .workbench_service import WorkbenchService

_TERMINAL = {
    "COMPLETED",
    "FAILED",
    "CANCELLED",
    "TIMEOUT",
    "OUT_OF_MEMORY",
    "NODE_FAIL",
    "BOOT_FAIL",
    "DEADLINE",
}


def task_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    value = result.get("tasks", result.get("records", []))
    if isinstance(value, dict):
        value = list(value.values())
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def observe_projects(service: WorkbenchService) -> None:
    """Poll no more than sixteen known active jobs per tick; never submit/recover."""
    candidates = []
    for project in service.project_snapshot():
        if service._stop.is_set():
            return
        try:
            listing = list_project_tasks(service, project)
            if listing.get("has_more"):
                service.emit("monitor.error", {"project_id": project.id,
                             "code": listing["pagination_status"], "stale": True,
                             "last_attempt_at": utc_now()})
            for task in task_rows(listing):
                task_id = task.get("task_id")
                jobs = task.get("job_ids") or ([task["job_id"]] if task.get("job_id") else [])
                local = task.get("backend") == "local" and task.get("local_run_id")
                state = str(task.get("scheduler_state") or task.get("state") or "").upper()
                stage = str(task.get("stage") or task.get("status") or "").lower()
                if (
                    not task_id
                    or not (jobs or local)
                    or task.get("scheduler_terminal_confirmed") is True
                    or task.get("local_terminal_confirmed") is True
                    or state in _TERMINAL
                    or stage
                    in {
                        "collected",
                        "analyzed",
                        "scientifically_qualified",
                        "cancelled",
                        "failed",
                        "timeout",
                        "completed",
                    }
                ):
                    continue
                legacy = task.get("background_monitor") or {}
                if legacy.get("monitor_id") and _legacy_worker_is_live(project, legacy["monitor_id"]):
                    _defer_legacy_monitor(service, project, str(task_id), legacy["monitor_id"], monitor_run(task))
                    continue
                candidates.append((project, str(task_id), monitor_run(task)))
        except Exception as exc:
            service.emit(
                "monitor.error",
                {
                    "project_id": project.id,
                    "code": str(exc)[:300],
                    "stale": True,
                    "last_attempt_at": utc_now(),
                },
            )
    if not candidates:
        return
    # Polling updates the task index order. A stable rotation prevents busy
    # tasks from repeatedly displacing older jobs on the next tick.
    candidates.sort(key=lambda item: (item[0].id, item[1]))
    offset = service._monitor_offset % len(candidates)
    ordered = candidates[offset:] + candidates[:offset]
    selected = ordered[:16]
    service._monitor_offset = (offset + len(selected)) % len(candidates)
    for project, task_id, run in selected:
        if service._stop.is_set():
            break
        try:
            _observe(service, project, task_id, run)
        except Exception as exc:
            service.emit(
                "monitor.error",
                {
                    "project_id": project.id,
                    "task_id": task_id,
                    "code": str(exc)[:300],
                    "stale": True,
                },
            )


def _legacy_worker_is_live(project: Any, monitor_id: str) -> bool:
    """Read the existing worker heartbeat; registration alone is not liveness."""
    evidence = getattr(project.application, "authority_context", {}).get("evidence_root")
    if not evidence or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", monitor_id):
        return False
    base = Path(evidence).resolve()
    heartbeat_path = base / "background-monitors" / monitor_id / "heartbeat.json"
    try:
        if heartbeat_path.is_symlink() or not heartbeat_path.resolve().is_relative_to(base):
            return False
        if heartbeat_path.stat().st_size > 16384:
            return False
        heartbeat = json.loads(heartbeat_path.read_text(encoding="utf-8"))
        age = (datetime.now(UTC) - datetime.fromisoformat(heartbeat["heartbeat_at"])).total_seconds()
        pid = heartbeat["pid"]
        if heartbeat.get("monitor_id") != monitor_id or type(pid) is not int or pid <= 0:
            return False
        if not 0 <= age <= 90:
            return False
        return process_is_alive(pid) is True
    except (OSError, KeyError, TypeError, ValueError):
        return False


def _defer_legacy_monitor(service: Any, project: Any, task_id: str, monitor_id: str, run: dict[str, Any]) -> None:
    # An active worker is left alone. Dead/missing workers are observed by the
    # ordinary service sampler, without restarting or stopping the old worker.
    store = service.operations[project.id].store
    key = DurableStateKey(scope="workbench_monitor", entity_id=project.id + ":" + task_id)
    current = store.read(key)
    if (current and current.payload.get("run") == run and current.payload.get("legacy_monitor_id") == monitor_id
            and current.payload.get("status") == "external_worker_active"):
        return
    store.compare_and_set(
        DurableStateWriteRequest(
            key=key,
            schema_ref="chem_compute.workbench.monitor.v1",
            expected_revision=current.revision if current else 0,
            payload={
                "status": "external_worker_active",
                "stale": True,
                "legacy_monitor_id": monitor_id,
                "run": run,
                "task_id": task_id,
                "error": None,
            },
            recorded_at=datetime.now(UTC),
        )
    )


def _observe(service: WorkbenchService, project: Any, task_id: str, run: dict[str, Any]) -> None:
    store = service.operations[project.id].store
    digest = hashlib.sha256((project.id + ":" + task_id).encode()).hexdigest()
    evidence = getattr(project.application, "authority_context", {}).get("evidence_root")
    lock_path = (service.evidence_root if evidence is None else Path(evidence)) / ("workbench-observe-" + digest)
    key = DurableStateKey(scope="workbench_monitor", entity_id=project.id + ":" + task_id)
    with project_file_lock(lock_path):
        current = store.read(key)
        previous = current.payload if current and current.payload.get("run") == run else {}
        now = datetime.now(UTC)
        started_at = previous.get("started_at") or now.isoformat()
        deadline = (
            previous.get("deadline")
            or (now + timedelta(seconds=service.monitor_deadline_seconds)).isoformat()
        )
        next_poll = previous.get("next_poll_at")
        if next_poll and datetime.fromisoformat(next_poll) > now:
            return
        failures = int(previous.get("failures", 0))
        payload = {
            **previous,
            "run": run,
            "status": "observing",
            "owner": service.instance_id,
            "heartbeat_at": utc_now(),
            "last_attempt_at": utc_now(),
            "task_id": task_id,
            "stale": True,
            "started_at": started_at,
            "deadline": deadline,
        }
        try:
            if now >= datetime.fromisoformat(deadline):
                result = {"status": "blocked", "blockers": ["monitor_deadline_reached"]}
                payload["status"] = "paused_deadline"
            else:
                result = service.call(project, "status", {"task_id": task_id})
                payload["status"] = "observing"
            # A confirmed solver failure is a successful observation. An
            # uncertain submission or lost receipt is not a fresh sample.
            blocked = (
                str(result.get("status") or "").lower()
                in {"", "block", "blocked", "error", "unknown", "uncertain", "submission_unknown", "partial"}
                or result.get("submission_uncertain") is True
                or result.get("persistence_status") == "failed"
            )
            payload.update(
                {
                    "stale": blocked,
                    "failures": failures + 1 if blocked else 0,
                    "error": result.get("blockers", []) if blocked else None,
                }
            )
            if not blocked:
                if result.get("local_terminal_confirmed") or result.get("scheduler_terminal_confirmed"):
                    payload["status"] = "terminal_observed"
                payload["last_success_at"] = utc_now()
        except Exception as exc:
            payload.update({"failures": failures + 1, "error": str(exc)[:500]})
        interval = min(300, service.monitor_seconds * 2 ** min(payload["failures"], 4))
        payload["next_poll_at"] = (datetime.now(UTC) + timedelta(seconds=interval)).isoformat()
        receipt = store.compare_and_set(
            DurableStateWriteRequest(
                key=key,
                schema_ref="chem_compute.workbench.monitor.v1",
                expected_revision=current.revision if current else 0,
                payload=payload,
                recorded_at=datetime.now(UTC),
            )
        )
        if receipt.status == DurableStateWriteStatus.CONFLICT:
            return
        if payload["stale"]:
            service.emit("monitor.error", {"project_id": project.id, **payload})
        else:
            service.emit("task.updated", {"project_id": project.id, "task_id": task_id})
