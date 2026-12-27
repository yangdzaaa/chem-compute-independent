"""Bounded, read-only observation of jobs already bound to project history."""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeGuard

from chem_compute_core.durable_state import (
    DurableStateKey,
    DurableStateStorePort,
    DurableStateWriteRequest,
    DurableStateWriteStatus,
)
from chem_compute_core.local_process import process_is_alive

from ._file_lock import project_file_lock
from .workbench_service import list_project_tasks, monitor_run, utc_now

if TYPE_CHECKING:
    from .workbench_service import WorkbenchProject, WorkbenchService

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
            listing = list_project_tasks(service, project, for_monitor=True)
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
                if _stopped(legacy):
                    continue
                candidates.append((project, str(task_id), monitor_run(task), legacy.get("monitor_id")))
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
    for project, task_id, run, monitor_id in selected:
        if service._stop.is_set():
            break
        try:
            _observe(service, project, task_id, run, monitor_id)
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


def _stopped(row: dict[str, Any]) -> bool:
    return bool(row.get("stop_requested")) or row.get("status") in {
        "stop_requested", "stopped", "stopping", "cancelled",
    }


def _directory(project: WorkbenchProject, monitor_id: str) -> Path | None:
    evidence = getattr(project.application, "authority_context", {}).get("evidence_root")
    if not evidence or not isinstance(monitor_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", monitor_id):
        return None
    directory = Path(evidence).resolve() / "background-monitors" / monitor_id
    if directory.resolve() != directory:
        raise ValueError("monitor_directory_redirect")
    return directory


def _component(store: DurableStateStorePort | None, directory: Path, name: str) -> dict[str, Any]:
    """Use the monitor_storage key contract in the project's own authority, then legacy files."""
    if store is not None:
        prefix = hashlib.sha256(str(directory).encode()).hexdigest()
        record = store.read(DurableStateKey(scope="background_monitor", entity_id=prefix + ":" + name))
        if record is not None:
            return record.payload
    path = directory / name
    if path.is_symlink():
        raise ValueError("monitor_component_redirect")
    if not path.is_file():
        return {}
    limit = 16384 if name == "heartbeat.json" else 2 * 1024 * 1024
    with path.open("rb") as source:
        body = source.read(limit + 1)
    if len(body) > limit or not isinstance(data := json.loads(body), dict):
        raise ValueError("monitor_component_invalid")
    return data


def _worker_state(store: DurableStateStorePort, directory: Path, project: WorkbenchProject) -> dict[str, Any]:
    state = _component(store, directory, "state.json")
    if state and (state.get("monitor_id") != directory.name
                  or state.get("project_root", str(project.root)) != str(project.root)):
        raise ValueError("monitor_binding_mismatch")
    update = _component(store, directory, "settings.json")
    if update.get("revision", 0) > state.get("settings_revision", 0):
        state = {**state, "settings": update.get("settings") or {}}
    if update.get("stop_requested") or (directory / "stop").exists():
        state = {**state, "stop_requested": True}
    return state


def _finite(value: object) -> TypeGuard[float | int]:
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def _force_fields(point: dict[str, Any]) -> dict[str, Any]:
    """Keep only finite force observations, never raw solver/worker output."""
    fields: dict[str, Any] = {}
    for key in ("max_force_ev_per_ang", "active_max_force_ev_per_ang",
                "force_threshold_ev_per_ang", "force_to_threshold_ratio"):
        if _finite(value := point.get(key)) and value >= 0:
            fields[key] = value
    for key in ("max_force_atom_1based", "active_max_force_atom_1based"):
        if type(value := point.get(key)) is int and value > 0:
            fields[key] = value
    for key in ("force_criterion_status", "force_mask_warning"):
        if isinstance(value := point.get(key), str):
            fields[key] = value[:256]
    if type(complete := point.get("latest_force_block_complete")) is bool:
        fields["latest_force_block_complete"] = complete
    for name in ("active_force_trend", "raw_force_trend"):
        trend = point.get(name)
        if not isinstance(trend, dict) or not isinstance(trend.get("label"), str):
            continue
        values = trend.get("recent_ev_per_ang")
        if isinstance(values, list) and all(_finite(v) and v >= 0 for v in values[-5:]):
            fields[name] = {"label": trend["label"][:64], "recent_ev_per_ang": values[-5:]}
    return fields


def with_scientific_progress(project: WorkbenchProject, store: DurableStateStorePort, task: dict[str, Any],
                             row: dict[str, Any]) -> dict[str, Any]:
    """Join a compact observation by project, target, job and exact working directory."""
    try:
        monitor_id = (task.get("background_monitor") or {}).get("monitor_id")
        context = task.get("context") or task
        jobs = task.get("job_ids") or []
        if not monitor_id or not jobs or context.get("engine") != "vasp":
            return row
        job = str(jobs[0])
        observed = task.get("last_observation") or {}
        scheduler = (observed.get("scheduler") or {}).get("jobs") or {}
        raw = (scheduler.get("lookup_by_job") or {}).get(job) or {}
        workdir = context.get("remote_workdir") or raw.get("WorkDir")
        if not workdir or raw.get("WorkDir", workdir) != workdir:
            return row
        directory = _directory(project, monitor_id)
        if directory is None:
            return row
        state = _worker_state(store, directory, project)
        settings = state.get("settings") or {}
        summary = state.get("last_summary") or {}
        target = context.get("target")
        if (state.get("project_root") != str(project.root)
                or not isinstance(settings.get("job_ids"), list) or not isinstance(settings.get("workdirs"), list)
                or settings.get("monitor_kind") != "vasp" or not target or settings.get("target") != target
                or summary.get("target", target) != target or job not in settings.get("job_ids", [])
                or workdir not in settings.get("workdirs", [])):
            return row
        points = [p for p in summary.get("scientific_progress", []) if isinstance(p, dict)
                  and p.get("job_id") == job and p.get("workdir") == workdir]
        if len(points) != 1:
            return row
        epoch = raw.get("allocation_epoch") or raw.get("StartTime")
        if epoch and points[0].get("allocation_epoch", epoch) != epoch:
            return row
        fields = _force_fields(points[0])
        if fields:
            stamp = summary.get("observed_at") or state.get("last_sampled_at")
            return {**row, "scientific_progress": {
                "job_id": job, "workdir": workdir, **fields,
                "sampled_at": stamp if isinstance(stamp, str) else None,
            }}
    except (AttributeError, OSError, ValueError, TypeError, RuntimeError, OverflowError):
        # Optional observations must not hide the authority task if unavailable.
        pass
    return row


def _legacy_worker_is_live(project: WorkbenchProject, monitor_id: str,
                           store: DurableStateStorePort | None = None, *, poll: int = 45) -> bool:
    """Read the existing worker heartbeat; registration alone is not liveness."""
    try:
        directory = _directory(project, monitor_id)
        if directory is None:
            return False
        heartbeat = _component(store, directory, "heartbeat.json")
        age = (datetime.now(UTC) - datetime.fromisoformat(heartbeat["heartbeat_at"])).total_seconds()
        pid = heartbeat["pid"]
        if heartbeat.get("monitor_id") != monitor_id or type(pid) is not int or not 0 < pid < 2**31:
            return False
        if store is not None:
            process = _component(store, directory, "process.json")
            if type(process.get("pid")) is not int or process["pid"] != pid:
                return False
        if not 0 <= age <= poll + min(300, max(30, poll)):
            return False
        return process_is_alive(pid) is True
    except (OSError, KeyError, TypeError, ValueError, RuntimeError):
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
                **(current.payload if current and current.payload.get("run") == run else {}),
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


def _observe(service: WorkbenchService, project: WorkbenchProject, task_id: str, run: dict[str, Any],
             monitor_id: str | None = None) -> None:
    store = service.operations[project.id].store
    digest = hashlib.sha256((project.id + ":" + task_id).encode()).hexdigest()
    evidence = getattr(project.application, "authority_context", {}).get("evidence_root")
    lock_path = (service.evidence_root if evidence is None else Path(evidence)) / ("workbench-observe-" + digest)
    key = DurableStateKey(scope="workbench_monitor", entity_id=project.id + ":" + task_id)
    with project_file_lock(lock_path):
        current = store.read(key)
        previous = current.payload if current and current.payload.get("run") == run else {}
        if _stopped(previous) or previous.get("status") == "terminal_observed":
            return
        now = datetime.now(UTC)
        started_at = previous.get("started_at") or now.isoformat()
        deadline = previous.get("deadline")
        if service.monitor_deadline_seconds is not None:
            limit = datetime.fromisoformat(started_at) + timedelta(seconds=service.monitor_deadline_seconds)
            if not deadline or limit < datetime.fromisoformat(deadline):
                deadline = limit.isoformat()
        expired = bool(deadline and now >= datetime.fromisoformat(deadline))
        if monitor_id and (directory := _directory(project, monitor_id)) is not None:
            state = _worker_state(store, directory, project)
            if _stopped(state):
                return
            settings = state.get("settings") or {}
            if state.get("deadline") is not None:
                if not _finite(state["deadline"]):
                    raise ValueError("monitor_deadline_invalid")
                expired = expired or now.timestamp() >= state["deadline"]
            if not expired and _legacy_worker_is_live(project, monitor_id, store, poll=settings.get("poll_seconds", 45)):
                _defer_legacy_monitor(service, project, task_id, monitor_id, run)
                return
        next_poll = previous.get("next_poll_at")
        if expired and previous.get("status") == "paused_deadline":
            return
        if not expired and next_poll and datetime.fromisoformat(next_poll) > now:
            return
        # The listing may predate a concurrent recovery or another run of this task.
        reader = getattr(project.application, "task", None)
        if callable(reader):
            bound = reader(task_id)
            if not bound or monitor_run(bound) != run:
                return
            registration = bound.get("background_monitor") or {}
            if registration.get("monitor_id") != monitor_id or _stopped(registration):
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
            result: dict[str, object]
            if expired:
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
        payload["next_poll_at"] = None if expired else (datetime.now(UTC) + timedelta(seconds=interval)).isoformat()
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
