"""Single registration and restart reconstruction for existing task monitors."""
from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import monitor_storage
from chem_mcp_shared import JsonDict, remote_read_path_blocker
from monitor_notifications import NOTIFICATION_FIELDS, POLICY_VERSION, WAKEUP_EVENT_TYPES
from project_monitor_config import _monitor_directory, _validated_start
from project_monitor_process import (
    _finalize_requested_stop,
    _source_fingerprint,
    _spawn_worker,
    _worker_is_alive,
)
from project_monitor_store import (
    _append_registry_event,
    _atomic_json,
    _file_lock,
    _read_state,
    _worker_receipt,
)
from project_monitor_values import (
    _SDK_MONITOR_THREAD,
    MONITOR_RESUME_VERSION,
    MONITOR_SCHEMA,
    _json_bytes,
    _recoverable_monitor,
    _recovering_status,
    _utc_now,
    current_sdk_monitor_thread,
)
from servers.authorization import EVIDENCE_ROOT_ENV


def _submission_elements(job_ids: list[str]) -> list[str]:
    """An array's sbatch ID is a receipt, not another element to poll."""
    parents = set()
    for job in job_ids:
        parent, _, index = job.partition("_")
        if parent.isdecimal() and index.isdecimal():
            parents.add(parent)
    return [job for job in job_ids if job not in parents]


def _task_references(settings: JsonDict) -> list[str]:
    return settings.get("task_refs") or ([settings["task_ref"]] if settings.get("task_ref") else [])


def _recovery_binding_error(state: JsonDict, *, evidence_root: Path | None = None) -> str | None:
    """Recheck the current task binding before resuming a submission monitor."""
    from chem_compute_ops.project_authorization import project_authorization_scope
    from chem_compute_ops.project_task_store import latest_task, read_task_record

    settings = state.get("settings") or {}
    refs = _task_references(settings)
    if not settings.get("submission_followup") or not refs:
        return None
    root = state.get("project_root")
    if not root:
        return "monitor_project_root_required"
    jobs, paths = set(), set()
    args = {"project_root": root}
    if evidence_root is not None:
        # Resolve both records from this monitor's store, never an unrelated
        # default evidence directory on the machine running the new worker.
        args["evidence_root"] = str(evidence_root)
    for ref in refs:
        try:
            with project_authorization_scope(root, read_only=True):
                bound = read_task_record(ref, args)
                record = latest_task({**args, "task_id": bound["task_id"]})
        except (KeyError, OSError, ValueError):
            return "monitor_task_identity_unavailable"
        if not record or record.get("submission_uncertain"):
            return "monitor_task_identity_unavailable"
        context = record.get("context") or {}
        original = bound.get("context") or {}
        if not isinstance(context, dict) or not isinstance(original, dict):
            return "monitor_task_identity_unavailable"
        # Sets of job IDs and paths cannot detect two tasks exchanging directories.
        # Compare each saved submission to its own latest record before taking the union.
        if (record.get("job_ids") != bound.get("job_ids") or context.get("target") != settings.get("target")
                or any(bound.get(key) and bound[key] != record.get(key) for key in ("task_id", "calculation_id"))
                or any(original.get(key) and original[key] != context.get(key)
                       for key in ("target", "engine", "remote_root", "remote_workdir"))
                or (settings.get("remote_root") and context.get("remote_root") != settings["remote_root"])):
            return "monitor_task_identity_mismatch"
        jobs.update(record.get("job_ids") or [])
        paths.add(context.get("remote_workdir"))
    watched = settings.get("job_ids") or []
    if not isinstance(watched, list) or not all(isinstance(job, str) for job in watched):
        return "monitor_task_identity_mismatch"
    elements = _submission_elements(watched)
    if jobs != set(elements) or (settings.get("workdirs") and set(settings["workdirs"]) != paths):
        return "monitor_task_identity_mismatch"
    # Older auto-registrations also watched the array parent. Repair only
    # after checking every exact element against its current task binding.
    settings["job_ids"] = elements
    return None


def recover_background_monitors(
    evidence_root: str | Path | None = None, *, project_root: str | None = None,
) -> JsonDict:
    """Scan persisted monitor states and restart active workers after MCP restart."""
    if evidence_root is None:
        # Startup has no project identity. The configured base contains the
        # existing evidence for every project served by this MCP process.
        configured_root = os.environ.get(EVIDENCE_ROOT_ENV)
        if not configured_root:
            return {"status": "skipped", "reason": "evidence_root_unavailable", "scanned": 0}
        evidence_root = Path(configured_root)
        if (
            not evidence_root.is_absolute()
            or evidence_root.resolve() != evidence_root
            or not evidence_root.is_dir()
        ):
            return {"status": "skipped", "reason": "evidence_root_unavailable", "scanned": 0}
    evidence_path = Path(evidence_root).expanduser().resolve()
    roots: list[Path] = []
    direct_root = evidence_path / "background-monitors"
    if direct_root.is_dir() and not direct_root.is_symlink():
        roots.append(direct_root)
    projects_root = evidence_path / "projects"
    if project_root is None and projects_root.is_dir() and not projects_root.is_symlink():
        for project in sorted(projects_root.iterdir()):
            if not project.is_dir() or project.is_symlink():
                continue
            candidate = project / "background-monitors"
            if candidate.is_dir() and not candidate.is_symlink():
                roots.append(candidate)
    candidates = set(monitor_storage.registered_directories(evidence_path))
    for root in roots:
        candidates.update(root.iterdir())
        # All projects share one PostgreSQL registry. SQLite registries are local.
        if root.parent != evidence_path and monitor_storage.authority_backend() == "sqlite":
            candidates.update(monitor_storage.registered_directories(root.parent))
    scanned = restarted = 0
    errors: list[str] = []
    for directory in sorted(candidates):
        # Explicit project recovery receives an already scoped evidence root.
        # Startup without a project still scans every existing registration.
        if project_root is not None and directory.parent != direct_root:
            continue
        try:
            if (not directory.is_relative_to(evidence_path) or not directory.is_dir()
                    or directory.resolve() != directory):
                continue
            state = _read_state(directory)
            scanned += 1
            if not _recoverable_monitor(state):
                continue
            # Serialize recovery with an explicit operator-triggered recover
            # action and with another MCP process performing startup scanning.
            with _file_lock(directory / "recovery.lock"):
                alive = _worker_is_alive(directory)
                process_path = directory / "process.json"
                # A missing process record is the crash window between the
                # durable state write and _spawn_worker's PID receipt. During
                # this interval a live worker can already hold worker.lock.
                if alive:
                    continue
                if alive is None and _worker_receipt(process_path) is not None:
                    errors.append(f"{directory.name}:worker_status_unknown")
                    continue
                state = _read_state(directory)
                if not _recoverable_monitor(state):
                    continue
                if project_root is not None and (
                    state.get("project_root") != project_root or state.get("monitor_id") != directory.name
                ):
                    errors.append(f"{directory.name}:monitor_recovery_binding_mismatch")
                    continue
                if _finalize_requested_stop(directory, state):
                    continue
                if reason := _recovery_binding_error(state, evidence_root=directory.parent.parent):
                    errors.append(f"{directory.name}:{reason}")
                    continue
                try:
                    state.update(
                        status=_recovering_status(state),
                        updated_at=_utc_now(),
                        recovery_count=int(state.get("recovery_count") or 0) + 1,
                    )
                    _atomic_json(directory / "state.json", state)
                    pid = _spawn_worker(directory)
                except (OSError, ValueError) as exc:
                    errors.append(f"{directory.name}:worker_restart:{type(exc).__name__}")
                    state.update(
                        interrupted_monitor_status=state["status"],
                        status="failed",
                        error=f"worker_restart_failed:{type(exc).__name__}",
                        updated_at=_utc_now(),
                    )
                    _atomic_json(directory / "state.json", state)
                else:
                    # A failed registry refresh cannot undo a live worker.
                    restarted += 1
                    _append_registry_event(directory, action="recovered", pid=pid)
        except monitor_storage.DurableStateIntegrityError:
            # A database outage affects all directories. Defer at the host.
            raise
        except (OSError, ValueError, TypeError, KeyError) as exc:
            # Empty directories can precede the first state write. Corrupt
            # evidence affects only its monitor and must never start a worker.
            if str(exc) != "monitor_not_found":
                errors.append(f"{directory.name}:{type(exc).__name__}")
    result: JsonDict = {"status": "ok" if not errors else "partial", "scanned": scanned, "restarted": restarted}
    if errors:
        result["errors"] = errors
    return result


def _start(arguments: JsonDict) -> JsonDict:
    settings = _validated_start(arguments)
    project_root = str(Path(arguments["project_root"]).resolve())
    registered_submission = arguments.get("_submission_followup") is True
    if registered_submission:
        settings["submission_followup"] = True
    deduplicate = registered_submission or settings["monitor_kind"] == "slurm"
    if deduplicate:
        identity = {
            "project_root": project_root,
            "target": settings["target"],
            "job_ids": sorted(settings["job_ids"]),
            "thread_id": settings["codex_thread_id"],
        }
        monitor_id = "slurm." + hashlib.sha256(_json_bytes(identity)).hexdigest()
    else:
        monitor_id = uuid.uuid4().hex
    directory = _monitor_directory(arguments, monitor_id)
    directory.mkdir(parents=True, exist_ok=deduplicate)
    state = {
        "schema_version": MONITOR_SCHEMA,
        "monitor_id": monitor_id,
        "status": "starting",
        "created_at": _utc_now(),
        "updated_at": _utc_now(),
        "deadline": time.time() + settings["max_seconds"],
        "settings": settings,
        "project_root": project_root,
        "codex_wakeup": {
            "enabled": bool(settings["codex_thread_id"]),
            "thread_id": settings["codex_thread_id"],
            "cli_path": settings["codex_cli_path"],
            "delivery": "event_only",
            "wake_on": settings["wake_on"],
        },
        "poll_count": 0,
        "notification_policy_version": POLICY_VERSION,
        "settings_revision": 0,
        "sampled_count": 0,
        "suppressed_event_count": 0,
        "wake_count": 0,
        "queued_count": 0,
        "delivery_status": "none",
        "awaiting_acknowledgement": False,
        "last_sampled_at": None,
        "last_notified_at": None,
        "consecutive_observation_failures": 0,
        "last_snapshot_sha256": None,
        "last_event_id": None,
        "stop_requested": False,
    }
    bound_thread = _SDK_MONITOR_THREAD.get()
    if bound_thread and bound_thread == settings["codex_thread_id"]:
        state["sdk_resume_binding"] = {
            "version": MONITOR_RESUME_VERSION,
            "thread_id": bound_thread,
        }
    # The directory alone does not prove registration. Let competing callers
    # join the first durable registration under the same lock as recovery.
    with _file_lock(directory / "recovery.lock"):
        if deduplicate:
            try:
                existing = _read_state(directory)
            except ValueError as exc:
                # Only an empty registration can be claimed. A process receipt
                # or old artifacts with missing state need explicit recovery.
                if (str(exc) != "monitor_not_found"
                        or any(path.name != "recovery.lock" for path in directory.iterdir())
                        or _worker_receipt(directory / "process.json") is not None):
                    raise
            else:
                current = existing["settings"]
                if (existing.get("project_root") != project_root
                        or set(current.get("job_ids", ())) != set(settings["job_ids"])
                        or any(current.get(key) != settings.get(key)
                               for key in ("target", "remote_root", "codex_thread_id"))
                        or set(_task_references(current)) != set(_task_references(settings))
                        or current.get("monitor_kind", "vasp") != settings["monitor_kind"]
                        or set(current.get("workdirs", ())) != set(settings["workdirs"])):
                    return {
                        "status": "failed",
                        "reason": "monitor_registration_binding_changed",
                        "monitor_id": monitor_id,
                        "registration_reused": False,
                        "can_promote_to_success": False,
                    }
                if existing.get("status") == "failed" and _recoverable_monitor(existing):
                    return {
                        "status": "failed",
                        "reason": existing["error"],
                        "monitor_id": monitor_id,
                        "registration_reused": True,
                        "can_promote_to_success": False,
                    }
                return {
                    "status": "already_registered",
                    "monitor_authority": monitor_storage.authority_backend(),
                    "monitor_id": monitor_id,
                    "monitor_status": existing.get("status"),
                    "monitor_dir": str(directory),
                    "job_ids": settings["job_ids"],
                    "thread_id": settings["codex_thread_id"],
                    "delivery_mode": current.get("delivery_mode", "queue"),
                    "effective_notification_profile": current.get("effective_notification_profile"),
                    "registration_reused": True,
                    "can_promote_to_success": False,
                }
        state["source_sha256"] = _source_fingerprint()
        _atomic_json(directory / "state.json", state)
        try:
            child_pid = _spawn_worker(directory)
        except OSError as exc:
            state.update(status="failed", error=f"worker_start_failed:{type(exc).__name__}", updated_at=_utc_now())
            _atomic_json(directory / "state.json", state)
            return {"status": "failed", "monitor_id": monitor_id, "error": state["error"]}
    _append_registry_event(directory, action="registered", pid=child_pid)
    return {
        "status": "started",
        "monitor_authority": monitor_storage.authority_backend(),
        "monitor_id": monitor_id,
        "pid": child_pid,
        "monitor_dir": str(directory),
        "poll_seconds": settings["poll_seconds"],
        "delivery_mode": settings["delivery_mode"],
        "effective_notification_profile": settings["effective_notification_profile"],
        "notification_reason": settings["notification_reason"],
        "deadline": datetime.fromtimestamp(state["deadline"], UTC).isoformat(),
        "side_effects": "bounded read-only SSH snapshots; no submit/cancel/remote writes",
        "codex_wakeup": {
            "enabled": bool(settings["codex_thread_id"]),
            "mode": "event_driven" if settings["codex_thread_id"] else "not_bound",
            "delivery_mode": settings["delivery_mode"],
            "mechanism": (
                "codex queue --thread <current-thread> --resume" if settings["delivery_mode"] == "queue"
                else "Codex App Server or a bound MCP response, with safe queue fallback"
            ) if settings["codex_thread_id"] else None,
            "thread_id": settings["codex_thread_id"],
            "event_types": sorted(WAKEUP_EVENT_TYPES),
            "wake_on": settings["wake_on"],
            "sampling_is_silent": True,
        },
        "can_promote_to_success": False,
    }


def register_submission_monitor(arguments: JsonDict, result: JsonDict) -> JsonDict:
    """Register only confirmed Slurm submissions, preserving submission outcome."""
    monitor_requested = arguments.get("background_monitor", True)
    if type(monitor_requested) is not bool:
        return {"status": "failed", "reason": "background_monitor_invalid"}
    if not monitor_requested:
        return {"status": "skipped", "reason": "background_monitor_disabled"}
    if arguments.get("execute") is not True or arguments.get("backend", "remote") == "local":
        return {"status": "skipped", "reason": "submission_not_remote_execution"}
    if not str(arguments.get("project_root") or "").strip():
        return {"status": "skipped", "reason": "project_root_missing"}
    if not str(arguments.get("target") or "").strip():
        return {"status": "skipped", "reason": "monitor_target_required"}
    if result.get("submission_uncertain") or result.get("recording_error"):
        return {"status": "skipped", "reason": "submission_or_recording_uncertain"}
    nested = result.get("details") if isinstance(result.get("details"), dict) else {}
    submission = nested.get("submission") if isinstance(nested.get("submission"), dict) else {}
    scheduler = str(
        result.get("scheduler")
        or submission.get("scheduler")
        or nested.get("scheduler")
        or ""
    ).strip().lower()
    if scheduler != "slurm":
        return {"status": "skipped", "reason": "confirmed_slurm_scheduler_not_returned"}
    raw_job_ids = result.get("job_ids")
    job_ids = [
        str(value)
        for value in raw_job_ids
        if isinstance(value, (str, int)) and str(value).strip()
    ] if isinstance(raw_job_ids, list) else []
    job_id = result.get("job_id") or result.get("scheduler_job_id")
    if isinstance(job_id, (str, int)) and str(job_id) not in job_ids:
        job_ids.insert(0, str(job_id))
    job_ids = _submission_elements(job_ids)
    if not job_ids:
        return {"status": "skipped", "reason": "slurm_job_id_missing"}
    remote_root = str(arguments.get("remote_root") or "")
    workdir = str(arguments.get("remote_workdir") or "")
    exact_vasp_workdir = (
        arguments.get("engine") == "vasp"
        and len(job_ids) == 1
        and remote_root.startswith("/")
        and workdir.startswith(remote_root.rstrip("/") + "/")
        and (not arguments.get("scheduler_workdir") or arguments["scheduler_workdir"] == workdir)
        and not remote_read_path_blocker(workdir, remote_root=remote_root)
    )
    start_arguments: JsonDict = {
        "action": "start",
        "monitor_kind": "vasp" if exact_vasp_workdir else "slurm",
        "_submission_followup": True,
        "project_root": str(arguments["project_root"]),
        "target": arguments.get("target"),
        "job_ids": job_ids,
        "task_ref": result.get("task_record_ref") or result.get("task_record_path"),
        # Singular ref/path are aliases. Only the plural array fields describe
        # multiple tasks. The validator uses task_ref when task_refs is absent.
        "task_refs": result.get("task_record_refs") or result.get("task_record_paths") or None,
        "codex_thread_id": arguments.get("codex_thread_id") or current_sdk_monitor_thread() or "",
        "poll_seconds": arguments.get("monitor_poll_seconds", min(180, arguments.get("monitor_max_seconds", 86400)) if type(arguments.get("monitor_max_seconds", 86400)) is int else 180),
        "max_seconds": arguments.get("monitor_max_seconds", 86400),
        "background_monitor": True,
    }
    if exact_vasp_workdir:
        start_arguments.update(remote_root=remote_root, workdirs=[workdir])
    for field in NOTIFICATION_FIELDS:
        if field in arguments:
            start_arguments[field] = arguments[field]
    options = arguments.get("monitor_options")
    if isinstance(options, dict):
        start_arguments.update({key: value for key, value in options.items() if key in {
            *NOTIFICATION_FIELDS, "wake_on", "scientific_profile", "stall_after", "walltime_minimum_loops",
        }})
    if arguments.get("evidence_root"):
        start_arguments["evidence_root"] = arguments["evidence_root"]
    try:
        receipt = _start(start_arguments)
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as exc:
        return {
            "status": "failed",
            "reason": str(exc),
            "submission_preserved": True,
            "job_ids": job_ids,
        }
    return {
        "status": "registered" if receipt.get("status") == "started" else receipt.get("status"),
        "monitor_id": receipt.get("monitor_id"),
        "monitor_authority": receipt.get("monitor_authority"),
        "monitor_status": receipt.get("monitor_status", receipt.get("status")),
        "job_ids": job_ids,
        "thread_id": (receipt.get("codex_wakeup") or {}).get("thread_id")
        or receipt.get("thread_id"),
        "registration_reused": receipt.get("registration_reused", False),
        "delivery_mode": receipt.get("delivery_mode"),
        "effective_notification_profile": receipt.get("effective_notification_profile"),
        "notification_reason": receipt.get("notification_reason"),
        "submission_preserved": True,
        **({"reason": receipt.get("reason") or receipt.get("error"), "next_wait_point": "monitor_recovery"}
           if receipt.get("status") == "failed" else {"next_wait_point": "background_monitor_events"}),
    }
