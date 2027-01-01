"""Read-only adaptation of existing quantum-engine scheduler observations."""

from __future__ import annotations

import posixpath
import re
from typing import Any

from chem_compute_ops.remote_observation import (
    allocation_conflicts,
    annotate_slurm_exits,
    complete_remote_receipt,
    slurm_timestamp,
)

SCHEMA = "chem.compute.scheduler-observation.v1"
_ID = re.compile(r"[0-9]+(?:_[0-9]+)?")
_FAILED = {"FAILED", "TIMEOUT", "OUT_OF_MEMORY", "OOM", "NODE_FAIL", "BOOT_FAIL", "DEADLINE", "PREEMPTED"}
_RUNNING = {"RUNNING", "COMPLETING", "CONFIGURING", "RESIZING", "SIGNALING", "STAGE_OUT"}
_PENDING = {"PENDING", "REQUEUED", "REQUEUE_HOLD", "REQUEUE_FED"}


def _state(row: dict[str, Any]) -> str:
    raw = str(row.get("JobState") or row.get("State") or "").strip()
    # sacct adds the cancelling operator; truncated state names are not evidence.
    return "CANCELLED" if re.fullmatch(r"CANCELLED(?: by [0-9]+)?", raw) else raw


def allocation_job_id(row: dict[str, Any]) -> str:
    value = str(row.get("JobId") or row.get("JobID") or "")
    if "." in value:
        return value
    if row.get("JobId") and row.get("JobID") and str(row["JobId"]) != str(row["JobID"]):
        return ""
    array, index = row.get("ArrayJobId"), row.get("ArrayTaskId")
    if array is not None and index is not None and str(index).isdigit():
        return f"{array}_{index}"
    return value


def _successful(execution: Any) -> bool:
    if not isinstance(execution, dict) or not complete_remote_receipt(execution, allow_fixture=True):
        return False
    code = execution.get("exit_code")
    return code is None or (type(code) is int and code == 0)


def _checked_detail(row: dict[str, Any], evidence: dict[str, Any], job: str) -> dict[str, Any]:
    """Replay pre-annotation job details without modifying the archived snapshot."""
    account = row.get("accounting")
    if account is None or row.get("exit_conflicts"):
        return row
    if (
        not isinstance(account, dict)
        or not _successful(evidence.get("fallback"))
        or allocation_job_id(account) != job
        or allocation_conflicts(row, account)
    ):
        return {**row, "reconciliation_required": True}
    steps = account.get("steps", [])
    if (
        not isinstance(steps, list)
        or any(not isinstance(step, dict) for step in steps)
        or any(not isinstance(r.get("ExitCode", ""), str) for r in (row, account, *steps))
    ):
        return {**row, "reconciliation_required": True}
    controller = dict(row)
    accounting = dict(account)
    accounting.setdefault("JobId", job)
    annotate_slurm_exits(controller, accounting)
    return controller


def _cancellation(primary, account):
    """Only a complete allocation State can identify a requesting UID, never a person."""
    unknown = {"requester_uid": None, "reason_confirmed": False}
    allocation = primary
    if isinstance(account, dict):
        primary_state = primary.get("JobState") or primary.get("State")
        account_state = account.get("JobState") or account.get("State")
        if primary_state not in (None, "CANCELLED") and primary_state != account_state:
            return unknown
    if isinstance(account, dict) and primary.get("detail_source") != "sacct":
        # A controller often returns bare CANCELLED. Do not borrow the actor
        # from another run of the same job number, or from a batch step.
        if (allocation_conflicts(primary, account) or not primary.get("WorkDir")
                or primary["WorkDir"] != account.get("WorkDir")
                or not all(slurm_timestamp(row.get(key)) for row in (primary, account)
                           for key in ("SubmitTime", "StartTime"))):
            return unknown
        allocation = account
    state = str(allocation.get("JobState") or allocation.get("State") or "")
    match = re.fullmatch(r"CANCELLED by ([0-9]{1,10})", state)
    if not match:
        return unknown
    source = "sacct" if allocation is account or allocation.get("detail_source") == "sacct" else "job_detail"
    return {**unknown, "requester_uid": match[1], "source": source, "reported_state": state}


def scheduler_observation(scheduler: dict[str, Any], job_ids: list[str]) -> dict[str, Any]:
    """Only unique requested allocations and successful per-source reads count."""
    result = scheduler.get("result")
    usable = scheduler.get("call_status") == "ok" and isinstance(result, dict)
    data = result if usable else {}
    usable = usable and data.get("status") in {"ok", "partial_ok"}
    valid_request = (
        bool(job_ids)
        and len(set(job_ids)) == len(job_ids)
        and all(_ID.fullmatch(job) for job in job_ids)
    )
    observations = []
    scheduler_sources = data.get("sources") if isinstance(data.get("sources"), list) else []
    pending = data.get("reconciliation_required_job_ids") or []
    unresolved = data.get("failed_by_job") if "observations_by_job" in data else None
    for job in dict.fromkeys(job_ids):
        item: dict[str, Any] = {
            "job_id": job,
            "status": "unknown",
            "terminal_confirmed": False,
            "reason": "scheduler_evidence_unavailable",
        }
        if usable:
            item["snapshot_id"] = data.get("snapshot_id")
            item["observed_at"] = data.get("observed_at")
            item["source_observations"] = [
                dict(source)
                for source in scheduler_sources
                if isinstance(source, dict)
                and (str(source.get("source_id") or "").endswith(f":{job}")
                     or source.get("source_id") == "queue")
            ]
        observations.append(item)
        if not usable or not valid_request:
            continue
        if isinstance(data.get("lookup_by_job"), dict):
            # Framed VASP monitor already validates per-source reads. Preserve its
            # missing/conflicting-source failures even if other jobs were observed.
            job_errors = data.get("errors_by_job") or {}
            if job in job_errors:
                job_error = job_errors[job]
                if isinstance(job_error, dict) and isinstance(job_error.get("failure_class"), str):
                    item["failure_class"] = job_error["failure_class"]
                continue
            receipt = data.get("execution") or {}
            if receipt.get("status") not in {"completed", "partial", "fixture"}:
                continue
            source_kind = "fixture" if receipt.get("execution_location") == "fixture" else "remote"
            primary = data["lookup_by_job"].get(job)
            account = (data.get("accounting_by_job") or {}).get(job)
            if not isinstance(primary, dict):
                continue
            allocation = primary
            conflicts = []
            if allocation_job_id(primary) != job:
                conflicts.append({
                    "field": "job_id",
                    "values": {"requested": job, "job_detail": allocation_job_id(primary)},
                })
            if isinstance(account, dict):
                if allocation_job_id(account) != job:
                    conflicts.append(
                        {
                            "field": "job_id",
                            "values": {
                                "job_detail": allocation_job_id(primary),
                                "accounting": allocation_job_id(account),
                            },
                        }
                    )
                if _state(account) and _state(primary) and _state(account) != _state(primary):
                    conflicts.append(
                        {
                            "field": "state",
                            "values": {
                                "job_detail": _state(primary),
                                "accounting": _state(account),
                            },
                        }
                    )
                first_exit, second_exit = primary.get("ExitCode"), account.get("ExitCode")
                if first_exit and second_exit and first_exit != second_exit:
                    conflicts.append(
                        {
                            "field": "exit_code",
                            "values": {"job_detail": first_exit, "accounting": second_exit},
                        }
                    )
                first_dir, second_dir = primary.get("WorkDir"), account.get("WorkDir")
                if (
                    first_dir
                    and second_dir
                    and posixpath.normpath(str(first_dir)) != posixpath.normpath(str(second_dir))
                ):
                    conflicts.append(
                        {
                            "field": "workdir",
                            "values": {"job_detail": str(first_dir), "accounting": str(second_dir)},
                        }
                    )
                primary = {
                    **primary,
                    "JobState": _state(primary) or _state(account),
                    "ExitCode": first_exit or second_exit,
                    "WorkDir": first_dir or second_dir,
                }
            if conflicts:
                item["reason"] = "scheduler_observations_conflict"
                item["conflicts"] = [
                    {
                        **conflict,
                        "sources": [f"scontrol:{job}", f"sacct:{job}"],
                        "observed_at": data.get("observed_at"),
                        "source_observations": item["source_observations"],
                    }
                    for conflict in conflicts
                ]
                continue
        else:
            rows = data.get("jobs") or []
            matches = [r for r in rows if isinstance(r, dict) and allocation_job_id(r) == job]
            if len(matches) != 1:
                item["reason"] = "scheduler_job_missing_or_duplicate"
                continue
            primary = matches[0]
            # Older receipts put successful reads under failed_by_job as well.
            by_job = data.get("observations_by_job", data.get("failed_by_job"))
            evidence = by_job.get(job) if isinstance(by_job, dict) else None
            if not isinstance(evidence, dict):
                continue
            source = "fallback" if primary.get("detail_source") == "sacct" else "primary"
            if not _successful(evidence.get(source)):
                continue
            source_kind = "fixture" if evidence[source].get("status") == "fixture" else "remote"
            primary = _checked_detail(primary, evidence, job)
            allocation, account = primary, primary.get("accounting")
        if primary.get("exit_code_sources"):
            item["exit_code_sources"] = primary["exit_code_sources"]
        if (
            primary.get("exit_conflicts")
            or primary.get("reconciliation_required")
            or not isinstance(pending, list)
            or job in pending
            or (isinstance(unresolved, dict) and job in unresolved)
        ):
            item["reason"] = "scheduler_observations_conflict"
            if primary.get("exit_conflicts"):
                item["conflicts"] = primary["exit_conflicts"]
            if isinstance(unresolved, dict) and isinstance(unresolved.get(job), dict):
                item["missing_observations"] = [
                    {"source_id": source, "failure_class": probe.get("failure_class")}
                    for source, probe in unresolved[job].items()
                    if isinstance(probe, dict) and not _successful(probe) and not probe.get("resolved_by")
                ]
            continue
        queue_rows = data.get("queue")
        if isinstance(queue_rows, dict):
            queue_rows = queue_rows.get("jobs")
        if isinstance(queue_rows, list):
            active_matches = [
                row
                for row in queue_rows
                if isinstance(row, dict)
                and str(row.get("job_id") or row.get("JobId") or row.get("JobID") or "") == job
                and str(row.get("state") or row.get("JobState") or row.get("State") or "")
                .strip()
                .upper()
                in _RUNNING | _PENDING
            ]
            raw_state = _state(primary)
            if active_matches and raw_state not in _RUNNING | _PENDING:
                item["reason"] = "scheduler_observations_conflict"
                item["conflicts"] = [
                    {
                        "field": "queue_state",
                        "sources": [f"scontrol:{job}", f"sacct:{job}", "queue"],
                        "observed_at": data.get("observed_at"),
                        "source_observations": item.get("source_observations", []),
                        "values": {
                            "terminal_source": raw_state,
                            "queue": [
                                str(row.get("state") or row.get("JobState") or row.get("State"))
                                for row in active_matches
                            ],
                        },
                    }
                ]
                continue
        raw, exit_code = _state(primary), str(primary.get("ExitCode") or "")
        queue_source = next(
            (
                source
                for source in item.get("source_observations", [])
                if source.get("source_id") == "queue"
            ),
            None,
        )
        if queue_source and queue_source.get("status") != "observed" and raw not in _RUNNING | _PENDING:
            item["reason"] = "scheduler_queue_observation_unavailable"
            item["missing_observations"] = [
                {
                    "source_id": "queue",
                    "status": queue_source.get("status"),
                    "failure_class": (queue_source.get("error") or {}).get("failure_class"),
                    "observed_at": queue_source.get("raw_completed_at"),
                }
            ]
            continue
        status = (
            "completed"
            if raw == "COMPLETED" and exit_code == "0:0"
            else "cancelled"
            if raw == "CANCELLED"
            else "failed"
            if raw in _FAILED
            else "running"
            if raw in _RUNNING
            else "pending"
            if raw in _PENDING
            else "waiting"
            if raw == "SUSPENDED"
            else "unknown"
        )
        item.update(
            status=status,
            raw_state=raw,
            exit_code=exit_code,
            source_kind=source_kind,
            terminal_confirmed=status in {"completed", "failed", "cancelled"},
            reason="scheduler_observed"
            if status != "unknown"
            else "scheduler_state_or_exit_unconfirmed",
        )
        if status == "cancelled":
            item["cancellation"] = _cancellation(allocation, account)
        if primary.get("WorkDir"):
            item["workdir"] = str(primary["WorkDir"])
    for item in observations:
        if item["reason"] in {
            "scheduler_observations_conflict",
            "scheduler_queue_observation_unavailable",
        }:
            item["recommended_recheck"] = {
                "read_only": True,
                "job_ids": [item["job_id"]],
                "commands": [
                    f"sacct -X -j {item['job_id']} --noheader --parsable2 --format=JobID,State,ExitCode,WorkDir",
                    f"scontrol show job {item['job_id']}",
                    f"squeue -h -j {item['job_id']} -o '%i|%T'",
                ],
                "max_attempts": 1,
            }
    if usable:
        result_metadata = {
            "snapshot_id": data.get("snapshot_id"),
            "observed_at": data.get("observed_at"),
            "target": data.get("target"),
            "source_observations": [dict(source) for source in scheduler_sources if isinstance(source, dict)],
        }
    else:
        result_metadata = {}
    states = {item["status"] for item in observations}
    terminal = bool(observations) and all(item["terminal_confirmed"] for item in observations)
    status = (
        "unknown"
        if not states or "unknown" in states
        else "running"
        if "running" in states
        else "waiting"
        if "waiting" in states
        else "pending"
        if "pending" in states
        else "failed"
        if "failed" in states
        else "cancelled"
        if "cancelled" in states
        else "completed"
    )
    return {
        "schema_version": SCHEMA,
        "job_ids": job_ids,
        "jobs": observations,
        "status": status,
        "terminal_confirmed": terminal,
        **result_metadata,
        **({"job_id": job_ids[0]} if len(job_ids) == 1 else {}),
    }
