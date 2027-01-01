"""Real-run scheduler and progress observations and log previews."""
from __future__ import annotations

import posixpath
import re
import time
from datetime import datetime
from pathlib import Path

from chem_mcp_shared import REMOTE_PROJECT_ROOT, JsonDict, remote_project_root_for_target
from mcp_execution_ports import run_remote_process as run_remote_process
from mcp_lifecycle_values import (
    lifecycle_boundary_fields,
    lifecycle_planned_response,
    lifecycle_result_response,
    lifecycle_skip,
    lifecycle_target_tool,
    merge_lifecycle_arguments,
)
from mcp_operation_values import optional_string as optional_string
from mcp_project_context import normalize_engine_name as normalize_engine_name
from mcp_remote_admission import validate_remote_authorization as validate_remote_authorization
from mcp_router_call import lifecycle_delegate_tool
from quantum_failure_diagnosis import quantum_failure_diagnosis
from quantum_job_status import allocation_job_id, scheduler_observation
from servers.remote_slurm_monitor import cancelled_before_start


def _slurm_value(value):
    if isinstance(value, str) and value.strip().lower() in {"", "(null)", "null", "none", "none assigned", "n/a", "unknown"}:
        return None
    return value


def _job_scheduler(
    observation: JsonDict, job: JsonDict, job_id: str, workdir: str, queue: JsonDict
) -> JsonDict:
    """Bind the requested allocation and path before attributing any output to them."""
    row = next((r for r in observation.get("jobs", []) if r.get("job_id") == job_id), {})
    status = row.get("status", "unknown")
    matches = [r for r in queue.get("jobs", []) if str(r.get("job_id")) == job_id]
    current = matches[0] if len(matches) == 1 else {}
    anomalies = []
    warnings = []
    expected = posixpath.normpath(workdir) if workdir and posixpath.isabs(workdir) else None
    dirs = {
        posixpath.normpath(p)
        for p in (job.get("WorkDir"), row.get("workdir"), *(r.get("workdir") for r in matches))
        if p
    }
    if (job and allocation_job_id(job) != job_id) or (expected and dirs - {expected}):
        identity = "mismatch"
        anomalies.append("scheduler_job_or_directory_mismatch")
    elif expected and dirs == {expected} and job and row.get("workdir"):
        identity = "matched"
    else:
        identity = "unknown"
        warnings.append("allocation_directory_unverified")
    if (
        len(matches) > 1
        or row.get("conflicts")
        or (current.get("state") and row.get("raw_state") and current["state"] != row["raw_state"])
    ):
        anomalies.append("scheduler_observations_conflict")
    if queue.get("completeness") in {"partial", "unknown"}:
        warnings.append("queue_incomplete")
        if row.get("terminal_confirmed"):
            status = "unknown"
    elif (
        queue.get("completeness") == "complete" and not matches and status in {"pending", "running"}
    ):
        warnings.append("live_queue_entry_missing")
    if anomalies:
        status = "unknown"
    if status == "unknown" and not anomalies:
        warnings.append(
            row.get("failure_class") or row.get("reason") or "scheduler_evidence_unavailable"
        )
    resources = {
        "cpus": job.get("NumCPUs") or job.get("AllocCPUS"),
        "partition": job.get("Partition") or current.get("partition"),
        "nodes": job.get("NumNodes") or job.get("NNodes") or current.get("nodes"),
        "node_list": None if status == "pending" else (
            _slurm_value(job.get("NodeList")) or _slurm_value(job.get("BatchHost"))
        ),
        "time_limit": job.get("TimeLimit") or job.get("Timelimit"),
    }
    elapsed = job.get("RunTime") or job.get("Elapsed") or current.get("time")
    raw = str(job.get("ElapsedRaw") or "")
    if not elapsed and raw.isdigit():
        minutes, seconds = divmod(int(raw), 60)
        hours, minutes = divmod(minutes, 60)
        elapsed = f"{hours:02}:{minutes:02}:{seconds:02}"
    never_allocated = status == "cancelled" and identity == "matched" and cancelled_before_start(job)
    if never_allocated:
        elapsed = None
        resources.pop("nodes", None)
        resources.pop("cpus", None)
    # Slurm's StartTime for a queued allocation is a forecast, not a run identifier.
    estimate = job.get("StartTime") if status == "pending" and identity == "matched" else None
    if estimate is not None:
        try:
            datetime.fromisoformat(estimate)
        except (TypeError, ValueError):
            estimate = None
    return {
        "job_id": job_id,
        **({"allocation_status": "cancelled_before_start"} if never_allocated else {}),
        **({"estimated_start_time": estimate} if estimate else {}),
        "workdir": workdir,
        "status": status,
        "identity": identity,
        "scheduler_state": row.get("raw_state"),
        **({"cancellation": row["cancellation"]}
           if identity == "matched" and status == "cancelled" and row.get("cancellation") else {}),
        "dependency_status": current.get("dependency_status") if identity == "matched" else None,
        "dependency": _slurm_value(current.get("dependency")) if identity == "matched" else None,
        "scheduler_terminal_confirmed": status != "unknown"
        and row.get("terminal_confirmed") is True,
        "resources": {k: v for k, v in resources.items() if v is not None}
        if identity != "mismatch"
        else {},
        "elapsed": elapsed if identity != "mismatch" and status != "pending" else None,
        "reason": job.get("Reason") or current.get("reason") if status == "pending" else None,
        "progress": {},
        "progress_status": "unknown",
        "anomalies": anomalies,
        "warnings": warnings,
        "scientific_status": "not_evaluated",
    }


def _project_advice(summary: JsonDict) -> JsonDict:
    status = summary["status"]
    if status == "unknown" or summary["identity"] != "matched":
        action = "只读核对调度记录、作业号和工作目录。"
    elif status in {"pending", "waiting"}:
        action = "检查排队原因和依赖后等待调度。"
    elif summary.get("allocation_status") == "cancelled_before_start":
        action = "作业在分配节点前已取消。请核对取消原因和提交记录。目录内旧输出不属于本次执行。"
    elif status in {"failed", "cancelled"} or summary["anomalies"]:
        action = "结合退出码、日志和最后完整输出评估能否恢复。"
    elif status == "completed":
        action = "回收并核验输出后判断收敛与结构身份。"
    elif summary["progress"].get("walltime_risk") == "risk":
        action = "核对剩余墙时和检查点。评估能否完成当前步骤。"
    elif summary["progress"].get("scf_cap_reached"):
        action = "复查电子收敛标记。达到 NELM 不能单独判为未收敛。"
    elif summary["progress_status"] == "observed":
        action = "继续观察后续迭代。运行中指标仅供参考。"
    else:
        action = "调度器显示运行中。复查引擎日志和输出更新时间。"
    return {**summary, "next_step": action}


def job_progress_summary(
    snapshot: JsonDict, job_id: str, workdir: str, *, scheduler_workdir: str | None = None
) -> JsonDict:
    """One VASP allocation from an existing remote_vasp_monitor_snapshot, no extra I/O."""
    from chem_compute_vasp.diagnostic_trends import bounded_progress_trends
    from project_monitor_events import _vasp_progress_row
    from servers.remote_monitor_snapshot import ARRAY_DIRECTORIES

    binding = (ARRAY_DIRECTORIES.get() or {}).get(job_id)
    if binding and binding[1] == workdir:
        scheduler_workdir = binding[0]

    projected = lifecycle_vasp_scheduler_projection(
        {"call_status": "ok", "result": snapshot}, enabled=True, job_ids=[job_id]
    )
    observation = scheduler_observation(projected, [job_id])
    job = ((snapshot.get("jobs") or {}).get("lookup_by_job") or {}).get(job_id) or {}
    summary = _job_scheduler(
        observation, job, job_id, scheduler_workdir or workdir, snapshot.get("queue") or {}
    )
    if summary["identity"] == "matched" and snapshot.get("scheduler_timezone") in {"UTC", "site_local"}:
        summary["scheduler_timezone"] = snapshot["scheduler_timezone"]
    if scheduler_workdir:
        summary.update(scheduler_workdir=scheduler_workdir, workdir=workdir)
    if summary.get("allocation_status") == "cancelled_before_start":
        summary["progress_status"] = "not_started"
        return _project_advice(summary)
    if summary["identity"] != "matched" or summary["status"] in {"pending", "unknown"}:
        return _project_advice(summary)
    tasks = [r for r in snapshot.get("progress") or [] if r.get("workdir") == workdir]
    summary["progress_status"] = "unavailable"
    if len(tasks) != 1 or tasks[0].get("path_status") != "observed":
        if tasks:
            summary["warnings"].append(
                (tasks[0].get("error") or {}).get("failure_class") or "progress_path_unverified"
            )
        return _project_advice(summary)
    task = dict(tasks[0])
    cached_trends = task.get("trends")
    for name, exclusion in (task.get("excluded_outputs") or {}).items():
        summary["warnings"].append(f"{exclusion.get('failure_class', 'excluded')}:{name}")
    if task.get("resolved_workdir") != workdir:
        summary["anomalies"].append("progress_directory_mismatch")
        return _project_advice(summary)
    for name, fields in (
        (
            "OUTCAR",
            (
                "outcar_tail",
                "latest_outcar_iteration",
                "outcar_nelm",
                "latest_outcar_loop",
                "recent_outcar_forces",
            ),
        ),
        ("OSZICAR", ("oszicar_tail", "recent_oszicar_ionic")),
        ("vasp.err", ("vasp_err_tail",)),
    ):
        meta = (task.get("files") or {}).get(name) or {}
        if meta and (
            meta.get("path_status") != "observed"
            or meta.get("resolved_path") != posixpath.join(workdir, name)
        ):
            if name != "vasp.err" or meta.get("path_status") != "missing":
                summary["warnings"].append(f"unavailable:{name}")
            cached_trends = None
            for key in fields:
                task.pop(key, None)
    if summary["identity"] == "matched" and (band := (snapshot.get("neb_progress") or {}).get(workdir)):
        summary["neb_progress"] = band
        if band.get("started_count") and band.get("image_sequence_verified"):
            summary["progress_status"] = "observed"
    row = _vasp_progress_row(job_id, job, task, {})
    progress = dict(cached_trends) if cached_trends else bounded_progress_trends(task)
    # Age and the configured stale threshold belong to the inspection projection.
    for field in ("output_age_seconds", "output_freshness", "nsw", "ibrion", "ediffg"):
        progress.pop(field, None)
    if row.get("electronic_step") is not None:
        progress["electronic_steps"] = row["electronic_step"]
    if any(
        key in progress
        for key in ("ionic_steps", "electronic_steps", "max_force_ev_per_ang", "energy_ev")
    ):
        summary["progress_status"] = "observed"
    for key in (
        "scf_cap_reached",
        "last_output_mtime_epoch_seconds",
        "checkpoint_present",
        "remaining_walltime_seconds",
        "walltime_risk",
    ):
        if row.get(key) not in (None, "unknown"):
            progress[key] = row[key]
    summary["progress"] = progress
    for field, tag, dest in (
        ("warning_classes", "warning_class", "warnings"),
        ("fatal_markers", "marker", "anomalies"),
    ):
        for event in snapshot.get(field) or []:
            if event.get(tag) and any(
                ref == f"progress:{workdir}:{key}" and task.get(key)
                for ref in event.get("source_refs", [])
                for key in ("outcar_tail", "oszicar_tail", "vasp_err_tail", "latest_outcar_loop")
            ):
                summary[dest].append(event[tag])
    return _project_advice(summary)


def _gaussian_job_summary(
    scheduler: JsonDict, observation: JsonDict, progress: JsonDict, job_id: str, workdir: str
) -> JsonDict:
    jobs = (scheduler.get("result") or {}).get("jobs") or []
    matches = [r for r in jobs if allocation_job_id(r) == job_id]
    tasks = [
        r
        for r in (progress.get("result") or {}).get("jobs") or []
        if str(r.get("job_id")) == job_id
    ]
    task = tasks[0] if len(tasks) == 1 else {}
    summary = _job_scheduler(
        observation,
        matches[0] if len(matches) == 1 else {},
        job_id,
        workdir,
        {"jobs": [task.get("scheduler") or {}]},
    )
    if summary.get("allocation_status") == "cancelled_before_start":
        summary["progress_status"] = "not_started"
        return _project_advice(summary)
    if summary["identity"] != "matched" or summary["status"] in {"pending", "unknown"}:
        return _project_advice(summary)
    summary["progress_status"] = "unavailable"
    if not task or not lifecycle_status_call_has_evidence(progress):
        return _project_advice(summary)
    log_path = task.get("log_path")
    if not task.get("workdir") and not log_path:
        return _project_advice(summary)
    if task.get("workdir") != workdir or (log_path and posixpath.dirname(log_path) != workdir):
        summary["anomalies"].append("progress_directory_mismatch")
        return _project_advice(summary)
    stage = task.get("log_stage") or {}
    summary["anomalies"].extend(stage.get("error_markers") or [])
    info = {
        k: stage[k]
        for k in ("current_link", "scf_cycle", "opt_step", "in_frequency")
        if stage.get(k)
    }
    if info:
        summary["progress_status"] = "observed"
        summary["progress"] = {
            **info,
            "electronic_steps": stage.get("scf_cycle"),
            "ionic_steps": stage.get("opt_step"),
            "log_path": log_path,
        }
    return _project_advice(summary)


def lifecycle_status_call_has_evidence(call: JsonDict) -> bool:
    if call.get("status") == "SKIP":
        return False
    if call.get("call_status") != "ok":
        return False
    result = call.get("result")
    if not isinstance(result, dict):
        return False
    return result.get("status") in {"ok", "partial_ok"}


def lifecycle_status_call_failure_blockers(call: JsonDict, *, role: str) -> list[str]:
    if call.get("status") == "SKIP":
        return []
    result = call.get("result") if isinstance(call.get("result"), dict) else {}
    result_status = str(call.get("result_status") or result.get("status") or "").lower()
    failed = call.get("call_status") not in {None, "ok"} or result_status in {
        "block",
        "blocked",
        "error",
        "failed",
        "rejected",
    }
    if not failed:
        return []
    blockers = [f"{role}_tool_failed"]
    error = call.get("error") if isinstance(call.get("error"), dict) else {}
    error_code = str(error.get("code") or "")
    if error_code:
        blockers.append(f"{role}_tool_{error_code}")
    if error_code == "handler_exception":
        blockers.append("target_tool_exception")
    result_blockers = result.get("blockers")
    if isinstance(result_blockers, list):
        blockers.extend(str(blocker) for blocker in result_blockers)
    return list(dict.fromkeys(blockers))


def lifecycle_monitoring_evidence_summary(*, scheduler: JsonDict, progress: JsonDict) -> JsonDict:
    scheduler_has_evidence = lifecycle_status_call_has_evidence(scheduler)
    progress_has_evidence = lifecycle_status_call_has_evidence(progress)
    failure_blockers = [
        *lifecycle_status_call_failure_blockers(scheduler, role="scheduler"),
        *lifecycle_status_call_failure_blockers(progress, role="engine_progress"),
    ]
    blockers: list[str] = []
    if not scheduler_has_evidence:
        blockers.append("scheduler_evidence_missing")
    if not progress_has_evidence:
        blockers.append("engine_progress_evidence_missing")
    blockers = list(dict.fromkeys([*blockers, *failure_blockers]))
    if failure_blockers or (not scheduler_has_evidence and not progress_has_evidence):
        status = "BLOCK"
        monitoring_status = "BLOCK"
    elif blockers:
        status = "REVIEW"
        monitoring_status = "REVIEW"
    else:
        status = "ok"
        monitoring_status = "PASS"
    return {
        "status": status,
        "monitoring_evidence_status": monitoring_status,
        "status_evidence_complete": not blockers,
        "status_evidence_blockers": blockers,
        "scheduler_evidence_observed": scheduler_has_evidence,
        "engine_progress_evidence_observed": progress_has_evidence,
        "status_evidence_required": [
            "scheduler evidence",
            "engine progress or bounded log/file evidence",
        ],
    }


def lifecycle_status_call_requires_remote_authorization(
    *,
    tool: str,
    arguments: JsonDict,
) -> bool:
    if arguments.get("fixture_stdout") is not None:
        return False
    if str(arguments.get("backend") or "remote").lower() == "local":
        return False
    return tool in {
        "remote_job_detail",
        "remote_vasp_progress",
        "remote_vasp_monitor_snapshot",
        "remote_gaussian_status",
        "remote_gaussian_progress",
    }


def lifecycle_status_authorization_block(
    *,
    engine: str,
    arguments: JsonDict,
    scheduler_target_tool: JsonDict,
    progress_target_tool: JsonDict,
) -> JsonDict | None:
    ticket_path_value = optional_string(arguments.get("authorization_ticket_path"))
    if ticket_path_value:
        ticket_path = Path(ticket_path_value).expanduser()
        if not ticket_path.exists() or not ticket_path.is_file():
            return lifecycle_planned_response(
                engine=engine,
                action="status",
                target_tool=scheduler_target_tool,
                status="BLOCK",
                extra={
                    "progress_target_tool": progress_target_tool,
                    "blockers": ["authorization_ticket_path_missing"],
                    "authorization_ticket_path": str(ticket_path),
                    "authorization_required": True,
                    "status_execution_required": True,
                    "side_effects_executed": False,
                    "mutating_side_effects_executed": False,
                    "remote_status_read_executed": False,
                    "claim_release_performed": False,
                },
            )
        authorization = validate_remote_authorization(arguments, action=f"{engine}_status_read")
        if authorization.get("status") != "authorized":
            return lifecycle_planned_response(
                engine=engine,
                action="status",
                target_tool=scheduler_target_tool,
                status="BLOCK",
                extra={
                    "progress_target_tool": progress_target_tool,
                    "blockers": ["authorization_ticket_scope_invalid"],
                    "authorization": authorization,
                    "authorization_required": True,
                    "status_execution_required": True,
                    "side_effects_executed": False,
                    "mutating_side_effects_executed": False,
                    "remote_status_read_executed": False,
                    "claim_release_performed": False,
                },
            )
    # Scheduler/progress status is read-only.  Keep malformed explicit ticket
    # paths blocked, but do not make agents manufacture a ticket merely to
    # inspect a job or bounded engine progress.
    return None


def lifecycle_vasp_snapshot_projection_call(
    snapshot_call: JsonDict,
    *,
    tool: str,
    result: JsonDict | None,
) -> JsonDict:
    return {
        "server": "remote-cluster",
        "tool": tool,
        "requested_tool": tool,
        "canonical_tool": tool,
        "projection_source_tool": "remote_vasp_monitor_snapshot",
        "call_status": snapshot_call.get("call_status"),
        "result_status": result.get("status")
        if isinstance(result, dict)
        else snapshot_call.get("result_status"),
        "error": snapshot_call.get("error"),
        "result": result,
    }


def lifecycle_vasp_scheduler_projection(
    snapshot_call: JsonDict,
    *,
    enabled: bool,
    job_ids: list[str],
) -> JsonDict:
    if not enabled or not job_ids:
        return lifecycle_skip(
            "job_ids_missing_or_scheduler_disabled",
            server="remote-cluster",
            tool="remote_job_detail",
        )
    snapshot = snapshot_call.get("result")
    if snapshot_call.get("call_status") != "ok" or not isinstance(snapshot, dict):
        return lifecycle_vasp_snapshot_projection_call(
            snapshot_call,
            tool="remote_job_detail",
            result=None,
        )
    job_observations = snapshot.get("jobs") if isinstance(snapshot.get("jobs"), dict) else {}
    lookup = (
        job_observations.get("lookup_by_job")
        if isinstance(job_observations.get("lookup_by_job"), dict)
        else {}
    )
    errors = (
        job_observations.get("errors_by_job")
        if isinstance(job_observations.get("errors_by_job"), dict)
        else {}
    )
    jobs = [lookup[job_id] for job_id in job_ids if isinstance(lookup.get(job_id), dict)]
    found = [job_id for job_id in job_ids if isinstance(lookup.get(job_id), dict)]
    missing = [job_id for job_id in job_ids if job_id not in set(found)]
    snapshot_status = str(snapshot.get("status") or "").lower()
    status = (
        "failed"
        if snapshot_status in {"failed", "blocked"}
        else "partial_ok"
        if snapshot_status == "partial" or errors
        else "ok"
    )
    return lifecycle_vasp_snapshot_projection_call(
        snapshot_call,
        tool="remote_job_detail",
        result={
            "status": status,
            "snapshot_id": snapshot.get("snapshot_id"),
            "observed_at": snapshot.get("observed_at"),
            "target": snapshot.get("target"),
            "job_ids": job_ids,
            "found_job_ids": found,
            "missing_job_ids": missing,
            "lookup_by_job": lookup,
            "errors_by_job": errors,
            "accounting_by_job": job_observations.get("accounting_by_job") or {},
            "jobs": jobs,
            "queue": snapshot.get("queue") or {},
            "sources": snapshot.get("sources") or [],
            "execution": snapshot.get("transport_receipt"),
            "can_promote_to_success": False,
        },
    )


def lifecycle_vasp_progress_projection(
    snapshot_call: JsonDict,
    *,
    enabled: bool,
    workdirs: list[str],
) -> JsonDict:
    if not enabled or not workdirs:
        return lifecycle_skip(
            "workdirs_missing_or_progress_disabled",
            server="remote-cluster",
            tool="remote_vasp_progress",
        )
    snapshot = snapshot_call.get("result")
    if snapshot_call.get("call_status") != "ok" or not isinstance(snapshot, dict):
        return lifecycle_vasp_snapshot_projection_call(
            snapshot_call,
            tool="remote_vasp_progress",
            result=None,
        )
    tasks = snapshot.get("progress") if isinstance(snapshot.get("progress"), list) else []
    snapshot_status = str(snapshot.get("status") or "").lower()
    status = (
        "failed"
        if snapshot_status in {"failed", "blocked"}
        else "partial_ok"
        if snapshot_status == "partial"
        else "ok"
    )
    return lifecycle_vasp_snapshot_projection_call(
        snapshot_call,
        tool="remote_vasp_progress",
        result={
            "status": status,
            "snapshot_id": snapshot.get("snapshot_id"),
            "backend": "remote",
            "target": snapshot.get("target"),
            "tasks": tasks,
            **({"neb_progress": snapshot["neb_progress"]} if snapshot.get("neb_progress") else {}),
            "execution": snapshot.get("transport_receipt"),
            "can_promote_to_success": False,
        },
    )


def chem_compute_real_run_status(arguments: JsonDict) -> JsonDict:
    engine = normalize_engine_name(arguments.get("engine"))
    target = optional_string(arguments.get("target"))
    job_ids = [str(job_id) for job_id in arguments.get("job_ids") or []]
    workdirs = [str(path) for path in arguments.get("workdirs") or []]
    if not workdirs and optional_string(arguments.get("workdir")):
        workdirs = [str(arguments["workdir"])]
    include_scheduler = arguments.get("include_scheduler", True) is not False
    include_progress = arguments.get("include_progress", True) is not False
    if engine not in {"vasp", "gaussian"}:
        return lifecycle_planned_response(
            engine=engine,
            action="status",
            target_tool={},
            status="BLOCK",
            extra={"blockers": ["unsupported_engine"], "supported_engines": ["vasp", "gaussian"]},
        )

    execute = arguments.get("execute") is not False
    scheduler: JsonDict
    progress: JsonDict
    monitor_snapshot: JsonDict | None = None
    inspection = {}
    if engine == "vasp":
        scheduler_args = merge_lifecycle_arguments(
            {"target": target, "job_ids": job_ids},
            arguments.get("scheduler_arguments"),
            ["target", "job_ids"],
        )
        progress_args = merge_lifecycle_arguments(
            {"target": target, "workdirs": workdirs},
            arguments.get("progress_arguments"),
            ["target", "workdirs"],
        )
        snapshot_args = {
            "job_ids": job_ids if include_scheduler else [],
            "workdirs": workdirs if include_progress else [],
        }
        timeout = arguments.get("timeout_seconds")
        if type(timeout) is int:
            snapshot_args["timeout_seconds"] = min(timeout, 300)
        if optional_string(arguments.get("remote_root")):
            snapshot_args["remote_root"] = optional_string(arguments.get("remote_root"))
        if optional_string(arguments.get("queue_workdir_prefix")):
            snapshot_args["queue_workdir_prefix"] = optional_string(
                arguments.get("queue_workdir_prefix")
            )
        if target is not None:
            snapshot_args["target"] = target
        for key in ("target", "job_ids", "timeout_seconds"):
            if key in scheduler_args and key != "fixture_stdout":
                snapshot_args[key] = scheduler_args[key]
        for key in (
            "target",
            "workdirs",
            "lines",
            "timeout_seconds",
            "queue_workdir_prefix",
        ):
            if key in progress_args and key != "fixture_stdout":
                snapshot_args[key] = progress_args[key]
        if isinstance(arguments.get("snapshot_arguments"), dict):
            snapshot_args.update(arguments["snapshot_arguments"])
        if not include_scheduler:
            snapshot_args["job_ids"] = []
        if not include_progress:
            snapshot_args["workdirs"] = []
        paired = bool(
            job_ids and len(job_ids) == len(workdirs)
            and snapshot_args.get("job_ids") == job_ids and snapshot_args.get("workdirs") == workdirs
            and all(re.fullmatch(r"[0-9]+(?:_[0-9]+)?", j) for j in job_ids)
            and not any(snapshot_args.get(k) for k in ("include_parser_files", "include_structure_files", "include_convergence_evidence"))
        )
        if paired:
            snapshot_args["status_only"] = True
        if arguments.get("status_only") is True and snapshot_args.get("job_ids"):
            snapshot_args["status_only"] = True
        snapshot_target_tool = lifecycle_target_tool(
            "remote-cluster",
            "remote_vasp_monitor_snapshot",
            snapshot_args,
        )
        scheduler_target_tool = lifecycle_target_tool(
            "remote-cluster", "remote_job_detail", scheduler_args
        )
        progress_target_tool = lifecycle_target_tool(
            "remote-cluster", "remote_vasp_progress", progress_args
        )
        if not execute:
            return lifecycle_planned_response(
                engine=engine,
                action="status",
                target_tool=snapshot_target_tool,
                extra={
                    "scheduler_target_tool": scheduler_target_tool,
                    "progress_target_tool": progress_target_tool,
                    "status_execution_required": True,
                },
            )
        if (
            scheduler_args.get("fixture_stdout") is not None
            or progress_args.get("fixture_stdout") is not None
        ) and snapshot_args.get("fixture_stdout") is None:
            return lifecycle_planned_response(
                engine=engine,
                action="status",
                target_tool=snapshot_target_tool,
                status="BLOCK",
                extra={
                    "scheduler_target_tool": scheduler_target_tool,
                    "progress_target_tool": progress_target_tool,
                    "blockers": ["legacy_vasp_fixture_requires_framed_snapshot_fixture"],
                    "remote_status_read_executed": False,
                },
            )
        snapshot_requested = bool(
            (include_scheduler and snapshot_args.get("job_ids"))
            or (include_progress and snapshot_args.get("workdirs"))
            or snapshot_args.get("fixture_stdout") is not None
        )
        status_remote_read_required = snapshot_requested and (
            lifecycle_status_call_requires_remote_authorization(
                tool="remote_vasp_monitor_snapshot",
                arguments=snapshot_args,
            )
        )
        if status_remote_read_required:
            authorization_block = lifecycle_status_authorization_block(
                engine=engine,
                arguments=arguments,
                scheduler_target_tool=snapshot_target_tool,
                progress_target_tool=progress_target_tool,
            )
            if authorization_block is not None:
                return authorization_block
        deadline = time.monotonic() + (snapshot_args.get("timeout_seconds") or 60)
        monitor_snapshot = (
            lifecycle_delegate_tool(
                server="remote-cluster",
                tool="remote_vasp_monitor_snapshot",
                arguments=snapshot_args,
            )
            if snapshot_requested
            else lifecycle_skip(
                "job_ids_and_workdirs_missing_or_monitoring_disabled",
                server="remote-cluster",
                tool="remote_vasp_monitor_snapshot",
            )
        )
        if paired:
            from vasp_run_inspection import inspect_snapshot

            inspection = inspect_snapshot(monitor_snapshot, job_ids, workdirs, arguments,
                                          snapshot_args, deadline, lifecycle_delegate_tool)
        scheduler = lifecycle_vasp_scheduler_projection(
            monitor_snapshot,
            enabled=include_scheduler,
            job_ids=job_ids,
        )
        progress = lifecycle_vasp_progress_projection(
            monitor_snapshot,
            enabled=include_progress,
            workdirs=workdirs,
        )
    else:
        scheduler_args = merge_lifecycle_arguments(
            {"target": target, "job_ids": job_ids, "include_sacct": True},
            arguments.get("scheduler_arguments"),
            ["target", "job_ids", "include_sacct"],
        )
        progress_args = merge_lifecycle_arguments(
            {"target": target, "job_ids": job_ids},
            arguments.get("progress_arguments"),
            ["target", "job_ids"],
        )
        scheduler_target_tool = lifecycle_target_tool(
            "remote-cluster", "remote_gaussian_status", scheduler_args
        )
        progress_target_tool = lifecycle_target_tool(
            "gaussian", "remote_gaussian_progress", progress_args
        )
        if not execute:
            return lifecycle_planned_response(
                engine=engine,
                action="status",
                target_tool=scheduler_target_tool,
                extra={
                    "progress_target_tool": progress_target_tool,
                    "status_execution_required": True,
                },
            )
        status_remote_read_required = (
            include_scheduler
            and bool(job_ids or scheduler_args.get("fixture_stdout"))
            and lifecycle_status_call_requires_remote_authorization(
                tool="remote_gaussian_status", arguments=scheduler_args
            )
        ) or (
            include_progress
            and bool(progress_args.get("job_ids"))
            and lifecycle_status_call_requires_remote_authorization(
                tool="remote_gaussian_progress", arguments=progress_args
            )
        )
        if status_remote_read_required:
            authorization_block = lifecycle_status_authorization_block(
                engine=engine,
                arguments=arguments,
                scheduler_target_tool=scheduler_target_tool,
                progress_target_tool=progress_target_tool,
            )
            if authorization_block is not None:
                return authorization_block
        scheduler = (
            lifecycle_delegate_tool(
                server="remote-cluster",
                tool="remote_gaussian_status",
                arguments=scheduler_args,
            )
            if include_scheduler and (job_ids or scheduler_args.get("fixture_stdout"))
            else lifecycle_skip("job_ids_missing_or_scheduler_disabled", server="remote-cluster")
        )
        if arguments.get("status_only") and include_scheduler and len(job_ids) == 1:
            observed = scheduler_observation(scheduler, job_ids)["jobs"][0]
            # remote_gaussian_progress discovers logs via squeue only. A finished
            # allocation has no active entry, even with a verified accounting path.
            if (
                (observed.get("terminal_confirmed") and not arguments.get("progress_arguments"))
                or observed.get("status") in {"pending", "unknown"}
                or observed.get("workdir") != arguments.get("remote_workdir")
            ):
                progress_args["job_ids"] = []
        progress = (
            lifecycle_delegate_tool(
                server="gaussian",
                tool="remote_gaussian_progress",
                arguments=progress_args,
            )
            if include_progress and progress_args.get("job_ids")
            else lifecycle_skip(
                "job_ids_missing_or_progress_disabled",
                server="gaussian",
                tool="remote_gaussian_progress",
            )
        )
    monitoring = lifecycle_monitoring_evidence_summary(
        scheduler=scheduler,
        progress=progress,
    )
    observation = scheduler_observation(scheduler, job_ids)
    progress_summary = None
    if len(job_ids) == 1 and include_scheduler and arguments.get("status_only"):
        directory = optional_string(arguments.get("remote_workdir")) or ""
        progress_summary = (
            job_progress_summary((monitor_snapshot or {}).get("result") or {}, job_ids[0], directory)
            if engine == "vasp"
            else _gaussian_job_summary(scheduler, observation, progress, job_ids[0], directory)
        )
        if not include_progress:
            progress_summary.update(progress_status="not_requested", progress={})
        if progress_summary["status"] == "unknown" and observation["status"] != "unknown":
            observation.update(status="unknown", terminal_confirmed=False)
            observation["jobs"][0].update(
                status="unknown",
                terminal_confirmed=False,
                reason=(progress_summary["anomalies"] or ["queue_incomplete"])[0],
            )
        if include_progress and progress_summary["progress_status"] != "observed":
            monitoring.update(
                status_evidence_complete=False, engine_progress_evidence_observed=False
            )
            if monitoring["monitoring_evidence_status"] == "PASS":
                monitoring.update(status="REVIEW", monitoring_evidence_status="REVIEW")
            if progress_summary["status"] == "pending" or (
                engine == "gaussian"
                and progress_summary["scheduler_terminal_confirmed"]
                and progress.get("status") == "SKIP"
            ):
                monitoring["status_evidence_blockers"] = [
                    blocker for blocker in monitoring["status_evidence_blockers"]
                    if blocker != "engine_progress_evidence_missing"
                ]
    diagnosis = None
    if arguments.get("include_failure_diagnosis", engine == "vasp" or not inspection):
        diagnosis = quantum_failure_diagnosis(
            engine=engine,
            observation=observation,
            arguments=arguments,
            remote_root=optional_string(arguments.get("remote_root"))
            or remote_project_root_for_target(
                arguments.get("target"),
                fallback_root=REMOTE_PROJECT_ROOT,
            )[0],
            run_remote=run_remote_process,
        )
    return {
        "status": monitoring["status"],
        "schema_version": "chem_compute_real_run_status.v1",
        **inspection,
        **({"neb_progress": bands} if engine == "vasp" and (
            bands := ((monitor_snapshot or {}).get("result") or {}).get("neb_progress")
        ) else {}),
        "engine": engine,
        "action": "status",
        "scheduler": scheduler,
        **({"job_summary": progress_summary} if progress_summary else {}),
        "scheduler_observation": observation,
        "job_ids": job_ids,
        **({"job_id": job_ids[0]} if len(job_ids) == 1 else {}),
        "scheduler_terminal_confirmed": observation["terminal_confirmed"],
        **({"failure_diagnosis": diagnosis} if diagnosis is not None else {}),
        "progress": progress,
        **({"monitor_snapshot": monitor_snapshot} if monitor_snapshot is not None else {}),
        "monitoring_evidence_status": monitoring["monitoring_evidence_status"],
        "status_evidence_complete": monitoring["status_evidence_complete"],
        "status_evidence_blockers": monitoring["status_evidence_blockers"],
        "scheduler_evidence_observed": monitoring["scheduler_evidence_observed"],
        "engine_progress_evidence_observed": monitoring["engine_progress_evidence_observed"],
        "status_evidence_required": monitoring["status_evidence_required"],
        "side_effects_executed": False,
        "mutating_side_effects_executed": False,
        **lifecycle_boundary_fields(),
    }


def chem_compute_real_run_preview(arguments: JsonDict) -> JsonDict:
    engine = normalize_engine_name(arguments.get("engine"))
    backend = str(arguments.get("backend") or "remote").strip().lower()
    if backend not in {"local", "remote"}:
        return lifecycle_planned_response(
            engine=engine, action="preview", target_tool={}, status="BLOCK",
            extra={"blockers": ["unsupported_preview_backend"]},
        )
    path = optional_string(arguments.get("path")) or optional_string(arguments.get("log_path"))
    if not path:
        return lifecycle_planned_response(
            engine=engine,
            action="preview",
            target_tool={},
            status="BLOCK",
            extra={"blockers": ["preview_path_required"]},
        )
    if engine == "gaussian":
        server = "remote-cluster"
        tool = "remote_gaussian_tail_log"
        target_args = {
            "target": arguments.get("target"),
            "backend": backend,
            "log_path": path,
            "lines": arguments.get("lines") or 200,
        }
    elif engine == "vasp" and backend == "local":
        server = "remote-cluster"
        tool = "remote_tail_scheduler_logs"
        target_args = {
            "backend": backend,
            "log_path": path,
            "lines": arguments.get("lines") or 200,
        }
    elif engine == "vasp":
        server = "remote-cluster"
        tool = "remote_tail_file"
        target_args = {
            "target": arguments.get("target"),
            "path": path,
            "lines": arguments.get("lines") or 200,
        }
    else:
        return lifecycle_planned_response(
            engine=engine,
            action="preview",
            target_tool={},
            status="BLOCK",
            extra={"blockers": ["unsupported_engine"], "supported_engines": ["vasp", "gaussian"]},
        )
    target_args = {key: value for key, value in target_args.items() if value is not None}
    target_tool = lifecycle_target_tool(server, tool, target_args)
    if not bool(arguments.get("execute")):
        return lifecycle_planned_response(
            engine=engine,
            action="preview",
            target_tool=target_tool,
            extra={"preview_execution_required": True},
        )
    ticket_path_value = optional_string(arguments.get("authorization_ticket_path"))
    # Log tailing is read-only.  It may proceed without a user-authored
    # ticket; remote path and transport checks remain enforced by the target
    # tool.  Explicit ticket paths are still validated below.
    if backend != "local" and ticket_path_value:
        ticket_path = Path(ticket_path_value).expanduser()
        if not ticket_path.exists() or not ticket_path.is_file():
            return lifecycle_planned_response(
                engine=engine,
                action="preview",
                target_tool=target_tool,
                status="BLOCK",
                extra={
                    "blockers": ["authorization_ticket_path_missing"],
                    "authorization_ticket_path": str(ticket_path),
                    "authorization_required": True,
                    "side_effects_executed": False,
                    "mutating_side_effects_executed": False,
                    "read_only_preview_executed": False,
                    "remote_read_executed": False,
                    "claim_release_performed": False,
                },
            )
    delegated = lifecycle_delegate_tool(server=server, tool=tool, arguments=target_args)
    result = delegated.get("result") if isinstance(delegated.get("result"), dict) else {}
    preview_succeeded = delegated.get("call_status") == "ok" and str(
        result.get("status") or ""
    ).lower() in {"ok", "completed", "partial_ok"}
    return lifecycle_result_response(
        engine=engine,
        action="preview",
        target_tool=target_tool,
        delegated=delegated,
        extra={
            "read_only_preview_executed": preview_succeeded,
            "remote_read_executed": backend != "local" and preview_succeeded,
        },
    )
