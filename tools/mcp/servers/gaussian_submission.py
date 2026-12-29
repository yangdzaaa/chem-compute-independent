"""Project Gaussian submission using bounded input audits and project authorization."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
import uuid
from functools import partial
from pathlib import Path, PurePosixPath

from chem_compute_core.project_engine import clock_duration_seconds
from chem_compute_core.slurm_queue import (
    SLURM_CLUSTER_SUFFIX,
    SLURM_JOB_NUMBER,
    SLURM_TERMINAL_STATES,
    workdir_conflict_reason,
)
from chem_compute_gaussian.input_validation import _input_checks as _input_checks
from chem_compute_gaussian.input_validation import _memory_mb as _memory_mb
from chem_compute_gaussian.input_validation import slurm_memory
from chem_compute_ops.job_execution import (
    active_queue_guard,
    resolve_partition_walltime,
    submission_receipt_owned_by_caller,
    submit_job_script,
)
from chem_compute_ops.project_authorization_scope import is_unlimited_slurm_time
from chem_compute_ops.remote_observation import (
    complete_remote_receipt,
    dispatch_may_have_started,
    record_scheduler_event,
    run_observation,
    scheduler_receipt_conflict,
    scheduler_transport_matches,
    submission_guard_rejection,
    unconfirmed_job_ids,
)
from chem_mcp_shared import JsonDict, fetch_remote_file_snapshot, run_remote_process

from servers import gaussian, remote_cluster
from servers.authorization import (
    record_project_execution,
    validate_authorization_ticket_scope,
    validate_project_lease_scope,
)
from servers.slurm_node_memory import node_memory_request


def gaussian_request_blockers(arguments: JsonDict) -> list[str]:
    """Check the existing project request contract before input creation or upload."""
    blockers: list[str] = []
    dry_run = arguments.get("dry_run", True)
    target = str(arguments.get("target") or "")
    workdir = str(arguments.get("workdir") or "")
    root = str(arguments.get("remote_root") or os.environ.get("CHEM_REMOTE_PROJECT_ROOT") or "")
    name = str(arguments.get("input_file") or "")
    resources = dict(arguments.get("resources") or {})
    module = str(arguments.get("module") or os.environ.get("CHEM_COMPUTE_GAUSSIAN_MODULE") or "")
    executable = str(
        arguments.get("executable") or os.environ.get("CHEM_COMPUTE_GAUSSIAN_EXECUTABLE") or "g16"
    )
    if not isinstance(dry_run, bool):
        blockers.append("dry_run_must_be_boolean")
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.@-]*", target):
        blockers.append("explicit_remote_target_required")
    if (
        any(
            not path.startswith("/")
            or ".." in PurePosixPath(path).parts
            or any(c in path for c in "\r\n\x00")
            for path in (root, workdir)
        )
        or root == "/"
        or not workdir.startswith(root.rstrip("/") + "/")
    ):
        blockers.append("remote_workdir_outside_project_root")
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.(?:gjf|com)", name, re.I):
        blockers.append("explicit_input_basename_required")
    if resources.get("nodes") != 1 or isinstance(resources.get("nodes"), bool):
        blockers.append("gaussian_requires_one_explicit_node")
    if "exclusive" in resources and type(resources["exclusive"]) is not bool:
        blockers.append("exclusive_must_be_boolean")
    if (
        not isinstance(resources.get("ntasks"), int)
        or isinstance(resources.get("ntasks"), bool)
        or resources["ntasks"] < 1
    ):
        blockers.append("explicit_ntasks_required")
    walltime = str(resources.get("walltime") or "").strip()
    if walltime and not is_unlimited_slurm_time(walltime) and clock_duration_seconds(walltime) is None:
        blockers.append("explicit_walltime_required")
    if not _memory_mb(str(resources.get("mem") or "")):
        blockers.append("explicit_memory_required")
    elif "memory" in resources or "mem_per_cpu" in resources:
        try:
            node_memory_request(resources)
        except ValueError as exc:
            blockers.append(str(exc))
    # This entry renders one shared-memory task, with ntasks as the CPU
    # budget. It does not render host directives or a second CPU budget.
    if arguments.get("authorized_nodes") or any(
        resources.get(field) for field in ("node", "nodelist", "req_node_list", "exclude_nodes")
    ):
        blockers.append("gaussian_project_node_directives_unsupported")
    if any(
        field in resources and (type(resources[field]) is not int or resources[field] != resources.get("ntasks"))
        for field in ("cpus", "cpus_per_task", "slurm_allocated_cpus", "gaussian_nprocshared", "nprocshared")
    ):
        blockers.append("gaussian_project_cpu_mismatch")
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", str(resources.get("partition") or "")):
        blockers.append("explicit_partition_required")
    if (module and not re.fullmatch(r"[A-Za-z0-9_./+-]+", module)) or not re.fullmatch(
        r"[A-Za-z0-9_./+-]+", executable
    ):
        blockers.append("invalid_module_or_executable")
    if not dry_run and any(key.startswith("fixture_") for key in arguments):
        blockers.append("fixture_execution_forbidden")
    return blockers


def _parsable_job_id(text: str) -> str | None:
    match = re.fullmatch(f"({SLURM_JOB_NUMBER}){SLURM_CLUSTER_SUFFIX}", text.strip())
    return match[1] if match else None


def _reconcile_submission(submission: JsonDict, target: str) -> JsonDict:
    """Validate the parsable sbatch reply before binding an execution record."""
    if not isinstance(submission, dict):
        submission = {"failure_class": "submission_receipt_missing"}
    execution = submission.get("execution")
    job_id = str(submission.get("job_id") or "")
    if submission.get("status") == "blocked" and not dispatch_may_have_started(submission) and (
        "execution" not in submission or (
            isinstance(execution, dict)
            and (reason := submission_guard_rejection(execution, target))
            and submission.get("blockers") == [reason]
        )
    ):
        return submission
    raw = execution if isinstance(execution, dict) else {}
    stdout = str(raw.get("stdout") or "")
    observed = _parsable_job_id(stdout)
    # Legacy projected results can omit execution. When supplied it must be
    # a complete, matching process receipt, not merely a plausible stdout.
    if (
        submission.get("status") == "submitted" and submission.get("submission_performed") is True
        and re.fullmatch(SLURM_JOB_NUMBER, job_id) and not scheduler_receipt_conflict(submission, job_id, target)
        and ("execution" not in submission or (
            observed == job_id and complete_remote_receipt(execution)
            and not scheduler_receipt_conflict(execution, job_id, target)
        ))
    ):
        return {**submission, "resubmission_permitted": False, "retry_permitted": False}
    hints = unconfirmed_job_ids(raw, *(_parsable_job_id(line) for line in stdout.splitlines()))
    metadata = {
        k: v for k, v in submission.items()
        if k not in ("scheduler_job_id", "scheduler_accepted", "scheduler_request_sent", "target",
                     "scheduler_submission_confirmed")
    }
    return {
        **metadata, "status": "uncertain", "submission_uncertain": True, "submission_performed": False,
        "scheduler_submit_outcome_known": False, "submission_attempted": True,
        "job_id": None, "job_ids": [], "unconfirmed_job_ids": unconfirmed_job_ids(submission, *hints),
        "next_action": "reconcile", "retry_permitted": False, "resubmission_permitted": False,
        "can_submit": False, "blockers": submission.get("blockers") or ["scheduler_receipt_unconfirmed"],
    }


def submit_gaussian_job(arguments: JsonDict) -> JsonDict:
    """Preview or submit a single, fresh Gaussian input without research paperwork."""
    dry_run = arguments.get("dry_run", True)
    result: JsonDict = {
        "status": "BLOCK",
        "blockers": [],
        "can_submit": False,
        "submission_attempted": False,
        "submission_performed": False,
        "publication_ready": False,
        "can_release_claim": False,
        "evidence_ceiling": "engineering_execution_only",
        "side_effect_level": "P0_readonly",
    }
    blockers = result["blockers"]
    target = str(arguments.get("target") or "")
    workdir = str(arguments.get("workdir") or "")
    root = str(arguments.get("remote_root") or os.environ.get("CHEM_REMOTE_PROJECT_ROOT") or "")
    name = str(arguments.get("input_file") or "")
    resources = dict(arguments.get("resources") or {})
    module = str(arguments.get("module") or os.environ.get("CHEM_COMPUTE_GAUSSIAN_MODULE") or "")
    executable = str(
        arguments.get("executable") or os.environ.get("CHEM_COMPUTE_GAUSSIAN_EXECUTABLE") or "g16"
    )
    blockers.extend(gaussian_request_blockers(arguments))
    if blockers:
        return result
    walltime = str(resources.get("walltime") or "").strip()
    if not walltime:
        resolved, details, error = resolve_partition_walltime(
            arguments, target, str(resources["partition"]), executor=run_remote_process,
        )
        result["partition_limits"] = details
        if resolved is None:
            blockers.append(error or "partition_limits_unavailable")
            return result
        walltime = resolved
    resources["walltime"] = "UNLIMITED" if is_unlimited_slurm_time(walltime) else walltime
    log_name = Path(name).stem + ".log"
    if not dry_run:
        if arguments.get("project_lease_path"):
            authorization = validate_project_lease_scope(
                arguments,
                target=target,
                engine="gaussian",
                operation="submit",
                remote_paths=[workdir],
                resources=resources,
            )
        else:
            authorization = validate_authorization_ticket_scope(
                ticket_path=str(arguments.get("authorization_ticket_path") or ""),
                command_candidates=["submit_canonical_slurm"],
                target=target,
                remote_paths=[workdir],
                resources=resources,
                expected_artifacts=[log_name],
            )
        result["authorization"] = authorization
        if authorization.get("status") != "authorized":
            blockers.extend(authorization.get("blockers") or ["authorization_ticket_required"])
            return result
    with tempfile.TemporaryDirectory(prefix="chem_gaussian_submission_") as temp:
        fetched = fetch_remote_file_snapshot(
            source_workdir=workdir,
            filenames=[name],
            target=target,
            destination=Path(temp),
            max_file_bytes=2_000_000,
            remote_root=root or None,
        )
        result["input_readback"] = fetched
        path = Path(temp) / name
        if (not isinstance(fetched, dict) or not complete_remote_receipt(fetched, require_exit_code=False)
                or not scheduler_transport_matches(fetched, target) or not path.is_file()):
            blockers.append("gaussian_input_readback_failed")
            return result
        raw = path.read_bytes()
        expected_identity = arguments.get("expected_input_identity")
        if expected_identity is not None and (
            not isinstance(expected_identity, dict)
            or set(expected_identity) != {name}
            or not isinstance(expected_identity.get(name), dict)
            or expected_identity[name].get("sha256") != hashlib.sha256(raw).hexdigest()
        ):
            blockers.append("gaussian_prepared_input_identity_mismatch")
            return result
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            blockers.append("gaussian_input_not_utf8")
            return result
        audit, input_blockers, checkpoints = _input_checks(text, resources)
        if input_blockers:
            audit.update(status="BLOCK", blockers=list(dict.fromkeys(input_blockers)))
        result["input_audit"] = audit
        blockers.extend(input_blockers)
    queue = remote_cluster.remote_slurm_queue({"target": target})
    result["queue"] = queue
    if (
        not isinstance(queue, dict) or not isinstance(queue.get("execution"), dict)
        or not scheduler_transport_matches(queue, target)
        or not complete_remote_receipt(queue["execution"], require_exit_code=False)
        or not scheduler_transport_matches(queue["execution"], target)
        or queue.get("status", "ok") not in {"ok", "no_jobs"}
        or queue.get("completeness", "complete") != "complete"
        or not isinstance(queue.get("jobs"), list)
        or any(not isinstance(row, dict) for row in queue["jobs"])
    ):
        blockers.append("scheduler_observation_failed")
    else:
        reasons = {
            workdir_conflict_reason(workdir, str(job.get("workdir") or ""))
            for job in queue["jobs"]
            if str(job.get("state") or "").upper() not in SLURM_TERMINAL_STATES
            and (not job.get("target") or not target or job["target"] == target)
        }
        if "same_workdir" in reasons:
            blockers.append("existing_active_job_same_workdir")
        if "workdir_ambiguous" in reasons:
            blockers.append("scheduler_workdir_ambiguous")
    if blockers:
        return result
    script = gaussian.render_gaussian_batch_sbatch(
        task_name=Path(name).stem,
        input_file=name,
        partition=str(resources["partition"]),
        node=None,
        cpus=resources["ntasks"],
        mem=slurm_memory(str(resources["mem"])),
        scratch_root=workdir + "/.scratch",
        exclusive=resources.get("exclusive") is True,
        walltime="0" if resources["walltime"] == "UNLIMITED" else resources["walltime"],
    )
    script = script.replace(
        "set -euo pipefail",
        "set -euo pipefail\nset -o noclobber" + (f"\nmodule load {module}" if module else ""),
    )
    script = script.replace("\ng16 <", f"\n{executable} <")
    script = script.replace(
        'mkdir -p "$GAUSS_SCRDIR"',
        'test ! -L .scratch\nmkdir -p -- "$GAUSS_SCRDIR"\n'
        'scratch=$(readlink -f -- "$GAUSS_SCRDIR")\n'
        'case "$scratch" in "$path"/.scratch/*) ;; *) echo SCRATCH_OUTSIDE_TASK >&2; exit 68;; esac',
    )
    result.update(
        {
            "status": "planned",
            "can_submit": True,
            "input_identity": {
                name: {"sha256": hashlib.sha256(raw).hexdigest(), "byte_size": len(raw)}
            },
            "slurm_script": script,
            "workdir": workdir,
            "target": target,
            "resources": resources,
        }
    )
    if not dry_run:
        execution_record_args = None
        if arguments.get("project_lease_path"):
            authorization = validate_project_lease_scope(
                arguments,
                target=target,
                engine="gaussian",
                operation="submit",
                remote_paths=[workdir],
                resources=resources,
            )
            result["authorization"] = authorization
            if authorization.get("status") != "authorized":
                blockers.extend(authorization.get("blockers") or ["project_lease_required"])
                result.update({"status": "BLOCK", "can_submit": False})
                return result
            execution_record_args = None if submission_receipt_owned_by_caller(arguments) else {
                "project_lease_path": authorization.get("lease_path"),
                "lease_id": authorization.get("lease_id"),
                "project_root": arguments.get("project_root"),
                "target": target,
                "engine": "gaussian",
                "operation": "submit",
                "action": "submit_canonical_gaussian_task",
                "task_path": workdir,
                "remote_paths": [workdir],
                "resources": resources,
                "run_id": str(arguments.get("run_id") or f"gaussian.submit.{uuid.uuid4().hex}"),
            }
            started = {"status": "ok"} if execution_record_args is None else record_scheduler_event(
                record_project_execution,
                {**execution_record_args, "event": "started", "status": "started"})
            if started.get("status") != "ok":
                result["authorization"] = started
                blockers.extend(started.get("blockers") or ["project_lease_required"])
                result.update(status="BLOCK", can_submit=False, scheduler_request_sent=False)
                return result
        try:
            submission = submit_job_script(
                target=target,
                workdir=workdir,
                remote_root=root,
                script=script,
                input_hashes={name: hashlib.sha256(raw).hexdigest()},
                protected_outputs=[log_name, *checkpoints, "stdout", "stderr"],
                protected_symlink_paths=(".scratch",),
                pre_submit_guard=active_queue_guard(workdir),
                maximum_project_nodes=(authorization.get("resource_limits") or {}).get("max_concurrent_nodes"),
                requested_nodes=int(resources.get("nodes", 1)),
                timeout_seconds=int(arguments.get("timeout_seconds") or 120),
                executor=partial(run_observation, run_remote_process, job_id_parser=_parsable_job_id),
            )
        except (OSError, RuntimeError, UnicodeError) as error:
            submission = {"status": "uncertain", "submission_uncertain": True,
                          "failure_class": type(error).__name__}
        submission = _reconcile_submission(submission, target)
        result.update(submission)
        if execution_record_args is not None:
            event = "completed" if submission.get("submission_performed") else "failed"
            result["execution_record"] = record_scheduler_event(
                record_project_execution,
                {
                    **execution_record_args,
                    "event": event,
                    "status": submission.get("status") or "failed",
                    "job_id": submission.get("job_id"),
                    "job_ids": submission.get("job_ids") or (
                        [str(submission["job_id"])] if submission.get("job_id") else []
                    ),
                    "result_summary": ("reconcile:" + ",".join(submission["unconfirmed_job_ids"])
                                       if submission.get("submission_uncertain") else submission.get("status")),
                }
            )
            if result["execution_record"].get("status") != "ok":
                result.update(persistence_status="failed", retry_permitted=False,
                              resubmission_permitted=False, next_action="reconcile", can_submit=False)
                result["blockers"] = [*result.get("blockers", []), "gaussian_execution_record_failed"]
                if submission.get("submission_performed"):
                    result.update(status="REVIEW", scheduler_accepted=True)
    return result
