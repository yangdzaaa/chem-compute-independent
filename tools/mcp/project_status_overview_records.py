"""Read compact project-task evidence without observing or updating the original task."""

import hashlib
import re

from chem_compute_core.runtime_support import normalize_remote_target, remote_read_path_blocker
from chem_compute_core.slurm_queue import normalize_scheduler_workdir
from chem_compute_ops.project_task_actions import scheduler_uses_utc, valid_submit_time
from chem_compute_ops.task_record_storage import task_record_ref
from chem_compute_ops.workbench_result_notes import safe_failure_diagnosis

_PROGRESS_FIELDS = {
    "gaussian": ("current_link", "scf_cycle", "opt_step", "in_frequency", "error_markers"),
    "orca": (
        "segment",
        "termination",
        "optimization_converged",
        "latest_complete_step",
        "energy_trend_hartree",
        "frequency_count",
        "scan_point",
        "irc_point",
    ),
    "md": ("step", "time_ps", "checkpoint_present", "checkpoint_mtime_epoch_seconds", "segment"),
    "gromacs": (
        "step",
        "time_ps",
        "checkpoint_present",
        "checkpoint_mtime_epoch_seconds",
        "segment",
    ),
    "vasp": ("segment", "ionic_steps", "electronic_steps", "checkpoint_present", "error_markers"),
}


def record_context(record, job, engine):
    if not record:
        return {}
    result = {}
    identity = record.get("scheduler_identity") or {}
    # Site-local adoption timestamps have no reliable offset for comparison.
    if (str(identity.get("job_id")) == job and scheduler_uses_utc(record)
            and valid_submit_time(identity.get("submit_time"))):
        result["expected_submit_time_utc"] = identity["submit_time"]
    context = record.get("context") or {}
    index = context.get("array_task_index")
    control = context.get("scheduler_workdir")
    root = context.get("remote_root")
    if (
        engine == "vasp" and type(index) is int and index >= 0
        and re.fullmatch(rf"[0-9]+_{index}", job)
        and isinstance(control, str) and control.startswith("/")
        and root and not remote_read_path_blocker(control, remote_root=root)
    ):
        result["scheduler_workdir"] = control
    if engine in {"gaussian", "orca", "md", "gromacs"}:
        selector = (
            ("input_file", "gaussian_log_name")
            if engine == "gaussian"
            else ("input_file", "deffnm", "tpr_path")
        )
        if values := {key: context[key] for key in selector if isinstance(context.get(key), str)}:
            result["output_selector"] = values
        plan = record.get("preparation_plan") or {}
        if engine == "md" and plan.get("engine_adapter_version") == "chem.compute.md.lammps.linear.v1":
            result.setdefault("output_selector", {})["md_backend"] = "lammps"
    if record.get("project_root_sha256"):
        result["task_record_ref"] = task_record_ref(record, current=True)
    attempt = record.get("last_observation_attempt") or {}
    if attempt:
        result["last_status_attempt"] = {
            key: attempt[key] for key in ("status", "observed_at", "blockers") if key in attempt
        }
    observation = record.get("last_observation") or {}
    if list(map(str, observation.get("job_ids") or [])) != [job]:
        return result
    result["observed_at"] = observation.get("observed_at")
    result["source"] = "recorded_task_status"
    result["freshness"] = "historical"
    diagnosis = observation.get("failure_diagnosis") or record.get("failure_diagnosis")
    if isinstance(diagnosis, dict) and str(diagnosis.get("job_id", job)) != job:
        diagnosis = None
    if engine == "vasp" and isinstance(diagnosis, dict) and diagnosis.get("signal_counts"):
        workdir = context.get("remote_workdir")
        digest = diagnosis.get("signal_workdir_sha256")
        target_digest = diagnosis.get("signal_target_sha256")
        target = context.get("target")
        source = diagnosis.get("signal_source")
        if (str(diagnosis.get("job_id")) != job or (source and source != f"slurm-{job}.out")
                or observation.get("scheduler_identity_verified") is False
                or observation.get("scheduler_terminal_confirmed") is False
                or (target_digest and target and
                    hashlib.sha256(normalize_remote_target(target).encode()).hexdigest() != target_digest)
                or (workdir and digest and (not isinstance(workdir, str)
                    or hashlib.sha256(normalize_scheduler_workdir(workdir).encode()).hexdigest() != digest))):
            diagnosis = None
        else:
            diagnosis = safe_failure_diagnosis(diagnosis, job_ids=[job])
    if isinstance(diagnosis, dict):
        result["failure"] = {
            key: diagnosis[key]
            for key in ("failure_class", "reason", "phase", "source_ref", "status", "signal_counts",
                        "signal_context", "first_observed_signal", "signal_count_unit", "signal_scan_complete",
                        "signal_rank_conflict", "signal_multiple_launches", "possible_mpi_cleanup", "scheduler_exit_code",
                        "signal_mtime_ns", "signal_workdir_sha256", "main_loop_observed")
            if key in diagnosis
        }
        if node := (diagnosis.get("signal_context") or diagnosis.get("startup") or {}).get("node"):
            result["failure"]["node"] = node
    progress = observation.get("progress")
    if isinstance(progress, dict):
        payload = progress.get("result", progress)
        if isinstance(payload, dict):
            matches = [
                row
                for row in (payload.get("jobs") or [])
                if isinstance(row, dict)
                and str(row.get("job_id")) == job
                and row.get("workdir") == (record.get("context") or {}).get("remote_workdir")
            ]
            if "jobs" in payload:
                payload = matches[0] if len(matches) == 1 else {}
            values = payload.get("log_stage", payload)
            if isinstance(values, dict):
                result["engine_progress"] = {
                    field: values[field]
                    for field in _PROGRESS_FIELDS.get(engine, ())
                    if field in values
                }
    collection = (record.get("operation_results") or {}).get("collect") or {}
    if list(map(str, collection.get("job_ids") or [])) == [job]:
        result["collection"] = {
            key: collection[key]
            for key in ("status", "observed_at", "output_collected")
            if key in collection
        }
    return result
