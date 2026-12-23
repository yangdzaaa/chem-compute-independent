"""Read compact project-task evidence without observing or updating the original task."""

import re

from chem_compute_core.runtime_support import remote_read_path_blocker
from chem_compute_ops.task_record_storage import task_record_ref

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
    if isinstance(diagnosis, dict):
        result["failure"] = {
            key: diagnosis[key]
            for key in ("failure_class", "reason", "phase", "source_ref", "status", "signal_counts")
            if key in diagnosis
        }
        if node := (diagnosis.get("startup") or {}).get("node"):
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
