"""Supplement confirmed quantum-job failures with bounded domain log markers."""

from __future__ import annotations

import posixpath
import re
from collections.abc import Callable
from typing import Any

from remote_log_tail import (
    build_remote_log_tail_command,
    decode_remote_log_tails,
)

_CLUSTER_ENVIRONMENT_FAILURES = {
    "scheduler_boot_failure",
    "scheduler_node_failure",
    "vasp_launcher_missing",
    "vasp_module_missing",
    "vasp_executable_missing",
    "vasp_mpi_library_missing",
    "vasp_dynamic_library_missing",
    "vasp_shared_library_missing",
}

_MISSING_LIBRARY = re.compile(
    r"error while loading shared libraries:\s*([\w.+-]+\.so(?:\.\d+)*)\s*:"
    r"\s*cannot open shared object file", re.I
)
_START = re.compile(
    r"^CHEM_START node=([\w.-]+) launcher=([\w.+/-]+) executable=([\w.+/-]+) module=([\w.+/-]+)$",
    re.M,
)
_RUNTIME = re.compile(
    r"^CHEM_RUNTIME mpi_type=([\w.-]+) ntasks=(\d+|unknown) pmi_library=([\w.+/ :\-]{1,512})$",
    re.M,
)


def vasp_launch_evidence(delegated: dict[str, Any]) -> list[dict[str, Any]]:
    """Separate allocated nodes, observed engine output and diagnosis without another probe."""
    from project_monitor_events import _vasp_scientific_progress

    observation = delegated.get("scheduler_observation") or {}
    snapshot = (delegated.get("monitor_snapshot") or {}).get("result") or {}
    jobs = (snapshot.get("jobs") or {}).get("lookup_by_job") or {}
    diagnosis = delegated.get("failure_diagnosis") or {}
    rows = []
    for item in observation.get("jobs", []):
        job_id = item["job_id"]
        state = item.get("status")
        job = jobs.get(job_id) or {}
        row = {"job_id": job_id, "scheduler_status": state, "phase": "unknown",
               "engine_header_observed": None, "electronic_step_observed": None,
               "allocated_nodes": None, "scientific_qualification_passed": False}
        rows.append(row)
        if state in {"pending", "waiting", "unknown"}:
            row["phase"] = state
            continue
        if state == "running":
            row["phase"] = "scheduler_running"
        if job.get("WorkDir") and item.get("workdir") == job["WorkDir"]:
            row["allocated_nodes"] = job.get("NodeList") or job.get("BatchHost")
            summaries = _vasp_scientific_progress(snapshot, {"job_ids": [job_id]})
            if summaries:
                summary = summaries[0]
                task = next(t for t in snapshot["progress"] if t.get("workdir") == job["WorkDir"]
                            and t.get("resolved_workdir") == job["WorkDir"] and t.get("path_status") == "observed")
                outcar_path = ((task.get("files") or {}).get("OUTCAR") or {}).get("resolved_path")
                if (not outcar_path or outcar_path == posixpath.join(job["WorkDir"], "OUTCAR")) and re.search(
                    r"(?im)^\s*vasp\.\d", task.get("outcar_tail") or ""
                ):
                    row.update(engine_header_observed=True, phase="engine_initialized")
                if summary.get("electronic_step") or summary.get("ionic_steps_completed"):
                    row.update(electronic_step_observed=True, phase="electronic_iteration_observed")
        if diagnosis.get("job_id") == job_id:
            row["startup"] = diagnosis.get("startup")
            if diagnosis.get("failure_domain") == "cluster_environment":
                row.update(phase="environment_failure", next_action="verify_environment_before_followups")
            elif state == "failed":
                row["phase"] = "failed_after_iterations" if row["electronic_step_observed"] else "failure_phase_unknown"
    return rows


def quantum_failure_diagnosis(
    *,
    engine: str,
    observation: dict[str, Any],
    arguments: dict[str, Any],
    remote_root: str,
    run_remote: Callable[..., dict[str, Any]],
) -> dict[str, Any] | None:
    jobs = observation.get("jobs") or []
    if len(jobs) != 1 or jobs[0].get("status") not in {"failed", "cancelled"}:
        return None
    job = jobs[0]
    if job.get("terminal_confirmed") is not True:
        return None
    names = ["OUTCAR", "stdout", "stderr"] if engine == "vasp" else ["stdout", "stderr"]
    if engine == "vasp" and re.fullmatch(r"[0-9]+", str(job.get("job_id") or "")):
        names.append(f"slurm-{job['job_id']}.out")
    input_file = arguments.get("input_file")
    if engine == "gaussian" and isinstance(input_file, str) and input_file:
        names.insert(0, posixpath.splitext(posixpath.basename(input_file))[0] + ".log")
    rows = [{"name": name, "status": "unavailable"} for name in names]
    workdir = arguments.get("remote_workdir")
    if not workdir:
        workdirs = arguments.get("workdirs") or []
        workdir = workdirs[0] if len(workdirs) == 1 else None
    reason = "task_directory_unavailable"
    if job.get("source_kind") == "remote" and isinstance(workdir, str) and workdir:
        scheduler_dir = job.get("workdir")
        reason = "scheduler_workdir_conflict"
        if not scheduler_dir or posixpath.normpath(str(scheduler_dir)) == posixpath.normpath(
            workdir
        ):
            reason = "log_read_unavailable"
            try:
                command = build_remote_log_tail_command(
                    workdir=workdir, names=names, remote_root=remote_root
                )
                execution = run_remote(
                    target=arguments.get("target"),
                    remote_command=command,
                    timeout_seconds=min(int(arguments.get("timeout_seconds") or 30), 30),
                    expected_outputs=[],
                    tool_id=f"{engine}-failure-logs",
                    side_effect_level="P3_remote_probe",
                )
                if execution.get("status") == "completed" and execution.get("exit_code") == 0:
                    rows = decode_remote_log_tails(str(execution.get("stdout") or ""), names=names)
                    reason = "bounded_log_observation"
            except (OSError, ValueError, RuntimeError):
                pass  # Supplemental logs never erase a confirmed scheduler state.
    observations = []
    scheduler_code = {
        "TIMEOUT": "scheduler_time_limit",
        "OUT_OF_MEMORY": "scheduler_out_of_memory",
        "NODE_FAIL": "scheduler_node_failure",
        "BOOT_FAIL": "scheduler_boot_failure",
        "CANCELLED": "scheduler_cancelled",
        "PREEMPTED": "scheduler_preempted",
    }.get(job.get("raw_state"))
    if scheduler_code:
        observations.append(
            {"code": scheduler_code, "source": "scheduler", "certainty": "observed"}
        )
    startup = {}
    for row in rows:
        if row["status"] != "observed":
            continue
        text = row["text"]
        if engine == "vasp":
            from chem_compute_vasp.text_output import (
                STDERR_ERROR_PATTERNS,
                collect_outcar_error_markers,
            )

            markers = sorted(
                set(collect_outcar_error_markers(text))
                | {code for code, pattern in STDERR_ERROR_PATTERNS if pattern.search(text)}
            )
            if match := _MISSING_LIBRARY.search(text):
                if "shared_library_missing" in markers:
                    markers.remove("shared_library_missing")
                markers.append("dynamic_library_missing")
                startup["missing_library"] = match[1]
            if context := _START.search(text):
                startup.update(dict(zip(("node", "launcher", "executable", "module"), context.groups(), strict=True)))
            if re.search(r"^vasp_module_missing$", text, re.M) and "module_missing" not in markers:
                markers.append("module_missing")
            if runtime := _RUNTIME.search(text):
                startup.update(mpi_type=runtime[1], ntasks=int(runtime[2]) if runtime[2].isdigit() else None,
                               pmi_library=runtime[3] if runtime[3] != "unspecified" else None)
        else:
            from chem_compute_gaussian.toolkit import classify_error_text

            markers = classify_error_text(text)["markers"]
        observations.extend(
            {"code": f"{engine}_{code}", "source": row["name"], "certainty": "symptom"}
            for code in markers
        )
    failure_domain = (
        "cluster_environment"
        if any(item["code"] in _CLUSTER_ENVIRONMENT_FAILURES for item in observations)
        else None
    )
    return {
        "schema_version": f"chem.compute.{engine}.failure-diagnosis.v1",
        "job_id": job["job_id"],
        "raw_state": job.get("raw_state"),
        "log_binding": "task_directory_only",
        "log_observation": reason,
        "expected_log_count": len(names),
        "logs": [{key: value for key, value in row.items() if key != "text"} for row in rows],
        "observations": observations,
        **({"startup": startup} if startup else {}),
        **({"failure_domain": failure_domain} if failure_domain else {}),
        "retry_performed": False,
        "root_cause_confirmed": False,
    }
