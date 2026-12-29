"""Supplement confirmed quantum-job failures with bounded domain log markers."""

from __future__ import annotations

import posixpath
import re
from collections.abc import Callable
from typing import Any

from chem_compute_core.slurm_queue import normalize_scheduler_workdir
from chem_compute_ops.remote_observation import complete_remote_receipt
from remote_log_tail import (
    build_remote_log_tail_command,
    decode_remote_log_tails,
)

_CLUSTER_ENVIRONMENT_FAILURES = {
    "scheduler_boot_failure",
    "scheduler_node_failure",
    "vasp_launcher_missing",
    "vasp_stack_limit_failed",
    "vasp_module_missing",
    "vasp_executable_missing",
    "vasp_mpi_library_missing",
    "vasp_mpi_rank_mismatch",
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
                stage = diagnosis.get("phase")
                if stage in {"electronic", "ionic", "startup"}:
                    row["phase"] = "failed_during_" + stage
                    row["electronic_step_observed"] = True if stage in {"electronic", "ionic"} else None
                else:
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
        directory_key = normalize_scheduler_workdir(workdir)
        if directory_key and (not scheduler_dir or normalize_scheduler_workdir(str(scheduler_dir)) == directory_key):
            reason = "log_read_unavailable"
            try:
                command = build_remote_log_tail_command(
                    workdir=workdir, names=names, remote_root=remote_root, scan_signals=engine == "vasp"
                )
                execution = run_remote(
                    target=arguments.get("target"),
                    remote_command=command,
                    timeout_seconds=min(int(arguments.get("timeout_seconds") or 30), 30),
                    expected_outputs=[],
                    tool_id=f"{engine}-failure-logs",
                    side_effect_level="P3_remote_probe",
                )
                if complete_remote_receipt(execution):
                    rows = decode_remote_log_tails(str(execution.get("stdout") or ""), names=names)
                    reason = "bounded_log_observation"
            except (OSError, ValueError, RuntimeError):
                pass  # Supplemental logs never erase a confirmed scheduler state.
    observations = []
    scheduler_code = {
        "TIMEOUT": "scheduler_time_limit",
        "OUT_OF_MEMORY": "scheduler_out_of_memory",
        "OOM": "scheduler_out_of_memory",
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
    details = {}
    # Generic stdout/stderr can outlive several attempts. Do not mix their
    # signal streams with the job-specific scan or count mirrored logs twice.
    signal_source = next((
        item["name"] for item in rows if item["status"] == "observed"
        and item["name"] == f"slurm-{job['job_id']}.out" and (item.get("scan") or {}).get("counts")
    ), None)
    for row in rows:
        if row["status"] != "observed":
            continue
        text = row.get("head", "") + "\n" + row["text"]
        if engine == "vasp":
            from chem_compute_vasp.input_validation import launch_fingerprint

            if fingerprint := launch_fingerprint(text):
                startup["fingerprint"] = fingerprint
            from chem_compute_vasp.text_output import (
                STDERR_ERROR_PATTERNS,
                collect_outcar_error_markers,
            )

            markers = sorted(
                set(collect_outcar_error_markers(text))
                | {code for code, pattern in STDERR_ERROR_PATTERNS if pattern.search(text)}
            )
            if limits := re.search(r"(?m)^CHEM_LIMITS stack_kib=(unlimited|\d+) threads=(\d+) binary=([\w./+-]+)$", text):
                startup.update(stack_limit=limits[1], threads=int(limits[2]), binary=limits[3])
            if version := re.search(r"(?im)^\s*vasp\.([0-9.]+)", text):
                startup["vasp_version"] = version[1]
            if re.search(r"(?im)^\s*vasp_stack_limit_failed\s*$", text):
                markers.append("stack_limit_failed")
            scan = row.get("scan")
            if signal_source and row["name"] != signal_source:
                scan = None
                markers = [marker for marker in markers if marker != "segmentation_fault"]
            if scan and scan["counts"]:
                counts = scan["counts"]
                details.update(signal_counts=counts, signal_source=row["name"], first_observed_signal=scan["first"],
                               signal_scan_complete=scan["complete"], phase=scan["phase"] or "unknown",
                               scheduler_exit_code=job.get("exit_code"))
                if "11" in counts:
                    if "segmentation_fault" not in markers:
                        markers.append("segmentation_fault")
                    details.update(failure_class="vasp_segmentation_fault",
                                   possible_mpi_cleanup=scan["first"] == 11 and "9" in counts)
                else:
                    details["failure_class"] = "signal_" + str(scan["first"])
            if match := _MISSING_LIBRARY.search(text):
                if "shared_library_missing" in markers:
                    markers.remove("shared_library_missing")
                markers.append("dynamic_library_missing")
                startup["missing_library"] = match[1]
            if observed := re.search(r"(?im)^\s*running\s+(\d+)\s+(?:mpi-ranks|total cores|cores)", text):
                startup["observed_mpi_ranks"] = int(observed[1])
            if context := _START.search(text):
                startup.update(dict(zip(("node", "launcher", "executable", "module"), context.groups(), strict=True)))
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
    if engine == "vasp" and scheduler_code == "scheduler_out_of_memory":
        # A job-specific memory termination and the MPI process signals are
        # separate observations. Never prescribe a stack retry from the latter.
        details.update(failure_class=scheduler_code, failure_domain="resource",
                       next_action="review_memory_allocation_and_peak_usage")
    elif engine == "vasp" and any(o["code"] == "vasp_segmentation_fault" for o in observations):
        details["failure_class"] = "vasp_segmentation_fault"
        details.setdefault("phase", "unknown")
        details["recovery"] = {
            "mode": "preview_only",
            "check": ["per_image_electronic_progress", "restart_geometry_validity",
                      "compare_stack_mpi_libraries_binary_with_successful_run"],
            "runtime_candidate": {"stack_limit": "unlimited"},
            "incar_candidate": {"LSCALAPACK": ".FALSE."} if details["phase"] in {"startup", "electronic"} else {},
            "preserve": ["POSCAR", "*/POSCAR", "POTCAR", "KPOINTS", "ENCUT", "EDIFF", "EDIFFG"],
            "verify": ["input_hashes", "incar_diff", "scheduler_identity", "each_image_advances"],
        }
    failure_domain = (
        "cluster_environment"
        if not details.get("failure_domain")
        and any(item["code"] in _CLUSTER_ENVIRONMENT_FAILURES for item in observations)
        else None
    )
    return {
        "schema_version": f"chem.compute.{engine}.failure-diagnosis.v1",
        "job_id": job["job_id"],
        "raw_state": job.get("raw_state"),
        "log_binding": "task_directory_only",
        "log_observation": reason,
        "expected_log_count": len(names),
        "logs": [{key: value for key, value in row.items() if key not in {"head", "text"}} for row in rows],
        **details,
        "observations": observations,
        **({"startup": startup} if startup else {}),
        **({"failure_domain": failure_domain} if failure_domain else {}),
        "retry_performed": False,
        "root_cause_confirmed": False,
    }
