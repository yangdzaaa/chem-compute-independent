"""Supplement confirmed quantum-job failures with bounded domain log markers."""

from __future__ import annotations

import hashlib
import inspect
import io
import json
import posixpath
import re
import time
from collections.abc import Callable
from typing import Any

from chem_compute_core.runtime_support import normalize_remote_target, quote_linux_args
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
    r"^CHEM_RUNTIME mpi_type=([\w.-]+) ntasks=(\d{1,9}|unknown) pmi_library=([\w.+/ :\-]{1,512})$",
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
        if diagnosis.get("job_id") == job_id and state in {"failed", "cancelled"}:
            directory = item.get("workdir")
            digest = diagnosis.get("signal_workdir_sha256")
            if (job.get("WorkDir") and directory != job["WorkDir"]) or (
                digest and (not directory or hashlib.sha256(normalize_scheduler_workdir(directory).encode()).hexdigest() != digest)
            ):
                continue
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


def _rank_signals(stream, size):
    """Portable bounded reducer for local tails and version-checked remote reads."""
    import re

    rank_re = re.compile(rb"\brank\s*[:=#]?\s*(\d{1,9})\b|^\s*\[(\d{1,9})\]", re.I)
    pid_re = re.compile(rb"\bPID\s*[:=#]?\s*(\d{1,10})\b", re.I)
    host_re = re.compile(rb"\bRUNNING\s+AT\s+([a-z0-9_.-]{1,253})(?=\s|$)", re.I)
    killed = re.compile(rb"KILLED BY SIGNAL:\s*(\d{1,2})\b")
    electronic = re.compile(rb"^\s*(?:DAV|RMM|CGA|CG)[ \t]*:\s*\d+(?=\s|$)")
    ionic = re.compile(rb"^\s*\d+\s+F=")
    startup = re.compile(rb"^\s*(?:CHEM_START|vasp\.\d)")
    records, counts, ranks = {}, {}, {}
    phase = first_phase = first = pending = None
    anonymous = conflict = restarted = False
    main_loop = launcher_seen = banner_seen = False
    end = min(size, 64 * 1024 * 1024)
    complete = size == end
    continuation = False
    while stream.tell() < end:
        line = stream.readline(min(65536, end - stream.tell()))
        if not line:
            complete = False
            break
        fragment = continuation
        continuation = not line.endswith(b"\n")
        if fragment or continuation:
            # Never turn the prefix of a cut signal 11 into signal 1.
            complete = False
            pending = None
            continue
        stripped = line.lstrip()
        if stripped.startswith((b"DAV", b"RMM", b"CG")) and electronic.match(line):
            phase = "electronic"
        elif stripped[:1].isdigit() and ionic.match(line):
            phase = "ionic"
        elif stripped.rstrip().lower() == b"entering main loop":
            if main_loop or first is not None or phase in ("electronic", "ionic"):
                restarted = True
            phase = None
            if first is None:
                main_loop = True
        elif stripped.startswith((b"CHEM_START", b"vasp.")) and startup.match(line):
            # CHEM_START then one VASP banner is one launch. Repeating
            # either (even before DAV) cannot bind a unique startup context.
            launcher = stripped.startswith(b"CHEM_START")
            if (first is not None or main_loop or phase in ("electronic", "ionic")
                    or banner_seen or (launcher and launcher_seen)):
                restarted = True
            launcher_seen |= launcher
            banner_seen |= not launcher
            phase = "startup"
        if b"KILLED BY SIGNAL:" not in line and b"PID" not in line.upper():
            pending = None
            continue
        match = rank_re.search(line)
        rank = int(match[1] or match[2]) if match else None
        pid_match = pid_re.search(line)
        pid = int(pid_match[1]) if pid_match else None
        host_match = host_re.search(line)
        host = host_match[1].lower() if host_match else None
        signal = killed.search(line)
        if not signal:
            # Intel MPI prints the RANK / PID header immediately before its signal.
            pending = (rank, pid, host) if rank is not None and pid is not None else None
            continue
        if pending is not None and rank in (None, pending[0]):
            rank, header_pid, header_host = pending
            conflict |= pid is not None and pid != header_pid
            conflict |= host is not None and header_host not in (None, host)
            pid, host = header_pid, header_host or host
        pending = None
        number = int(signal[1])
        key = str(number)
        records[key] = records.get(key, 0) + 1
        if first is None:
            first, first_phase = number, phase
        if rank is None:
            anonymous = True
        elif rank in ranks:
            # A rank has one terminal outcome. Keep its first report and flag contradictions.
            previous, previous_pid, previous_host = ranks[rank]
            conflict |= previous != number or (pid is not None and previous_pid not in (None, pid))
            conflict |= host is not None and previous_host not in (None, host)
            ranks[rank] = (previous, previous_pid if previous_pid is not None else pid, previous_host or host)
            continue
        elif len(ranks) >= 65536:
            complete = False
            break
        else:
            ranks[rank] = (number, pid, host)
        counts[key] = counts.get(key, 0) + 1
    # PID namespaces are node-local. Different ranks claiming the same
    # process invalidate the rank tally, not evidence of additional deaths.
    processes = set()
    for _, pid, host in ranks.values():
        if pid is not None and host is not None:
            if (host, pid) in processes:
                conflict = True
                break
            processes.add((host, pid))
    return dict(records=records, counts=counts, first=first, phase=first_phase or "unknown",
                complete=complete, conflict=conflict, restarted=restarted, main_loop=main_loop,
                unit="mixed" if anonymous and ranks else "records" if anonymous else "ranks")


def _read_rank_signals():
    """Read just the same regular file as the first, path-guarded observation."""
    import json
    import os
    import stat
    import sys

    directory, name, version = sys.argv[1:4]
    expected = json.loads(version)

    def matches(st):
        return stat.S_ISREG(st.st_mode) and [
            st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns
        ] == expected

    flags = os.O_RDONLY | os.O_NOFOLLOW
    parent = os.open("/", flags | os.O_DIRECTORY)
    for part in directory.strip("/").split("/"):
        child = os.open(part, flags | os.O_DIRECTORY, dir_fd=parent)
        os.close(parent)
        parent = child
    with os.fdopen(os.open(name, flags | os.O_NONBLOCK, dir_fd=parent), "rb") as stream:
        if not matches(os.fstat(stream.fileno())):
            sys.exit(1)
        summary = _rank_signals(stream, expected[2])
        if not matches(os.stat(name, dir_fd=parent, follow_symlinks=False)):
            sys.exit(1)
    print(json.dumps(dict(summary, file_version=expected, name=name)))


def _signal_evidence(row, workdir, run):
    scan = row["scan"]
    # A complete tail needs no additional transport. A clipped one cannot
    # establish process identity from the shared scanner's first eight offsets.
    head, tail = row.get("head", "").encode(), row["text"].encode()
    offset = row["offset_bytes"]
    if not offset or (len(head) >= offset and len(head) == 8192 and len(tail) == row["captured_bytes"]
                      and head[offset:] == tail[:len(head) - offset]):
        data = head[:offset] + tail
        summary = _rank_signals(io.BytesIO(data), len(data))
    else:
        summary = None
        if row.get("file_version"):
            source = inspect.getsource(_rank_signals) + "\n" + inspect.getsource(_read_rank_signals)
            command = quote_linux_args(["python3", "-c", source + "\n_read_rank_signals()", workdir,
                                        row["name"], json.dumps(row["file_version"]), "signals"])
            receipt = run(command)
            if isinstance(receipt, dict) and complete_remote_receipt(receipt):
                output = receipt.get("stdout")
                if isinstance(output, str) and len(output) <= 4096:
                    summary = json.loads(output)
                    if (not isinstance(summary, dict) or summary.get("name") != row["name"]
                            or summary.get("file_version") != row["file_version"]):
                        return {}
    if not isinstance(summary, dict):
        return {}
    counts = summary.get("counts")
    first = summary.get("first")
    if (not isinstance(counts, dict) or type(first) is not int or first <= 0 or str(first) not in counts
            or first != scan["first"] or summary.get("phase") not in ("unknown", "startup", "electronic", "ionic")
            or summary.get("unit") not in ("records", "mixed", "ranks")
            or any(type(v) is not int or not 0 < v <= scan["counts"].get(k, 0) for k, v in counts.items())):
        return {}
    complete = (scan["complete"] and summary.get("complete") is True and summary.get("conflict") is False
                and summary.get("restarted") is False
                and summary.get("records") == scan["counts"] and set(counts) == set(scan["counts"]))
    return dict(signal_counts=counts, first_observed_signal=first,
                phase="unknown" if summary.get("restarted") else summary["phase"],
                main_loop_observed=summary.get("main_loop") is True,
                signal_scan_complete=complete, signal_count_unit=summary["unit"],
                signal_multiple_launches=summary.get("restarted") is True,
                signal_rank_conflict=summary.get("conflict") is True)


def quantum_failure_diagnosis(
    *,
    engine: str,
    observation: dict[str, Any],
    arguments: dict[str, Any],
    remote_root: str,
    run_remote: Callable[..., dict[str, Any]],
) -> dict[str, Any] | None:
    jobs = observation.get("jobs") or []
    if len(jobs) != 1 or not isinstance(jobs[0], dict) or jobs[0].get("status") not in {"failed", "cancelled"}:
        return None
    job = jobs[0]
    if job.get("terminal_confirmed") is not True or not job.get("job_id"):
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
    details = {"scheduler_exit_code": job.get("exit_code")} if engine == "vasp" else {}
    signal_source = f"slurm-{job['job_id']}.out" if engine == "vasp" else None
    signal_row = None
    if job.get("source_kind") == "remote" and isinstance(workdir, str) and workdir:
        scheduler_dir = job.get("workdir")
        reason = "scheduler_workdir_conflict"
        directory_key = normalize_scheduler_workdir(workdir)
        expected_jobs = arguments.get("job_ids", observation.get("job_ids"))
        target = arguments.get("target")
        site = job.get("target") or observation.get("target")
        if (job.get("conflicts") or job.get("identity") == "mismatch"
                or (site and target and normalize_remote_target(site) != normalize_remote_target(target))
                or (expected_jobs is not None and (not isinstance(expected_jobs, (tuple, list))
                    or len(expected_jobs) != 1 or str(expected_jobs[0]) != str(job["job_id"])))):
            reason = "scheduler_identity_conflict"
        elif directory_key and (not scheduler_dir or normalize_scheduler_workdir(str(scheduler_dir)) == directory_key):
            reason = "log_read_unavailable"
            try:
                timeout = min(int(arguments.get("timeout_seconds") or 30), 30)
                started = time.monotonic()

                def run(command):
                    remaining = timeout - int(time.monotonic() - started)
                    if remaining <= 0:
                        return {}
                    return run_remote(
                        target=arguments.get("target"), remote_command=command,
                        timeout_seconds=remaining, expected_outputs=[],
                        tool_id=f"{engine}-failure-logs", side_effect_level="P3_remote_probe",
                    ) or {}

                execution = run(build_remote_log_tail_command(
                    workdir=workdir, names=names, remote_root=remote_root, scan_signals=engine == "vasp"
                ))
                if isinstance(execution, dict) and complete_remote_receipt(execution):
                    rows = decode_remote_log_tails(str(execution.get("stdout") or ""), names=names)
                    reason = "bounded_log_observation"
                    signal_row = next((r for r in rows if r["name"] == signal_source and r["status"] == "observed"), None)
                    if signal_row and (signal_row.get("scan") or {}).get("counts"):
                        details.update(signal_scan_complete=False,
                                       signal_mtime_ns=signal_row["mtime_ns"],
                                       signal_workdir_sha256=hashlib.sha256(directory_key.encode()).hexdigest())
                        if scheduler_dir:
                            details["signal_source"] = signal_source
                        if target:
                            details["signal_target_sha256"] = hashlib.sha256(normalize_remote_target(target).encode()).hexdigest()
                        details.update(_signal_evidence(signal_row, workdir, run))
            except (OSError, ValueError, RuntimeError, RecursionError):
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
    # Generic stdout/stderr can outlive several attempts. Do not mix their
    # signal streams with the job-specific scan or count mirrored logs twice.
    for row in rows:
        if row["status"] != "observed":
            continue
        text = row["text"]
        if row.get("truncated") and row.get("head"):
            # Clipping can create fake start-of-line markers at either boundary.
            text = row["head"].rpartition("\n")[0] + "\n" + text.partition("\n")[2]
        if engine == "vasp":
            from chem_compute_vasp.input_validation import launch_fingerprint
            from chem_compute_vasp.text_output import (
                STDERR_ERROR_PATTERNS,
                collect_outcar_error_markers,
            )

            markers = sorted(
                set(collect_outcar_error_markers(text))
                | {code for code, pattern in STDERR_ERROR_PATTERNS if pattern.search(text)}
            )
            if signal_row and row is not signal_row:
                # Keep independent engine symptoms, without importing a prior
                # attempt's launcher, environment or signal into this allocation.
                observations.extend(
                    {"code": f"vasp_{code}", "source": row["name"], "certainty": "symptom"}
                    for code in markers if code != "segmentation_fault"
                    and f"vasp_{code}" not in _CLUSTER_ENVIRONMENT_FAILURES
                )
                continue
            if fingerprint := launch_fingerprint(text):
                startup["fingerprint"] = fingerprint
            if limits := re.search(r"(?m)^CHEM_LIMITS stack_kib=(unlimited|\d+) threads=(\d{1,9}) binary=([\w./+-]+)$", text):
                startup.update(stack_limit=limits[1], threads=int(limits[2]), binary=limits[3])
            if version := re.search(r"(?im)^\s*vasp\.([0-9.]+)", text):
                startup["vasp_version"] = version[1]
            if re.search(r"(?im)^\s*vasp_stack_limit_failed\s*$", text):
                markers.append("stack_limit_failed")
            counts = details.get("signal_counts")
            if counts:
                first = details["first_observed_signal"]
                markers = [marker for marker in markers if marker != "segmentation_fault"]
                if "11" in counts:
                    markers.append("segmentation_fault")
                    details.update(failure_class="vasp_segmentation_fault",
                                   possible_mpi_cleanup=details["signal_scan_complete"] and first == 11 and "9" in counts)
                else:
                    details["failure_class"] = "signal_" + str(first)
            if match := _MISSING_LIBRARY.search(text):
                if "shared_library_missing" in markers:
                    markers.remove("shared_library_missing")
                markers.append("dynamic_library_missing")
                startup["missing_library"] = match[1]
            if observed := re.search(r"(?im)^\s*running\s+(\d{1,9})\s+(?:mpi-ranks|total cores|cores)", text):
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
    elif (engine == "vasp" and job.get("raw_state") == "FAILED"
          and details.get("first_observed_signal") == 11 and details.get("signal_scan_complete") is True):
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
        **({"cancellation": job["cancellation"]} if job.get("cancellation") else {}),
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
