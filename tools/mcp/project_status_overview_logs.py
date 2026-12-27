"""Read current engine evidence through the registered adapters and bounded log port."""

import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from functools import lru_cache

from chem_compute_core.runtime_support import run_remote_snapshot_process
from chem_compute_ops.remote_log_tail import build_remote_log_tail_command, decode_remote_log_tails

LOG_ENGINES = frozenset({"gaussian", "orca", "md", "gromacs"})
_MD_STEP = re.compile(
    r"(?m)^[ \t]*Step[ \t]+Time[ \t]*\n[ \t]*(\d+)[ \t]+"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)[ \t]*$"
)
_MD_RESTART = re.compile(
    r"(?im)^.*(?:Restarting from checkpoint|Appending to previous log file).*$"
)
_ORCA_CYCLE = re.compile(r"(?im)^.*GEOMETRY OPTIMIZATION CYCLE[ \t]+(\d+)\b")
_STARTUP_ERRORS = {
    "shared_library_missing": re.compile(r"(?im)^.*error while loading shared libraries:"),
    "executable_not_found": re.compile(r"(?im)^.*:\s*command not found\s*$"),
    "module_unavailable": re.compile(
        r"(?im)^\s*(?:Lmod has detected the following error|ERROR: Unable to locate a modulefile)\b"
    ),
}
_SOURCE_FIELDS = (
    "name",
    "status",
    "tail_sha256",
    "size_bytes",
    "mtime_ns",
    "file_version",
    "truncated",
    "last_line_complete",
    "captured_bytes",
)
_LAMMPS_RUN_START = re.compile(
    r"(?i)^\s*(?:LAMMPS \(|Reading restart file\b|Setting up .* run\b|run\s+\d+\b)"
)


def _allocation_started(row):
    # remote_vasp_monitor_snapshot's status-only probe sets TZ=UTC0.
    stamp = row.get("allocation_start_time")
    if not isinstance(stamp, str) or "T" not in stamp:
        return None
    try:
        value = datetime.fromisoformat(stamp)
        return (value if value.tzinfo else value.replace(tzinfo=UTC)).timestamp()
    except (ValueError, TypeError, OverflowError, OSError):
        return None


def _text(log):
    value = log.get("text", "")
    if log["truncated"]:
        value = value.partition("\n")[2]
    if not log.get("last_line_complete"):
        value = value.rpartition("\n")[0]
    return value


def _engine_progress(engine, adapter, logs, names, options):
    primary = logs[names[0]]
    body = _text(primary)
    if engine == "gaussian":
        from chem_compute_gaussian.log_segments import GaussianLogBoundary
        from servers.gaussian_progress_tools import parse_gaussian_progress_log_stage

        boundary = GaussianLogBoundary()
        lines = body.splitlines()
        for line in lines:
            boundary.consume_line(line)
        stage = parse_gaussian_progress_log_stage(body)
        return dict(
            stage,
            error_observed=bool(stage["error_markers"]),
            segment_index_in_excerpt=boundary.segment_count - 1,
            termination_observed=any(
                line.lstrip().startswith("Normal termination of Gaussian")
                for line in lines[boundary.start_line - 1 :]
            ),
        )
    if engine == "orca":
        from chem_compute_orca.results import current_segment

        progress = adapter.progress([dict(primary, text=body)], options)
        segment, selection = current_segment(body)
        cycles = _ORCA_CYCLE.findall(segment)
        return dict(
            phase=progress["phase"],
            termination_observed=progress["normal_termination_observed"],
            optimization_convergence_observed=progress["optimization_convergence_observed"],
            error_observed=progress["phase"] == "error",
            last_reported_cycle=int(cycles[-1]) if cycles else None,
            segment_index_in_excerpt=selection["segment_index"],
        )
    if options.get("md_backend") == "lammps":
        # Match the native thermo_style custom table of the linear-deck profile.
        # Restart and each new header reset the visible table.
        columns = []
        step = None
        error_observed = False
        restart_observed = False
        terminated = False
        for line in body.splitlines():
            fields = line.split()
            if _LAMMPS_RUN_START.match(line):
                columns, step, error_observed, terminated = [], None, False, False
                restart_observed |= "reading restart file" in line.lower()
            elif fields and fields[0] == "Step":
                columns, step = fields, None
            elif columns and len(fields) == len(columns) and fields[0].isdigit():
                try:
                    if all(math.isfinite(float(field)) for field in fields):
                        step = int(fields[0])
                except ValueError:
                    continue
            elif line.lstrip().startswith("Loop time"):
                columns = []
            elif line.lstrip().startswith("Total wall time:"):
                terminated = True
            elif re.search(r"(?i)^\s*ERROR(?: on proc \d+)?:|Lost atoms", line):
                error_observed = True
        return dict(
            step=step,
            restart_marker_observed=restart_observed,
            error_observed=error_observed,
            termination_observed=terminated and not error_observed,
            unit="step",
        )
    restarts = list(_MD_RESTART.finditer(body))
    if restarts:
        body = body[restarts[-1].end() :]
    matches = _MD_STEP.findall(body)
    checkpoint = logs[names[1]]
    step, time_ps = None, None
    if matches:
        number, value = matches[-1]
        observed_time = float(value)
        if math.isfinite(observed_time):
            step, time_ps = int(number), observed_time
    return dict(
        step=step,
        time_ps=time_ps,
        checkpoint_present={"observed": True, "missing": False}.get(checkpoint["status"]),
        error_observed=bool(re.search(r"(?im)^\s*Fatal error\s*:", body)),
        termination_observed=bool(re.search(r"(?m)^\s*Finished mdrun\b", body)),
        restart_marker_observed=bool(restarts),
    )


@lru_cache(maxsize=1)
def _adapters():
    from chem_compute_campaign.project_workbench import build_project_engines

    return build_project_engines(None)


def read_engine_logs(rows, engine, options_by_job, target, root, *, deadline, previous_jobs=None):
    """Update selected rows in place and return only transport work and retryable gaps."""
    if not rows:
        return 0, [], 0

    previous_jobs = previous_jobs or {}

    def read(row):
        row.pop("progress", None)
        if row.get("anomalies"):
            row["anomalies"] = [
                reason
                for reason in row["anomalies"]
                if reason not in {
                    "progress_output_predates_allocation",
                    "scheduler_completed_engine_error_observed",
                }
            ]
        row["progress_status"] = "unavailable"
        started = _allocation_started(row)
        if started is None:
            row["engine_evidence"] = {"status": "allocation_start_unverified"}
            return 0, False
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            row["engine_evidence"] = {"status": "deadline_exceeded"}
            return 0, True
        adapter = _adapters()["md" if engine == "gromacs" else engine]
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            row["engine_evidence"] = {"status": "deadline_exceeded"}
            return 0, True
        options = options_by_job.get(row["job_id"], {})
        lammps = options.get("md_backend") == "lammps"
        if (
            engine in {"md", "gromacs"}
            and options.get("tpr_path")
            and not options.get("input_file")
        ):
            options = dict(options, input_file=options["tpr_path"])
        try:
            name = options.get("gaussian_log_name") if engine == "gaussian" else None
            name = "log.lammps" if lammps else name or adapter.log_names(options)[0]
            names = [name]
            if engine in {"md", "gromacs"} and not lammps:
                names.append(name.removesuffix(".log") + ".cpt")
            if row["status"] in {"failed", "cancelled"} and name != "stderr":
                names.append("stderr")
            prior = previous_jobs.get(row["job_id"], {})
            prior_evidence = prior.get("engine_evidence") or {}
            parser = "chem.compute.md.lammps.thermo-tail.v3" if lammps else adapter.adapter_version
            prior_files = []
            if (
                row.get("allocation_epoch")
                and row["allocation_epoch"] == prior.get("allocation_epoch")
                and row.get("allocation_submit_time") == prior.get("allocation_submit_time")
                and started == _allocation_started(prior)
                and row["workdir"] == prior.get("workdir")
                and prior_evidence.get("parser_version") == parser
                and [item["name"] for item in prior_evidence.get("files", ())] == names
                and prior.get("progress_status") == "observed"
            ):
                # Only the parsed progress and source fingerprints are retained locally.
                prior_files = prior_evidence["files"]
            command = build_remote_log_tail_command(
                workdir=row["workdir"],
                names=names,
                remote_root=root,
                previous=prior_files,
            )
        except (IndexError, KeyError, ValueError, TypeError):
            row["engine_evidence"] = {"status": "output_selector_invalid"}
            return 0, False
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            row["engine_evidence"] = {"status": "deadline_exceeded"}
            return 0, True
        try:
            reply = run_remote_snapshot_process(
                target=target,
                remote_command=command,
                timeout_seconds=min(remaining, 30),
                tool_id="project-log-tail",
                side_effect_level="P3_remote_probe",
                stdout_limit_bytes=len(names) * 65536,
            )
            if reply.get("failure_class") in {
                "permission_denied",
                "authorization_denied",
                "access_denied",
            }:
                row["engine_evidence"] = {"status": "permission_denied"}
                return 1, False
            if reply.get("status") != "completed" or reply.get("exit_code") != 0:
                raise OSError("log_transport_unavailable")
            if reply.get("stdout_truncated"):
                raise ValueError("log_frame_truncated")
            logs = {
                log["name"]: log
                for log in decode_remote_log_tails(
                    reply["stdout"], names=names, previous=prior_files
                )
            }
        except (ConnectionError, TimeoutError, OSError, KeyError, TypeError, ValueError) as error:
            row["engine_evidence"] = {
                "status": "invalid_log_frame"
                if isinstance(error, (KeyError, ValueError, TypeError))
                else "transport_unavailable"
            }
            return 1, True

        for log in logs.values():
            if log["status"] == "observed" and log["mtime_ns"] < started * 1e9:
                log["status"] = "predates_allocation"
        primary = logs[name]
        evidence = {
            "status": primary["status"],
            "observed_at": datetime.now(UTC).isoformat(),
            "allocation_epoch": row.get("allocation_epoch"),
            "parser_version": parser,
            "log_bytes_read": sum(
                log.get("captured_bytes", 0) for log in logs.values() if not log.get("reused")
            ),
            "files_unchanged": sum(bool(log.get("reused")) for log in logs.values()),
            "files": [
                {field: log[field] for field in _SOURCE_FIELDS if field in log}
                for log in logs.values()
            ],
        }
        row["engine_evidence"] = evidence
        stderr = logs.get("stderr") or {}
        if stderr.get("reused"):
            if markers := prior_evidence.get("startup_symptoms"):
                evidence["startup_symptoms"] = markers
        elif stderr.get("status") == "observed":
            stderr_text = _text(stderr)
            markers = [
                code for code, pattern in _STARTUP_ERRORS.items() if pattern.search(stderr_text)
            ]
            if markers:
                evidence["startup_symptoms"] = markers
        if any(log["status"] == "predates_allocation" for log in logs.values()):
            row.setdefault("anomalies", []).append("progress_output_predates_allocation")
        retry = any(log["status"] in {"changed", "unavailable"} for log in logs.values())
        if primary["status"] != "observed":
            return 1, retry
        try:
            if primary.get("reused"):
                row["progress"] = dict(prior["progress"])
                if engine in {"md", "gromacs"} and not lammps:
                    row["progress"]["checkpoint_present"] = {
                        "observed": True,
                        "missing": False,
                    }.get(logs[names[1]]["status"])
            else:
                row["progress"] = _engine_progress(engine, adapter, logs, names, options)
        except (ArithmeticError, KeyError, ValueError, TypeError):
            evidence["status"] = "output_parse_failed"
            return 1, False
        progress = row["progress"]
        if primary.get("reused") or any(
            (
                progress.get("current_link"),
                progress.get("scf_cycle"),
                progress.get("opt_step"),
                progress.get("in_frequency"),
                progress.get("phase") == "frequencies",
                progress.get("last_reported_cycle"),
                progress.get("step") is not None,
                progress.get("termination_observed"),
                progress.get("error_observed"),
                progress.get("checkpoint_present") is True,
            )
        ):
            row["progress_status"] = "observed"
        if progress.get("error_observed") and row["status"] == "completed":
            row.setdefault("anomalies", []).append("scheduler_completed_engine_error_observed")
        return 1, retry

    with ThreadPoolExecutor(max_workers=min(3, len(rows))) as pool:
        outcomes = list(pool.map(read, rows))
    transferred_bytes = sum(row["engine_evidence"].get("log_bytes_read", 0) for row in rows)
    return (
        sum(reads for reads, _ in outcomes),
        [row["job_id"] for row, (_, retry) in zip(rows, outcomes, strict=True) if retry],
        transferred_bytes,
    )
