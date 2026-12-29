"""Scheduler observations and bounded log reads with injected execution."""

from __future__ import annotations

import re
import stat
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from chem_compute_core.runtime_support import MAX_REMOTE_SNAPSHOT_FILE_BYTES
from chem_compute_core.transport_observation import (
    TransportExecutionLocation,
    TransportKind,
    TransportMissingPolicy,
    TransportObservationError,
    TransportOperation,
    TransportPathDomain,
    TransportPathObservation,
    TransportPathStatus,
)
from chem_compute_ops.remote_observation import complete_remote_receipt, scheduler_transport_matches
from chem_mcp_shared import (
    REMOTE_PROJECT_ROOT,
    JsonDict,
    build_guarded_remote_tail_command,
    extract_remote_path_probe_marker,
    is_remote_sensitive_content_name,
    project_transport_receipt,
    remote_project_root_for_target,
    remote_read_path_blocker,
)
from mcp_operation_values import (
    normalize_remote_target,
    optional_string,
    quote_linux,
    quote_linux_args,
)
from mcp_paths import PROJECT_ROOT as PROJECT_ROOT
from mcp_remote_admission import (
    ENGINE_SPECIFIC_SCHEDULER_SUBMIT_COMMANDS,
    admit_remote_mutation,
    canonical_remote_mutation_command,
    engine_specific_submit_required,
)


def local_log_tail(log_path: str, lines: int) -> JsonDict:
    """Read a bounded local log suffix for scheduler and engine previews."""
    try:
        path = Path(log_path).resolve()
        if not stat.S_ISREG(path.stat().st_mode):
            return {"status": "BLOCK", "blockers": ["scheduler_log_not_regular_file"]}
        # Read backward to the preceding newline so neither UTF-8 nor CRLF
        # crossing a chunk boundary can spoil one of the requested lines.
        chunks = []
        newlines = 0
        with path.open("rb") as stream:
            end = offset = stream.seek(0, 2)
            floor = max(0, end - MAX_REMOTE_SNAPSHOT_FILE_BYTES)
            while offset > floor and newlines <= lines:
                size = min(65536, offset - floor)
                offset -= size
                stream.seek(offset)
                chunk = stream.read(size)
                if len(chunk) != size:
                    return {"status": "BLOCK", "blockers": ["scheduler_log_changed_during_read"]}
                newlines += chunk.count(b"\n")
                chunks.append(chunk)
        content = b"".join(reversed(chunks)).decode("utf-8", errors="replace").splitlines()
        return {"status": "ok", "backend": "local", "path": str(path), "lines": content[-lines:],
                "bytes_read": end - offset, "truncated": offset > 0 and len(content) <= lines}
    except FileNotFoundError:
        return {"status": "BLOCK", "blockers": ["missing_input"]}
    except (OSError, RuntimeError, ValueError):
        return {"status": "BLOCK", "blockers": ["scheduler_log_unreadable"]}


def remote_tail_scheduler_logs(
    arguments: JsonDict, *, process_executor, remote_executor
) -> JsonDict:
    backend = str(arguments.get("backend") or "remote").lower()
    log_path = str(arguments["log_path"])
    lines = int(arguments.get("lines") or 80)
    if backend == "local":
        return local_log_tail(log_path, lines)
    result = remote_tail_file(
        {
            "target": arguments.get("target"),
            "remote_root": arguments.get("remote_root"),
            "path": log_path,
            "lines": lines,
            "timeout_seconds": arguments.get("timeout_seconds") or 60,
        },
        process_executor=process_executor,
        remote_executor=remote_executor,
    )
    result["backend"] = backend
    return result


def _cancel_directory(workdir: str) -> bool:
    return (workdir.startswith("/") and bool(workdir.rstrip("/"))
            and ".." not in workdir.split("/") and not re.search(r"[\r\n\0]", workdir))


def guarded_scancel(args: list[str], workdir: str) -> str | None:
    """Check each exact allocation and physical directory in the same SSH request."""
    from chem_compute_ops.project_task_actions import cancellation_scope_guard

    options, jobs = [], []
    for arg in args:
        if re.fullmatch(r"[1-9][0-9]{0,19}(?:_(?:0|[1-9][0-9]{0,19}))?", arg):
            jobs.append(arg)
        elif re.fullmatch(r"--(?:user|name|state|partition|signal)=[\w.-]+", arg):
            options.append(arg)
        elif arg != "--":
            return None
    if not jobs or len(set(jobs)) != len(jobs) or not _cancel_directory(workdir):
        return None
    lines = [
        "set -eu", "unset SLURM_CLUSTERS", "export LC_ALL=C",
        f"directory={quote_linux(workdir.rstrip('/'))}",
        'test -d "$directory" && test "$(readlink -f -- "$directory")" = "$directory" '
        '|| { echo CANCEL_DIRECTORY_UNCONFIRMED >&2; exit 65; }',
        'owner=$(id -un)',
    ]
    for job in jobs:
        lines.extend([
            f"job={quote_linux(job)}",
            'actual=$(squeue --local --noheader --array --jobs="$job" --format="%i|%u|%Z")',
            'test "$actual" = "$job|$owner|$directory" '
            '|| { echo JOB_OWNER_OR_WORKDIR_MISMATCH >&2; exit 65; }',
            *cancellation_scope_guard(job),
        ])
    for opt in options:
        if opt.startswith("--user="):
            lines.append(f'test "$owner" = {quote_linux(opt.split("=", 1)[1])} || exit 65')
    filters = [opt for opt in options if not opt.startswith("--user=")]
    lines.append('scancel --user="$owner" ' + quote_linux_args([*filters, "--", *jobs]))
    return "\n".join(lines)


# OpenPBS v23.06.06 src/cmds/qstat.c emits Jobs keyed by the full ID, a
# Variable_List object and ctime in the server client's local time. Preserve
# the original ctime spelling and never return the job environment to MCP.
_PBS_CANCEL = """\
import json, os, pwd, subprocess, sys

def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError()
    return obj

def matches(job, directory, created):
    if not os.path.isdir(directory) or os.path.realpath(directory) != directory:
        return False
    probe = subprocess.run(["qstat", "-f", "-F", "json", job], stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, check=True)
    jobs = json.loads(probe.stdout, object_pairs_hook=unique)["Jobs"]
    if list(jobs) != [job]:
        return False
    row = jobs[job]
    user, _, host = row["Job_Owner"].partition("@")
    return (host and user == pwd.getpwuid(os.geteuid()).pw_name
            and row["Variable_List"]["PBS_O_WORKDIR"] == directory
            and row["ctime"] == created and row["job_state"] in {"Q", "H", "W", "R", "S"})

try:
    confirmed = matches(*sys.argv[1:])
except (KeyError, ValueError, AttributeError, TypeError, OSError, subprocess.SubprocessError):
    confirmed = False
if not confirmed:
    print("PBS_CANCEL_IDENTITY_UNCONFIRMED", file=sys.stderr)
    sys.exit(65)
os.execlp("qdel", "qdel", sys.argv[1])
"""


def guarded_qdel(args: list[str], workdir: str, created: str) -> str | None:
    if (
        len(args) != 1
        or not re.fullmatch(r"[1-9][0-9]{0,19}(?:\.[A-Za-z0-9_-]+)+", args[0])
        or not _cancel_directory(workdir)
        or not re.fullmatch(r"[A-Za-z]{3} [A-Za-z]{3} [ 0-9][0-9] \d\d:\d\d:\d\d \d{4}", created)
    ):
        return None
    return quote_linux_args(["python3", "-I", "-c", _PBS_CANCEL, args[0], workdir, created])


def _cancel_result(result: JsonDict, jobs: list[str], scheduler_command: str, target: str) -> JsonDict:
    """A successful cancel request does not establish the allocation's terminal state."""
    if not isinstance(result, dict):
        result = {"status": "unknown", "blockers": ["cancel_receipt_missing"]}
    if result.get("status") == "BLOCK" and result.get("remote_scheduler_mutation_executed") is False:
        return result
    markers = {"PBS_CANCEL_IDENTITY_UNCONFIRMED"} if scheduler_command == "qdel" else {
        "CANCEL_DIRECTORY_UNCONFIRMED", "JOB_OWNER_OR_WORKDIR_MISMATCH",
        "SCHEDULER_ALLOCATION_UNCONFIRMED", "FEDERATED_CANCEL_SCOPE_UNVERIFIED",
    }
    stderr = str(result.get("stderr") or "")
    if (
        result.get("status") == "failed" and type(result.get("exit_code")) is int
        and result["exit_code"] == 65 and stderr.strip() in markers
        and scheduler_transport_matches(result, target)
        and not any(result.get(k) for k in (
            "stdout", "stdout_truncated", "stderr_truncated", "timed_out", "failure_class",
            "scheduler_request_sent", "scheduler_accepted", "remote_scheduler_mutation_executed",
        ))
    ):
        return {**result, "status": "BLOCK", "blockers": ["scheduler_cancel_identity_unverified"],
                "remote_scheduler_mutation_executed": False}
    response = {**result, "scheduler_terminal_confirmed": False, "retry_permitted": False, "next_action": "reconcile"}
    if (
        complete_remote_receipt(result, require_exit_code=False)
        and scheduler_transport_matches(result, target)
        and all(result.get(k, True) is True for k in (
            "scheduler_request_sent", "scheduler_accepted", "remote_scheduler_mutation_executed",
        ))
        and all(k not in result or [str(result[k])] == jobs for k in ("job_id", "scheduler_job_id"))
        and ("job_ids" not in result or (
            isinstance(result["job_ids"], list) and sorted(map(str, result["job_ids"])) == sorted(jobs)
        ))
        and not re.search(r"^\s*(?:scancel|qdel):\s*(?!warning\b)\S", stderr, re.I | re.M)
    ):
        if "exit_code" in result:
            return response
        # Keep the legacy process status without confirming receipt of the request.
        return {**response, "remote_scheduler_mutation_executed": None, "blockers": ["cancel_exit_code_missing"]}
    return {**response, "status": "unknown", "remote_scheduler_mutation_executed": None,
            "blockers": result.get("blockers") or ["cancel_receipt_unconfirmed"]}


def remote_scheduler(arguments: JsonDict, *, process_executor, remote_executor) -> JsonDict:
    scheduler_command = str(arguments["scheduler_command"])
    if scheduler_command in ENGINE_SPECIFIC_SCHEDULER_SUBMIT_COMMANDS:
        return engine_specific_submit_required(
            entrypoint="remote_scheduler",
            requested_command=scheduler_command,
        )
    allowed = {
        "squeue",
        "sstat",
        "sinfo",
        "sacct",
        "scontrol",
        "scancel",
        "qstat",
        "qdel",
        "pbsnodes",
    }
    if scheduler_command not in allowed:
        return {
            "status": "BLOCK",
            "failure_class": "unsupported_scheduler_command",
            "scheduler_command": scheduler_command,
            "blockers": ["unsupported_scheduler_command"],
            "supported_commands": sorted(allowed | ENGINE_SPECIFIC_SCHEDULER_SUBMIT_COMMANDS),
            "message": f"unsupported scheduler command: {scheduler_command}",
            "remote_scheduler_mutation_executed": False,
            "side_effect_level": "P0_readonly",
        }
    args = [str(arg) for arg in arguments.get("args") or []]
    if scheduler_command == "scontrol" and (
        not args
        or args[0].lower() != "show"
        or any(item.lower() in {"update", "requeue", "hold", "release", "notify"} for item in args)
    ):
        return {
            "status": "BLOCK",
            "failure_class": "unsupported_scheduler_query",
            "scheduler_command": scheduler_command,
            "blockers": ["scontrol_read_only_show_required"],
            "message": "Only scontrol show queries are available through remote_scheduler.",
            "remote_scheduler_mutation_executed": False,
            "side_effect_level": "P0_readonly",
        }
    if scheduler_command == "sstat":
        job_id, error = _remote_scheduler_sstat_job_id(args)
        if error:
            return {
                "status": "BLOCK",
                "failure_class": "invalid_sstat_request",
                "scheduler_command": scheduler_command,
                "blockers": [error],
                "message": "sstat requires one validated Slurm job or step ID",
                "remote_scheduler_mutation_executed": False,
                "side_effect_level": "P0_readonly",
            }
        args = [
            "--noheader",
            "--parsable2",
            f"--jobs={job_id}",
            "--format=JobID,AllocCPUS,MaxRSS,AveRSS,AveCPU",
        ]
    mutation_commands = {"scancel", "qdel"}
    side_effect_level = (
        "P4_scheduler_mutation" if scheduler_command in mutation_commands else "P3_remote_probe"
    )
    target = normalize_remote_target(optional_string(arguments.get("target")))
    timeout_seconds = int(arguments.get("timeout_seconds") or 120)
    if scheduler_command in mutation_commands:
        workdir = optional_string(arguments.get("workdir"))
        pbs_identity = {}
        if scheduler_command == "qdel":
            created = optional_string(arguments.get("pbs_ctime")) or ""
            pbs_command = guarded_qdel(args, workdir or "", created)
            if not pbs_command:
                return {"status": "BLOCK", "blockers": ["exact_pbs_job_id_workdir_and_ctime_required"],
                        "remote_scheduler_mutation_executed": False}
            pbs_identity["pbs_ctime"] = created
        expected_artifacts = [str(item) for item in arguments.get("expected_outputs") or []]
        resources = dict(arguments.get("resources") or {})
        remote_paths = [workdir] if workdir else []
        candidate = canonical_remote_mutation_command(
            "remote_scheduler",
            scheduler_command=scheduler_command,
            args=args,
            workdir=workdir,
            **pbs_identity,
            timeout_seconds=timeout_seconds,
            resources=resources,
            expected_artifacts=expected_artifacts,
        )
        block, _authorization = admit_remote_mutation(
            arguments,
            action=f"remote_scheduler:{scheduler_command}",
            command_candidate=candidate,
            target=target,
            remote_paths=remote_paths,
            timeout_seconds=timeout_seconds,
            expected_artifacts=expected_artifacts,
            side_effect_level=side_effect_level,
        )
        if block:
            return block
    def execute(command_args: list[str]) -> JsonDict:
        command = quote_linux_args([scheduler_command, *command_args])
        if scheduler_command == "scancel":
            guarded = guarded_scancel(command_args, workdir or "")
            if not guarded:
                return {"status": "BLOCK", "blockers": ["exact_slurm_job_ids_and_workdir_required"],
                        "remote_scheduler_mutation_executed": False}
            command = guarded
        elif scheduler_command == "qdel":
            command = pbs_command
        return remote_executor(
            target=target,
            remote_command=command,
            timeout_seconds=timeout_seconds,
            expected_outputs=[],
            tool_id=scheduler_command,
            side_effect_level=side_effect_level,
        )

    if scheduler_command in mutation_commands:
        try:
            result = execute(args)
        except (OSError, subprocess.SubprocessError, UnicodeError) as error:
            result = {"status": "unknown", "failure_class": type(error).__name__}
        return _cancel_result(result, [a for a in args if not a.startswith("-")], scheduler_command, target)
    result = execute(args)
    if scheduler_command != "sstat":
        return result
    has_alloc_cpus = not (
        result.get("exit_code") == 1
        and re.search(r'invalid field requested:\s*["\']?AllocCPUS\b', str(result.get("stderr") or ""), re.I)
    )
    if not has_alloc_cpus:
        result = execute([*args[:-1], "--format=JobID,MaxRSS,AveRSS,AveCPU"])
    return _structure_sstat_result(result, requested_job_id=job_id, has_alloc_cpus=has_alloc_cpus)


def _remote_scheduler_sstat_job_id(args: list[str]) -> tuple[str | None, str | None]:
    """Accept a single Slurm ID and harmless output-format flags only."""
    job_ids: list[str] = []
    allowed_fields = {"JobID", "AllocCPUS", "MaxRSS", "AveRSS", "AveCPU"}
    index = 0
    while index < len(args):
        item = args[index]
        if item in {"-j", "--jobs"}:
            index += 1
            if index >= len(args):
                return None, "sstat_job_id_missing"
            job_ids.append(args[index])
        elif item.startswith("--jobs="):
            job_ids.append(item.partition("=")[2])
        elif item in {"-n", "--noheader", "-P", "--parsable2"}:
            pass
        elif item.startswith("--format="):
            fields = item.partition("=")[2].split(",")
            if not fields or any(field not in allowed_fields for field in fields):
                return None, "sstat_format_not_supported"
        elif item == "--format":
            index += 1
            if index >= len(args) or any(
                field not in allowed_fields for field in args[index].split(",")
            ):
                return None, "sstat_format_not_supported"
        else:
            job_ids.append(item)
        index += 1
    if len(job_ids) != 1:
        return None, "sstat_requires_exactly_one_job_id"
    job_id = job_ids[0]
    if not re.fullmatch(r"[0-9]+(?:_[0-9]+)?(?:\.(?:[0-9]+|batch|extern|interactive))?(?:\+[0-9]+)?", job_id):
        return None, "sstat_job_id_invalid"
    return job_id, None


def _structure_sstat_result(result: JsonDict, *, requested_job_id: str, has_alloc_cpus: bool) -> JsonDict:
    from datetime import UTC, datetime

    observed_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    stdout = str(result.get("stdout") or "")
    rows: list[JsonDict] = []
    for line in stdout.splitlines():
        # Keep empty trailing fields: Slurm may leave a metric unavailable while
        # still returning the complete parsable2 row.
        fields = line.strip().split("|")
        if not has_alloc_cpus and len(fields) == 4:
            fields.insert(1, "")
        if len(fields) != 5:
            continue
        job_step_id, alloc_cpus, max_rss, ave_rss, ave_cpu = fields
        metrics: JsonDict = {}
        cpu_match = re.fullmatch(r"[0-9]+", alloc_cpus.strip())
        metrics["alloc_cpus"] = {
            "raw_value": alloc_cpus,
            "value": int(alloc_cpus) if cpu_match else None,
            "unit": "CPU",
            "status": "available" if cpu_match else "missing",
        }
        for name, raw in (("max_rss", max_rss), ("ave_rss", ave_rss)):
            memory_match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)([KMGT]?)", raw.strip())
            metrics[name] = {
                "raw_value": raw,
                "value": float(memory_match.group(1)) if memory_match else None,
                "unit": memory_match.group(2) if memory_match else None,
                "status": "available" if memory_match else "missing",
            }
        metrics["ave_cpu"] = {
            "raw_value": ave_cpu,
            "value": ave_cpu or None,
            "unit": "Slurm elapsed CPU time",
            "status": "available" if ave_cpu.strip() else "missing",
        }
        rows.append({"job_step_id": job_step_id, "metrics": metrics})
    missing = [
        f"{row['job_step_id']}:{name}"
        for row in rows
        for name, metric in row["metrics"].items()
        if metric["status"] == "missing"
    ]
    usage_status = "available" if rows and not missing else "partial" if rows else "no_statistics"
    return {
        **result,
        "requested_job_id": requested_job_id,
        "statistics_source": "Slurm sstat",
        "observed_at": observed_at,
        "usage_status": usage_status,
        "job_steps": rows,
        "missing_metrics": missing,
        "metric_semantics": {
            "alloc_cpus": "allocated CPUs for the reported Slurm step",
            "max_rss": "step maximum resident memory; Slurm memory unit is preserved",
            "ave_rss": "step average resident memory; Slurm memory unit is preserved",
            "ave_cpu": "step average CPU time string as reported by Slurm",
            "not_node_capacity_or_requested_memory": True,
        },
    }


def remote_tail_file(arguments: JsonDict, *, process_executor, remote_executor) -> JsonDict:
    if "path" not in arguments:
        if "paths" in arguments:
            return {
                "status": "BLOCK",
                "failure_class": "schema_error",
                "blockers": ["remote_tail_file_requires_path_not_paths"],
                "message": "remote_tail_file requires path, not paths",
            }
        return {
            "status": "BLOCK",
            "failure_class": "schema_error",
            "blockers": ["remote_tail_file_path_required"],
            "message": "remote_tail_file requires path",
        }
    lines = int(arguments.get("lines") or 200)
    path = str(arguments["path"])
    missing_policy = TransportMissingPolicy(
        str(arguments.get("missing_policy") or TransportMissingPolicy.REQUIRED)
    )
    target = normalize_remote_target(optional_string(arguments.get("target")))
    explicit_root = optional_string(arguments.get("remote_root"))
    configured_root, root_error = remote_project_root_for_target(
        target, fallback_root=REMOTE_PROJECT_ROOT
    )
    remote_root = explicit_root or configured_root or ""
    if explicit_root:
        root_error = None
    observed_at = datetime.now(UTC)

    def finalize(
        payload: JsonDict,
        observation: TransportPathObservation,
        *,
        limitations: tuple[str, ...] = (),
    ) -> JsonDict:
        client_workdir = str(
            payload.get("client_workdir") or payload.get("workdir") or PROJECT_ROOT
        )
        payload.pop("workdir", None)
        payload["observed_at"] = observed_at.isoformat().replace("+00:00", "Z")
        return project_transport_receipt(
            payload,
            operation=TransportOperation.TAIL_READ,
            execution_location=TransportExecutionLocation.REMOTE_TARGET,
            transport=TransportKind.SSH_COMMAND,
            target=target,
            client_workdir=client_workdir,
            observations=(observation,),
            observed_at=observed_at,
            limitations=limitations,
        )

    if missing_policy == TransportMissingPolicy.NOT_APPLICABLE:
        observation = TransportPathObservation(
            logical_name="remote_tail_file",
            path_domain=TransportPathDomain.NOT_APPLICABLE,
            requested_path=None,
            resolved_path=None,
            missing_policy=TransportMissingPolicy.NOT_APPLICABLE,
            status=TransportPathStatus.NOT_APPLICABLE,
            exists=None,
        )
        return finalize(
            {
                "status": "not_applicable",
                "failure_class": None,
                "path": path,
                "resolved_path": None,
                "exists": None,
                "missing_policy": missing_policy.value,
                "exit_code": None,
                "stdout": "",
                "stderr": "",
                "can_promote_to_success": False,
            },
            observation,
            limitations=("transport_not_invoked_missing_policy_not_applicable",),
        )

    blocker = root_error or remote_read_path_blocker(path, remote_root=remote_root)
    if not blocker and is_remote_sensitive_content_name(path):
        blocker = "remote_sensitive_content_forbidden"
    if blocker:
        observation = TransportPathObservation(
            logical_name="remote_tail_file",
            path_domain=TransportPathDomain.REMOTE_POSIX,
            requested_path=path,
            resolved_path=None,
            missing_policy=missing_policy,
            status=TransportPathStatus.FAILED,
            exists=None,
            error=TransportObservationError(
                failure_class=blocker,
                message="remote path was rejected before transport",
                retryable=False,
            ),
        )
        return finalize(
            {
                "status": "BLOCK",
                "failure_class": "remote_read_policy",
                "blockers": [blocker],
                "path": path,
                "resolved_path": None,
                "exists": None,
                "missing_policy": missing_policy.value,
                "stdout": "",
                "stderr": "",
                "can_promote_to_success": False,
            },
            observation,
            limitations=("transport_not_invoked_local_policy_block",),
        )
    result = remote_executor(
        target=target,
        remote_command=build_guarded_remote_tail_command(
            path=path, lines=lines, remote_root=remote_root
        ),
        timeout_seconds=int(arguments.get("timeout_seconds") or 120),
        expected_outputs=[],
        tool_id="tail",
        side_effect_level="P3_remote_read",
        observed_at=observed_at,
    )
    marker, cleaned_stderr = extract_remote_path_probe_marker(str(result.get("stderr") or ""))
    payload = {
        **result,
        "path": path,
        "resolved_path": None,
        "exists": None,
        "missing_policy": missing_policy.value,
        "stderr": cleaned_stderr,
        "can_promote_to_success": False,
    }
    if marker is None:
        failure_class = str(result.get("failure_class") or "remote_path_probe_protocol_error")
        if str(result.get("status") or "").lower() in {"completed", "ok"}:
            payload["status"] = "failed"
            payload["failure_class"] = failure_class
        observation = TransportPathObservation(
            logical_name="remote_tail_file",
            path_domain=TransportPathDomain.REMOTE_POSIX,
            requested_path=path,
            resolved_path=None,
            missing_policy=missing_policy,
            status=TransportPathStatus.FAILED,
            exists=None,
            error=TransportObservationError(
                failure_class=failure_class,
                message="remote tail transport did not return a valid path observation",
                retryable=failure_class in {"launch_error", "timeout"},
            ),
        )
    elif marker.status == TransportPathStatus.OBSERVED:
        payload["resolved_path"] = marker.resolved_path
        payload["exists"] = True
        observation = TransportPathObservation(
            logical_name="remote_tail_file",
            path_domain=TransportPathDomain.REMOTE_POSIX,
            requested_path=path,
            resolved_path=marker.resolved_path,
            missing_policy=missing_policy,
            status=TransportPathStatus.OBSERVED,
            exists=True,
        )
    elif marker.status == TransportPathStatus.MISSING:
        payload["exists"] = False
        observation = TransportPathObservation(
            logical_name="remote_tail_file",
            path_domain=TransportPathDomain.REMOTE_POSIX,
            requested_path=path,
            resolved_path=None,
            missing_policy=missing_policy,
            status=TransportPathStatus.MISSING,
            exists=False,
        )
        if missing_policy == TransportMissingPolicy.REQUIRED:
            payload["status"] = "BLOCK"
            payload["failure_class"] = "remote_required_file_missing"
            payload["blockers"] = ["remote_required_file_missing"]
        else:
            payload["status"] = "completed"
            payload["failure_class"] = None
            payload.pop("blockers", None)
    else:
        failure_class = marker.failure_class or "remote_path_probe_protocol_error"
        observation = TransportPathObservation(
            logical_name="remote_tail_file",
            path_domain=TransportPathDomain.REMOTE_POSIX,
            requested_path=path,
            resolved_path=None,
            missing_policy=missing_policy,
            status=TransportPathStatus.FAILED,
            exists=None,
            error=TransportObservationError(
                failure_class=failure_class,
                message="remote path observation failed before content was read",
                retryable=False,
            ),
        )
        if failure_class == "remote_path_root_escape":
            payload["status"] = "BLOCK"
            payload["failure_class"] = "remote_read_policy"
            payload["blockers"] = [failure_class]
        else:
            payload["status"] = "failed"
            payload["failure_class"] = failure_class
            payload.pop("blockers", None)
    return finalize(payload, observation)
