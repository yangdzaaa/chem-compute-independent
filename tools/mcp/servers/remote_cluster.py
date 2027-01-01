from __future__ import annotations

import posixpath
import re
import stat
from collections import Counter
from datetime import UTC, datetime
from heapq import nsmallest
from pathlib import Path
from time import monotonic

from chem_compute_core.slurm_queue import SLURM_TERMINAL_STATES, normalize_scheduler_workdir
from chem_compute_core.transport_observation import (
    TransportExecutionLocation,
    TransportKind,
    TransportMissingPolicy,
    TransportObservationError,
    TransportOperation,
    TransportPathDomain,
    TransportPathObservation,
    TransportPathStatus,
    TransportReceiptStatus,
)
from chem_compute_ops.remote_observation import (
    SLURM_ACCOUNTING_UNAVAILABLE,
    SLURM_ALLOCATION_MISMATCH,
    SLURM_DETAIL_COLUMNS,
    allocation_conflicts,
    annotate_slurm_exits,
    complete_remote_receipt,
    controller_job_evicted,
    matching_scontrol_jobs,
    run_observation,
    slurm_accounting_unavailable,
    terminal_accounting,
)
from chem_compute_ops.remote_observation import compact_process_result as compact_process_result
from chem_compute_ops.remote_observation import parse_sacct_jobs as parse_sacct_jobs
from chem_compute_ops.remote_observation import parse_scontrol_jobs as parse_scontrol_jobs
from chem_compute_ops.remote_observation import remote_text_or_fixture as _read_remote_text
from chem_mcp_shared import (
    PROJECT_ROOT,
    REMOTE_DEFAULT_TARGET,
    REMOTE_PROJECT_ROOT,
    JsonDict,
    known_remote_targets,
    normalize_remote_target,
    optional_string,
    project_transport_receipt,
    quote_linux,
    quote_linux_args,
    remote_project_root_for_target,
    remote_read_path_blocker,
    run_remote_process,
    run_remote_snapshot_process,
)

from servers.remote_monitor_snapshot import (
    DEFAULT_MONITOR_LINES,
)
from servers.remote_monitor_snapshot import (
    parse_remote_vasp_monitor_frames as parse_remote_vasp_monitor_frames,
)
from servers.remote_monitor_snapshot import (
    remote_vasp_monitor_snapshot as remote_vasp_monitor_snapshot,
)

REMOTE_BACKENDS = {"local", "remote"}


def resolve_remote_backend(arguments: JsonDict) -> tuple[str | None, JsonDict | None]:
    if "backend" not in arguments:
        return "remote", None
    backend = arguments.get("backend")
    if isinstance(backend, str) and backend in REMOTE_BACKENDS:
        return backend, None
    return None, {
        "status": "BLOCK",
        "failure_class": "backend_invalid",
        "blockers": ["backend_must_be_local_or_remote"],
        "backend": backend if isinstance(backend, str) else None,
        "side_effects_executed": False,
        "can_promote_to_success": False,
    }


def _queue_and_accounting_command(ids: list[str], fields: str, timeout: int) -> str:
    from servers.remote_monitor_snapshot import _framed_script

    # A single scoped SSH command. The remote side sends one accounting request
    # for absent IDs only. A partial or malformed queue must never certify absence.
    script = _framed_script([
        'owner=$(id -un) || exit 1',
        'export TZ=UTC0 SLURM_TIME_FORMAT=standard',
        'emit_monitor_frame queue "" queue_read_failed squeue -u "$owner" --array -h -o ' + fields,
        'if [[ "$status" == observed ]]; then',
        "  absent=$(awk -F'|' -v ids=" + quote_linux(",".join(ids)) + r""" '
          NF && (NF!=10 || $1 !~ /^[0-9]+(_[0-9]+)?$/ || !$5 || !$9 || seen[$1]++) {bad=1; exit}
          END {
            if (bad) exit
            n=split(ids,a,",")
            for(i=1;i<=n;i++) if(!(a[i] in seen)) {printf "%s%s",sep,a[i]; sep=","}
          }' <<< "$payload")
  if [[ -n "$absent" ]]; then
    emit_monitor_frame sacct absent accounting_read_failed sacct -u "$owner" -j "$absent" \
      """ + SLURM_DETAIL_COLUMNS + r""" --units=M -P
  fi
fi""",
    ], timeout, timeout)
    return "bash -c " + quote_linux(script)


def _normalize_allocation_directory(job: JsonDict) -> bool:
    """Preserve the source spelling. Missing paths differ from ambiguous paths."""
    raw = job.get("WorkDir")
    if not raw:
        return True
    path = normalize_scheduler_workdir(raw)
    if not path.startswith("/"):
        return False
    if raw != path:
        job.update(WorkDirRaw=raw, WorkDir=path)
    return True


def _terminal_allocations(payload: str, wanted: set[str]) -> JsonDict:
    """Use a unique dated allocation, never a job step, partial row or ambiguous ID."""
    lines = payload.splitlines()
    columns = lines[0].split("|") if lines else []
    required = {"JobID", "JobName", "State", "ExitCode", "NodeList", "WorkDir", "Start", "Submit"}
    if not required.issubset(columns) or columns[0] != "JobID" or len(columns) != len(set(columns)):
        return {}
    if any(line.count("|") != lines[0].count("|") for line in lines):
        return {}
    conflicts = set()
    if "JobIDRaw" in columns:
        index = columns.index("JobIDRaw")
        for line in lines[1:]:
            fields = line.split("|")
            if fields[0] in wanted and fields[0].isdecimal() and fields[index] != fields[0]:
                conflicts.add(fields[0])
    seen = set()
    confirmed = {}
    for row in parse_sacct_jobs(payload):
        job = row["JobId"]
        if job not in wanted or job in conflicts:
            continue
        if job in seen:
            confirmed.pop(job, None)
            continue
        seen.add(job)
        if (_normalize_allocation_directory(row) and terminal_accounting(row)
                and not allocation_conflicts({"JobId": job}, row)):
            confirmed[job] = row
    return confirmed


_QUEUE_CLOCK = "__CHEM_QUEUE_UTC__"


def _queue_site_time(stdout: str) -> tuple[str, datetime | None]:
    """Use the site clock for %V; the client clock may differ by minutes."""
    if not stdout.startswith(_QUEUE_CLOCK):
        return stdout, None
    header, _, payload = stdout.partition("\n")
    try:
        stamp = datetime.strptime(header.strip(), _QUEUE_CLOCK + "%Y-%m-%dT%H:%M:%S")
    except ValueError:
        return payload, None
    return payload, stamp.replace(tzinfo=UTC)


def _expected_job_summary(
    expected: JsonDict, verified: list[JsonDict], observed_at: dict[str, datetime],
) -> JsonDict:
    """Only directory-bound observations can contribute to this cohort."""
    counts = dict(running=0, pending=0, awaiting_review=0, other=0,
                  unobserved=len(expected) - len(verified))
    waits = []
    unknown = []
    for job in verified:
        state = job["state"].upper()
        if state in {"RUNNING", "R"}:
            counts["running"] += 1
        elif state in {"PENDING", "PD"}:
            counts["pending"] += 1
            # %M is elapsed runtime, not pending time. Old snapshots lack %V.
            observed = observed_at.get(job["job_id"])
            if observed is not None:
                job["wait_observed_utc"] = observed.isoformat()
            try:
                submitted = datetime.strptime(job["submitted_utc"], "%Y-%m-%dT%H:%M:%S")
            except (KeyError, ValueError):
                submitted = None
            if observed is None or submitted is None:
                unknown.append(job["job_id"])
                continue
            # Rechecking other missing IDs may consume the rest of the budget.
            # Don't extend this job's wait beyond the read that saw it pending.
            seconds = int((observed - submitted.replace(tzinfo=UTC)).total_seconds())
            if seconds >= 0:
                job["open_wait_s"] = seconds
                waits.append(seconds)
            else:
                unknown.append(job["job_id"])
        elif state in SLURM_TERMINAL_STATES:
            counts["awaiting_review"] += 1
        else:
            counts["other"] += 1
    latest = max(observed_at.values(), default=None)
    return dict(**counts, observed_at=latest.isoformat() if latest else None,
                open_wait_s=sum(waits) if waits else None,
                open_wait_unknown=len(unknown), open_wait_unknown_job_ids=sorted(unknown))


def remote_slurm_queue(arguments: JsonDict) -> JsonDict:
    project_filter = optional_string(arguments.get("project_filter"))
    engine = optional_string(arguments.get("engine"))
    job_name_prefix = optional_string(arguments.get("job_name_prefix"))
    workdir_prefix = optional_string(arguments.get("workdir_prefix"))
    if workdir_prefix and not normalize_scheduler_workdir(workdir_prefix).startswith("/"):
        return {"status": "BLOCK", "blockers": ["invalid_workdir_prefix"], "jobs": [],
                "completeness": "unknown", "can_promote_to_success": False}
    user = optional_string(arguments.get("user"))
    if user and re.fullmatch(r"[A-Za-z0-9_.][A-Za-z0-9_.-]{0,63}", user) is None:
        return {
            "status": "BLOCK",
            "failure_class": "slurm_user_filter_invalid",
            "blockers": ["user_must_be_a_single_slurm_account_name"],
            "target": optional_string(arguments.get("target")) or REMOTE_DEFAULT_TARGET,
            "filters": {"user": user},
            "jobs": [],
            "can_promote_to_success": False,
        }
    states = {str(state).upper() for state in arguments.get("states") or []}
    user_filter = f"-u {quote_linux(user)} " if user else ""
    if arguments.get("own_jobs_only") is True:
        if user:
            return {"status":"BLOCK","blockers":["conflicting_queue_user_filters"],"jobs":[]}
        user_filter = '-u "$(id -un)" '
    expected = dict(arguments.get("expected_jobs") or {})
    if any(not re.fullmatch(r"\d+(?:[_+]\d+)?", key) for key in expected):
        return {"status": "BLOCK", "blockers": ["invalid_expected_job_id"], "jobs": []}
    fields = "'%i|%P|%j|%u|%T|%M|%D|%R|%Z|%E'"
    query = f"squeue {user_filter}"
    if expected:
        # Expand array elements and keep the observation in UTC. The tagged
        # extension cannot be mistaken for a positional dependency field.
        fields = fields[:-1] + "|submitted:%V'"
        query = (f"date -u '+{_QUEUE_CLOCK}%Y-%m-%dT%H:%M:%S' || :; "
                 "TZ=UTC0 SLURM_TIME_FORMAT=standard " + query + "--local --array ")
    command = f"{query}-h -o {fields}"
    account_ids = arguments.get("accounting_job_ids")
    targeted = arguments.get("expected_jobs_only") is True
    if targeted:
        # A follow-up on an incomplete wait clock must not rescan the queue.
        if not 1 <= len(expected) <= 128 or len(",".join(expected)) > 16000 or account_ids is not None:
            return {"status": "BLOCK", "blockers": ["invalid_expected_jobs_only_scope"], "jobs": []}
        command = f"{query}--jobs={','.join(expected)} -h -o {fields}"
    if account_ids is not None:
        if (
            arguments.get("own_jobs_only") is not True or expected
            or not 1 <= len(account_ids) <= 2048
            or any(not re.fullmatch(r"[0-9]+(?:_[0-9]+)?", j) for j in account_ids)
            or len(",".join(account_ids)) > 16000
        ):
            return {"status": "BLOCK", "blockers": ["invalid_accounting_job_scope"], "jobs": []}
        command = _queue_and_accounting_command(
            account_ids, fields, int(arguments.get("timeout_seconds") or 60)
        )
    budget = arguments.get("timeout_seconds") or 60
    deadline = monotonic() + budget
    stdout, execution = remote_text_or_fixture(
        {**arguments, "_read_deadline": deadline},
        command,
        tool_id="squeue",
        side_effect_level="P3_remote_probe",
        preserve_stdout=True,
    )
    accounting = {}
    if account_ids and execution.get("status") != "fixture":
        from servers.remote_monitor_snapshot import MonitorFrameDecodeError

        try:
            frames = parse_remote_vasp_monitor_frames(stdout)
        except MonitorFrameDecodeError as exc:
            frames = exc.frames
            execution["stdout_truncated"] = True
        stdout = ""
        if frames and frames[0]["source"] == "queue" and frames[0]["status"] == "observed":
            stdout = frames[0]["payload"]
            if len(frames) == 2 and frames[1]["source"] == "sacct" and frames[1]["status"] == "observed":
                accounting = _terminal_allocations(frames[1]["payload"], set(account_ids))
        else:
            execution.update(status="failed", failure_class=execution.get("failure_class") or "queue_read_failed")
        execution["command_preview"] = "squeue (own jobs), sacct (absent requested IDs)"
    stdout, observed = _queue_site_time(stdout) if expected else (stdout, None)
    raw_lines = [line for line in stdout.splitlines() if line.strip()]
    jobs, parse_failures = parse_squeue_rows_with_diagnostics(stdout)
    if targeted:
        jobs = [job for job in jobs if job["job_id"] in expected]
    observed_at = {j["job_id"]: observed for j in jobs if observed and j["job_id"] in expected}
    for row in jobs:
        accounting.pop(row["job_id"], None)
    rechecks = []
    unseen = sorted(expected.keys() - {j["job_id"] for j in jobs})
    execution_ok = complete_remote_receipt(execution, allow_fixture=True, require_exit_code=False)
    if not targeted and arguments.get("fixture_stdout") is None and execution_ok and execution.get("status") == "completed":
        for offset in range(0, len(unseen), 128):
            remaining = deadline - monotonic()
            if remaining <= 0:
                rechecks.append({"status": "not_run", "failure_class": "queue_deadline_exceeded"})
                break
            batch = unseen[offset:offset + 128]
            extra, receipt = remote_text_or_fixture(
                {**arguments, "timeout_seconds": remaining, "_read_deadline": deadline},
                f"{query}--jobs={','.join(batch)} -h -o {fields}",
                tool_id="squeue", side_effect_level="P3_remote_probe", preserve_stdout=True,
            )
            rechecks.append(receipt)
            if not complete_remote_receipt(receipt, require_exit_code=False):
                break
            extra, observed = _queue_site_time(extra)
            added, errors = parse_squeue_rows_with_diagnostics(extra)
            requested = set(batch)
            found = [j for j in added if j["job_id"] in requested]
            if observed:
                observed_at.update({j["job_id"]: observed for j in found})
            jobs.extend(found)
            parse_failures.extend(errors)
    raw_scheduler_stdout = arguments.get("scheduler_stdout")
    scheduler_jobs = (
        parse_squeue_rows(str(raw_scheduler_stdout))
        if raw_scheduler_stdout is not None
        else None
    )
    scheduler_match_count = arguments.get("scheduler_match_count")
    if scheduler_match_count is None and scheduler_jobs is not None:
        scheduler_match_count = len(scheduler_jobs)
    parsed_job_count = len(jobs)
    occurrences = Counter(job["job_id"] for job in jobs)
    if user:
        jobs = [job for job in jobs if str(job.get("user")) == user]
    if engine:
        jobs = [job for job in jobs if queue_job_matches_engine(job, engine)]
    if job_name_prefix:
        jobs = [
            job
            for job in jobs
            if str(job.get("name", "")).lower().startswith(job_name_prefix.lower())
        ]
    if workdir_prefix:
        prefix = normalize_scheduler_workdir(workdir_prefix)
        jobs = [
            job for job in jobs
            if prefix and (path := normalize_scheduler_workdir(job["workdir"]))
            and (path == prefix or path.startswith(prefix.rstrip("/") + "/"))
        ]
    if project_filter:
        needle = project_filter.lower()
        jobs = [
            job
            for job in jobs
            if needle in str(job.get("name", "")).lower()
            or needle in str(job.get("workdir", "")).lower()
        ]
    if states:
        jobs = [job for job in jobs if str(job.get("state", "")).upper() in states]
    seen = {j["job_id"]: j["workdir"] for j in jobs}
    missing = sorted(expected.keys() - seen.keys())
    ambiguous = {key for key in seen.keys() | expected.keys() if occurrences[key] > 1}
    mismatched = sorted(
        key for key in (expected.keys() & seen.keys()) - ambiguous
        if not (path := normalize_scheduler_workdir(seen[key]))
        or path != normalize_scheduler_workdir(expected[key])
    )
    incomplete = bool(missing or mismatched or ambiguous or (
        scheduler_match_count is not None and int(scheduler_match_count) != len(jobs)
    ))
    truncated = bool(execution.get("stdout_truncated"))
    if truncated:
        status = "partial"
    elif not execution_ok:
        status = classify_queue_transport_status(execution)
    elif scheduler_match_count is not None and int(scheduler_match_count) > 0 and not jobs:
        status = "scheduler_mismatch"
    elif incomplete:
        status = "partial"
    elif raw_lines and parsed_job_count == 0:
        status = "parse_empty"
    elif parse_failures:
        # A partially parsed scheduler response is not a complete queue
        # observation. Preserve the valid rows, but force callers to handle
        # the malformed rows explicitly instead of treating the list as
        # authoritative.
        status = "parse_warning"
    elif not jobs:
        status = "no_jobs"
    else:
        status = "ok"
    cohort = {}
    if expected:
        eligible = expected.keys() - ambiguous - set(mismatched)
        verified = [job for job in jobs if job["job_id"] in eligible] if execution_ok else []
        cohort["expected_job_summary"] = _expected_job_summary(expected, verified, observed_at)
    return {
        "status": status,
        "missing_job_ids": missing,
        "ambiguous_job_ids": sorted(ambiguous),
        **cohort,
        "workdir_mismatch_job_ids": mismatched,
        **({"terminal_allocations": accounting} if account_ids and status in {"ok", "no_jobs"} else {}),
        "rechecks": rechecks,
        "completeness": "partial" if truncated or parse_failures or incomplete else (
            "complete" if execution_ok and status != "scheduler_mismatch" else "unknown"
        ),
        "target": optional_string(arguments.get("target")) or REMOTE_DEFAULT_TARGET,
        "filters": {
            "project_filter": project_filter,
            "engine": engine,
            "job_name_prefix": job_name_prefix,
            "workdir_prefix": workdir_prefix,
            "user": user,
            "states": sorted(states),
        },
        "query": {
            "user": user,
            "target": optional_string(arguments.get("target")) or REMOTE_DEFAULT_TARGET,
            "raw_match_count": len(raw_lines),
            "parsed_job_count": parsed_job_count,
            "filtered_job_count": len(jobs),
            "parse_failure_count": len(parse_failures),
            "scheduler_match_count": (
                int(scheduler_match_count) if scheduler_match_count is not None else None
            ),
        },
        "parse_failures": parse_failures,
        "jobs": jobs,
        "execution": execution,
        "boundary": "parsed Slurm queue snapshot only",
        "can_promote_to_success": False,
    }


_GPU_FIELDS = (
    ("NodeList", 64), ("StateCompact", 16), ("CPUs", 12), ("CPUsState", 48),
    ("PartitionName", 64), ("Gres", 256), ("GresUsed", 512), ("Reason", 128),
)


_CPU_MARKER = "__CHEM_NODE_CPU__"


def node_cpu_command(sinfo_command: str) -> str:
    """Project CPU and configured memory in the existing controller round trip."""
    return (
        sinfo_command + " && { printf '\\n" + _CPU_MARKER + "\\n'; "
        "(set -o pipefail; scontrol show node -o | awk '"
        "{for(i=1;i<=NF;i++) if ($i ~ /^(NodeName|CPUAlloc|CPUTot|CPUEfctv|CoreSpecCount|"
        "CPUSpecList|ThreadsPerCore|RealMemory)=/) printf \"%s \",$i; print \"\"}') "
        "|| printf '__CPU_UNAVAILABLE__\\n'; }"
    )


def _specialized_cpu_count(text: str, total: int) -> int:
    end = -1
    count = 0
    for item in text.split(","):
        if not re.fullmatch(r"[0-9]+(?:-[0-9]+)?", item):
            raise ValueError
        first, _, last = item.partition("-")
        start, stop = int(first), int(last or first)
        if not end < start <= stop < total:
            raise ValueError
        count += stop - start + 1
        end = stop
    return count


def _effective_capacity(node: JsonDict, info: dict[str, str]) -> tuple[int, int]:
    total = int(info["CPUTot"])
    allocated, idle, other, observed = map(int, node["cpu_state"].split("/"))
    if (total <= 0 or int(node["cpus"]) != total or total != observed or min(allocated, idle, other) < 0
            or allocated + idle + other != total or allocated != int(info["CPUAlloc"])):
        raise ValueError
    if "CPUEfctv" in info:
        # Already excludes specialization. Never subtract CoreSpecCount twice.
        capacity = int(info["CPUEfctv"])
        if not 0 <= int(info.get("CoreSpecCount", "0")) <= total - capacity:
            raise ValueError
    else:
        threads = int(info["ThreadsPerCore"])
        if threads < 1:
            raise ValueError
        reserved = int(info["CoreSpecCount"]) * threads if "CoreSpecCount" in info else None
        if "CPUSpecList" in info:
            listed = _specialized_cpu_count(info["CPUSpecList"], total)
            if listed % threads or (reserved is not None and reserved != listed):
                raise ValueError
            reserved = listed
        if reserved is None:
            raise ValueError
        capacity = total - reserved
    if not allocated <= capacity <= total:
        raise ValueError
    if node["state"].lower() not in {"idle", "mix", "mixed"}:
        return capacity, 0
    return capacity, min(idle, capacity - allocated)


def _apply_node_capacity(nodes: list[JsonDict], control: str) -> None:
    records: dict[str, dict[str, str]] = {}
    if "__CPU_UNAVAILABLE__" not in control:
        for line in control.splitlines():
            fields = re.findall(r"(\w+)=(\S+)", line)
            info = dict(fields)
            name = info.get("NodeName")
            if name:
                records[name] = info if name not in records and len(info) == len(fields) else {}
    for node in nodes:
        try:
            capacity, idle = _effective_capacity(node, records[node["node"]])
        except (KeyError, ValueError):
            capacity = idle = None
        # RealMemory is an upper bound, independent of CPU specialization.
        # Older sites can expose 1 MiB despite ample OS-reported FreeMem.
        memory = records.get(node["node"], {}).get("RealMemory", "")
        node["slurm_real_memory_mib"] = int(memory) if re.fullmatch(r"[1-9][0-9]{0,14}", memory) else None
        node.update(effective_cpus=capacity, schedulable_idle_cpus=idle)


def is_shell_locale_warning(line: str) -> bool:
    return re.fullmatch(
        r"(?:/bin/)?(?:ba)?sh: warning: setlocale: LC_ALL: cannot change locale \([A-Za-z0-9_.-]+\)",
        line,
    ) is not None


def submission_node_snapshot_complete(payload: JsonDict) -> bool:
    """A command can exit successfully yet omit malformed partition rows."""
    if payload.get("parse_status") != "valid" or payload.get("parse_failures"):
        return False
    receipt = payload.get("execution") or {}
    if "execution" in payload and not complete_remote_receipt(receipt, allow_fixture=True):
        return False
    if payload.get("status") in {"ok", "no_nodes"}:
        return True
    # A login-shell locale diagnostic can accompany a complete snapshot.
    # Do not extend that exception to scheduler warnings.
    warnings = [line for item in payload.get("warnings") or [] for line in str(item).splitlines() if line.strip()]
    return (
        payload.get("status") == "warning" and bool(warnings)
        and receipt.get("status") == "completed"
        and all(is_shell_locale_warning(line.strip()) for line in warnings)
    )


def remote_node_status(arguments: JsonDict) -> JsonDict:
    requested_nodes = [str(node) for node in arguments.get("nodes") or []]
    dedupe = arguments.get("dedupe", True)
    full_node_only = bool(arguments.get("full_node_only"))
    # %E is a free-text reason, %R is the partition. Request both in one snapshot.
    command = "sinfo -h -N -o '%N|%t|%c|%C|%R|%E'"
    if arguments.get("include_gpu"):
        fields = "|,".join(f"{name}:{width}" for name, width in _GPU_FIELDS)
        command = f"sinfo -h -N -O '{fields}'"
    stdout, execution = remote_text_or_fixture(
        arguments,
        node_cpu_command(command),
        tool_id="sinfo",
        side_effect_level="P3_remote_probe",
        preserve_stdout=True,
    )
    if (execution.get("stdout_truncated") or execution.get("timed_out")
            or execution.get("status") not in {"fixture", "completed"} or execution.get("exit_code") not in (0, None)):
        stdout = stdout.partition("\n" + _CPU_MARKER + "\n")[0]
    nodes, parse_failures = parse_sinfo_rows_with_diagnostics(
        stdout, columns=None if arguments.get("fixture_stdout") is not None else (8 if arguments.get("include_gpu") else 6)
    )
    stdout = stdout.partition("\n" + _CPU_MARKER + "\n")[0]
    for node in nodes:
        node.setdefault("effective_cpus", None)
        node.setdefault("schedulable_idle_cpus", None)
    raw_node_count = len(nodes)
    partition_topology = parse_partition_topology(str(arguments.get("fixture_partition_stdout") or ""))
    if requested_nodes:
        wanted = set(requested_nodes)
        nodes = [node for node in nodes if str(node.get("node")) in wanted]
    if dedupe:
        nodes = dedupe_sinfo_nodes(nodes)
    apply_partition_topology(nodes, partition_topology)
    if full_node_only:
        eligible = {node["node"] for node in (nodes if dedupe else dedupe_sinfo_nodes(nodes))
                    if node_is_full_node_eligible(node)}
        nodes = [node for node in nodes if node["node"] in eligible]
    stderr = str(execution.get("stderr") or "").strip()
    raw_lines = [line for line in stdout.splitlines() if line.strip()]
    warnings = [
        line for line in raw_lines if line.lstrip().lower().startswith(("warning:", "sinfo:"))
    ]
    if execution.get("status") not in {"fixture", "completed"}:
        execution_status = (
            "command_error"
            if isinstance(execution.get("exit_code"), int) and execution["exit_code"] != 0
            else "transport_error"
        )
        status = classify_queue_transport_status(execution)
        stage = "execution"
    elif execution.get("stdout_truncated"):
        execution_status = "completed"
        status = "parse_warning"
        stage = "parse"
        warnings.append("sinfo_stdout_truncated")
    elif not raw_lines:
        execution_status = "completed"
        status = "parse_empty"
        stage = "parse"
    elif parse_failures and raw_node_count:
        execution_status = "completed"
        status = "parse_warning"
        stage = "parse"
    elif parse_failures:
        execution_status = "completed"
        status = "format_error"
        stage = "parse"
    elif warnings or stderr:
        execution_status = "completed"
        status = "warning"
        stage = "execution_warning"
    elif not nodes:
        execution_status = "completed"
        status = "no_nodes"
        stage = "filter"
    else:
        execution_status = "completed"
        status = "ok"
        stage = "complete"
    if execution.get("stdout_truncated"):
        parse_status = "partial"
    elif not raw_lines:
        parse_status = "empty"
    elif parse_failures and not raw_node_count:
        parse_status = "invalid"
    elif parse_failures:
        parse_status = "partial"
    else:
        parse_status = "valid"
    return {
        "status": status,
        "stage": stage,
        "execution_status": execution_status,
        "parse_status": parse_status,
        "target": optional_string(arguments.get("target")) or REMOTE_DEFAULT_TARGET,
        "nodes": nodes,
        "groups": group_nodes_by_cpu_count(nodes),
        "query": {
            "raw_line_count": len(raw_lines),
            "parsed_node_count": raw_node_count,
            "filtered_node_count": len(nodes),
            "parse_failure_count": len(parse_failures),
            "stderr_nonempty": bool(stderr),
        },
        "parse_failures": parse_failures,
        "warnings": warnings + ([stderr] if stderr else []),
        "execution": execution,
        "boundary": "parsed Slurm node snapshot only",
        "can_promote_to_success": False,
    }


def parse_partition_topology(stdout: str) -> dict[str, list[str]]:
    by_node: dict[str, list[str]] = {}
    for line in stdout.splitlines():
        partition_match = re.search(r"\bPartitionName=([^\s]+)", line)
        nodes_match = re.search(r"\bNodes=([^\s]+)", line)
        if not partition_match or not nodes_match:
            continue
        partition = partition_match.group(1)
        for chunk in split_slurm_nodelist(nodes_match.group(1)):
            for node in expand_sinfo_nodelist(chunk):
                by_node.setdefault(node, [])
                if partition not in by_node[node]:
                    by_node[node].append(partition)
    return by_node


def split_slurm_nodelist(value: str) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []
    bracket_depth = 0
    for char in value:
        if char == "[":
            bracket_depth += 1
        elif char == "]" and bracket_depth:
            bracket_depth -= 1
        if char == "," and bracket_depth == 0:
            chunk = "".join(current).strip()
            if chunk:
                chunks.append(chunk)
            current = []
            continue
        current.append(char)
    chunk = "".join(current).strip()
    if chunk:
        chunks.append(chunk)
    return chunks


def active_jobs_by_node(queue_rows: list[JsonDict], authorized: set[str]) -> dict[str, int]:
    """Slurm %R lists allocated nodes, or a parenthesized pending reason."""
    counts: dict[str, int] = {}
    for job in queue_rows:
        if str(job.get("state") or "").upper() not in {"RUNNING", "PENDING", "CONFIGURING", "COMPLETING"}:
            continue
        hosts = str(job.get("reason") or "").strip()
        if not hosts or hosts.startswith("("):
            continue
        allocated = {node for part in split_slurm_nodelist(hosts) for node in expand_sinfo_nodelist(part)}
        for node in authorized & allocated:
            counts[node] = counts.get(node, 0) + 1
    return counts


def apply_partition_topology(nodes: list[JsonDict], topology: dict[str, list[str]]) -> None:
    if not topology:
        return
    for node in nodes:
        name = str(node.get("node") or "")
        partitions = topology.get(name)
        if partitions is not None:
            eligible = node_partitions(node)
            node["partitions"] = list(partitions)
            node["eligible_partitions"] = [p for p in partitions if eligible is None or p in eligible]
            node.pop("partition_evidence", None)


class _JobDetailBatch:
    """Serve individual controller/accounting probes from one request-local SSH stream."""

    def __init__(self, job_ids: list[str], include_sacct: bool):
        self.job_ids = job_ids
        self.include_sacct = include_sacct
        self.transport: JsonDict | None = None
        self.frames: dict[str, JsonDict] = {}

    def _read(self, target: str | None, timeout: float) -> None:
        from servers.remote_monitor_snapshot import (
            MonitorFrameDecodeError,
            _framed_script,
            _scheduler_frame_index,
            _status_frames,
        )

        commands = [
            "for job in " + quote_linux_args(self.job_ids) + "; do",
            '  emit_monitor_frame scontrol "$job" scheduler_job_lookup_failed scontrol show job "$job" -o',
            "done",
        ]
        if self.include_sacct:
            commands.extend([
                "ids=" + quote_linux(",".join(self.job_ids)),
                'emit_monitor_frame sacct "$ids" scheduler_accounting_lookup_failed sacct -j "$ids" '
                + SLURM_DETAIL_COLUMNS + " --units=M -P",
            ])
        result = run_observation(
            run_remote_snapshot_process,
            target=target, timeout_seconds=timeout, tool_id="scontrol",
            side_effect_level="P3_remote_probe",
            remote_command="bash -c " + quote_linux(_framed_script(commands, timeout, timeout)),
        )
        self.transport = compact_process_result(result)
        self.transport["command_preview"] = "scontrol show job" + (" + sacct" if self.include_sacct else "")
        try:
            frames = parse_remote_vasp_monitor_frames(result.get("stdout") or "")
        except MonitorFrameDecodeError as exc:
            frames = exc.frames
            self.transport["stdout_truncated"] = True
        self.frames = _scheduler_frame_index(_status_frames(frames, self.job_ids))

    def probe(self, arguments: JsonDict, tool: str) -> tuple[str, JsonDict]:
        if self.transport is None:
            self._read(
                normalize_remote_target(optional_string(arguments.get("target"))),
                arguments["timeout_seconds"],
            )
        frame = self.frames.get(f"{tool}:{arguments['_probe_id']}")
        if not frame:
            return "", {
                "status": "failed", "tool_id": tool,
                "failure_class": (self.transport or {}).get("failure_class") or "job_detail_frame_missing",
            }
        if frame["status"] != "observed":
            return "", {
                "status": "failed", "tool_id": tool, "failure_class": frame["failure_class"],
                "stderr": frame["payload"][-512:],
                **({"stderr_truncated": True} if len(frame["payload"]) > 512 else {}),
                **({"transport_incomplete": True} if not complete_remote_receipt(self.transport) else {}),
            }
        if not complete_remote_receipt(self.transport or {}):
            # A decoded row is still useful for diagnostics, but must not
            # become a successful per-job read after losing the SSH receipt.
            return frame["payload"], {
                "status": "failed", "tool_id": tool, "frame_complete": True, "transport_incomplete": True,
                "failure_class": (self.transport or {}).get("failure_class") or "job_detail_transport_incomplete",
            }
        return frame["payload"], {"status": "completed", "tool_id": tool, "exit_code": 0}


def remote_job_detail(arguments: JsonDict) -> JsonDict:
    job_ids = list(dict.fromkeys(str(job_id) for job_id in arguments.get("job_ids") or []))
    if not job_ids:
        raise ValueError("job_ids cannot be empty")
    target, blocker = resolve_remote_observation_target(arguments)
    if blocker:
        return {
            "status": "blocked", "target": None, "blockers": [blocker], "job_ids": job_ids,
            "jobs": [], "found_job_ids": [], "missing_job_ids": job_ids, "failed_by_job": {},
            "observations_by_job": {}, "reconciliation_required_job_ids": [],
            "can_promote_to_success": False,
        }
    executions: list[JsonDict] = []
    jobs: list[JsonDict] = []
    observations: dict[str, JsonDict] = {}
    accounting_unavailable = False
    timeout = int(arguments.get("timeout_seconds") or 60)
    deadline = monotonic() + timeout
    fixture_mode = arguments.get("fixture_stdout") is not None
    batch = None
    if (
        not fixture_mode and 1 < len(job_ids) <= 2048 and len(",".join(job_ids)) <= 16000
        and all(re.fullmatch(r"[0-9]+(?:[_+][0-9]+)?", job) for job in job_ids)
    ):
        batch = _JobDetailBatch(job_ids, bool(arguments.get("include_sacct")))

    def probe(job: str, command: str, tool_id: str) -> tuple[str, JsonDict]:
        remaining = deadline - monotonic()
        if not fixture_mode and remaining <= 0 and not (batch and batch.transport is not None):
            return "", {"status": "not_run", "failure_class": "job_detail_deadline_exceeded", "tool_id": tool_id}
        payload, receipt = remote_text_or_fixture(
            {**arguments, "timeout_seconds": min(timeout, remaining),
             "_detail_batch": batch, "_probe_id": job},
            command,
            tool_id=tool_id,
            side_effect_level="P3_remote_probe",
        )
        if receipt.get("stdout_truncated"):
            return "", {**receipt, "status": "failed", "failure_class": "scheduler_output_truncated"}
        if receipt.get("status") == "completed" and receipt.get("exit_code") not in {None, 0}:
            return "", {**receipt, "status": "failed", "failure_class": "scheduler_command_exit_nonzero"}
        return payload, receipt

    for job_id in job_ids:
        command = quote_linux_args(["scontrol", "show", "job", job_id, "-o"])
        stdout, execution = probe(job_id, command, "scontrol")
        executions.append(execution)
        observations[job_id] = {"primary": execution}
        parsed_jobs = []
        if execution.get("status") in {"fixture", "completed"} or execution.get("frame_complete"):
            parsed_jobs = matching_scontrol_jobs(stdout, job_id)
            if execution.get("transport_incomplete"):
                for partial in parsed_jobs:
                    partial["reconciliation_required"] = True
        if len(parsed_jobs) > 1 or execution.get("failure_class") == "scheduler_job_duplicate":
            execution.update(status="failed", failure_class="scheduler_job_duplicate")
            continue
        directory_clear = not parsed_jobs or _normalize_allocation_directory(parsed_jobs[0])
        if not directory_clear:
            execution.update(status="failed", failure_class=SLURM_ALLOCATION_MISMATCH)
        if parsed_jobs:
            jobs.extend(enrich_job_detail_paths(parsed_jobs))
            if not arguments.get("include_sacct"):
                continue
        elif execution.get("status") in {"fixture", "completed"}:
            execution["lookup_failure"] = "scheduler_job_not_found"
        if bool(arguments.get("include_sacct")):
            if accounting_unavailable:
                observations[job_id]["fallback"] = {
                    "status": "not_run", "failure_class": SLURM_ACCOUNTING_UNAVAILABLE,
                }
                continue
            sacct_command = quote_linux_args(
                [
                    "sacct",
                    "-j",
                    job_id,
                    SLURM_DETAIL_COLUMNS,
                    "--units=M",
                    "-P",
                ]
            )
            sacct_stdout, sacct_execution = probe(job_id, sacct_command, "sacct")
            observations[job_id]["fallback"] = sacct_execution
            if sacct_execution.get("failure_class") == SLURM_ACCOUNTING_UNAVAILABLE or (
                sacct_execution.get("status") not in {"fixture", "completed"}
                and slurm_accounting_unavailable(sacct_execution.get("stderr"))
            ):
                accounting_unavailable = True
                sacct_execution["failure_class"] = SLURM_ACCOUNTING_UNAVAILABLE
            executions.append(sacct_execution)
            if (sacct_execution.get("status") not in {"fixture", "completed"}
                    and not sacct_execution.get("frame_complete")):
                continue
            sacct_jobs = [j for j in parse_sacct_jobs(sacct_stdout) if j["JobId"] == job_id]
            if len(sacct_jobs) > 1:
                sacct_execution.update(status="failed", failure_class="scheduler_job_duplicate")
            elif sacct_jobs and (
                not directory_clear or not _normalize_allocation_directory(sacct_jobs[0])
                or allocation_conflicts(parsed_jobs[0] if parsed_jobs else {"JobId": job_id}, sacct_jobs[0])
            ):
                sacct_execution.update(status="failed", failure_class=SLURM_ALLOCATION_MISMATCH)
            elif parsed_jobs:
                jobs[-1]["accounting"] = sacct_jobs[0] if sacct_jobs else None
            elif sacct_jobs:
                jobs.extend(enrich_job_detail_paths(sacct_jobs))
                empty = execution.get("status") in {"completed", "fixture"} and not stdout.strip()
                if (
                    (empty or controller_job_evicted(execution))
                    and (not batch or not batch.transport or complete_remote_receipt(batch.transport))
                    and job_id in _terminal_allocations(sacct_stdout, {job_id})
                ):
                    execution["resolved_by"] = f"sacct:{job_id}"
                else:
                    jobs[-1]["reconciliation_required"] = True
    for job in jobs:
        if job.get("detail_source") == "sacct":
            annotate_slurm_exits(None, job)
        else:
            annotate_slurm_exits(job, job.get("accounting"))
    found_job_ids = sorted({str(job.get("JobId") or job.get("JobID")) for job in jobs})
    found = set(found_job_ids)
    missing_job_ids = [job_id for job_id in job_ids if job_id not in found]
    # The per-command history includes resolved misses. A job is incomplete
    # only if a required read is still missing or failed.
    failed_by_job = {
        job_id: probes for job_id, probes in observations.items()
        if job_id not in found or any(
            (read.get("lookup_failure") or read.get("status") not in {"fixture", "completed"})
            and not read.get("resolved_by")
            and not (source == "fallback" and read.get("failure_class") == SLURM_ACCOUNTING_UNAVAILABLE)
            for source, read in probes.items()
        )
    }
    ok = not failed_by_job
    if batch and batch.transport is not None:
        executions = [batch.transport]
        ok = ok and complete_remote_receipt(batch.transport)
    if ok:
        status = "ok"
    elif jobs or missing_job_ids:
        status = "partial_ok"
    else:
        status = "failed"
    return {
        "status": status,
        "target": target,
        "job_ids": job_ids,
        "scheduler_timezone": "site_local",
        "found_job_ids": found_job_ids,
        "missing_job_ids": missing_job_ids,
        "observations_by_job": observations,
        "reconciliation_required_job_ids": [
            job["JobId"] for job in jobs if job.get("exit_conflicts") or job.get("reconciliation_required")
        ],
        "failed_by_job": failed_by_job,
        **({"accounting_unavailable": True} if accounting_unavailable else {}),
        "jobs": jobs,
        "execution": merge_job_detail_executions(executions, status_override=status),
        "boundary": "parsed scheduler job detail snapshot only",
        "can_promote_to_success": False,
    }


def remote_project_tree(arguments: JsonDict) -> JsonDict:
    backend, blocker = resolve_remote_backend(arguments)
    if blocker:
        return blocker
    assert backend is not None
    project_root = str(arguments["project_root"])
    max_depth = int(arguments.get("max_depth", 3))
    max_entries = int(arguments.get("max_entries") or 300)
    if backend == "local":
        root = Path(project_root).absolute()
        try:
            entries = local_project_tree(root, max_depth=max_depth, max_entries=max_entries + 1)
        except OSError as exc:
            return {
                "status": "failed", "backend": backend, "project_root": str(root),
                "entries": [], "truncated": False, "failure_class": type(exc).__name__,
                "can_promote_to_success": False,
            }
        return {
            "status": "ok",
            "backend": backend,
            "project_root": str(root),
            "entries": entries[:max_entries],
            "truncated": len(entries) > max_entries,
            "boundary": "bounded project tree snapshot only",
            "can_promote_to_success": False,
        }
    if not project_root or project_root.startswith(("-", "!", "(")):
        raise ValueError("remote_project_tree_requires_directory_path")
    # Older login nodes lack head -z. Probe against /dev/null, never against
    # the stream. Read one extra NUL record to distinguish a full page from EOF.
    limit = max_entries + 1
    find_script = (
        f"set -o pipefail; find {quote_linux(project_root)} -maxdepth {max_depth} "
        "-printf '%y:%u|%s:%m|%p\\0' | "
        f"if head -z -n 0 </dev/null 2>/dev/null; then head -z -n {limit}; else "
        "export LC_ALL=C; count=0; "
        "while IFS= read -r -d '' row; do "
        "printf '%s\\0' \"$row\" || exit 1; "
        f"if (( ++count == {limit} )); then exit 0; fi; "
        'done; test -z "$row"; fi'
    )
    stdout, execution = remote_text_or_fixture(
        arguments,
        "bash -lc " + quote_linux(find_script),
        tool_id="find",
        side_effect_level="P3_remote_read",
        preserve_stdout=True,
    )
    fixture = execution.get("status") == "fixture"
    entries = parse_find_rows(stdout, project_root) if fixture or "\0" in stdout else []
    capped = len(entries) > max_entries
    clipped = bool(execution.get("stdout_truncated") or execution.get("stderr_truncated"))
    reliable = not (clipped or execution.get("timed_out") or execution.get("blockers"))
    exit_code = execution.get("exit_code")
    # Only the limiter closing a full pipe can legitimately stop find early.
    diagnostics = str(execution.get("stderr") or "").splitlines()
    pipe_closed = (
        len(entries) == limit and reliable and exit_code == 141
        and execution.get("status") in {"completed", "failed"}
        and execution.get("failure_class") in (None, "nonzero_exit", "scheduler_command_exit_nonzero")
        and stdout.endswith("\0") and all(is_shell_locale_warning(line) for line in diagnostics)
    )
    if pipe_closed:
        execution = dict(execution, status="completed", failure_class=None, limit_reached=True)
    complete = reliable and not execution.get("failure_class") and execution.get("status") in {"fixture", "completed"}
    if not fixture:
        complete = complete and (pipe_closed or (type(exit_code) is int and exit_code == 0))
        complete = complete and 0 < len(entries) <= limit and entries[0]["relative_path"] == "."
        complete = complete and stdout.endswith("\0") and len(entries) == stdout.count("\0")
    return {
        "status": "ok" if complete else "failed",
        "backend": backend,
        "target": optional_string(arguments.get("target")) or REMOTE_DEFAULT_TARGET,
        "project_root": project_root,
        "entries": entries[:max_entries],
        "truncated": capped or clipped,
        "execution": execution,
        "boundary": "bounded remote project tree snapshot only",
        "can_promote_to_success": False,
    }


def remote_vasp_progress(arguments: JsonDict) -> JsonDict:
    backend, blocker = resolve_remote_backend(arguments)
    if blocker:
        return blocker
    assert backend is not None
    workdirs = [str(path) for path in arguments.get("workdirs") or []]
    lines = int(arguments.get("lines") or DEFAULT_MONITOR_LINES)
    if not workdirs:
        raise ValueError("workdirs cannot be empty")
    if backend == "local":
        return {
            "status": "ok",
            "backend": backend,
            "tasks": [local_vasp_progress(Path(workdir), lines=lines) for workdir in workdirs],
            "boundary": "bounded VASP progress snapshot only",
            "can_promote_to_success": False,
        }
    target, target_blocker = resolve_remote_observation_target(arguments)
    if target_blocker is not None:
        tasks = [
            project_vasp_progress_task(
                {
                    "status": "failed",
                    "workdir": workdir,
                    "resolved_workdir": None,
                    "path_status": "failed",
                    "files": {},
                    "outcar_tail": "",
                    "oszicar_tail": "",
                    "vasp_err_tail": "",
                    "error": {
                        "failure_class": target_blocker,
                        "message": "remote VASP progress request has no usable target",
                    },
                },
                execution_location=TransportExecutionLocation.REMOTE_TARGET,
                transport=TransportKind.SSH_COMMAND,
                target=None,
                client_workdir=str(PROJECT_ROOT),
                path_domain=TransportPathDomain.REMOTE_POSIX,
            )
            for workdir in workdirs
        ]
        return {
            "status": "BLOCK",
            "backend": backend,
            "target": None,
            "tasks": tasks,
            "blockers": [target_blocker],
            "boundary": "bounded VASP progress snapshot only",
            "can_promote_to_success": False,
        }
    explicit_root = optional_string(arguments.get("remote_root"))
    configured_root, root_error = remote_project_root_for_target(
        target, fallback_root=REMOTE_PROJECT_ROOT
    )
    remote_root = explicit_root or configured_root or ""
    if explicit_root:
        root_error = None
    blocked_workdirs = (
        {
            workdir: blocker
            for workdir in workdirs
            if (
                blocker := root_error
                or remote_read_path_blocker(workdir, remote_root=remote_root)
            )
            is not None
        }
        if arguments.get("fixture_stdout") is None
        else {}
    )
    if blocked_workdirs:
        tasks = []
        for workdir in workdirs:
            blocker = blocked_workdirs.get(workdir)
            task: JsonDict = {
                "status": "failed",
                "workdir": workdir,
                "resolved_workdir": None,
                "path_status": "failed",
                "files": {},
                "outcar_tail": "",
                "oszicar_tail": "",
                "vasp_err_tail": "",
                "error": {
                    "failure_class": blocker or "remote_progress_not_executed",
                    "message": "remote progress request was rejected before transport",
                },
            }
            tasks.append(
                project_vasp_progress_task(
                    task,
                    execution_location=TransportExecutionLocation.REMOTE_TARGET,
                    transport=TransportKind.SSH_COMMAND,
                    target=target,
                    client_workdir=str(PROJECT_ROOT),
                    path_domain=TransportPathDomain.REMOTE_POSIX,
                )
            )
        return {
            "status": "BLOCK",
            "backend": backend,
            "target": target,
            "tasks": tasks,
            "blockers_by_workdir": blocked_workdirs,
            "boundary": "bounded VASP progress snapshot only",
            "can_promote_to_success": False,
        }
    remote_script = build_remote_vasp_progress_script(
        workdirs,
        lines,
        remote_root=remote_root,
    )
    stdout, execution = remote_text_or_fixture(
        arguments,
        "bash -lc " + quote_linux(remote_script),
        tool_id="remote-vasp-progress",
        side_effect_level="P3_remote_read",
        preserve_stdout=True,
    )
    parsed_tasks = ensure_vasp_progress_task_coverage(workdirs, parse_remote_vasp_progress(stdout))
    is_fixture = execution.get("status") == "fixture"
    execution_location = (
        TransportExecutionLocation.FIXTURE
        if is_fixture
        else TransportExecutionLocation.REMOTE_TARGET
    )
    transport = TransportKind.FIXTURE if is_fixture else TransportKind.SSH_COMMAND
    tasks = [
        project_vasp_progress_task(
            task,
            execution_location=execution_location,
            transport=transport,
            target=target,
            client_workdir=str(execution.get("client_workdir") or PROJECT_ROOT),
            path_domain=TransportPathDomain.REMOTE_POSIX,
            limitations=("fixture_requested_path_assumed_resolved",)
            if is_fixture and task.get("path_source") == "legacy_fixture"
            else (),
        )
        for task in parsed_tasks
    ]
    execution_ok = (execution.get("status") in {"fixture", "completed"}
                    and not execution.get("stdout_truncated"))
    task_rows_missing = any(task.get("status") == "failed" for task in tasks)
    scope_ambiguous = any(
        isinstance(task.get("error"), dict)
        and task["error"].get("failure_class") == "progress_scope_ambiguous"
        for task in tasks
    )
    progress_status = (
        "failed"
        if not execution_ok
        else "progress_scope_ambiguous"
        if scope_ambiguous
        else "parse_empty"
        if task_rows_missing
        else "ok"
    )
    return {
        "status": progress_status,
        "backend": backend,
        "target": target,
        "tasks": tasks,
        "execution": execution,
        "boundary": "bounded VASP progress snapshot only",
        "can_promote_to_success": False,
    }


def remote_text_or_fixture(
    arguments: JsonDict,
    remote_command: str,
    *,
    tool_id: str,
    side_effect_level: str,
    preserve_stdout: bool = False,
) -> tuple[str, JsonDict]:
    batch = arguments.get("_detail_batch")
    if isinstance(batch, _JobDetailBatch):
        return batch.probe(arguments, tool_id)
    runner = run_remote_snapshot_process if preserve_stdout else run_remote_process
    return _read_remote_text(
        {**arguments, "_executor": runner}, remote_command, tool_id=tool_id,
        side_effect_level=side_effect_level, preserve_stdout=preserve_stdout, clock=monotonic,
    )


def resolve_remote_observation_target(
    arguments: JsonDict,
) -> tuple[str | None, str | None]:
    """Resolve a target without leaking target configuration errors from read tools.

    Fixture observations are local and therefore do not need a configured SSH
    alias. Real remote observations return a stable blocker instead of raising
    ``ValueError`` before the transport layer can report its own status.
    """
    requested = optional_string(arguments.get("target"))
    if arguments.get("fixture_stdout") is not None and not requested and not REMOTE_DEFAULT_TARGET:
        return "fixture", None
    try:
        return normalize_remote_target(requested), None
    except ValueError as exc:
        message = str(exc)
        if message.startswith("remote_target_not_configured"):
            return None, "remote_target_not_configured"
        return None, "remote_target_invalid"


def remote_targets(_arguments: JsonDict) -> JsonDict:
    targets, target_aliases, ssh_config_aliases = known_remote_targets()
    return {
        "status": "ok" if targets else "needs_configuration",
        "default_target": REMOTE_DEFAULT_TARGET or None,
        "targets": targets,
        "target_aliases": target_aliases,
        "ssh_config_aliases": ssh_config_aliases,
        "required_configuration": []
        if targets
        else ["Set CHEM_REMOTE_SSH_TARGET or pass a target listed in ~/.ssh/config"],
        "boundary": "developer SSH target discovery only",
        "can_promote_to_success": False,
    }


def merge_job_detail_executions(
    executions: list[JsonDict], *, status_override: str | None = None
) -> JsonDict:
    return {
        "status": status_override
        or (
            "completed"
            if all(execution.get("status") in {"fixture", "completed"} for execution in executions)
            else "failed"
        ),
        "commands": [execution.get("command_preview") for execution in executions],
        "results": executions,
    }




def classify_queue_transport_status(execution: JsonDict) -> str:
    """Map SSH failures to a user-actionable queue status."""
    failure_class = str(execution.get("failure_class") or "")
    stderr = str(execution.get("stderr") or "").lower()
    if failure_class == "timeout" or any(
        marker in stderr
        for marker in (
            "connection timed out",
            "connection closed",
            "could not resolve hostname",
            "no route to host",
            "network is unreachable",
            "connection refused",
        )
    ):
        return "remote_unreachable"
    if any(marker in stderr for marker in ("permission denied", "access denied")):
        return "permission_denied"
    return "failed"


def parse_squeue_rows(stdout: str) -> list[JsonDict]:
    jobs, _parse_failures = parse_squeue_rows_with_diagnostics(stdout)
    return jobs


def parse_squeue_rows_with_diagnostics(stdout: str) -> tuple[list[JsonDict], list[str]]:
    jobs: list[JsonDict] = []
    parse_failures: list[str] = []
    keys = ["job_id", "partition", "name", "user", "state", "time", "nodes", "reason", "workdir"]
    for line in stdout.splitlines():
        if not line.strip():
            continue
        parts = line.split("|")
        submitted = None
        if len(parts) == 11 and parts[-1].startswith("submitted:"):
            submitted = parts.pop().removeprefix("submitted:").strip()
        if len(parts) not in {len(keys), len(keys) + 1} or not parts[0].strip():
            parse_failures.append(line)
            continue
        row = {key: parts[index].strip() for index, key in enumerate(keys)}
        directory = normalize_scheduler_workdir(row["workdir"])
        if not directory.startswith("/") or parts[8] != row["workdir"]:
            # Keep the row for diagnostics but never use missing/ambiguous
            # paths to certify an empty directory or attach a job to a task.
            parse_failures.append(line)
            row["workdir_raw"] = parts[8]
            row["workdir"] = ""
        elif directory != row["workdir"]:
            row["workdir_raw"] = row["workdir"]
            row["workdir"] = directory
        if submitted:
            row["submitted_utc"] = submitted
        dependency = parts[9].strip() if len(parts) == 10 else None
        row["dependency"] = dependency
        row["dependency_status"] = (
            "unknown" if dependency is None else
            "none" if dependency.lower() in {"", "(null)", "none"} else "present"
        )
        jobs.append(row)
    return jobs, parse_failures


def queue_job_matches_engine(job: JsonDict, engine: str) -> bool:
    normalized = engine.strip().lower().replace("-", "_")
    haystack = " ".join(str(job.get(key, "")) for key in ["name", "partition", "workdir"]).lower()
    if normalized in {"gaussian", "g16", "gauss"}:
        return any(token in haystack for token in ["gaussian", "g16", ".gjf", ".com"])
    if normalized == "vasp":
        return any(token in haystack for token in ["vasp", "potcar", "incar"])
    return normalized in haystack


def submission_scheduler_fixture(arguments: JsonDict) -> tuple[list[JsonDict], list[JsonDict], JsonDict]:
    """Preserve usable rows without treating malformed queue data as an empty queue."""
    nodes, node_errors = parse_sinfo_rows_with_diagnostics(str(arguments.get("fixture_sinfo_stdout") or ""))
    jobs, queue_errors = parse_squeue_rows_with_diagnostics(str(arguments.get("fixture_squeue_stdout") or ""))
    execution: JsonDict = {"status": "fixture"}
    if node_errors:
        execution["node_status"] = {"status": "failed", "parse_failure_count": len(node_errors)}
    if queue_errors:
        execution.update(queue_complete=False, queue={"status": "failed", "parse_failure_count": len(queue_errors)})
    return submission_node_rows(nodes), jobs, execution


def parse_sinfo_rows(stdout: str) -> list[JsonDict]:
    rows, _failures = parse_sinfo_rows_with_diagnostics(stdout)
    return rows


def _fixed_sinfo_fields(line: str) -> list[str]:
    """Older sinfo -O emits the requested widths without any suffixes."""
    if len(line) != sum(width for _, width in _GPU_FIELDS):
        return []
    fields = []
    offset = 0
    for _, width in _GPU_FIELDS:
        fields.append(line[offset:offset + width])
        offset += width
    # Require unambiguous boundaries and a complete CPU state. A reason
    # may itself contain pipes or spaces, so never split it on whitespace.
    if any(not field.endswith(" ") or "|" in field for field in fields[:5]):
        return []
    if not fields[2].strip().isdecimal() or not re.fullmatch(
        r"[0-9]+/[0-9]+/[0-9]+/[0-9]+", fields[3].strip()
    ):
        return []
    return fields


def parse_sinfo_rows_with_diagnostics(stdout: str, *, columns: int | None = None) -> tuple[list[JsonDict], list[str]]:
    stdout, marker, control = stdout.partition("\n" + _CPU_MARKER + "\n")
    nodes: list[JsonDict] = []
    failures: list[str] = []
    keys = ["node", "state", "cpus", "cpu_state"]
    for line in stdout.splitlines():
        if not line.strip():
            continue
        if line.lstrip().lower().startswith(("warning:", "sinfo:")):
            continue
        parts = line.split("|", columns - 1 if columns else -1)
        if columns in (None, 8) and "|" not in line[:_GPU_FIELDS[0][1] + 1]:
            parts = _fixed_sinfo_fields(line)
        if len(parts) not in ({columns} if columns else {5, 6, 8}) or not parts[0].strip() or not parts[1].strip():
            failures.append(line)
            continue
        node_names = expand_sinfo_nodelist(parts[0].strip())
        if not node_names:
            failures.append(line)
            continue
        row = {
            key: parts[index].strip() if index < len(parts) else ""
            for index, key in enumerate(keys)
        }
        row["reason"] = parts[-1].strip()
        # Historical fixtures put the partition in column five.
        partition = parts[4].strip()
        if partition and partition.lower() not in {"(null)", "none"} and (len(parts) > 5 or " " not in partition):
            row["partitions"] = [partition]
            row["eligible_partitions"] = [partition]
        elif len(parts) > 5:
            # Modern snapshots have a dedicated partition field. A legacy
            # five-column row can contain only a reason and no topology.
            row["eligible_partitions"] = []
        if len(parts) == 8:
            row.update(gres=parts[5].strip(), gres_used=parts[6].strip())
            if any(len(parts[i].strip()) >= _GPU_FIELDS[i][1] for i in (5, 6)):
                row.update(gres=None, gres_used=None)
                failures.append("incomplete GRES fields: " + parts[0].strip())
        for node_name in node_names:
            expanded = dict(row)
            expanded["node"] = node_name
            nodes.append(expanded)
    if marker:
        _apply_node_capacity(nodes, control)
    return nodes, failures


def node_partitions(node: JsonDict) -> list[str] | None:
    """None denotes absent topology. A measured empty eligibility list is a veto."""
    if node.get("partition_evidence") == "unknown" and not (
        node.get("eligible_partitions") or node.get("partitions")
    ):
        return None
    values = node.get("eligible_partitions")
    if values is None:
        values = node.get("partitions")
    if values is None:
        return None
    if not isinstance(values, (list, tuple, set)):
        return []
    result = []
    for value in values:
        if isinstance(value, str):
            name = value.strip()
            if name.lower() not in {"", "none", "(null)"} and name not in result:
                result.append(name)
    return result


def submission_node_rows(nodes: list[JsonDict]) -> list[JsonDict]:
    """Real node probes already dedupe. Also normalize repeated fixture and cached rows."""
    if len({row.get("node") for row in nodes}) == len(nodes):
        return nodes
    return dedupe_sinfo_nodes(nodes)


def dedupe_sinfo_nodes(nodes: list[JsonDict]) -> list[JsonDict]:
    merged: dict[str, JsonDict] = {}
    memberships: dict[str, list[str]] = {}
    explicit: set[str] = set()
    memory_conflicts: set[str] = set()
    for node in nodes:
        name = str(node.get("node") or "")
        if not name:
            continue
        eligible = node_partitions(node)
        if eligible is not None:
            # A raw partition list must never widen explicit eligibility.
            if node.get("eligible_partitions") is not None and name not in explicit:
                explicit.add(name)
                memberships[name] = eligible
            elif name not in explicit or node.get("eligible_partitions") is not None:
                if name not in memberships or not eligible:
                    memberships[name] = eligible
                elif memberships[name]:
                    memberships[name].extend(p for p in eligible if p not in memberships[name])
        if name not in merged:
            merged[name] = dict(node)
            merged[name]["partitions"] = list(node.get("partitions") or [])
            continue
        current = merged[name]
        for partition in node.get("partitions") or []:
            if partition not in current["partitions"]:
                current["partitions"].append(partition)
        conflict = any(current.get(key) != node.get(key) for key in ("state", "cpus", "cpu_state"))
        for key in ("effective_cpus", "schedulable_idle_cpus", "slurm_real_memory_mib"):
            if current.get(key) is None:
                current[key] = node.get(key)
            elif node.get(key) is not None and node[key] != current[key]:
                conflict = True
                if key == "slurm_real_memory_mib":
                    memory_conflicts.add(name)
                current[key] = None
        if conflict:
            current["state"] = "conflict"
            current.update(effective_cpus=None, schedulable_idle_cpus=None)
        for key in ("gres", "gres_used"):
            if current.get(key) != node.get(key):
                current[key] = None
        if not current.get("reason") and node.get("reason"):
            current["reason"] = node.get("reason")
    for name, row in merged.items():
        if name in memory_conflicts:
            row["slurm_real_memory_mib"] = None
        row["eligible_partitions"] = memberships.get(name, [])
        if name not in memberships:
            row["partition_evidence"] = "unknown"
        else:
            row.pop("partition_evidence", None)
        eligible, reason = node_full_node_eligibility(row)
        row["node_class"] = positive_int(row.get("cpus"), default=0) or None
        row["eligible_for_full_node_submit"] = eligible
        row["eligible_reason"] = reason
        if not eligible:
            row["why_not_eligible"] = reason
    return list(merged.values())


def node_is_full_node_eligible(node: JsonDict) -> bool:
    eligible, _reason = node_full_node_eligibility(node)
    return eligible


def node_full_node_eligibility(node: JsonDict) -> tuple[bool, str]:
    state = str(node.get("state") or "").strip().lower()
    if state == "conflict":
        return False, "conflicting_node_rows"
    if state != "idle":
        return False, "node_not_idle"
    cpu_state = str(node.get("cpu_state") or "")
    cpus = positive_int(node.get("cpus"), default=0)
    if cpus <= 0:
        return False, "cpu_count_missing"
    parts = [positive_int(part, default=-1) for part in cpu_state.split("/")]
    if len(parts) == 4:
        allocated, idle, other, total = parts[:4]
        if allocated == 0 and idle == total == cpus and other == 0:
            if node.get("effective_cpus") == 0:
                return False, "all_cpus_specialized"
            return True, "idle_all_cpus_free"
        return False, "cpu_state_not_fully_free"
    return False, "cpu_state_not_fully_free"


def expand_sinfo_nodelist(raw: str) -> list[str]:
    value = raw.strip()
    if not value:
        return []
    match = re.fullmatch(r"([A-Za-z_-]*?)(\[(.+)\])", value)
    if not match:
        return [value]
    prefix = match.group(1)
    body = match.group(3)
    expanded: list[str] = []
    for chunk in body.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        range_match = re.fullmatch(r"(\d+)-(\d+)", chunk)
        if range_match:
            start = int(range_match.group(1))
            end = int(range_match.group(2))
            width = (
                max(len(range_match.group(1)), len(range_match.group(2)))
                if range_match.group(1).startswith("0") or range_match.group(2).startswith("0")
                else 0
            )
            expanded.extend([f"{prefix}{index:0{width}d}" for index in range(start, end + 1)])
            continue
        expanded.append(f"{prefix}{chunk}")
    return expanded or [value]


def group_nodes_by_cpu_count(nodes: list[JsonDict]) -> JsonDict:
    groups: dict[str, list[JsonDict]] = {}
    for node in nodes:
        cpus = str(node.get("cpus") or "")
        if cpus:
            groups.setdefault(cpus, []).append(node)
    return groups






def enrich_job_detail_paths(jobs: list[JsonDict]) -> list[JsonDict]:
    enriched = []
    for job in jobs:
        item = dict(job)
        if item.get("JobID") and not item.get("JobId"):
            item["JobId"] = item["JobID"]
        if item.get("StdOut"):
            item["stdout_path"] = item["StdOut"]
        if item.get("StdErr"):
            item["stderr_path"] = item["StdErr"]
        classify_submission_wrapper_failure(item)
        enriched.append(item)
    return enriched


def classify_submission_wrapper_failure(job: JsonDict) -> None:
    command = str(job.get("Command") or "")
    command_workdir = remote_command_workdir(command)
    if not command_workdir:
        return
    actual_workdir = str(job.get("WorkDir") or "")
    expected_workdir = command_workdir
    actual = normalize_remote_path(actual_workdir)
    if actual and normalize_remote_path(command_workdir) == actual.rstrip("/") + "/submit":
        expected_workdir = actual_workdir
    blockers: list[str] = []
    if not actual or actual != normalize_remote_path(expected_workdir):
        blockers.append("slurm_workdir_mismatch")
    stdio_paths = [str(job.get(key) or "") for key in ["StdOut", "StdErr"]]
    stdio_paths = [path for path in stdio_paths if path]
    if stdio_paths and any(not remote_path_under(path, expected_workdir) for path in stdio_paths):
        blockers.append("slurm_stdio_outside_command_workdir")
    if not blockers:
        return
    job["failure_class"] = "submission_wrapper_failure"
    job["blockers"] = sorted({str(item) for item in [*job.get("blockers", []), *blockers]})
    job["expected_workdir_from_command"] = expected_workdir
    job["can_promote_to_success"] = False


def remote_command_workdir(command: str) -> str | None:
    text = command.strip().rstrip("/")
    # A relative submission script does not identify an absolute run directory.
    if not text.startswith("/"):
        return None
    lowered = text.lower()
    if not lowered.endswith((".sh", ".sbatch", ".slurm")):
        return None
    parent = text.rsplit("/", 1)[0]
    return parent or "/"


def normalize_remote_path(path: str) -> str:
    return normalize_scheduler_workdir(path.strip())


def remote_path_under(path: str, parent: str) -> bool:
    normalized_path = normalize_remote_path(path)
    normalized_parent = normalize_remote_path(parent)
    return bool(normalized_parent and normalized_path) and (
        normalized_path == normalized_parent or normalized_path.startswith(normalized_parent.rstrip("/") + "/")
    )


def positive_int(value: object, *, default: int = 0) -> int:
    try:
        text = str(value).strip()
        match = re.fullmatch(r"(\d+)", text)
        return int(match.group(1)) if match else default
    except (TypeError, ValueError):
        return default


def local_project_tree(root: Path, *, max_depth: int, max_entries: int) -> list[JsonDict]:
    entries: list[JsonDict] = []

    def visit(path: Path, depth: int) -> None:
        row = project_tree_entry(path, root)
        entries.append(row)
        if row["type"] != "dir" or depth >= max_depth or len(entries) >= max_entries:
            return
        for child in nsmallest(max_entries - len(entries), path.iterdir()):
            visit(child, depth + 1)
            if len(entries) >= max_entries:
                break

    visit(root, 0)
    return entries


def project_tree_entry(path: Path, root: Path) -> JsonDict:
    info = path.lstat()
    kind = {stat.S_IFDIR: "dir", stat.S_IFREG: "file", stat.S_IFLNK: "l"}.get(
        stat.S_IFMT(info.st_mode), "other"
    )
    return {
        "path": str(path),
        "relative_path": path.relative_to(root).as_posix(),
        "type": kind,
        "mode": format(stat.S_IMODE(info.st_mode), "03o"),
        "size": info.st_size if kind == "file" else None,
    }


def parse_find_rows(stdout: str, root: str) -> list[JsonDict]:
    entries: list[JsonDict] = []
    root_text = root.rstrip("/")
    # Legacy fixtures use newlines. Live output uses NUL separators.
    rows = stdout.split("\0")[:-1] if "\0" in stdout else stdout.splitlines()
    for line in rows:
        parts = line.split("|", 2)
        if len(parts) != 3:
            continue
        raw_type, raw_size, path = parts
        raw_type, _, owner = raw_type.partition(":")
        # %m has no leading zero. Keep legacy rows mode-less and never
        # interpret delimiters inside a filename as permission metadata.
        raw_size, separator, mode = raw_size.partition(":")
        if separator and not re.fullmatch(r"[0-7]{1,4}", mode):
            continue
        relative = "." if path.rstrip("/") == root_text else path.removeprefix(root_text + "/")
        entries.append(
            {
                "path": path,
                "relative_path": relative,
                "type": "dir" if raw_type == "d" else "file" if raw_type == "f" else raw_type,
                "size": int(raw_size) if raw_size.isdigit() else None,
                **({"mode": format(int(mode, 8), "03o")} if separator else {}),
                **({"owner": owner} if owner else {}),
            }
        )
    return entries


VASP_PROGRESS_FILENAMES = ("OUTCAR", "OSZICAR", "vasp.err", "CONTCAR", "vasprun.xml")
VASP_PROGRESS_TAIL_MAX_BYTES = 64 * 1024


def project_vasp_progress_task(
    task: JsonDict,
    *,
    execution_location: TransportExecutionLocation,
    transport: TransportKind,
    target: str | None,
    client_workdir: str,
    path_domain: TransportPathDomain,
    limitations: tuple[str, ...] = (),
) -> JsonDict:
    requested_workdir = str(task.get("workdir") or "")
    resolved_workdir = optional_string(task.get("resolved_workdir"))
    raw_path_status = str(task.get("path_status") or "").lower()
    raw_task_error = task.get("error")
    task_error: JsonDict = raw_task_error if isinstance(raw_task_error, dict) else {}
    if not raw_path_status:
        raw_path_status = (
            "failed"
            if task_error.get("failure_class") == "remote_progress_missing_row"
            else "missing"
            if task.get("status") == "missing"
            else "observed"
        )
    path_status = TransportPathStatus(raw_path_status)
    observation_error = (
        TransportObservationError(
            failure_class=str(task_error.get("failure_class") or "progress_path_probe_failed"),
            message="VASP progress workdir observation failed",
            retryable=False,
        )
        if path_status == TransportPathStatus.FAILED
        else None
    )
    workdir_observation = TransportPathObservation(
        logical_name="vasp_workdir",
        path_domain=path_domain,
        requested_path=requested_workdir,
        resolved_path=resolved_workdir if path_status == TransportPathStatus.OBSERVED else None,
        missing_policy=TransportMissingPolicy.REPORT,
        status=path_status,
        exists=True
        if path_status == TransportPathStatus.OBSERVED
        else False
        if path_status == TransportPathStatus.MISSING
        else None,
        error=observation_error,
    )
    observations = [workdir_observation]
    raw_files = task.get("files")
    files: JsonDict = raw_files if isinstance(raw_files, dict) else {}
    for name, raw_file in files.items():
        if not isinstance(raw_file, dict):
            continue
        file_status = TransportPathStatus(
            str(
                raw_file.get("path_status") or ("observed" if raw_file.get("exists") else "missing")
            )
        )
        requested_path = str(
            raw_file.get("requested_path")
            or (
                posixpath.join(requested_workdir, str(name))
                if path_domain == TransportPathDomain.REMOTE_POSIX
                else Path(requested_workdir) / str(name)
            )
        )
        resolved_path = optional_string(raw_file.get("resolved_path"))
        raw_error_value = raw_file.get("error")
        raw_error: JsonDict = raw_error_value if isinstance(raw_error_value, dict) else {}
        file_error = (
            TransportObservationError(
                failure_class=str(raw_error.get("failure_class") or "progress_file_probe_failed"),
                message="VASP progress file observation failed",
                retryable=False,
            )
            if file_status == TransportPathStatus.FAILED
            else None
        )
        file_observation = TransportPathObservation(
            logical_name=str(name),
            path_domain=path_domain,
            requested_path=requested_path,
            resolved_path=resolved_path if file_status == TransportPathStatus.OBSERVED else None,
            missing_policy=TransportMissingPolicy.REPORT,
            status=file_status,
            exists=True
            if file_status == TransportPathStatus.OBSERVED
            else False
            if file_status == TransportPathStatus.MISSING
            else None,
            byte_size=raw_file.get("size") if file_status == TransportPathStatus.OBSERVED else None,
            error=file_error,
        )
        raw_file["requested_path"] = requested_path
        raw_file["resolved_path"] = file_observation.resolved_path
        raw_file["missing_policy"] = TransportMissingPolicy.REPORT.value
        raw_file["path_status"] = file_status.value
        file_projection = project_transport_receipt(
            {"status": "failed" if file_status == TransportPathStatus.FAILED else "completed"},
            operation=TransportOperation.FILE_PROBE,
            execution_location=execution_location,
            transport=transport,
            target=target,
            client_workdir=client_workdir,
            observations=(file_observation,),
            receipt_status=TransportReceiptStatus.FAILED
            if file_status == TransportPathStatus.FAILED
            else TransportReceiptStatus.COMPLETED,
            limitations=limitations,
        )
        for key in ("execution_location", "transport", "target", "client_workdir"):
            raw_file[key] = file_projection[key]
        raw_file["transport_receipt"] = file_projection["transport_receipt"]
        observations.append(file_observation)
    task["resolved_workdir"] = workdir_observation.resolved_path
    task["path_status"] = path_status.value
    return project_transport_receipt(
        task,
        operation=TransportOperation.FILE_PROBE,
        execution_location=execution_location,
        transport=transport,
        target=target,
        client_workdir=client_workdir,
        observations=tuple(observations),
        receipt_status=TransportReceiptStatus.FAILED
        if path_status == TransportPathStatus.FAILED
        else TransportReceiptStatus.COMPLETED,
        limitations=limitations,
    )


def local_vasp_progress(workdir: Path, *, lines: int) -> JsonDict:
    requested_workdir = str(workdir)
    resolved_workdir = workdir.resolve()
    if not resolved_workdir.exists():
        return project_vasp_progress_task(
            {
                "status": "missing",
                "workdir": requested_workdir,
                "resolved_workdir": None,
                "path_status": "missing",
                "files": {},
                "outcar_tail": "",
                "oszicar_tail": "",
                "vasp_err_tail": "",
                "error": {
                    "failure_class": "workdir_missing",
                    "message": "requested VASP workdir does not exist",
                },
            },
            execution_location=TransportExecutionLocation.LOCAL_PROCESS,
            transport=TransportKind.LOCAL_FILESYSTEM,
            target=None,
            client_workdir=str(PROJECT_ROOT),
            path_domain=TransportPathDomain.LOCAL_FILESYSTEM,
        )
    files: JsonDict = {}
    tails: dict[str, str] = {}
    for name in VASP_PROGRESS_FILENAMES:
        path = resolved_workdir / name
        exists = path.exists()
        files[name] = {
            "exists": exists,
            "size": path.stat().st_size if exists and path.is_file() else None,
            "requested_path": str(Path(requested_workdir) / name),
            "resolved_path": str(path.resolve()) if exists else None,
            "path_status": "observed" if exists else "missing",
        }
        if exists and path.is_file() and name in {"OUTCAR", "OSZICAR", "vasp.err"}:
            tails[name] = "\n".join(
                path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]
            )
    return project_vasp_progress_task(
        {
            "status": "ok",
            "workdir": requested_workdir,
            "resolved_workdir": str(resolved_workdir),
            "path_status": "observed",
            "files": files,
            "outcar_tail": tails.get("OUTCAR", ""),
            "oszicar_tail": tails.get("OSZICAR", ""),
            "vasp_err_tail": tails.get("vasp.err", ""),
        },
        execution_location=TransportExecutionLocation.LOCAL_PROCESS,
        transport=TransportKind.LOCAL_FILESYSTEM,
        target=None,
        client_workdir=str(PROJECT_ROOT),
        path_domain=TransportPathDomain.LOCAL_FILESYSTEM,
    )


_STATUS_ITERATIONS = r"""
if [ "$f" = OUTCAR ]; then
  head -c 65536 -- "$resolved_file" | awk '
    /NELM[[:space:]]*=[[:space:]]*[0-9]+/ && !seen++ {print "__CHEM_NELM__|" substr($0,1,256)}
    /(EDIFFG|NSW|IBRION)[[:space:]]*=/ {print "__CHEM_SETTINGS__|" substr($0,1,256)}'
  tail -c 1048576 -- "$resolved_file" | awk '
    /^[[:space:]]*LOOP:[[:space:]]+cpu time/ {loop=substr($0,1,256)}
    /Iteration[[:space:]]+[0-9]+\([[:space:]]*[0-9]+[[:space:]]*\)/ {iteration=substr($0,1,256)}
    /FORCES:[[:space:]]*max atom/ {forces[n++%20]=substr($0,1,256)}
    END {
      if(loop) print "__CHEM_LATEST_LOOP__|" loop
      if(iteration) print "__CHEM_LATEST_ITERATION__|" iteration
      for(i=n>20?n-20:0;i<n;i++) print "__CHEM_FORCE_SUMMARY__|" forces[i%20]
    }'
elif [ "$f" = OSZICAR ]; then
  tail -c 65536 -- "$resolved_file" | awk '
    /^[[:space:]]*[0-9]+[[:space:]]+F[[:space:]]*=/ {energy[n++%20]=substr($0,1,256)}
    END {for(i=n>20?n-20:0;i<n;i++) print "__CHEM_IONIC_SUMMARY__|" energy[i%20]}'
fi
"""


def build_remote_vasp_progress_script(
    workdirs: list[str],
    lines: int,
    *,
    remote_root: str = REMOTE_PROJECT_ROOT,
    include_loop_timing: bool = False,
    exact_path_argument: bool = False,
    positional_workdirs: bool = False,
) -> str:
    script_lines = [
        "set -u",
        'hex_path() { printf "%s" "$1" | od -An -v -tx1 | tr -d " \\n"; }',
        f"resolved_root=$(readlink -f -- {quote_linux(remote_root)}) || exit 64",
    ]
    if exact_path_argument or positional_workdirs or workdirs:
        requested_paths = '"$@"' if exact_path_argument or positional_workdirs else quote_linux_args(workdirs)
        script_lines.extend(
            [
                f"for requested in {requested_paths}; do",
                'requested_hex=$(hex_path "$requested")',
                'if [ -e "$requested" ] || [ -L "$requested" ]; then',
                '  if ! resolved_workdir=$(readlink -f -- "$requested"); then',
                "    printf '__CHEM_TASK_META__|%s|failed||remote_path_resolution_failed\\n' \"$requested_hex\"",
                "    continue",
                "  fi",
                "else",
                '  parent=$(dirname -- "$requested")',
                '  leaf=$(basename -- "$requested")',
                '  if ! resolved_parent=$(readlink -f -- "$parent"); then',
                "    printf '__CHEM_TASK_META__|%s|failed||remote_path_resolution_failed\\n' \"$requested_hex\"",
                "    continue",
                "  fi",
                '  resolved_workdir="$resolved_parent/$leaf"',
                "fi",
                'case "$resolved_workdir" in',
                '  "$resolved_root"|"$resolved_root"/*) ;;',
                "  *) printf '__CHEM_TASK_META__|%s|failed||remote_path_root_escape\\n' \"$requested_hex\"; continue ;;",
                "esac",
                'if [ ! -d "$resolved_workdir" ]; then',
                "  printf '__CHEM_TASK_META__|%s|missing||remote_workdir_missing\\n' \"$requested_hex\"",
                "  continue",
                "fi",
                'probe_workdir="$resolved_workdir"',
            ]
        )
        if not exact_path_argument:
            script_lines.extend([
                'has_progress_file=0',
                f"for f in {' '.join(VASP_PROGRESS_FILENAMES)}; do",
                '  if [ -f "$probe_workdir/$f" ]; then has_progress_file=1; break; fi',
                'done',
                'if [ "$has_progress_file" -eq 0 ]; then',
                '  candidates=()',
                '  candidate_count=0',
                "  while IFS= read -r -d '' candidate; do",
                '    for f in OUTCAR OSZICAR vasp.err CONTCAR vasprun.xml; do',
                '      if [ -f "$candidate/$f" ]; then candidates[candidate_count++]="$candidate"; break; fi',
                '    done',
                '  done < <(find "$resolved_workdir" -mindepth 1 -maxdepth 2 -type d -print0 2>/dev/null)',
                '  if [ "$candidate_count" -gt 1 ]; then',
                '    printf \'__CHEM_TASK_META__|%s|failed||progress_scope_ambiguous\\n\' "$requested_hex"',
                '    for candidate in "${candidates[@]}"; do printf \'__CHEM_CANDIDATE__|%s\\n\' "$(hex_path "$candidate")"; done',
                '    continue',
                '  elif [ "$candidate_count" -eq 1 ]; then',
                '    probe_workdir="${candidates[0]}"',
                '  fi',
                'fi',
            ])
        script_lines.extend(
            [
                '  resolved_workdir="$probe_workdir"',
                '  resolved_hex=$(hex_path "$resolved_workdir")',
                '  printf \'__CHEM_TASK_META__|%s|observed|%s|\\n\' "$requested_hex" "$resolved_hex"',
                f"for f in {' '.join(VASP_PROGRESS_FILENAMES)}; do",
                '  file_path="$resolved_workdir/$f"',
                '  if [ -f "$file_path" ]; then',
                '    if ! resolved_file=$(readlink -f -- "$file_path"); then',
                "      printf '__CHEM_FILE_META__|%s|failed|||remote_path_resolution_failed\\n' \"$f\"",
                "      continue",
                "    fi",
                '    case "$resolved_file" in',
                '      "$resolved_root"|"$resolved_root"/*) ;;',
                "      *) printf '__CHEM_FILE_META__|%s|failed|||remote_path_root_escape\\n' \"$f\"; continue ;;",
                "    esac",
                '    if [ ! -r "$resolved_file" ] || ! meta=$(stat -c \'%s %Y\' -- "$resolved_file"); then',
                "      printf '__CHEM_FILE_META__|%s|failed|||remote_file_unreadable\\n' \"$f\"",
                "      continue",
                "    fi",
                '    read -r size mtime <<< "$meta"',
                '    file_hex=$(hex_path "$resolved_file")',
                '    printf \'__CHEM_FILE_META__|%s|observed|%s|%s||%s\\n\' "$f" "$size" "$file_hex" "$mtime"',
                "  else",
                "    printf '__CHEM_FILE_META__|%s|missing|||remote_file_missing\\n' \"$f\"",
                "  fi",
                "done",
                "for f in OUTCAR OSZICAR vasp.err; do",
                '  file_path="$resolved_workdir/$f"',
                '  if [ -f "$file_path" ]; then',
                '    resolved_file=$(readlink -f -- "$file_path") || continue',
                '    case "$resolved_file" in',
                '      "$resolved_root"|"$resolved_root"/*) ;;',
                "      *) continue ;;",
                "    esac",
                "    printf '__CHEM_TAIL__|%s\\n' \"$f\"",
                f'    tail -n {lines} -- "$resolved_file" | tail -c {VASP_PROGRESS_TAIL_MAX_BYTES}',
                "    printf '\\n__CHEM_ENDTAIL__\\n'",
                *(
                    [_STATUS_ITERATIONS] if exact_path_argument else
                    [
                        '    if [ "$f" = OUTCAR ]; then',
                        '      tail -c 1048576 -- "$resolved_file" | grep -E "^[[:space:]]*LOOP:[[:space:]]+cpu time" | tail -n 1 | cut -c 1-256 | sed "s/^/__CHEM_LATEST_LOOP__|/"',
                        '      tail -c 1048576 -- "$resolved_file" | grep -E "Iteration[[:space:]]+[0-9]+\\([[:space:]]*[0-9]+[[:space:]]*\\)" | tail -n 1 | cut -c 1-256 | sed "s/^/__CHEM_LATEST_ITERATION__|/"',
                        '      head -c 65536 -- "$resolved_file" | grep -m 1 -E "NELM[[:space:]]*=[[:space:]]*[0-9]+" | cut -c 1-256 | sed "s/^/__CHEM_NELM__|/"',
                        "    fi",
                    ]
                    if include_loop_timing
                    else []
                ),
                "  fi",
                "done",
                "done",
            ]
        )
    return "\n".join(script_lines)


def parse_remote_vasp_progress(stdout: str) -> list[JsonDict]:
    tasks: list[JsonDict] = []
    current: JsonDict | None = None
    current_tail: str | None = None
    tail_lines: list[str] = []
    for line in stdout.splitlines():
        if current is not None and current_tail:
            if line == "__CHEM_ENDTAIL__":
                if current_tail == "OUTCAR":
                    current["outcar_tail"] = "\n".join(tail_lines).removesuffix("\n")
                elif current_tail == "OSZICAR":
                    current["oszicar_tail"] = "\n".join(tail_lines).removesuffix("\n")
                elif current_tail == "vasp.err":
                    current["vasp_err_tail"] = "\n".join(tail_lines).removesuffix("\n")
                current_tail = None
                tail_lines = []
            else:
                tail_lines.append(line)
            continue
        if current is not None and line.startswith("__CHEM_LATEST_LOOP__|"):
            current["latest_outcar_loop"] = line.split("|", 1)[1]
            continue
        if line.startswith("__CHEM_TASK_META__|"):
            if current is not None:
                tasks.append(current)
            parts = line.split("|", 4)
            if len(parts) != 5:
                current = None
                continue
            _tag, requested_hex, path_status, resolved_hex, failure_class = parts
            try:
                workdir = bytes.fromhex(requested_hex).decode("utf-8")
                resolved_workdir = (
                    bytes.fromhex(resolved_hex).decode("utf-8") if resolved_hex else None
                )
                status = TransportPathStatus(path_status)
            except (UnicodeDecodeError, ValueError):
                current = None
                continue
            current = {
                "status": "ok"
                if status == TransportPathStatus.OBSERVED
                else "missing"
                if status == TransportPathStatus.MISSING
                else "failed",
                "workdir": workdir,
                "resolved_workdir": resolved_workdir,
                "path_status": status.value,
                "path_source": "remote_probe",
                "files": {},
                "outcar_tail": "",
                "oszicar_tail": "",
                "vasp_err_tail": "",
            }
            if status == TransportPathStatus.OBSERVED and not resolved_workdir:
                current["invalid_row"] = True
            if status != TransportPathStatus.OBSERVED:
                current["error"] = {
                    "failure_class": failure_class
                    or (
                        "workdir_missing"
                        if status == TransportPathStatus.MISSING
                        else "remote_progress_path_probe_failed"
                    ),
                    "message": "remote VASP progress workdir observation did not complete",
                }
            current_tail = None
            tail_lines = []
            continue
        if line.startswith("__CHEM_CANDIDATE__|"):
            if current is None:
                continue
            encoded = line.split("|", 1)[1]
            try:
                candidate = bytes.fromhex(encoded).decode("utf-8")
            except (UnicodeDecodeError, ValueError):
                continue
            current.setdefault("candidate_workdirs", []).append(candidate)
            continue
        if line.startswith("__CHEM_TASK__|"):
            if current is not None:
                tasks.append(current)
            workdir = line.split("|", 1)[1]
            current = {
                "status": "ok",
                "workdir": workdir,
                "resolved_workdir": workdir,
                "path_status": "observed",
                "path_source": "legacy_fixture",
                "files": {},
                "outcar_tail": "",
                "oszicar_tail": "",
                "vasp_err_tail": "",
            }
            current_tail = None
            tail_lines = []
            continue
        if current is None:
            continue
        if line.startswith("__CHEM_FILE_META__|"):
            parts = line.split("|", 6)
            if len(parts) < 6:
                current["invalid_row"] = True
                continue
            _tag, name, path_status, size, resolved_hex, failure_class = parts[:6]
            if name not in VASP_PROGRESS_FILENAMES or name in current["files"]:
                current["invalid_row"] = True
                continue
            try:
                status = TransportPathStatus(path_status)
                resolved_path = (
                    bytes.fromhex(resolved_hex).decode("utf-8") if resolved_hex else None
                )
            except (UnicodeDecodeError, ValueError):
                current["invalid_row"] = True
                continue
            if status == TransportPathStatus.OBSERVED and (
                not resolved_path or not re.fullmatch(r"[0-9]{1,19}", size)
            ):
                current["invalid_row"] = True
                continue
            file_payload: JsonDict = {
                "exists": True
                if status == TransportPathStatus.OBSERVED
                else False
                if status == TransportPathStatus.MISSING
                else None,
                "size": int(size) if status == TransportPathStatus.OBSERVED else None,
                "requested_path": posixpath.join(str(current["workdir"]), name),
                "resolved_path": resolved_path,
                "path_status": status.value,
            }
            if len(parts) == 7 and re.fullmatch(r"[0-9]{1,19}", parts[6]) and status == TransportPathStatus.OBSERVED:
                file_payload["mtime_epoch_seconds"] = int(parts[6])
            if status == TransportPathStatus.FAILED:
                file_payload["error"] = {
                    "failure_class": failure_class or "remote_progress_file_probe_failed",
                    "message": "remote VASP progress file observation failed",
                }
            current["files"][name] = file_payload
            continue
        if line.startswith("__CHEM_LATEST_ITERATION__|"):
            current["latest_outcar_iteration"] = line.split("|", 1)[1][:256]
            continue
        if line.startswith("__CHEM_SETTINGS__|"):
            current["outcar_settings"] = (
                current.get("outcar_settings", "") + line.split("|", 1)[1][:256] + "\n"
            )[:2048]
            continue
        if line.startswith("__CHEM_NELM__|"):
            current["outcar_nelm"] = line.split("|", 1)[1][:256]
            continue
        if line.startswith(("__CHEM_FORCE_SUMMARY__|", "__CHEM_IONIC_SUMMARY__|")):
            key = "recent_outcar_forces" if line.startswith("__CHEM_FORCE") else "recent_oszicar_ionic"
            current[key] = "\n".join([*current.get(key, "").splitlines()[-19:], line.split("|", 1)[1][:256]])
            continue
        if line.startswith("__CHEM_FILE__|"):
            path, separator, size = line.removeprefix("__CHEM_FILE__|").rpartition("|")
            name = path.rsplit("/", 1)[-1]
            if (not separator or name not in VASP_PROGRESS_FILENAMES or name in current["files"]
                    or path != posixpath.join(current["workdir"], name)
                    or (size != "MISSING" and not re.fullmatch(r"[0-9]{1,19}", size))):
                current["invalid_row"] = True
                continue
            current["files"][name] = {
                "exists": size != "MISSING",
                "size": int(size) if size.isdigit() else None,
                "requested_path": path,
                "resolved_path": path if size != "MISSING" else None,
                "path_status": "observed" if size != "MISSING" else "missing",
            }
            continue
        if line.startswith("__CHEM_TAIL__|"):
            current_tail = line.split("|", 1)[1]
            tail_lines = []
            continue
    if current is not None:
        if current_tail:
            current["invalid_row"] = True
        tasks.append(current)
    return [_progress_failure(task["workdir"], "remote_progress_invalid_row")
            if task.get("invalid_row") else task for task in tasks]


def _progress_failure(workdir: str, reason: str) -> JsonDict:
    return {
        "status": "failed", "workdir": workdir, "resolved_workdir": None, "path_status": "failed",
        "files": {}, "outcar_tail": "", "oszicar_tail": "", "vasp_err_tail": "",
        "error": {"failure_class": reason, "message": "remote progress requires one complete row for this workdir"},
    }


def ensure_vasp_progress_task_coverage(
    requested_workdirs: list[str], parsed_tasks: list[JsonDict]
) -> list[JsonDict]:
    by_workdir = {}
    for task in parsed_tasks:
        key = str(task.get("workdir"))
        by_workdir[key] = _progress_failure(key, "remote_progress_duplicate_row") if key in by_workdir else task
    covered = []
    for workdir in requested_workdirs:
        task = by_workdir.get(str(workdir))
        if task is None:
            task = _progress_failure(str(workdir), "remote_progress_missing_row")
        else:
            task.setdefault("status", "ok")
        covered.append(task)
    return covered
