"""Bounded read-only Slurm job snapshots for background monitoring."""

from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import UTC, datetime

from chem_compute_core.runtime_support import JsonDict, normalize_remote_target, quote_linux_args
from chem_compute_core.slurm_queue import SLURM_TERMINAL_STATES

from chem_compute_ops import remote_observation as remote_cluster

MAX_MONITORED_JOB_IDS = 100
_JOB_ID = re.compile(r"(?P<job>[0-9]{1,20})(?:_(?P<task>[0-9]{1,20}))?\Z")
_ACTIVE_STATES = {
    "CONFIGURING",
    "COMPLETING",
    "EXPEDITING",
    "LAUNCH_FAILED",
    "PENDING",
    "POWER_UP_NODE",
    "RECONFIG_FAIL",
    "REQUEUED",
    "REQUEUE_FED",
    "REQUEUE_HOLD",
    "RESIZING",
    "RESV_DEL_HOLD",
    "RUNNING",
    "SIGNALING",
    "SPECIAL_EXIT",
    "STAGE_OUT",
    "STOPPED",
    "SUSPENDED",
    "UPDATE_DB",
}
_TRANSITION_STATES = {"PREEMPTED", "REVOKED"}
# These fields are supported by the configured cluster's sacct --helpformat.
# Array/heterogeneous identity is encoded in JobID; Restarts is unavailable on
# older Slurm installations and must not invalidate the accounting query.
_BASE_SACCT_FORMAT = (
    "JobID%64,JobIDRaw%64,JobName%64,State%64,ExitCode%16,NodeList%64,"
    "WorkDir%256,Submit%40,Start%40,End%40"
)
_SACCT_FORMAT = (
    _BASE_SACCT_FORMAT + ",User%64,Partition%64,ReqCPUS,AllocCPUS,ReqMem,"
    "ReqTRES%256,AllocTRES%256,NNodes,NTasks,Elapsed,ElapsedRaw,Timelimit,MaxRSS,TotalCPU"
)
_IDENTITY_FIELDS = (
    "SubmitTime",
    "StartTime",
    "EndTime",
    "Restarts",
    "RestartCnt",
    "ArrayJobId",
    "ArrayTaskId",
    "HetJobId",
    "HetJobOffset",
    "HetJobTask",
)
_NO_VALUE = {
    "", "4294967294", "4294967295", "NO_VAL", "NO_VAL64", "(NULL)", "UNKNOWN", "N/A",
}


def cancelled_before_start(row: JsonDict) -> bool:
    """A zero-duration batch can have run. Require explicit lack of an allocation."""
    if _state(row) != "CANCELLED" or str(row.get("NodeList") or "").strip().lower() != "none assigned":
        return False
    if any(str(row.get(key) or "").strip().upper() not in _NO_VALUE
           for key in ("BatchHost", "BatchExitCode")):
        return False
    if row.get("steps") or str(row.get("AllocTRES") or "").strip():
        return False
    total_cpu = str(row.get("TotalCPU") or "").strip()
    if total_cpu and not re.fullmatch(r"(?:0+-)?0+(?::00){0,2}(?:\.0+)?", total_cpu):
        return False
    # Some sacct records copy ReqCPUS into AllocCPUS even for unstarted jobs.
    # Require measured zero CPU and an explicitly empty allocation in that case.
    cpus = str(row.get("AllocCPUS") or "0")
    if not cpus.isdigit() or (cpus != "0" and (not total_cpu or row.get("AllocTRES") != "")):
        return False
    elapsed = [str(row[key]) for key in ("RunTime", "Elapsed", "ElapsedRaw") if row.get(key) not in (None, "")]
    return bool(elapsed) and all(re.fullmatch(r"(?:0+-)?0+(?::00){0,2}", stamp) for stamp in elapsed)


def _allocation_epoch(row: JsonDict) -> str | None:
    """Return a stable identity for one scheduler allocation incarnation.

    Slurm can reuse an allocation ID when a job is requeued.  The scheduler's
    submission/start timestamps distinguish those incarnations. Only fields
    common to controller and accounting records participate: optional restart
    counters and numeric array allocation IDs must not change the identity
    when controller retention expires and accounting becomes the source.
    """
    if _state(row) in {"PENDING", "REQUEUED", "REQUEUE_FED", "REQUEUE_HOLD"} or cancelled_before_start(row):
        return None  # The projected StartTime may change at every poll.
    identity = {
        name: str(row.get(name) or "").strip()
        for name in (
            "JobId",
            "SubmitTime",
            "StartTime",
        )
    }
    # Keep legacy site-local identities stable. Explicit offsets identify an
    # instant, so +08:00 and Z representations of that instant must agree.
    for name in ("SubmitTime", "StartTime"):
        stamp = remote_cluster.slurm_timestamp(identity[name])
        if stamp and stamp.tzinfo is not None:
            identity[name] = stamp.astimezone(UTC).isoformat()
    meaningful = {
        key: value
        for key, value in identity.items()
        if value and value.upper() not in _NO_VALUE
    }
    if not meaningful or not any(name in meaningful for name in ("SubmitTime", "StartTime")):
        return None
    digest = hashlib.sha256(
        json.dumps(meaningful, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return f"slurm-allocation:{digest}"


def _decorate_allocation(row: JsonDict | None) -> JsonDict | None:
    if row is None:
        return None
    decorated = dict(row)
    epoch = _allocation_epoch(decorated)
    if epoch is not None:
        decorated["allocation_epoch"] = epoch
    return decorated


def _execution_succeeded(execution: JsonDict) -> bool:
    return remote_cluster.complete_remote_receipt(execution, allow_fixture=True)


def _valid_job_ids(raw: object) -> list[str]:
    if not isinstance(raw, list) or not raw or len(raw) > MAX_MONITORED_JOB_IDS:
        raise ValueError("monitor_job_ids_required_or_invalid")
    job_ids = [str(value).strip() for value in raw]
    if len(set(job_ids)) != len(job_ids) or any(not _JOB_ID.fullmatch(value) for value in job_ids):
        raise ValueError("monitor_job_ids_invalid")
    return job_ids


def _state(row: JsonDict | None) -> str:
    if not isinstance(row, dict):
        return ""
    raw = str(row.get("JobState") or row.get("State") or row.get("state") or "").strip().upper()
    if raw.endswith("+"):
        return ""
    if re.fullmatch(r"CANCELLED BY [0-9]+", raw):
        return "CANCELLED"
    return raw


def confirmed_slurm_state(record: object) -> str:
    """Interpret one state without promoting a flag, clipped value or transition."""
    if not isinstance(record, dict):
        return ""
    state = _state(record)
    if record.get("exit_conflicts") or record.get("reconciliation_required"):
        return "UNKNOWN"
    if state in _ACTIVE_STATES or state in SLURM_TERMINAL_STATES:
        return state
    if state == "PREEMPTED" and str(record.get("Requeue")) == "0":
        return state
    return "UNKNOWN"


def _canonical_job_record(row: JsonDict, job_id: str) -> JsonDict:
    record = dict(row)
    source_job_id = str(record.get("JobId") or record.get("JobID") or "")
    record["SchedulerJobId"] = str(record.get("SchedulerJobId") or record.get("JobIdRaw") or source_job_id)
    array = re.fullmatch(r"([0-9]+)_([0-9]+)", source_job_id)
    heterogeneous = re.fullmatch(r"([0-9]+)\+([0-9]+)", source_job_id)
    if array:
        record.update(ArrayJobId=array[1], ArrayTaskId=array[2])
    if heterogeneous:
        record.update(HetJobId=heterogeneous[1], HetJobOffset=heterogeneous[2])
    record["JobId"] = job_id
    return record


def _scontrol_row(stdout: str, job_id: str) -> tuple[JsonDict | None, bool]:
    matches = remote_cluster.matching_scontrol_jobs(stdout, job_id)
    if len(matches) != 1:
        return None, len(matches) > 1
    return _canonical_job_record(matches[0], job_id), False


def _group_accounting(stdout: str, job_ids: list[str]) -> dict[str, str]:
    """Preserve steps, duplicates, numeric aliases and array evidence for each allocation."""
    lines = stdout.splitlines()
    if not lines:
        return {}
    header = [name.strip().lower() for name in lines[0].split("|")]
    if "jobid" not in header:
        return {}
    columns = [header.index(name) for name in ("jobid", "jobidraw") if name in header]
    groups = {job: [lines[0]] for job in job_ids}
    for line in lines[1:]:
        parts = line.split("|")
        if len(parts) != len(header):
            continue
        identities = {parts[index].strip().partition(".")[0] for index in columns}
        identities.add(parts[columns[0]].strip().partition("_")[0])
        for job in identities:
            if job in groups:
                groups[job].append(line)
    return {job: "\n".join(rows) for job, rows in groups.items()}


def _sacct_rows(stdout: str, job_id: str) -> tuple[list[JsonDict], bool, bool]:
    """Return exact rows, array children and conflicting numeric identities."""
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    if not lines:
        return [], False, False
    header = [name.strip() for name in lines[0].split("|")]
    if not any(name.lower() == "jobid" for name in header):
        return [], False, False
    identity_mapping = {
        "jobidraw": "JobIdRaw",
        "arrayjobid": "ArrayJobId",
        "arraytaskid": "ArrayTaskId",
        "hetjobid": "HetJobId",
        "hetjoboffset": "HetJobOffset",
        "hetjobtask": "HetJobTask",
        "submit": "SubmitTime",
        "start": "StartTime",
        "end": "EndTime",
        "restarts": "Restarts",
        "user": "User",
        "partition": "Partition",
        "reqcpus": "ReqCPUS",
        "alloccpus": "AllocCPUS",
        "reqmem": "ReqMem",
        "reqtres": "ReqTRES",
        "alloctres": "AllocTRES",
        "nnodes": "NNodes",
        "ntasks": "NTasks",
        "elapsed": "Elapsed",
        "elapsedraw": "ElapsedRaw",
        "timelimit": "Timelimit",
        "maxrss": "MaxRSS",
        "totalcpu": "TotalCPU",
    }
    metadata_by_id: dict[str, JsonDict] = {}
    valid_lines = [lines[0]]
    for line in lines[1:]:
        parts = line.split("|")
        if len(parts) != len(header):
            continue
        raw = {header[index].lower(): parts[index].strip() for index in range(len(header))}
        record_id = str(raw.get("jobid") or "")
        if record_id:
            # An array member may have a distinct numeric allocation. Two
            # plain job numbers cannot alias each other after eviction.
            allocation = raw.get("jobidraw")
            if (record_id.isdecimal() and allocation and record_id != allocation
                    and job_id in (record_id, allocation)):
                return [], False, True
            valid_lines.append(line)
            metadata_by_id.setdefault(
                record_id,
                {
                    output: raw[input_name]
                    for input_name, output in identity_mapping.items()
                    if raw.get(input_name) not in (None, "")
                },
            )
    parsed_rows = remote_cluster.parse_sacct_jobs("\n".join(valid_lines))
    parsed_rows = [
        {**row, **metadata_by_id.get(str(row.get("JobId") or ""), {})}
        for row in parsed_rows
    ]
    exact_rows = [
        _canonical_job_record(row, job_id)
        for row in parsed_rows
        if str(row.get("JobId") or row.get("JobID") or "") == job_id
        or str(row.get("JobIdRaw") or "") == job_id
    ]
    child_rows = [
        row
        for row in parsed_rows
        if re.fullmatch(
            re.escape(job_id) + r"_[0-9]+",
            str(row.get("JobId") or row.get("JobID") or ""),
        )
    ]
    return exact_rows, bool(child_rows), False


def _has_heterogeneous_identity(row: JsonDict) -> bool:
    for name in ("HetJobId", "HetJobOffset", "HetJobTask"):
        value = str(row.get(name) or "").strip().upper()
        if value and value not in _NO_VALUE:
            return True
    return False


def _is_array_parent(requested_job_id: str, row: JsonDict | None, has_child_rows: bool) -> bool:
    match = _JOB_ID.fullmatch(requested_job_id)
    if match is None or match.group("task") is not None:
        return False
    if has_child_rows:
        return True
    if row is None:
        return False
    array_id = str(row.get("ArrayJobId") or row.get("ArrayJobID") or "").strip()
    # A bare array ID addresses the complete array, even when scontrol shows
    # the concrete placeholder member carrying that same numeric job ID.
    return array_id == requested_job_id


def _identity_fields(row: JsonDict, *, source: str) -> JsonDict:
    if source == "scontrol":
        return {name: row[name] for name in _IDENTITY_FIELDS if name in row}
    return {name: row[name] for name in _IDENTITY_FIELDS if row.get(name) not in (None, "")}


def _source_record(
    *, source_id: str, execution: JsonDict, succeeded: bool
) -> JsonDict:
    record: JsonDict = {
        "source_id": source_id,
        "kind": "scheduler",
        "status": "observed" if succeeded else "failed",
        "execution_status": execution.get("status"),
        "exit_code": execution.get("exit_code"),
        "command_preview": execution.get("command_preview"),
    }
    if execution.get("resource_fields_available") is False:
        record["resource_fields_available"] = False
    if not succeeded:
        record["error"] = {
            "failure_class": str(
                execution.get("failure_class")
                or ("scheduler_command_timeout" if execution.get("timed_out") else "")
                or ("scheduler_output_truncated" if execution.get("stdout_truncated") or execution.get("stderr_truncated") else "")
                or ("scheduler_command_blocked" if execution.get("blockers") else "")
                or ("scheduler_command_exit_nonzero" if execution.get("status") == "completed" else "scheduler_command_failed")
            )
        }
    return record


def _snapshot_status(sources: list[JsonDict]) -> str:
    successful = sum(source.get("status") == "observed" or bool(source.get("resolved_by")) for source in sources)
    if successful == len(sources):
        return "completed"
    return "partial" if successful else "failed"


def _observe_job(
    job_id: str,
    controller: JsonDict | None,
    account_rows: list[JsonDict],
    *,
    duplicate: bool,
    has_child_rows: bool,
) -> tuple[JsonDict | None, JsonDict | None, str | None]:
    if duplicate:
        return None, None, "scheduler_job_duplicate"
    accounting = _decorate_allocation(account_rows[0]) if len(account_rows) == 1 else None

    if controller is not None and _has_heterogeneous_identity(controller):
        return None, accounting, "scheduler_heterogeneous_job_unsupported"
    if accounting is not None and _has_heterogeneous_identity(_identity_fields(accounting, source="sacct")):
        return None, accounting, "scheduler_heterogeneous_job_unsupported"
    if _is_array_parent(job_id, controller, False) or _is_array_parent(job_id, accounting, has_child_rows):
        return None, accounting, "scheduler_array_parent_unsupported"

    controller_state = _state(controller)
    accounting_state = _state(accounting)
    if controller is not None and controller_state in _ACTIVE_STATES:
        return _decorate_allocation(controller), accounting, None

    if controller is not None and controller_state == "PREEMPTED" and str(controller.get("Requeue") or "") == "0":
        return _decorate_allocation(controller), accounting, None

    if controller is not None and controller_state in _TRANSITION_STATES:
        return _decorate_allocation({
            **controller,
            "ObservedJobState": controller_state,
            "JobState": "UNKNOWN",
        }), accounting, "scheduler_terminal_state_unconfirmed"

    if controller is not None and controller_state in SLURM_TERMINAL_STATES:
        return _decorate_allocation(controller), accounting, None

    if controller is not None:
        return _decorate_allocation({
            **controller,
            "ObservedJobState": controller.get("JobState", ""),
            "JobState": "UNKNOWN",
            **_identity_fields(controller, source="scontrol"),
        }), accounting, "scheduler_state_unknown"

    if len(account_rows) > 1:
        return None, None, "scheduler_job_duplicate"

    if accounting is not None and accounting_state in _ACTIVE_STATES:
        return accounting, accounting, None

    if accounting is not None and accounting_state in _TRANSITION_STATES:
        return _decorate_allocation({
            **accounting,
            "ObservedJobState": accounting_state,
            "JobState": "UNKNOWN",
        }), accounting, "scheduler_terminal_state_unconfirmed"

    if accounting_state in SLURM_TERMINAL_STATES:
        return accounting, accounting, None

    if accounting is not None:
        return _decorate_allocation({
            **accounting,
            "ObservedJobState": accounting.get("JobState", ""),
            "JobState": "UNKNOWN",
            **_identity_fields(accounting, source="sacct"),
        }), accounting, "scheduler_state_unknown"
    if has_child_rows:
        return None, None, "scheduler_array_parent_unsupported"
    return None, None, "scheduler_job_not_found"


def remote_slurm_monitor_snapshot(arguments: JsonDict, *, controller_batch=None) -> JsonDict:
    """Observe only the requested Slurm allocations; never read job directories."""
    try:
        target = normalize_remote_target(str(arguments.get("target") or "").strip() or None)
        job_ids = _valid_job_ids(arguments.get("job_ids"))
        requested_timeout = arguments.get("timeout_seconds", 60)
        if type(requested_timeout) is not int or requested_timeout < 1:
            raise ValueError("monitor_timeout_seconds_invalid")
    except ValueError as exc:
        return {
            "status": "blocked",
            "target": None,
            "jobs": {"lookup_by_job": {}, "errors_by_job": {}, "accounting_by_job": {}},
            "sources": [],
            "transport_receipt": {"status": "blocked"},
            "blockers": [str(exc)],
            "can_promote_to_success": False,
        }

    observed_at = datetime.now(UTC).isoformat()
    sources: list[JsonDict] = []
    lookup: dict[str, JsonDict | None] = {}
    errors: dict[str, JsonDict] = {}
    accounting_by_job: dict[str, JsonDict | None] = {}
    fixture_mode = arguments.get("fixture_stdout") is not None
    deadline = time.monotonic() + requested_timeout

    def probe(command: str, tool_id: str) -> tuple[str, JsonDict]:
        remaining = deadline - time.monotonic()
        if not fixture_mode and remaining <= 0:
            return "", {"status": "failed", "failure_class": "monitor_deadline_exceeded", "tool_id": tool_id}
        return remote_cluster.remote_text_or_fixture(
            {**arguments, "timeout_seconds": min(120, remaining) if not fixture_mode else requested_timeout},
            command, tool_id=tool_id, side_effect_level="P3_remote_probe",
            **({"preserve_stdout": True} if batch is not None else {}),
        )

    command_prefix = (
        ["env", "TZ=UTC", "SLURM_TIME_FORMAT=standard"]
        if arguments.get("_scheduler_timezone") == "UTC" else []
    )
    accounting_unavailable = False

    batch = None
    if (controller_batch and len(job_ids) > 1 and not fixture_mode
            and not command_prefix and not arguments.get("_executor")):
        batch = controller_batch(job_ids, include_sacct=False)
    def controller_record(output, receipt, job_id):
        if receipt.get("failure_class") == "scheduler_job_duplicate":
            return None, True, receipt
        row, duplicate = _scontrol_row(output, job_id) if _execution_succeeded(receipt) else (None, False)
        if _execution_succeeded(receipt) and not row and output.strip() and not duplicate:
            receipt = {**receipt, "status": "failed", "failure_class": "scheduler_job_not_found"}
        return row, duplicate, receipt

    controllers = {}
    if batch is not None:
        for job_id in job_ids:
            output, receipt = batch.probe(
                {**arguments, "_probe_id": job_id, "timeout_seconds": requested_timeout}, "scontrol"
            )
            controllers[job_id] = controller_record(output, receipt, job_id)
    accounting_ids = []
    for job_id, (row, duplicate, _) in controllers.items():
        if duplicate:
            continue
        if row is None or (_state(row) not in _ACTIVE_STATES and not _has_heterogeneous_identity(row)
                           and not _is_array_parent(job_id, row, False)):
            accounting_ids.append(job_id)
    accounting_reads = {}

    def accounting_probe(job_id, columns):
        # Keep the original JobIDRaw and array-parent evidence in the table.
        # Each consumer selects its own exact allocation, never a job step.
        ids = ",".join(accounting_ids) if accounting_ids else job_id
        key = (ids, columns)
        if key not in accounting_reads:
            command = quote_linux_args([*command_prefix, "sacct", "-j", ids, f"--format={columns}", "-P"])
            output, receipt = probe(command, f"slurm-sacct:{job_id}")
            if not accounting_ids:
                return output, receipt
            groups = _group_accounting(output, accounting_ids) if _execution_succeeded(receipt) else {}
            accounting_reads[key] = groups, receipt
        groups, receipt = accounting_reads[key]
        return groups.get(job_id, ""), dict(receipt)

    for job_id in job_ids:
        if job_id in controllers:
            controller_row, duplicate, scontrol_execution = controllers[job_id]
        else:
            command = quote_linux_args([*command_prefix, "scontrol", "show", "job", job_id, "-o"])
            output, receipt = probe(command, f"slurm-scontrol:{job_id}")
            controller_row, duplicate, scontrol_execution = controller_record(output, receipt, job_id)
        scontrol_ok = _execution_succeeded(scontrol_execution)
        if duplicate:
            sacct_stdout = ""
            sacct_execution = {"status": "not_run", "failure_class": "scheduler_job_duplicate"}
        elif controller_row is not None and (
            _has_heterogeneous_identity(controller_row)
            or _is_array_parent(job_id, controller_row, False)
        ):
            sacct_stdout = ""
            sacct_execution = {
                "status": "not_run",
                "failure_class": "unsupported_job_identity",
            }
        elif controller_row is not None and _state(controller_row) in _ACTIVE_STATES:
            sacct_stdout = ""
            sacct_execution = {"status": "not_run", "failure_class": "not_required_for_active_job"}
        elif accounting_unavailable:
            sacct_stdout = ""
            sacct_execution = {"status": "not_run", "failure_class": remote_cluster.SLURM_ACCOUNTING_UNAVAILABLE}
        else:
            sacct_stdout, sacct_execution = accounting_probe(job_id, _SACCT_FORMAT)
            if not _execution_succeeded(sacct_execution) and re.search(
                r"invalid (?:field|format)|unknown field", str(sacct_execution.get("stderr") or ""), re.I
            ):
                # Retain scheduler identity/state on older Slurm versions. The
                # omitted resource values remain explicitly unavailable.
                sacct_stdout, sacct_execution = accounting_probe(job_id, _BASE_SACCT_FORMAT)
                sacct_execution["resource_fields_available"] = False
            if not _execution_succeeded(sacct_execution) and remote_cluster.slurm_accounting_unavailable(
                sacct_execution.get("stderr")
            ):
                accounting_unavailable = True
                sacct_execution["failure_class"] = remote_cluster.SLURM_ACCOUNTING_UNAVAILABLE
        sacct_ok = _execution_succeeded(sacct_execution)
        sources.extend(
            [
                _source_record(
                    source_id=f"scontrol:{job_id}",
                    execution=scontrol_execution,
                    succeeded=scontrol_ok,
                ),
                _source_record(
                    source_id=f"sacct:{job_id}",
                    execution=sacct_execution,
                    succeeded=sacct_ok,
                ),
            ]
        )

        account_rows, has_child_rows, conflicting_id = (
            _sacct_rows(sacct_stdout, job_id) if sacct_ok else ([], False, False)
        )
        if len(account_rows) > 1:
            sources[-1].update(status="failed", error={"failure_class": "scheduler_job_duplicate"})
        elif conflicting_id or (account_rows and remote_cluster.allocation_conflicts(
            controller_row or {"JobId": job_id}, account_rows[0],
        )):
            account_rows = []
            conflicting_id = True
            sources[-1].update(
                status="failed", error={"failure_class": remote_cluster.SLURM_ALLOCATION_MISMATCH},
            )
        selected, accounting, failure = _observe_job(
            job_id,
            controller_row,
            account_rows,
            duplicate=duplicate,
            has_child_rows=has_child_rows,
        )
        if conflicting_id and not controller_row and not duplicate:
            failure = remote_cluster.SLURM_ALLOCATION_MISMATCH
        remote_cluster.annotate_slurm_exits(selected if controller_row else None, accounting)
        lookup[job_id] = selected
        accounting_by_job[job_id] = accounting
        if sacct_execution.get("failure_class") == "not_required_for_active_job":
            sources[-1].update(status="not_required", required=False, resolved_by=f"scontrol:{job_id}")
            sources[-1].pop("error", None)
        if sacct_execution.get("failure_class") == remote_cluster.SLURM_ACCOUNTING_UNAVAILABLE:
            if not failure and selected is not None and controller_row is not None:
                sources[-1].update(status="missing", required=False, resolved_by=f"scontrol:{job_id}")
            elif failure == "scheduler_job_not_found":
                failure = remote_cluster.SLURM_ACCOUNTING_UNAVAILABLE
        if (
            not failure and selected is not None and selected is accounting and sacct_ok
            and (scontrol_ok or remote_cluster.controller_job_evicted(scontrol_execution))
            and remote_cluster.terminal_accounting(accounting)
        ):
            # Keep the command receipt. Empty successful output and explicit
            # eviction both need a dated, exact accounting allocation.
            sources[-2]["resolved_by"] = f"sacct:{job_id}"
        elif selected is accounting and accounting and _state(accounting) in SLURM_TERMINAL_STATES:
            # A transport fault cannot distinguish a recycled job ID from an
            # evicted allocation. Keep the accounting record for investigation.
            accounting["reconciliation_required"] = True
            failure = failure or "scheduler_terminal_state_unconfirmed"
        if failure:
            if failure == "scheduler_job_not_found":
                failed_source = next(
                    (source for source in sources[-2:] if source.get("status") == "failed"),
                    None,
                )
                if failed_source is not None:
                    failure = str(
                        (failed_source.get("error") or {}).get("failure_class")
                        or "scheduler_observation_failed"
                    )
            errors[job_id] = {"failure_class": failure}
        elif selected is None:
            failed_source = next(
                (source for source in sources[-2:] if source.get("status") == "failed"), None
            )
            if failed_source is not None:
                errors[job_id] = {
                    "failure_class": str(
                        (failed_source.get("error") or {}).get("failure_class")
                        or "scheduler_observation_failed"
                    )
                }

    status = _snapshot_status(sources)
    result: JsonDict = {
        "status": status,
        "snapshot_id": f"slurm-monitor:{observed_at}",
        "scheduler_timezone": "UTC" if command_prefix else "site_local",
        "observed_at": observed_at,
        "target": target,
        "queue": {"jobs": [], "query": {"raw_match_count": 0, "parsed_job_count": 0}},
        "jobs": {
            "lookup_by_job": lookup,
            "errors_by_job": errors,
            "accounting_by_job": accounting_by_job,
        },
        "progress": [],
        "logs": [],
        "sources": sources,
        "warning_classes": [],
        "fatal_markers": [],
        "transport_receipt": {
            "status": status,
            "operation": "snapshot",
            "execution_location": "fixture" if fixture_mode else "remote_target",
            "transport": "fixture" if fixture_mode else "ssh_command",
            "target": target,
            "observed_at": observed_at,
        },
        "can_promote_to_success": False,
    }
    if status == "failed":
        result["error"] = {"failure_class": "slurm_monitor_sources_failed"}
    return result
