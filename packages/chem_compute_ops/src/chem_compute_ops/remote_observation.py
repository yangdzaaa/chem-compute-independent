"""Shared remote observation transport and Slurm parsers."""

from __future__ import annotations

import re
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from time import monotonic
from typing import Any

from chem_compute_core.recovery_receipts import submission_requires_reconciliation
from chem_compute_core.runtime_support import (
    JsonDict,
    is_transient_ssh_disconnect,
    normalize_remote_target,
    optional_string,
    run_remote_process,
    run_remote_snapshot_process,
)
from chem_compute_core.slurm_queue import (
    SLURM_CLUSTER_SUFFIX,
    SLURM_JOB_NUMBER,
    SLURM_TERMINAL_STATES,
    normalize_scheduler_workdir,
)

SLURM_ACCOUNTING_UNAVAILABLE = "scheduler_accounting_unavailable"
SLURM_ALLOCATION_MISMATCH = "scheduler_allocation_identity_mismatch"
# Keep the first eight fields stable for streaming Slurm filters. Identity
# columns are also needed to check a reused job number against scontrol.
SLURM_DETAIL_COLUMNS = (
    "--format=JobID,JobName,State,ExitCode,NodeList,WorkDir,Start,Submit,"
    "AllocCPUS,AllocTRES,ElapsedRaw,NTasks,TotalCPU,MaxRSS,User,JobIDRaw,End"
)
SLURM_ACCOUNTING_UNAVAILABLE_PATTERN = (
    r"[Aa]ccounting storage is disabled|sacct: command not found|"
    r"(slurmdbd|slurm_persist_conn|[Pp]roblem talking to the database).*[Cc]onnection refused"
)


def slurm_accounting_unavailable(message: object) -> bool:
    return bool(re.search(SLURM_ACCOUNTING_UNAVAILABLE_PATTERN, str(message or ""), re.IGNORECASE))


def matches_submission_window(received_at: object, submit_time: object) -> bool:
    """Only bind an unconfirmed UTC submission within the existing ten-minute window."""
    if not isinstance(received_at, str) or not isinstance(submit_time, str):
        return False
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}", submit_time):
        return False
    try:
        received = datetime.fromisoformat(received_at)
        submitted = datetime.fromisoformat(submit_time).replace(tzinfo=UTC)
        return received.tzinfo is not None and abs((submitted - received).total_seconds()) <= 600
    except (ValueError, OverflowError):
        return False


def controller_job_evicted(receipt: JsonDict) -> bool:
    """An explicit lookup miss may be reconciled, never a failed transport."""
    return (
        receipt.get("status") == "failed"
        and receipt.get("failure_class") in {None, "nonzero_exit", "scheduler_job_lookup_failed"}
        and receipt.get("exit_code") in {None, 1}
        and not any(receipt.get(key) for key in (
            "timed_out", "stdout_truncated", "stderr_truncated", "blockers", "transport_incomplete",
        ))
        and bool(re.fullmatch(
            r"(?:slurm_load_jobs error: )?Invalid job id specified", str(receipt.get("stderr") or "").strip(), re.I
        ))
    )


def slurm_timestamp(value: object) -> datetime | None:
    if not isinstance(value, str) or not re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|[+-]\d\d:\d\d)?", value
    ):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def terminal_accounting(row: JsonDict) -> bool:
    """A controller miss can be filled only by a dated, scoped terminal allocation."""
    start, submit = (slurm_timestamp(row.get(key)) for key in ("StartTime", "SubmitTime"))
    if start is None or submit is None or (start.tzinfo is None) != (submit.tzinfo is None) or start < submit:
        return False
    if not normalize_scheduler_workdir(str(row.get("WorkDir") or "")).startswith("/"):
        return False
    state = str(row.get("JobState") or "")
    code = str(row.get("ExitCode") or "")
    return bool(
        (state == "COMPLETED" and code == "0:0")
        or (re.fullmatch(r"CANCELLED( by [0-9]+)?|FAILED|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL|BOOT_FAIL|DEADLINE", state)
            and re.fullmatch(r"[0-9]+:[0-9]+", code))
    )


def annotate_slurm_exits(controller: JsonDict | None, accounting: JsonDict | None) -> None:
    """Preserve allocation exits independently of signals on an individual step."""
    selected = controller or accounting
    if not selected:
        return
    sources = {key: row for key, row in (("scontrol", controller), ("sacct", accounting)) if row}
    codes = {key: row["ExitCode"] for key, row in sources.items() if row.get("ExitCode")}
    states = {key: str(row.get("JobState") or "").partition(" by ")[0] for key, row in sources.items()}
    conflicts = []
    if len(set(codes.values())) > 1:
        conflicts.append({"field": "exit_code", "values": dict(codes)})
    elif any(states[key] == "COMPLETED" and code != "0:0" for key, code in codes.items()):
        conflicts.append({"field": "exit_code", "values": dict(codes), "reason": "completed_exit_not_zero"})
    if len(set(states.values())) > 1 and all(states.values()) and set(states.values()) & SLURM_TERMINAL_STATES:
        conflicts.append({"field": "state", "values": states})
    if accounting:
        # An array task can be queried by its numeric SchedulerJobId.
        allocation = accounting.get("JobIdRaw") or accounting["JobId"]
        batch = [
            step for step in accounting.get("steps", ())
            if step.get("JobId") == f"{step.get('allocation_job_id') or accounting['JobId']}.batch"
        ]
        if len(batch) == 1 and batch[0].get("JobIDRaw") in (None, f"{allocation}.batch"):
            code = batch[0].get("ExitCode")
            if code and re.fullmatch(r"[0-9]+:[0-9]+", code):
                accounting["BatchExitCode"] = code
                selected.setdefault("BatchExitCode", code)
                codes["sacct_batch"] = code
            elif code:
                conflicts.append({"field": "batch_exit_code", "reason": "invalid_exit_code"})
        elif batch:
            conflicts.append({"field": "batch_exit_code", "reason": "ambiguous_or_invalid_step"})
    if codes:
        selected["exit_code_sources"] = codes
    if conflicts:
        selected["exit_conflicts"] = conflicts
        # A caller requesting only jobs.ExitCode still needs the warning.
        selected["warnings"] = ["scheduler_observations_conflict"]


def allocation_conflicts(controller: JsonDict, accounting: JsonDict) -> bool:
    """Compare explicit evidence for one Slurm ID in the same clock domain."""
    primary_id = str(controller.get("SchedulerJobId") or controller.get("JobId") or "")
    raw_id = str(accounting.get("JobIdRaw") or "")
    if primary_id.isdecimal() and "JobIdRaw" in accounting and primary_id != raw_id:
        return True
    # A numeric allocation can alias an array element. Compare any concrete
    # element and retry evidence before attaching usage to that allocation.
    # Older sacct formats omit these fields. Missing values prove no conflict.
    for keys in (
        ("ArrayJobId", "ArrayJobID"), ("ArrayTaskId", "ArrayTaskID"),
        ("Restarts", "RestartCnt"), ("Cluster",), ("SLUID",), ("OriginalSLUID",),
    ):
        values = {
            str(row[key]).strip() for row in (controller, accounting) for key in keys
            if row.get(key) is not None
        }
        known = {value for value in values if value.upper() not in {
            "", "4294967294", "4294967295", "NO_VAL", "NO_VAL64", "(NULL)", "UNKNOWN", "N/A",
        }}
        if len(known) > 1:
            return True
    owners = [str(row.get("User") or row.get("UserId") or "").split("(", 1)[0]
              for row in (controller, accounting)]
    if all(owners) and owners[0] != owners[1]:
        return True
    directories = [normalize_scheduler_workdir(str(row["WorkDir"]))
                   for row in (controller, accounting) if row.get("WorkDir")]
    if any(not path.startswith("/") for path in directories) or len(set(directories)) > 1:
        return True
    for field in ("SubmitTime", "StartTime"):
        # A queued job's start time can be a prediction, not an allocation.
        if field == "StartTime" and any(
            row.get("JobState") in ("PENDING", "REQUEUED", "REQUEUE_FED", "REQUEUE_HOLD")
            for row in (controller, accounting)
        ):
            continue
        stamps = [row.get(field) for row in (controller, accounting)]
        left, right = map(slurm_timestamp, stamps)
        # Preserve older sites' absent/Unknown times. A clipped or impossible
        # ISO time must not silently bypass the identity comparison.
        if all(stamps) and any(
            parsed is None and re.match(r"[0-9]{4}-", str(raw))
            for raw, parsed in zip(stamps, (left, right), strict=True)
        ):
            return True
        if left and right and left != right:
            return True
    return False


def complete_remote_receipt(receipt: JsonDict, *, allow_fixture: bool = False,
                            require_exit_code: bool = True) -> bool:
    """A complete stdout frame alone cannot confirm transport success."""
    if any(receipt.get(key) for key in (
        "stdout_truncated", "stderr_truncated", "timed_out", "failure_class", "blockers"
    )):
        return False
    if allow_fixture and receipt.get("status") == "fixture":
        return True
    if receipt.get("status") != "completed":
        return False
    if not require_exit_code and "exit_code" not in receipt:
        return True
    return type(receipt.get("exit_code")) is int and receipt["exit_code"] == 0


def record_scheduler_event(recorder: Callable, entry: JsonDict) -> JsonDict:
    """Check the echoed event if available. Older stores only acknowledge status."""
    from chem_compute_ops.project_authorization_records import record_scheduler_outcome

    result = record_scheduler_outcome(recorder, entry)
    if not isinstance(result, dict):
        return {"status": "failed", "blockers": ["execution_record_missing"]}
    if result.get("status") != "ok":
        return result
    if (result.get("recording_error") or result.get("blockers") or result.get("failure_class")
            or str(result.get("persistence_status")).strip().lower() == "failed"):
        return {"status": "failed", "blockers": ["execution_record_not_saved"]}
    if any(k in result and result[k] != entry.get(k) for k in ("job_id", "run_id", "target")):
        return {"status": "failed", "blockers": ["execution_record_identity_mismatch"]}
    if "record" not in result:
        return result
    record = result["record"]
    if isinstance(record, dict) and all(
        record.get(key) == entry.get(key) for key in (
            "run_id", "event", "status", "target", "engine", "operation", "action", "task_path",
            "remote_paths", "resources", "job_id"
        )
    ) and (not entry.get("lease_id") or record.get("lease_id") == entry["lease_id"]) and (
        record.get("job_ids", []) == entry.get("job_ids", [])
    ):
        return result
    return {"status": "failed", "blockers": ["execution_record_identity_mismatch"]}


def scheduler_transport_matches(receipt: JsonDict, target: str | None = None) -> bool:
    """Legacy executors may omit the transport envelope, but cannot contradict it."""
    if "transport_receipt" not in receipt and "target" not in receipt:
        return True
    transport = receipt.get("transport_receipt", {})
    if not isinstance(transport, dict):
        return False
    if "transport_receipt" in receipt and (
        transport.get("status") != receipt.get("status")
        or ("exit_code" in transport and (
            type(transport["exit_code"]) is not int or transport["exit_code"] != receipt.get("exit_code")
        ))
        or any(transport.get(k) for k in ("stdout_truncated", "stderr_truncated", "timed_out"))
    ):
        return False
    observed = [item["target"] for item in (receipt, transport) if "target" in item]
    if not observed:
        return True
    if any(not isinstance(site, str) or not site.strip() for site in observed):
        return False
    if target:
        observed.append(target)
    return len({normalize_remote_target(site) for site in observed}) == 1


def dispatch_may_have_started(result: JsonDict) -> bool:
    """Do not turn contradictory acceptance or lost persistence into capacity deferral."""
    return (
        submission_requires_reconciliation(result, "blocked")
        or str(result.get("persistence_status")).strip().lower() == "failed"
        or any(result.get(k) for k in (
            "job_id", "scheduler_job_id", "job_ids", "unconfirmed_job_ids", "scheduler_accepted",
            "scheduler_request_sent", "submission_performed", "recording_error", "submission_attempted",
            "scheduler_submit_attempted", "scheduler_submission_confirmed",
        ))
    )


def submission_guard_rejection(result: JsonDict, target: str | None = None) -> str | None:
    """Only the guard before scheduler dispatch reserves code 69 and this exact marker."""
    if (
        type(result.get("exit_code")) is int and result["exit_code"] == 69 and result.get("status") == "failed"
        and not str(result.get("stdout") or "").strip()
        # The SSH wrapper classifies the guard's intentional exit 69 as nonzero_exit.
        and result.get("failure_class") in (None, "", "nonzero_exit")
        and not any(result.get(k) for k in ("timed_out", "stderr_truncated", "stdout_truncated", "blockers"))
        and not dispatch_may_have_started(result)
        and scheduler_transport_matches(result, target)
        and (match := re.fullmatch(
            r"(?:(EXISTING_OUTPUT|UNSAFE_SYMLINK|REMOTE_PATH_OUTSIDE_ROOT)\r?\n)?"
            r"CHEM_COMPUTE_SUBMIT_BLOCKED:([a-z_]+)\r?\n?", str(result.get("stderr") or ""),
        ))
    ):
        # The project script emits one of these diagnostics before the EXIT trap.
        diagnostic, reason = match.groups()
        if diagnostic is None or reason == (
            "remote_submit_workdir_invalid" if diagnostic == "REMOTE_PATH_OUTSIDE_ROOT"
            else "submit_input_or_output_guard_failed"
        ):
            return reason
    return None


def submission_identity_conflict(receipt: JsonDict, job_id: str, *, reused: bool = False) -> bool:
    """Validate a single scheduler handle, independent of post-submit bookkeeping."""
    if (receipt.get("submission_uncertain") or receipt.get("submission_simulated")
            or receipt.get("unconfirmed_job_ids") or receipt.get("simulation_only")
            or str(receipt.get("status", "")).lower() in {
                "uncertain", "submission_uncertain", "submission_result_unknown",
            }):
        return True
    confirmations = ("scheduler_accepted", "scheduler_submit_outcome_known", "scheduler_submission_confirmed")
    if not reused:
        confirmations += ("scheduler_request_sent", "submission_attempted", "submission_performed",
                          "scheduler_submit_attempted")
    if any(receipt[key] is not True for key in confirmations if key in receipt):
        return True
    if "exit_code" in receipt and (type(receipt["exit_code"]) is not int or receipt["exit_code"] != 0):
        return True
    if any(receipt.get(k) for k in ("timed_out", "stdout_truncated", "stderr_truncated")):
        return True
    for key in ("job_id", "scheduler_job_id", "job_ids"):
        if key not in receipt:
            continue
        values = receipt[key] if key == "job_ids" else [receipt[key]]
        if (not isinstance(values, (list, tuple)) or len(values) != 1
                or type(values[0]) not in (str, int) or str(values[0]) != job_id):
            return True
    return False


def _scheduler_output_conflict(receipt: JsonDict, job_id: str) -> bool:
    stdout = str(receipt.get("stdout") or "").strip()
    stderr = str(receipt.get("stderr") or "")
    seen = False
    for line in stdout.splitlines():
        text = line.strip()
        match = re.fullmatch(
            rf"(?:(?:sbatch:[ \t]+)?Submitted batch job[ \t]+)?({SLURM_JOB_NUMBER}){SLURM_CLUSTER_SUFFIX}",
            text,
        )
        if match:
            if seen or match.group(1) != job_id:
                return True
            seen = True
        elif "Submitted batch job" in text:
            return True
        elif re.fullmatch(r"[0-9]+(?:\.[A-Za-z0-9_-]+)+", text):
            if seen or text != job_id:
                return True
            seen = True
    # Shell banners and scheduler warnings are allowed, explicit rejections are not.
    return "Submitted batch job" in stderr or bool(re.search(
        r"^\s*(?:CHEM_COMPUTE_SUBMIT_BLOCKED:|(?:sbatch|qsub):\s*(?:error|fatal|"
        r"batch job submission failed|submit error|job rejected|unknown queue|unauthorized|permission denied)\b)",
        stdout + "\n" + stderr, re.I | re.M,
    ))


def submission_acknowledged(
    job_id: str, *receipts: JsonDict, reused: bool = False, target: str | None = None,
) -> bool:
    """Check envelope and transport identities before recording a job or attaching its monitor."""
    for receipt in receipts:
        if receipt.get("call_status") == "error" or receipt.get("target_call_status") == "error":
            return False
        reasons = receipt.get("blockers")
        if isinstance(reasons, (tuple, list)) and "scheduler_receipt_unconfirmed" in reasons:
            return False
        for process in (receipt, receipt.get("execution"), receipt.get("execution_summary")):
            if not isinstance(process, dict):
                continue
            if not scheduler_transport_matches(process, target):
                return False
            transport = process.get("transport_receipt") or {}
            target = target or process.get("target") or transport.get("target")
            for part in (process, transport):
                if not part:
                    continue
                if (submission_identity_conflict(part, job_id, reused=reused)
                        or (not reused and str(part.get("status", "")).strip().lower() in {
                            "failed", "timeout", "unknown", "error", "blocked", "block", "denied",
                        })
                        or part.get("failure_class") or _scheduler_output_conflict(part, job_id)):
                    return False
    return True


def scheduler_receipt_conflict(receipt: JsonDict, job_id: str | None, target: str | None = None) -> bool:
    """Check corroboration of one job. Never promote a metadata-only ID."""
    if not job_id or submission_requires_reconciliation(receipt, "submitted"):
        return True
    if str(receipt.get("persistence_status")).strip().lower() in {"failed", "unknown"}:
        return True
    return not submission_acknowledged(job_id, receipt, target=target) or any(
        receipt.get(k) for k in ("retry_permitted", "resubmission_permitted", "recording_error", "blockers")
    )


def valid_scheduler_job_id(value: object, *, pbs: bool = False) -> bool:
    pattern = SLURM_JOB_NUMBER + (r"(?:\.[A-Za-z0-9_-]+)*" if pbs else "")
    return (type(value) in (str, int) and len(str(value)) <= 255
            and re.fullmatch(pattern, str(value)) is not None)


def unconfirmed_job_ids(receipt: JsonDict, *observed: object, pbs: bool = False) -> list[str]:
    """Bounded lookup hints only. Do not use these IDs for cancellation or billing."""
    candidates = [*observed, receipt.get("job_id"), receipt.get("scheduler_job_id")]
    for key in ("job_ids", "unconfirmed_job_ids"):
        if isinstance(receipt.get(key), (list, tuple)):
            candidates.extend(receipt[key][:16])
    return list(dict.fromkeys(
        str(value) for value in candidates if valid_scheduler_job_id(value, pbs=pbs)
    ))[:16]


def run_observation(
    runner: Callable[..., JsonDict], *, job_id_parser: Callable[[str], str | None] | None = None, **call: Any,
) -> JsonDict:
    """Keep a failed probe local so an earlier independent read remains usable."""
    try:
        result = runner(**call)
    except (OSError, subprocess.SubprocessError, UnicodeError, RuntimeError) as exc:
        if job_id_parser is None and isinstance(exc, (UnicodeError, RuntimeError)):
            raise
        timed_out = isinstance(exc, (TimeoutError, subprocess.TimeoutExpired))
        failure: JsonDict = {"status": "failed", "tool_id": call["tool_id"], "timed_out": timed_out,
                             "failure_class": "timeout" if timed_out else type(exc).__name__}
        if job_id_parser and isinstance(exc, (subprocess.TimeoutExpired, subprocess.CalledProcessError)):
            # A timeout may cut the last number mid-digit. Never echo the command,
            # arbitrary partial output or the tail fragment as a scheduler ID.
            output = exc.stdout or ""
            if isinstance(output, bytes):
                output = output[:8192].decode("utf-8", errors="replace")
            if isinstance(output, str):
                lines = output[:8192].split("\n")[:-1]
                failure["unconfirmed_job_ids"] = [
                    job for line in lines if (job := job_id_parser(line))
                ][:16]
        return failure
    if not isinstance(result, dict):
        return {"status": "failed", "tool_id": call["tool_id"], "failure_class": "probe_receipt_missing"}
    return result


def remote_text_or_fixture(
    arguments: JsonDict,
    remote_command: str,
    *,
    tool_id: str,
    side_effect_level: str,
    preserve_stdout: bool = False,
    clock: Callable[[], float] = monotonic,
) -> tuple[str, JsonDict]:
    fixture_stdout = arguments.get("fixture_stdout")
    if fixture_stdout is not None:
        return str(fixture_stdout), {
            "status": "fixture",
            "tool_id": tool_id,
            "command_preview": remote_command,
        }
    runner = arguments.get("_executor") or (run_remote_snapshot_process if preserve_stdout else run_remote_process)
    call: dict[str, Any] = dict(
        target=normalize_remote_target(optional_string(arguments.get("target"))),
        remote_command=remote_command,
        timeout_seconds=arguments.get("timeout_seconds") or 60,
        tool_id=tool_id,
        side_effect_level=side_effect_level,
    )
    scheduler_read = tool_id in {"sinfo", "squeue"}
    deadline = arguments.get("_read_deadline")
    if deadline is None and scheduler_read and (preserve_stdout or "timeout_seconds" in arguments):
        deadline = clock() + call["timeout_seconds"]
    result = run_observation(runner, **call)
    retry = (scheduler_read and is_transient_ssh_disconnect(result)
             and not result.get("timed_out") and not result.get("stdout_truncated"))
    if retry and deadline is not None:
        call["timeout_seconds"] = deadline - clock()
        retry = call["timeout_seconds"] > 0
    if retry:
        result = run_observation(runner, **call)
    receipt = compact_process_result(result)
    if retry:
        receipt["retried_after_ssh_disconnect"] = True
    return str(result.get("stdout") or ""), receipt

def compact_process_result(result: JsonDict) -> JsonDict:
    receipt = {
        "status": result.get("status"),
        "failure_class": result.get("failure_class"),
        "exit_code": result.get("exit_code"),
        "tool_id": result.get("tool_id"),
        "env_id": result.get("env_id"),
        "command_preview": result.get("command_preview"),
        "stderr": result.get("stderr"),
        "duration_seconds": result.get("duration_seconds"),
        "timed_out": bool(result.get("timed_out") or result.get("failure_class") == "timeout"),
        "stdout_truncated": bool(result.get("stdout_truncated")),
        "stderr_truncated": bool(result.get("stderr_truncated")),
    }
    if receipt["status"] == "completed":
        if receipt["timed_out"]:
            receipt.update(status="failed", failure_class="scheduler_command_timeout")
        elif receipt["exit_code"] is None and ("transport_receipt" in result or "exit_code" in result):
            receipt.update(status="failed", failure_class="scheduler_exit_code_missing")
        elif "exit_code" in result and (type(receipt["exit_code"]) is not int or receipt["exit_code"] != 0):
            receipt.update(status="failed", failure_class="scheduler_command_exit_nonzero")
        elif result.get("blockers"):
            receipt.update(status="failed", failure_class=receipt["failure_class"] or "scheduler_command_blocked")
        elif receipt["stderr_truncated"] or receipt["failure_class"]:
            receipt.update(status="failed", failure_class=receipt["failure_class"] or "scheduler_output_truncated")
    return receipt

def parse_scontrol_jobs(stdout: str) -> list[JsonDict]:
    logical_lines: list[str] = []
    current: list[str] = []
    for line in stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("JobId=") and current:
            logical_lines.append(" ".join(current))
            current = [stripped]
        else:
            current.append(stripped)
    if current:
        logical_lines.append(" ".join(current))
    jobs: list[JsonDict] = []
    for line in logical_lines:
        # Consume a whole TRES list, including its internal key=value
        # pairs, so e.g. mem= doesn't become a separate scheduler field.
        fields = {}
        for token in re.findall(r"(?:ReqTRES|AllocTRES)=\S+|[A-Za-z][A-Za-z0-9_]+=[^=\s]+", line):
            key, _, value = token.partition("=")
            fields[key] = value
        # WorkDir may contain whitespace. Stop at the next Slurm field, not
        # the first space, before comparing with the pipe-delimited sacct row.
        if "WorkDir" in fields and (directory := re.search(
            r"(?:^|\s)WorkDir=(.*?)(?=\s+[A-Za-z][A-Za-z0-9_]+=|$)", line,
        )):
            fields["WorkDir"] = directory[1]
        # Slurm may emit NO_VAL/INFINITE placeholders for a non-array job.
        # They are not a numeric array allocation and must not replace JobId.
        if fields.get("ArrayJobId") in {"4294967294", "4294967295"} and fields.get("ArrayTaskId") in {
            "4294967294", "4294967295",
        }:
            del fields["ArrayJobId"], fields["ArrayTaskId"]
        if fields:
            jobs.append(fields)
    return jobs

def matching_scontrol_jobs(stdout: str, job_id: str) -> list[JsonDict]:
    """Match exact array elements even when Slurm prints a numeric allocation ID."""
    parent, separator, task = job_id.partition("_")
    matches = []
    for row in parse_scontrol_jobs(stdout):
        actual = row.get("JobId")
        if separator and ("ArrayJobId" in row or "ArrayTaskId" in row):
            if not actual or row.get("ArrayJobId") != parent or row.get("ArrayTaskId") != task:
                continue
            if actual != job_id and not actual.isdecimal():
                continue
            row.update(JobId=job_id, SchedulerJobId=actual)
        elif actual != job_id:
            continue
        matches.append(row)
    return matches


def parse_sacct_jobs(stdout: str) -> list[JsonDict]:
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    if not lines:
        return []
    header = [part.strip() for part in lines[0].split("|")]
    data_lines = lines[1:] if any(name.lower() == "jobid" for name in header) else lines
    if not any(name.lower() == "jobid" for name in header):
        header = ["JobID", "JobName", "State", "ExitCode", "NodeList", "WorkDir"]
    jobs: list[JsonDict] = []
    steps: dict[str, list[JsonDict]] = {}
    for line in data_lines:
        parts = line.split("|")
        if len(parts) < 2:
            continue
        raw = {
            header[index]: parts[index].strip() if index < len(parts) else ""
            for index in range(len(header))
        }
        job_id = raw.get("JobID") or raw.get("JobId") or ""
        if "." in job_id:
            allocation = job_id.split(".", 1)[0]
            steps.setdefault(allocation, []).append({
                **raw, "JobId": job_id, "allocation_job_id": allocation,
                "record_scope": "step", "detail_source": "sacct",
            })
            continue
        jobs.append(
            {
                "JobId": job_id,
                "JobName": raw.get("JobName", ""),
                "JobState": raw.get("State", ""),
                "ExitCode": raw.get("ExitCode", ""),
                "NodeList": raw.get("NodeList", ""),
                "WorkDir": raw.get("WorkDir", ""),
                "SubmitLine": raw.get("SubmitLine", ""),
                "detail_source": "sacct",
                **({"JobIdRaw": raw["JobIDRaw"]} if "JobIDRaw" in raw else {}),
                **({"StartTime": raw["Start"]} if "Start" in raw else {}),
                **({"SubmitTime": raw["Submit"]} if "Submit" in raw else {}),
                **({"EndTime": raw["End"]} if "End" in raw else {}),
                **{
                    key: raw[key] for key in (
                        "User", "AllocCPUS", "AllocTRES", "ElapsedRaw", "NTasks", "TotalCPU", "MaxRSS",
                        "Restarts", "Cluster", "SLUID", "OriginalSLUID", "ArrayJobID", "ArrayTaskID",
                    ) if key in raw
                },
            }
        )
    for job in jobs:
        if job["JobId"] in steps:
            job["steps"] = steps[job["JobId"]]
    return jobs
