"""Job submission, queue checks and execution receipts under project authorization."""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from chem_compute_core.project_engine import clock_duration_seconds
from chem_compute_core.runtime_support import JsonDict, optional_string, quote_linux
from chem_compute_core.slurm_queue import (
    SLURM_CLUSTER_SUFFIX,
    SLURM_JOB_NUMBER,
    active_queue_command,
)

from chem_compute_ops.project_authorization import (
    AuthorizationTicketRootPolicyError,
    assert_no_reparse_path,
    configured_authorization_context,
    resolve_project_root,
)
from chem_compute_ops.remote_observation import (
    complete_remote_receipt,
    dispatch_may_have_started,
    scheduler_receipt_conflict,
    scheduler_transport_matches,
    submission_guard_rejection,
    unconfirmed_job_ids,
)
from chem_compute_ops.task_record_storage import EXECUTION_SCOPE, SUBMIT_LOCK

_JOB_EXECUTION_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_JOB_EXECUTION_JOB_ID_RE = re.compile(r"^[0-9]+(?:_[0-9]+)?$")
_JOB_EXECUTION_TARGET_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")


def resolve_partition_walltime(
    arguments: JsonDict, target: str, partition: str, *, executor: Callable[..., JsonDict]
) -> tuple[str | None, JsonDict, str | None]:
    """Resolve Slurm's effective default for an omitted walltime."""
    fixture = arguments.get("fixture_partition_stdout")
    if fixture is not None:
        stdout = str(fixture)
    else:
        execution = executor(
            target=target,
            remote_command="scontrol show partition -o",
            timeout_seconds=int(arguments.get("timeout_seconds") or 60),
            tool_id="scontrol-partitions",
            side_effect_level="P3_remote_probe",
        )
        if execution.get("status") != "completed":
            return None, {"status": execution.get("status")}, "partition_limits_unavailable"
        stdout = str(execution.get("stdout") or "")
    requested = set(partition.split(","))
    rows = {}
    for line in stdout.splitlines():
        fields = dict(re.findall(r"(?:^|\s)(PartitionName|DefaultTime|MaxTime)=(\S+)", line))
        name = fields.get("PartitionName")
        if name in requested and name is not None:
            rows[name] = {"default_time": fields.get("DefaultTime"), "max_time": fields.get("MaxTime")}
    if set(rows) != requested or any(None in row.values() for row in rows.values()):
        return None, {"status": "unavailable", "partitions": rows}, "partition_limits_missing"
    details = {"status": "unavailable", "partitions": rows}
    effective_times: set[str] = set()
    for row in rows.values():
        default = str(row["default_time"]).upper()
        maximum = str(row["max_time"]).upper()
        effective = maximum if default == "NONE" else default
        limit_seconds = _partition_time_seconds(maximum)
        effective_seconds = _partition_time_seconds(effective)
        if (
            (maximum != "UNLIMITED" and limit_seconds is None)
            or (effective != "UNLIMITED" and effective_seconds is None)
            or (limit_seconds is not None and (
                effective_seconds is None or effective_seconds > limit_seconds
            ))
        ):
            return None, details, "partition_walltime_invalid"
        if effective_seconds is not None:
            hours, remainder = divmod(effective_seconds, 3600)
            minutes, seconds = divmod(remainder, 60)
            effective = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        effective_times.add(effective)
    if len(effective_times) != 1:
        return None, details, "partition_limits_conflicting"
    walltime = effective_times.pop()
    return walltime, {**details, "status": "resolved", "effective_walltime": walltime}, None


def _partition_time_seconds(value: str) -> int | None:
    return clock_duration_seconds(value) or None


def record_job_execution(
    arguments: JsonDict | None = None,
    *,
    run_id: str,
    command: str,
    target: str,
    status: str,
    job_id: str | None = None,
    execution_mode: str | None = None,
) -> JsonDict:
    """Persist a redacted execution receipt for bounded project operations.

    Project operations do not expose a ticket to the user, but a real remote
    mutation still needs an external, durable record.  The record intentionally
    contains no credentials, ticket material, command text, or remote paths.
    """

    if not _JOB_EXECUTION_RUN_ID_RE.fullmatch(run_id):
        raise ValueError("job_execution_run_id_invalid")
    if command != "md_engine_gromacs_run":
        raise ValueError("job_execution_command_not_allowed")
    if not _JOB_EXECUTION_TARGET_RE.fullmatch(target):
        raise ValueError("job_execution_target_invalid")
    if job_id is not None and not _JOB_EXECUTION_JOB_ID_RE.fullmatch(job_id):
        raise ValueError("job_execution_job_id_invalid")
    if not isinstance(status, str) or not status.strip():
        raise ValueError("job_execution_status_invalid")

    from chem_compute_core.execution_mode import (
        ExecutionMode,
        active_execution_mode,
        configured_execution_mode,
    )

    mode = execution_mode or (active_execution_mode() or configured_execution_mode()).value
    if mode not in {item.value for item in ExecutionMode}:
        raise ValueError("job_execution_mode_invalid")

    context = configured_authorization_context(arguments or {})
    recorded_at_ns = time.time_ns()
    payload: JsonDict = {
        "schema_version": "chem.compute.job-execution.v1",
        "run_id": run_id,
        "command": command,
        "target": target,
        "status": status,
        "job_id": job_id,
        "execution_mode": mode,
        "recorded_at_ns": recorded_at_ns,
    }
    from datetime import UTC, datetime

    from chem_compute_core.durable_state import DurableStateKey, DurableStateWriteRequest

    from chem_compute_ops.project_task_store import _task_authority_store

    identity = hashlib.sha256(str(context["project_root"]).encode()).hexdigest()
    key = DurableStateKey(scope=EXECUTION_SCOPE, entity_id=f"{identity}:{run_id}:{recorded_at_ns}")
    _task_authority_store(arguments or {}).compare_and_set(DurableStateWriteRequest(
        key=key, schema_ref=payload["schema_version"], expected_revision=0,
        payload=payload, recorded_at=datetime.now(UTC),
    ), retain_history=False)
    return {"status": "ok", "record_ref": f"chem-execution://{key.entity_id}", "record": payload}


def require_project_execution_mode(arguments: dict[str, Any]) -> Any:
    from chem_compute_core.execution_mode import (
        ExecutionMode,
        active_execution_mode,
        configured_execution_mode,
        normalize_execution_mode,
    )

    mode = normalize_execution_mode(
        arguments.get("execution_mode"),
        default=active_execution_mode() or configured_execution_mode(),
    )
    if mode is ExecutionMode.CONTROLLED:
        raise ValueError("controlled_project_automation_not_supported")
    return mode.value


def call_with_output_guard(handler: Callable[..., JsonDict], arguments: JsonDict) -> JsonDict:
    """Render single-file outputs privately, then publish with atomic no-clobber semantics."""
    raw = arguments.get("output_path")
    if not raw:
        return handler(arguments)
    destination = Path(str(raw)).expanduser().absolute()
    if destination.exists() or destination.is_symlink():
        return {"status": "BLOCK", "blockers": ["local_output_exists"]}
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging_root = Path(arguments.get("project_root") or os.environ.get("CHEM_COMPUTE_PROJECT_ROOT") or destination.parent)
    staging = Path(tempfile.mkdtemp(prefix=".chem-output-", dir=staging_root))
    staged = staging / destination.name
    result = handler({**arguments, "output_path": str(staged)})
    status = str(result.get("status", "")).lower()
    if (
        staged.is_file()
        and not staged.is_symlink()
        and status not in {"block", "blocked", "failed", "error", "invalid"}
    ):
        publication_method = "hardlink"
        try:
            os.link(staged, destination)
        except FileExistsError:
            return {
                "status": "BLOCK",
                "blockers": ["local_output_exists"],
                "staged_output": str(staged),
            }
        except OSError as exc:
            # exFAT and some mounted filesystems do not implement hard links.
            # Fall back to an exclusive create so we retain the no-clobber
            # guarantee while still publishing the requested output path.
            if destination.exists() or destination.is_symlink():
                return {
                    "status": "BLOCK",
                    "blockers": ["local_output_exists"],
                    "staged_output": str(staged),
                }
            descriptor = -1
            try:
                publication_method = "exclusive_copy"
                with staged.open("rb") as source:
                    descriptor = os.open(
                        destination,
                        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                        0o600,
                    )
                    with os.fdopen(descriptor, "wb") as target:
                        descriptor = -1
                        shutil.copyfileobj(source, target)
                        target.flush()
                        os.fsync(target.fileno())
            except FileExistsError:
                return {
                    "status": "BLOCK",
                    "blockers": ["local_output_exists"],
                    "staged_output": str(staged),
                }
            except OSError as copy_exc:
                if descriptor >= 0:
                    with contextlib.suppress(OSError):
                        os.close(descriptor)
                return {
                    "status": "BLOCK",
                    "blockers": ["local_output_materialization_failed"],
                    "staged_output": str(staged),
                    "error_type": type(copy_exc).__name__,
                    "error_message": str(copy_exc)[:240],
                    "hardlink_error_type": type(exc).__name__,
                }

        staged_aliases = {
            str(staged),
            str(staged.absolute()),
            str(staged.resolve()),
            os.path.realpath(staged),
        }
        staged_realpath = os.path.realpath(staged)

        def remap(value: Any) -> Any:
            if isinstance(value, dict):
                return {key: remap(item) for key, item in value.items()}
            if isinstance(value, list):
                return [remap(item) for item in value]
            if isinstance(value, str) and (
                value in staged_aliases or os.path.realpath(value) == staged_realpath
            ):
                return str(destination)
            return value

        result = remap(result)
        materialized = destination.read_bytes()
        result["output_receipt"] = {
            "schema_version": "chem.compute.local-output-materialization.v1",
            "status": "materialized",
            "requested_output_path": str(destination),
            "materialized_output_path": str(destination),
            "byte_size": len(materialized),
            "sha256": hashlib.sha256(materialized).hexdigest(),
            "publication_method": publication_method,
            "scientific_success": False,
        }
        # Downstream project readers require a relative path. Only the
        # publisher knows the final destination; never expose a staging path
        # or infer project membership from the output directory.
        with contextlib.suppress(ValueError, OSError, RuntimeError):
            project = resolve_project_root(optional_string(arguments.get("project_root")))
            assert_no_reparse_path(project, destination)
            relative = destination.resolve(strict=True).relative_to(project)
            if ".git" not in relative.parts and "\\" not in relative.as_posix():
                result["output_receipt"]["project_relative_path"] = relative.as_posix()
        shutil.rmtree(staging)
    elif not any(staging.iterdir()):
        staging.rmdir()
    return result


def local_output_block(tool: str, arguments: JsonDict) -> JsonDict | None:
    """Check known input writers before any directory creation or file write."""
    paths: list[Path] = []
    if tool == "vasp_input_bundle_compile" and arguments.get("write") is True:
        workdir = Path(str(arguments["workdir"]))
        paths = [workdir / name for name in ("INCAR", "KPOINTS", "runbook.md", "POSCAR", "POTCAR")]
    elif arguments.get("output_path"):
        paths = [Path(str(arguments["output_path"]))]
    output_dir = Path(str(arguments["output_dir"])) if arguments.get("output_dir") else None
    if not paths and output_dir is None:
        return None
    try:
        project = resolve_project_root(optional_string(arguments.get("project_root")))
    except AuthorizationTicketRootPolicyError as exc:
        return {"status": "BLOCK", "blockers": [exc.code]}
    if output_dir is not None and (project / "00_项目概览.md").is_file():
        from chem_compute_ops.project_layout import directory_path

        try:
            if tool == "md_engine_openmm_run":
                root = Path(configured_authorization_context({"project_root": str(project)})["evidence_root"])
                if output_dir.parent == root / "openmm" and re.fullmatch(
                    r"[a-z0-9][a-z0-9_.-]{0,127}", output_dir.name
                ):
                    assert_no_reparse_path(root, output_dir)
                else:
                    directory_path(project, output_dir)
            else:
                directory_path(project, output_dir)
        except AuthorizationTicketRootPolicyError as exc:
            return {"status": "BLOCK", "blockers": [exc.code]}
        except ValueError as exc:
            return {"status": "BLOCK", "blockers": [str(exc)]}
    for path in paths:
        resolved = path.resolve()
        if (project / "00_项目概览.md").is_file() and (project / "03_计算").is_dir():
            from chem_compute_ops.project_layout import material_path

            try:
                material_path(project, path)
            except ValueError as exc:
                return {"status": "BLOCK", "blockers": [str(exc)]}
        if not resolved.is_relative_to(project):
            return {"status": "BLOCK", "blockers": ["local_output_outside_project"]}
        if tool == "vasp_input_bundle_compile":
            # Content-aware conflict checks and exclusive publication belong to
            # this fixed writer. It may reuse complete identical files on retry.
            # Check the lexical path too: resolve() alone hides in-project links.
            try:
                assert_no_reparse_path(project, path.absolute())
            except (AuthorizationTicketRootPolicyError, ValueError):
                return {"status": "BLOCK", "blockers": ["local_output_path_invalid"]}
            continue
        if path.exists() or path.is_symlink():
            return {
                "status": "BLOCK",
                "blockers": ["local_output_exists"],
                "message": "Use a new task/output path; project input generation never overwrites files.",
            }
    return None


def submission_input_guard(
    remote_root: Any, workdir: Any, input_hashes: Any, protected_outputs: Any, protected_symlink_paths: Any=()
) -> Any:
    return [
        "set -euo pipefail",
        f"root=$(readlink -f -- {quote_linux(remote_root)})",
        f"path=$(readlink -f -- {quote_linux(workdir)})",
        'case "$path" in "$root"/*) ;; *) exit 64;; esac',
        'cd -- "$path"',
        *[
            f"test ! -e {quote_linux(name)}; test ! -L {quote_linux(name)}"
            for name in protected_outputs
        ],
        *[
            f"test ! -L {quote_linux(name)}; test -s {quote_linux(name)}; printf '%s  %s\\n' {quote_linux(digest)} {quote_linux(name)} | sha256sum --status -c -"
            for name, digest in input_hashes.items()
        ],
        *[f"test ! -L {quote_linux(name)}" for name in protected_symlink_paths],
    ]


def submission_receipt_owned_by_caller(arguments: JsonDict) -> bool:
    """Internal same-operation handoff; public MCP schemas reject this field."""
    return arguments.get("_submission_receipt_owner") == {
        key: arguments.get(key) for key in (
            "run_id", "project_lease_path", "target", "engine", "workdir", "resources")
    }


def active_queue_guard(workdir: str, logical_id: str = "") -> tuple[str, ...]:
    """Recheck this task under the remote workdir reservation."""
    requested_workdir = quote_linux(workdir.rstrip("/"))
    return (
        "submission_blocker=scheduler_observation_failed",
        'if [[ ${queue_conflict_rows+x} ]]; then queue_rows="$queue_conflict_rows"; else '
        f"queue_rows=$({active_queue_command(count_nodes=False)}); fi",
        'while IFS= read -r queue_row; do',
        '    if [[ -z "$queue_row" ]]; then continue; fi',
        '    [[ "$queue_row" == *"|"* ]] || exit 1',
        '    active_name=${queue_row%%|*}',
        '    active_workdir=${queue_row#*|}',
        '    active_workdir=${active_workdir%/}',
        f'    if [[ "$active_workdir" == "$path" || "$active_workdir" == {requested_workdir} ]]; then',
        '        submission_blocker=existing_active_job_same_workdir',
        '        exit 1',
        '    fi',
        *([
            f'    if [[ "$active_name" == {quote_linux(logical_id)} ]]; then',
            '        submission_blocker=existing_active_job_same_logical_task_id',
            '        exit 1',
            '    fi',
        ] if logical_id else []),
        'done <<< "$queue_rows"',
    )


def submission_reservation_guard(*, new_array_control: bool = False) -> tuple[str, ...]:
    """Allow one scheduler attempt per directory, including across submission adapters."""
    return (
        f"submit_lock_name={quote_linux(SUBMIT_LOCK)}",
        f"new_array_control={int(new_array_control)}",
        r"""set -euo pipefail
submission_blocker=remote_submit_workdir_invalid
submission_started=0
previous_submission=0
acquired_locks=()
acquire_submit_lock() {
    local lock="$1/$submit_lock_name"
    if mkdir -- "$lock"; then
        acquired_locks+=("$lock")
    else
        if test -e "$lock" || test -L "$lock"; then
            previous_submission=1
            printf '%s\n' SUBMISSION_ALREADY_ATTEMPTED >&2
        fi
        exit 65
    fi
}
finish_submit() {
    local exit_status=$? lock
    if (( exit_status == 0 || submission_started )); then
        return
    fi
    for lock in ${acquired_locks[@]+"${acquired_locks[@]}"}; do
        rmdir -- "$lock" || return
    done
    # Array preparation uses exclusive mkdir. Only undo that empty directory
    # on capacity deferral, while still in the original locked directory.
    if (( new_array_control )) && [[ "$submission_blocker" == project_concurrency_limit_reached ]]; then
        [[ ! -L "$guarded_workdir" && . -ef "$guarded_workdir" ]] || return
        rmdir -- "$guarded_workdir" || return
    fi
    if (( ! previous_submission )); then
        printf 'CHEM_COMPUTE_SUBMIT_BLOCKED:%s\n' "$submission_blocker" >&2
        exit 69
    fi
}
trap finish_submit EXIT""",
    )


def submit_job_script(
    *,
    target: str,
    workdir: str,
    remote_root: str,
    script: str,
    input_hashes: dict[str, str],
    protected_outputs: list[str],
    protected_symlink_paths: tuple[str, ...] = (),
    timeout_seconds: int,
    executor: Callable[..., JsonDict],
    maximum_project_nodes: int | None = None,
    requested_nodes: int = 1,
    scheduler_dependency: str = "",
    pre_submit_guard: tuple[str, ...] = (),
    reviewed_script_sha256: str | None = None,
    submission_script_file: str | None = None,
    script_preparation: tuple[str, ...] = (),
    scheduler_options: tuple[str, ...] = (),
    script_arguments: tuple[str, ...] = (),
    prepare_only: bool = False,
    new_array_control: bool = False,
) -> JsonDict:
    """Atomically reserve a fresh workdir and submit without replacing any output."""
    workdir_guard = [
        f"root=$(readlink -f -- {quote_linux(remote_root)})",
        f"path=$(readlink -f -- {quote_linux(workdir)})",
        'case "$path" in "$root"/*) ;; *) echo REMOTE_PATH_OUTSIDE_ROOT >&2; exit 64;; esac',
        'cd -- "$path"',
    ]
    output_guard = {
        name:
            f"{{ test ! -e {quote_linux(name)} && test ! -L {quote_linux(name)}; }} || {{ echo EXISTING_OUTPUT >&2; exit 66; }}"
        for name in protected_outputs
    }
    input_guard = [
        *[
            f"test ! -L {quote_linux(name)}; test -s {quote_linux(name)}; printf '%s  %s\\n' {quote_linux(digest)} {quote_linux(name)} | sha256sum --status -c -"
            for name, digest in input_hashes.items()
        ],
        *[
            f"test ! -L {quote_linux(name)} || {{ echo UNSAFE_SYMLINK >&2; exit 67; }}"
            for name in protected_symlink_paths
        ],
    ]
    # Queue waiting must not turn a previously checked input into an unchecked run.
    transport_guard = []
    if reviewed_script_sha256 is None:
        # Slurm opens explicitly named stdout/stderr before the batch starts.
        # They must be absent at submission, but can exist at startup; scientific
        # outputs still must be absent and log paths must remain non-symlinks.
        scheduler_outputs = {
            match.group(1) for line in script.splitlines()
            if (match := re.fullmatch(r"#SBATCH\s+--(?:output|error)=([^\s]+)\s*", line))
        }
        startup_outputs = [
            f"test ! -L {quote_linux(name)}" if name in scheduler_outputs else guard
            for name, guard in output_guard.items()
        ]
        startup = "set -euo pipefail\n" + "\n".join([*workdir_guard, *startup_outputs, *input_guard]) + "\n"
        if "set -euo pipefail\n" not in script:
            raise ValueError("project submission script lacks the startup guard marker")
        script = script.replace("set -euo pipefail\n", startup, 1)
    else:
        if hashlib.sha256(script.encode("utf-8")).hexdigest() != reviewed_script_sha256:
            raise ValueError("reviewed_slurm_script_sha256_mismatch")
        transport_guard = [
            f"reviewed_payload={quote_linux(script)}",
            'digest=$(printf %s "$reviewed_payload" | sha256sum)',
            f'test "${{digest%% *}}" = {quote_linux(reviewed_script_sha256)}',
            # Slurm environment variables can override the validated script directives.
            'for name in "${!SBATCH_@}" SLURM_CLUSTERS; do unset "$name"; done',
        ]
    from chem_compute_core.slurm_queue import (
        CLEAR_SLURM_DEPENDENCY_ENV,
        project_queue_guard,
        validate_dependency,
    )

    validate_dependency(scheduler_dependency)
    queue_guard = (
        project_queue_guard(remote_root, maximum_project_nodes, requested_nodes)
        if maximum_project_nodes is not None
        else []
    )
    if submission_script_file is not None:
        script_args = " ".join(quote_linux(value) for value in script_arguments)
        submit_command = f'job=$(sbatch "${{sbatch_args[@]}}" {quote_linux(submission_script_file)} {script_args})'
    elif reviewed_script_sha256 is not None:
        submit_command = 'job=$(printf %s "$reviewed_payload" | sbatch "${sbatch_args[@]}")'
    else:
        submit_command = f'job=$(printf %s {quote_linux(script)} | sbatch "${{sbatch_args[@]}}")'
    options = " ".join(quote_linux(option) for option in scheduler_options)
    guard = [
        *submission_reservation_guard(new_array_control=new_array_control),
        *workdir_guard,
        'guarded_workdir="$path"',
        "submission_blocker=remote_submit_lock_failed",
        'acquire_submit_lock "$guarded_workdir"',
        "submission_blocker=submit_queue_guard_failed",
        *queue_guard,
        "submission_blocker=pre_submit_guard_failed",
        *pre_submit_guard,
        "submission_blocker=remote_submit_workdir_invalid",
        *workdir_guard,
        'test "$path" = "$guarded_workdir"',
        "submission_blocker=submit_input_or_output_guard_failed",
        *output_guard.values(),
        *input_guard,
        CLEAR_SLURM_DEPENDENCY_ENV,
        'sbatch_args=(--parsable --chdir="$path")',
        *([f'sbatch_args+=(--dependency={quote_linux(scheduler_dependency)} --kill-on-invalid-dep=yes)']
          if scheduler_dependency else []),
        f"sbatch_args+=({options})",
        "submission_blocker=submit_script_guard_failed",
        *transport_guard,
        *script_preparation,
        *([
            'for lock in "${acquired_locks[@]}"; do rmdir -- "$lock"; done',
            "printf '%s\\n' CHEM_COMPUTE_SCRIPT_GENERATED",
            "exit 0",
        ] if prepare_only else []),
        "submission_started=1",
        submit_command,
        f'printf "%s\\n" "$job" > {SUBMIT_LOCK}/job-id',
        'printf "%s\\n" "$job"',
    ]
    body = "\n".join(guard)
    transport = {"remote_command": "bash -lc " + quote_linux(body)}
    if new_array_control and len(transport["remote_command"].encode()) > 64 * 1024:
        # A full array's startup checks can exceed the SSH argv limit.
        # Parse the entire group before acquiring any lock. An incomplete
        # stream must never execute a prefix of the submission protocol.
        transport = {"remote_command": "bash -ls", "stdin_text": "{\n" + body + "\n} </dev/null\n"}
    try:
        execution = executor(
            target=target,
            **transport,
            timeout_seconds=timeout_seconds,
            tool_id="jobsub-generate" if prepare_only else "sbatch",
            side_effect_level="P4_remote_file_write" if prepare_only else "P5_remote_scheduler_write",
        )
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        execution = {"status": "unknown", "error": type(exc).__name__}
    if not isinstance(execution, dict):
        execution = {"status": "unknown", "error": "submission_receipt_missing"}
    stdout = execution["stdout"].strip() if isinstance(execution.get("stdout"), str) else ""
    match = re.fullmatch(f"({SLURM_JOB_NUMBER}){SLURM_CLUSTER_SUFFIX}", stdout) if len(stdout) <= 128 else None
    complete = complete_remote_receipt(execution)
    candidate = match.group(1) if match else None
    job_id = (candidate if not prepare_only and complete
              and not scheduler_receipt_conflict(execution, candidate, target) else None)
    if (prepare_only and complete and stdout == "CHEM_COMPUTE_SCRIPT_GENERATED"
            and scheduler_transport_matches(execution, target) and not dispatch_may_have_started(execution)
            and "CHEM_COMPUTE_SUBMIT_BLOCKED:" not in str(execution.get("stderr") or "")):
        status, blockers = "generated", []
    elif prepare_only:
        status, blockers = "blocked", ["jobsub_generation_failed"]
    elif job_id is not None:
        status, blockers = "submitted", []
    elif rejection := submission_guard_rejection(execution, target):
        status, blockers = "blocked", [rejection]
    else:
        status, blockers = "uncertain", ["submission_not_confirmed_check_remote_lock_before_retry"]
    result = {
        "status": status,
        "slurm_script": script,
        "execution": execution,
        "submission_attempted": status not in {"blocked", "generated"} and not prepare_only,
        "submission_performed": status == "submitted",
        "submission_uncertain": status == "uncertain",
        "job_id": job_id,
        "can_submit": status == "submitted",
        "side_effect_level": "P4_remote_file_write" if prepare_only else "P5_remote_scheduler_write",
        "blockers": blockers,
    }
    if status == "uncertain":
        result.update(retry_permitted=False, next_action="reconcile")
        if hints := unconfirmed_job_ids(execution, candidate):
            result["unconfirmed_job_ids"] = hints
    elif blockers == ["project_concurrency_limit_reached"]:
        result.update(retry_permitted=True, next_action="retry_when_project_capacity_available")
    return result
