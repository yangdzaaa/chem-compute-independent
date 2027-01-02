"""File and scheduler ports used by ordinary project engine adapters.

This composes the existing input staging, project submission reservation, Slurm
parser, log tail and artifact identity protocols. It never starts MCP or Codex.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import uuid
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from time import monotonic
from typing import Any, cast

from chem_compute_core.collection_source_attestation import RemoteCollectionObservationV1
from chem_compute_core.file_output import write_new_bytes
from chem_compute_core.runtime_support import (
    JsonDict,
    local_command_path,
    quote_linux,
    quote_linux_args,
    run_process,
    run_remote_process,
    run_remote_snapshot_process,
)

from chem_compute_ops._file_lock import project_file_lock
from chem_compute_ops.job_execution import active_queue_guard, submit_job_script
from chem_compute_ops.project_authorization import (
    assert_no_reparse_path,
    configured_authorization_context,
    record_project_execution,
    validate_project_lease_scope,
)
from chem_compute_ops.project_remote_inputs import (
    scoped_paths,
    stage_new_remote_files,
    valid_remote_root,
)
from chem_compute_ops.project_task_store import latest_task, submission_inputs_match
from chem_compute_ops.remote_artifact_manifest import (
    artifact_manifest_command,
    parse_artifact_manifest,
)
from chem_compute_ops.remote_log_tail import build_remote_log_tail_command, decode_remote_log_tails
from chem_compute_ops.remote_observation import (
    SLURM_ALLOCATION_MISMATCH,
    complete_remote_receipt,
    matches_submission_window,
    run_observation,
)
from chem_compute_ops.remote_slurm_monitor import (
    SLURM_TERMINAL_STATES,
    cancelled_before_start,
    confirmed_slurm_state,
    remote_slurm_monitor_snapshot,
)
from chem_compute_ops.task_record_storage import (
    compact_analysis_payload,
    incomplete_collection_names,
)


def _restart_counters(row: JsonDict) -> set[str]:
    """Use the controller and accounting spellings, excluding Slurm placeholders."""
    return {
        value.lstrip("0") or "0" for key in ("restarts", "Restarts", "RestartCnt")
        if re.fullmatch("[0-9]+", value := str(row.get(key))) and value not in {"4294967294", "4294967295"}
    }


def _allocation_start(row: JsonDict) -> str | None:
    """Pending StartTime is a forecast. Missing timestamps are not identities."""
    stamp = row.get("StartTime")
    if row.get("allocation_epoch") and isinstance(stamp, str) and re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", stamp
    ):
        return stamp
    return None


def _valid_artifact_name(name: str) -> bool:
    return (isinstance(name, str) and bool(name) and name != "." and "\\" not in name
            and "\0" not in name and not Path(name).is_absolute() and not Path(name).drive
            and ".." not in Path(name).parts and Path(name).as_posix() == name)


def file_identity(path: Path) -> JsonDict:
    digest = hashlib.sha256()
    size = 0
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    if not stat.S_ISREG(path.stat(follow_symlinks=False).st_mode):
        raise ValueError("file_identity_requires_regular_file")
    with os.fdopen(os.open(path, flags | getattr(os, "O_BINARY", 0)), "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("file_identity_requires_regular_file")
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
        after = os.fstat(stream.fileno())
    current = path.stat(follow_symlinks=False)
    def version(value):
        return (value.st_dev, value.st_ino, value.st_mode, value.st_size, value.st_mtime_ns, value.st_ctime_ns)
    if version(before) != version(after) or version(after) != version(current) or size != after.st_size:
        raise ValueError("file_changed_during_identity_capture")
    return {"sha256": digest.hexdigest(), "bytes": size}


def _publish_verified_output(staged: Path, destination: Path, identity: JsonDict) -> bool:
    """Stream the manifest's exact byte count to a private sibling, then link exclusively."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    digest = hashlib.sha256()
    remaining = identity["bytes"]
    with os.fdopen(os.open(staged, flags | getattr(os, "O_BINARY", 0)), "rb") as source:
        metadata = os.fstat(source.fileno())
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != remaining:
            return False
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, prefix=".chem-collect-", delete_on_close=False,
        ) as output:
            while remaining:
                block = source.read(min(remaining, 1024 * 1024))
                if not block or output.write(block) != len(block):
                    return False
                digest.update(block)
                remaining -= len(block)
            if source.read(1) or digest.hexdigest() != identity["sha256"]:
                return False
            output.flush()
            os.fsync(output.fileno())
            output.close()
            os.link(output.name, destination)
    return True


def source_inputs_current(project: Path, identity: JsonDict) -> bool:
    for relative, expected in identity.items():
        path = project / relative
        try:
            assert_no_reparse_path(project, path)
            if not path.is_file() or file_identity(path)["sha256"] != expected.get("sha256"):
                return False
        except (OSError, ValueError):
            return False
    return bool(identity)


def file_observation(path: Path) -> list[int]:
    """Change signal only; a content identity is still required at execution."""
    value = path.stat(follow_symlinks=False)
    return [value.st_dev, value.st_ino, value.st_mode, value.st_size,
            value.st_mtime_ns, value.st_ctime_ns]


def _changed_collection_files(
    project: Path, workdir: Path, identities: JsonDict, versions: dict[str, list[int]],
) -> list[str]:
    """Check the group after hashing/publishing siblings, never reuse a previous call's digest."""
    changed = []
    rehashed = False
    for name, expected in identities.items():
        path = workdir / name
        try:
            assert_no_reparse_path(project, path)
            current = file_observation(path)
            # POSIX ctime records rewrites even when mtime and size are restored.
            # On Windows ctime can denote creation, so keep the full readback.
            # New downloads were hashed on the private staging side. Their
            # first public observation must be bound to a fresh destination hash.
            if versions.get(name) != current or os.name == "nt":
                rehashed = True
                versions[name] = current
                if file_identity(path) != expected:
                    changed.append(name)
        except (OSError, RuntimeError, ValueError):
            changed.append(name)
    if rehashed:
        # A late rehash can itself take time. Do not chase a moving target.
        for name in identities:
            if name in changed:
                continue
            try:
                path = workdir / name
                assert_no_reparse_path(project, path)
                if file_observation(path) != versions[name]:
                    changed.append(name)
            except (OSError, RuntimeError, ValueError):
                changed.append(name)
    return changed


def source_observations_current(project: Path, observations: JsonDict) -> bool:
    try:
        for relative, expected in observations.items():
            path = project / relative
            assert_no_reparse_path(project, path)
            if file_observation(path) != expected:
                return False
    except (OSError, ValueError):
        return False
    return bool(observations)


def _blocked(code: str, **values: Any) -> JsonDict:
    return {"status": "blocked", "blockers": [code], "execution_allowed": False,
            "can_submit": False, **values}


def _interrupted_collection(failure: JsonDict, names: list[str], **details: Any) -> JsonDict:
    """Retain the verified manifest even when no file could be published."""
    return {
        **failure, **details, "next_action": "collect", "files_written": False,
        "output_collected": False, "output_parsed": False,
        "collection_status": "interrupted",
        "collect_executed": "transfer" in details and details["transfer"]["status"] != "not_required",
        "collection": {"collection_status": "interrupted", "expected_names": sorted(names)},
    }


def _invalidated_collection(code: str, original: JsonDict) -> JsonDict:
    """The recorded local group no longer verifies. Preserve its retry scope."""
    return _interrupted_collection(
        _blocked(code), list(original), output_identity={}, output_origin=None,
    )


def _signature(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode()).hexdigest()


def resource_configuration(arguments: JsonDict) -> JsonDict:
    values = {key: arguments.get(key) for key in (
        "engine", "backend", "target", "remote_root", "remote_workdir", "resources",
        "module", "executable", "launcher", "mpi_type", "mpi_library", "stack_limit", "project_lease_path",
        "job_name", "input_file", "jobsub", "deffnm", "scheduler_dependency",
    )}
    input_file = values.get("input_file")
    if input_file:
        values["input_file"] = Path(input_file).name
    if values.get("engine") == "gromacs":
        values["engine"] = "md"
    return values


def project_files_lock(arguments: JsonDict) -> Path:
    context = configured_authorization_context(arguments)
    root = str(Path(arguments["project_root"]).resolve())
    directory = Path(context["evidence_root"]) / "project-file-revisions" / hashlib.sha256(root.encode()).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    return directory / "project-files"


class ProjectExecutionRuntime:
    """Production file/remote port injected into engine-specific adapters."""

    def __init__(self, *, executor: Any=run_remote_process, transfer: Any=run_process,
                 snapshot_executor: Any=None, recovery_constraints: Any=None,
                 recovery_constraint_geometry: Any=None) -> None:
        def execute(**kwargs: Any) -> Any:
            kwargs.setdefault("expected_outputs", [])
            return executor(**kwargs)
        self.executor = execute
        self._default_executor = execute
        self.snapshot_executor = snapshot_executor or (
            run_remote_snapshot_process if executor is run_remote_process else None
        )
        self.transfer = transfer
        self.recovery_constraints = recovery_constraints
        self.recovery_constraint_geometry = recovery_constraint_geometry

    def run_remote_process(self, *args: Any, **kwargs: Any) -> Any:
        return self.executor(*args, **kwargs)

    def run_process(self, *args: Any, **kwargs: Any) -> Any:
        return self.transfer(*args, **kwargs)

    @staticmethod
    def record_job_execution(*args: Any, **kwargs: Any) -> Any:
        from chem_compute_ops.job_execution import record_job_execution
        return record_job_execution(*args, **kwargs)

    @staticmethod
    def authorization_record_execution(*args: Any, **kwargs: Any) -> Any:
        from chem_compute_ops.project_authorization import authorization_record_execution
        return authorization_record_execution(*args, **kwargs)

    record_project_execution = staticmethod(record_project_execution)
    validate_project_lease_scope = staticmethod(validate_project_lease_scope)

    @staticmethod
    def validate_authorization_ticket_scope(*args: Any, **kwargs: Any) -> Any:
        from chem_compute_ops.project_authorization import validate_authorization_ticket_scope
        return validate_authorization_ticket_scope(*args, **kwargs)

    build_remote_log_tail_command = staticmethod(build_remote_log_tail_command)
    decode_remote_log_tails = staticmethod(decode_remote_log_tails)

    @staticmethod
    def parse_sacct_jobs(*args: Any, **kwargs: Any) -> Any:
        from chem_compute_ops.remote_observation import parse_sacct_jobs
        return parse_sacct_jobs(*args, **kwargs)

    @staticmethod
    def directory_path(*args: Any, **kwargs: Any) -> Any:
        from chem_compute_ops.project_layout import directory_path
        return directory_path(*args, **kwargs)

    def recover_geometry(self, arguments: dict[str, Any], source: Any, record: Any, engine: Any) -> Any:
        from chem_compute_ops.project_recovery import recover_final_geometry

        return recover_final_geometry(self, arguments, source, record, engine)

    def prepare(self, arguments: JsonDict, sources: dict[str, Path], checker: Any) -> JsonDict:
        project = Path(arguments["project_root"]).resolve()
        workdir = Path(arguments["workdir"]).resolve()
        if workdir == project or not workdir.is_relative_to(project):
            return _blocked("prepared_bundle_outside_run")
        lock = project_files_lock(arguments)
        with project_file_lock(lock):
            previous = latest_task(arguments) or {}
            previous_bundle = (previous.get("preparation_plan") or {}).get("local_bundle_dir")
            if previous_bundle and Path(previous_bundle).resolve() == workdir:
                for name, expected in previous.get("input_identity", {}).items():
                    prior_file = workdir / name
                    if not prior_file.is_file() or prior_file.is_symlink() or file_identity(prior_file)["sha256"] != expected.get("sha256"):
                        return _blocked("sealed_bundle_changed_create_next_run")
            contents: dict[str, bytes] = {}
            original: JsonDict = {}
            source_identity: JsonDict = {}
            source_observations: JsonDict = {}
            if not sources or len(sources) > 64:
                return _blocked("source_input_file_count_invalid")
            for name, path in sources.items():
                if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,159}", name):
                    return _blocked("input_basename_invalid")
                path = Path(path)
                assert_no_reparse_path(project, path)
                path = path.resolve()
                if not path.is_relative_to(project) or not path.is_file():
                    return _blocked("source_input_outside_project_or_missing")
                before = path.stat()
                if before.st_size > 128 * 1024 * 1024:
                    return _blocked("input_snapshot_byte_budget_exceeded")
                if sum(len(value) for value in contents.values()) + before.st_size > 256 * 1024 * 1024:
                    return _blocked("input_snapshot_byte_budget_exceeded")
                data = path.read_bytes()
                after = path.stat()
                if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                    after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns
                ):
                    return _blocked("source_input_changed_during_prepare")
                contents[name] = data
                original[name] = path
                source_identity[path.relative_to(project).as_posix()] = {
                    "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
                }
                source_observations[path.relative_to(project).as_posix()] = [
                    after.st_dev, after.st_ino, after.st_mode, after.st_size,
                    after.st_mtime_ns, after.st_ctime_ns]
            if not contents:
                return _blocked("source_input_files_required")
            expected_bundle = arguments.get("_expected_bundle_identity")
            if expected_bundle is not None and expected_bundle != {
                name: {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
                for name, data in contents.items()
            }:
                return _blocked("recovered_input_changed_before_check")
            checks = checker(contents, arguments)
            if checks.get("blockers"):
                return {**checks, "status": "blocked", "can_submit": False,
                        "source_input_identity": source_identity}
            identity = {name: source_identity[path.relative_to(project).as_posix()]
                        for name, path in original.items()}
            effective = {**arguments, "input_file": checks.get("input_file") or arguments.get("input_file")}
            check_id = "check." + _signature({"inputs": identity,
                "configuration": resource_configuration(effective), "checks": checks})
            plan = {"local_bundle_dir": str(workdir), "source_input_identity": source_identity,
                    "source_input_observations": source_observations,
                    "checked_at": datetime.now(UTC).isoformat(),
                    "input_identity": identity, "check_id": check_id, "check": checks,
                    "configuration_sha256": _signature(resource_configuration(effective)),
                    "engine_adapter_version": checks.get("engine_adapter_version"),
                    "input_file": checks.get("input_file")}
            if arguments.get("execute") is not True:
                return {**checks, "status": "planned", "can_submit": False,
                        "input_identity": identity, "source_input_identity": source_identity,
                        "preparation_plan": plan, "prepare_executed": False}
            files_written = False
            if workdir.exists():
                if not workdir.is_dir() or workdir.is_symlink() or (
                    {path.name for path in workdir.iterdir()} != set(contents)
                    or any(not path.is_file() or path.is_symlink()
                           or file_identity(path) != identity[path.name] for path in workdir.iterdir())
                ):
                    return _blocked("sealed_bundle_changed_create_next_run")
            else:
                workdir.parent.mkdir(parents=True, exist_ok=True)
                staging = Path(tempfile.mkdtemp(prefix=".chem-input-", dir=workdir.parent))
                try:
                    for name, data in contents.items():
                        write_new_bytes(staging / name, data)
                    if not source_observations_current(project, source_observations):
                        return _blocked("source_input_changed_during_prepare")
                    # The project lock also serializes cooperative bundle
                    # publication. A conflicting non-cooperative directory is
                    # never replaced, even when empty.
                    if workdir.exists():
                        return _blocked("run_directory_created_during_prepare")
                    os.rename(staging, workdir)
                    files_written = True
                finally:
                    if staging.exists():
                        shutil.rmtree(staging)
            if not source_observations_current(project, source_observations):
                return _blocked("source_input_changed_during_prepare")
            return {**checks, "status": "prepared", "can_submit": checks.get("can_submit", True),
                    "workdir": str(workdir), "input_file": checks.get("input_file"),
                    "input_identity": identity, "source_input_identity": source_identity,
                    "check_id": check_id, "preparation_plan": plan,
                    "files_written": files_written,
                    "prepare_executed": True, "prepare_stages": {
                        "local_inputs_ready": True, "readback_verified": True,
                        "remote_inputs_staged": False,
                    }, "scientific_qualification_passed": False, "publication_ready": False}

    def check_prepared(self, arguments: JsonDict) -> tuple[JsonDict | None, JsonDict]:
        record = latest_task(arguments) or {}
        plan = record.get("preparation_plan") or {}
        if not plan.get("check_id") or plan.get("check", {}).get("blockers"):
            return _blocked("checked_input_revision_required"), record
        if plan.get("check", {}).get("can_submit") is not True:
            return _blocked("prepared_execution_configuration_incomplete"), record
        if not submission_inputs_match(arguments, record.get("input_identity")):
            return _blocked("expected_input_identity_mismatch"), record
        if not source_inputs_current(Path(arguments["project_root"]), plan.get("source_input_identity") or {}):
            return _blocked("source_inputs_changed_check_stale", check_stale=True), record
        if plan.get("configuration_sha256") != _signature(resource_configuration(arguments)):
            return _blocked("execution_configuration_changed_check_stale", check_stale=True), record
        bundle = Path(plan["local_bundle_dir"])
        contents = {}
        for name, expected in record.get("input_identity", {}).items():
            path = bundle / name
            before = file_observation(path) if path.is_file() else None
            if path.is_symlink() or before is None:
                return _blocked("sealed_input_identity_changed"), record
            data = path.read_bytes()
            if (hashlib.sha256(data).hexdigest() != expected.get("sha256")
                    or file_observation(path) != before):
                return _blocked("sealed_input_identity_changed"), record
            contents[name] = data
        remote_dependencies = plan.get("check", {}).get("remote_input_identity") or {}
        if remote_dependencies:
            try:
                current = self.inspect_dependencies(arguments, list(remote_dependencies),
                    plan["check"].get("remote_dependency_roots") or [])
            except ValueError as exc:
                return _blocked("remote_input_dependency_unverified", reason=str(exc)), record
            if current != remote_dependencies:
                return _blocked("remote_input_dependency_changed_check_stale", check_stale=True), record
        return None, {**record, "_prepared_contents": contents,
                      "_prepared_configuration_sha256": _signature(resource_configuration(arguments))}

    def _observed_owner(self, arguments: JsonDict) -> str | None:
        receipt = run_observation(self.executor, target=arguments.get("target"), remote_command="id -un",
            timeout_seconds=30, tool_id="project-owner", side_effect_level="P3_remote_probe")
        owner = str(receipt.get("stdout") or "").strip()
        if not complete_remote_receipt(receipt) or not re.fullmatch(r"[A-Za-z0-9_.-]+", owner):
            return None
        return owner

    def submit(self, arguments: JsonDict, script: str, protected_outputs: list[str]) -> JsonDict:
        failure, record = self.check_prepared(arguments)
        if failure:
            return failure
        if arguments.get("backend", "remote") == "local":
            from chem_compute_ops.project_local_run import submit_local_run

            return submit_local_run(arguments, record, protected_outputs)
        workdir = str(arguments.get("remote_workdir") or "")
        scoped_paths(arguments, workdir)
        if arguments.get("execute") is not True or arguments.get("dry_run") is True:
            return {"status": "planned", "can_submit": True, "slurm_script": script,
                    "input_identity": record["input_identity"], "submit_executed": False}
        authorization = validate_project_lease_scope(
            arguments, target=arguments.get("target"), engine=arguments["engine"], operation="submit",
            remote_paths=[workdir], resources=dict(arguments.get("resources") or {}),
        )
        if authorization.get("status") != "authorized":
            return _blocked("project_lease_required", authorization=authorization,
                            blockers=authorization.get("blockers") or ["project_lease_required"])
        owner = self._observed_owner(arguments)
        if owner is None:
            return _blocked("remote_user_identity_unavailable")
        bundle = Path((record.get("preparation_plan") or {})["local_bundle_dir"])
        staged = stage_new_remote_files({**arguments, "run_id": "stage." + uuid.uuid4().hex,
                                        "max_input_file_bytes": 128_000_000,
                                        "_stream_remote_script": True}, self.executor,
            {name: bundle / name for name in record["input_identity"]},
            engine=arguments["engine"], action="project_workbench_stage",
            contents=record["_prepared_contents"])
        if staged.get("status") not in {"staged", "prepared", "completed"} or staged.get("blockers"):
            return {**staged, "status": "blocked", "can_submit": False}
        receipt_args = {**arguments, "project_lease_path": authorization["lease_path"],
                        "lease_id": authorization["lease_id"], "operation": "submit",
                        "action": "project_workbench_submit", "task_path": workdir,
                        "remote_paths": [workdir],
                        "run_id": str(arguments.get("run_id") or "project.submit." + uuid.uuid4().hex)}
        started = record_project_execution({**receipt_args, "event": "started", "status": "started"})
        if started.get("status") != "ok":
            return _blocked("project_execution_receipt_failed", authorization=started)
        result = submit_job_script(
            target=arguments["target"], workdir=workdir, remote_root=arguments["remote_root"],
            script=script, input_hashes={name: item["sha256"] for name, item in record["input_identity"].items()},
            protected_outputs=protected_outputs,
            timeout_seconds=int(arguments.get("timeout_seconds") or 120), executor=self.executor,
            maximum_project_nodes=(authorization.get("resource_limits") or {}).get("max_concurrent_nodes"),
            requested_nodes=int((arguments.get("resources") or {}).get("nodes", 1)),
            scheduler_dependency=str(arguments.get("scheduler_dependency") or ""),
            pre_submit_guard=active_queue_guard(workdir, str(arguments.get("logical_task_id") or "")),
        )
        from chem_compute_ops.project_authorization_records import record_scheduler_outcome

        finished = record_scheduler_outcome(record_project_execution, {**receipt_args, "event": "completed" if result.get("job_id") else "failed",
            "status": result["status"], "job_id": result.get("job_id")})
        try:
            scheduler_identity = self.capture_scheduler_identity(arguments, result.get("job_id"), owner=owner)
        except (OSError, ValueError, TimeoutError) as exc:
            scheduler_identity = {"owner": owner, "job_id": result.get("job_id"),
                                  "observation_error": type(exc).__name__}
        return {**result, "submit_executed": result.get("submission_performed", False),
                "scheduler_accepted": bool(result.get("job_id") and result.get("submission_performed")),
                "input_identity": record["input_identity"], "staging": staged,
                "execution_record": finished, "scheduler_identity": scheduler_identity,
                "scientific_qualification_passed": False}

    def capture_scheduler_identity(self, arguments: dict[str, Any], job_id: Any, *, owner: Any=None) -> Any:
        workdir = str(arguments.get("remote_workdir") or "")
        if owner is None:
            owner = self._observed_owner(arguments)
        scheduler_identity = {"owner": owner, "target": arguments["target"], "workdir": workdir,
                              "job_id": job_id, "submission_received_at_utc": datetime.now(UTC).isoformat()}
        if job_id:
            snapshot = remote_slurm_monitor_snapshot({**arguments, "job_ids": [job_id], "_executor": self.executor,
                                                       "_scheduler_timezone": "UTC"})
            observed = snapshot.get("jobs", {}).get("lookup_by_job", {}).get(job_id) or {}
            observed_owner = str(observed.get("User") or observed.get("UserId") or "").split("(", 1)[0]
            if (
                owner and observed.get("WorkDir") == workdir and observed_owner == owner
                and str(observed.get("JobId")) == str(job_id)
                and not snapshot.get("jobs", {}).get("errors_by_job", {}).get(str(job_id))
                and matches_submission_window(scheduler_identity["submission_received_at_utc"], observed.get("SubmitTime"))
            ):
                scheduler_identity.update(submit_time=observed["SubmitTime"],
                    allocation_epoch=observed.get("allocation_epoch"),
                    identity_observed_at=snapshot.get("observed_at"))
                if start := _allocation_start(observed):
                    scheduler_identity["start_time"] = start
        return scheduler_identity

    def stage_prepared(self, arguments: JsonDict, *, prepared_record: JsonDict | None = None) -> JsonDict:
        failure, record = self.check_prepared(arguments) if prepared_record is None else (None, prepared_record)
        if failure:
            return failure
        if record.get("_prepared_configuration_sha256") != _signature(resource_configuration(arguments)):
            return _blocked("execution_configuration_changed_check_stale")
        bundle = Path(record["preparation_plan"]["local_bundle_dir"])
        return cast(JsonDict, stage_new_remote_files({**arguments, "max_input_file_bytes": 128_000_000,
                                       "_stream_remote_script": True}, self.executor,
            {name: bundle / name for name in record["input_identity"]},
            engine=arguments["engine"], action="project_workbench_stage",
            contents=record["_prepared_contents"]))

    def inspect_dependencies(self, arguments: JsonDict, paths: list[str], allowed_roots: list[str]) -> JsonDict:
        """Hash only explicit remote dependencies selected by an engine profile."""
        if not paths or len(paths) > 64 or len(paths) != len(set(paths)):
            raise ValueError("remote_input_dependency_list_invalid")
        groups: dict[tuple[str, str], list[str]] = {}
        for raw in paths:
            path = PurePosixPath(raw)
            if (not path.is_absolute() or str(path) != raw or ".." in path.parts
                    or any(char in raw for char in "\x00\r\n")):
                raise ValueError("remote_input_dependency_path_invalid")
            root = next((root for root in allowed_roots if valid_remote_root(root)
                         and raw.startswith(root.rstrip("/") + "/")), None)
            if root is None:
                raise ValueError("remote_input_dependency_outside_configured_roots")
            groups.setdefault((root, str(path.parent)), []).append(path.name)
        identities = {}
        for (root, parent), names in groups.items():
            facts = self._manifest({**arguments, "remote_root": root, "remote_workdir": parent},
                                   names, 16 * 1024 * 1024 * 1024, dependency=True)
            if facts.get("status") == "blocked":
                raise ValueError("remote_input_dependency_identity_unavailable")
            for name, (digest, size) in facts.items():
                identities[str(PurePosixPath(parent) / name)] = {"sha256": digest, "bytes": size}
        return identities

    def observe(self, arguments: JsonDict, log_names: list[str]) -> JsonDict:
        if arguments.get("backend") == "local":
            from chem_compute_ops.project_local_run import local_log_tail, observe_local_run

            if arguments.get("execute") is not True:
                return {"status": "planned", "local_terminal_confirmed": False}
            result = observe_local_run(arguments)
            if result is None:
                record = latest_task(arguments) or {}
                if record.get("local_run_id") or record.get("submission_uncertain"):
                    return {"status": "uncertain", "blockers": ["local_run_receipt_missing"],
                            "submission_uncertain": True, "retry_permitted": False, "next_action": "reconcile"}
                return _blocked("indexed_local_run_required")
            result.pop("local_output_receipt", None)
            if (arguments.get("include_logs") or arguments.get("include_progress")) and not result.get("submission_uncertain"):
                result["logs"] = [
                    local_log_tail(Path(arguments["workdir"]), name) for name in log_names[:4]
                ]
            return result
        jobs = arguments.get("job_ids") or ([arguments["job_id"]] if arguments.get("job_id") else [])
        if not jobs:
            return _blocked("indexed_scheduler_job_required")
        if arguments.get("execute") is not True:
            return {"status": "planned", "job_ids": jobs, "scheduler_terminal_confirmed": False}
        snapshot = remote_slurm_monitor_snapshot({**arguments, "job_ids": jobs, "_executor": self.executor,
                                                   "_scheduler_timezone": "UTC"})
        lookup = snapshot.get("jobs", {}).get("lookup_by_job", {})
        errors = snapshot.get("jobs", {}).get("errors_by_job", {})
        record = latest_task(arguments) or {}
        expected = record.get("scheduler_identity") or {}
        pending_identity = None
        previous = record.get("last_observation") or {}
        prior_jobs = ((previous.get("scheduler") or {}).get("jobs") or {}).get("lookup_by_job") or {}
        restart_conflict = False
        states, resources = [], {}
        for job in jobs:
            row = lookup.get(str(job))
            error = errors.get(str(job)) or {}
            historical = (row and not expected.get("owner")
                          and error.get("failure_class") == "scheduler_terminal_state_unconfirmed"
                          and str(row.get("JobId")) == str(job) and row.get("WorkDir")
                          and row["WorkDir"] == arguments.get("remote_workdir"))
            if not row or (str(job) in errors and not historical):
                states.append("UNKNOWN")
                continue
            # Keep observed resource facts visible even when an older task
            # lacks a submission identity. They do not authorize mutations.
            accounting = snapshot.get("jobs", {}).get("accounting_by_job", {}).get(str(job)) or {}
            resources[str(job)] = scheduler_resources({**accounting, **row})
            # Historical task events omit live snapshots. Keep the observed
            # state with its elapsed time (e.g. TIMEOUT rather than just failed).
            resources[str(job)]["state"] = row.get("JobState")
            if not expected.get("owner"):
                errors[str(job)] = {"failure_class": "scheduler_submission_identity_not_bound"}
                if historical:
                    errors[str(job)]["observation_error"] = error
                states.append("UNKNOWN")
                continue
            owner = str(row.get("User") or row.get("UserId") or "").split("(", 1)[0]
            start = _allocation_start(row)
            matches_job = (
                str(row.get("JobId")) == str(job) and row.get("WorkDir") == arguments.get("remote_workdir")
                and owner == expected["owner"]
                and (not expected.get("workdir") or expected["workdir"] == row.get("WorkDir"))
                and (expected.get("job_id") is None or str(expected["job_id"]) == str(job))
                and (not expected.get("target") or expected["target"] == arguments.get("target"))
            )
            # Requeue can preserve both the job ID and SubmitTime. A changed
            # counter calls for accounting reconciliation, not automatic adoption.
            old_counters = _restart_counters(expected)
            prior_job = prior_jobs.get(str(job)) or {}
            if (not old_counters and previous.get("scheduler_identity_verified")
                    and prior_job.get("SubmitTime") == expected.get("submit_time")
                    and prior_job.get("WorkDir") == row.get("WorkDir")):
                old_counters = _restart_counters(prior_job)
            counters = _restart_counters(row)
            if matches_job and counters and len(counters | old_counters) > 1:
                restart_conflict = True
                resources.pop(str(job), None)
                errors[str(job)] = {"failure_class": "scheduler_restart_identity_mismatch"}
                states.append("UNKNOWN")
                continue
            if not matches_job or (
                expected.get("submit_time") and row.get("SubmitTime") != expected["submit_time"]
            ) or (
                start and expected.get("start_time") and expected["start_time"] != start
            ):
                # Keep the raw observation for reconciliation only. It cannot
                # supply this task's allocation, usage, or billing duration.
                resources.pop(str(job), None)
                errors[str(job)] = {"failure_class": "scheduler_job_identity_mismatch"}
                states.append("UNKNOWN")
                continue
            if expected and not expected.get("submit_time"):
                received = expected.get("submission_received_at_utc")
                try:
                    recent = received and 0 <= (datetime.now(UTC) - datetime.fromisoformat(received)).total_seconds() <= 600
                except (ValueError, TypeError):
                    recent = False
                if recent and matches_submission_window(received, row.get("SubmitTime")):
                    pending_identity = {**expected, "submit_time": row["SubmitTime"],
                        "allocation_epoch": row.get("allocation_epoch"), "identity_observed_at": snapshot.get("observed_at")}
                    if start:
                        pending_identity["start_time"] = start
                else:
                    errors[str(job)] = {"failure_class": "scheduler_submission_identity_not_bound"}
                    states.append("UNKNOWN")
                    continue
            states.append(confirmed_slurm_state(row))
        terminal = bool(states) and all(state in SLURM_TERMINAL_STATES or state == "PREEMPTED" for state in states)
        if "UNKNOWN" in states:
            status = "unknown"
        elif any(state in {"RUNNING", "COMPLETING", "CONFIGURING"} for state in states):
            status = "running"
        elif terminal:
            status = "completed" if all(state == "COMPLETED" for state in states) else (
                "cancelled" if all(state == "CANCELLED" for state in states) else "failed")
        else:
            status = "pending"
        result = {"status": status, "job_ids": jobs, "scheduler": snapshot,
                  "scheduler_states": states, "scheduler_resources": resources,
                  "scheduler_terminal_confirmed": terminal,
                  "scheduler_identity_verified": bool(states) and "UNKNOWN" not in states,
                  "submission_uncertain": restart_conflict or bool("UNKNOWN" in states and record.get("submission_uncertain")),
                  "observed_at": snapshot.get("observed_at"),
                  "blockers": sorted({str(error.get("failure_class")) for error in errors.values()
                                      if error.get("failure_class")}),
                  "scientific_qualification_passed": False}
        if result["submission_uncertain"]:
            result.update(retry_permitted=False, next_action="reconcile")
        if pending_identity and result["scheduler_identity_verified"]:
            result["scheduler_identity"] = pending_identity
        # A missing queue row need not hide independent directory logs. A
        # conflicting allocation, however, cannot supply this task's progress.
        identity_blocked = {
            "scheduler_job_identity_mismatch", "scheduler_submission_identity_not_bound",
            "scheduler_job_duplicate", "scheduler_restart_identity_mismatch", SLURM_ALLOCATION_MISMATCH,
        }
        if (log_names and not identity_blocked.intersection(result["blockers"])
                and (arguments.get("include_logs") or (arguments.get("include_progress") and status != "pending"))):
            names = log_names[:4]
            # A requeued job can keep both its ID and the same unmodified log.
            # Progress from the previous allocation is not evidence of a restart.
            same_allocation = (
                result["scheduler_identity_verified"] and previous.get("scheduler_identity_verified")
                and previous.get("job_ids") == jobs
                and all((lookup.get(str(job)) or {}).get("allocation_epoch")
                        and lookup[str(job)]["allocation_epoch"] == (prior_jobs.get(str(job)) or {}).get("allocation_epoch")
                        for job in jobs)
            )
            previous_logs = previous.get("logs") if same_allocation else []
            previous_logs = previous_logs if isinstance(previous_logs, list) else []
            command = build_remote_log_tail_command(workdir=arguments["remote_workdir"],
                names=names, remote_root=arguments["remote_root"], previous=previous_logs)
            # Structured JSON log frames exceed the general command runner's
            # 20k-character display tail. The bounded snapshot transport keeps
            # the complete frame for the existing decoder and checksum checks.
            log_executor = (self.snapshot_executor if self.executor is self._default_executor
                            and self.snapshot_executor is not None else self.executor)
            try:
                execution = log_executor(target=arguments.get("target"), remote_command=command,
                    timeout_seconds=60, tool_id="project-log-tail", side_effect_level="P3_remote_probe")
                if not isinstance(execution, dict):
                    raise ValueError("log_tail_receipt_missing")
                if not complete_remote_receipt(execution):
                    raise ValueError(execution.get("failure_class") or "log_tail_transport_incomplete")
                result["logs"] = decode_remote_log_tails(
                    str(execution.get("stdout") or ""), names=names, previous=previous_logs
                )
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
                result["logs"] = [{"name": name, "status": "unavailable", "failure_class": reason}
                                  for name in names]
            if result["logs"] and all(row.get("reused") for row in result["logs"]):
                result["progress"] = previous.get("progress")
                result["progress_reused"] = result["progress"] is not None
        return result

    def collect(self, arguments: JsonDict, names: list[str], *, require_terminal: bool=True) -> JsonDict:
        # An explicit timeout covers all remote reads and the copy. Otherwise
        # retain the individual scheduler, manifest and transfer defaults.
        budget = arguments.get("timeout_seconds")
        deadline = monotonic() + budget if type(budget) is int and budget > 0 else None
        observation = self.observe(arguments, []) if arguments.get("backend") != "local" and require_terminal else None
        if observation and not observation.get("scheduler_terminal_confirmed"):
            return _blocked("scheduler_terminal_confirmation_required", scheduler=observation)
        project = Path(arguments["project_root"]).resolve()
        requested = Path(arguments["workdir"])
        try:
            assert_no_reparse_path(project, requested)
            workdir = requested.resolve()
            for name in names:
                if not _valid_artifact_name(name):
                    return _blocked("collection_artifact_path_invalid")
                assert_no_reparse_path(project, workdir / name)
        except (OSError, RuntimeError, ValueError):
            return _blocked("collection_artifact_path_invalid")
        if not workdir.is_relative_to(project):
            return _blocked("collection_destination_outside_project")
        if arguments.get("execute") is not True:
            return {"status": "planned", "artifact_names": names, "collect_executed": False}
        versions: dict[str, list[int]] = {}
        if arguments.get("backend") == "local":
            from chem_compute_ops.project_local_run import observe_local_run

            local = observe_local_run(arguments)
            if local is not None:
                if local["status"] != "completed":
                    return _blocked("completed_local_run_required", local_process_status=local["status"],
                                    next_action=local["next_action"])
                pins = local["local_output_receipt"]
                identities = {}
                blocked = []
                for name in names:
                    path = workdir / name
                    if name not in pins:
                        continue
                    try:
                        assert_no_reparse_path(project, path)
                        versions[name] = file_observation(path)
                        actual = file_identity(path)
                    except (OSError, ValueError):
                        actual = None
                    if actual != pins[name]:
                        blocked.append("local_run_output_identity_changed:" + name)
                    else:
                        identities[name] = actual
                blocked.extend("local_run_output_identity_changed:" + name
                               for name in _changed_collection_files(project, workdir, identities, versions))
                if blocked or not identities:
                    return _blocked(*(blocked[:1] or ["collected_outputs_missing"]),
                                    **({"output_failures": blocked} if blocked else {}))
                return {"status": "collected", "output_identity": identities, "output_origin": "local_import",
                        "output_collected": True, "integrity_passed": True, "files_written": False,
                        "collect_executed": True, "local_run_id": local["local_run_id"],
                        "artifacts": [{"name": name, "local_path": str(workdir / name), **item}
                                      for name, item in identities.items()]}
            record = latest_task(arguments) or {}
            if record.get("local_run_id") or record.get("submission_uncertain"):
                return _blocked("local_run_receipt_missing", next_action="reconcile")
            present = [name for name in names if (workdir / name).is_file()]
            if not present:
                return _blocked("collected_outputs_missing")
            try:
                identity = {}
                for name in present:
                    versions[name] = file_observation(workdir / name)
                    identity[name] = file_identity(workdir / name)
                if _changed_collection_files(project, workdir, identity, versions):
                    return _blocked("collection_local_file_changed", next_action="collect")
            except (OSError, ValueError):
                return _blocked("collection_local_file_changed", next_action="collect")
            return {"status": "collected", "output_identity": identity, "output_origin": "local_import",
                    "output_collected": True, "integrity_passed": True, "files_written": False,
                    "collect_executed": True, "artifacts": [{"name": name, "local_path": str(workdir / name),
                    **identity[name]} for name in present]}
        remote = str(arguments["remote_workdir"])
        scoped_paths(arguments, remote)
        maximum = arguments.get("max_collection_bytes", 512 * 1024 * 1024)
        if type(maximum) is not int or maximum < 0:
            return _blocked("collection_byte_budget_invalid")
        manifest = self._manifest(arguments, names, maximum, allow_missing=True, deadline=deadline)
        if isinstance(manifest, dict) and manifest.get("status") == "blocked":
            return {**manifest, "next_action": "collect"}
        # Engine allowlists include optional files. Once a file appeared in
        # an interrupted transfer, absence on retry is no longer optional.
        prior = latest_task(arguments) if arguments.get("task_id") else None
        expected = incomplete_collection_names(prior or {})
        missing = sorted(expected.intersection(names).difference(manifest))
        if missing:
            return _blocked("artifact_missing_on_retry", missing_artifacts=missing, next_action="collect")
        present = list(manifest)
        if not present:
            return _blocked("collected_outputs_missing_or_invalid")
        artifacts, identity = [], {}
        failures = []
        transfer = {"status": "not_required"}
        transfer_seconds = 0.0
        context = configured_authorization_context(arguments)
        temp_parent = Path(context["evidence_root"]) / "collection-staging"
        temp_parent.mkdir(exist_ok=True)
        with (project_file_lock(project_files_lock(arguments)),
              tempfile.TemporaryDirectory(prefix="collect-", dir=temp_parent) as temporary):
            pending = []
            for name, (digest, size) in manifest.items():
                destination = workdir / name
                assert_no_reparse_path(project, destination)
                observed = None
                if destination.is_file():
                    versions[name] = file_observation(destination)
                    observed = file_identity(destination)
                reused = observed == {"sha256": digest, "bytes": size}
                if destination.exists() and not reused:
                    reason = "collected_output_conflict:" + name
                    # A changed remote copy is not evidence that an earlier
                    # local analysis is invalid. Compare to the recorded local
                    # identity, using the digest already read for reuse.
                    original = (prior or {}).get("output_identity") or {}
                    if (name in original and prior and prior.get("output_origin") == "collected"
                            and (prior.get("context") or {}).get("workdir") == str(workdir)
                            and (observed is None or observed["sha256"] != original[name].get("sha256"))):
                        return _invalidated_collection(reason, original)
                    return _blocked(reason)
                if not reused:
                    versions.pop(name, None)
                    pending.append(name)
                identity[name] = {"sha256": digest, "bytes": size}
                artifacts.append({"name": name, "local_path": str(destination), "local_sha256": digest,
                                  "remote_sha256": digest, "size": size, "reused": reused})
            if pending:
                paths = [str(Path(temporary) / name) for name in pending]
                try:
                    scp = local_command_path("scp")
                except ValueError:
                    return _interrupted_collection(_blocked("artifact_transfer_client_unavailable"), present)
                remaining = deadline - monotonic() if deadline is not None else 300
                if remaining <= 0:
                    return _interrupted_collection(_blocked("collection_timeout", timed_out=True), present)
                copy_started = monotonic()
                try:
                    receipt = self.transfer(command=[scp, "--",
                        *[f"{arguments['target']}:{remote}/{name}" for name in pending],
                        paths[0] if len(paths) == 1 else temporary + "/"],
                        timeout_seconds=remaining, workdir=temporary,
                        expected_outputs=paths, tool_id="scp", env_id="remote:" + arguments["target"],
                        side_effect_level="P2_local_file_write")
                except (OSError, subprocess.SubprocessError) as exc:
                    receipt = {"status": "failed", "failure_class": type(exc).__name__}
                transfer_seconds = monotonic() - copy_started
                if not isinstance(receipt, dict):
                    receipt = {"status": "failed", "failure_class": "transfer_receipt_missing"}
                elif (
                    not isinstance(receipt.get("status"), str)
                    or receipt["status"] == "not_required" or not receipt["status"].strip()
                    or (receipt.get("failure_class") is not None and not isinstance(receipt["failure_class"], str))
                ):
                    # The client ran. An invalid receipt cannot undo that attempt,
                    # nor can it certify any unverified staging data.
                    receipt = {"status": "failed", "failure_class": "transfer_receipt_invalid"}
                transfer = {key: receipt.get(key) for key in ("status", "exit_code", "failure_class", "timed_out")}
                if transfer["failure_class"] in {"timeout", "TimeoutExpired", "TimeoutError"}:
                    transfer["timed_out"] = True
                if not complete_remote_receipt(receipt):
                    if transfer["status"] == "completed":
                        transfer.update(status="failed", failure_class=transfer["failure_class"] or "incomplete_receipt")
                    failures.append("artifact_transfer_incomplete")
                for name in pending:
                    staged = Path(temporary) / name
                    if staged.is_symlink() or not staged.is_file():
                        failures.append("artifact_transfer_failed:" + name)
                        identity.pop(name)
                    elif staged.stat().st_size != identity[name]["bytes"]:
                        failures.append("artifact_transfer_hash_mismatch:" + name)
                        identity.pop(name)
            if not identity:
                return _interrupted_collection(_blocked("artifact_transfer_failed"), present,
                                               failures=failures, transfer=transfer)
            verified_manifest = {name: manifest[name] for name in identity}
            if pending:
                second = self._manifest(arguments, list(identity), maximum, deadline=deadline)
                if second.get("status") == "blocked":
                    return _interrupted_collection(second, present, transfer=transfer)
                if second != verified_manifest:
                    return _interrupted_collection(_blocked("remote_outputs_changed_during_collection"),
                                                   present, transfer=transfer)
            # A client can finish after its allotted timeout and still report
            # success. Do not publish staging bytes after the shared deadline.
            if deadline is not None and monotonic() > deadline:
                return _interrupted_collection(_blocked("collection_timeout", timed_out=True),
                                               present, transfer=transfer)
            # Verify the exact bytes published, after the second remote observation.
            # A failed client can still have delivered a complete subset.
            for item in artifacts:
                name = item["name"]
                if name not in identity or item["reused"]:
                    continue
                staged = Path(temporary) / name
                destination = Path(item["local_path"])
                reason = None
                try:
                    assert_no_reparse_path(project, destination)
                    if staged.is_symlink() or not staged.is_file():
                        reason = "artifact_transfer_failed"
                    elif not _publish_verified_output(staged, destination, identity[name]):
                        reason = "artifact_transfer_hash_mismatch"
                except (FileExistsError, ValueError):
                    reason = "collected_output_conflict"
                except OSError:
                    reason = "artifact_publication_failed"
                if reason:
                    failures.append(reason + ":" + name)
                    identity.pop(name)
            for name in _changed_collection_files(project, workdir, identity, versions):
                failures.append("collected_output_conflict:" + name)
                identity.pop(name)
            artifacts = [item for item in artifacts if item["name"] in identity]
            if not identity:
                return _interrupted_collection(_blocked("artifact_transfer_failed"), present,
                                               failures=failures, transfer=transfer)
        collection_status = "partial" if failures else "completed"
        # A failed scp can leave unverified fragments. Report published payload
        # only, not network traffic or the cost of earlier attempts.
        copied = [item for item in artifacts if not item["reused"]]
        summary = {
            "scope": "verified_payload_this_call",
            "files": len(artifacts), "transferred_files": len(copied),
            "reused_files": len(artifacts) - len(copied),
            "transferred_bytes": sum(item["size"] for item in copied),
            "transfer_seconds": transfer_seconds,
            "target": arguments["target"], "remote_workdir": remote,
            **({"task_id": arguments["task_id"]} if arguments.get("task_id") else {}),
            **({"job_id": arguments["job_id"]} if arguments.get("job_id") else {}),
        }
        return {"status": "partial" if failures else "collected", "output_identity": identity, "output_origin": "collected",
                "transfer_summary": summary,
                "output_collected": True, "integrity_passed": True,
                "files_written": any(not item["reused"] for item in artifacts),
                "collection_status": collection_status, "collect_executed": True, "transfer": transfer,
                "blockers": failures, "next_action": "collect" if failures else "analyze",
                "artifacts": artifacts, "collection": {"collection_status": collection_status, "artifacts": artifacts,
                    **({"expected_names": sorted(manifest)} if failures else {})},
                "scheduler_terminal_confirmed": bool(require_terminal), "scientific_qualification_passed": False,
                "remote_collection_observation": RemoteCollectionObservationV1.issue(
                    engine=arguments["engine"], target=arguments["target"], resolved_remote_workdir=remote,
                    requested_artifacts=[{"name": name, "role": "engine_output"} for name in identity],
                    artifacts=[{"name": name, "role": "engine_output", "byte_size": item["bytes"],
                                "local_sha256": item["sha256"], "remote_sha256": item["sha256"]}
                               for name, item in identity.items()],
                ).model_dump(mode="json")}

    def _remote_workdir_guard(self, arguments: dict[str, Any], *, dependency: bool = False) -> Any:
        # Match staging's canonical workdir check even for an alias to another
        # task under the same root. Verify the directory actually entered too.
        workdir = quote_linux(arguments["remote_workdir"].rstrip("/"))
        # Only explicit input filenames may be read directly under a profile root.
        pattern = '"$root"|"$root"/*' if dependency else '"$root"/*'
        return "\n".join([f"root=$(readlink -f -- {quote_linux(arguments['remote_root'])})",
            f"path=$(readlink -f -- {workdir})",
            f'[ "$path" = {workdir} ] || exit 64',
            f'case "$path" in {pattern}) ;; *) exit 64;; esac',
            'cd -P -- "$path"', '[ "$PWD" = "$path" ] || exit 64'])

    def _manifest(self, arguments: dict[str, Any], names: Any, maximum: Any, *,
                  allow_missing: bool = False, deadline: float | None = None, dependency: bool = False) -> Any:
        command = self._remote_workdir_guard(arguments, dependency=dependency) + "\n" + quote_linux_args(
            artifact_manifest_command(names, maximum, allow_missing=allow_missing))
        executor = self.snapshot_executor if (
            self.executor is self._default_executor and self.snapshot_executor is not None
        ) else self.executor
        remaining = deadline - monotonic() if deadline is not None else int(arguments.get("timeout_seconds") or 120)
        if remaining <= 0:
            return _blocked("collection_timeout", timed_out=True, next_action="collect")
        try:
            result = executor(target=arguments["target"], remote_command="bash -lc " + quote_linux("set -euo pipefail\n" + command),
                timeout_seconds=min(120, remaining),
                tool_id="project-artifact-manifest", side_effect_level="P3_remote_probe")
        except (OSError, subprocess.SubprocessError) as exc:
            return _blocked("artifact_manifest_unavailable", failure_class=type(exc).__name__)
        if not isinstance(result, dict):
            return _blocked("artifact_manifest_unavailable", failure_class="manifest_receipt_missing")
        if not complete_remote_receipt(result):
            return _blocked("artifact_manifest_unavailable", failure_class=result.get("failure_class"),
                            exit_code=result.get("exit_code"), stdout_truncated=bool(result.get("stdout_truncated")))
        try:
            return parse_artifact_manifest(str(result.get("stdout") or ""), filenames=names,
                                           max_bytes=maximum, allow_missing=allow_missing)
        except ValueError:
            return _blocked("artifact_manifest_invalid")

    def analyze(self, arguments: JsonDict, parser: Any, *, collection: JsonDict | None = None) -> JsonDict:
        record = latest_task(arguments) or {}
        # A combined call has not committed its download event yet. The engine
        # passes its own receipt separately from untrusted request arguments.
        source = record if collection is None else collection
        identity = source.get("output_identity") or {}
        expected = incomplete_collection_names(record)
        if expected and (collection is None or not expected.issubset(identity)):
            return _blocked("collection_incomplete", next_action="collect", output_parsed=False,
                            missing_artifacts=sorted(expected.difference(identity)))
        if not identity:
            return _blocked("collected_output_identity_required")
        root = Path(arguments["workdir"])
        project = Path(arguments.get("project_root") or root).resolve()
        observations = {}
        contents = {}
        remaining = min(int(arguments.get("_analysis_byte_budget") or 0), 64 * 1024 * 1024)

        def verified(name: str, expected: JsonDict) -> bool:
            nonlocal remaining
            if not _valid_artifact_name(name) or not isinstance(expected, dict):
                return False
            path = root / name
            try:
                assert_no_reparse_path(project, path)
                if not path.resolve().is_relative_to(project):
                    return False
                observed = file_observation(path)
                size = observed[3]
                if not stat.S_ISREG(observed[2]) or ("bytes" in expected and (
                    type(expected["bytes"]) is not int or size != expected["bytes"]
                )):
                    return False
                if size <= remaining:
                    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
                    with os.fdopen(os.open(path, flags | getattr(os, "O_BINARY", 0)), "rb") as stream:
                        raw = stream.read(size + 1)
                    if len(raw) != size:
                        return False
                    contents[name] = raw
                    remaining -= size
                    digest = hashlib.sha256(raw).hexdigest()
                else:
                    digest = file_identity(path)["sha256"]
                observations[name] = observed
                return digest == expected.get("sha256") and file_observation(path) == observed
            except (OSError, ValueError, RuntimeError):
                return False

        for name, expected in identity.items():
            if not verified(name, expected):
                reason = f"collected_output_identity_changed:{name}"
                if collection is None and source.get("output_origin") == "collected":
                    return _invalidated_collection(reason, identity)
                return _blocked(reason, next_action="collect")
        inputs = record.get("input_identity") or {}
        selected_inputs = arguments.get("_analysis_input_names")
        if selected_inputs is not None:
            inputs = {name: expected for name, expected in inputs.items() if name in selected_inputs}
        for name, expected in inputs.items():
            if not verified(name, expected):
                return _blocked(f"analysis_input_identity_changed:{name}")
        # Include all effective options, not just the parser's visible defaults.
        # Request/run bookkeeping cannot affect numerical analysis identity.
        options = {key: value for key, value in arguments.items() if not key.startswith("_")
                   and key not in {"execute", "dry_run", "run_id", "observed_at", "timeout_seconds", "parse",
                                   "background_monitor", "codex_thread_id", "receipt_detail",
                                   "project_lease_path", "lease_id", "authorization_ticket_path",
                                   "resources", "target", "remote_root", "remote_workdir"}}
        signature = _signature({"outputs": identity, "inputs": inputs, "options": options,
                                "analysis_contract": "native-analysis-reuse.v1"})
        prior = (record.get("operation_results") or {}).get("analyze") or {}
        reused = (prior.get("analysis_signature") == signature and prior.get("output_parsed") is True
                  and prior.get("status") == "analyzed" and prior.get("integrity_passed") is True)
        if reused:
            # The stored operation can be collect(parse=True). A fresh analysis
            # must not claim an earlier transfer, observation or invocation ID.
            envelope = {"action", "run_id", "observed_at", "execution_mode", "source_mode",
                        "execution_allowed", "execution_performed", "execute_requested"}
            if prior.get("collect_executed"):
                envelope.update({"collect_executed", "collection", "collection_status", "artifacts",
                                 "transfer", "files_written", "remote_collection_observation",
                                 "scheduler_terminal_confirmed"})
            result = deepcopy({key: value for key, value in prior.items() if key not in envelope})
        else:
            result = parser(root, {**arguments, "_analysis_bytes": contents})
        for name, observed in observations.items():
            # Content was hashed above. Device/inode/ctime/mtime/size/mode
            # detect replacement, truncate, rewrite and restoration during
            # parsing without a second whole-file hash. This is not an mtime
            # cache: every separate request verifies the actual content.
            try:
                assert_no_reparse_path(project, root / name)
                current = file_observation(root / name)
            except (OSError, RuntimeError, ValueError):
                current = None
            if current != observed:
                return _blocked("output_changed_during_analysis:" + name)
        parser_contract = result.get("parser_contract") or "project-engine-analysis.v1"
        if arguments.get("engine") == "ml" and str(parser_contract).startswith("mlip.batch-results."):
            # Archive analysis can be reused; its collection provenance cannot.
            # Always replace the overlay from this call's task snapshot, never
            # caller options or an earlier analysis of the same output bytes.
            review: JsonDict = {"scope": "historical_collection", "binding": "unavailable"}
            receipt = (record.get("operation_results") or {}).get("collect")
            if (collection is None and isinstance(receipt, dict)
                    and record.get("output_origin") == receipt.get("output_origin") == "collected"
                    and _signature(receipt.get("output_identity")) == _signature(identity)
                    and isinstance(receipt.get("structure_file_review"), dict)):
                review["binding"] = "bound"
                for key in ("status", "structure_file_review", "historical_status"):
                    if key in receipt:
                        review[key] = deepcopy(receipt[key])
            result["mlip_collection_review"] = review
        return compact_analysis_payload({**result, "output_identity": identity, "output_origin": source.get("output_origin"),
                "output_collected": True, "integrity_passed": True,
                "parser_contract": parser_contract,
                "analysis_method_version": arguments.get("analysis_method_version"),
                "analysis_runtime_versions": arguments.get("analysis_runtime_versions") or {},
                "parser_parameters": arguments.get("parser_parameters") or {},
                "analysis_id": "analysis." + signature, "analysis_signature": signature,
                "analysis_reused": reused,
                "scientific_qualification_passed": False, "publication_ready": False})


def scheduler_resources(row: JsonDict) -> JsonDict:
    """Keep requests, allocations, usage and durations separate with raw units."""
    missing = "Not provided"
    source = row.get("detail_source") or "scontrol"
    def utc_value(name: Any) -> Any:
        value = row.get(name)
        if not value or str(value).upper() in {"UNKNOWN", "NONE", "N/A", "(NULL)"}:
            return missing
        return value + "Z" if re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", value) else value
    state = confirmed_slurm_state(row)
    queued = state in {"PENDING", "REQUEUED", "REQUEUE_HOLD", "REQUEUE_FED"}
    unstarted = queued or cancelled_before_start(row)
    # scontrol's Num* fields before dispatch describe the request. A
    # projected start (or active job's time limit) isn't a measured interval.
    counts = {"cpus": row.get("NumCPUs", missing), "node_count": row.get("NumNodes", missing),
              "tasks": row.get("NumTasks", missing)}
    requested = {**(counts if unstarted else {}), "memory": row.get("ReqMem", missing),
                 "tres": row.get("ReqTRES", missing), "partition": row.get("Partition", missing)}
    requested["cpus"] = row.get("ReqCPUS", requested.get("cpus", missing))
    allocated = {
        "cpus": row.get("AllocCPUS", counts["cpus"]), "nodes": row.get("NodeList", missing),
        "node_count": row.get("NNodes", counts["node_count"]), "tasks": row.get("NTasks", counts["tasks"]),
        "tres": row.get("AllocTRES", missing),
    }
    if unstarted:
        allocated = dict.fromkeys(allocated, missing)
    start, end = utc_value("StartTime"), utc_value("EndTime")
    terminal = state in SLURM_TERMINAL_STATES or state == "PREEMPTED"
    return {
        "source": source,
        "requested": requested,
        "allocated": allocated,
        "observed_usage": {"max_rss": row.get("MaxRSS", missing), "total_cpu": row.get("TotalCPU", missing)},
        "time": {"submit_utc": utc_value("SubmitTime"), "start_utc": missing if unstarted else start,
                 "end_utc": end if terminal else missing,
                 **({"estimated_start_utc": start} if queued and start != missing else {}),
                 **({"estimated_end_utc": end} if not terminal and state != "UNKNOWN" and end != missing else {}),
                 "elapsed": row.get("Elapsed", row.get("RunTime", missing)),
                 "elapsed_seconds": row.get("ElapsedRaw", missing), "time_limit": row.get("Timelimit", row.get("TimeLimit", missing))},
    }
