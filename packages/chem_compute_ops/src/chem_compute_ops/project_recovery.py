"""Local final-geometry continuation through the existing run and task store."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from chem_compute_core.file_output import write_new_bytes

from chem_compute_ops._file_lock import project_file_lock
from chem_compute_ops.output_identity import _read
from chem_compute_ops.project_authorization import (
    assert_no_reparse_path,
    configured_authorization_context,
)
from chem_compute_ops.project_execution import file_identity, project_files_lock
from chem_compute_ops.project_layout import update_overview
from chem_compute_ops.project_task_store import (
    CONTEXT_FIELDS,
    _calculation_id,
    _record_workbench_projection,
    collection_allocation_digest,
    latest_task,
    read_task_record,
    save_task_event,
    task_recovery_card,
)
from chem_compute_ops.task_record_storage import task_record_receipt, task_record_ref


def _identity(contents: Any) -> Any:
    return {name: {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
            for name, raw in contents.items()}


def geometry_recovery_report(
    arguments: dict[str, Any], parent_hashes: dict[str, str], source_hash: str,
    identity: dict[str, dict[str, Any]], changes: dict[str, dict[str, Any]], *, readback: bool,
) -> dict[str, Any]:
    reasons = arguments.get("parameter_reasons") or {}
    return {
        "parent_task_id": arguments["task_id"],
        "source_contcar_sha256": source_hash,
        "parent_sha256": parent_hashes,
        "child_sha256": {name: entry["sha256"] for name, entry in identity.items()},
        "incar_changes": {
            key: {**change, "reason": reasons.get(key)} for key, change in changes.items()
        },
        "geometry_checked": True,
        "readback_verified": readback,
        "submission_performed": False,
    }


def _stamp(path: Path) -> tuple[int, ...]:
    if any(parent.is_symlink() for parent in path.parents):
        raise ValueError("output_symlink_forbidden")
    stat = path.lstat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


_Stamps = dict[Path, tuple[tuple[int, ...], str]]


def _verified(path: Path, expected: dict[str, Any], stamps: _Stamps, *, code: str) -> bytes:
    before = _stamp(path)
    raw = _read(path)
    if _stamp(path) != before or hashlib.sha256(raw).hexdigest() != expected.get("sha256") or (
        expected.get("bytes") is not None and len(raw) != expected["bytes"]
    ):
        raise ValueError(code)
    stamps[path] = (before, code)
    return raw


def _unchanged_parent(
    source: Any, parent: Any, input_identity: Any, output_name: str, output_identity: Any,
    stamps: _Stamps,
) -> None:
    current = latest_task(source) or {}
    if (_calculation_id(current) != _calculation_id(parent)
        or current.get("input_identity") != input_identity
        or current.get("output_identity", {}).get(output_name) != output_identity):
        raise ValueError("recovery_parent_identity_changed")
    # Only reuse the bytes verified during this invocation. A new call always hashes again.
    for path, (before, code) in stamps.items():
        if _stamp(path) != before:
            raise ValueError(code)


def _check_destination(child: Path, identity: dict[str, Any], *, unpublished: bool = False) -> None:
    if (
        child.is_symlink() or not child.is_dir()
        or (unpublished and {path.name for path in child.iterdir()} != identity.keys())
        or any(
            (child / name).is_symlink() or not (child / name).is_file()
            or file_identity(child / name) != expected
            for name, expected in identity.items()
        )
    ):
        raise ValueError("recovery_destination_content_mismatch")


def _reuse_recovery(
    existing: dict[str, Any], child: Path, remote: str | None, lineage: dict[str, Any],
    requested_lease: str | None,
) -> dict[str, Any]:
    previous = existing.get("lineage") or {}
    context = existing.get("context") or {}
    fields = (
        "parent_task_id", "parent_calculation_id", "parent_input_revision", "recovery_mode",
        "reason", "parent_input_identity", "source_artifact", "child_input_identity",
    )
    report = previous.get("recovery_report") or {}
    expected_report = lineage.get("recovery_report") or {}
    if (
        any(previous.get(key) != lineage[key] for key in fields)
        or context.get("workdir") != str(child) or context.get("remote_workdir") != remote
        or report.get("selective_dynamics_policy") != expected_report.get("selective_dynamics_policy")
        or report.get("incar_changes") != expected_report.get("incar_changes")
        or (expected_report and report.get("readback_verified") is not True)
    ):
        raise ValueError("recovery_child_task_already_exists")
    identity = lineage["child_input_identity"]
    _check_destination(child, identity)
    card = task_recovery_card(existing)
    # A new lease changes the execution check, never the child's bytes. Do
    # not replace a child event or restart a job while replaying recovery.
    stale = bool(
        requested_lease and requested_lease != context.get("project_lease_path")
        and not existing.get("job_ids") and not existing.get("local_run_id")
        and not existing.get("submission_uncertain") and card["stage"] == "prepared"
    )
    if stale:
        card.pop("next_call", None)
        card.update(check_stale=True, next_action="prepare", submission_state="configuration_required")
    return {
        "status": "blocked" if stale else "prepared", "task_id": existing["task_id"], "workdir": str(child),
        "remote_workdir": remote, "input_identity": identity, "lineage": previous,
        "calculation_id": _calculation_id(existing), "task_card": card,
        "next_action": card["next_action"],
        **({"check_stale": True, "blockers": ["execution_configuration_changed_check_stale"],
            "can_submit": False} if stale else {}),
        "event_id": existing["event_id"], **task_record_receipt(task_record_ref(existing)),
        **({"recovery_report": report} if report else {}),
        "recovery_reused": True, "submission_performed": False,
    }


def recover_final_geometry(runtime: Any, arguments: dict[str, Any], source: Any, record: Any, engine: Any) -> Any:
    if arguments.get("recovery_mode") != "final_geometry":
        raise ValueError("native_recovery_mode_not_supported")
    if engine.engine_id not in {"vasp", "gaussian", "orca"}:
        raise ValueError("native_final_geometry_recovery_not_supported_for_engine")
    new_id = str(arguments.get("new_task_id") or "")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", new_id) or new_id == record["task_id"]:
        raise ValueError("new_task_identity_required")
    project = Path(source["project_root"]).resolve()
    parent = Path((record.get("preparation_plan") or {}).get("local_bundle_dir") or source["workdir"])
    child = Path(arguments["_recovery_workdir"])
    assert_no_reparse_path(project, parent)
    assert_no_reparse_path(project, child)
    parent = parent.resolve()
    child = child.resolve()
    if (
        not parent.is_relative_to(project) or not child.is_relative_to(project)
        or child.is_relative_to(parent) or parent.is_relative_to(child)
    ):
        raise ValueError("new_recovery_directory_required_inside_project")
    remote = arguments.get("new_remote_workdir")
    if source.get("backend", "remote") != "local":
        remote_root = str(source.get("remote_root") or "")
        if (not remote_root.startswith("/") or not str(remote or "").startswith(remote_root.rstrip("/") + "/")
            or ".." in Path(str(remote or "")).parts or remote == source.get("remote_workdir")):
            raise ValueError("new_remote_workdir_in_project_required")
    next_args = {key: source[key] for key in CONTEXT_FIELDS if key in source and key not in {
        "workdir", "local_bundle_dir", "remote_workdir", "scheduler_workdir", "array_task_index",
        "source_directory", "input_path", "input_paths", "candidate_source", "neb_path",
        "restart_files", "restart_identity", "electronic_restart_mode", "remote_input_sources", "expected_remote_hashes",
    }}
    next_args.update(project_root=str(project), task_id=new_id, workdir=str(child), local_bundle_dir=str(child),
        remote_workdir=remote, logical_task_id=source.get("logical_task_id") or record["task_id"],
        execute=arguments.get("execute") is True, recovery_mode="final_geometry")
    original_identity = record.get("input_identity") or {}
    output_name = engine.recovery_artifact_name(source)
    output_identity = (record.get("output_identity") or {}).get(output_name)
    if record.get("output_origin") != "collected" or not output_identity:
        raise ValueError("collected_final_geometry_identity_required:" + output_name)
    if not original_identity:
        raise ValueError("recovery_original_inputs_missing")
    policy = arguments.get("selective_dynamics_policy")
    if "selective_dynamics_policy" in arguments:
        if not isinstance(policy, dict):
            raise ValueError("selective_dynamics_policy_invalid")
        if not (callable(runtime.recovery_constraints) and callable(runtime.recovery_constraint_geometry)):
            raise ValueError("vaspkit_recovery_local_adapter_unavailable")
    execute = arguments.get("execute") is True
    evidence = Path(configured_authorization_context(source)["evidence_root"])
    scratch_root = evidence / "recovery-staging"
    scratch_root.mkdir(exist_ok=True)
    with project_file_lock(project_files_lock(source)):
        originals = {}
        stamps: _Stamps = {}
        for name, expected in original_identity.items():
            if Path(name).name != name:
                raise ValueError("native_recovery_input_basename_required")
            originals[name] = _verified(parent / name, expected, stamps, code="recovery_original_input_identity_changed")
        if sum(map(len, originals.values())) > 256_000_000:
            raise ValueError("recovery_input_copy_budget_exceeded")
        output = _verified(parent / output_name, output_identity, stamps, code="recovery_output_identity_changed")
        geometry = runtime.recovery_constraint_geometry(output) if policy is not None else output
        with tempfile.TemporaryDirectory(prefix="geometry-", dir=scratch_root) as temporary:
            selected = Path(temporary) / output_name
            write_new_bytes(selected, geometry)
            molecular_report: dict[str, Any] = {}
            if engine.engine_id == "orca":
                if "frame_index" in arguments:
                    raise ValueError("orca_recovery_explicit_frame_not_supported")
                contents = engine.final_geometry_inputs(
                    originals, selected, source, recovery_report=molecular_report, source_bytes=output,
                )
            elif engine.engine_id == "gaussian":
                if "frame_index" in arguments:
                    raise ValueError("gaussian_recovery_explicit_frame_not_supported")
                contents = engine.final_geometry_inputs(originals, selected, source, recovery_report=molecular_report)
            else:
                contents = engine.final_geometry_inputs(originals, selected, source)
        if not contents:
            raise ValueError("recovery_original_inputs_missing")
        name = "POSCAR" if engine.engine_id == "vasp" else Path(str(source["input_file"])).name
        next_args.update(input_file=name, input_path=str(child / name),
                         input_paths=[str(child / item) for item in contents])
        if engine.engine_id == "vasp":
            next_args["source_directory"] = str(child)
        changes = {}
        if "incar_overrides" in arguments:
            contents, changes = engine.adjust_recovery_inputs(contents, arguments)
            next_args["task_family"] = "relax"
        existing = latest_task(next_args)
        prior_report = ((existing or {}).get("lineage") or {}).get("recovery_report") or {}
        constraints = None
        if policy is not None:
            if existing and prior_report.get("selective_dynamics_policy") != policy:
                raise ValueError("recovery_child_task_already_exists")
            if existing:
                constraints = prior_report.get("selective_dynamics")
                prior_identity = ((existing.get("lineage") or {}).get("child_input_identity") or {}).get("POSCAR")
                runs = (constraints or {}).get("vaspkit_runs") or []
                if not prior_identity or not constraints or (
                    constraints.get("generation_source") != "all_atoms_mobile"
                    and (constraints.get("generation_source") != "vaspkit_402_verified"
                         or len(runs) != 1 or runs[0].get("status") != "verified"
                         or runs[0].get("poscar_sha256") != prior_identity.get("sha256"))
                ):
                    raise ValueError("recovery_child_task_already_exists")
            else:
                with tempfile.TemporaryDirectory(prefix="constraints-", dir=scratch_root) as temporary:
                    contents["POSCAR"], constraints = runtime.recovery_constraints(
                        contents["POSCAR"], policy, scratch=Path(temporary), execute=execute,
                    )
                constraints["ionic_velocity_block_removed"] = geometry != output
        checks = engine.check(contents, next_args)
        if checks.get("blockers"):
            return {**checks, "status": "blocked", "can_submit": False, "task_id": new_id}
        identity = _identity(contents)
        if policy is not None and existing:
            # The prior receipt binds the tested mask to the same parent and
            # policy. Verify the sealed child bytes below without rerunning 402.
            identity["POSCAR"] = prior_identity
        if constraints and constraints.get("generation_source") == "preview_requires_vaspkit_402":
            # The preview hashes the inherited inputs. The derived structure is
            # unknown until the interactive tool has actually returned it.
            identity.pop("POSCAR")
        lineage = {"parent_task_id": record["task_id"], "parent_calculation_id": _calculation_id(record),
            "parent_task_record_ref": task_record_ref(record), "parent_input_revision": record.get("input_revision"),
            "recovery_mode": "final_geometry", "reason": arguments.get("input_revision_reason") or "observed_final_geometry",
            "parent_input_identity": original_identity,
            "source_artifact": {"name": output_name, "relative_path": str((parent / output_name).relative_to(project)),
                                **output_identity}, "child_input_identity": identity}
        report = None
        if molecular_report:
            report = molecular_report
            lineage["recovery_report"] = report
        if engine.engine_id == "vasp":
            lineage["parent_allocation_sha256"] = collection_allocation_digest(record)
            report = geometry_recovery_report(
                arguments, {k: v["sha256"] for k, v in original_identity.items()},
                output_identity["sha256"], identity, changes, readback=False,
            )
            report["verified_parent_inputs"] = sorted(original_identity)
            report["task_family_check"] = checks.get("task_family_check")
            report["configuration_blockers"] = checks.get("configuration_blockers", [])
            if policy is not None:
                report["selective_dynamics_policy"] = policy
                report["selective_dynamics"] = constraints
            lineage["recovery_report"] = report
        _unchanged_parent(source, record, original_identity, output_name, output_identity, stamps)
        if existing:
            return _reuse_recovery(existing, child, remote, lineage, arguments.get("project_lease_path"))
        if not execute:
            return {"status": "planned", "task_id": new_id, "new_workdir": str(child),
                    "new_remote_workdir": remote, "input_identity": identity, "lineage": lineage,
                    **({"recovery_report": report} if report else {}),
                    "can_submit": False, "submission_performed": False}
        child.parent.mkdir(parents=True, exist_ok=True)
        if child.exists() or child.is_symlink():
            _check_destination(child, identity, unpublished=True)
        else:
            staging = Path(tempfile.mkdtemp(prefix=".chem-recovery-", dir=child.parent))
            try:
                for item, raw in contents.items():
                    write_new_bytes(staging / item, raw)
                if child.exists():
                    raise ValueError("recovery_directory_created_during_operation")
                os.rename(staging, child)
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
    # Reuse the ordinary fixed-bundle checker. Its expected byte map prevents
    # another writer from changing the child between publication and checking.
    next_args["_expected_bundle_identity"] = identity
    prepared = runtime.prepare(next_args, {item: child / item for item in contents}, engine.check)
    if prepared.get("status") != "prepared":
        return {**prepared, "task_id": new_id, "lineage": lineage}
    if report:
        report["readback_verified"] = True
        prepared["recovery_report"] = report
    prepared["lineage"] = lineage
    prepared["preparation_plan"]["lineage"] = lineage
    with project_file_lock(project_files_lock(source)):
        _unchanged_parent(source, record, original_identity, output_name, output_identity, stamps)
        existing = latest_task(next_args)
        if existing:
            return _reuse_recovery(existing, child, remote, lineage, arguments.get("project_lease_path"))
        _check_destination(child, identity)
        reference = save_task_event(next_args, action="prepare", result=prepared, expected_record={})
    saved = read_task_record(reference, next_args)
    result = {**prepared, "task_id": new_id, "calculation_id": _calculation_id(saved),
        **task_record_receipt(reference), "event_id": saved["event_id"], "task_card": task_recovery_card(saved),
        "remote_workdir": remote, "submission_performed": False}
    update_overview(next_args)
    return _record_workbench_projection(next_args, action="prepare", result=result)
