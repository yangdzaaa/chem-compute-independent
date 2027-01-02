"""Project project VASP operations composed over the existing lease and executor."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import posixpath
import re
import subprocess
from collections.abc import Callable
from contextlib import nullcontext
from functools import wraps
from pathlib import Path, PurePosixPath
from typing import Any

from chem_compute_core.file_lock import project_file_lock
from chem_compute_core.recovery_receipts import (
    submission_requires_reconciliation as _requires_reconciliation,
)
from chem_compute_ops.project_task_actions import (
    SLURM_ACCOUNTING_IDENTITY,
    SLURM_ALLOCATION_ID,
    scheduler_accounting_format,
    scheduler_accounting_metadata,
    scheduler_uses_utc,
    valid_submit_time,
)
from chem_compute_ops.project_task_store import (
    allocation_stage,
    bundle_input_path,
    collection_allocation_digest,
    remote_geometry_context,
    vasp_review_spec,
)
from chem_compute_ops.task_record_storage import task_record_ref
from chem_compute_vasp.incar_annotations import (
    missing_task_parameter_reasons,
    render_annotated_incar,
)
from chem_compute_vasp.neb_band_reader import declared_image_count, image_count
from chem_mcp_shared import ToolSpec, object_schema, quote_linux
from project_host import project_task_call
from project_remote_inputs import mutation, scoped_paths
from project_tasks import (
    hydrate_task,
    latest_task,
    save_task_event,
    selected_latest_tasks,
    task_directory,
)
from servers.authorization import (
    assert_no_reparse_path,
    configured_authorization_context,
    project_authorization_scope,
    validate_project_lease_scope,
)
from servers.structure_poscar import strip_poscar_velocity_block

INPUTS = ("INCAR", "POSCAR", "KPOINTS", "POTCAR")
CHECKPOINTS = ("WAVECAR", "CHGCAR")
PROJECT_BATCH_ENGINES = ("vasp", "gaussian", "orca", "md", "ml")
_UNREAD = object()


def stage_remote_inputs(arguments, executor):
    workdir = str(arguments.get("remote_workdir") or "")
    sources = dict(arguments.get("remote_input_sources") or {})
    if set(sources) - set((*INPUTS, *CHECKPOINTS)):
        raise ValueError("remote_input_name_invalid")
    generate_potcar = arguments.get("generate_remote_potcar") is True
    if generate_potcar and "POTCAR" in sources:
        raise ValueError("remote_potcar_source_conflicts_with_generation")
    selected = arguments.get("_vasp_selected_structure")
    if selected is not None and "POSCAR" in sources:
        raise ValueError("vasp_poscar_source_conflict")
    input_names = tuple(name for name in INPUTS if not (generate_potcar and name == "POTCAR"))
    neb_count = arguments.get("neb_image_count")
    if neb_count is not None:
        if type(neb_count) is not int:
            raise ValueError("neb_image_count_invalid")
        try:
            image_count(neb_count)
        except ValueError as exc:
            raise ValueError("neb_image_count_invalid") from exc
        if "INCAR" in sources:
            raise ValueError("neb_candidate_input_source_conflict")
    neb_names = (
        tuple(f"{index:02d}/POSCAR" for index in range(neb_count + 2))
        if neb_count is not None
        else ()
    )
    checkpoints = set(sources) & set(CHECKPOINTS)
    identity = arguments.get("restart_identity") or {}
    if checkpoints and (
        set(identity) != checkpoints
        or any(
            not isinstance(identity[name], dict)
            or not re.fullmatch(r"[a-f0-9]{64}", str(identity[name].get("sha256", "")))
            or identity[name].get("sha256")
            != (arguments.get("expected_remote_hashes") or {}).get(name)
            for name in checkpoints
        )
    ):
        raise ValueError("verified_checkpoint_identity_required")
    root = posixpath.normpath(scoped_paths(arguments, workdir, *sources.values()))
    workdir = posixpath.normpath(workdir)
    context = configured_authorization_context(arguments)
    project = Path(context["project_root"])
    local = Path(
        arguments.get("local_bundle_dir")
        or arguments.get("workdir")
        or project / arguments["task_id"]
    )
    if not local.is_absolute():
        local = project / local
    assert_no_reparse_path(project, local)
    local = local.resolve()
    if not local.is_relative_to(project):
        raise ValueError("local_input_outside_project")
    checks, writes = [], []
    expected_hashes: dict[str, str] = {}
    expected_sizes: dict[str, int] = {}
    expected_hash_commands: list[str] = []
    staged_names = (*input_names, *sorted(checkpoints), *neb_names)
    staged_dirs = sorted({
        str(parent) for name in staged_names for parent in PurePosixPath(name).parents
        if str(parent) != "."
    })
    for name in staged_names:
        if name in sources:
            source = str(sources[name])
            checks.extend(
                [
                    f"test ! -L {quote_linux(source)}",
                    f"source=$(readlink -f -- {quote_linux(source)})",
                    'case "$source" in "$root"/*) ;; *) exit 64;; esac',
                    'test -s "$source"',
                    f"hash_{name}=$(sha256sum -- \"$source\" | cut -d ' ' -f 1)",
                ]
            )
            expected = (arguments.get("expected_remote_hashes") or {}).get(name)
            if expected:
                if not re.fullmatch(r"[a-f0-9]{64}", expected):
                    raise ValueError("expected_remote_hash_invalid")
                checks.append(f'test "$hash_{name}" = {quote_linux(expected)}')
                expected_hashes[name] = expected
                expected_hash_commands.append(
                    f'test "$(sha256sum -- {quote_linux(workdir + "/" + name)} | cut -d " " -f 1)" = {quote_linux(expected)}'
                )
            else:
                expected_hash_commands.append(
                    f'test "$(sha256sum -- {quote_linux(workdir + "/" + name)} | cut -d " " -f 1)" = "$hash_{name}"'
                )
            writes.extend(
                [
                    f"cp --no-clobber -- {quote_linux(source)} {quote_linux(workdir + '/' + name)}",
                    f"printf '%s  %s\\n' \"$hash_{name}\" {quote_linux(workdir + '/' + name)} | sha256sum --status -c -",
                ]
            )
        else:
            path = bundle_input_path(local, name, selected)
            if (
                path.is_symlink()
                or any(parent.is_symlink() for parent in path.parents if parent != local.parent)
                or not path.resolve().is_relative_to(project.resolve())
                or not path.is_file()
                or not 0 < path.stat().st_size <= 8_000_000
            ):
                raise ValueError("local_input_missing_or_unsafe:" + name)
            data = path.read_bytes()
            if name == "INCAR" and neb_count is not None:
                try:
                    declared = declared_image_count(data.decode("utf-8"))
                except ValueError as exc:
                    raise ValueError("neb_image_count_invalid") from exc
                if declared != neb_count:
                    raise ValueError("neb_images_incar_mismatch")
            digest = hashlib.sha256(data).hexdigest()
            if name == "POSCAR" and selected is not None and (
                selected["sha256"] != digest or selected["bytes"] != len(data)
            ):
                raise ValueError("vasp_selected_structure_changed")
            expected_hashes[name] = digest
            expected_sizes[name] = len(data)
            expected_hash_commands.append(
                f'test "$(sha256sum -- {quote_linux(workdir + "/" + name)} | cut -d " " -f 1)" = {quote_linux(digest)}'
            )
            encoded = base64.b64encode(data).decode("ascii")
            writes.extend(
                [
                    f"printf %s {quote_linux(encoded)} | base64 --decode > {quote_linux(workdir + '/' + name)}",
                    f"printf '%s  %s\\n' {digest} {quote_linux(workdir + '/' + name)} | sha256sum --status -c -",
                ]
            )
    from project_layout import remote_directory_commands, reuse_only_remote_bundle

    reuse_only = reuse_only_remote_bundle(root, workdir)

    command = "\n".join(
        [
            "set -euo pipefail",
            "umask 077",
            # A new project's root may not exist yet; create only the declared
            # root. An existing destination is reusable only when its complete
            # file tree is the expected input tree and every file matches the
            # expected hash; no existing file is overwritten.
            f"test -d {quote_linux(workdir)}" if reuse_only else f"mkdir -p -- {quote_linux(root)}",
            f"test ! -L {quote_linux(root)} || {{ echo remote_input_path_identity_conflict >&2; exit 73; }}",
            f"probe={quote_linux(workdir)}",
            f"while test \"$probe\" != {quote_linux(root.rstrip('/'))}; do",
            '  test ! -L "$probe" || { echo remote_input_path_identity_conflict >&2; exit 73; }',
            '  probe=$(dirname -- "$probe")',
            'done',
            f"root=$(readlink -f -- {quote_linux(root)})",
            *([] if reuse_only else remote_directory_commands(root)),
            f"path=$(readlink -m -- {quote_linux(workdir)})",
            'case "$path" in "$root"/*) ;; *) exit 64;; esac',
            'created=0',
            *checks,
            'test -d "$path"' if reuse_only else 'mkdir -p -- "$(dirname -- "$path")"',
            'if test -e "$path" || test -L "$path"; then',
            '  test -d "$path"; test ! -L "$path"',
            '  while IFS= read -r existing; do',
            '    test ! -L "$existing"',
            '    relative=${existing#"$path"/}',
            '    case "$relative" in',
            f"      {'|'.join(staged_names)} ) test -f \"$existing\" ;;",
            *([f"      {'|'.join(staged_dirs)} ) test -d \"$existing\" ;;"] if staged_dirs else []),
            '      *) echo remote_input_existing_content_conflict >&2; exit 73 ;;',
            '    esac',
            '  done < <(find "$path" -mindepth 1 -print)',
            'else',
            *(['  exit 73'] if reuse_only else []),
            '  mkdir -- "$path"',
            '  created=1',
            *(
                [
                    f"  mkdir -- {quote_linux(workdir + '/' + str(index).zfill(2))}"
                    for index in range(neb_count + 2)
                ]
                if neb_count is not None
                else []
            ),
            'fi',
            'if test "$created" = 1; then',
            '  set -o noclobber',
            *[f"  {line}" for line in writes],
            'fi',
            *[line + ' || { echo remote_input_hash_conflict >&2; exit 74; }'
              for line in expected_hash_commands],
            f"cd -- {quote_linux(workdir)}",
            "sha256sum -- " + " ".join(staged_names),
            *[
                f"printf '__CHEM_INPUT_SIZE__ %s %s\\n' \"$(wc -c < {quote_linux(name)} | tr -d '[:space:]')\" {quote_linux(name)}"
                for name in staged_names
            ],
            'printf "__CHEM_INPUT_REUSED__ %s\\n" "$((1-created))"',
        ]
    )
    if arguments.get("execute") is not True:
        return {"status": "planned", "remote_command": command, "readback_verified": False}
    execution = mutation(arguments, executor, command, paths=[root, workdir, *sources.values()])
    hashes = {}
    sizes = {}
    staging_reused = None
    expected_names = set(staged_names)
    malformed = False
    for line in str(execution.get("stdout") or "").splitlines():
        match = re.fullmatch(r"([a-f0-9]{64})  ([A-Za-z0-9_./-]+)", line)
        if match:
            # Older transports also reported unstaged metadata sidecars.
            if match[2] not in expected_names:
                continue
            if match[2] in hashes:
                malformed = True
            else:
                hashes[match[2]] = {"sha256": match[1]}
        elif line.startswith("__CHEM_INPUT_SIZE__"):
            size = re.fullmatch(r"__CHEM_INPUT_SIZE__ ([1-9][0-9]{0,18}) ([A-Za-z0-9_./-]+)", line)
            if size and size[2] not in expected_names:
                continue
            if not size or size[2] in sizes:
                malformed = True
            else:
                sizes[size[2]] = int(size[1])
        elif line.startswith("__CHEM_INPUT_REUSED__"):
            reuse = re.fullmatch(r"__CHEM_INPUT_REUSED__ ([01])", line)
            if not reuse or staging_reused is not None:
                malformed = True
                staging_reused = None
            else:
                staging_reused = reuse[1] == "1"
    if malformed:
        staging_reused = None
    for name, identity in hashes.items():
        if name in sizes:
            identity["bytes"] = sizes[name]
    verified = (
        execution.get("status") == "completed"
        and not malformed
        and set(hashes) == set(sizes) == expected_names
        and all(sizes.get(name) == size for name, size in expected_sizes.items())
        and all(hashes.get(name, {}).get("sha256") == digest for name, digest in expected_hashes.items())
    )
    return {
        "status": "prepared" if verified else "blocked",
        "execution": execution,
        "input_identity": hashes,
        "readback_verified": verified,
        "files_written": staging_reused is False,
        "reused_existing_inputs": verified and staging_reused is True,
        "transfer_summary": {
            "planned_files": len(staged_names),
            "transferred_files": sum(name not in sources for name in staged_names) if staging_reused is False else 0,
            "transferred_bytes": sum(sizes.get(name, 0) for name in staged_names if name not in sources) if staging_reused is False else 0,
            "reused_files": len(staged_names) if staging_reused is True else 0,
            "remote_copied_files": len(sources) if staging_reused is False else 0,
            "temporary_cleanup": "not_needed",
        },
        "blockers": [] if verified else ["remote_input_staging_not_verified"],
        "workdir": str(local),
        "remote_workdir": workdir,
    }


def _restart_parent_mismatch(record, digests):
    """Check the parent's recorded bytes before any restart transformations."""
    for name, digest in digests.items():
        section = "input_identity" if name in INPUTS else "output_identity"
        entry = (record.get(section) or {}).get(name)
        if entry is not None and (
            not isinstance(entry, dict)
            or str(entry.get("sha256") or "").removeprefix("sha256:") != digest
        ):
            return {
                "status": "blocked",
                "blockers": ["restart_parent_identity_mismatch:" + name],
                "submission_performed": False,
            }
    return None


def recover_remote_geometry(arguments, source, record, executor):
    from project_layout import recovery_paths
    from project_tasks import latest_task, save_task_event, task_directory

    electronic = arguments.get("recovery_mode") == "electronic"
    if (
        arguments.get("recovery_mode") not in {"final_geometry", "electronic"}
        or source.get("engine") != "vasp"
    ):
        raise ValueError("recovery_mode_unsupported")
    new_id = str(arguments.get("new_task_id") or "")
    if not arguments.get("_recovery_workdir"):
        paths = recovery_paths(source, arguments)
        arguments = {
            **arguments,
            "new_remote_workdir": paths.get("remote_workdir"),
            "_recovery_workdir": paths["workdir"],
        }
    task_directory({**source, "task_id": new_id})
    if new_id == record["task_id"] or latest_task({**source, "task_id": new_id}):
        raise ValueError("new_task_identity_required")
    old = str(source["remote_workdir"])
    new = str(arguments.get("new_remote_workdir") or "")
    scoped_paths(source, old, new)
    if electronic and not record.get("scheduler_terminal_confirmed"):
        raise ValueError("electronic_restart_requires_confirmed_terminal_source")
    if new == old:
        raise ValueError("new_remote_workdir_required")
    if not electronic:
        from chem_compute_ops.project_recovery import geometry_recovery_report
        from chem_compute_vasp.calculation_analysis import relaxation_overrides
        from vaspkit_remote import recovery_preview, recovery_script

        overrides = relaxation_overrides(arguments)
        if arguments.get("execute") is True and not record.get("scheduler_terminal_confirmed"):
            raise ValueError("geometry_restart_requires_confirmed_terminal_source")
        next_args = {
            **source,
            **arguments,
            "task_id": new_id,
            "remote_workdir": new,
            "workdir": arguments["_recovery_workdir"],
        }
        for key in ("job_id", "job_ids", "scheduler_workdir", "array_task_index",
                    "expected_remote_hashes", "remote_input_sources", "restart_identity"):
            next_args.pop(key, None)
        if overrides:
            next_args["task_family"] = "relax"
        result = {
            "status": "planned",
            "task_id": new_id,
            "workdir": next_args["workdir"],
            "remote_workdir": new,
            "execution_location": "remote_target",
            "source_contcar": old + "/CONTCAR",
            "incar_overrides": overrides,
            "submission_performed": False,
            "readback_verified": False,
        }
        if arguments.get("execute") is not True:
            result["source_review"] = recovery_preview(source, arguments, record, old=old, new=new)
            return result
        script = recovery_script(source, arguments, record, old=old, new=new)
        execution = mutation(
            next_args, executor, script, paths=[old, new], action="prepare_vasp_inputs"
        )
        try:
            observed = json.loads(str(execution.get("stdout") or ""))
        except (ValueError, TypeError):
            observed = {}
        if execution.get("status") == "completed" and isinstance(observed, dict):
            result.update(observed)
        else:
            result.update(
                status="blocked",
                blockers=execution.get("blockers") or ["remote_geometry_recovery_execution_failed"],
            )
        if result.get("status") == "planned" or (
            result.get("status") == "prepared" and result.get("readback_verified") is not True
        ):
            result.update(status="blocked", blockers=["remote_geometry_recovery_receipt_invalid"])
        # The transport can echo the entire Python program and its JSON receipt.
        result["execution"] = {
            k: v for k, v in execution.items()
            if k not in {"command_preview", "stdout", "remote_command", "stdin_text"}
        }
        if result.get("status") == "prepared" and result.get("readback_verified") is True:
            identity = result.get("input_identity") or {}
            changes = result.get("incar_changes") or {}
            if overrides and (
                not all(identity.get(name, {}).get("sha256") for name in INPUTS)
                or not result.get("source_contcar_sha256")
                or not result.get("parent_sha256")
                or {k: v.get("after") for k, v in changes.items()} != overrides
            ):
                return {**result, "status": "blocked", "readback_verified": False,
                        "blockers": ["remote_geometry_recovery_receipt_invalid"]}
            if identity and result.get("parent_sha256"):
                report = geometry_recovery_report(
                    arguments, result["parent_sha256"], result["source_contcar_sha256"],
                    identity, changes, readback=True,
                )
                report["verified_parent_inputs"] = sorted(
                    set(record.get("input_identity") or {}).intersection(INPUTS)
                )
                report["potcar_action"] = (result.get("potcar") or {}).get("action")
                report["geometry"] = result.get("geometry")
                result["recovery_report"] = report
                result["lineage"] = {
                    "parent_task_id": record["task_id"],
                    "parent_calculation_id": record.get("calculation_id"),
                    "recovery_mode": "final_geometry",
                    "parent_allocation_sha256": collection_allocation_digest(record),
                    "recovery_report": report,
                }
            result["task_record_ref"] = save_task_event(
                remote_geometry_context(next_args), action="recover_inputs", result={**result, "job_ids": []}
            )
        return result
    # Source geometry must be parsed and species/count/cell compared before copy.
    from servers import vasp

    snapshot = vasp.vasp_validate_input_set({**source, "backend": "remote", "workdir": old})
    if snapshot.get("status") != "ok":
        return snapshot
    snapshot_dir = Path(snapshot["snapshot_workdir"])
    input_metadata = {row["name"]: row for row in snapshot.get("remote", {}).get("files", [])}
    # Only the original remote POTCAR digest is authoritative. The local file
    # is a redacted summary. Reuse the three other verified byte strings below.
    potential = input_metadata.get("POTCAR", {}).get("sha256")
    if not re.fullmatch(r"[a-f0-9]{64}", str(potential)):
        raise ValueError("source_potential_identity_required")
    inputs = {name: (snapshot_dir / name).read_bytes() for name in ("POSCAR", "INCAR", "KPOINTS")}
    digests = {name: hashlib.sha256(raw).hexdigest() for name, raw in inputs.items()}
    for name, digest in digests.items():
        if name in input_metadata and input_metadata[name].get("sha256") != digest:
            raise ValueError("restart_snapshot_changed:" + name)
    if mismatch := _restart_parent_mismatch(record, {**digests, "POTCAR": potential}):
        return mismatch
    root = str(source["remote_root"])
    contcar = old + "/CONTCAR"
    read_command = "\n".join(
        [
            "set -euo pipefail",
            f"root=$(readlink -f -- {quote_linux(root)})",
            f"path=$(readlink -f -- {quote_linux(contcar)})",
            'case "$path" in "$root"/*) ;; *) exit 64;; esac',
            f'test ! -L {quote_linux(contcar)}; test -s "$path"',
            'test "$(stat -c %s -- "$path")" -le 8000000',
            'before=$(sha256sum -- "$path")',
            'base64 -- "$path"',
            'test "$before" = "$(sha256sum -- "$path")"',
        ]
    )
    observation = executor(
        target=source["target"],
        remote_command="bash -lc " + quote_linux(read_command),
        timeout_seconds=30,
        tool_id="read_contcar",
        side_effect_level="P3_remote_probe",
        expected_outputs=[],
    )
    if observation.get("status") != "completed" or observation.get("stdout_truncated"):
        return {
            "status": "blocked", "blockers": ["restart_geometry_read_failed"],
            "submission_performed": False,
        }
    data = base64.b64decode("".join(str(observation.get("stdout") or "").split()), validate=True)
    if mismatch := _restart_parent_mismatch(record, {"CONTCAR": hashlib.sha256(data).hexdigest()}):
        return mismatch
    from chem_compute_vasp.calculation_analysis import compare_geometry_text

    reference = inputs["POSCAR"].decode("utf-8")
    from chem_compute_vasp.calculation_analysis import incar_values

    incar_text = inputs["INCAR"].decode("utf-8")
    geometry = compare_geometry_text(
        reference, data.decode("utf-8"), source.get("scientific_spec") or {}
    )
    if geometry["blockers"]:
        return {"status": "blocked", "blockers": geometry["blockers"], "geometry": geometry}
    next_args = {
        **source,
        **arguments,
        "task_id": new_id,
        "remote_workdir": new,
        "workdir": arguments["_recovery_workdir"],
        "local_bundle_dir": arguments["_recovery_workdir"],
        "remote_input_sources": {
            name: old + "/" + ("CONTCAR" if name == "POSCAR" else name) for name in INPUTS
        },
        "expected_remote_hashes": {"POSCAR": hashlib.sha256(data).hexdigest()},
    }
    for key in (
        "scheduler_workdir",
        "array_task_index",
        "job_id",
        "job_ids",
        "restart_identity",
        "electronic_restart_mode",
    ):
        next_args.pop(key, None)
    if electronic:
        from chem_compute_vasp.calculation_analysis import render_incar_stage
        from chem_compute_vasp.electronic_restart import validate_restart

        from chem_compute_vasp import checkpoint_probe

        mode = arguments.get("electronic_restart_mode")
        names = {
            "wavefunction": ["WAVECAR"],
            "charge": ["CHGCAR"],
            "wavefunction_and_charge": ["WAVECAR", "CHGCAR"],
        }.get(mode)
        if not names:
            raise ValueError("explicit_electronic_restart_mode_required")
        probe = Path(checkpoint_probe.__file__).read_text()
        observed = executor(
            target=source["target"],
            remote_command="python3 -c "
            + quote_linux(probe)
            + " "
            + quote_linux(old)
            + " "
            + " ".join(names),
            timeout_seconds=120,
            tool_id="checkpoint_integrity",
            side_effect_level="P3_remote_probe",
            expected_outputs=[],
        )
        if observed.get("status") != "completed" or observed.get("stdout_truncated"):
            # Do not embed the full remote Python program or arbitrary stderr.
            reason = str(observed.get("stderr") or "").strip()
            if not re.fullmatch(r"(?:wavecar|chgcar|checkpoint|poscar)_[a-z_]+", reason):
                reason = "checkpoint_probe_failed"
            return {
                "status": "blocked",
                "blockers": ["checkpoint_integrity_failed"],
                "inspection": {
                    "status": observed.get("status"), "exit_code": observed.get("exit_code"),
                    "failure_class": observed.get("failure_class"), "reason": reason,
                    "artifacts": names,
                },
                "submission_performed": False,
            }
        metadata = json.loads(observed["stdout"])
        if not isinstance(metadata, dict) or set(metadata) != set(names) or any(
            not isinstance(row, dict) or not re.fullmatch(r"[a-f0-9]{64}", str(row.get("sha256", "")))
            for row in metadata.values()
        ):
            raise ValueError("verified_checkpoint_identity_required")
        if mismatch := _restart_parent_mismatch(record, {name: metadata[name]["sha256"] for name in names}):
            return mismatch
        updates = validate_restart(incar_text, data.decode(), metadata, mode)
        incar = incar_values(render_incar_stage(incar_text, updates))
        reasons = {
            "ISTART": (
                "读取已校验的 WAVECAR 作为波函数起点。"
                if mode != "charge"
                else "仅复用电荷密度。波函数从头初始化。"
            ),
            "ICHARG": (
                "由已校验的 WAVECAR 中读取的波函数构建初始电荷密度。"
                if mode == "wavefunction"
                else "从已校验的 CHGCAR 读取初始电荷密度。"
            ),
            **(
                {"NBANDS": "为保持波函数格式一致而沿用已校验的 WAVECAR 中记录的能带数。"}
                if "NBANDS" in updates
                else {}
            ),
            **(arguments.get("parameter_reasons") or {}),
        }
        annotated_incar = render_annotated_incar(
            incar,
            task_family="restart",
            source="inherited",
            parameter_reasons=reasons,
            parameter_sources={name: "explicit" for name in updates},
            vasp_version=arguments.get("vasp_version"),
        )
        missing = list(missing_task_parameter_reasons(incar, reasons))
        from servers.structure_poscar import strip_poscar_velocity_block
        from servers.vasp_audit_utils import parse_poscar

        # Static VASP jobs can append zero velocities to CONTCAR. Keep geometry
        # bytes verbatim and bind the checkpoint to the exact POSCAR we stage.
        # Never discard a dynamics state on an electronic-only restart.
        nsw = int(incar.get("NSW", "0"))
        if nsw <= 0 or int(incar.get("IBRION", "0")) != 0:
            data = strip_poscar_velocity_block(data)
        target_geometry = parse_poscar(snapshot_dir / "POSCAR", text=data.decode("utf-8"))
        if not target_geometry.get("parseable"):
            return {
                "status": "blocked",
                "blockers": target_geometry["problems"],
                "submission_performed": False,
            }
        local = Path(next_args["local_bundle_dir"])
        if arguments.get("execute") is not True or missing:
            return {
                "status": "blocked" if missing and arguments.get("execute") is True else "planned",
                **(
                    {"blockers": ["missing_incar_parameter_reasons"]}
                    if missing and arguments.get("execute") is True
                    else {}
                ),
                "restart_identity": metadata,
                "incar_overrides": updates,
                "incar_preview": annotated_incar,
                "missing_incar_parameter_reasons": missing,
                "remote_workdir": new,
                "submission_performed": False,
            }
        local.mkdir(parents=True, exist_ok=False)
        from chem_compute_core.file_output import write_new_bytes

        write_new_bytes(local / "INCAR", annotated_incar.encode("utf-8"))
        for name in ("POSCAR", "KPOINTS"):
            write_new_bytes(
                local / name, data if name == "POSCAR" else inputs[name]
            )
        next_args["remote_input_sources"] = {
            "POTCAR": old + "/POTCAR",
            **{name: old + "/" + name for name in names},
        }
        next_args["expected_remote_hashes"] = {name: metadata[name]["sha256"] for name in names}
        next_args["expected_remote_hashes"]["POTCAR"] = potential
        binding = {
            name: hashlib.sha256((local / name).read_bytes()).hexdigest()
            for name in ("INCAR", "POSCAR", "KPOINTS")
        }
        binding["POTCAR"] = potential
        for details in metadata.values():
            details["target_input_sha256"] = binding
        next_args["restart_identity"] = metadata
        next_args["electronic_restart_mode"] = mode
    result = stage_remote_inputs(next_args, executor)
    if result.get("readback_verified"):
        result["task_id"] = new_id
        result["restart_identity"] = next_args.get("restart_identity", {})
        result["lineage"] = {
            "parent_task_id": record["task_id"], "parent_calculation_id": record.get("calculation_id"),
            "parent_allocation_sha256": collection_allocation_digest(record), "recovery_mode": "electronic",
        }
        result["submission_performed"] = False
        result["task_record_ref"] = save_task_event(
            next_args, action="recover_inputs", result={**result, "job_ids": []}
        )
    return result


_ADOPT_OPERATION = {
    "type": "string", "enum": ["collect", "analyze", "observe", "adjust_queue", "cancel"],
    "description": "Verify explicit project_lease_path or lease_id and remember its reference. Every operation rechecks current scope and validity.",
}
_EXPECTED_ALLOCATION = {
    "type": "object", "minProperties": 1, "additionalProperties": False,
    "description": "Match all supplied fields against fresh Slurm evidence. Use the recorded submit_time clock (site time for historical imports, UTC for UTC receipts). A verified state change refreshes the bound task.",
    "properties": {key: {"type": "string", "minLength": 1} for key in (
        "owner", "submit_time", "cluster", "sluid", "original_sluid", "job_id",
        "remote_workdir", "scheduler_workdir", "target", "remote_root",
    )},
}


def _adoption_bundle_conflict(project, arguments, input_hashes):
    """Check an explicitly paired local bundle against the same manifest as the job."""
    from chem_compute_core.file_output import PinnedOutputDirectory
    from chem_compute_ops.project_layout import directory_path

    local = directory_path(project, arguments["local_bundle_dir"], existing_bundle=True)
    if arguments.get("workdir") and directory_path(project, arguments["workdir"], existing_bundle=True) != local:
        raise ValueError("one_run_directory_required")
    mismatches = []
    with PinnedOutputDirectory(local) as folder:
        for name in INPUTS:
            try:
                data, _ = folder.read_bytes(name, max_bytes=128_000_000)
            except FileNotFoundError:
                if name == "POTCAR":
                    # Potentials can be installed exclusively on the remote site.
                    continue
                raise ValueError("local_input_missing_or_unsafe:" + name) from None
            except (OSError, ValueError) as exc:
                raise ValueError("local_input_missing_or_unsafe:" + name) from exc
            observed = hashlib.sha256(data).hexdigest()
            if observed != input_hashes[name]:
                mismatches.append({"field": name, "expected_sha256": input_hashes[name],
                                   "observed_sha256": observed})
        folder.verify()
    if mismatches:
        return {"status": "blocked", "blockers": ["adoption_local_input_identity_mismatch"],
                "input_identity_mismatches": mismatches, "side_effects_executed": False}
    return None


def verify_project_scheduler_job(
    arguments, executor, *, project, input_hashes=None, scheduler_workdir=None, existing=None
):
    job = str(arguments.get("job_id") or "")
    if not SLURM_ALLOCATION_ID.fullmatch(job):
        raise ValueError("concrete_job_id_required")
    workdir = str(arguments.get("remote_workdir") or "")
    scheduler_workdir = str(scheduler_workdir or workdir)
    root = scoped_paths(arguments, workdir, scheduler_workdir)
    inputs = input_hashes or {}
    utc = scheduler_uses_utc(existing or {})
    command = "\n".join(
        [
            "set -euo pipefail",
            "export LC_ALL=C",
            "export TZ=UTC SLURM_TIME_FORMAT=standard" if utc else "export SLURM_TIME_FORMAT=standard",
            "unset SLURM_CLUSTERS",
            f"root=$(readlink -f -- {quote_linux(root)})",
            f"path=$(readlink -f -- {quote_linux(workdir)})",
            f"scheduler_path=$(readlink -f -- {quote_linux(scheduler_workdir)})",
            'test -d "$path"',
            'case "$path" in "$root"/*) ;; *) exit 64;; esac',
            'test -d "$scheduler_path"',
            'case "$scheduler_path" in "$root"/*) ;; *) exit 64;; esac',
            f"if ! rows=$(squeue --local --noheader --array --jobs={job} --format='%i|%u|%Z|%T|%V|%F|%K' 2>&1); then",
            '  if [[ "$rows" == *"Invalid job id specified"* ]]; then rows="";',
            '  else printf "%s\\n" "$rows" >&2; exit 65; fi',
            "fi",
            "source=squeue",
            'if test -z "$rows"; then',
            'source=sacct',
            scheduler_accounting_format("JobID%64,User%128,WorkDir%4096,State%32,ExitCode,Submit%32"),
            'printf "ACCOUNT_FIELDS=%s\n" "$account_fields"',
            f'rows=$(sacct -n -P -j {job} --local --duplicates --format="$account_fields")',
            "fi",
            'printf "OWNER=%s\\nWORKDIR=%s\\nSCHEDULER_WORKDIR=%s\\nSOURCE=%s\\n%s\\n" "$(id -un)" "$path" "$scheduler_path" "$source" "$rows"',
            *(
                f'file="$path"/{quote_linux(name)}; '
                'if test -f "$file" && test ! -L "$file" && test "$(readlink -f -- "$file")" = "$file"; '
                f'then digest=$(sha256sum < "$file"); printf "INPUT|%s|%s\\n" {quote_linux(name)} "${{digest%% *}}"; fi'
                for name in inputs
            ),
        ]
    )
    if arguments.get("execute") is not True:
        return {"status": "planned", "remote_command": command}
    observed = executor(
        target=arguments["target"],
        remote_command="bash -lc " + quote_linux(command),
        timeout_seconds=30,
        tool_id="squeue",
        side_effect_level="P3_remote_probe",
        expected_outputs=[],
    )
    if (not isinstance(observed, dict) or observed.get("timed_out") or observed.get("stderr_truncated")
            or type(observed.get("exit_code", 0)) is not int or observed.get("exit_code", 0) != 0
            or observed.get("failure_class") or observed.get("blockers")):
        return {"status": "blocked", "blockers": ["adoption_probe_incomplete"],
                "job_id": job, "next_action": "adopt", "side_effects_executed": False,
                "retry_submission_permitted": False}
    lines = str(observed.get("stdout") or "").splitlines()
    owner = next((line[6:] for line in lines if line.startswith("OWNER=")), None)
    path = next((line[8:] for line in lines if line.startswith("WORKDIR=")), None)
    observed_scheduler_workdir = next(
        (line[18:] for line in lines if line.startswith("SCHEDULER_WORKDIR=")), None
    )
    source = next((line[7:] for line in lines if line.startswith("SOURCE=")), None)
    matches = [line.split("|") for line in lines if line.split("|")[0] == job]
    headers = [line.removeprefix("ACCOUNT_FIELDS=") for line in lines if line.startswith("ACCOUNT_FIELDS=")]
    columns = headers[0] if headers else ""
    if headers:
        names = [field.split("%", 1)[0] for field in columns.split(",")]
        if (source != "sacct" or len(headers) != 1 or len(names) != len(set(names))
                or names[:6] != ["JobID", "User", "WorkDir", "State", "ExitCode", "Submit"]
                or any(name not in SLURM_ACCOUNTING_IDENTITY for name in names[6:])):
            return {"status": "blocked", "blockers": ["adoption_accounting_columns_invalid"],
                    "job_id": job, "side_effects_executed": False, "next_action": "reconcile"}
    if source == "sacct" and columns:
        counts = {len(columns.split(","))}
    elif source == "sacct":
        matches = [row[:-1] if row[-1] == "" else row for row in matches]
        counts = {4, 5, 6}
    else:
        counts = {4, 5, 7}
    if (
        observed.get("status") != "completed"
        or observed.get("stdout_truncated")
        or source not in {"squeue", "sacct"}
        or any(sum(line.startswith(key) for line in lines) != 1
               for key in ("OWNER=", "WORKDIR=", "SCHEDULER_WORKDIR=", "SOURCE="))
        or not owner
        or path != workdir
        or not observed_scheduler_workdir
        or observed_scheduler_workdir != scheduler_workdir
        or len(matches) != 1
        or len(matches[0]) not in counts
        or matches[0][1:3] != [owner, observed_scheduler_workdir]
        or not matches[0][3].strip()
    ):
        return {
            "status": "blocked",
            "blockers": ["job_owner_or_workdir_not_verified"],
            "execution": observed,
        }
    hash_rows = [
        (fields[1], fields[2])
        for line in lines if line.startswith("INPUT|")
        and len(fields := line.split("|")) == 3
    ]
    observed_hashes = dict(hash_rows)
    if inputs and (len(hash_rows) != len(observed_hashes) or observed_hashes != inputs):
        return {
            "status": "blocked", "blockers": ["ssh_fallback_remote_input_identity_mismatch"],
            "input_identity_mismatches": [
                {"field": name, "expected_sha256": digest, "observed_sha256": observed_hashes.get(name)}
                for name, digest in sorted(inputs.items()) if observed_hashes.get(name) != digest
            ],
        }
    row = matches[0]
    submit_time_index = 5 if source == "sacct" else 4
    submit_time = row[submit_time_index] if len(row) > submit_time_index else None
    if submit_time not in (None, "", "Unknown", "N/A") and not valid_submit_time(submit_time):
        return {"status": "blocked", "blockers": ["adoption_submit_time_invalid"],
                "job_id": job, "next_action": "reconcile", "side_effects_executed": False}
    stage = allocation_stage(row[3])
    if source == "sacct" and stage == "completed" and len(row) >= 5 and row[4] not in {"", "0:0"}:
        return {"status": "blocked", "blockers": ["adoption_scheduler_exit_conflict"],
                "job_id": job, "scheduler_state": row[3], "scheduler_exit_code": row[4],
                "next_action": "reconcile", "side_effects_executed": False}
    identity_metadata = scheduler_accounting_metadata(columns, row[1:])
    if "_" in job:
        array_job, array_task = job.split("_", 1)
        if (source == "squeue" and len(row) == 7 and row[5:] != [array_job, array_task]) or (
            identity_metadata.get("array_job_id", array_job) != array_job
            or identity_metadata.get("array_task_id", array_task) != array_task
        ):
            return {"status": "blocked", "blockers": ["array_job_identity_mismatch"]}
        identity_metadata.update(array_job_id=array_job, array_task_id=array_task)
    if "+" in job:
        het_job, offset = job.split("+", 1)
        if (identity_metadata.get("het_job_id", het_job) != het_job
                or identity_metadata.get("het_job_offset", offset) != offset):
            return {"status": "blocked", "blockers": ["heterogeneous_job_identity_mismatch"]}
        identity_metadata.update(het_job_id=het_job, het_job_offset=offset)
    return {
        "status": "verified",
        "job_id": job,
        "job_identity": {
            "job_id": job,
            "owner": owner,
            "target": arguments["target"],
            "project_root": str(project),
            "remote_root": root,
            "remote_workdir": path,
            "scheduler_workdir": observed_scheduler_workdir,
            "source": source if source in {"squeue", "sacct"} else None,
            **({"submit_time": submit_time} if valid_submit_time(submit_time) else {}),
            **({"submit_time_clock": "UTC"} if utc else {}),
            "history_is_authorization": False,
            **identity_metadata,
        },
        "scheduler_state": matches[0][3],
        **({"scheduler_exit_code": row[4]} if source == "sacct" and len(row) >= 5 else {}),
        "scheduler_terminal_confirmed": stage in {"completed", "failed", "timeout", "cancelled"},
        "history_is_authorization": False,
        **({"input_identity": {
            name: {"sha256": digest, "source": "verified_remote_adoption",
                   **({"content_redacted": True} if name == "POTCAR" else {})}
            for name, digest in observed_hashes.items()
        }} if inputs else {}),
    }


def guarded(handler):
    @wraps(handler)
    def call(arguments):
        try:
            return handler(arguments)
        except (ValueError, OSError, KeyError, ImportError) as exc:
            return {"status": "blocked", "blockers": [str(exc)]}

    return call


def _read_only_preview(handler):
    @wraps(handler)
    def call(arguments):
        with project_authorization_scope(None, read_only=arguments.get("execute") is not True):
            return handler(arguments)

    return call


def batch_preparation_ready(outcome, *, execute):
    if not isinstance(outcome, dict) or outcome.get("blockers") or outcome.get("submission_uncertain"):
        return False
    if outcome.get("persistence_status") == "failed":
        return False
    status = str(outcome.get("status") or "").strip().lower()
    if execute and outcome.get("can_submit") is False:
        return False
    if status == "planned":
        if not execute:
            return True
        # Remote VASP returns the dry-run scheduler preflight status even
        # after the input bundle has been materialized and read back.
        stages = outcome.get("prepare_stages") or {}
        preflight = stages.get("submission_preflight") or {}
        return (
            stages.get("readback_verified") is True and preflight.get("can_submit") is True
            and not preflight.get("blockers") and bool(outcome.get("input_identity"))
        )
    return status in {"ok", "prepared", "ready", "pass", "passed", "success", "completed", "staged"}


def _with_shared_inputs(arguments, task, shared):
    from chem_compute_vasp.incar_annotations import normalize_incar_tags

    if task.get("engine", arguments.get("engine", "vasp")) != "vasp":
        raise ValueError("shared_inputs_require_vasp")
    individual = task.get("input_bundle_arguments", {})
    if not all(isinstance(source, dict) and all(isinstance(source.get(key, {}), dict)
               for key in ("incar_overrides", "parameter_reasons")) for source in (shared, individual)):
        raise ValueError("invalid_shared_input_bundle")
    bundle = {**shared, **individual}
    for key in ("incar_overrides", "parameter_reasons"):
        if key in shared or key in individual:
            bundle[key] = {
                k: v for source in (shared, individual)
                for k, v in normalize_incar_tags(source.get(key, {}), reasons=key == "parameter_reasons").items()
            }
    return {**task, "input_bundle_arguments": bundle}


def _frequency_axis_warning(poscar: bytes) -> str | None:
    """Use the final assessment's displacement test on the exact inherited bytes."""
    from chem_compute_vasp.force_metrics import ForceMetrics, check_hessian_subspace

    geometry = ForceMetrics.from_poscar(poscar.decode("utf-8"))
    if geometry.lattice is not None and geometry.mask is not None:
        try:
            check_hessian_subspace(geometry.mask, geometry.lattice, "5")
        except ValueError as exc:
            if str(exc) != "cartesian_hessian_differs_from_relaxation_subspace":
                raise
            return str(exc)
    return None


def _batch_submission(
    submit: Callable[[dict[str, Any]], object], values: dict[str, Any],
) -> dict[str, Any]:
    reply = submit(values)
    dispatched = values["execute"] and values.get("backend") != "local"
    if not isinstance(reply, dict):
        reply = {}
    status = str(reply.get("status") or "").strip().lower()
    if not status:
        reason = "batch_submission_receipt_missing"
    elif dispatched and status == "submitted" and not (reply.get("job_id") or reply.get("job_ids")):
        reason = "batch_submission_job_id_missing"
    else:
        return reply
    return {
        **reply,
        "status": "uncertain" if dispatched else "blocked",
        "submission_uncertain": dispatched,
        "retry_permitted": False,
        "blockers": [*(reply.get("blockers") or []), reason],
    }


def _batch_preparation_receipt(prepared):
    """Keep decisions and recovery evidence without repeating image coordinates per row."""
    stages = prepared.get("prepare_stages") or {}
    review = stages.get("neb_review") or {}
    generation = stages.get("local_generation") or {}
    result = {k: prepared[k] for k in (
        "status", "task_id", "task_record_ref", "workdir", "remote_workdir", "files_written",
        "blockers", "warnings", "scientific_warnings", "execution_performed", "can_submit",
        "next_action", "recovery_hint", "submission_uncertain", "persistence_status", "neb_restart",
    ) if k in prepared}
    result["prepare_stages"] = {k: stages[k] for k in ("readback_verified", "remote_workdir", "local_bundle_dir")
                                if k in stages}
    if review:
        result["prepare_stages"]["neb_review"] = {k: review[k] for k in (
            "status", "path_sha256", "blockers", "warnings") if k in review}
    if generation:
        result["prepare_stages"]["local_generation"] = {k: generation[k] for k in (
            "status", "blockers", "missing_incar_parameter_reasons") if k in generation}
    return result


def _launch_profile(values):
    nested = values.get("submit_arguments") or {}
    if not isinstance(nested, dict):
        raise ValueError("batch_submit_arguments_invalid")
    runtime = {**values, **nested}
    resources = runtime.get("resources") or {}
    if not isinstance(resources, dict):
        raise ValueError("batch_resources_invalid")
    return json.dumps({
        **{field: runtime.get(field) for field in (
            "module", "executable", "launcher", "mpi_type", "mpi_library", "stack_limit",
            "jobsub", "reviewed_slurm_script_sha256",
        )},
        "engine": values.get("engine") or "vasp",
        "target": values.get("target"),
        "partition": resources.get("partition"),
    }, sort_keys=True)


def _saved_assessment_check(record, directory, current, *, unavailable=None):
    """Compare only hashes already captured by local VASP assessments, never reopen saved paths."""
    saved = ((record or {}).get("operation_results") or {}).get("assess") or {}
    if (
        saved.get("status") != "accepted" or saved.get("source_dir") != str(directory)
        or saved.get("input_dir") != str(directory) or saved.get("scientific_qualification_passed")
        or (not unavailable and saved.get("stage") != current.get("stage"))
    ):
        return None

    def digests(result):
        values = {
            "OUTCAR": (result.get("summary") or {}).get("source_sha256"),
            "OSZICAR": (result.get("electronic") or {}).get("oszicar_sha256"),
            "vasprun.xml": (result.get("vasprun_xml") or {}).get("source_sha256"),
        }
        for name in ("POSCAR", "CONTCAR", "INCAR", "KPOINTS"):
            values[name] = (result.get("input_sha256") or {}).get(str(directory / name))
        return {name: v for name, v in values.items() if isinstance(v, str) and re.fullmatch("[a-f0-9]{64}", v)}

    prior = digests(saved)
    if "OUTCAR" not in prior:
        return None
    observed = digests(current)
    changed = sorted(k for k in prior.keys() & observed.keys() if prior[k] != observed[k])
    added = sorted(observed.keys() - prior.keys())
    # An early parse failure says nothing about the other files.
    missing = [unavailable] if unavailable else sorted(prior.keys() - observed.keys())
    return {
        "scope": "local_assessment_file_hashes_only", "reuse_authorized": False,
        "status": "incomplete" if missing else "changed" if changed or added else "matched",
        "changed": changed, "added": added, "missing_or_unavailable": missing,
        "unchecked": sorted(prior.keys() - observed.keys() - set(missing)),
        "saved_sha256": prior, "current_sha256": observed,
        "saved_version_line": saved["summary"].get("version_line"),
        "current_version_line": (current.get("summary") or {}).get("version_line"),
    }


class _ProjectVaspActions:
    def __init__(self, executor, *, facade=None):
        self.executor = executor
        self.facade = facade

    def adopt(self, arguments, *, existing=_UNREAD):
        expected = arguments.get("expected_job_identity", {})
        if "expected_job_identity" in arguments and (
            not isinstance(expected, dict) or not expected
            or any(k not in _EXPECTED_ALLOCATION["properties"] or not isinstance(v, str)
                   or not v.strip() for k, v in expected.items())
        ):
            raise ValueError("expected_job_identity_invalid")
        reused = None
        engine = arguments.get("engine") or "vasp"
        if engine not in PROJECT_BATCH_ENGINES:
            raise ValueError("unsupported_engine")
        if existing is _UNREAD:
            existing = latest_task(arguments)
        input_hashes = arguments.get("input_hashes")
        if input_hashes is not None and (
            engine != "vasp" or not isinstance(input_hashes, dict)
            or set(input_hashes) != set(INPUTS)
            or any(not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value)
                   for value in input_hashes.values())
        ):
            raise ValueError("complete_vasp_input_hashes_required")
        check_bundle = input_hashes and arguments.get("local_bundle_dir")
        if check_bundle:
            project = Path(configured_authorization_context(arguments)["project_root"])
            if conflict := _adoption_bundle_conflict(project, arguments, input_hashes):
                return conflict
        if existing:
            context = existing.get("context") or {}
            recorded = existing.get("input_identity") or {}
            # The scheduler may have accepted an earlier attempt while the
            # project still has only the prepared bundle / submit intent.
            binding_job = not existing.get("job_ids") and input_hashes and all(
                recorded.get(name, {}).get("sha256") for name in ("INCAR", "KPOINTS", "POSCAR")
            )
            mismatches = [key for key in ("target", "remote_workdir", "remote_root")
                          if context.get(key) != arguments.get(key)]
            if context.get("engine") != engine:
                mismatches.append("engine")
            if (context.get("scheduler_workdir") or context.get("remote_workdir")) != (
                arguments.get("scheduler_workdir") or arguments.get("remote_workdir")
            ):
                mismatches.append("scheduler_workdir")
            if context.get("backend") != "remote":
                mismatches.append("backend")
            # An uncertain submit can already carry a job number. Never reuse
            # that number as confirmation; retain VASP's unbound input check.
            if not mismatches and existing.get("submission_uncertain") and (engine != "vasp" or existing.get("job_ids")):
                return {"status": "blocked", "task_id": arguments["task_id"],
                        "blockers": ["submission_uncertain_reconcile_required"],
                        "next_action": "reconcile", "side_effects_executed": False}
            if not binding_job and existing.get("job_ids") != [str(arguments.get("job_id"))]:
                mismatches.append("job_id")
            if mismatches:
                return {"status": "blocked", "task_id": arguments["task_id"],
                        "blockers": ["task_record_already_exists"], "task_identity_mismatches": mismatches,
                        "side_effects_executed": False}
            if input_hashes and recorded:
                conflicts = [name for name, digest in input_hashes.items()
                             if recorded.get(name, {}).get("sha256") not in (None, digest)]
                if conflicts:
                    return {"status": "blocked", "blockers": ["adoption_input_identity_conflict"],
                            "input_identity_mismatches": conflicts}
            if not binding_job and (not input_hashes or all(recorded.get(name, {}).get("sha256") for name in input_hashes)):
                reused = {"status": "already_adopted", "job_id": existing["job_ids"][0],
                        "task_id": arguments["task_id"], "event_id": existing["event_id"],
                        "input_identity_bound": bool(recorded), "reused": True,
                        "live_state_verified": False, "side_effects_executed": False}
                if not expected and "inherit_lease_for" not in arguments:
                    return reused
        _, project = task_directory(arguments)
        result = verify_project_scheduler_job(
            arguments,
            self.executor,
            project=project,
            input_hashes=input_hashes,
            scheduler_workdir=arguments.get("scheduler_workdir"),
            existing=existing,
        )
        if result["status"] != "verified":
            return result
        if check_bundle and (conflict := _adoption_bundle_conflict(project, arguments, input_hashes)):
            return conflict
        mismatches = [key for key, value in expected.items() if result["job_identity"].get(key) != value]
        if mismatches:
            return {"status": "blocked", "blockers": ["adoption_scheduler_identity_conflict"],
                    "job_id": result["job_id"], "identity_conflicts": mismatches,
                    "next_action": "reconcile", "side_effects_executed": False}
        previous_identity = {}
        current = (existing or {}).get("lifecycle_stage")
        observed = allocation_stage(result["scheduler_state"])
        if existing and existing.get("job_ids"):
            previous_identity = existing.get("scheduler_identity") or existing.get("historical_job") or {}
            observed_identity = result["job_identity"]
            conflicts = [
                field for field in ("owner", "submit_time", "cluster", "sluid", "original_sluid")
                if previous_identity.get(field) and (expected or "inherit_lease_for" in arguments or observed_identity.get(field))
                and previous_identity[field] != observed_identity.get(field)
            ]
            if existing.get("scheduler_terminal_confirmed") and (
                not result["scheduler_terminal_confirmed"]
                or (current in {"completed", "failed", "cancelled", "timeout"} and current != observed)
            ):
                conflicts.append("scheduler_state")
            if conflicts:
                return {"status": "blocked", "blockers": ["adoption_scheduler_identity_conflict"],
                        "job_id": result["job_id"], "identity_conflicts": conflicts,
                        "next_action": "reconcile", "side_effects_executed": False}
        binding = {}
        operation = arguments.get("inherit_lease_for")
        if "inherit_lease_for" in arguments:
            if operation not in _ADOPT_OPERATION["enum"]:
                raise ValueError("invalid_adoption_operation")
            if operation in {"cancel", "adjust_queue"} and not result["job_identity"].get("submit_time"):
                return {"status": "blocked", "blockers": ["scheduler_submit_time_required"],
                        "next_action": "reconcile", "side_effects_executed": False}
            if not (arguments.get("project_lease_path") or arguments.get("lease_id")):
                raise ValueError("explicit_project_lease_required")
            with project_authorization_scope(str(project)):
                checked = validate_project_lease_scope(
                    arguments, target=arguments["target"], engine=engine, operation=operation,
                    remote_paths=list(dict.fromkeys(result["job_identity"][key]
                                                   for key in ("remote_workdir", "scheduler_workdir"))),
                )
            if checked.get("status") != "authorized":
                return {"status": "blocked", "blockers": checked["blockers"], "job_id": result["job_id"],
                        "next_action": "adopt", "side_effects_executed": False}
            if arguments.get("lease_id") and arguments["lease_id"] != checked["lease_id"]:
                raise ValueError("project_lease_identity_mismatch")
            binding = {"project_lease_path": checked["lease_path"], "lease_id": checked["lease_id"]}
            result["lease_id"] = checked["lease_id"]
            result["lease_checked_for"] = operation
        # Reuse a matching record without another write unless its allocation advanced.
        unchanged_binding = reused and all(existing["context"].get(k) == v for k, v in binding.items())
        refresh = bool(
            unchanged_binding and (previous_identity.get("submit_time") or previous_identity.get("sluid"))
            and current in {"submitted", "running"} and observed not in {"submitted", current}
        )
        if unchanged_binding and not refresh:
            return {**reused, "live_state_verified": True, "job_identity": result["job_identity"],
                    "scheduler_state": result["scheduler_state"], "history_is_authorization": False,
                    **({"scheduler_exit_code": result["scheduler_exit_code"]} if "scheduler_exit_code" in result else {}),
                    **({"lease_id": binding["lease_id"], "lease_checked_for": operation} if binding else {})}
        result["status"] = "adopted"
        if existing:
            result["submission_uncertain"] = False
            for name, identity in result.get("input_identity", {}).items():
                if recorded.get(name, {}).get("sha256") == identity["sha256"]:
                    result["input_identity"][name] = {**recorded[name], **identity}
        recorded_context = {
            key: value for key, value in arguments.items()
            if key not in {"project_lease_path", "lease_id", "array_task_index"}
        }
        try:
            result["task_record_ref"] = save_task_event(
                {
                    **(existing["context"] if reused else recorded_context), **binding,
                    "task_id": arguments["task_id"], "project_root": str(project),
                    "engine": engine, "backend": "remote",
                    "scheduler_workdir": result["job_identity"]["scheduler_workdir"],
                },
                action="reconcile" if existing else "adopt",
                result=result,
                **({"expected_event_id": existing["event_id"]} if existing else {}),
            )
        except (ValueError, OSError) as exc:
            if str(exc) in {"task_record_already_exists", "task_context_changed_during_operation",
                            "task_authority_revision_conflict"}:
                current = latest_task(arguments) or {}
                if (
                    current.get("job_ids") == [result["job_id"]]
                    and current.get("historical_job") == result["job_identity"]
                    and all((current.get("context") or {}).get(k) == v for k, v in binding.items())
                    and (current.get("context") or {}).get("engine") == engine
                    and all(
                        (current.get("input_identity") or {}).get(name, {}).get("sha256") == digest
                        for name, digest in (input_hashes or {}).items()
                    )
                ):
                    if current.get("submission_uncertain"):
                        return {**result, "status": "blocked", "next_action": "reconcile",
                                "submission_uncertain": True, "blockers": ["submission_uncertain_reconcile_required"],
                                "side_effects_executed": False}
                    return {**result, "status": "already_adopted", "reused": True,
                            "task_id": arguments["task_id"], "event_id": current["event_id"],
                            "input_identity_bound": bool(current.get("input_identity")),
                            "persistence_status": "saved", "side_effects_executed": False}
            return {**result, "status": "blocked", "persistence_status": "failed",
                    "blockers": [str(exc)], "next_action": "adopt", "job_identity_verified": True,
                    "submission_attempted": False, "retry_submission_permitted": False}
        result["persistence_status"] = "saved"
        if refresh:
            result.update(reused, live_state_verified=True, event_id=result["task_record_ref"].rsplit("/", 1)[-1])
        if existing:
            result["input_identity_bound"] = bool(result.get("input_identity") or recorded)
        return result

    def route(self, arguments):
        from chem_compute_campaign.workflow_recipe_registry import (
            VASP_CANDIDATE_LIFECYCLE_RECIPE_ID,
        )

        if arguments.get("delivery_target") == "results":
            return {
                "status": "ok",
                "execution_mode": "assist",
                "delivery_target": "scientific_results",
                "next_tool": "chem_compute_project_workflow",
                "next_arguments": {
                    "action": "create",
                    "start_on_create": True,
                    "recipe_batch": {"recipe_id": VASP_CANDIDATE_LIFECYCLE_RECIPE_ID},
                },
                "required_context": ["project_root", "workflow_id", "max_seconds", "recipe_batch.items"],
                "stages": ["prepare", "submit", "monitor", "collect", "analyze", "qualify"],
                "resume_tool": "chem_compute_project_workflow",
                "resume_arguments": {"action": "status"},
                "uncertain_submit_tool": "chem_compute_project_reconcile",
            }
        return {
            "status": "ok",
            "execution_mode": "assist",
            "steps": [
                "chem_compute_project_submit(execute=true)",
            ],
            "when": "Complete inputs and execution choices are available and the user requests calculation.",
            "after_submit": "Return the trusted job ID and wait for monitor events; no mandatory status/queue/detail/progress call.",
            "optional_operations": {
                "resume": "chem_compute_project_tasks",
                "historical_job": "chem_compute_project_adopt",
                "prepare_only": "chem_compute_project_prepare",
                "preview_or_diagnosis": "chem_compute_project_submit(execute=false)",
                "user_requests_status": "chem_compute_project_status",
                "user_requests_collection": "chem_compute_project_collect(execute=true)",
                "scientific_qualification": "chem_compute_project_vasp_assess",
                "next_stage": "chem_compute_project_advance(submit_next=true)",
                "uncertain_submission": "chem_compute_project_reconcile",
            },
            "reuse_context": "Pass project_root and task_id after first preparation; lease, launcher and scientific checks persist.",
            "research_approval_required": False,
            "array_policy": "Independent task directories via project_batch; aggregate node budget applies across sessions.",
        }

    def assess(self, arguments):
        values, record = hydrate_task(arguments)
        try:
            result, source, _, binding, _ = self.assess_source(values, record)
        except ValueError as exc:
            missing = str(exc).removeprefix("scientific_input_missing_or_symlink:")
            if (arguments.get("execute") is not True and record and not record.get("retained_vasp_collection")
                    and missing != str(exc) and missing in {"OUTCAR", "POSCAR", "INCAR", "KPOINTS"}):
                from vasp_science_source import resolve_science_directories

                directory, _, local_binding = resolve_science_directories(values, record)
                if local_binding is None and (check := _saved_assessment_check(record, directory, {}, unavailable=missing)):
                    return {"status": "blocked", "blockers": [str(exc)], "scientific_qualification_passed": False,
                            "saved_assessment_check": check}
            if str(exc) not in {
                "scientific_input_missing_or_symlink:" + name for name in ("INCAR", "POSCAR", "KPOINTS")
            }:
                raise
            from vasp_science_source import recovery_collection_preview

            preview = recovery_collection_preview(values, record)
            if preview is None:
                raise
            return {"status": "blocked", "blockers": [str(exc)], "next_call": preview,
                    "scientific_qualification_passed": False}
        result["scientific_qualification_passed"] = (
            binding is not None and result.get("status") == "accepted"
        )
        if (binding is None and arguments.get("execute") is not True
                and (check := _saved_assessment_check(record, source, result))):
            result["saved_assessment_check"] = check
        if result["scientific_qualification_passed"]:
            result["qualification_ceiling"] = "engineering_validation"
            result["_retained_vasp_collection_pin"] = binding
        return result

    def assess_source(self, values, record, *, required_inputs=("INCAR", "POSCAR")):
        from chem_compute_vasp.calculation_analysis import (
            assess_directory,
            resolve_scientific_method,
        )
        from chem_compute_vasp.model_identity import (
            MODEL_REQUIRED_INPUT_NAMES,
            bind_model_identity,
            normalize_model_identity_spec,
        )
        from vasp_science_source import (
            infer_vasp_stage,
            original_input_digest,
            resolve_science_directories,
            revalidate_science_source,
        )

        context = configured_authorization_context(values)
        project = Path(context["project_root"])
        spec = dict(values.get("scientific_spec") or {})
        method = resolve_scientific_method(spec)
        if method and method["require_vasprun_xml"]:
            values = {**values, "scientific_spec": {**spec, "require_vasprun_xml": True}}
        model_identity = (record or {}).get("model_identity")
        if normalize_model_identity_spec(spec) is not None or model_identity is not None:
            if model_identity is None:
                raise ValueError("vasp_model_identity_not_prepared")
            current_identity = bind_model_identity(spec, record.get("input_identity"))
            if current_identity != model_identity:
                raise ValueError("vasp_model_identity_changed")
            required_inputs = tuple(dict.fromkeys((*required_inputs, *MODEL_REQUIRED_INPUT_NAMES)))
        directory, input_directory, binding = resolve_science_directories(
            values, record, stage=None, required_inputs=required_inputs
        )
        stage = infer_vasp_stage(values, record, input_directory, binding=binding)
        requested_stage = values.get("stage")
        if requested_stage is not None and requested_stage != stage:
            raise ValueError("scientific_stage_identity_conflict")
        if binding and "KPOINTS" in (record.get("input_identity") or {}):
            required_inputs = tuple(dict.fromkeys((*required_inputs, "KPOINTS")))
        directory, input_directory, binding = resolve_science_directories(
            values, record, stage=stage, required_inputs=required_inputs
        )
        if not directory.is_relative_to(project):
            raise ValueError("scientific_source_outside_project")
        for key in ("parent_path", "frozen_parent_path"):
            if spec.get(key):
                parent = Path(spec[key]).absolute()
                if not parent.is_relative_to(project):
                    raise ValueError("scientific_parent_outside_project")
                assert_no_reparse_path(project, parent)
                if not parent.resolve().is_relative_to(project):
                    raise ValueError("scientific_parent_outside_project")
        # A local prepared bundle is not a retained collection. Use the task's
        # original POSCAR identity only for its own directory, never an independent observation.
        prepared = (record or {}).get("prepared_local_bundle_dir")
        expected_poscar = None
        if (
            binding is None and stage == "relax" and prepared
            and (project / prepared).resolve() == input_directory
            and "POSCAR" in (record.get("input_identity") or {})
        ):
            expected_poscar = original_input_digest(record, "POSCAR")
        result = assess_directory(
            directory, spec, stage=stage, input_directory=input_directory,
            expected_poscar_sha256=expected_poscar,
            verify_oszicar=None if binding is None else any(
                item["name"] == "OSZICAR" for item in binding["artifacts"]
            ),
        )
        if model_identity is not None:
            result["model_identity"] = model_identity
            verified = list(MODEL_REQUIRED_INPUT_NAMES)
            potential = input_directory / "POTCAR"
            if "POTCAR" in model_identity["input_sha256"] and (potential.exists() or potential.is_symlink()):
                verified.append("POTCAR")
            for name in verified:
                path = str(input_directory / name)
                expected = model_identity["input_sha256"][name]
                observed = result["input_sha256"].setdefault(path, expected)
                if observed != expected:
                    if binding is None:
                        raise ValueError("assessed_scientific_input_changed")
                    raise ValueError("upstream_input_identity_changed:" + name)
            result["model_identity_locally_verified_inputs"] = verified
        revalidate_science_source(
            values,
            record,
            directory,
            input_directory,
            binding,
            required_inputs=required_inputs,
            assessment_hashes={
                **result["input_sha256"],
                **(
                    {str(directory / "OSZICAR"): result["electronic"]["oszicar_sha256"]}
                    if "oszicar_sha256" in result["electronic"] else {}
                ),
                **(
                    {str(directory / "vasprun.xml"): result["vasprun_xml"]["source_sha256"]}
                    if result["vasprun_xml"]["status"] == "complete"
                    else {}
                ),
            },
            outcar_sha256=result["summary"]["source_sha256"],
        )
        result["source_dir"] = str(directory)
        result["input_dir"] = str(input_directory)
        result["stage"] = stage
        return result, directory, input_directory, binding, stage

    def advance(self, arguments):
        from chem_compute_core.file_output import write_new_bytes
        from chem_compute_vasp.calculation_analysis import incar_values, render_incar_stage
        from vasp_science_source import original_input_digest, revalidate_science_source

        values, record = hydrate_task(arguments)
        if not record:
            raise ValueError("task_record_missing")
        values["scientific_spec"] = vasp_review_spec(record, arguments)
        assessment, source, input_directory, binding, previous_stage = self.assess_source(
            values, record, required_inputs=("INCAR", "POSCAR", "KPOINTS")
        )
        next_stage = {"relax": "static", "static": "frequency"}.get(previous_stage)
        if next_stage is None:
            raise ValueError("no_next_calculation_stage")
        original_workdir = record.get("context", {}).get("workdir")
        if binding is None and (
            not original_workdir
            or Path(input_directory).resolve() != Path(original_workdir).resolve()
        ):
            raise ValueError("scientific_source_binding_required_for_advance")
        if assessment["status"] != "accepted":
            return {
                "status": "blocked",
                "blockers": assessment["blockers"],
                "assessment": assessment,
                "submission_performed": False,
            }
        # A local observation has no retained collection pins. A previous
        # accepted assessment of this stage and directory still identifies
        # the OUTCAR the user reviewed, even if the geometry is unchanged.
        saved = (record.get("operation_results") or {}).get("assess") or {}
        if (
            binding is None and saved.get("status") == "accepted"
            and saved.get("stage") == previous_stage and saved.get("source_dir") == str(source)
        ):
            digest = (saved.get("summary") or {}).get("source_sha256")
            if (re.fullmatch(r"[0-9a-f]{64}", str(digest))
                    and digest != assessment["summary"]["source_sha256"]):
                return {
                    "status": "blocked", "blockers": ["saved_assessment_source_changed:OUTCAR"],
                    "saved_outcar_sha256": digest, "assessment": assessment,
                    "next_action": "review", "submission_performed": False,
                    "next_step": "OUTCAR 与已保存的验收记录不同。请核对计算来源, 恢复原件或确认新结果后"
                                 "用 chem_compute_project_vasp_assess 显式保存复核结果, 再重新预览。",
                }
        advance_inputs = ("INCAR", "POSCAR", "KPOINTS")
        potential = input_directory / "POTCAR"
        if binding is not None and (potential.exists() or potential.is_symlink()):
            advance_inputs = (*advance_inputs, "POTCAR")
            revalidate_science_source(
                values,
                record,
                source,
                input_directory,
                binding,
                required_inputs=advance_inputs,
            )
        new_id = str(values.get("new_task_id") or "")
        _, _project = task_directory({**values, "task_id": new_id})
        if new_id == values["task_id"] or latest_task({**values, "task_id": new_id}):
            raise ValueError("new_task_identity_required")
        from project_layout import next_stage_paths

        paths = next_stage_paths(values, values, "static" if next_stage == "static" else "phonon")
        destination = Path(paths["workdir"])
        if destination.exists() or destination.is_symlink():
            raise ValueError("stage_destination_exists")
        from chem_compute_vasp.incar_annotations import normalize_incar_tags
        from chem_compute_vasp.periodic_sampling import kspacing_review
        from servers.vasp_input_compiler import observed_kpoints_mesh

        updates = normalize_incar_tags(values.get("stage_incar_overrides", {}))
        grid_path = input_directory / "KPOINTS"
        grid_bytes = grid_path.read_bytes()
        digest = hashlib.sha256(grid_bytes).hexdigest()
        if digest != assessment["input_sha256"][str(grid_path)]:
            raise ValueError("assessed_stage_parameters_changed:KPOINTS")
        try:
            grid = observed_kpoints_mesh(grid_bytes.decode("utf-8"))
        except (ImportError, ValueError, IndexError, TypeError, ArithmeticError):
            grid = {"mesh": None, "centering": None, "shift": None}
        sampling = {"inherited_kpoints": {"sha256": digest, **grid}}
        if "KPOINTS" in updates:
            return {
                "status": "blocked", "blockers": ["kpoints_not_an_incar_override"],
                "next_step": "此入口继承原 KPOINTS。如需更换网格, 请用新目录和已核实的末态结构"
                             "另行预览 chem_compute_project_prepare 的 input_bundle_arguments.kpoints。",
                **sampling, "submission_performed": False,
            }
        incar_bytes = (input_directory / "INCAR").read_bytes()
        if (
            hashlib.sha256(incar_bytes).hexdigest()
            != assessment["input_sha256"][str(input_directory / "INCAR")]
        ):
            raise ValueError("assessed_stage_parameters_changed")
        incar = incar_values(render_incar_stage(incar_bytes.decode("utf-8"), updates))
        required = (
            {"IBRION": "-1", "NSW": "0", "ISTART": "0", "ICHARG": "2"}
            if next_stage == "static"
            else {"IBRION": "5", "NFREE": "2", "ISTART": "0", "ICHARG": "2"}
        )
        if any(incar.get(key) != value for key, value in required.items()) or (
            next_stage == "frequency"
            and (not math.isfinite(float(incar.get("POTIM", "0")))
                 or float(incar.get("POTIM", "0")) <= 0 or int(incar.get("NSW", "0")) < 1)
        ):
            raise ValueError("explicit_stage_incar_parameters_required")
        annotated_incar = render_annotated_incar(
            incar,
            task_family=next_stage,
            parameter_reasons=values.get("parameter_reasons"),
            source="inherited",
            parameter_sources={name.upper(): "explicit" for name in updates},
            vasp_version=values.get("vasp_version"),
        )
        if review := kspacing_review(incar, grid):
            sampling["sampling_review"] = review
        missing = list(missing_task_parameter_reasons(incar, values.get("parameter_reasons")))
        if missing and values.get("execute") is True:
            return {
                "status": "blocked",
                "blockers": ["missing_incar_parameter_reasons"],
                **sampling,
                "assessment": assessment,
                "incar_preview": annotated_incar,
                "missing_incar_parameter_reasons": missing,
                "submission_performed": False,
            }
        geometry = source / "CONTCAR" if previous_stage == "relax" else input_directory / "POSCAR"
        data = {
            "POSCAR": geometry.read_bytes(),
            "INCAR": annotated_incar.encode("utf-8"),
            "KPOINTS": grid_bytes,
        }
        if hashlib.sha256(data["POSCAR"]).hexdigest() != assessment["input_sha256"][str(geometry)]:
            raise ValueError("assessed_stage_geometry_changed")
        if previous_stage == "relax":
            data["POSCAR"] = strip_poscar_velocity_block(data["POSCAR"])
        if binding is not None and hashlib.sha256(
            data["KPOINTS"]
        ).hexdigest() != original_input_digest(record, "KPOINTS"):
            raise ValueError("upstream_input_identity_changed:KPOINTS")
        for name in ("KPOINTS", "POTCAR"):
            identity = record.get("input_identity", {}).get(name, {})
            path = input_directory / name
            if (
                path.is_file()
                and identity.get("sha256")
                and hashlib.sha256(path.read_bytes()).hexdigest() != identity["sha256"]
            ):
                raise ValueError("upstream_input_identity_changed:" + name)
        sources = {}
        remote_parent_workdir = str(values.get("remote_workdir") or "").rstrip("/")
        reuse_remote_potcar = (
            binding is not None
            and str(values.get("backend") or "remote").lower() != "local"
            and bool(remote_parent_workdir)
        )
        if (input_directory / "POTCAR").is_file() and not reuse_remote_potcar:
            data["POTCAR"] = (input_directory / "POTCAR").read_bytes()
        elif remote_parent_workdir:
            sources["POTCAR"] = remote_parent_workdir + "/POTCAR"
        else:
            raise ValueError("continuation_potcar_source_unavailable")
        remote = str(paths.get("remote_workdir") or "")
        scoped_paths(values, remote)
        next_values = {
            key: values[key]
            for key in (
                "project_root",
                "engine",
                "backend",
                "target",
                "remote_root",
                "resources",
                "module",
                "executable",
                "launcher",
                "mpi_type",
                "mpi_library", "stack_limit",
                "project_lease_path",
                "lease_id",
                "authorized_nodes",
                "background_monitor",
                "codex_thread_id",
                "monitor_max_seconds",
                "monitor_poll_seconds",
                "monitor_options",
            )
            if key in values
        }
        # Alignment compares a relaxation endpoint with the original candidate.
        # Its result belongs to the parent and cannot be evaluated on a static run.
        next_values["scientific_spec"] = {
            key: value for key, value in values["scientific_spec"].items() if key != "endpoint_alignment"
        }
        next_values.update(
            task_id=new_id,
            display_name=paths["display_name"],
            remote_name=paths.get("remote_name"),
            task_family="static" if next_stage == "static" else "phonon",
            workdir=str(destination),
            local_bundle_dir=str(destination),
            remote_workdir=remote,
            remote_input_sources=sources,
            execute=values.get("execute") is True,
        )
        if binding is not None:
            potential_digest = original_input_digest(record, "POTCAR")
            if "POTCAR" in data:
                if hashlib.sha256(data["POTCAR"]).hexdigest() != potential_digest:
                    raise ValueError("upstream_input_identity_changed:POTCAR")
            else:
                next_values["expected_remote_hashes"] = {"POTCAR": potential_digest}
        if arguments.get("scheduler_dependency") is not None:
            next_values["scheduler_dependency"] = arguments["scheduler_dependency"]
        revalidate_science_source(
            values,
            record,
            source,
            input_directory,
            binding,
            required_inputs=advance_inputs,
            assessment_hashes=assessment["input_sha256"],
            outcar_sha256=assessment["summary"]["source_sha256"],
        )
        warning = _frequency_axis_warning(data["POSCAR"]) if next_stage == "frequency" else None
        if warning and values.get("submit_next") is True:
            return {
                "status": "blocked", "assessment": assessment, "next_task": next_values,
                "warnings": [warning], "blockers": [warning], "submission_performed": False,
                "next_action": "review_displacement_axes", "incar_preview": annotated_incar,
            }
        pinned = "expected_static_preview" in arguments
        preview = {}
        if next_stage == "static" and (pinned or values.get("execute") is not True):
            # Compare the very same bytes that will be written below. A velocity
            # change can affect the source digest without changing the POSCAR.
            preview["static_preview"] = {
                "parent_task_id": record["task_id"],
                "parent_calculation_id": record.get("calculation_id"),
                "parent_record_ref": task_record_ref(record) if record.get("event_id") else None,
                "source_binding": "retained_collection" if binding is not None else "local_workdir",
                "source_contcar_sha256": assessment["input_sha256"][str(geometry)],
                "planned_poscar_sha256": hashlib.sha256(data["POSCAR"]).hexdigest(),
            }
        if pinned:
            expected = arguments["expected_static_preview"]
            actual = preview.get("static_preview")
            if (not actual or not isinstance(expected, dict) or expected.keys() != actual.keys()
                    or not all(isinstance(v, str) and v for v in expected.values())):
                raise ValueError("invalid_expected_static_preview")
            if expected != actual:
                return {
                    "status": "blocked", "blockers": ["static_preview_changed"],
                    "changed_fields": sorted(k for k in actual if expected[k] != actual[k]),
                    "submission_performed": False, "next_action": "review",
                }
        if values.get("execute") is not True:
            return {
                "status": "planned",
                "assessment": assessment,
                "next_task": next_values,
                **preview,
                **sampling,
                **({"warnings": [warning]} if warning else {}),
                "incar_preview": annotated_incar,
                "missing_incar_parameter_reasons": missing,
                "submission_performed": False,
            }
        # Serialize the last parent check with project event writers. Child
        # creation still requires a fresh directory and a distinct task ID.
        lock = project_file_lock(task_directory(values)[0] / "events") if pinned else nullcontext()
        with lock:
            if pinned:
                if (latest_task(values) or {}).get("event_id") != record["event_id"]:
                    raise ValueError("task_context_changed_during_operation")
                if latest_task(next_values):
                    raise ValueError("new_task_identity_required")
            destination.mkdir(parents=True, exist_ok=False)
            for name, content in data.items():
                write_new_bytes(destination / name, content)
            save_task_event(
                next_values, action="prepare", result={"status": "stage_inputs_prepared", "job_ids": [],
                    "lineage": {"parent_task_id": values["task_id"], "parent_calculation_id": record.get("calculation_id"),
                                "reason": "stage_transition:" + next_stage}},
                expected_record={} if pinned else None,
            )
        result = {
            "status": "stage_inputs_prepared",
            **sampling,
            "assessment": assessment,
            "next_task": next_values,
            **({"warnings": [warning]} if warning else {}),
            "submission_performed": False,
        }
        if values.get("submit_next") is True:
            if not self.facade:
                raise ValueError("project_facade_not_available")
            preparation = self.facade["prepare"](next_values)
            result["preparation"] = preparation
            if not batch_preparation_ready(preparation, execute=True):
                result["status"] = "blocked"
                result["blockers"] = preparation.get("blockers") or ["stage_preparation_unverified"]
                result["next_action"] = "reconcile" if preparation.get("submission_uncertain") else "prepare"
                return result
            from mcp_project_context import _project_submission_job_id

            try:
                submission = _batch_submission(self.facade["submit"], next_values)
            except (OSError, subprocess.TimeoutExpired) as exc:
                # A timeout can occur after Slurm has accepted the job.
                submission = {"status": "uncertain", "blockers": ["stage_submission_transport_error"],
                              "exception_type": type(exc).__name__}
            status = str(submission.get("status") or "unknown").strip().lower()
            job_id = _project_submission_job_id(submission)
            result.update(status=status, submission=submission)
            confirmed = (
                status == "submitted" and submission.get("submit_executed") is True
                and job_id is not None and not submission.get("blockers")
                and ("job_ids" not in submission or submission["job_ids"] == [job_id])
                and str(submission.get("scheduler_job_id", job_id)) == job_id
            )
            if _requires_reconciliation(submission, status) or (
                (status == "submitted" or submission.get("submit_executed")) and not confirmed
            ):
                result.update(status="uncertain", submission_uncertain=True, retry_permitted=False,
                              next_action="reconcile", blockers=submission.get("blockers")
                              or ["scheduler_receipt_unconfirmed"])
            else:
                result["submission_performed"] = confirmed
                for key in ("blockers", "next_action", "retry_permitted"):
                    if key in submission:
                        result[key] = submission[key]
        return result

    def batch(self, arguments):
        mode = arguments.get("submission_mode", "independent")
        if mode not in {"array", "independent", "adopt"}:
            raise ValueError("batch_mode_invalid")
        tasks = arguments.get("tasks") or []
        if not isinstance(tasks, list) or not all(isinstance(row, dict) for row in tasks):
            raise ValueError("batch_tasks_invalid")
        prepare_only = arguments.get("prepare_only") is True
        shared_inputs = arguments.get("shared_input_bundle_arguments")
        if any("prepare_only" in row or "shared_input_bundle_arguments" in row for row in tasks):
            raise ValueError("batch_options_must_be_top_level")
        if mode != "independent" and any("neb_restart" in row for row in tasks):
            raise ValueError("neb_restart_requires_independent_mode")
        if (prepare_only or shared_inputs is not None) and mode != "independent":
            raise ValueError("batch_options_require_independent_mode")
        if shared_inputs is not None:
            tasks = [_with_shared_inputs(arguments, task, shared_inputs) for task in tasks]
        if mode != "adopt" and any(key in row for row in [arguments, *tasks] for key in ("job_id", "job_ids")):
            raise ValueError("existing_jobs_require_adopt_mode")
        if mode != "adopt" and any("expected_job_identity" in row or "inherit_lease_for" in row for row in tasks):
            raise ValueError("existing_jobs_require_adopt_mode")
        if mode == "array":
            if any(row.get("engine") not in {None, "vasp"} for row in [arguments, *tasks]):
                raise ValueError("native_batch_array_requires_vasp")
            from project_array import submit_project_array

            return submit_project_array(arguments, self.executor, self.facade)
        if (not self.facade and mode != "adopt") or not 1 <= len(tasks) <= 10000:
            raise ValueError("bounded_task_batch_required")
        offset, limit = arguments.get("offset", 0), arguments.get("limit", 100)
        if type(offset) is not int or type(limit) is not int or not 0 <= offset < len(tasks) or not 1 <= limit <= 100:
            raise ValueError("batch_page_invalid")
        failure_policy = arguments.get("failure_policy", "isolate")
        if failure_policy not in {"stop", "isolate"}:
            raise ValueError("batch_failure_policy_invalid")
        ids, paths, jobs = set(), set(), set()
        from chem_compute_core.runtime_support import normalize_remote_target

        for task in tasks:
            if any(
                not isinstance(task.get(key), str) or not task[key].strip()
                for key in ("task_id", "remote_workdir")
            ):
                raise ValueError("batch_independent_task_directories_required")
            target = task.get("target", arguments.get("target"))
            if target:
                target = normalize_remote_target(target)
            workdir = task.get("remote_workdir")
            path_key = (target, str(PurePosixPath(workdir)))
            if mode == "adopt":
                engine = task.get("engine", arguments.get("engine") or "vasp")
                job = (target, str(task.get("job_id") or ""))
                if not target or not job[1] or job in jobs or (engine == "vasp" and not task.get("input_hashes")):
                    raise ValueError("unique_job_and_input_hashes_required")
                jobs.add(job)
            if task["task_id"] in ids or path_key in paths:
                raise ValueError("batch_independent_task_directories_required")
            ids.add(task["task_id"])
            paths.add(path_key)
        outcomes = []
        page = tasks[offset:offset + limit]
        existing_tasks = {}
        if mode == "adopt" and all(
            not task.keys() & {"project_root", "evidence_root", "ticket_root"} for task in page
        ):
            try:
                task_ids = [task["task_id"] for task in page]
                existing_tasks = dict(zip(
                    task_ids, selected_latest_tasks({**arguments, "task_ids": task_ids}), strict=True,
                ))
            except (ValueError, OSError):
                # A malformed record must not hide the other tasks in this page.
                pass
        environment_failures = {}
        reconcile, incomplete, reused, retry_adoption = [], [], [], []
        failures = {"blocked", "block", "failed", "error", "uncertain", "unknown", "",
                    "denied", "invalid", "cancelled", "canceled", "timeout", "partial", "missing",
                    "out_of_memory", "node_fail", "preempted", "rejected", "interrupted",
                    "incomplete", "partial_failed", "invalid_argument", "submission_failed"}
        for task in page:
            values = {
                **arguments,
                **task,
                "execute": arguments.get("execute") is True,
                "engine": task.get("engine", arguments.get("engine") or "vasp"),
            }
            values.pop("tasks", None)
            for key in ("offset", "limit", "submission_mode", "failure_policy", "prepare_only",
                        "shared_input_bundle_arguments"):
                values.pop(key, None)
            outcome = {"task_id": task["task_id"]}
            outcomes.append(outcome)
            record = None
            submitting = False
            try:
                if values["engine"] not in PROJECT_BATCH_ENGINES:
                    raise ValueError("unsupported_engine")
                if mode == "adopt":
                    receipt = self.adopt(values, existing=existing_tasks.get(task["task_id"], _UNREAD))
                    outcome.update(status=receipt["status"], adoption=receipt)
                    if receipt.get("task_identity_mismatches"):
                        outcome["blockers"] = receipt["blockers"]
                    if next_action := receipt.get("next_action"):
                        outcome["next_action"] = next_action
                        if next_action == "reconcile":
                            reconcile.append(task["task_id"])
                        elif next_action == "adopt":
                            retry_adoption.append(task["task_id"])
                    if receipt.get("reused"):
                        reused.append(task["task_id"])
                    if receipt["status"].lower() in failures:
                        incomplete.append(task["task_id"])
                    if receipt["status"] == "blocked" and failure_policy == "stop":
                        break
                    continue
                if str(values.get("input_revision_reason") or "").strip():
                    hydrated, record = hydrate_task(values, revise_unsubmitted=True)
                else:
                    hydrated, record = hydrate_task(values)
                profile = _launch_profile(hydrated)
                if record and record.get("submission_uncertain"):
                    outcome.update(
                        status="blocked", blockers=["submission_uncertain_reconcile_required"], next_action="reconcile",
                    )
                elif record and record.get("job_ids") and prepare_only:
                    outcome.update(status="blocked", blockers=["task_already_submitted"], submission_attempted=False)
                elif record and record.get("job_ids"):
                    # Keep the facade's identity/configuration checks on retry;
                    # it owns confirmed submission reuse and never needs a new prepare.
                    submitting = True
                    outcome["submission"] = _batch_submission(self.facade["submit"], values)
                    outcome["status"] = outcome["submission"].get("status", "unknown")
                elif profile in environment_failures:
                    outcome.update(status="blocked", blockers=["prior_launcher_failure_in_batch"],
                                   submission_attempted=False, next_action="verify_environment_before_followups",
                                   environment_failure_task_id=environment_failures[profile])
                else:
                    restart = None
                    if "neb_restart" in values:
                        from servers.vasp_neb_band import prepare_restart

                        values, restart = prepare_restart(values)
                    preparation = self.facade["prepare"](values)
                    if restart:
                        preparation["neb_restart"] = restart
                    ready = batch_preparation_ready(preparation, execute=values["execute"])
                    outcome["preparation"] = (
                        _batch_preparation_receipt(preparation)
                        if ready and values["engine"] == "vasp" and (restart or shared_inputs is not None or prepare_only)
                        else preparation
                    )
                    if not ready:
                        outcome.update(status="blocked", submission_attempted=False)
                    elif prepare_only:
                        outcome.update(status="prepared" if values["execute"] else "planned", submission_attempted=False)
                    else:
                        submitting = True
                        outcome["submission"] = _batch_submission(self.facade["submit"], values)
                        outcome["status"] = outcome["submission"].get("status", "unknown")
            except (ImportError, KeyError, OSError, subprocess.TimeoutExpired, TypeError, ValueError) as exc:
                message = "batch_adapter_timeout" if isinstance(exc, subprocess.TimeoutExpired) else str(exc)
                outcome.update(status="blocked", blockers=[message or "batch_item_failed"])
                if submitting and values["execute"] and isinstance(exc, (OSError, subprocess.TimeoutExpired, KeyError)):
                    # The transport may have failed after scheduler acceptance.
                    outcome.update(status="uncertain", submission_uncertain=True, retry_permitted=False)
            reply = outcome.get("submission") or outcome
            status = str(outcome.get("status") or "unknown").strip().lower()
            if reply.get("next_action") == "retry_when_project_capacity_available":
                outcome["next_action"] = reply["next_action"]
            diagnosis = reply.get("failure_diagnosis") or (record or {}).get("failure_diagnosis") or {}
            if (diagnosis.get("failure_domain") == "cluster_environment" and diagnosis.get("job_id")
                    and diagnosis.get("job_id") in ((record or {}).get("job_ids") or [reply.get("job_id")])
                    and any(item.get("code") in {
                        "vasp_module_missing", "vasp_launcher_missing", "vasp_executable_missing",
                        "vasp_mpi_rank_mismatch",
                        "vasp_mpi_library_missing", "vasp_dynamic_library_missing", "vasp_shared_library_missing",
                    } for item in diagnosis.get("observations", []))):
                environment_failures[_launch_profile((record or {}).get("context") or values)] = task["task_id"]
                outcome["next_action"] = "verify_environment_before_followups"
            if reply.get("submission_reused"):
                reused.append(task["task_id"])
            if _requires_reconciliation(reply, status):
                outcome["next_action"] = "reconcile"
                reconcile.append(task["task_id"])
            if (outcome.get("next_action") or status in failures or reply.get("blockers")
                    or (values["execute"] and status == "planned")):
                incomplete.append(task["task_id"])
                if failure_policy == "stop":
                    break
        ok = len(outcomes) == len(page) and not incomplete
        end = offset + len(outcomes)
        stopped = not ok and failure_policy == "stop"
        return {
            "status": "blocked" if stopped else "partial" if not ok or end < len(tasks) else "completed",
            "progress": {"offset": offset, "processed": len(outcomes), "total": len(tasks),
                         "scope": "current_page", "reconcile_task_ids": reconcile,
                         **({"retry_adoption_task_ids": retry_adoption} if retry_adoption else {}),
                         "incomplete_task_ids": incomplete, "reused_task_ids": reused,
                         "next_offset": end - 1 if stopped else end if end < len(tasks) else None},
            "tasks": outcomes,
            "failure_policy": failure_policy,
            "retry_permitted": False,
            "batch_is_native_slurm_array": False,
        }

    def free_energy(self, arguments):
        from chem_compute_campaign.free_energy_archive import StaticArchive
        from chem_compute_campaign.free_energy_checks import check_elements, check_trajectory
        from chem_compute_campaign.free_energy_profile import reference_impacts, state_issue
        from chem_compute_campaign.periodic_handoff import check_static_sources
        from chem_compute_vasp.calculation_analysis import free_energy_components

        if any("qe_electronic" in state for state in arguments["states"]):
            from chem_compute_campaign.free_energy_checks import (
                check_energy_context,
                check_static_series,
            )
            from chem_compute_md.aimd_qe_adsorption import QeElectronic, electronic_row
            from mcp_tool_registry import build_tools, dispatch_tools

            if set(arguments) != {"project_root", "states"} or any(
                set(state) != {"qe_electronic"} for state in arguments["states"]
            ):
                raise ValueError("choose_qe_electronic_or_signed_free_energy")
            reader = dispatch_tools("md-engine", build_tools)["md_engine_aimd_run"].handler

            def read_status(pin):
                return reader(dict(project_root=arguments["project_root"], operation="status",
                                   run_id=pin.run_id, attempt=pin.attempt))

            rows, checks, groups = [], {}, {}
            for state in arguments["states"]:
                row = electronic_row(QeElectronic.model_validate(state["qe_electronic"]), read_status)
                name = row["state_id"]
                if name in checks:
                    raise ValueError("duplicate_qe_state")
                check_static_sources(row)
                check_elements(name, row["net_formula"], row["reference_formulas"], row["reference_stoichiometry"])
                checks[name] = dict(identity="input_atom_mapping", element_balance="balanced")
                groups.setdefault(row["reference_pair_sha256"], []).append(row)
                rows.append(row)
            for linked in groups.values():
                check_energy_context(linked, require_gibbs=False)
                check_static_series(linked)
            return dict(
                status="ok", unit="eV", energy_kind="electronic", rows=rows,
                state_checks=checks, publication_ready=False, same_reference_pair=len(groups) == 1,
                comparison_groups={key: [r["state_id"] for r in linked] for key, linked in groups.items()},
                comparison_scope="Only within the same sealed support and adsorbate reference pair.",
            )

        def read_archive(location, method, stage):
            request = dict(project_root=arguments["project_root"], stage=stage)
            if (isinstance(location, dict) and set(location) == {"task_id"}
                    and isinstance(location["task_id"], str) and location["task_id"].strip()):
                values, record = hydrate_task(dict(request, task_id=location["task_id"]))
                if not record or not record.get("retained_vasp_collection"):
                    raise ValueError(f"retained_{stage}_task_required")
                values["scientific_spec"] = vasp_review_spec(record, {})
                origin = dict(task_id=location["task_id"], calculation_id=record["calculation_id"])
            elif (isinstance(location, dict) and set(location) <= {"source_dir", "scientific_spec"}
                  and isinstance(location.get("source_dir"), str) and location["source_dir"].strip()):
                spec = location.get("scientific_spec", {})
                if not isinstance(spec, dict):
                    raise ValueError("invalid_scientific_spec")
                if stage == "frequency":
                    method = dict(method, temperature_k=arguments["temperature_k"],
                                  small_imaginary_policy="reject", small_imaginary_threshold_cm1=0)
                values = dict(request, backend="local", source_dir=location["source_dir"], scientific_spec=method | spec)
                record = None
                origin = dict(local_archive=True)
            else:
                raise ValueError(f"choose_{stage}_task_id_or_project_source_dir")
            result, _, _, binding, _ = self.assess_source(values, record)
            if record is not None and not binding:
                raise ValueError(f"retained_{stage}_task_required")
            return dict(result, origin=origin, assessed_spec=values["scientific_spec"])

        if "vasp_sources" in arguments and not arguments.get("project_root"):
            raise ValueError("vasp_sources_require_project_root")
        archive = StaticArchive(arguments, read_archive) if "vasp_sources" in arguments else None
        pathways = bool(arguments.get("che_profile", {}).get("pathways"))
        bound_states = []
        unavailable = {}
        checks = {}
        rows = []
        result = None
        seen = set()
        for state in arguments["states"]:
            name = state.get("state_id")
            if not isinstance(name, str) or not name.strip() or name in seen:
                raise ValueError("free_energy_comparability_or_unit_mismatch")
            seen.add(name)
            if "vasp_static" in state or "vasp_adsorbate_harmonics" in state:
                if archive is None:
                    raise ValueError("vasp_sources_required")
                try:
                    state = archive.bind(state, arguments["reference_stoichiometry"].get(name))
                except (ArithmeticError, ValueError, OSError, KeyError) as exc:
                    if not pathways:
                        raise ValueError(f"{name}:{exc}") from exc
                    unavailable[name] = str(exc)
                    continue
            bound_states.append(state)
            issue = state_issue(
                state, pathway_reference=arguments["che_profile"]["reference_ref"] if pathways else None
            )
            if issue:
                if not pathways:
                    raise ValueError(f"{issue}:{name}")
                unavailable[name] = issue
                continue
            health = state.get("trajectory")
            formula = state.get("net_formula")
            try:
                components = free_energy_components(
                    [state], arguments["reference_stoichiometry"],
                    method_profile=arguments["method_profile"],
                    temperature_k=arguments["temperature_k"],
                )
                row = components["rows"][0]
                if "static_sources" in row:
                    check_static_sources(row)
                if health is not None:
                    check_trajectory(health, name)
                if formula is not None:
                    check_elements(name, formula, state.get("reference_formulas", {}),
                                   arguments["reference_stoichiometry"][name])
            except (ArithmeticError, ValueError) as exc:
                if not pathways:
                    raise ValueError(str(exc)) from exc
                unavailable[name] = str(exc)
                continue
            result = components
            rows.append(row)
            checks[name] = {"identity": "graph_preserved" if health else "not_evaluated",
                            "element_balance": "balanced" if formula else "not_evaluated"}
        impacts = reference_impacts(bound_states, arguments["che_profile"]) if pathways else []
        for impact in impacts:
            for name in impact["states"]:
                unavailable.setdefault(name, impact["issue"])
                checks.pop(name, None)
        review = archive.review_result(arguments["states"], unavailable) if archive else {}
        if not checks or result is None:
            return {"status": "blocked", "unavailable_states": unavailable, **review,
                    **({"reference_impacts": impacts} if impacts else {}),
                    "blockers": ["no_usable_free_energy_states"]}
        if impacts:
            result["reference_impacts"] = impacts
            rows = [row for row in rows if row["state_id"] in checks]
        result.update(review)
        result["rows"] = rows
        result["state_checks"] = checks
        if unavailable:
            result.update(status="partial", unavailable_states=unavailable)
        if "site_comparison" in arguments:
            from chem_compute_campaign.free_energy_profile import site_comparison

            if "che_profile" in arguments:
                raise ValueError("choose_site_comparison_or_che_profile")
            result["site_comparison"] = site_comparison(result, arguments["site_comparison"])
        if "che_profile" in arguments:
            from chem_compute_campaign.free_energy_profile import che_profile

            result["che_profile"] = che_profile(result, arguments["che_profile"])
        return result

    def workflow(self, arguments):
        from project_worker import workflow_control

        return workflow_control(arguments)


def project_vasp_tools(executor, *, facade=None):
    actions = _ProjectVaspActions(executor, facade=facade)
    return _project_vasp_action_tools(actions)


def _project_vasp_action_tools(actions):
    from chem_compute_campaign.free_energy_archive import SurfaceReview
    from chem_compute_campaign.free_energy_profile import CHEProfile, SiteComparison
    from chem_compute_md.aimd_qe_adsorption import QeElectronic
    from mcp_schemas import neb_restart_schema
    from project_monitor_catalog import submission_monitor_options_schema

    profile_schema = CHEProfile.model_json_schema()
    profile_definitions = profile_schema.pop("$defs")
    qe_schema = QeElectronic.model_json_schema()
    profile_definitions.update(qe_schema.pop("$defs"))

    tracked_assess = project_task_call(guarded(actions.assess), action_name="assess")
    common = {
        key: {"type": "string"}
        for key in (
            "project_root",
            "task_id",
            "target",
            "remote_root",
            "remote_workdir",
            "job_id",
            "workdir",
            "local_bundle_dir",
            "project_lease_path",
            "lease_id",
            "task_family",
            "launcher",
            "module",
            "executable",
            "mpi_type",
            "mpi_library", "stack_limit",
        )
    }
    common.update(
        {
            "scheduler_dependency": {
                "type": "string",
                "description": "Omit for independent jobs. Only supply an explicitly requested Slurm dependency. Parent IDs and node limits never add one.",
            },
            "execute": {"type": "boolean"},
            "remote_input_sources": {"type": "object"},
            "scientific_spec": {"type": "object", "description":
                "Assessment and advance patch this attempt's last criteria. For surface contact, provide "
                "adsorbate_indices_1based and surface_contact.max_distance_angstrom, optionally "
                "surface_contact.equivalent_sites_1based. For slabs declare scientific_spec.periodic_boundary_flags "
                "as three booleans with two periodic axes for contacts, bonds, hydrogen owners and alignment. "
                "Otherwise contacts use a,b. Review endpoint_identity before reusing species labels. "
                "Relaxation-only endpoint_alignment: "
                "candidate_poscar, candidate_indices_in_dft_order_1based, "
                "stable_substrate_1based, adsorbate_indices_1based, surface_normal and max_stable_residual_ang."},
            "resources": {"type": "object"},
            "background_monitor": {"type": "boolean"},
            "codex_thread_id": {"type": "string"},
            "monitor_max_seconds": {"type": "integer", "minimum": 60, "maximum": 604800},
            "monitor_poll_seconds": {"type": "integer", "minimum": 15, "maximum": 3600},
            "monitor_options": submission_monitor_options_schema(),
        }
    )
    return [
        ToolSpec(
            "chem_compute_project_workflow",
            "Run bounded detached VASP stage chains or exact queue-backed research plan batches (up to 2000 plans, up to six active adapters). Inspect heartbeat, stage progress and owned compute processes; pause future submissions or drain local operations, stop verified local worker child processes, resume, or stop progression. Cluster cancellation uses project_cancel; local stops recheck UID, worker command/directory, child command, ancestry and process start identity.",
            object_schema(
                {
                    **common,
                    "workflow_id": {"type": "string"},
                    "action": {"type": "string", "enum": ["create", "start", "status", "acknowledge", "pause_submissions", "pause_local", "stop_local", "resume", "stop"]},
                    "event_ids": {"type": "array", "minItems": 1, "maxItems": 1, "items": {"type": "string", "minLength": 1},
                                  "description": "For acknowledge, the single completion.event_id handled on the original workflow thread. No stage is started."},
                    "start_on_create": {"type": "boolean", "description": "Start the saved workflow in the same call as create with execute=true. Identical retries reuse the checkpoint and deadline."},
                    "branches": {"type": "array", "items": {"type": "object"}},
                    "plan_ids": {"type": "array", "minItems": 1, "maxItems": 2000, "items": {"type": "string"}, "description": "Exact existing queue-backed research plans, initialized with execute=true and dispatch_limit=0. Reuses saved stages and submission receipts. On start/resume a strict subset returns selected_plans with individual research_continue calls; it never starts or unpauses the group."},
                    "recipe_batch": {"type": "object", "description": "Explicit recipe_id, shared_inputs and items (each overrides shared recipe inputs). The worker initializes and persists one queued research plan per item before executing stages.", "properties": {
                        "recipe_id": {"type": "string"}, "shared_inputs": {"type": "object"},
                        "research_question": {"type": "string"},
                        "items": {"type": "array", "minItems": 1, "maxItems": 2000, "items": {"type": "object"}},
                    }, "required": ["recipe_id", "items"], "additionalProperties": False},
                    "max_concurrent_plans": {"type": "integer", "minimum": 1, "maximum": 6, "default": 6},
                    "max_seconds": {"type": "integer", "minimum": 1, "maximum": 604800},
                    "poll_seconds": {"type": "integer", "minimum": 1, "maximum": 3600},
                },
                required=["workflow_id"],
            ),
            guarded(actions.workflow),
        ),
        ToolSpec(
            "chem_compute_project_route",
            "Shortest project calculation route and reusable project context.",
            object_schema({"delivery_target": {"type": "string", "enum": ["submission", "results"]}}),
            guarded(actions.route),
        ),
        ToolSpec(
            "chem_compute_project_adopt",
            "Adopt an existing own Slurm job after exact path/owner verification; no execution permission granted.",
            object_schema(
                {
                    **common,
                    "expected_job_identity": _EXPECTED_ALLOCATION,
                    "inherit_lease_for": _ADOPT_OPERATION,
                    "scheduler_workdir": {"type": "string", "minLength": 1},
                    "engine": {"type": "string", "enum": ["vasp", "gaussian", "orca", "md", "ml"]},
                    "input_hashes": {"type": "object", "description": "Optional complete four-file VASP identity. Each remote input is read back after owner/workdir verification; mismatches name the field and both hashes.", "properties": {name: {"type": "string", "pattern": "^[a-f0-9]{64}$"} for name in INPUTS}, "required": list(INPUTS), "additionalProperties": False},
                },
                required=["task_id", "job_id", "target", "remote_root", "remote_workdir"],
            ),
            guarded(_read_only_preview(actions.adopt)),
        ),
        ToolSpec(
            "chem_compute_project_vasp_assess",
            "Check convergence, fixed single-point geometry and sampling, frozen parent, bonds, hydrogen owners "
            "and local frequency corrections using a versioned project method. Read-only saved_assessment_check "
            "compares recorded file hashes in the same local directory, not permission to reuse. "
            "For remote restarts missing "
            "collected inputs, inspect next_call for a collection preview. Use scientific_spec.parent_path "
            "for a separate comparison to a verified initial structure across restart segments.",
            object_schema(
                {
                    **common,
                    "source_dir": {"type": "string"},
                    "stage": {"type": "string", "enum": ["relax", "static", "frequency"]},
                },
                required=["task_id"],
            ),
            guarded(tracked_assess),
        ),
        ToolSpec(
            "chem_compute_project_advance",
            "从优化末态预览静态单点输入。Assess collected outputs and prepare/optionally submit the next static or local-frequency stage. "
            "For a planned static, compare static_preview parent IDs and planned_poscar_sha256 "
            "with existing child records before preparing. Pass static_preview unchanged as expected_static_preview "
            "to pin the reviewed parent and geometry. local_workdir is not a retained transfer. "
            "Incompatible displacement axes warn on preparation and block automatic submission. "
            "If next_action=reconcile, check next_task.task_id before any retry.",
            object_schema(
                {
                    **common,
                    "new_task_id": {"type": "string"},
                    "new_remote_workdir": {"type": "string"},
                    "source_dir": {"type": "string"},
                    "stage": {"type": "string", "enum": ["relax", "static"]},
                    "stage_incar_overrides": {
                        "type": "object",
                        "description": "INCAR only. ENCUT overrides the parent value; inspect incar_preview. "
                                       "This stage copies KPOINTS unchanged. Check inherited_kpoints; KSPACING "
                                       "does not override it. For a new mesh preview a separate input bundle.",
                    },
                    "expected_static_preview": {
                        "type": "object",
                        "description": "Copy the entire static_preview from execute=false. Re-preview on any "
                                       "change. A changed source_contcar_sha256 alone need not mean changed geometry. "
                                       "This checks the parent and structures only, not method settings or permission.",
                    },
                    "parameter_reasons": {
                        "type": "object",
                        "additionalProperties": {"type": "string"},
                        "description": "Explicit reasons for the selected INCAR settings in the next stage.",
                    },
                    "vasp_version": {"type": "string"},
                    "submit_next": {"type": "boolean"},
                },
                required=["task_id", "new_task_id"],
            ),
            guarded(actions.advance),
        ),
        ToolSpec(
            "chem_compute_project_batch",
            "Process tasks in supplied order. Independent tasks support per-row engines and targets and have no implicit dependencies. Native arrays use VASP. In adopt mode use job_id per task and input_hashes for VASP. Inspect reconcile_task_ids and retry_adoption_task_ids in progress. Repeat the same list with progress.next_offset.",
            object_schema(
                {
                    **common,
                    "engine": {"enum": list(PROJECT_BATCH_ENGINES), "description": "Default engine for the batch. Individual rows may choose their own engine in independent and adopt modes."},
                    "submission_mode": {"type": "string", "enum": ["independent", "array", "adopt"]},
                    "offset": {"type": "integer", "minimum": 0},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                    "failure_policy": {"type": "string", "enum": ["isolate", "stop"], "default": "isolate"},
                    "prepare_only": {"type": "boolean", "default": False, "description": "Independent mode only. Prepare every row without invoking submit, even with execute=true."},
                    "shared_input_bundle_arguments": {"type": "object", "description": "Independent VASP rows inherit these input_bundle_arguments. Row overrides win, merging incar_overrides and parameter_reasons by key."},
                    "array_concurrency": {"type": "integer", "minimum": 1},
                    "array_workdir": {"type": "string"},
                    "tasks": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 10000,
                        "items": {"type": "object", "properties": {
                            "task_id": {"type": "string", "minLength": 1},
                            "expected_job_identity": _EXPECTED_ALLOCATION,
                            "inherit_lease_for": _ADOPT_OPERATION,
                            "remote_workdir": {"type": "string", "minLength": 1},
                            "input_revision_reason": {"type": "string", "maxLength": 160},
                            "input_bundle_arguments": {"type": "object"},
                            "neb_restart": neb_restart_schema(),
                            "engine": {"enum": list(PROJECT_BATCH_ENGINES)},
                            "target": {"type": "string"},
                        }},
                    },
                },
                required=["tasks"],
            ),
            guarded(_read_only_preview(actions.batch)),
        ),
        ToolSpec(
            "chem_compute_project_free_energy",
            "CHE 限制电位: 反应路径的分步自由能、上坡步与净计量。"
            "用 che_profile.pathways 和 conditions 比较热力学。 "
            "Use project_root and states with only qe_electronic to subtract pinned QE single points "
            "(covered - support - one molecule in a box or frozen periodic layer); this does not calculate G. "
            "Otherwise sum three signed finite VASP eV components with evidence references. Any per-state reference_stoichiometry must match the supplied reference coefficients. Pass trajectory with complete initial and final undirected bond pairs for identity checks and net_formula plus reference_formulas for elemental balance. Omitted checks remain not_evaluated.",
            {"$defs": profile_definitions, **object_schema(
                {
                    "states": {"type": "array", "items": {"type": "object", "properties": {
                        "qe_electronic": qe_schema,
                        "vasp_static": {"type": "object", "description": "Use task_id or source_dir with scientific_spec."},
                        "expected_static_origins": {
                            "type": "array", "items": {"type": "object"},
                            "description": "只复核原图静态来源时, 从 datasets[].source.analysis_input_identity[state_id]"
                            ".static_origins 复制整组, 逐个 VASP 档案态提供。按角色比对, 仍从指定目录/任务读取。"
                            "不锁定校正、电位或绘图参数; 全部省略时按当前文件重新分析。",
                        },
                        "vasp_adsorbate_harmonics": {"type": "object", "description": "Bound local frequency source instead of delta_frequency_ev."},
                        "adsorbate_indices_1based": {"description": "Ordered VASP indices for local adsorbate modes."},
                    }, "dependentRequired": {"expected_static_origins": ["vasp_static"]}},
                        "description": "For a VASP archive row set vasp_static to {task_id} or {source_dir, scientific_spec}; omit static_sources and delta_static_ev. Supply signed delta_reference_ev with evidence OR omit it when all used references have thermal_correction. Use delta_frequency_ev with evidence OR vasp_adsorbate_harmonics (same location format) and adsorbate_indices_1based for the local vibrational Helmholtz term including ZPE, with the support frozen."},
                    "project_root": {"type": "string", "description": "Project containing the pinned sources."},
                    "vasp_sources": object_schema({
                        "surface_review": {**SurfaceReview.model_json_schema(), "description":
                            "CHE pathways: {} lists assessed static sources. For vasp_input_bundle_compile preview_arguments "
                            "on conflicting rows supply neutral=true, explicit slab grid, INCAR ENCUT/GGA/ISMEAR/SIGMA/"
                            "ISPIN/LSOL (EB_K if active), and separate state/support MAGMOM if spin polarized."},
                        "method_version": {"type": "string", "minLength": 1},
                        "energy_reference": {"type": "string", "minLength": 1},
                        "supports": {"type": "object", "description": "Map system_ref to a VASP static source."},
                        "references": {"type": "object", "description": "Map each stoichiometry reference to a VASP static source on one energy convention. Optional thermal_correction beside task_id or source_dir: {kind:standard_gibbs_minus_electronic, value, unit:eV or kJ/mol, formula, temperature_k, reference_state, standard_state, evidence_ref}. For ideal_gas_sweep include the verified positive standard_pressure_bar in thermal_correction. Use G° minus E per whole reference, not total G or a presigned contribution; the same signed stoichiometry is applied once."},
                    }, required=["method_version", "energy_reference", "supports", "references"]),
                    "reference_stoichiometry": {"type": "object"},
                    "method_profile": {"type": "string"},
                    "temperature_k": {"type": "number", "exclusiveMinimum": 0},
                    "site_comparison": {**SiteComparison.model_json_schema(), "description": (
                        "Compare supported clusters with specified monomers. Supply support_id and net_formula "
                        "in every row, using the same bare support and one per-atom reservoir for each metal."
                    )},
                    "che_profile": {**profile_schema, "description": (
                        "Use cumulative state energies and consumption counts at one reference. "
                        "Return fixed-charge CHE levels and an editable plot, retaining the baseline rows."
                    )},
                },
                required=["states"],
            ), "oneOf": [
                {"required": ["project_root"], "maxProperties": 2,
                 "properties": {"states": {"minItems": 1, "items": {"required": ["qe_electronic"], "maxProperties": 1}}}},
                {"required": ["reference_stoichiometry", "method_profile", "temperature_k"],
                 "properties": {"states": {"items": {"not": {"required": ["qe_electronic"]}}}}},
            ]},
            guarded(actions.free_energy),
        ),
    ]
