"""Existing VASP restart planning, dependency checks and continuation."""

from __future__ import annotations

import re
from pathlib import Path

from chem_compute_core.text_hygiene import write_text_lf
from chem_compute_ops.remote_observation import complete_remote_receipt
from chem_compute_vasp.input_validation import existing_names as existing_names
from chem_compute_vasp.input_validation import normalize_task_family as normalize_task_family
from chem_compute_vasp.live_log import OszicarLocations
from chem_mcp_shared import (
    JsonDict,
    normalize_remote_target,
    optional_string,
    quote_linux,
    run_remote_process,
)

from servers import vasp_remote_audit
from servers.vasp_remote_audit import remote_path_name, safe_snapshot_dir_name


def probe_snapshot_checkpoints(snapshot: JsonDict, target: str, workdir: str) -> JsonDict:
    """Only probe the directory resolved and admitted by this completed snapshot."""
    import json

    from chem_compute_vasp import checkpoint_probe

    receipt = snapshot.get("transport_receipt") or {}
    if receipt.get("execution_location") != "remote_target" or receipt.get("target") != target:
        return {}
    directory = next(
        (
            row.get("resolved_path")
            for row in receipt.get("observations", [])
            if row.get("requested_path") == workdir and row.get("path_domain") == "remote_posix"
        ),
        None,
    )
    if not directory:
        return {}
    probe = Path(checkpoint_probe.__file__).read_text()
    results = {}
    for row in snapshot["files"]:
        name = row["name"]
        if name not in {"WAVECAR", "CHGCAR"} or not row.get("sha256") or not row.get("size"):
            continue
        cmd = (
            "cd -- "
            + quote_linux(directory)
            + ' && test "$(pwd -P)" = '
            + quote_linux(directory)
            + " && test ! -L OUTCAR && python3 -c "
            + quote_linux(probe)
            + " --diagnostics . "
            + name
        )
        observed = run_remote_process(
            target=target,
            remote_command=cmd,
            timeout_seconds=120,
            tool_id="checkpoint_integrity",
            side_effect_level="P3_remote_probe",
        )
        if not isinstance(observed, dict):
            results[name] = {"failure": "checkpoint_probe_failed"}
            continue
        if not complete_remote_receipt(observed):
            results[name] = {"failure": observed.get("failure_class") or "checkpoint_probe_failed"}
            continue
        try:
            data = json.loads(observed["stdout"])[name]
            if data.get("failure"):
                results[name] = {"failure": data["failure"]}
            elif (data["sha256"] != row["sha256"] or type(data["bytes"]) is not int
                  or data["bytes"] != row["size"]):
                results[name] = {"failure": "checkpoint_changed_since_snapshot"}
            else:
                results[name] = data
        except (ValueError, TypeError, KeyError, AttributeError):
            results[name] = {"failure": "invalid_checkpoint_probe_response"}
    return results


def vasp_restart_plan(arguments: JsonDict) -> JsonDict:
    from servers.vasp_campaign_paths import snapshot_remote_single_vasp_workdir
    from servers.vasp_values import is_remote_backend, resolve_vasp_backend

    backend = resolve_vasp_backend(arguments)
    raw_workdir = str(arguments["workdir"])
    if is_remote_backend(backend):
        target = normalize_remote_target(optional_string(arguments.get("target")))
        snapshot = snapshot_remote_single_vasp_workdir(
            source_workdir=raw_workdir,
            target=target,
            fixture_mode=optional_string(arguments.get("remote_fixture_mode")),
            max_file_bytes=int(arguments.get("remote_max_file_bytes") or 2_000_000),
            prefix="chem_compute_vasp_restart_",
            remote_root=optional_string(arguments.get("remote_root")),
        )
        if vasp_remote_audit.incomplete_snapshot(snapshot):
            return vasp_remote_audit.snapshot_gap(snapshot, raw_workdir, target)
        checks = (
            probe_snapshot_checkpoints(snapshot, target, raw_workdir)
            if arguments.get("inspect_electronic_checkpoints")
            else {}
        )
        if vasp_remote_audit.incomplete_snapshot(snapshot, outputs=True):
            # A tail is useful for monitoring but cannot establish safe restart.
            result = vasp_remote_audit.snapshot_gap(snapshot, raw_workdir, target)
            if checks:
                local = Path(snapshot["local_workdir"])
                result["electronic_checkpoints"] = inspect_checkpoints(
                    local,
                    {name: local / name for name in checks},
                    valid_contcar(local),
                    {name: {"checkpoint": data} for name, data in checks.items()},
                )
            return result
        result = vasp_restart_plan(
            {
                **arguments,
                "backend": "local",
                "workdir": str(snapshot["local_workdir"]),
                "remote_file_metadata": {
                    str(item["name"]): {**item, "checkpoint": checks.get(item["name"])}
                    for item in snapshot.get("files", [])
                },
            }
        )
        vasp_remote_audit.bind_remote_workdir(result, snapshot, raw_workdir, target)
        result["remote"] = {
            "status": snapshot.get("status"),
            "target": target,
            "source_workdir": raw_workdir,
            "snapshot_workdir": str(snapshot["local_workdir"]),
            "files": snapshot.get("files", []),
            "execution": snapshot.get("execution", {}),
        }
        return result

    workdir = Path(raw_workdir).resolve()
    target_workdir = optional_string(arguments.get("target_workdir"))
    family = normalize_task_family(str(arguments.get("task_family") or "restart"))
    remote_file_metadata = arguments.get("remote_file_metadata")
    advice = vasp_recovery_advice(workdir, remote_file_metadata=remote_file_metadata)
    files = vasp_restart_observed_files(workdir, remote_file_metadata=remote_file_metadata)
    for name, check in advice["recovery_evidence"]["electronic_checkpoints"].items():
        if check["status"] != "header_checks_passed":
            files.pop(name, None)
    if not advice["restart_eligible"]:
        files.pop("CONTCAR", None)
    copy_files = [
        name
        for name in ["CONTCAR", "WAVECAR", "CHGCAR", "POTCAR", "KPOINTS", "INCAR"]
        if name in files
    ]
    incar_edits = []
    if "CHGCAR" in files:
        incar_edits.append("set ICHARG = 1 when reusing charge density")
    if "WAVECAR" in files:
        incar_edits.append("set ISTART = 1 when reusing wavefunction")
    if advice["failure_class"] == "electronic_nonconvergence":
        incar_edits.append("review final residuals against EDIFF and NELM before changing SCF settings")
    if "zbrent_fatal_error" in advice["markers"]:
        incar_edits.extend(["reduce POTIM", "review IBRION and starting geometry"])
    return {
        "status": "ok" if advice["restart_eligible"] else "blocked",
        "backend": "local",
        "workdir": str(workdir),
        "target_workdir": target_workdir,
        "task_family": family,
        "restart_mode": advice["restart_mode"],
        "recovery_evidence": advice["recovery_evidence"],
        "restart_eligible": advice["restart_eligible"],
        "copy_files": copy_files,
        "missing_restart_artifacts": advice["missing_restart_artifacts"],
        "incar_edits": incar_edits,
        "recommendations": advice["recommendations"],
    }


def vasp_task_dependency_dag_check(arguments: JsonDict) -> JsonDict:
    from servers.vasp_compute_audit import (
        add_audit_finding,
        bind_parent_acceptance,
        collect_task_dependencies,
        compact_dependency,
        dependency_accepted,
        dependency_status,
        highest_audit_risk,
        read_vasp_metadata,
    )
    from servers.vasp_values import is_remote_backend, path_display, path_name

    remote_backend = is_remote_backend(arguments.get("backend"))
    raw_workdir = str(arguments["workdir"])
    workdir = Path(raw_workdir).resolve() if not remote_backend else None
    metadata = {} if remote_backend else read_vasp_metadata(workdir, arguments.get("metadata_path"))
    family = normalize_task_family(
        str(arguments.get("task_family") or metadata.get("task_family") or "generic")
    )
    stage = str(arguments.get("stage") or metadata.get("stage") or family).lower()
    dependencies = collect_task_dependencies(arguments, metadata)
    findings: list[JsonDict] = []
    issue = bind_parent_acceptance(arguments, metadata, dependencies, remote=remote_backend)
    if issue:
        add_audit_finding(
            findings, "dependency_dag", issue, "BLOCK", path_display(raw_workdir, workdir),
            [compact_dependency(row) for row in dependencies],
            "A parent receipt must identify one dependency with consistent acceptance evidence",
            "Resolve the parent identity and status before using its results.",
        )

    for dependency in dependencies:
        if str(
            dependency.get("required_status") or ""
        ).strip().lower() == "accepted" and not dependency_accepted(dependency):
            add_audit_finding(
                findings,
                "dependency_dag",
                "dag.required_parent_not_accepted",
                "BLOCK",
                dependency.get("workdir") or path_display(raw_workdir, workdir),
                compact_dependency(dependency),
                "dependency with required_status=accepted must be proven accepted",
                "Downstream VASP work cannot advance from an unknown or unaccepted parent.",
            )

    if family == "static":
        relax_parents = [
            dependency
            for dependency in dependencies
            if normalize_task_family(
                str(dependency.get("task_family") or dependency.get("stage") or "")
            )
            in {"relax", "slab", "adsorption"}
        ]
        accepted_relax = [
            dependency for dependency in relax_parents if dependency_accepted(dependency)
        ]
        if not accepted_relax:
            # An input-only check of an independent fixed geometry makes no claim
            # about relaxation. Never defer a declared or rejected dependency.
            independent_preflight = stage == "preflight" and not dependencies and not any(
                (key.startswith("parent_") and value is not None) or (key == "dependencies" and bool(value))
                for source in (arguments, metadata)
                for key, value in source.items()
            )
            add_audit_finding(
                findings,
                "dependency_dag",
                "dag.static_relax_parent_missing",
                "REVIEW" if independent_preflight else "BLOCK",
                path_display(raw_workdir, workdir),
                [compact_dependency(dependency) for dependency in dependencies],
                "using a relaxed source requires an accepted relax/slab/adsorption parent",
                "Static energy cannot be treated as downstream-ready without a relaxed source.",
            )
    if family in {"dos_band", "charge_post", "soc_magnetism", "hybrid"}:
        static_parents = [
            dependency
            for dependency in dependencies
            if normalize_task_family(
                str(dependency.get("task_family") or dependency.get("stage") or "")
            )
            in {"static", "dos_band"}
        ]
        if not any(dependency_accepted(dependency) for dependency in static_parents):
            add_audit_finding(
                findings,
                "dependency_dag",
                "dag.postprocess_static_parent_missing",
                "BLOCK",
                path_display(raw_workdir, workdir),
                [compact_dependency(dependency) for dependency in dependencies],
                "postprocess/electronic tasks must reference an accepted static parent",
                "Postprocess artifacts may be detached from the formal electronic source.",
            )
    if family in {"phonon", "aimd", "defect", "elastic_eos", "restart"}:
        source_families = {
            "phonon": {"relax", "slab", "adsorption", "static"},
            "aimd": {"relax", "slab", "adsorption", "static"},
            "defect": {"relax", "slab", "adsorption", "static"},
            "elastic_eos": {"relax", "static"},
            "restart": {"relax", "slab", "adsorption", "static", "restart"},
        }[family]
        source_parents = [
            dependency
            for dependency in dependencies
            if normalize_task_family(
                str(dependency.get("task_family") or dependency.get("stage") or "")
            )
            in source_families
        ]
        same_workdir_restart = family == "restart" and has_same_workdir_restart_evidence(
            raw_workdir,
            workdir,
            remote_backend=remote_backend,
            arguments=arguments,
        )
        if not same_workdir_restart and not any(
            dependency_accepted(dependency) for dependency in source_parents
        ):
            add_audit_finding(
                findings,
                "dependency_dag",
                f"dag.{family}_source_parent_missing",
                "BLOCK",
                path_display(raw_workdir, workdir),
                [compact_dependency(dependency) for dependency in dependencies],
                f"{family} tasks must reference an accepted source parent",
                "Submitted work would not be traceable to a validated upstream structure or run.",
            )
    if family == "neb":
        endpoints = [row for row in dependencies if dependency_accepted(row)]
        if not _distinct_endpoint_pair(endpoints):
            add_audit_finding(
                findings,
                "dependency_dag",
                "dag.neb_endpoints_missing",
                "BLOCK",
                path_display(raw_workdir, workdir),
                [compact_dependency(dependency) for dependency in dependencies],
                "NEB tasks must reference at least two accepted endpoint parents",
                "Reaction path endpoints are not traceable.",
            )

    child = metadata.get("task_id") or metadata.get("logical_task_id") or path_name(raw_workdir)
    edges = [
        {
            "parent": dependency.get("task_id")
            or dependency.get("logical_task_id")
            or dependency.get("workdir"),
            "child": child,
            "parent_family": normalize_task_family(
                str(dependency.get("task_family") or dependency.get("stage") or "unknown")
            ),
            "status": dependency_status(dependency),
        }
        for dependency in dependencies
    ]
    status = highest_audit_risk([finding["risk"] for finding in findings])
    return {
        "status": status,
        "workdir": path_display(raw_workdir, workdir),
        "backend": "remote" if remote_backend else "local",
        "task_family": family,
        "stage": stage,
        "dependencies": [compact_dependency(dependency) for dependency in dependencies],
        "edges": edges,
        "parent_count": len(dependencies),
        "findings": findings,
        "can_promote_to_success": False,
    }


def _distinct_endpoint_pair(endpoints: list[JsonDict]) -> bool:
    """Two aliases for one endpoint cannot establish a reaction path."""
    identities: list[dict[str, str]] = []
    for row in endpoints:
        identifiers = {
            key: str(row[key]).strip().rstrip("/")
            for key in ("task_id", "logical_task_id", "workdir")
            if row.get(key) and str(row[key]).strip().rstrip("/")
        }
        if identifiers:
            for other in identities:
                common = identifiers.keys() & other.keys()
                if common and all(identifiers[key] != other[key] for key in common):
                    return True
            identities.append(identifiers)
    return False


def has_same_workdir_restart_evidence(
    raw_workdir: str,
    workdir: Path | None,
    *,
    remote_backend: bool,
    arguments: JsonDict,
) -> bool:
    from servers.vasp_values import path_name

    if arguments.get("parent_workdir"):
        return False
    if remote_backend:
        metadata = arguments.get("remote_file_metadata")
        if isinstance(metadata, dict):
            return any(
                bool((metadata.get(name) or {}).get("exists"))
                for name in ["CONTCAR", "STOPCAR", "WAVECAR", "CHGCAR", "OUTCAR", "OSZICAR"]
            )
        return path_name(raw_workdir) not in {"", ".", "/"}
    if workdir is None:
        return False
    return any((workdir / name).exists() for name in ["CONTCAR", "OUTCAR", "OSZICAR"])


def explicit_kpoints_mesh(arguments: JsonDict) -> object:
    for key in ["kpoints", "kpoints_mesh", "kpoint_mesh"]:
        value = arguments.get(key)
        if value is not None:
            return value
    return None


def normalize_vasp_resource_hints(arguments: JsonDict) -> JsonDict:
    raw = (
        arguments.get("resources")
        or arguments.get("resource_assumption")
        or arguments.get("resource_hints")
        or {}
    )
    if not isinstance(raw, dict):
        return {}
    resources = dict(raw)
    if "cores_per_node_assumption" not in resources and "cores_per_node" in resources:
        resources["cores_per_node_assumption"] = resources["cores_per_node"]
    return resources


def prepare_vasp_restart(arguments: JsonDict) -> JsonDict:
    from servers.vasp_values import is_remote_backend, resolve_vasp_backend

    backend = resolve_vasp_backend(arguments)
    if is_remote_backend(backend):
        return prepare_vasp_restart_remote(arguments)
    return prepare_vasp_restart_local(arguments)


def prepare_vasp_restart_local(arguments: JsonDict) -> JsonDict:
    from servers.vasp_campaign_classification import classify_vasp_task_dir
    from servers.vasp_submit_authorization import validate_vasp_mutation_authorization

    workdir = Path(str(arguments["workdir"])).resolve()
    mode = str(arguments.get("mode") or "auto").lower()
    dry_run = bool(arguments.get("dry_run", not arguments.get("write")))
    write = bool(arguments.get("write")) and not dry_run
    classification = classify_vasp_task_dir(workdir, {})
    restart_action, blockers = choose_restart_action(workdir, mode, classification)
    authorization = (
        validate_vasp_mutation_authorization(
            arguments,
            action="prepare_vasp_restart",
            expected_artifacts=["POSCAR", "INCAR"],
        )
        if write
        else {"status": "not_required"}
    )
    if write and authorization["status"] != "authorized":
        blockers.append("authorization_ticket_required")
    planned_file_ops: list[JsonDict] = []
    planned_incar_updates = {
        str(key).upper(): str(value)
        for key, value in (arguments.get("incar_overrides") or {}).items()
    }
    if restart_action == "continue_from_contcar":
        planned_file_ops.append(
            {
                "op": "copy",
                "source": str(workdir / "CONTCAR"),
                "destination": str(workdir / "POSCAR"),
            }
        )
    elif restart_action == "clean_failed_start":
        for name in ["OUTCAR", "OSZICAR", "vasp.err", "vasprun.xml"]:
            path = workdir / name
            if path.exists():
                planned_file_ops.append({"op": "remove", "path": str(path)})
    if write and not blockers:
        apply_vasp_restart_ops(planned_file_ops)
        if planned_incar_updates:
            update_incar_settings(workdir / "INCAR", planned_incar_updates)
    return {
        "status": "blocked" if blockers else "applied" if write else "ready",
        "workdir": str(workdir),
        "mode": mode,
        "dry_run": dry_run,
        "write": write,
        "authorization": authorization,
        "side_effect_level": "P2_local_file_write" if write else "P0_readonly",
        "restart_action": restart_action,
        "blockers": blockers,
        "classification": classification,
        "planned_file_ops": planned_file_ops,
        "planned_incar_updates": planned_incar_updates,
        "scheduler_target": optional_string(arguments.get("scheduler_target")),
    }


def prepare_vasp_restart_remote(arguments: JsonDict) -> JsonDict:
    import tempfile

    from servers.vasp_compute_audit import collect_task_dependencies, read_vasp_metadata
    from servers.vasp_submit_authorization import validate_vasp_mutation_authorization

    target = normalize_remote_target(optional_string(arguments.get("target")))
    source_workdir = str(arguments["workdir"])
    temp_dir = tempfile.mkdtemp(prefix="chem_compute_vasp_restart_")
    snapshot = vasp_remote_audit.snapshot_remote_vasp_workdir(
        source_workdir=source_workdir,
        snapshot_root=Path(temp_dir).resolve() / safe_snapshot_dir_name(remote_path_name(source_workdir)),
        target=target,
        fixture_mode=optional_string(arguments.get("remote_fixture_mode")),
        max_file_bytes=int(arguments.get("remote_max_file_bytes") or 2_000_000),
        read_metadata=read_vasp_metadata,
        collect_dependencies=collect_task_dependencies,
        arguments={},
        remote_root=optional_string(arguments.get("remote_root")),
    )
    if vasp_remote_audit.incomplete_snapshot(snapshot, outputs=True):
        return vasp_remote_audit.snapshot_gap(snapshot, source_workdir, target)
    local_arguments = dict(arguments)
    local_arguments["backend"] = "local"
    local_arguments["workdir"] = str(snapshot["local_workdir"])
    local_arguments["write"] = False
    local_arguments["dry_run"] = True
    result = prepare_vasp_restart_local(local_arguments)
    vasp_remote_audit.bind_remote_workdir(result, snapshot, source_workdir, target)
    result["remote"] = {
        "status": snapshot["status"],
        "files": snapshot.get("files", []),
        "execution": snapshot.get("execution", {}),
    }
    for op in result.get("planned_file_ops", []):
        if op.get("source"):
            op["source"] = replace_snapshot_prefix(
                str(op["source"]), str(snapshot["local_workdir"]), source_workdir
            )
        if op.get("destination"):
            op["destination"] = replace_snapshot_prefix(
                str(op["destination"]), str(snapshot["local_workdir"]), source_workdir
            )
        if op.get("path"):
            op["path"] = replace_snapshot_prefix(
                str(op["path"]), str(snapshot["local_workdir"]), source_workdir
            )
    result["write_supported"] = not bool(arguments.get("remote_fixture_mode"))
    if not arguments.get("write") or arguments.get("dry_run"):
        return result
    if not result["write_supported"]:
        result["blockers"].append("remote_fixture_read_only")
    if not result.get("blockers"):
        authorization = validate_vasp_mutation_authorization(
            arguments,
            action="prepare_vasp_restart",
            expected_artifacts=["POSCAR", "INCAR"],
        )
        if authorization["status"] != "authorized":
            result["authorization"] = authorization
            result["blockers"] = sorted(
                set([*(result.get("blockers") or []), "authorization_ticket_required"])
            )
            result["side_effect_level"] = "P4_remote_write"
            result["status"] = "blocked"
            return result
        result["authorization"] = authorization
        result["side_effect_level"] = "P4_remote_write"
        execution = execute_remote_restart_plan(
            source_workdir=source_workdir,
            target=target,
            planned_file_ops=result.get("planned_file_ops", []),
            planned_incar_updates=result.get("planned_incar_updates", {}),
            timeout_seconds=int(arguments.get("timeout_seconds") or 120),
        )
        result.update(write=True, dry_run=False, execution=execution)
        if isinstance(execution, dict) and complete_remote_receipt(execution):
            result["status"] = "applied"
        else:
            result.update(status="failed", retry_permitted=False, next_action="verify_remote_files")
    else:
        result["status"] = "blocked"
    return result


def replace_snapshot_prefix(path: str, snapshot_workdir: str, source_workdir: str) -> str:
    if path.startswith(snapshot_workdir):
        return source_workdir.rstrip("/\\") + path[len(snapshot_workdir) :].replace("\\", "/")
    return path


def execute_remote_restart_plan(
    *,
    source_workdir: str,
    target: str,
    planned_file_ops: list[JsonDict],
    planned_incar_updates: JsonDict,
    timeout_seconds: int,
) -> JsonDict:
    script = build_remote_restart_script(source_workdir, planned_file_ops, planned_incar_updates)
    return run_remote_process(
        target=target,
        remote_command="bash -lc " + quote_linux(script),
        timeout_seconds=timeout_seconds,
        tool_id="vasp-restart-prepare",
        side_effect_level="P4_remote_write",
    )


def build_remote_restart_script(
    source_workdir: str, planned_file_ops: list[JsonDict], planned_incar_updates: JsonDict
) -> str:
    from servers.vasp_values import path_name

    lines = ["set -euo pipefail", f"cd {quote_linux(source_workdir)}"]
    for op in planned_file_ops:
        if op.get("op") == "copy":
            source = path_name(str(op["source"]))
            destination = path_name(str(op["destination"]))
            lines.append(f"test -s {quote_linux(source)}")
            lines.append(f"cp {quote_linux(source)} {quote_linux(destination)}")
        elif op.get("op") == "remove":
            lines.append(f"rm -f {quote_linux(path_name(str(op['path'])))}")
    if planned_incar_updates:
        lines.extend(remote_incar_update_lines(planned_incar_updates))
    return "\n".join(lines)


def remote_incar_update_lines(updates: JsonDict) -> list[str]:
    lines = ["test -f INCAR"]
    for key, value in updates.items():
        key_text = str(key).upper()
        value_text = str(value)
        lines.extend(
            [
                f"if grep -qiE '^[[:space:]]*{re.escape(key_text)}[[:space:]]*=' INCAR; then",
                "  awk "
                + quote_linux(
                    "BEGIN{IGNORECASE=1} "
                    f"$0 ~ /^[[:space:]]*{re.escape(key_text)}[[:space:]]*=/ "
                    f'{{$0="{key_text} = {value_text}"}} {{print}}'
                )
                + " INCAR > INCAR.tmp",
                "  mv INCAR.tmp INCAR",
                "else",
                f"  printf '\\n%s = %s\\n' {quote_linux(key_text)} {quote_linux(value_text)} >> INCAR",
                "fi",
            ]
        )
    return lines


def choose_restart_action(
    workdir: Path, mode: str, classification: JsonDict
) -> tuple[str, list[str]]:
    state = str(classification.get("state"))
    stderr_markers = classification.get("stderr_markers") or []
    if stderr_markers:
        return "blocked_for_stderr", ["vasp_err_has_fatal_markers"]
    if (
        mode in {"continue", "auto"}
        and (workdir / "CONTCAR").exists()
        and (workdir / "CONTCAR").stat().st_size > 0
    ):
        if not valid_contcar(workdir):
            return "blocked_for_manual_review", ["invalid_contcar_or_changed_constraints"]
        if conflict := (classification.get("metrics") or {}).get("force_constraint_conflict"):
            return "blocked_for_manual_review", [conflict]
        # The campaign suffix can omit the lattice or the complete force table.
        # Check the full local run before proposing to overwrite a constrained input.
        from chem_compute_vasp.force_metrics import poscar_mask_text

        from servers.vasp_convergence import vasp_diagnose_convergence

        try:
            terminal = classification.get("outcar_completed") and classification.get("reached_required_accuracy")
            mask = poscar_mask_text((workdir / "POSCAR").read_text(), project_lattice=True)
            if terminal or (not all(map(all, mask)) and (workdir / "OUTCAR").is_file()):
                diagnosis = vasp_diagnose_convergence({"workdir": str(workdir)})
                if diagnosis.get("structure_issues"):
                    return "blocked_for_manual_review", diagnosis["structure_issues"]
                if terminal and not diagnosis.get("outcar_summary"):
                    return "blocked_for_manual_review", ["terminal_geometry_review_unavailable"]
        except (OSError, ValueError):
            return "blocked_for_manual_review", ["terminal_geometry_review_unavailable"]
        return "continue_from_contcar", []
    if (
        mode in {"clean_failed_start", "auto"}
        and state == "not_started"
        and (workdir / "POSCAR").exists()
        and (workdir / "POTCAR").exists()
    ):
        return "clean_failed_start", []
    return "blocked_for_manual_review", ["no_safe_restart_action"]


def apply_vasp_restart_ops(ops: list[JsonDict]) -> None:
    for op in ops:
        if op.get("op") == "copy":
            write_text_lf(
                Path(str(op["destination"])),
                Path(str(op["source"])).read_text(encoding="utf-8", errors="replace"),
            )
        elif op.get("op") == "remove":
            path = Path(str(op["path"]))
            if path.exists():
                path.unlink()


def update_incar_settings(path: Path, updates: dict[str, str]) -> None:
    from servers.vasp_family_checks import parse_incar
    from servers.vasp_input_checks import render_incar

    existing = parse_incar(path)
    existing.update(updates)
    write_text_lf(path, render_incar(existing))


def vasp_restart_observed_files(
    workdir: Path, *, remote_file_metadata: object | None = None
) -> dict[str, Path]:
    """Observe source availability without downloading or qualifying checkpoints."""
    from servers.vasp_campaign_classification import vasp_snapshot_input_present

    files = (
        {
            path.name: path
            for path in workdir.iterdir()
            if path.is_file() and path.stat().st_size > 0
        }
        if workdir.exists()
        else {}
    )
    metadata = remote_file_metadata if isinstance(remote_file_metadata, dict) else {}
    for name in ("POTCAR", "WAVECAR", "CHGCAR"):
        if vasp_snapshot_input_present(workdir, metadata, name):
            files[name] = workdir / name
    return files


def valid_contcar(workdir: Path) -> bool:
    from chem_compute_vasp.calculation_analysis import (
        compare_geometry_text,
        incar_values,
        variable_cell,
    )

    try:
        incar = workdir / "INCAR"
        if any((workdir / name).is_symlink() for name in ("INCAR", "POSCAR", "CONTCAR")):
            return False
        params = incar_values(incar.read_text()) if incar.is_file() else {}
        # NEB image directories have no INCAR and use the fixed parent cell.
        report = compare_geometry_text(
            (workdir / "POSCAR").read_text(), (workdir / "CONTCAR").read_text(), {},
            allow_cell_change=variable_cell(params) and int(params.get("NSW", "0")) > 0
            and int(params.get("IBRION", "-1")) != -1,
        )
        return not report["blockers"]
    except (ValueError, IndexError, KeyError, OSError, RuntimeError, StopIteration, TypeError, ArithmeticError):
        return False


def inspect_checkpoints(
    workdir: Path,
    files: dict[str, Path],
    geometry_valid: bool,
    remote_metadata: object | None = None,
    *,
    incar_path: Path | None = None,
) -> JsonDict:
    import struct

    from chem_compute_vasp.checkpoint_probe import inspect_directory
    from chem_compute_vasp.electronic_restart import validate_restart

    results = {}
    for name, mode in (("WAVECAR", "wavefunction"), ("CHGCAR", "charge")):
        row = (remote_metadata.get(name) or {}) if isinstance(remote_metadata, dict) else {}
        remote = row.get("checkpoint")
        path = workdir / name
        if (row.get("exists") and row.get("size") == 0) or (
            not row and not path.is_symlink() and path.is_file() and path.stat().st_size == 0
        ):
            results[name] = {"status": "do_not_reuse", "reason": "checkpoint_empty"}
            continue
        if remote and remote.get("failure"):
            results[name] = {"status": "not_evaluated", "reason": remote["failure"]}
            continue
        if name not in files or not (files[name].is_file() or remote):
            results[name] = {"status": "not_evaluated"}
            continue
        try:
            details = {name: remote} if remote else inspect_directory(str(workdir), [name])
            if not geometry_valid:
                results[name] = {"status": "not_evaluated", "reason": "contcar_unverified"}
                continue
            validate_restart(
                (incar_path or workdir / "INCAR").read_text(), (workdir / "CONTCAR").read_text(), details, mode
            )
        except (
            ValueError,
            StopIteration,
            KeyError,
            IndexError,
            TypeError,
            OSError,
            struct.error,
            RuntimeError,
        ) as exc:
            results[name] = {"status": "do_not_reuse", "reason": str(exc) or "checkpoint_truncated"}
        else:
            results[name] = {"status": "header_checks_passed", "sha256": details[name]["sha256"]}
    return results


def _brief_frame(row: JsonDict) -> JsonDict:
    brief = {key: row.get(key) for key in (
        "ionic_iteration", "force_table_line", "scf_iterations", "scf_converged",
        "active_max_force_ev_per_ang", "active_max_force_atom_1based",
        "max_force_ev_per_ang", "max_force_atom_1based", "max_displacement_ang",
        "max_displacement_atom_1based", "move_cosine", "energy_change_ev", "wall_seconds", "bond_distances_ang",
    )}
    brief.update({key: row[key] for key in (
        "active_max_force_region", "substrate_active_max_ev_per_ang", "adsorbate_active_max_ev_per_ang",
        "substrate_motion", "partition_unavailable", "adsorbate_nearest_other",
    ) if key in row})
    return brief


def _iteration_ranges(rows: list[JsonDict]) -> JsonDict:
    """Bound output for long, alternating histories. Never invent missing iteration numbers."""
    ranges: list[list[int]] = []
    for row in rows:
        step = row["ionic_iteration"]
        if isinstance(step, int) and step > 0:
            if ranges and ranges[-1][1] + 1 == step:
                ranges[-1][1] = step
            else:
                ranges.append([step, step])
    return {"count": len(rows), "inclusive_ranges": ranges[-24:], "earlier_ranges": max(0, len(ranges) - 24)}


def _oszicar_review(
    locations: OszicarLocations, steps: list[int] | None, configured: int | None,
) -> JsonDict:
    if not locations.source.get("source_unchanged"):
        return {"status": "unavailable", "reason": "stable_oszicar_scan_required"}
    limit = configured if configured and configured > 0 else None
    rows = locations.rows
    selected = [r for r in rows if r["ionic_iteration"] in steps] if steps else rows[-5:]

    def contact(n: int | None) -> bool | None:
        return n == limit if limit and n and 0 < n <= limit else None

    contacts = [r for r in rows if contact(r["printed_n"])]
    return {
        "scope": "oszicar_since_last_footer_number_reset",
        "source_sha256": locations.source["source_sha256"],
        "segment": locations.segment, "configured_nelm": limit,
        "closed_footers": len(rows),
        "unknown_contact_count": sum(contact(r["printed_n"]) is None for r in rows),
        "observed_contacts": _iteration_ranges(contacts) if limit else None,
        "selection": "requested" if steps else "last_five_footers",
        "rows": [dict(r, at_configured_nelm=contact(r["printed_n"])) for r in selected],
        "outside_segment_or_missing": sorted(set(steps or []) - {r["ionic_iteration"] for r in selected}),
        "pending": {
            "observed_electronic_rows": locations.pending,
            "electronic_line": locations.electronic_line,
            "printed_n": locations.last_n,
            "at_configured_nelm": contact(locations.last_n),
        } if locations.pending else None,
        "incomplete_line": locations.partial_line,
        "unclosed_groups_before_electronic_resets_in_file": locations.unclosed_groups,
        "scf_convergence": "not_assessed_from_counts",
    }


def _mixed_outcar_reason(diagnosis: JsonDict) -> str | None:
    """A remaining CONTCAR can belong to the earlier run, even before the new first force."""
    if ((diagnosis.get("outcar_summary") or {}).get("run_header_count") or 0) > 1:
        return "outcar_multiple_run_headers"
    health = diagnosis.get("trajectory_health") or {}
    previous = None
    for segment in health.get("segments", []):
        first = segment["frames"][0]["ionic_iteration"]
        if previous and first and first <= previous:
            return "outcar_ionic_iteration_reset"
        previous = segment["frames"][-1]["ionic_iteration"]
    pending = (health.get("outcar_iteration_without_force_frame") or {}).get("ionic_iteration")
    if previous and pending and pending <= previous:
        return "outcar_ionic_iteration_reset"
    return None


def _window_source(health: JsonDict, size: int) -> JsonDict:
    """Locate the same sample used for SCF, motion and LOOP+ statistics, not the display tail."""
    segments = health["segments"]
    current = segments[-1]
    rows = current["frames"]
    first = rows[-size]
    source: JsonDict = {
        "force_table_lines_1based": [first.get("force_table_line"), rows[-1].get("force_table_line")],
        "ionic_iterations": [first["ionic_iteration"], rows[-1]["ionic_iteration"]],
        "earlier_force_tables_in_last_run": health["complete_steps"] - size,
    }
    if len(rows) > size:
        previous = rows[-size - 1]
    elif len(segments) > 1:
        previous = segments[-2]["frames"][-1]
        old, new = segments[-2]["parameters"], current["parameters"]
        source["parameter_changes"] = {
            k: [old.get(k), new.get(k)] for k in sorted(old.keys() | new.keys()) if old.get(k) != new.get(k)
        }
    else:
        return source
    before, after = previous["ionic_iteration"], first["ionic_iteration"]
    source["previous_ionic_iteration"] = before
    source["numbering"] = (
        "unknown" if not before or not after else "reset_or_duplicate" if after <= before
        else "gap" if after != before + 1 else "consecutive"
    )
    return source


def _step_review(diagnosis: JsonDict, steps: list[int] | None, workdir: Path) -> JsonDict:
    health = diagnosis.get("trajectory_health") or {}
    segment = health["segments"][-1] if health.get("current_segment_has_frames") else {}
    limits = diagnosis["iteration_limits"]
    size = limits["outcar_contiguous_force_frames"]
    frames = segment["frames"][-size:] if size else []
    contacts = limits["nelm_contact_review"]
    limit = contacts["limit"]
    known = contacts["contact_fraction"] is not None
    failed = [r for r in frames if r["scf_converged"] is False]
    selected = [r for r in frames if r["ionic_iteration"] in steps] if steps else failed[-5:]
    rows = [_brief_frame(r) for r in selected]
    for row in rows:
        row["nelm_contact"] = row["scf_iterations"] == limit if known else None
    result = {
        "scope": contacts["scope"], "nelm": limit,
        "nelm_contacts": _iteration_ranges([r for r in frames if r["scf_iterations"] == limit]) if known else None,
        "explicit_scf_failures": _iteration_ranges(failed),
        "selection": "requested" if steps else "latest_five_explicit_failures",
        "frames": rows,
        "outside_window_or_missing": sorted(set(steps or []) - {r["ionic_iteration"] for r in rows}),
    }
    if size:
        result["outcar_window"] = _window_source(health, size)
    if health.get("active_force_scope"):
        result["active_force_limitation"] = health["active_force_scope"]
    if size and not (workdir / "POSCAR").is_file():
        result["active_force_limitation"] = "original_poscar_missing"
        result["follow_up"] = {
            "server": "vasp", "tool": "vasp_diagnose_convergence",
            "arguments": {"workdir": str(workdir)},
            "required_additional_argument": "poscar",
            "scope": "original_input_for_this_run_not_final_contcar",
        }
    return result


def _compact_diagnosis(diagnosis: JsonDict) -> JsonDict:
    """Project already computed evidence; never recompute advice on a clipped tail."""
    health = diagnosis.get("trajectory_health") or {}
    segment = health["segments"][-1] if health.get("current_segment_has_frames") else {}
    rows = diagnosis["iteration_limits"]["outcar_contiguous_force_frames"]
    recent = segment["frames"][-min(rows, 5):] if rows else []
    outcar = diagnosis.get("outcar_summary") or {}
    oszicar = diagnosis.get("oszicar_summary") or {}
    return {
        **{key: diagnosis[key] for key in (
            "failure_class", "convergence", "suggested_next_action", "iteration_limits",
            "structure_issues", "terminal_geometry_review",
        )},
        "outcar_summary": {key: outcar.get(key) for key in (
            "completed", "source_sha256", "source_unchanged", "run_header_count", "truncated",
            "fixed_coordinate_conflict_atom_1based", "force_constraint_conflicts", "species_conflict",
        )},
        "oszicar_summary": {
            "source_sha256": (oszicar.get("electronic_history") or {}).get("source_sha256"),
            "last_electronic_step": oszicar.get("last_electronic_step"),
        },
        "trajectory_health": {
            **{key: health.get(key) for key in (
                "current_segment_has_frames", "latest_frame_confirmed", "endpoint_scf_converged",
                "remaining_steps", "complete_steps", "last_scf_converged_step",
                "last_scf_converged_iteration", "warning_counts", "outcar_iteration_without_force_frame",
                "substrate_motion_scope", "adsorbate_indices_1based", "active_force_scope",
            )},
            "parameters": segment.get("parameters"),
            "progress": segment.get("progress"),
            "trailing_failed_streak": (segment.get("scf_history") or {}).get("trailing_failed_streak"),
            "recent_force_frames": [_brief_frame(row) for row in recent],
        },
    }


def _static_grid_option(path: Path, evidence: JsonDict) -> JsonDict:
    """Only a regular grid can round-trip through a static mesh preview."""
    import hashlib

    from servers.vasp_input_compiler import observed_kpoints_mesh

    result: JsonDict = {"status": "not_available"}
    if path.is_symlink() or not path.is_file():
        return result
    try:
        with path.open("rb") as stream:
            raw = stream.read(65537)
        if len(raw) > 65536:
            return {"status": "manual_review"}
        result.update(status="manual_review", sha256=hashlib.sha256(raw).hexdigest())
        text = raw.decode()
        lines = text.splitlines()
        if len(lines) < 4 or lines[2].strip().lower()[:1] not in {"g", "m"}:
            return result
        # Do not silently drop an appended point/weight section or tetrahedra.
        if any(line.split("!", 1)[0].split("#", 1)[0].strip() for line in lines[5:]):
            return result
        mesh = observed_kpoints_mesh(text)
        if not mesh["mesh"] or len(mesh["mesh"]) != 3:
            return result
    except (ImportError, OSError, ValueError, IndexError, TypeError, OverflowError):
        return result
    if any(
        evidence.get("input_" + key) not in (None, value)
        for key, value in mesh.items()
    ) or evidence.get("observed_mesh") not in (None, mesh["mesh"]):
        return {**result, "status": "changed_since_grid_review"}
    result.update(
        status="outcar_grid_consistent" if evidence.get("status") == "consistent" else "input_only",
        preview_parameters={
            "kpoints_strategy": mesh["centering"].lower(), "kpoints": mesh["mesh"],
            "shift": mesh["shift"], "expected_kpoints": mesh,
        },
    )
    return result


def _static_input_review(workdir: Path, diagnosis: JsonDict, source: JsonDict) -> JsonDict:
    """Separate explicit method candidates from spin, occupation and ionic choices."""
    check = diagnosis["method_check"]
    values = source.get("values", {})
    from servers.vasp_input_checks import parent_method_review

    return {
        "scope": "explicit_parent_declarations_not_automatically_applied",
        "requires_user_review": True,
        "expected_structure_sha256": diagnosis["terminal_geometry_review"]["contcar_sha256"],
        "source_outcar_sha256": diagnosis["outcar_summary"]["source_sha256"],
        "incar_sha256": source.get("sha256"),
        **parent_method_review(values, check, observed="outcar"),
        "grid_option": _static_grid_option(workdir / "KPOINTS", diagnosis["trajectory_health"]["kpoints"]),
    }


def vasp_recovery_advice(
    workdir: Path, *, remote_file_metadata: object | None = None,
    bonds: list[JsonDict] | None = None, adsorbate_indices_1based: list[int] | None = None,
    step_forecast: JsonDict | None = None, compact: bool = False, include_static_recommendation: bool = False,
    ionic_iterations: list[int] | None = None, candidate_manifest_path: str | None = None,
    previous_workdir: str | None = None, candidate_iteration: int | str | None = None,
) -> JsonDict:
    from chem_compute_vasp.relaxation_progress import (
        contact_review,
        recovery_assessment,
    )

    from servers.vasp_convergence import vasp_diagnose_convergence

    source: JsonDict = {}
    trace: JsonDict = {}
    continuation_frame: JsonDict = {}
    shared_iterations = ionic_iterations
    locate = compact or any((candidate_iteration, previous_workdir, ionic_iterations, candidate_manifest_path))
    options = {
        "workdir": str(workdir), "capture_restart_frame": True,
        "_static_input_collector": source if include_static_recommendation and remote_file_metadata is None else None,
        "_oszicar_trace": trace if locate else None,
        "_continuation_frame": continuation_frame if previous_workdir else None,
        "_locate_force_frames": locate, "_candidate_iteration": candidate_iteration, "_compact_recovery": compact,
        "bonds": bonds or [], "adsorbate_indices_1based": adsorbate_indices_1based or [],
    }
    if step_forecast is None:
        diagnosis = vasp_diagnose_convergence(options)
    else:
        from servers.vasp_step_forecast import diagnose, forecast, stamp

        try:
            before = stamp(workdir)
        except (OSError, ValueError):
            before = ()
        diagnosis, potentials = diagnose(options)
    if diagnosis.get("status") == "blocked":
        return {**diagnosis, "restart_eligible": False}
    files = vasp_restart_observed_files(workdir, remote_file_metadata=remote_file_metadata)
    failure_class = str(diagnosis.get("failure_class"))
    markers = set((diagnosis.get("outcar_summary") or {}).get("error_markers") or [])
    markers.update((diagnosis.get("stderr_summary") or {}).get("markers") or [])
    recommendations = []
    evidence = diagnosis["convergence"].get("evidence") or {}
    blockers = evidence.get("blockers") or []
    if "oszicar_contains_restarted_segments" in blockers:
        recommendations.append(
            "Separate OSZICAR at the ionic step reset. Match each run to its own OUTCAR and structures; "
            "use previous_workdir for the earlier run instead of joining their force windows."
        )
    if "rounded_ediffg_requires_original_incar" in blockers:
        recommendations.append("Recover the submitted INCAR: the printed EDIFFG cannot resolve the final step.")
    elif evidence.get("step_budget_reached"):
        recommendations.append(
            "NSW reached before ionic convergence. CONTCAR may be an unevaluated trial, "
            "not the geometry of the final energy. Review vasp_recovery_advice with "
            "candidate_iteration=last_scf_converged for the evaluated OUTCAR geometry."
        )
    elif "active_force_not_converged" in blockers:
        recommendations.append(
            "Compare the final active force with negative EDIFFG and check the matching POSCAR constraints "
            "before accepting the accuracy marker."
        )
    if failure_class == "electronic_nonconvergence":
        recommendations.append(
            "Check the last failed SCF against EDIFF and NELM. Compare energy and eigenvalue "
            "changes across cycles before changing the solver or mixing."
        )
    elif failure_class == "earlier_electronic_nonconvergence":
        recommendations.append("Review earlier failed SCF steps separately from the recovered endpoint.")
    if "zbrent_fatal_error" in markers:
        recommendations.extend(
            [
                "inspect geometry for close contacts or bad adsorbate placement",
                "reduce POTIM or switch optimizer IBRION",
                "relax in stages with looser EDIFFG before final optimization",
            ]
        )
    if "walltime_stop" in markers or "slurm_cancelled" in markers:
        recommendations.extend(
            [
                "check whether CONTCAR is newer than POSCAR before restart",
                "restart with WAVECAR/CHGCAR if present and compatible",
                "increase walltime or reduce KPOINTS/ENCUT only through method-profile change",
            ]
        )
    if failure_class == "converged_missing_contcar" or "CONTCAR" not in files:
        recommendations.append(
            "do not restart from final geometry until CONTCAR exists and is parseable"
        )
    if "WAVECAR" in files or "CHGCAR" in files:
        recommendations.append(
            "Checkpoint presence does not verify compatibility; validate checkpoint headers "
            "and the requested method before electronic restart."
        )
    restart_mode = classify_restart_mode(files)
    missing_restart_artifacts = [
        name for name in ["CONTCAR", "WAVECAR", "CHGCAR"] if name not in files
    ]
    stderr_markers = set((diagnosis.get("stderr_summary") or {}).get("markers") or [])
    restart_blocking_markers = stderr_markers - {"walltime_stop", "slurm_cancelled"}
    # Structural integrity is a separate observation from matching the final
    # evaluated frame. Only the combined check may feed restart decisions.
    structure_valid = "CONTCAR" in files and valid_contcar(workdir)
    mixed = _mixed_outcar_reason(diagnosis)
    geometry_valid = structure_valid and not diagnosis.get("structure_issues") and not mixed
    health = diagnosis.get("trajectory_health") or {}
    trajectory = recovery_assessment(diagnosis, stdout=workdir / "vasp.out")
    if bonds and adsorbate_indices_1based:
        contact = trajectory["contact_review"] = contact_review(health)
        if contact["status"] == "review_other_anchors_and_sites":
            recommendations.append(
                "Recheck other anchors and sites before reusing the original adsorption label. "
                "Retain the geometry. One out-of-range pair does not establish desorption."
            )
            trajectory["force_advice"] = {k: trajectory[k] for k in ("action", "reason")}
            trajectory.update(action="review_geometry", reason="contact_outside_declared_range")
    if health:
        health["trajectory_advice"] = trajectory
    if step_forecast is not None:
        remaining = health.get("remaining_steps") or {}
        if remaining.get("status") == "insufficient_evidence":
            try:
                remaining.update(forecast(workdir, before, diagnosis, potentials, step_forecast))
            except (ValueError, OSError, RuntimeError, LookupError, TypeError, ArithmeticError) as exc:
                remaining["reason"] = "unavailable_trajectory"
                if isinstance(exc, ValueError) and re.fullmatch(r"[a-z_]{1,64}", str(exc)):
                    remaining["reason"] = str(exc)
        (diagnosis.get("outcar_summary") or {}).pop("initial_geometry", None)
    if trajectory.get("force_advice", trajectory)["action"] == "review_optimizer":
        recommendations.append(
            "Review SCF, IBRION, POTIM and structural reversals in the current parameter segment "
            "before changing the optimization. Force oscillations alone do not justify stopping."
        )
    restart_eligible = (
        geometry_valid and not restart_blocking_markers and "disk_full" not in markers
    )
    checkpoints = inspect_checkpoints(workdir, files, geometry_valid, remote_file_metadata)
    for name, item in checkpoints.items():
        if name not in files:
            condition = "empty" if item.get("reason") == "checkpoint_empty" else "missing"
            recommendations.append(f"{name} {condition}. Exclude it from electronic restart.")
    observed_mode = restart_mode
    restart_mode = (
        classify_restart_mode(
            {
                name: path
                for name, path in files.items()
                if name not in checkpoints or checkpoints[name]["status"] == "header_checks_passed"
            }
        )
        if restart_eligible
        else "not_restartable"
    )
    if "disk_full" in markers:
        recommendations.insert(
            0,
            "restore available disk space and keep original files; review a separate recovery directory",
        )
    if not geometry_valid and not mixed:
        recommendations.insert(
            0,
            "do not copy invalid or unavailable CONTCAR; check the last complete SCF-converged geometry against POSCAR before reuse",
        )
    if any(item["status"] == "do_not_reuse" for item in checkpoints.values()):
        recommendations.insert(0, "Exclude invalid checkpoints from the restart.")
    limits = diagnosis["iteration_limits"]
    if mixed:
        recommendations.insert(
            0, "Separate OUTCAR runs at the header or ionic numbering reset. Verify which run wrote "
            "CONTCAR and checkpoints before reuse; compare separate directories with previous_workdir.",
        )
    elif failure_class in {"partial_progress", "unknown"} and not markers and not diagnosis.get("structure_issues"):
        if limits["force_frame_explicit_scf_failures"]:
            recommendations.insert(0, "Review failed SCF frames before interpreting force trends or changing the optimizer.")
        elif not diagnosis.get("oszicar_summary") and (
            failure_class == "partial_progress" or health.get("outcar_iteration_without_force_frame")
        ):
            recommendations.insert(0, diagnosis["suggested_next_action"])
        elif limits["pending_electronic_steps"] or limits["outcar_contiguous_force_frames"]:
            recommendations.insert(
                0, "Check job activity and compare the next ionic footer and force table. "
                "A NELM contact alone does not prove electronic failure or a stalled job.",
            )
    elif failure_class == "converged":
        recommendations.insert(0, "Review final geometry and method for acceptance, not an automatic restart.")
    if restart_mode == "geometry_only" and failure_class != "converged":
        recommendations.append(
            "Only after termination and geometry review, consider a fresh electronic start if continuation is needed."
        )
    recovery_evidence = {
        "contcar_structure_and_constraints_valid": structure_valid,
        **({"restart_source_conflict": mixed} if mixed else {}),
        "terminal_geometry_review": diagnosis.get("terminal_geometry_review"),
        **({"evaluated_ionic_iteration": evidence["step"], "contcar_may_be_trial": True}
           if evidence.get("step_budget_reached") else {}),
        "observed_artifacts_only": True,
        "observed_mode_before_integrity_checks": observed_mode,
        "electronic_checkpoints": checkpoints,
        "geometry_for_review": "CONTCAR"
        if geometry_valid and "disk_full" not in markers
        else "last_converged_geometry"
        if health.get("last_converged_geometry")
        else "POSCAR"
        if "POSCAR" in files
        else "unknown",
        "last_scf_converged_step": health.get("last_scf_converged_step"),
        "species_identity": "not_evaluated",
    }
    static = None
    frame = diagnosis.get("terminal_geometry_review") or {}
    if (
        include_static_recommendation and remote_file_metadata is None
        and not (workdir / ".chem_remote_snapshot_manifest.json").exists()
        and restart_eligible and failure_class == "converged" and trajectory.get("action") == "review_terminal"
        and (health.get("remaining_steps") or {}).get("status") == "observed_converged"
        and frame.get("status") == "matched" and frame.get("contcar_sha256")
    ):
        # Keep the selection, not a claim of source identity or scientific acceptance.
        # The recommendation still needs the user's physical sampling dimensions.
        static = {
            "server": "vasp", "tool": "vasp_recommend_task_settings",
            "arguments": {
                "backend": "local", "workdir": str(workdir), "task_family": "static",
                "structure_path": "CONTCAR", "expected_structure_sha256": frame["contcar_sha256"],
            },
        }
    projection = _compact_diagnosis(diagnosis) if compact else diagnosis
    resolved = health.get("last_scf_converged_iteration") if candidate_iteration == "last_scf_converged" else candidate_iteration
    if locate:
        from servers.vasp_force_identity import map_review_atoms

        if isinstance(resolved, int) and resolved not in (ionic_iterations or []):
            ionic_iterations = [*(ionic_iterations or []), resolved]
        review = _step_review(diagnosis, ionic_iterations, workdir)
        if trace:
            review["oszicar"] = _oszicar_review(
                trace["locations"], shared_iterations,
                None if trace["nelm_conflict"] else limits["configured_nelm"],
            )
        brief = projection if compact else _compact_diagnosis(diagnosis)
        recent = brief["trajectory_health"]["recent_force_frames"]
        review["atom_mapping"] = map_review_atoms(
            workdir, diagnosis.get("outcar_summary") or {}, review["frames"] + recent,
            candidate_manifest_path,
        )
    result: JsonDict = {
        "status": "ok",
        "workdir": str(workdir),
        "failure_class": failure_class,
        "markers": sorted(markers),
        "restart_eligible": restart_eligible,
        "recovery_evidence": recovery_evidence,
        "trajectory_advice": trajectory,
        "restart_mode": restart_mode,
        "restart_artifacts": existing_names(files, ["CONTCAR", "WAVECAR", "CHGCAR", "STOPCAR"]),
        "missing_restart_artifacts": missing_restart_artifacts,
        "recommendations": recommendations
        or ["inspect OUTCAR/OSZICAR/vasp.err manually; no specific recovery rule matched"],
        "diagnosis": projection,
        **({"step_review": review} if locate else {}),
        **({"static_recommendation": static} if include_static_recommendation else {}),
    }
    if static:
        result["static_input_review"] = _static_input_review(workdir, diagnosis, source)
    if candidate_iteration:
        from servers.vasp_force_identity import selected_candidate

        if isinstance(resolved, int) and resolved > 0:
            candidate = selected_candidate(workdir, diagnosis, result["step_review"], resolved)
        else:
            (diagnosis.get("outcar_summary") or {}).pop("_selected_geometry", None)
            candidate = {"status": "unavailable", "scope": "geometry_only", "reason": "no_confirmed_scf_iteration"}
        result["geometry_candidate"] = {**candidate, "requested_iteration": candidate_iteration}
    if previous_workdir:
        from servers.vasp_force_identity import continuation_review

        previous = Path(previous_workdir).resolve()
        if previous == workdir:
            result["continuation_review"] = {"status": "same_directory"}
        else:
            prior = vasp_recovery_advice(previous, compact=True, ionic_iterations=shared_iterations)
            result["previous_run"] = prior
            result["continuation_review"] = continuation_review(prior, result, diagnosis.get("outcar_summary") or {}, continuation_frame)
    return result


def classify_restart_mode(files: dict[str, Path]) -> str:
    if "CONTCAR" not in files:
        return "not_restartable"
    has_wave = "WAVECAR" in files
    has_charge = "CHGCAR" in files
    if has_wave and has_charge:
        return "wavefunction_and_charge"
    if has_wave:
        return "wavefunction_only"
    if has_charge:
        return "charge_density_only"
    return "geometry_only"
