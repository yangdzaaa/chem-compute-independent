"""Compute audit coordination using the existing dedicated readiness audit implementation."""

from __future__ import annotations

import importlib.util
import json
import re
from contextlib import suppress
from functools import partial
from pathlib import Path
from stat import S_ISREG
from types import ModuleType

from chem_compute_core.log_stream import scan_text_log
from chem_compute_core.slurm_queue import SLURM_TERMINAL_STATES
from chem_compute_vasp.input_validation import normalize_task_family as normalize_task_family
from chem_compute_vasp.text_output import (
    observe_outcar_completion,
    parse_poscar_summary,
    parse_vasp_stderr,
    stream_outcar_summary,
)
from chem_mcp_shared import JsonDict, normalize_remote_target, optional_string

from servers import vasp_remote_audit
from servers.vasp_input_contracts import STRUCTURE_PACKAGE_REQUIRED_FAMILIES


def load_vasp_audit_module() -> ModuleType:
    module_path = Path(__file__).with_name("vasp_audit.py")
    spec = importlib.util.spec_from_file_location("chem_compute_mcp_vasp_audit", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load VASP audit module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def vasp_rule_catalog(arguments: JsonDict) -> JsonDict:
    return load_vasp_audit_module().rule_catalog(arguments)


def _charge_execution_header(path: Path, settings: JsonDict) -> JsonDict:
    """Do not infer ICHARG from a comment, filename, or missing INCAR setting."""
    import io
    from xml.etree import ElementTree

    from chem_compute_vasp.calculation_analysis import outcar_method_setting_matches
    from chem_compute_vasp.electronic_descriptors import file_stamp, unchanged
    from chem_compute_vasp.execution_settings import XmlSettings
    from chem_compute_vasp.input_validation import int_or_none

    from servers.vasp_input_checks import PARENT_METHOD_TAGS, PARENT_SEPARATE_CHOICES

    declarations = settings.keys() & (PARENT_METHOD_TAGS | PARENT_SEPARATE_CHOICES)
    checked: set[str] = set()
    echoed: set[str] = set()
    mismatches: set[str] = set()
    unknown = {"status": "unverified"}
    conflict = {"status": "conflict"}
    parsed = XmlSettings()
    try:
        stamp = file_stamp(path)
        with path.open("rb") as stream:
            header = stream.read(2_000_000)
        unchanged([(path, stamp)])
        if b"<!DOCTYPE" in header or b"<!ENTITY" in header or b"\0" in header:
            return unknown
        tags: list[str] = []
        for event, node in ElementTree.iterparse(io.BytesIO(header), events=("start", "end")):
            if event == "start":
                tags.append(node.tag)
                if tags == ["modeling", "calculation"]:
                    break
                continue
            if len(tags) >= 3 and tags[1] in parsed.values and node.tag in {"i", "v"}:
                name = node.get("name", "")
                if node.tag == "i" and name in {"NSW", "ICHARG", "LCHARG"}:
                    parsed.record(tags[1], name, node.text or "")
                # Compare declarations in the same bounded header pass. Do not
                # import VASP defaults, nor let a second copy hide a conflict.
                key = "ENCUT" if name == "ENMAX" and tags[1] == "parameters" else name
                if key in declarations:
                    if outcar_method_setting_matches(key, settings[key], (node.text or "").strip()):
                        (checked if tags[1] == "parameters" else echoed).add(key)
                    else:
                        mismatches.add(key)
            node.clear()
            tags.pop()
        else:
            return unknown
    except (OSError, ValueError, LookupError, ElementTree.ParseError):
        return unknown

    if any(parsed.prior.values()):
        return conflict
    sources = [settings, *parsed.values.values()]
    if any(("NSW" in source and int_or_none(source["NSW"]) != 0)
           or ("LCHARG" in source and source["LCHARG"].strip(".").upper() not in {"T", "TRUE", "1"})
           for source in sources):
        return conflict
    modes = {int_or_none(source["ICHARG"]) for source in sources if "ICHARG" in source}
    if modes and (len(modes) != 1 or not modes <= {0, 1, 2}):
        return conflict
    effective = parsed.values["parameters"]
    if "ICHARG" not in effective or int_or_none(effective.get("NSW")) != 0:
        return unknown
    return {
        "status": "observed", "source": "vasprun.xml.parameters", "icharg": int_or_none(effective["ICHARG"]),
        "method_check": {
            "checked": sorted(checked - mismatches), "echo_only": sorted(echoed - checked - mismatches),
            "conflicts": sorted(mismatches),
        },
    }


def _fixed_density_dos(directory: Path, files: dict[str, JsonDict]) -> JsonDict:
    """Bind the reviewed parent selections, not a method or a destination."""
    charge = files["CHGCAR"]
    return {
        "requires_same_run_and_method_review": True,
        "recommendation_request": {
            "server": "vasp", "tool": "vasp_recommend_task_settings",
            "arguments": {
                "backend": "local", "workdir": str(directory), "task_family": "dos",
                "structure_path": "POSCAR", "expected_structure_sha256": files["POSCAR"]["source_sha256"],
            },
        },
        "compile_source_parameters": {
            "write": False, "defer_potcar": False,
            "potcar_path": files["POTCAR"]["path"],
            "expected_potcar_sha256": files["POTCAR"]["source_sha256"],
        },
        # The project engine reads the original parent CHGCAR directly and
        # checks its hash and grid. No staging copy in the child input folder.
        "project_prepare": {
            "engine": "vasp", "backend": "local", "task_family": "dos", "execute": False,
            "input_paths": [charge["path"]],
            "scientific_spec": {"vasp_parent_artifacts": {"CHGCAR": charge["source_sha256"]}},
        },
    }


def _electronic_handoff(audit: JsonDict, *, periodic_boundary_flags: object = None) -> JsonDict | None:
    """Translate the existing local inventory, never assert that co-located files share a run."""
    from chem_compute_vasp.input_validation import int_or_none

    if audit.get("stage") not in {"postprocess", "acceptance"}:
        return None
    directory = Path(audit["workdir"])
    if (directory / ".chem_remote_snapshot_manifest.json").exists():
        return None
    files = audit["artifact_inventory"]
    references: dict[str, JsonDict] = {}
    for name, limit in (("vasprun.xml", 512), ("POSCAR", 8), ("POTCAR", 32), ("CHGCAR", 512),
                        ("DOSCAR", 128), ("EIGENVAL", 128), ("KPOINTS", 1)):
        item = files.get(name) or {}
        digest = item.get("sha256")
        if item.get("fetched") is not True or not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            continue
        path = directory / name
        try:
            stamp = path.lstat()
        except OSError:
            continue
        if (S_ISREG(stamp.st_mode) and stamp.st_size == item["size"]
                and 0 < stamp.st_size <= limit * 1_000_000):
            references[name] = {"path": str(path), "source_sha256": digest}
    settings = audit["parsed"]["incar"]["settings"]
    static_scf = (
        audit["task_family"] == "static" and int_or_none(settings.get("NSW")) == 0
        and int_or_none(settings.get("ICHARG")) in {0, 1, 2}
    )
    result: JsonDict = {
        "workdir": str(directory), "task_family": audit["task_family"], "audit_status": audit["status"],
        "task_family_source": audit["task_family_source"],
        "same_run_verified": False, "scope": "local_file_references_only",
    }
    if "vasprun.xml" in references:
        source = references["vasprun.xml"]
        sample = {"id": "xml-" + source["source_sha256"][:12], **source}
        result["xml_sample"] = sample
        result["xml_readback"] = {
            "server": "electronic-post", "tool": "sumo_band_dos_render",
            "arguments": {"workdir": str(directory), "parse_only": True, "analysis_batch": {"samples": [sample]}},
        }
        # Only offer a normalized path as an option. The XML reader checks
        # actual coordinates and point count; a directory is not a run ID.
        points = audit["parsed"].get("kpoints") or {}
        if points.get("line_mode"):
            from chem_compute_vasp.band_path import line_path_problems, render_line_path
            from chem_compute_vasp.periodic_sampling import periodic_flags

            flags = periodic_flags(periodic_boundary_flags)
            if not points.get("parseable") or points.get("coordinate_system") != "reciprocal":
                result["kpath_issues"] = points.get("problems") or ["reciprocal_line_mode_required"]
            elif "KPOINTS" not in references or references["KPOINTS"]["source_sha256"] != points.get("source_sha256"):
                result["kpath_issues"] = ["kpoints_source_unverified"]
            else:
                rows, count = points["line_path"], points["points_per_segment"]
                if problems := line_path_problems(rows, count, flags):
                    result["kpath_issues"] = problems
                else:
                    result["kpath_candidate"] = {
                        **references["KPOINTS"], "periodic_boundary_flags": flags,
                        "kpath": render_line_path(rows, count), "path_verified": False,
                    }
        if "POTCAR" in references:
            result["potcar_candidate"] = {"id": "local-potentials", **references["POTCAR"]}
        if (audit["task_family"] == "static" and int_or_none(settings.get("NSW")) == 0
                and "CHGCAR" in references):
            result["charge_execution"] = _charge_execution_header(directory / "vasprun.xml", settings)
        execution = result.get("charge_execution", {}).get("status")
        if (execution and execution != "conflict" and (static_scf or execution == "observed")
                and settings.get("LCHARG", "").strip(".").upper() not in {"F", "FALSE", "0"}):
            from chem_compute_vasp.electronic_restart import fixed_density_geometry

            geometry = fixed_density_geometry(directory)
            result["charge_geometry"] = geometry
            if geometry["status"] != "mismatch":
                result["charge_candidate"] = references["CHGCAR"]
            if geometry["status"] == "matched" and {"POSCAR", "POTCAR"} <= references.keys():
                from servers.vasp_input_checks import parent_method_review

                fixed = _fixed_density_dos(directory, references)
                check = result["charge_execution"].get("method_check")
                if check and not check["conflicts"] and not audit["parsed"]["incar"].get("conflicts"):
                    fixed.update(parent_method_review(settings, check, observed="xml"))
                result["fixed_density_dos_after_review"] = fixed
    pair = ("DOSCAR", "EIGENVAL")
    if static_scf and all(name in references for name in pair):
        with suppress(OSError):
            if not (directory / pair[0]).samefile(directory / pair[1]):
                result["native_pair_arguments_after_review"] = {
                    "workdir": str(directory),
                    "source_sha256": {name: references[name]["source_sha256"] for name in pair},
                }
    return result if "xml_sample" in result or "native_pair_arguments_after_review" in result else None


def vasp_task_readiness_audit(arguments: JsonDict) -> JsonDict:
    from servers.vasp_campaign_paths import snapshot_remote_single_vasp_workdir
    from servers.vasp_values import is_remote_backend, resolve_vasp_backend

    backend = resolve_vasp_backend(arguments)
    if not is_remote_backend(backend):
        audit = load_vasp_audit_module().build_task_readiness_audit(arguments)
        if handoff := _electronic_handoff(audit, periodic_boundary_flags=arguments.get("periodic_boundary_flags")):
            audit["electronic_handoff"] = handoff
        return audit
    target = normalize_remote_target(optional_string(arguments.get("target")))
    source_workdir = str(arguments["workdir"])
    snapshot = snapshot_remote_single_vasp_workdir(
        source_workdir=source_workdir,
        target=target,
        fixture_mode=optional_string(arguments.get("remote_fixture_mode")),
        max_file_bytes=int(arguments.get("remote_max_file_bytes") or 2_000_000),
        prefix="chem_compute_vasp_readiness_",
        remote_root=optional_string(arguments.get("remote_root")),
    )
    if vasp_remote_audit.incomplete_snapshot(snapshot):
        return {
            "status": "BLOCK",
            "risk_level": "BLOCK",
            "backend": "remote",
            "target": target,
            "workdir": source_workdir,
            "source_workdir": source_workdir,
            "snapshot_workdir": str(snapshot.get("local_workdir") or ""),
            "findings": [
                {
                    "section": "directory_integrity",
                    "check_id": "remote.snapshot_failed",
                    "risk": "BLOCK",
                    "evidence_file": source_workdir,
                    "actual_value": snapshot.get("status"),
                    "expected_rule": "remote snapshot readable",
                    "impact": "Readiness audit cannot inspect remote task evidence.",
                }
            ],
            "remote": {
                "status": snapshot.get("status"),
                "files": snapshot.get("files", []),
                "execution": snapshot.get("execution", {}),
            },
            "can_promote_to_success": False,
        }
    local_arguments = dict(arguments)
    local_arguments["backend"] = "local"
    local_arguments["workdir"] = str(snapshot["local_workdir"])
    result = load_vasp_audit_module().build_task_readiness_audit(local_arguments)
    result["backend"] = "remote"
    result["target"] = target
    result["workdir"] = source_workdir
    result["source_workdir"] = source_workdir
    result["snapshot_workdir"] = str(snapshot["local_workdir"])
    result["remote"] = {
        "status": snapshot.get("status"),
        "files": snapshot.get("files", []),
        "execution": snapshot.get("execution", {}),
    }
    return result


def vasp_compute_task_audit(arguments: JsonDict) -> JsonDict:
    from servers.vasp_values import is_remote_backend, resolve_vasp_backend

    # Resolve the stage before selecting files for a remote snapshot or a local batch.
    stage = optional_string(arguments.get("stage"))
    if stage:
        arguments = {**arguments, "stage": stage.lower()}
    elif str(arguments.get("mode") or "").strip().lower() == "preflight":
        arguments = {**arguments, "stage": "preflight"}

    if directories := arguments.get("task_directories"):
        if is_remote_backend(resolve_vasp_backend(arguments)):
            return {
                "status": "BLOCK",
                "blockers": ["batch_audit_requires_local_or_collected_directories"],
            }
        return vasp_compute_task_audit_batch(arguments, directories)
    if is_remote_backend(resolve_vasp_backend(arguments)):
        return vasp_compute_task_audit_remote(arguments)
    return vasp_compute_task_audit_local(arguments)


def vasp_compute_task_audit_batch(arguments: JsonDict, directories: list[str]) -> JsonDict:
    root = Path(arguments["workdir"]).resolve()
    rows = []
    for name in directories:
        try:
            directory = (root / name).resolve()
            if not directory.is_relative_to(root) or not directory.is_dir():
                raise ValueError("audit_task_directory_required_under_workdir")
            result = vasp_compute_task_audit_local({**arguments, "workdir": str(directory)})
            rows.append(
                {
                    "requested_directory": name,
                    "workdir": str(directory),
                    "status": result["status"],
                    "task_family": result["task_family"],
                    "findings": result["findings"],
                    "handling_notices": result["handling_notices"],
                    "vibration": result["sections"].get("vibration"),
                }
            )
        except (OSError, ValueError) as exc:
            rows.append({"requested_directory": name, "status": "unavailable", "reason": str(exc)})
    return {"status": "observed", "workdir": str(root), "tasks": rows}


def vasp_compute_task_audit_local(arguments: JsonDict) -> JsonDict:
    from servers.vasp_family_checks import vasp_task_family_check
    from servers.vasp_incar_profiles import infer_profile_from_runbook_argument
    from servers.vasp_output_routes import build_postprocess_route
    from servers.vasp_qualification import vasp_acceptance_by_family
    from servers.vasp_recovery import (
        explicit_kpoints_mesh,
        normalize_vasp_resource_hints,
        vasp_task_dependency_dag_check,
    )
    from servers.vasp_submission_nodes import (
        vasp_canonical_directory_check,
        vasp_cost_queue_strategy,
    )

    workdir = Path(str(arguments["workdir"])).resolve()
    metadata = read_vasp_metadata(workdir, arguments.get("metadata_path"))
    stage = str(arguments.get("stage") or metadata.get("stage") or "acceptance").strip()
    preflight_mode = stage.lower() == "preflight"
    profile = (
        optional_string(arguments.get("profile"))
        or optional_string(metadata.get("profile") or metadata.get("method_profile"))
        or infer_profile_from_runbook_argument(arguments.get("runbook"), workdir)
    )
    scheduler = _scheduler_state(arguments)
    monitor_state = vasp_audit_is_monitor_state(arguments, workdir, stage)
    if scheduler in SLURM_TERMINAL_STATES and stage.lower() in {"running", "pending", "monitor"}:
        stage = "acceptance"
    readiness = load_vasp_audit_module().build_task_readiness_audit(
        {
            "workdir": str(workdir),
            "task_family": arguments.get("task_family"),
            "stage": stage,
            "runbook": arguments.get("runbook"),
            "metadata_path": arguments.get("metadata_path"),
            "site_spec": arguments.get("site_spec") or {},
        },
        metadata=metadata,
    )
    family = normalize_task_family(readiness["task_family"])
    if preflight_mode:
        readiness = filter_preflight_acceptance_only_findings(readiness)
    if monitor_state:
        readiness = downgrade_running_readiness_findings(readiness)
        family_acceptance = vasp_running_family_status(workdir, family, readiness)
    elif preflight_mode:
        family_check = vasp_task_family_check(
            {
                "workdir": str(workdir),
                "task_family": family,
                "mode": "preflight",
                "remote_file_metadata": arguments.get("remote_file_metadata"),
            }
        )
        family_acceptance = {
            "status": family_check["status"],
            "workdir": str(workdir),
            "task_family": family,
            "mode": "preflight",
            "family_check": family_check,
            "task_readiness_audit": readiness,
            "blockers": list(family_check.get("blockers") or []),
            "warnings": list(family_check.get("warnings") or []),
            "can_promote_to_success": False,
            "publication_ready": False,
        }
        if readiness.get("status") in {"BLOCK", "FAIL"}:
            family_acceptance["blockers"].append("task_readiness_audit_blocked")
    else:
        family_acceptance = vasp_acceptance_by_family(
            {
                "workdir": str(workdir),
                "task_family": family,
                "runbook": arguments.get("runbook"),
                "profile": profile,
                "remote_file_metadata": arguments.get("remote_file_metadata"),
            }
        )
    vibration = None if preflight_mode else observed_vibration_subdirectory(workdir)
    if (
        not preflight_mode
        and vibration is None
        and (snapshot := arguments.get("vibration_snapshot"))
    ):
        vibration_files = snapshot.get("file_metadata", {})
        if any(item.get("exists") for item in vibration_files.values()):
            vibration = {
                "status": "REVIEW",
                "observation": "insufficient_evidence",
                "reason": "vib_outcar_not_materialized",
            }
        elif snapshot.get("status") not in {"completed", "fixture"} and (
            snapshot.get("failure_class") != "remote_required_workdir_missing"
        ):
            vibration = {
                "status": "REVIEW",
                "observation": "insufficient_evidence",
                "reason": snapshot.get("failure_class") or "vib_snapshot_failed",
            }
    postprocess = build_postprocess_route(workdir, family)
    dag = vasp_task_dependency_dag_check(
        {**arguments, "workdir": str(workdir), "task_family": family, "stage": stage}
    )
    cost = vasp_cost_queue_strategy(
        {
            "workdir": str(workdir),
            "task_family": family,
            "resources": normalize_vasp_resource_hints(arguments),
            "atom_count": arguments.get("atom_count"),
            "kpoints": explicit_kpoints_mesh(arguments),
        }
    )
    canonical = vasp_canonical_directory_check(
        {
            "workdir": str(workdir),
            "campaign_root": arguments.get("campaign_root") or str(workdir.parent),
            "logical_task_id": arguments.get("logical_task_id")
            or metadata.get("logical_task_id")
            or metadata.get("task_id")
            or workdir.name,
            "metadata_path": arguments.get("metadata_path"),
            "naming_policy": arguments.get("naming_policy"),
        }
    )
    structure_preflight = build_structure_preflight_section(workdir, {**arguments, "task_family": family})
    provenance = build_provenance_summary(workdir, metadata, readiness)
    sections = {
        "structure": readiness_section_status(readiness, "structure_format"),
        "vasp": {
            "status": family_acceptance_to_risk(family_acceptance),
            "blockers": family_acceptance.get("blockers", []),
            "parser": family_acceptance.get("parser_result", {}).get("status"),
        },
        "remote": readiness_section_status(readiness, "slurm_submit"),
        "postprocess": {
            "status": postprocess_status_to_risk(
                postprocess, future_outputs=preflight_mode and family in {"phonon", "dos_band"}
            ),
            "steps": postprocess.get("steps", []),
        },
        "provenance": provenance,
        "dependency_dag": {"status": dag["status"], "findings": dag["findings"]},
        "cost_queue": {
            "status": "REVIEW"
            if cost["queue_strategy"]["requires_manual_budget_review"]
            else "PASS",
            "priority_class": cost["queue_strategy"]["priority_class"],
            "cost_score": cost["cost_score"],
        },
        "canonical_directory": {
            "status": canonical["status"],
            "findings": canonical["findings"],
        },
    }
    if structure_preflight is not None:
        structure_preflight_status = structure_preflight_audit_status(structure_preflight)
        sections["structure_preflight"] = {
            "status": structure_preflight_status,
            "problems": structure_preflight.get("problems", []),
            "warnings": structure_preflight.get("warnings", []),
        }
    if vibration is not None:
        sections["vibration"] = vibration
    findings: list[JsonDict] = []
    if scheduler in SLURM_TERMINAL_STATES:
        failed = scheduler != "COMPLETED"
        sections["scheduler"] = {"status": "FAIL" if failed else "PASS", "state": scheduler}
        if failed:
            add_audit_finding(
                findings, "scheduler", "scheduler.terminal_failure", "FAIL", "scheduler_state",
                scheduler, "confirm the terminal job and inspect retained outputs before recovery",
                "The scheduler reported failure. Evaluate available calculation evidence separately.",
            )
    findings.extend(collect_compute_audit_findings(readiness, dag, canonical, provenance))
    if structure_preflight and structure_preflight.get("status") != "ok":
        structure_preflight_risk = structure_preflight_audit_status(structure_preflight)
        for problem in structure_preflight.get("problems", []):
            findings.append(
                {
                    "category": "structure_preflight",
                    "code": f"structure_preflight.{problem}",
                    "risk": structure_preflight_risk,
                    "actual": problem,
                    "expected": "adsorption structure passes preflight constraints",
                    "impact": "VASP task acceptance cannot rely on a failed structure preflight.",
                }
            )
    if monitor_state:
        findings = downgrade_running_compute_audit_findings(findings)
    findings = normalize_compute_audit_findings(findings)
    status = highest_audit_risk([section.get("status", "PASS") for section in sections.values()])
    return {
        "status": status,
        "risk_level": status,
        "workdir": str(workdir),
        "task_family": family,
        "task_family_source": readiness["task_family_source"],
        "stage": stage,
        "profile": profile,
        "sections": sections,
        "findings": findings,
        "handling_notices": readiness.get("handling_notices", []),
        "structure": {
            "readiness_section": sections["structure"],
            "preflight": structure_preflight,
        },
        "vasp": family_acceptance,
        "remote": sections["remote"],
        "postprocess": postprocess,
        "provenance_summary": provenance,
        "dependency_dag": dag,
        "cost_queue": cost,
        "canonical_directory": canonical,
        "recommended_actions": recommended_compute_audit_actions(
            sections, findings, stage="running" if monitor_state else stage, family=family
        ),
        "can_promote_to_success": False,
    }


def vasp_compute_task_audit_remote(arguments: JsonDict) -> JsonDict:
    from servers.vasp_values import slugify_logical_task_id

    preflight = arguments.get("stage") == "preflight"
    return vasp_remote_audit.run_remote_compute_task_audit(
        {**arguments, "include_vibration_snapshot": not preflight},
        local_audit=vasp_compute_task_audit_local,
        read_metadata=read_vasp_metadata,
        collect_dependencies=collect_task_dependencies,
        slugify=slugify_logical_task_id,
    )


def observed_vibration_subdirectory(workdir: Path) -> JsonDict | None:
    directory = workdir / "vib"
    if not directory.is_dir() or not directory.resolve().is_relative_to(workdir):
        return None
    outcar = find_frequency_outcar(
        workdir,
        ("vib/OUTCAR", "vib/OUTCAR-", "vib/OUTCAR.tail", "vib/OUTCAR-.tail"),
    )
    if outcar is None:
        return {
            "status": "REVIEW",
            "observation": "insufficient_evidence",
            "reason": "vib_outcar_missing",
        }
    return observe_frequency_outcar(outcar)


def find_frequency_outcar(workdir: Path, names: tuple[str, ...]) -> Path | None:
    for name in names:
        path = (workdir / name).resolve()
        if path.is_relative_to(workdir) and path.is_file() and path.stat().st_size:
            return path
    return None


def observe_frequency_outcar(outcar: Path, *, summary: JsonDict | None = None) -> JsonDict:
    from chem_compute_vasp.force_metrics import observed_displacements

    if summary is None:
        summary = stream_outcar_summary(outcar, 2_000_000, capture_initial_geometry=True)
    count = summary.get("frequency_mode_count", 0)
    imaginary = summary.get("frequency_imaginary_mode_count", 0)
    zero = summary.get("frequency_zero_mode_count", 0)
    issues = list(summary.get("frequency_mode_blockers", []))
    incar = outcar.with_name("INCAR")
    requested = None
    if count and incar.is_file() and not incar.is_symlink():
        from servers.vasp_family_checks import parse_incar

        with suppress(OSError):
            requested = parse_incar(incar).get("IBRION")
    displacements = observed_displacements(outcar.with_name("POSCAR"), summary, requested_ibrion=requested)
    if displacements:
        issues.extend(displacements["blockers"])
    initial = summary.get("initial_geometry") or {}
    nions = summary.get("nions") or len(initial.get("positions_direct") or [])
    active = (displacements or {}).get("requested_components")
    subset = bool(nions and active is not None and active < 3 * nions)
    has_input = outcar.with_name("POSCAR").is_file()
    zpe_scope = {
        "basis": "active_subset" if subset else "reported_modes_only",
        "active_cartesian_components": active,
        "total_cartesian_components": 3 * nions if nions else None,
        "initial_poscar_present": has_input,
        "initial_order_verified": bool(
            count and has_input and displacements and not displacements["blockers"]
            and initial.get("cell_ang") and initial.get("positions_direct") and initial.get("species_blocks")
        ),
        "central_difference_check": (summary.get("central_difference_review") or {}).get("status", "not_checked"),
        "full_hessian_verified": False,
        "review": "Recover the original POSCAR and check ordered atoms and selective flags; "
                  "do not infer them from CONTCAR." if not has_input else
                  "Use only for the stated active subspace; check matching constraints across states." if subset else
                  "Verify the intended modes and reference geometry before applying this correction.",
    }
    tail_only = outcar.name.endswith(".tail")
    complete = bool(summary.get("completed") and not summary.get("truncated") and not tail_only)
    verified = bool(
        complete and summary.get("source_unchanged") and summary.get("run_header_count", 0) <= 1
        and not summary.get("error_markers") and not summary.get("nelm_reached")
        and summary.get("electronic_cycles", {}).get("all_cycles_converged")
    )
    return {
        "status": "REVIEW" if issues or zero or imaginary or not count or not verified or not has_input else "PASS",
        "zero_point_scope": zpe_scope,
        "execution_verified": verified,
        "zero_mode_count": zero,
        "mode_blockers": issues,
        **({"displacement_review": displacements} if displacements else {}),
        "observation": (
            "imaginary_modes_observed"
            if imaginary
            else "zero_modes_observed"
            if zero
            else "inconsistent_mode_records"
            if issues
            else "no_imaginary_modes_observed"
            if count
            else "insufficient_evidence"
        ),
        "source": str(outcar),
        "source_name": outcar.name.removesuffix(".tail"),
        "tail_only": tail_only,
        "observed_mode_count": count,
        "min_frequency_cm1": summary.get("frequency_min_cm1"),
        "completed": complete,
        "imaginary_mode_count": imaginary,
        "imaginary_modes_cm1": summary.get("frequency_imaginary_modes_cm1", []),
    }


def _scheduler_state(arguments: JsonDict) -> str:
    raw = str(arguments.get("scheduler_state") or arguments.get("job_state") or "")
    return raw.strip().upper().partition(" ")[0].removesuffix("+")


def vasp_audit_is_monitor_state(arguments: JsonDict, workdir: Path, stage: str) -> bool:
    scheduler_state = _scheduler_state(arguments)
    if scheduler_state in SLURM_TERMINAL_STATES:
        return False
    if scheduler_state in {"RUNNING", "PENDING", "CONFIGURING", "COMPLETING"}:
        return True
    if stage.lower() in {"running", "pending", "monitor"}:
        return True
    if stage.lower() == "relax":
        return vasp_relax_has_incomplete_progress(workdir)
    return False


def vasp_relax_has_incomplete_progress(workdir: Path) -> bool:
    outcar_candidates = [workdir / "OUTCAR", workdir / "OUTCAR.tail"]
    oszicar_candidates = [workdir / "OSZICAR", workdir / "OSZICAR.tail"]
    has_progress = any(path.exists() and path.stat().st_size > 0 for path in oszicar_candidates)
    has_outcar = any(path.exists() and path.stat().st_size > 0 for path in outcar_candidates)
    if not has_progress and not has_outcar:
        return False
    for path in outcar_candidates:
        if not path.is_file() or not path.stat().st_size:
            continue
        summary = {"completed": False, "reached_required_accuracy": False}
        source = scan_text_log(path, partial(observe_outcar_completion, summary))
        if source["source_unchanged"] and (summary["completed"] or summary["reached_required_accuracy"]):
            return False
        break  # A stale tail cannot complete an active full OUTCAR.
    err_path = workdir / "vasp.err"
    return not (err_path.exists() and parse_vasp_stderr(err_path).get("markers"))


def downgrade_running_readiness_findings(readiness: JsonDict) -> JsonDict:
    adjusted = dict(readiness)
    findings = []
    for finding in readiness.get("findings", []):
        row = dict(finding)
        check_id = str(row.get("check_id") or "")
        if check_id in {
            "structure.contcar.missing",
            "structure.contcar.unparseable",
            "relax.outcar_not_completed",
            "relax.required_accuracy_missing",
            "relax.contcar_unusable",
        } and row.get("risk") in {"BLOCK", "FAIL"}:
            row["risk"] = "RUNNING"
            row["finding_class"] = "running_incomplete_artifact"
            row["impact"] = (
                "Artifact is incomplete while scheduler/run evidence indicates monitoring state."
            )
        findings.append(row)
    adjusted["findings"] = findings
    sections = {}
    for section_id, section in (readiness.get("sections") or {}).items():
        section_copy = dict(section)
        section_findings = [
            finding for finding in findings if str(finding.get("section") or "") == section_id
        ]
        if section_findings:
            section_copy["status"] = highest_audit_risk(
                [str(finding.get("risk") or "PASS") for finding in section_findings]
            )
            section_copy["finding_count"] = len(section_findings)
            section_copy["check_ids"] = [
                str(finding.get("check_id") or "") for finding in section_findings
            ]
        elif (
            section_id in {"relax_acceptance", "static_acceptance"}
            and str(section_copy.get("status") or "PASS") == "PASS"
        ):
            section_copy["status"] = "RUNNING"
        sections[section_id] = section_copy
    adjusted["sections"] = sections
    adjusted["status"] = highest_audit_risk(
        [str(section.get("status") or "PASS") for section in sections.values()]
    )
    adjusted["risk_level"] = adjusted["status"]
    return adjusted


def downgrade_running_compute_audit_findings(findings: list[JsonDict]) -> list[JsonDict]:
    allowed_running_check_ids = {
        "directory.missing_input.OUTCAR",
        "directory.missing_input.OSZICAR",
        "directory.missing_input.CONTCAR",
        "structure.contcar.missing",
        "structure.contcar.unparseable",
        "relax.outcar_not_completed",
        "relax.required_accuracy_missing",
        "relax.contcar_unusable",
        "static.outcar_not_completed",
        "static.toten_missing",
        "structure.contcar_symbol_order_changed",
        "incar.relax_nsw_not_positive",
    }
    adjusted: list[JsonDict] = []
    for finding in findings:
        row = dict(finding)
        check_id = str(row.get("check_id") or row.get("code") or "")
        if row.get("risk") in {"BLOCK", "FAIL"} and check_id in allowed_running_check_ids:
            row["risk"] = "REVIEW"
            row["finding_class"] = "running_incomplete_artifact"
            row["impact"] = (
                "Artifact is incomplete while scheduler/run evidence indicates monitoring state."
            )
        adjusted.append(row)
    return adjusted


def vasp_running_family_status(workdir: Path, family: str, readiness: JsonDict) -> JsonDict:
    from servers.vasp_convergence import vasp_diagnose_convergence
    from servers.vasp_output_routes import build_postprocess_route

    diagnosis = vasp_diagnose_convergence({"workdir": str(workdir)})
    blockers = running_readiness_blockers(readiness)
    if (diagnosis.get("convergence") or {}).get("mode") == "output_alignment":
        blockers.extend(diagnosis["convergence"]["evidence"]["blockers"])
    status = "running"
    if diagnosis.get("failure_class") in {"stderr_runtime_error", "runtime_error_marker"}:
        status = "failed"
        blockers.append(diagnosis.get("failure_class"))
    elif blockers:
        status = "blocked"
    return {
        "status": status,
        "workdir": str(workdir),
        "task_family": family,
        "family_check": {"status": status, "blockers": blockers, "warnings": []},
        "parser_result": diagnosis,
        "postprocess_route": build_postprocess_route(workdir, family),
        "task_readiness_audit": readiness,
        "blockers": sorted(set(str(blocker) for blocker in blockers if blocker)),
    }


def running_readiness_blockers(readiness: JsonDict) -> list[str]:
    blockers: list[str] = []
    allowed_running_check_ids = {
        "directory.missing_output.OUTCAR",
        "directory.missing_output.OSZICAR",
        "directory.missing_output.CONTCAR",
        "structure.contcar.missing",
        "structure.contcar.unparseable",
        "relax.outcar_not_completed",
        "relax.required_accuracy_missing",
        "relax.contcar_unusable",
        "static.outcar_not_completed",
        "static.toten_missing",
    }
    for finding in readiness.get("findings", []):
        if finding.get("risk") not in {"BLOCK", "FAIL"}:
            continue
        check_id = str(finding.get("check_id") or "")
        if check_id in allowed_running_check_ids:
            continue
        blockers.append(check_id)
    return blockers


def build_structure_preflight_section(workdir: Path, arguments: JsonDict) -> JsonDict | None:
    from servers.vasp_submit_input_gates import summary_dict

    family = normalize_task_family(
        str(arguments.get("task_family") or arguments.get("stage") or "")
    )
    force_structure_preflight = family in STRUCTURE_PACKAGE_REQUIRED_FAMILIES
    if not arguments.get("structure_preflight") and not force_structure_preflight:
        return None
    model_type = normalize_vasp_structure_model_type(arguments, workdir)
    if arguments.get("_structure_input_only") is True:
        structure_path = workdir / "POSCAR" if (workdir / "POSCAR").is_file() else None
        structure_source, warnings = "POSCAR", []
    else:
        structure_path, structure_source, warnings = select_structure_preflight_path(workdir)
    if structure_path is None:
        return {
            "status": "invalid",
            "structure_path": str(workdir / "CONTCAR"),
            "problems": ["structure_file_missing"],
            "warnings": warnings,
        }
    if family not in STRUCTURE_PACKAGE_REQUIRED_FAMILIES and model_type in {
        "parent",
        "interface",
        "bulk",
    }:
        return {
            "status": "review",
            "structure_path": str(structure_path),
            "structure_source": structure_source,
            "model_type": model_type,
            "adsorption_rules_applied": False,
            "problems": [],
            "warnings": [*warnings, "adsorption_preflight_skipped_for_non_adsorption_model"],
        }
    structure_module = importlib.import_module("servers.structure")
    if family != "adsorption":
        potcar_path = workdir / "POTCAR"
        task_family_args: JsonDict = {
            "task_family": family,
            "structure_path": str(structure_path),
        }
        if potcar_path.exists():
            task_family_args["potcar_path"] = str(potcar_path)
        result = structure_module.structure_scientific_preflight_by_task_family(task_family_args)
        preflight = summary_dict(result.get("preflight"))
        return {
            "status": result.get("status") or preflight.get("status") or "invalid",
            "task_family": family,
            "structure_path": str(structure_path),
            "structure_source": structure_source,
            "adsorption_rules_applied": False,
            "problems": list(preflight.get("problems") or []),
            "warnings": [*warnings, *list(preflight.get("warnings") or [])],
            "preflight": preflight,
        }
    scientific_policy = arguments.get("adsorption_scientific_policy") or {}
    adsorbate_indices = arguments.get("adsorbate_indices") or scientific_policy.get("adsorbate_indices")
    if not adsorbate_indices:
        return {
            "status": "invalid",
            "structure_path": str(structure_path),
            "structure_source": structure_source,
            "problems": ["adsorbate_indices_required"],
            "warnings": warnings,
        }
    preflight_args: JsonDict = {
        "structure_path": str(structure_path),
        "adsorbate_indices": adsorbate_indices,
        "slab_indices": arguments.get("slab_indices") or scientific_policy.get("slab_indices") or [],
        "min_adsorbate_height": arguments.get("min_adsorbate_height"),
        "min_adsorbate_slab_distance": arguments.get("min_adsorbate_slab_distance"),
        "min_lateral_image_distance": arguments.get("min_lateral_image_distance"),
        "min_vacuum_thickness": arguments.get("min_vacuum_thickness"),
        "require_selective_dynamics": arguments.get("require_selective_dynamics"),
        "fixed_layer_indices": arguments.get("fixed_layer_indices", scientific_policy.get("fixed_layer_indices")),
        "adsorbate_bond_pairs": arguments.get("adsorbate_bond_pairs", scientific_policy.get("bond_pairs")),
        **{field: arguments[field] for field in (
            "adsorption_scientific_policy", "adsorption_scientific_review",
            "xy_centering_policy", "xy_centering_reference", "xy_centering_anchor_indices",
        ) if field in arguments},
    }
    potcar_path = workdir / "POTCAR"
    if potcar_path.exists():
        preflight_args["potcar_path"] = str(potcar_path)
    try:
        result = structure_module.structure_adsorption_preflight(preflight_args)
    except ValueError as exc:
        return {
            "status": "invalid",
            "structure_path": str(structure_path),
            "structure_source": structure_source,
            "problems": ["structure_parse_failed"],
            "warnings": [*warnings, str(exc)],
        }
    result["structure_source"] = structure_source
    result["warnings"] = [*warnings, *result.get("warnings", [])]
    return result


def structure_preflight_audit_status(preflight: JsonDict) -> str:
    status = str(preflight.get("status") or "").lower()
    if status == "ok":
        return "PASS"
    if status == "review":
        return "REVIEW"
    return "BLOCK"


def normalize_vasp_structure_model_type(arguments: JsonDict, workdir: Path) -> str:
    raw = str(arguments.get("model_type") or arguments.get("task_family") or "").strip().lower()
    normalized = re.sub(r"[^a-z0-9]+", "_", raw).strip("_")
    aliases = {
        "relax": "parent",
        "parent_relax": "parent",
        "interface_parent": "parent",
        "parent_interface": "parent",
        "bulk_relax": "bulk",
        "heterostructure": "interface",
        "ads": "adsorption",
    }
    if normalized:
        return aliases.get(normalized, normalized)
    path_text = str(workdir).lower()
    if any(token in path_text for token in ["ads", "adsorption", "slab"]):
        return "adsorption"
    if any(token in path_text for token in ["parent", "bulk", "interface"]):
        return "parent"
    return "unknown"


def select_structure_preflight_path(workdir: Path) -> tuple[Path | None, str | None, list[str]]:
    warnings: list[str] = []
    contcar = workdir / "CONTCAR"
    poscar = workdir / "POSCAR"
    if is_parseable_poscar_file(contcar):
        return contcar, "CONTCAR", warnings
    if contcar.exists():
        warnings.append("contcar_unusable_fell_back_to_poscar")
    if is_parseable_poscar_file(poscar):
        return poscar, "POSCAR", warnings
    return None, None, warnings


def is_parseable_poscar_file(path: Path) -> bool:
    if not path.exists() or not path.is_file() or path.stat().st_size <= 0:
        return False
    try:
        parse_poscar_summary(path)
    except (ValueError, OSError):
        return False
    return True


AUDIT_RISK_PRIORITY = {
    "PASS": 0,
    "WARN": 1,
    "RUNNING": 2,
    "PENDING": 3,
    "REVIEW": 4,
    "BLOCK": 5,
    "FAIL": 6,
}


def load_vasp_audit_utils_module() -> ModuleType:
    module_path = Path(__file__).with_name("vasp_audit_utils.py")
    spec = importlib.util.spec_from_file_location("chem_compute_mcp_vasp_audit_utils", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load VASP audit utils from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_vasp_audit_poscar(path: Path) -> JsonDict:
    return load_vasp_audit_utils_module().parse_poscar(path)


def parse_vasp_audit_kpoints(path: Path) -> JsonDict:
    return load_vasp_audit_utils_module().parse_kpoints(path)


def highest_audit_risk(risks: list[str]) -> str:
    return max(risks or ["PASS"], key=lambda risk: AUDIT_RISK_PRIORITY.get(risk, 0))


def add_audit_finding(
    findings: list[JsonDict],
    section: str,
    check_id: str,
    risk: str,
    evidence_file: object,
    actual_value: object,
    expected_rule: object,
    impact: str,
) -> None:
    findings.append(
        {
            "section": section,
            "check_id": check_id,
            "risk": risk,
            "evidence_file": str(evidence_file),
            "actual_value": actual_value,
            "expected_rule": expected_rule,
            "impact": impact,
        }
    )


def read_vasp_metadata(workdir: Path, raw_path: object | None) -> JsonDict:
    candidates: list[Path] = []
    if raw_path:
        candidate = Path(str(raw_path))
        candidates.append(candidate if candidate.is_absolute() else workdir / candidate)
    candidates.extend([workdir / "metadata.json", workdir / "run_metadata.json"])
    for path in candidates:
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            return {"_metadata_read_error": str(path)}
        except json.JSONDecodeError:
            return {"_metadata_parse_error": str(path)}
        return data if isinstance(data, dict) else {"_metadata_type": type(data).__name__}
    return {}


def collect_task_dependencies(arguments: JsonDict, metadata: JsonDict) -> list[JsonDict]:
    from servers.vasp_values import is_remote_backend

    remote_backend = is_remote_backend(arguments.get("backend"))
    raw_dependencies = arguments.get("dependencies") or metadata.get("dependencies") or []
    if isinstance(raw_dependencies, dict):
        raw_dependencies = list(raw_dependencies.values())
    dependencies: list[JsonDict] = []
    for raw_dependency in raw_dependencies:
        if isinstance(raw_dependency, dict):
            dependencies.append(
                enrich_dependency_record(dict(raw_dependency), remote_backend=remote_backend)
            )
    parent_workdir = arguments.get("parent_workdir") or metadata.get("parent_workdir")
    if (
        parent_workdir
        and not any(str(parent_workdir) == str(dep.get("workdir")) for dep in dependencies)
        and not has_explicit_accepted_parent_dependency(dependencies)
    ):
        parent_record: JsonDict = {
            "task_family": metadata.get("parent_task_family") or "relax",
            "stage": metadata.get("parent_stage") or "relax",
            "workdir": str(parent_workdir),
        }
        if metadata.get("parent_task_id"):
            parent_record["task_id"] = metadata["parent_task_id"]
        if metadata.get("parent_status"):
            parent_record["status"] = metadata["parent_status"]
        dependencies.append(
            enrich_dependency_record(
                parent_record,
                remote_backend=remote_backend,
            )
        )
    return dependencies


_ACCEPTED = {"accepted", "verified", "pass", "passed", "ok"}
_REJECTED = {
    "failed", "fail", "rejected", "not_accepted", "block", "blocked", "error", "cancelled",
    "canceled", "timeout", "incomplete", "not_converged", "unconverged", "invalid", "missing",
    "running", "pending", "queued", "submitted", "not_qualified", "partial",
}


def _negative_dependency(row: JsonDict) -> bool:
    return (
        (row.get("accepted") is not None and row["accepted"] is not True)
        or any(str(row.get(key)).strip().lower() in _REJECTED for key in ("status", "acceptance_status"))
    )


def bind_parent_acceptance(
    arguments: JsonDict, metadata: JsonDict, dependencies: list[JsonDict], *, remote: bool
) -> str | None:
    """Bind a separate receipt only when every supplied identifier selects one parent."""
    receipt = arguments.get("parent_acceptance_json")
    flag = arguments.get("parent_accepted")
    parent = arguments.get("parent_workdir") or metadata.get("parent_workdir")
    if receipt is None and (flag is None or not parent):
        return None
    if receipt is not None and not isinstance(receipt, dict):
        return "dag.parent_receipt_identity"
    receipt = receipt or {}
    matches = dependencies
    for key in ("task_id", "logical_task_id"):
        if key in receipt:
            value = optional_string(receipt[key])
            matches = [row for row in matches if value and optional_string(row.get(key)) == value]
    receipt_path = receipt.get("source_workdir") or receipt.get("workdir")
    if ("source_workdir" in receipt or "workdir" in receipt) and not optional_string(receipt_path):
        return "dag.parent_receipt_identity"
    for raw in (parent, receipt_path):
        if raw:
            path = str(raw).rstrip("/") if remote else str(Path(str(raw)).resolve())
            matches = [row for row in matches if str(row.get("workdir") or "").rstrip("/") == path]
    if len(matches) != 1:
        return "dag.parent_receipt_identity"
    row = matches[0]
    if (
        flag is False or _negative_dependency(row) or _negative_dependency(receipt)
        or ("parent_acceptance_json" in arguments and not dependency_accepted(receipt))
    ):
        row["accepted"] = False
        return "dag.parent_receipt_conflict"
    row.update(accepted=True, status="accepted")
    return None


def has_explicit_accepted_parent_dependency(dependencies: list[JsonDict]) -> bool:
    for dependency in dependencies:
        family = normalize_task_family(
            str(dependency.get("task_family") or dependency.get("stage") or "")
        )
        if family in {"relax", "slab", "adsorption"} and dependency_accepted(dependency):
            return True
    return False


def enrich_dependency_record(record: JsonDict, *, remote_backend: bool = False) -> JsonDict:
    raw_workdir = record.get("workdir") or record.get("path")
    if raw_workdir:
        if remote_backend:
            record["workdir"] = str(raw_workdir)
            record["workdir_exists"] = None
            return record
        dependency_dir = Path(str(raw_workdir)).resolve()
        record["workdir"] = str(dependency_dir)
        metadata = read_vasp_metadata(dependency_dir, None)
        for key in [
            "task_id",
            "logical_task_id",
            "task_family",
            "stage",
            "status",
            "acceptance_status",
            "accepted",
        ]:
            if key not in record and key in metadata:
                record[key] = metadata[key]
        record["workdir_exists"] = dependency_dir.exists()
    return record


def dependency_status(dependency: JsonDict) -> str:
    if _negative_dependency(dependency) and (
        dependency.get("accepted") is True
        or any(str(dependency.get(k)).strip().lower() in _ACCEPTED for k in ("status", "acceptance_status"))
    ):
        return "conflict"
    for key in ["status", "acceptance_status"]:
        value = optional_string(dependency.get(key))
        if value:
            return value.lower()
    if dependency.get("accepted") is True:
        return "accepted"
    if dependency.get("workdir_exists") is False:
        return "missing"
    return "unknown"


def dependency_accepted(dependency: JsonDict) -> bool:
    if _negative_dependency(dependency):
        return False
    if dependency.get("accepted") is True:
        return True
    return dependency_status(dependency) in _ACCEPTED


def compact_dependency(dependency: JsonDict) -> JsonDict:
    return {
        "task_id": dependency.get("task_id"),
        "logical_task_id": dependency.get("logical_task_id"),
        "task_family": normalize_task_family(
            str(dependency.get("task_family") or dependency.get("stage") or "unknown")
        ),
        "workdir": dependency.get("workdir"),
        "status": dependency_status(dependency),
        "accepted": dependency_accepted(dependency),
    }


def resolve_naming_policy(arguments: JsonDict, metadata: JsonDict, current_name: str) -> str:
    raw = optional_string(arguments.get("naming_policy")) or optional_string(
        metadata.get("naming_policy")
    )
    policy = (raw or "auto").lower().replace("-", "_")
    if policy == "auto":
        if "_" in current_name and "-" not in current_name:
            return "snake_case"
        if "-" in current_name and "_" not in current_name:
            return "kebab_case"
        return "preserve"
    if policy not in {"snake_case", "kebab_case", "preserve"}:
        raise ValueError("naming_policy must be one of auto, snake_case, kebab_case, preserve")
    return policy


def canonical_task_name(logical_task_id: str, naming_policy: str) -> str:
    from servers.vasp_values import slugify_logical_task_id

    text = logical_task_id.strip().lower()
    if naming_policy == "snake_case":
        return re.sub(r"[^a-z0-9]+", "_", text).strip("_") or "task"
    if naming_policy == "preserve":
        return logical_task_id.strip() or "task"
    return slugify_logical_task_id(logical_task_id)


def find_duplicate_logical_task_dirs(
    *,
    campaign_root: Path,
    workdir: Path,
    logical_task_id: str,
    canonical_name: str,
    naming_policy: str = "kebab_case",
) -> list[str]:
    if not campaign_root.exists():
        return []
    current = workdir.resolve()
    expected_slug = canonical_task_name(logical_task_id, naming_policy)
    duplicates: list[str] = []
    scanned = 0
    for metadata_path in campaign_root.rglob("metadata.json"):
        if metadata_path.is_symlink() or not metadata_path.is_file():
            continue
        scanned += 1
        if scanned > 2000:
            break
        candidate_dir = metadata_path.parent.resolve()
        if candidate_dir == current:
            continue
        metadata = read_vasp_metadata(candidate_dir, metadata_path)
        candidate_logical = (
            optional_string(metadata.get("logical_task_id"))
            or optional_string(metadata.get("task_id"))
            or candidate_dir.name
        )
        candidate_slug = canonical_task_name(str(candidate_logical), naming_policy)
        if candidate_slug == expected_slug or candidate_dir.name == canonical_name:
            duplicates.append(str(candidate_dir))
    return sorted(set(duplicates))


def readiness_section_status(readiness: JsonDict, section_id: str) -> JsonDict:
    section = dict((readiness.get("sections") or {}).get(section_id) or {})
    return {
        "status": section.get("status", "PASS"),
        "finding_count": section.get("finding_count", 0),
        "check_ids": section.get("check_ids", []),
    }


def family_acceptance_to_risk(payload: JsonDict) -> str:
    status = str(payload.get("status") or "").lower()
    if payload.get("mode") == "preflight":
        if payload.get("blockers"):
            return "BLOCK"
        check = payload.get("family_check") or {}
        if status == "ok" and check.get("input_check_status") == "passed":
            return "WARN" if payload.get("warnings") else "PASS"
    if status == "accepted":
        return "PASS"
    if status == "running":
        return "RUNNING"
    if status == "pending":
        return "PENDING"
    if status == "failed":
        return "FAIL"
    blockers = payload.get("blockers") or []
    return "BLOCK" if blockers else "REVIEW"


def postprocess_status_to_risk(payload: JsonDict, *, future_outputs: bool = False) -> str:
    for step in payload.get("steps", []):
        if step.get("missing_inputs"):
            return "REVIEW" if future_outputs else "BLOCK"
    return "PASS"


def build_provenance_summary(workdir: Path, metadata: JsonDict, readiness: JsonDict) -> JsonDict:
    section = readiness_section_status(readiness, "provenance")
    required_refs = {
        "logical_task_id": bool(metadata.get("logical_task_id") or metadata.get("task_id")),
        "task_family": bool(metadata.get("task_family")),
        "stage": bool(metadata.get("stage")),
        "parent_or_dependencies": bool(
            metadata.get("parent_workdir") or metadata.get("dependencies")
        ),
        "runbook": (workdir / "runbook.md").exists(),
    }
    missing = [key for key, present in required_refs.items() if not present]
    status = highest_audit_risk([str(section["status"]), "REVIEW" if missing else "PASS"])
    return {
        "status": status,
        "metadata_keys": sorted(str(key) for key in metadata),
        "required_refs": required_refs,
        "missing_refs": missing,
        "categories": {
            "missing_metadata": not bool(metadata),
            "missing_provenance": bool(missing),
            "scientific_blocker": False,
        },
    }


def preflight_acceptance_only_finding(finding: JsonDict) -> bool:
    check_id = str(finding.get("check_id") or finding.get("code") or "")
    section = str(finding.get("section") or "")
    if check_id.startswith("directory.missing_output."):
        return True
    if section in {"relax_acceptance", "static_acceptance"}:
        return True
    return check_id.startswith(
        (
            "relax.outcar_",
            "relax.required_accuracy",
            "relax.contcar_",
            "static.outcar_",
            "static.oszicar_",
            "static.required_output",
        )
    )


def filter_preflight_acceptance_only_findings(readiness: JsonDict) -> JsonDict:
    filtered = dict(readiness)
    findings = [
        finding
        for finding in readiness.get("findings") or []
        if isinstance(finding, dict) and not preflight_acceptance_only_finding(finding)
    ]
    filtered["findings"] = findings
    filtered["status"] = highest_audit_risk(
        [str(finding.get("risk") or "PASS") for finding in findings]
    )
    filtered["risk_level"] = filtered["status"]
    sections = {
        str(key): dict(value)
        for key, value in (readiness.get("sections") or {}).items()
        if isinstance(value, dict)
    }
    for section_id in ["relax_acceptance", "static_acceptance"]:
        if section_id in sections:
            sections[section_id] = {
                **sections[section_id],
                "status": "PASS",
                "finding_count": 0,
                "check_ids": [],
            }
    filtered["sections"] = sections
    return filtered


def collect_compute_audit_findings(
    readiness: JsonDict,
    dag: JsonDict,
    canonical: JsonDict,
    provenance: JsonDict,
) -> list[JsonDict]:
    findings = list(readiness.get("findings") or [])
    findings.extend(dag.get("findings") or [])
    findings.extend(canonical.get("findings") or [])
    if provenance["missing_refs"]:
        add_audit_finding(
            findings,
            "provenance",
            "missing_provenance.audit_missing_refs",
            "REVIEW",
            "metadata.json/runbook.md",
            provenance["missing_refs"],
            "logical task, family, stage, parent/dependencies, and runbook are recorded",
            "Compute task audit cannot fully explain lineage.",
        )
    for finding in findings:
        risk = str(finding.get("risk") or "")
        check_id = str(finding.get("check_id") or finding.get("code") or "")
        if risk in {"BLOCK", "FAIL"} and not check_id.startswith("missing_provenance."):
            finding["finding_class"] = "scientific_blocker"
        elif check_id.startswith("missing_provenance.") or "metadata" in check_id:
            finding["finding_class"] = (
                "missing_metadata" if "metadata" in check_id else "missing_provenance"
            )
    return findings


def normalize_compute_audit_findings(findings: list[JsonDict]) -> list[JsonDict]:
    normalized: list[JsonDict] = []
    for index, finding in enumerate(findings, start=1):
        row = dict(finding)
        category = str(row.get("category") or "compute_audit")
        fallback_code = f"{category}.finding_{index}"
        row["check_id"] = str(row.get("check_id") or row.get("code") or fallback_code)
        row["expected_rule"] = str(
            row.get("expected_rule") or row.get("expected") or "check passes"
        )
        row["actual_value"] = row.get("actual_value", row.get("actual", row.get("status")))
        row["evidence_file"] = str(
            row.get("evidence_file") or row.get("evidence") or "compute_audit"
        )
        row["impact"] = str(row.get("impact") or "Compute task audit requires review.")
        normalized.append(row)
    return normalized


def recommended_compute_audit_actions(
    sections: dict[str, JsonDict], findings: list[JsonDict], *, stage: str, family: str
) -> list[str]:
    actions = []
    for finding in findings:
        if finding.get("risk") in {"FAIL", "BLOCK"}:
            actions.append(f"{finding['check_id']}: {finding['expected_rule']}")
    if not actions and stage == "running":
        actions.append("monitor")
    if sections["cost_queue"].get("status") == "REVIEW":
        actions.append("cost_queue: review walltime/queue budget before submission")
    if not actions:
        actions.append("no blocking action from compute task audit")
    return actions[:8]
