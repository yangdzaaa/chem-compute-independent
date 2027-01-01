"""Existing VASPKIT and VTST preparation and analysis tool adapters."""
from __future__ import annotations

import hashlib
import json
import posixpath
import re
from pathlib import Path, PurePosixPath

from chem_compute_core.text_hygiene import write_text_lf
from chem_compute_vasp.vaspkit_runtime import (
    LOCAL_VASPKIT_ANALYSIS_INPUTS,
    LOCAL_VASPKIT_ANALYSIS_MAX_BYTES,
    LOCAL_VASPKIT_ANALYSIS_OUTPUTS,
    LOCAL_VASPKIT_FIXED_STRUCTURE,
    LOCAL_VASPKIT_STRUCTURE_INPUTS,
    LOCAL_VASPKIT_SUMMARY_TASKS,
    local_vaspkit_402_filenames,
    local_vaspkit_task_id,
)
from chem_mcp_shared import (
    REMOTE_PROJECT_ROOT,
    JsonDict,
    ToolSpec,
    remote_project_root_for_target,
    remote_read_path_blocker,
)
from mcp_execution_ports import remote_tail_file, run_remote_process
from mcp_loader import load_server_module as load_server_module
from mcp_operation_values import normalize_remote_target as normalize_remote_target
from mcp_operation_values import optional_string as optional_string
from mcp_operation_values import quote_linux as quote_linux
from mcp_support_catalog import vaspkit_vtst_tools as catalog_vaspkit_vtst_tools
from mcp_vaspkit_backend import run_backend_command_with_input
from mcp_vaspkit_parsing import parse_vaspkit_doscar, parse_vaspkit_eigenval, parse_vtst_neb
from mcp_vaspkit_profile import (
    _local_vaspkit_402_workdir_blocker,
    local_vaspkit_default_outputs,
    vaspkit_vtst_profile,
)


def vaspkit_vtst_tools() -> list[ToolSpec]:
    return catalog_vaspkit_vtst_tools({
        'vaspkit_band_postprocess': vaspkit_band_postprocess,
        'vaspkit_dos_postprocess': vaspkit_dos_postprocess,
        'vaspkit_generate_kpoints': vaspkit_generate_kpoints,
        'vaspkit_neb_postprocess': vaspkit_neb_postprocess,
        'vaspkit_run_command': vaspkit_run_command,
        'vaspkit_run_task': vaspkit_run_task,
        'vaspkit_vtst_profile': vaspkit_vtst_profile,
        'vtst_neb_check': vtst_neb_check,
        'vtst_neb_summarize': vtst_neb_summarize,
        'vtst_run_script': vtst_run_script,
    })


def vaspkit_run_task(arguments: JsonDict) -> JsonDict:
    task_lines = [str(line) for line in arguments["task_lines"]]
    if not task_lines:
        raise ValueError("task_lines must not be empty")
    expected_outputs = [str(path) for path in arguments.get("expected_outputs") or []]
    backend = str(arguments["backend"]).lower()
    task_id = next((line.strip() for line in task_lines if line.strip()), None)
    if backend == "local-wrapper":
        task_id = local_vaspkit_task_id([], "\n".join(task_lines)) or task_id
        if blocker := _local_vaspkit_402_workdir_blocker(
            backend=backend,
            task_id=task_id,
            task_lines=task_lines,
            workdir_value=arguments.get("workdir"),
        ):
            return blocker
    if arguments.get("verify_analysis"):
        if backend != "remote" or len(task_lines) != 1 or task_id not in LOCAL_VASPKIT_ANALYSIS_INPUTS:
            return {"status": "blocked", "blockers": ["remote_vaspkit_analysis_task_unsupported"]}
        return _run_verified_remote_vaspkit_analysis(task_id, arguments)
    direct_local_task = (
        backend == "local-wrapper"
        and task_id in {
            *LOCAL_VASPKIT_ANALYSIS_INPUTS,
            *LOCAL_VASPKIT_STRUCTURE_INPUTS,
            *LOCAL_VASPKIT_SUMMARY_TASKS,
        }
        and len(task_lines) == 1
    )
    if direct_local_task:
        args = ["-task", task_id]
        stdin_text = None
    else:
        args = []
        stdin_text = "\n".join(task_lines) + "\n"
    if backend == "local-wrapper":
        expected_outputs = local_vaspkit_default_outputs(
            task_id,
            expected_outputs,
            workdir=optional_string(arguments.get("workdir")),
            stdin_text=stdin_text,
        )
    result = run_backend_command_with_input(
        backend=backend,
        executable="vaspkit",
        args=args,
        stdin_text=stdin_text,
        workdir=optional_string(arguments.get("workdir")),
        target=optional_string(arguments.get("target")),
        timeout_seconds=int(arguments.get("timeout_seconds") or 600),
        expected_outputs=expected_outputs,
        tool_id="vaspkit",
        tty=bool(arguments.get("tty")),
    )
    result = verify_local_vaspkit_preparation(task_id, arguments, result)
    if backend == "local-wrapper" and task_id == "104" and result.get("status") == "completed":
        result = verify_local_vaspkit_potcar(result, arguments)
    return _verify_vaspkit_generated_kpoints(arguments, result)


def _run_verified_remote_vaspkit_analysis(task_id: str, arguments: JsonDict) -> JsonDict:
    from vaspkit_remote import analysis_script

    target = normalize_remote_target(optional_string(arguments.get("target")))
    configured_root, root_error = remote_project_root_for_target(target, fallback_root=REMOTE_PROJECT_ROOT)
    root = optional_string(arguments.get("remote_root")) or configured_root
    workdir = optional_string(arguments.get("workdir"))
    if not root or not workdir:
        return {
            "status": "blocked",
            "blockers": [root_error or "vaspkit_remote_workdir_and_root_required"],
        }
    blocker = remote_read_path_blocker(workdir, remote_root=root)
    if blocker or posixpath.normpath(workdir) == posixpath.normpath(root):
        return {"status": "blocked", "blockers": [blocker or "vaspkit_remote_workdir_required"]}
    timeout = int(arguments.get("timeout_seconds") or 600)
    inputs = list(LOCAL_VASPKIT_ANALYSIS_INPUTS[task_id])
    if task_id == "116":
        # The remote reader binds PROCAR on explicit demand from the binary.
        inputs.remove("PROCAR")
    script = analysis_script(
        root=posixpath.normpath(root), workdir=posixpath.normpath(workdir), task=task_id,
        inputs=inputs, outputs=list(LOCAL_VASPKIT_ANALYSIS_OUTPUTS.get(task_id, ())),
        timeout=timeout,
        analysis_dir=arguments.get("analysis_dir") or str(PurePosixPath(root) / "analyses" / f"{PurePosixPath(workdir).name}_vaspkit_{task_id}_01"),
    )
    transport = run_remote_process(
        target=target, remote_command="bash -lc " + quote_linux(script),
        timeout_seconds=timeout + 10, expected_outputs=[], tool_id="vaspkit",
        side_effect_level="P4_remote_write",
    )
    try:
        result = json.loads(str(transport.get("stdout") or ""))
    except ValueError:
        result = None
    transport_info = {
        key: transport[key]
        for key in ("target", "execution_location", "transport", "transport_receipt", "duration_seconds")
        if key in transport
    }
    if transport.get("status") != "completed" or not isinstance(result, dict) or result.get("status") not in {"completed", "failed"}:
        result = {
            "status": "failed",
            "blockers": [transport.get("failure_class") or "remote_vaspkit_analysis_receipt_invalid"],
            "artifacts": [],
        }
    if ("PROCAR" in result.get("input_identity", {})
            or "vaspkit_procar_required" in result.get("blockers", [])) and "PROCAR" not in inputs:
        inputs.append("PROCAR")
    return {
        **transport_info,
        **result,
        "task_id": task_id, "workdir": workdir, "required_inputs": inputs,
        "execution_performed": transport.get("exit_code") is not None or transport.get("failure_class") == "timeout",
    }


def verify_local_vaspkit_preparation(
    task_id: str | None, arguments: JsonDict, result: JsonDict
) -> JsonDict:
    if (
        str(arguments.get("backend") or "").lower() != "local-wrapper"
        or task_id not in {"101", "102", "402"}
        or result.get("status") != "completed"
    ):
        return result
    output_name = {"101": "INCAR", "102": "KPOINTS", "402": LOCAL_VASPKIT_FIXED_STRUCTURE}[task_id]
    source_name = "POSCAR"
    if task_id == "402":
        menu_lines = arguments.get("task_lines") or arguments.get("stdin_lines") or []
        filenames = local_vaspkit_402_filenames("\n".join(str(line) for line in menu_lines))
        if filenames is not None:
            source_name, output_name = filenames
    path = Path(str(arguments.get("workdir") or "")) / output_name
    try:
        raw = path.read_bytes()
        if not raw or len(raw) > LOCAL_VASPKIT_ANALYSIS_MAX_BYTES:
            raise ValueError("vaspkit_output_empty_or_oversized")
        if task_id == "402":
            from servers.structure import parse_poscar
            from servers.vasp import poscar_geometry_matches

            source = parse_poscar(path.parent / source_name)
            candidate = parse_poscar(path)
            if not poscar_geometry_matches(source, candidate):
                raise ValueError("vaspkit_constraint_geometry_changed")
            flags = candidate["selective_flags"]
            if not candidate["selective_dynamics"] or not any(not all(row) for row in flags):
                raise ValueError("vaspkit_no_fixed_atoms_in_readback")
            if source["selective_dynamics"] and any(
                not before and after
                for old_row, new_row in zip(source["selective_flags"], flags, strict=True)
                for before, after in zip(old_row, new_row, strict=True)
            ):
                raise ValueError("vaspkit_existing_constraint_cleared")
            result["vaspkit_output_verification"] = {
                "status": "observed", "output": output_name,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "fixed_atom_count": sum(not all(row) for row in flags),
            }
            return result
        if task_id == "101":
            from servers.vasp import parse_incar_text

            settings = parse_incar_text(raw.decode("utf-8"))
            if not settings:
                raise ValueError("vaspkit_incar_output_not_parseable")
            result["vaspkit_output_verification"] = {
                "status": "verified",
                "output": output_name,
                "active_tag_count": len(settings),
            }
            return result
        lines = raw.decode("utf-8").splitlines()
        if len(lines) < 5:
            raise ValueError("vaspkit_kpoints_output_not_parseable")
        scheme = "Gamma" if lines[2].strip().lower().startswith("g") else "Monkhorst-Pack"
        from servers.vasp import _vaspkit_grid_mesh

        mesh = _vaspkit_grid_mesh(raw, scheme)
        if not mesh:
            raise ValueError("vaspkit_kpoints_output_not_parseable")
        result["vaspkit_output_verification"] = {
            "status": "verified",
            "output": output_name,
            "centering": scheme,
            "mesh": mesh,
            "shift": [0.0, 0.0, 0.0],
        }
        return result
    except (OSError, UnicodeError, ValueError) as exc:
        return {
            **result,
            "status": "failed",
            "blockers": [str(exc)],
            "vaspkit_output_verification": {"status": "failed", "output": output_name},
        }


def verify_local_vaspkit_potcar(result: JsonDict, arguments: JsonDict) -> JsonDict:
    from servers.structure import parse_poscar
    from servers.vasp import parse_potcar_metadata_bytes

    workdir = Path(str(arguments.get("workdir") or "")).expanduser()
    poscar_path = workdir / "POSCAR"
    potcar_path = workdir / "POTCAR"
    try:
        if (
            not workdir.is_absolute()
            or not poscar_path.is_file()
            or not potcar_path.is_file()
            or potcar_path.is_symlink()
            or potcar_path.stat().st_size > LOCAL_VASPKIT_ANALYSIS_MAX_BYTES
        ):
            raise ValueError("vaspkit_potcar_readback_unavailable")
        structure = parse_poscar(poscar_path)
        metadata = parse_potcar_metadata_bytes(potcar_path.read_bytes())
    except (OSError, ValueError) as exc:
        return {
            **result,
            "status": "failed",
            "blockers": [str(exc) if str(exc).startswith("vaspkit_") else "vaspkit_potcar_readback_invalid"],
        }
    expected_symbols = structure.get("symbols") or []
    if (
        metadata.get("symbols") != expected_symbols
        or metadata.get("dataset_end_count") != len(expected_symbols)
        or not metadata.get("potential_family")
    ):
        return {
            **result,
            "status": "failed",
            "blockers": ["vaspkit_potcar_element_order_or_metadata_mismatch"],
        }
    result["potcar_readback"] = {
        "status": "verified",
        "symbols": metadata["symbols"],
        "dataset_end_count": metadata["dataset_end_count"],
        "potential_family": metadata["potential_family"],
        "potential_mapping": metadata["potential_mapping"],
        "byte_size": metadata["byte_size"],
        "sha256": metadata["sha256"],
        "content_redacted": True,
    }
    return result


def vaspkit_run_command(arguments: JsonDict) -> JsonDict:
    stdin_lines = [str(line) for line in arguments.get("stdin_lines") or []]
    executable = str(arguments.get("executable") or "vaspkit")
    args = [str(arg) for arg in arguments.get("args") or []]
    expected_outputs = [str(path) for path in arguments.get("expected_outputs") or []]
    task_id = None
    if str(arguments["backend"]).lower() == "local-wrapper" and Path(executable).name == "vaspkit":
        task_id = local_vaspkit_task_id(args, "\n".join(stdin_lines) if stdin_lines else None)
        if blocker := _local_vaspkit_402_workdir_blocker(
            backend="local-wrapper",
            task_id=task_id,
            task_lines=stdin_lines,
            workdir_value=arguments.get("workdir"),
        ):
            return blocker
        expected_outputs = local_vaspkit_default_outputs(
            task_id,
            expected_outputs,
            workdir=optional_string(arguments.get("workdir")),
            stdin_text="\n".join(stdin_lines),
        )
    result = run_backend_command_with_input(
        backend=str(arguments["backend"]),
        executable=executable,
        args=args,
        stdin_text=("\n".join(stdin_lines) + "\n") if stdin_lines else None,
        workdir=optional_string(arguments.get("workdir")),
        target=optional_string(arguments.get("target")),
        timeout_seconds=int(arguments.get("timeout_seconds") or 600),
        expected_outputs=expected_outputs,
        tool_id="vaspkit" if str(arguments["backend"]).lower() == "local-wrapper" else Path(executable).name,
        tty=bool(arguments.get("tty")),
    )
    result = verify_local_vaspkit_preparation(task_id, arguments, result)
    if task_id == "104" and result.get("status") == "completed":
        result = verify_local_vaspkit_potcar(result, arguments)
    return _verify_vaspkit_generated_kpoints(arguments, result)


def _verify_vaspkit_generated_kpoints(arguments: JsonDict, result: JsonDict) -> JsonDict:
    expected = arguments.get("expected_kpoints")
    if expected is None or result.get("status") != "completed":
        return result
    try:
        if str(arguments.get("backend")).lower() == "local-wrapper":
            path = Path(str(arguments.get("workdir"))) / "KPOINTS"
            if path.stat().st_size > 65536:
                raise ValueError("kpoints_output_too_large")
            content = path.read_text(encoding="utf-8")
        elif str(arguments.get("backend")).lower() == "remote":
            observation = remote_tail_file({
                "target": arguments.get("target"),
                "path": posixpath.join(str(arguments.get("workdir")), "KPOINTS"), "lines": 7,
            })
            if observation.get("status") != "completed" or observation.get("stdout_truncated"):
                raise ValueError("kpoints_readback_unavailable")
            content = str(observation.get("stdout") or "")
        else:
            raise ValueError("kpoints_readback_unavailable")
        verification = load_server_module("vasp").verify_kpoints_expectation(
            content, expected, provider="vaspkit"
        )
    except (OSError, ValueError) as exc:
        verification = {"status": "failed", "provider": "vaspkit", "blockers": [str(exc)]}
    result["kpoints_verification"] = verification
    if verification["status"] != "ok":
        result.update(status="failed", blockers=[*(result.get("blockers") or []), *verification["blockers"]])
    return result


def vtst_run_script(arguments: JsonDict) -> JsonDict:
    script_name = str(arguments["script_name"])
    allowed = {
        "nebmake.pl",
        "nebef.pl",
        "nebbarrier.pl",
        "nebmovie.pl",
        "nebconverge.pl",
        "chgsum.pl",
        "vfin.pl",
    }
    if script_name not in allowed:
        raise ValueError(f"unsupported VTST script: {script_name}")
    return run_backend_command_with_input(
        backend=str(arguments["backend"]),
        executable=script_name,
        args=[str(arg) for arg in arguments.get("args") or []],
        stdin_text=None,
        workdir=optional_string(arguments.get("workdir")),
        target=optional_string(arguments.get("target")),
        timeout_seconds=int(arguments.get("timeout_seconds") or 600),
        expected_outputs=[str(path) for path in arguments.get("expected_outputs") or []],
        tool_id=script_name,
    )


def vaspkit_generate_kpoints(arguments: JsonDict) -> JsonDict:
    from chem_compute_vasp.calculation_analysis import incar_values
    from chem_compute_vasp.periodic_sampling import planned_kspacing_review
    from servers.vasp_campaign_classification import read_campaign_input_text
    from servers.vasp_input_checks import vasp_kpoints_plan

    workdir = Path(str(arguments["workdir"])).resolve()
    plan = vasp_kpoints_plan({**arguments, "strategy": arguments["mode"]})
    if plan["status"] != "ok":
        return {**plan, "written": False}
    content = plan["content"]
    # Adding KPOINTS can disable a spacing already set by the user's INCAR.
    incar = workdir / "INCAR"
    try:
        if incar.is_symlink():
            raise ValueError("incar_link")
        text = read_campaign_input_text(incar) or ""
    except ValueError:
        return {"status": "invalid", "written": False, "content": None,
                "problems": ["cannot_review_existing_incar"]}
    tags = incar_values(re.sub(r"\\[ \t]*\r?\n", " ", text))
    sampling = planned_kspacing_review(tags, plan)
    path = workdir / "KPOINTS"
    if bool(arguments.get("write")):
        workdir.mkdir(parents=True, exist_ok=True)
        write_text_lf(path, content)
    return {
        "status": "ok",
        "workdir": str(workdir),
        "mode": plan["strategy"],
        "provider": "builtin",
        "mesh": plan["mesh"],
        "shift": plan["shift"],
        **({"sampling_review": sampling, "warnings": [sampling["code"]]} if sampling else {}),
        "path": str(path),
        "written": bool(arguments.get("write")),
        "content": content,
    }


def vaspkit_dos_postprocess(arguments: JsonDict) -> JsonDict:
    workdir = Path(str(arguments["workdir"])).resolve()
    summary = parse_vaspkit_doscar(workdir / "DOSCAR")
    return {
        "status": "missing_input" if not summary["exists"] else (
            "ok" if summary["total_dos_complete"] else "partial"
        ),
        "workdir": str(workdir),
        "summary": summary,
        "planned_tools": ["vaspkit DOS menu"],
    }


def vaspkit_band_postprocess(arguments: JsonDict) -> JsonDict:
    workdir = Path(str(arguments["workdir"])).resolve()
    summary = parse_vaspkit_eigenval(workdir / "EIGENVAL")
    procar_exists = (workdir / "PROCAR").exists()
    return {
        "status": "missing_input" if not summary["exists"] else (
            "ok" if summary["band_table_complete"] else "partial"
        ),
        "workdir": str(workdir),
        "summary": summary,
        "procar_exists": procar_exists,
        "planned_tools": ["vaspkit band menu"],
    }


def vaspkit_neb_postprocess(arguments: JsonDict) -> JsonDict:
    workdir = Path(str(arguments["workdir"])).resolve()
    neb = parse_vtst_neb(workdir)
    return {
        "status": _neb_profile_status(neb),
        **neb,
        "planned_tools": ["nebresults.pl", "nebbarrier.pl", "vaspkit NEB menu"],
    }


def vtst_neb_check(arguments: JsonDict) -> JsonDict:
    workdir = Path(str(arguments["workdir"])).resolve()
    neb = parse_vtst_neb(workdir)
    blockers = []
    if neb["image_count"] < 3:
        blockers.append("neb_requires_at_least_three_images")
    blockers.extend(
        reason for reason in neb["parser_blockers"]
        if neb["neb_dat"]["exists"] or reason.startswith(("neb_image_", "neb_incar_"))
    )
    blockers.extend(neb["current_output_review"]["conflicts"])
    for image in neb["images"]:
        if not image["has_poscar"]:
            blockers.append(f"image_{image['image']}_missing_poscar")
        if not image["has_outcar"]:
            blockers.append(f"image_{image['image']}_missing_outcar")
    return {
        "status": "ok" if not blockers else "needs_attention",
        "workdir": str(workdir),
        "blockers": blockers,
        "details": neb,
    }


def vtst_neb_summarize(arguments: JsonDict) -> JsonDict:
    workdir = Path(str(arguments["workdir"])).resolve()
    neb = parse_vtst_neb(workdir)
    if arguments.get("write") is True and neb["neb_dat"]["exists"] and not neb["parser_blockers"]:
        from chem_compute_vasp.neb_export import report_files
        from servers.vasp_charge_post import publish_new_vasp_bundle

        destination = workdir / "neb-report"
        try:
            if destination.exists() or destination.is_symlink():
                raise FileExistsError()
            files = report_files(neb)
            publish_new_vasp_bundle(destination, {".": files})
        except ImportError:
            return {"status": "blocked", **neb, "blockers": ["visualization_dependencies_required"]}
        except (OSError, ValueError) as exc:
            return {"status": "blocked", **neb, "blockers": [
                "neb_report_exists" if isinstance(exc, FileExistsError) else "report_failed:" + type(exc).__name__
            ]}
        neb["exports"] = {name: {"path": str(destination / name), "sha256": hashlib.sha256(raw).hexdigest()}
                          for name, raw in files.items()}
    return {"status": _neb_profile_status(neb), **neb}


def _neb_profile_status(neb: JsonDict) -> str:
    if not neb["neb_dat"]["exists"]:
        return "missing_input"
    return "partial" if neb["parser_blockers"] or neb["current_output_review"]["conflicts"] else "ok"
