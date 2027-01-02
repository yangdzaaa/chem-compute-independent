"""Project analysis selection and verified MD result handoff; host owns task recording."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

from chem_compute_core.execution_mode import (
    ExecutionMode,
    active_execution_mode,
    configured_execution_mode,
    normalize_execution_mode,
)
from chem_compute_md.msd_profile import GromacsMsdParameters
from chem_mcp_shared import JsonDict
from mcp_gaussian_analysis import _project_facade_gaussian_analyze
from mcp_md_collection import _project_facade_collect_gromacs_artifacts
from mcp_operation_values import optional_string as optional_string
from mcp_profiles import PROJECT_FACADE_CONTRACT_VERSION as PROJECT_FACADE_CONTRACT_VERSION
from mcp_project_context import (
    _project_facade_compose_arguments as _project_facade_compose_arguments,
)
from mcp_project_context import _project_facade_project_and_task as _project_facade_project_and_task
from mcp_project_context import _project_facade_projection as _project_facade_projection
from mcp_project_context import (
    _project_facade_remote_lease_block as _project_facade_remote_lease_block,
)
from mcp_project_context import (
    _project_facade_resolve_local_path as _project_facade_resolve_local_path,
)
from mcp_project_context import _project_facade_result_payload as _project_facade_result_payload
from mcp_project_context import normalize_engine_name as normalize_engine_name
from mcp_vasp_analysis import _project_facade_vasp_analyze
from servers.authorization import issue_project_operation_ticket as issue_project_operation_ticket
from servers.authorization import validate_project_lease_scope


def _analyze_orca_output(
    arguments: JsonDict, *, project_root: Path, task_id: str, workdir: Path,
    backend: str, execute_requested: bool,
) -> JsonDict:
    """Inspect an imported ORCA output without inferring a prepared input or job."""
    from chem_compute_orca.scientific_reader import VERSION, read_scientific
    from output_identity import verified_output_snapshot

    def receipt(status: str, *blockers: str, **extra: object) -> JsonDict:
        return _project_facade_projection(
            action="analyze", project_root=project_root, task_id=task_id, workdir=workdir,
            engine="orca", backend=backend, execute_requested=execute_requested,
            execution_allowed=not blockers,
            delegated={"status": status, "blockers": list(blockers), "execution_performed": status == "ok"},
            extra=extra,
        )

    if backend != "local" or arguments.get("remote_workdir"):
        return receipt("blocked", "orca_existing_output_local_only")
    if arguments.get("analysis_kind") not in (None, "log", "output") or any(
        arguments.get(key) for key in ("parser", "vasp_output_dir", "gaussian_log_name", "artifact_names")
    ):
        return receipt("blocked", "orca_local_summary_required")
    nested = arguments.get("analyze_arguments") or {}
    if not isinstance(nested, dict) or any(
        key not in {"log_path", "engine", "backend", "analysis_kind"} or arguments.get(key) != value
        for key, value in nested.items()
    ):
        return receipt("blocked", "orca_analysis_argument_conflict")
    path, problem = _project_facade_resolve_local_path(
        arguments.get("log_path"), project_root=project_root, field="log_path"
    )
    if problem:
        return receipt("blocked", *problem["blockers"])
    if path is None or not path.is_file():
        return receipt("blocked", "orca_log_path_required")
    if not execute_requested:
        return receipt("planned")

    def safe_code(exc: ValueError | OSError) -> str:
        code = str(exc)
        return code if re.fullmatch(
            r"(?:orca_|output_)[a-z0-9_]+|ambiguous_restart_after_termination", code
        ) else "orca_summary_unavailable"

    problem_code = "orca_summary_unavailable"
    row: object = None
    try:
        with verified_output_snapshot([path]) as snapshot:
            raw = (snapshot.directory / path.name).read_bytes()
            try:
                row = read_scientific(path.name, raw, summary_level="FINAL", summary_evidence=True)
            except ValueError as exc:
                # Finish the snapshot's post-parse source verification before
                # offering a file-level review. Never bind an unparsed task.
                problem_code = safe_code(exc)
    except (ValueError, OSError) as exc:
        return receipt("blocked", safe_code(exc))
    if not isinstance(row, dict):
        source = dict(
            path=path.relative_to(project_root).as_posix(), engine="orca", level="FINAL",
            expected_sha256=snapshot.identity[path.name]["sha256"],
        )
        return receipt(
            "blocked", problem_code, review_scope="verified_file_not_task_result",
            diagnostic_request=dict(operation="output_summaries", parameters=dict(sources=[source], detail="compact")),
        )
    evidence = row["evidence"]
    return receipt(
        "ok", output_identity=snapshot.identity, output_origin=snapshot.origin,
        parser_contract=VERSION, parser_parameters={"level": "FINAL", "include_evidence": True},
        source_mode="real.local", output_collected=True, output_parsed=True, integrity_passed=True,
        analysis_result={
            "analysis_kind": arguments.get("analysis_kind") or "log",
            "source_project_path": path.relative_to(project_root).as_posix(),
            "normal_termination": True, "segment": row["segment"],
            "energy_hartree": row["energy_hartree"], "energy_selection": row["energy_selection"],
            "thermochemistry": evidence["thermochemistry"], "vibrations": evidence["vibrations"],
            "imaginary_frequency_count": row.get("imaginary_count"),
        },
    )


def _reported_process_time(source: Path, raw: bytes, expected_sha256: str) -> float | None:
    """A caller-supplied local process receipt, not authenticated scheduler usage."""
    from chem_compute_ops.remote_artifact_manifest import _reject_constant, _unique_object

    try:
        record = json.loads(source.read_bytes(), object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as exc:
        raise ValueError("pyscf_process_receipt_invalid") from exc
    if (not isinstance(record, dict) or record.get("tool_id") != "python"
            or record.get("execution_location") != "local_process" or record.get("transport") != "local_subprocess"
            or record.get("status") != "completed" or type(record.get("exit_code")) is not int
            or record["exit_code"] != 0 or record.get("stdout_truncated") is not False
            or record.get("stdout_sha256") != expected_sha256 or record.get("stdout_bytes_seen") != len(raw)
            or not isinstance(record.get("stdout"), str) or record["stdout"].encode() != raw):
        raise ValueError("pyscf_process_receipt_mismatch")
    seconds = record.get("duration_seconds")
    if seconds is not None and (type(seconds) not in (int, float) or not 0 <= seconds < math.inf):
        raise ValueError("pyscf_process_duration_invalid")
    return seconds


def _import_pyscf_observation(
    arguments: JsonDict, *, project_root: Path, task_id: str, workdir: Path,
    backend: str, execute_requested: bool,
) -> JsonDict:
    """Record one externally run SCF observation, never a project launch."""
    from chem_compute_campaign.external_observation import OutputFile, fragment_hash, observe
    from output_identity import verified_output_snapshot

    def receipt(status: str, *blockers: str, **extra: object) -> JsonDict:
        return _project_facade_projection(
            action="analyze", project_root=project_root, task_id=task_id, workdir=workdir,
            engine="pyscf", backend=backend, execute_requested=execute_requested,
            execution_allowed=not blockers,
            delegated={"status": status, "blockers": list(blockers), "execution_performed": status == "ok"},
            extra=extra,
        )

    if (backend != "local" or arguments.get("analysis_kind") not in (None, "log")
            or any(arguments.get(k) for k in ("remote_workdir", "parser", "vasp_output_dir",
                                              "gaussian_log_name", "artifact_names"))):
        return receipt("blocked", "pyscf_existing_local_log_required")
    path, problem = _project_facade_resolve_local_path(
        arguments.get("log_path"), project_root=project_root, field="log_path"
    )
    if problem:
        return receipt("blocked", *problem["blockers"])
    if path is None or not path.is_file():
        return receipt("blocked", "pyscf_log_path_required")
    opts = arguments.get("analyze_arguments") or {}
    if (set(opts) - {"process_receipt_path"} != {"expected_sha256", "exit_code", "pyscf_fragment"}
            or not re.fullmatch("[a-f0-9]{64}", str(opts["expected_sha256"]))
            or type(opts["exit_code"]) is not int or opts["exit_code"] != 0):
        return receipt("blocked", "pyscf_pinned_successful_log_required")
    fragment = opts["pyscf_fragment"]
    if (not isinstance(fragment, dict) or set(fragment) != {"atom", "unit", "charge", "spin"}
            or fragment["unit"] != "Angstrom" or type(fragment["charge"]) is not int
            or type(fragment["spin"]) is not int or not isinstance(fragment["atom"], list)
            or not fragment["atom"] or not all(
                isinstance(row, list) and len(row) == 2 and isinstance(row[0], str)
                and isinstance(row[1], list) and len(row[1]) == 3
                and all(type(v) in (int, float) and abs(v) < math.inf for v in row[1])
                for row in fragment["atom"])):
        return receipt("blocked", "pyscf_fragment_invalid")
    process = None
    if "process_receipt_path" in opts:
        if not isinstance(opts["process_receipt_path"], str):
            return receipt("blocked", "pyscf_process_receipt_path_invalid")
        process, problem = _project_facade_resolve_local_path(
            opts["process_receipt_path"], project_root=project_root, field="process_receipt_path"
        )
        if problem:
            return receipt("blocked", *problem["blockers"])
        if process is None or not process.is_file() or process.name == path.name:
            return receipt("blocked", "pyscf_process_receipt_path_invalid")
    if not execute_requested:
        return receipt("planned", next_step="仅检查导入参数。execute=true 核对外部日志并登记观察, 不运行 PySCF。")
    digest = fragment_hash(fragment)
    try:
        files = [path, process] if process else [path]
        with verified_output_snapshot(files, max_total_bytes=16 * 1024 * 1024) as snapshot:
            source = snapshot.directory / path.name
            if snapshot.identity.get(path.name, {}).get("sha256") != opts["expected_sha256"]:
                raise ValueError("pyscf_output_changed")
            raw = source.read_bytes()
            duration = None
            inputs = {}
            if process:
                if process.name not in snapshot.identity:
                    raise ValueError("pyscf_process_receipt_missing")
                duration = _reported_process_time(snapshot.directory / process.name, raw, opts["expected_sha256"])
                inputs[process.name] = snapshot.identity[process.name]
            versions = re.findall(rb"^PySCF version ([0-9.]+)\s*$", raw, re.M)
            if len(versions) != 1 or b"SCF not converged" in raw:
                raise ValueError("pyscf_single_record_required")
            file = OutputFile(path=str(source), sha256=opts["expected_sha256"],
                              fragment_sha256=digest, exit_code=opts["exit_code"])
            row = observe({"pyscf": file}, {"pyscf": digest}, len(fragment["atom"]), pyscf_fragment=fragment)["pyscf"]
            if (row["printed_input_check"] != "matched"
                    or not {"method", "basis"} <= row["printed_model"].keys()):
                raise ValueError("pyscf_printed_input_required")
    except (ValueError, OSError) as exc:
        code = str(exc)
        return receipt("blocked", code if re.fullmatch(
            r"(?:pyscf_|output_)[a-z0-9_]+|missing_or_ambiguous_termination|unique_finite_energy_required", code
        ) else "pyscf_observation_unavailable")
    return receipt(
        "ok", output_identity={path.name: snapshot.identity[path.name]}, output_origin=snapshot.origin,
        analysis_input_identity=inputs,
        next_step="这是导入的外部 SCF 观察, 不是项目启动的计算或已验收结果。用 chem_compute_project_tasks 复查。",
        parser_contract="pyscf.external_observation.v1", parser_parameters={"fragment_sha256": digest},
        source_mode="real.local", output_collected=True, output_parsed=True, integrity_passed=True,
        analysis_result={
            "analysis_kind": "log", "source_project_path": path.relative_to(project_root).as_posix(),
            "energy_hartree": row["source_value"], "energy_scope": "external_converged_scf",
            "pyscf_version": versions[0].decode(), "printed_input_check": row["printed_input_check"],
            "printed_model": row["printed_model"], "pyscf_fragment": fragment,
            "reported_process_wall_seconds": duration,
            "reported_exit_code": opts["exit_code"], "scientific_qualification": False,
        },
    )


def _infer_analyze_backend(arguments: JsonDict, engine: str | None) -> str:
    """Default to local analysis when the caller points at existing local output.

    Without this, "analyze my existing VASP/Gaussian output" silently fell back
    to the remote backend and blocked on ``remote_workdir_required``.
    An explicit ``backend`` or any ``remote_workdir`` keeps the remote default.
    """

    if optional_string(arguments.get("remote_workdir")):
        return "remote"
    if engine in {"orca", "pyscf"}:
        return "local"
    if engine == "vasp":
        output_dir = optional_string(arguments.get("vasp_output_dir"))
        if output_dir and Path(output_dir).expanduser().is_dir():
            return "local"
    if engine == "gaussian":
        log_path = optional_string(arguments.get("log_path"))
        if log_path and Path(log_path).expanduser().is_file():
            return "local"
    return "remote"


def chem_compute_project_analyze(arguments: JsonDict, *, engine_call, native_application, delegate, checksum_tool, download, resolve_source) -> JsonDict:
    """Analyze MD and quantum results, locally or from the project cluster."""

    if shared := native_application("analyze", arguments):
        return shared

    project_root, task_id, workdir, error = _project_facade_project_and_task(arguments)
    engine = normalize_engine_name(arguments.get("engine"))
    backend = optional_string(arguments.get("backend")) or _infer_analyze_backend(arguments, engine)
    execute_requested = arguments.get("execute") is True
    if error is not None or project_root is None or task_id is None or workdir is None:
        return {
            "contract_version": PROJECT_FACADE_CONTRACT_VERSION,
            "action": "analyze",
            "engine": engine,
            **(error or {"status": "blocked", "blockers": ["project_context_invalid"]}),
            "execution_allowed": False,
            "execute_requested": execute_requested,
            "quality_status": "not_evaluated",
            "scientific_warnings": [],
            "evidence_level": "none",
            "can_promote_to_success": False,
        }
    if arguments.get("parse") is True:
        blockers = []
        if engine not in {"vasp", "gaussian"} or backend == "local":
            blockers.append("collect_parse_requires_remote_vasp_or_gaussian")
        if any(
            arguments.get(key) is not None
            for key in (
                "collector", "submission_output", "source_attestation", "collect_arguments",
                "manifest_path",
            )
        ):
            blockers.append("collect_parse_requires_standard_collection")
        if engine == "gaussian":
            if arguments.get("analysis_kind") not in {None, "log"}:
                blockers.append("collect_parse_gaussian_analysis_kind_must_be_log")
            names = arguments.get("artifact_names")
            if names:
                log_name = arguments.get("gaussian_log_name")
                if len(names) != 1 or (log_name is not None and log_name != names[0]):
                    blockers.append("collect_parse_requires_one_gaussian_log")
                else:
                    arguments = {**arguments, "gaussian_log_name": names[0]}
        if blockers:
            return _project_facade_projection(
                action="analyze",
                project_root=project_root,
                task_id=task_id,
                engine=engine,
                workdir=workdir,
                backend=backend,
                delegated={"status": "blocked", "blockers": blockers},
                execution_allowed=False,
                execute_requested=execute_requested,
            )
    require_authenticated_source = arguments.get("require_authenticated_source", False)
    if type(require_authenticated_source) is not bool:
        return _project_facade_projection(
            action="analyze",
            project_root=project_root,
            task_id=task_id,
            engine=engine,
            workdir=workdir,
            backend=backend,
            delegated={
                "status": "blocked",
                "blockers": ["authenticated_source_requirement_invalid"],
            },
            execution_allowed=False,
            execute_requested=execute_requested,
        )
    if require_authenticated_source:
        collection_origin = "local_import" if backend == "local" else "generic_remote_transfer"
        return _project_facade_projection(
            action="analyze",
            project_root=project_root,
            task_id=task_id,
            engine=engine,
            workdir=workdir,
            backend=backend,
            delegated={
                "status": "blocked",
                "blockers": ["authenticated_source_required_for_project_collection"],
                "collection_origin": collection_origin,
                "source_issuance_authenticated": False,
            },
            execution_allowed=False,
            execute_requested=execute_requested,
            extra={
                "details": {
                    "collection": {
                        "collection_origin": collection_origin,
                        "source_issuance_authenticated": False,
                    }
                }
            },
        )
    if engine == "pyscf":
        return _import_pyscf_observation(arguments, project_root=project_root, task_id=task_id,
                                         workdir=workdir, backend=backend, execute_requested=execute_requested)
    if engine == "orca":
        return _analyze_orca_output(arguments, project_root=project_root, task_id=task_id,
                                    workdir=workdir, backend=backend, execute_requested=execute_requested)
    if engine == "gaussian":
        return _project_facade_gaussian_analyze(
            arguments,
            project_root=project_root,
            task_id=task_id,
            workdir=workdir,
            backend=backend,
            execute_requested=execute_requested,
        delegate=delegate, checksum_tool=checksum_tool, download=download, resolve_source=resolve_source)
    if engine == "vasp":
        return _project_facade_vasp_analyze(
            arguments,
            project_root=project_root,
            task_id=task_id,
            workdir=workdir,
            backend=backend,
            execute_requested=execute_requested,
        delegate=delegate, checksum_tool=checksum_tool, download=download, resolve_source=resolve_source)
    if engine != "md":
        return _project_facade_projection(
            action="analyze",
            project_root=project_root,
            task_id=task_id,
            engine=engine,
            workdir=workdir,
            backend=backend,
            delegated={
                "status": "blocked",
                "blockers": ["md_analysis_engine_required"],
            },
            execution_allowed=False,
            execute_requested=execute_requested,
        )
    return _analyze_gromacs_outputs(arguments=arguments, project_root=project_root, task_id=task_id, engine=engine, workdir=workdir, backend=backend, execute_requested=execute_requested, engine_call=engine_call, checksum_tool=checksum_tool, download=download, delegate=delegate)


def _msd_plot(plot: JsonDict, selection: str, fit: JsonDict) -> tuple[JsonDict, JsonDict]:
    """Keep verified raw series when the declared MSD profile cannot be applied."""
    labels = {axis: plot[f"{axis}_axis_label"] for axis in ("x", "y")}
    # The parser checks the original XVG headers, before display labels are
    # shortened. Only the project has the requested GROMACS group as well.
    reason = fit.get("reason")
    if len(plot["series"]) != 1:
        reason = "xvg_msd_single_group_required"
    else:
        legend = plot["series"][0]["label"]
        for group in re.findall(r"\bD\[([^\]]+)\]\s*=", legend, re.I):
            group = group.strip()
            if (group.isdecimal() == selection.strip().isdecimal()
                    and group.casefold() != selection.strip().casefold()):
                reason = "xvg_msd_group_conflict"
    if (str(reason).startswith("xvg_") or reason in {
            "time_not_strictly_increasing", "invalid_msd_values", "expected_single_static_atom_group"
    }):
        diagnostic = {k: fit[k] for k in (
            "profile_id", "parameters", "qualification", "limitations", "source_sha256",
            "sample_count", "native_fit", "header_evidence", "software_versions",
        ) if k in fit}
        diagnostic.update(status="unavailable", reason=reason or "msd_fit_unavailable")
        return {**plot, "raw_axis_labels": labels, "raw_only": True}, diagnostic
    return {**plot, "raw_axis_labels": labels, "raw_legend": legend,
            "x_axis_label": "时间间隔 (ps)", "y_axis_label": "MSD (nm²)",
            "series": [{**plot["series"][0], "label": selection}]}, fit


def _project_facade_gromacs_plot_result(
    analysis_result: object, *, collection: JsonDict
) -> JsonDict:
    """Parse only verified collected XVG bytes; a bad binding yields no numeric data."""
    from chem_compute_core.contracts import ArtifactBundle, ArtifactReceipt
    from chem_compute_md.local_output import parse_md_artifacts
    from chem_compute_md.msd_fit import MsdFitParameters
    from output_identity import verified_output_snapshot

    result = dict(analysis_result) if isinstance(analysis_result, dict) else {}
    if result.get("analysis_kind") == "msd":
        for name in ("diffusion_coefficient_candidate_cm2_s", "diffusion_coefficient", "candidate_diffusion_cm2_s"):
            result.pop(name, None)
    previous_warning = result.pop("plot_warning", None)
    if previous_warning and result.get("scientific_warnings"):
        result["scientific_warnings"] = [w for w in result["scientific_warnings"] if w != previous_warning]
    for key in ("sampling_diagnostics", "msd_fit_diagnostics", "plot_error", "plot_data", "parser_contract"):
        result.pop(key, None)
    # Recompute diagnostics from verified bytes; never retain caller-supplied summaries.
    parser_parameters = dict(result.get("parser_parameters", {}))
    for key in ("msd_fit_diagnostics", "msd_fit_diagnostics_sha256",
                "sampling_diagnostics", "sampling_diagnostics_sha256"):
        parser_parameters.pop(key, None)
    result["parser_parameters"] = parser_parameters
    artifacts = [
        item
        for item in collection.get("artifacts", [])
        if isinstance(item, dict) and str(item.get("name", "")).endswith(".xvg")
    ]
    if collection.get("collection_status") != "completed" or len(artifacts) != 1:
        return {"output_binding_error": "output_collection_incomplete"}
    item = artifacts[0]
    try:
        path = Path(item["local_path"])
        with verified_output_snapshot([path], collection=collection) as snapshot:
            details = snapshot.identity[path.name]
            plot_data = None
            try:
                msd_fit = None
                if (
                    result.get("analysis_kind") == "msd"
                    and isinstance(result.get("msd_parameters"), dict)
                    and result["msd_parameters"].get("profile_id")
                    == GromacsMsdParameters.profile_id
                ):
                    msd = result["msd_parameters"]
                    method = GromacsMsdParameters.model_validate(
                        {key: msd[key] for key in GromacsMsdParameters.model_fields}
                    ).observation()
                    if method != msd:
                        raise ValueError("msd_method_observation_mismatch")
                    msd_fit = MsdFitParameters(
                        dimensions=method["dimensions"],
                        time_unit=method["time_unit"],
                        msd_unit=method["msd_unit"],
                        fit_start=method["msd_fit_start_ps"],
                        fit_end=method["msd_fit_end_ps"],
                    )
                parsed = parse_md_artifacts(
                    ArtifactBundle(
                        run_id="md.analysis.plot",
                        artifacts=[
                            ArtifactReceipt(
                                artifact_id="sha256:" + details["sha256"],
                                uri=str(snapshot.directory / path.name),
                                sha256=details["sha256"],
                                byte_size=details["bytes"],
                                media_type="text/plain",
                                role="analysis",
                            )
                        ],
                    ),
                    include_plot_data=True,
                    include_sampling_diagnostics=result.get("analysis_kind") == "energy",
                    msd_fit_parameters=msd_fit,
                )
                file_data = parsed.data["files"][0]
                plot_data = file_data["plot_data"]
                if "sampling_diagnostics" in file_data:
                    diagnostic = file_data["sampling_diagnostics"]
                    result["sampling_diagnostics"] = diagnostic
                    result["parser_parameters"] = {
                        **result.get("parser_parameters", {}),
                        "sampling_diagnostics": {
                            key: diagnostic[key]
                            for key in ("profile_id", "parameters", "software_versions", "status")
                            if key in diagnostic
                        },
                        "sampling_diagnostics_sha256": hashlib.sha256(
                            json.dumps(diagnostic, sort_keys=True, allow_nan=False).encode()
                        ).hexdigest(),
                    }
                if "msd_fit_diagnostics" in file_data:
                    plot_data, diagnostic = _msd_plot(
                        plot_data, result["msd_parameters"]["analysis_selection"], file_data["msd_fit_diagnostics"]
                    )
                    if plot_data.get("raw_only"):
                        reason = diagnostic["reason"]
                        result["plot_error"] = reason
                        result["plot_warning"] = f"已保留原始曲线。扩散系数不可用 ({reason})"
                        result["scientific_warnings"] = [
                            *result.get("scientific_warnings", []), result["plot_warning"],
                        ]
                    result["msd_fit_diagnostics"] = diagnostic
                    result["parser_parameters"].update(
                        msd_fit_diagnostics={
                            key: diagnostic[key]
                            for key in ("profile_id", "parameters", "software_versions", "status")
                            if key in diagnostic
                        },
                        msd_fit_diagnostics_sha256=hashlib.sha256(
                            json.dumps(diagnostic, sort_keys=True, allow_nan=False).encode()
                        ).hexdigest(),
                    )
            except (ValueError, KeyError):
                plot_data = None
                result["plot_error"] = "xvg_parse_failed"
                result["plot_warning"] = "曲线未更新。XVG 数据格式无法解析。已回收的原文件保留"
                result["scientific_warnings"] = [
                    *result.get("scientific_warnings", []),
                    result["plot_warning"],
                ]
        result.update(
            output_identity=snapshot.identity,
            output_origin=snapshot.origin,
        )
        if plot_data is not None:
            result.update(plot_data=plot_data, parser_contract="chem.compute.md.xvg.v1")
    except (ValueError, OSError, KeyError) as exc:
        code = (
            str(exc)
            if isinstance(exc, ValueError) and str(exc).startswith("output_")
            else "output_parse_failed"
        )
        return {"output_binding_error": code}
    return result


def _project_facade_gromacs_analysis_feedback(
    analysis_result: object,
    *,
    collection_status: object,
    scientific_warnings: list[str],
) -> JsonDict:
    result = analysis_result if isinstance(analysis_result, dict) else {}
    completed = collection_status == "completed" and not result.get("plot_error")
    return {
        "status": "observed" if completed else "review",
        "observations": list(result.get("observations") or []),
        "possible_explanation": result.get("scientific_interpretation")
        or "GROMACS 分析表提供了条件化观察, 不能单独证明科学结论。",
        "experiment_correspondence": "可与实验能量、扩散或时间趋势进行定性对照。",
        "uncertainty": sorted(
            set(
                [
                    *scientific_warnings,
                    *([result["plot_error"]] if result.get("plot_error") else []),
                    "analysis_window_and_selection_not_independently_reviewed",
                    "statistical_convergence_not_evaluated",
                ]
            )
        ),
        "next_steps": [
            "检查单位、PBC 和选择项",
            "评估采样窗口、自相关和重复轨迹",
            "需要文章或正式证据时再进入统计资格流程",
        ],
        "can_promote_to_success": False,
        "publication_ready": False,
    }


def _analyze_gromacs_outputs(*, arguments, project_root, task_id, engine, workdir, backend, execute_requested, engine_call, checksum_tool, download, delegate):
    """Prepare the existing remote GROMACS analysis without changing units or sampling claims."""
    if backend == "local":
        return _project_facade_projection(
            action="analyze",
            project_root=project_root,
            task_id=task_id,
            engine=engine,
            workdir=workdir,
            backend=backend,
            delegated={
                "status": "blocked",
                "blockers": ["md_gromacs_remote_backend_required"],
                "warnings": ["GROMACS 分析只调用集群软件, 不在本机安装或执行 GROMACS。"],
            },
            execution_allowed=False,
            execute_requested=execute_requested,
        )

    normalized_arguments, argument_error = _project_facade_compose_arguments(
        arguments,
        project_root=project_root,
        task_id=task_id,
        workdir=workdir,
        backend=backend,
        nested_key="analyze_arguments",
    )
    if argument_error is not None:
        return _project_facade_projection(
            action="analyze",
            project_root=project_root,
            task_id=task_id,
            engine=engine,
            workdir=workdir,
            backend=backend,
            delegated=argument_error,
            execution_allowed=False,
            execute_requested=execute_requested,
        )
    arguments = normalized_arguments
    execution_mode = normalize_execution_mode(
        arguments.get("execution_mode"),
        default=active_execution_mode() or configured_execution_mode(),
    )
    read_only_remote_analysis = execution_mode in {
        ExecutionMode.ASSIST,
        ExecutionMode.REPRODUCIBLE,
    }
    remote_workdir = optional_string(arguments.get("remote_workdir"))
    analysis_source = optional_string(arguments.get("analysis_source_path"))
    analysis_index = optional_string(arguments.get("analysis_index_path"))
    output_name = optional_string(arguments.get("analysis_output_name"))
    if arguments.get("remote_root"):
        from project_layout import analysis_directory

        arguments = {**arguments, "analysis_dir": str(analysis_directory(arguments, persist=execute_requested, remote=True))}
    remote_paths = [
        path
        for path in (remote_workdir, arguments.get("tpr_path"), analysis_source, analysis_index, arguments.get("analysis_dir"))
        if optional_string(path)
    ]
    lease_block = None
    if not read_only_remote_analysis:
        lease_block = _project_facade_remote_lease_block(
            arguments,
            project_root=project_root,
            engine=engine,
            operation="analyze",
            remote_paths=remote_paths,
        )
    if lease_block is not None:
        return _project_facade_projection(
            action="analyze",
            project_root=project_root,
            task_id=task_id,
            engine=engine,
            workdir=workdir,
            backend=backend,
            delegated=lease_block,
            execution_allowed=False,
            execute_requested=execute_requested,
        )

    internal_authorization: JsonDict | None = None
    project_authorization: JsonDict | None = None
    if (
        execute_requested
        and backend != "local"
        and not read_only_remote_analysis
        and not optional_string(arguments.get("authorization_ticket_path"))
    ):
        if optional_string(arguments.get("project_lease_path")) or optional_string(
            arguments.get("lease_id")
        ):
            project_authorization = validate_project_lease_scope(
                {**arguments, "project_root": str(project_root)},
                target=optional_string(arguments.get("target")),
                engine="md",
                operation="analyze",
                remote_paths=remote_paths,
                resources=dict(arguments.get("resources") or {}),
            )
            if project_authorization.get("status") != "authorized":
                return _project_facade_projection(
                    action="analyze",
                    project_root=project_root,
                    task_id=task_id,
                    engine=engine,
                    workdir=workdir,
                    backend=backend,
                    delegated={
                        "status": "blocked",
                        "blockers": list(
                            project_authorization.get("blockers") or ["project_lease_required"]
                        ),
                        "authorization": project_authorization,
                    },
                    execution_allowed=False,
                    execute_requested=execute_requested,
                    extra={"project_authorization": project_authorization},
                )
            arguments.update(
                {
                    "project_lease_path": project_authorization["lease_path"],
                    "lease_id": project_authorization["lease_id"],
                    "project_operation": "analyze",
                }
            )
        else:
            internal_authorization = issue_project_operation_ticket(
                arguments,
                action="md_engine_gromacs_run",
                engine="md",
                operation="analyze",
                target=optional_string(arguments.get("target")),
                remote_paths=remote_paths,
                expected_artifacts=[output_name] if output_name else [],
                command_candidates=["md_engine_gromacs_run", "analyze", "gmx"],
            )
            if internal_authorization.get("status") != "authorized":
                return _project_facade_projection(
                    action="analyze",
                    project_root=project_root,
                    task_id=task_id,
                    engine=engine,
                    workdir=workdir,
                    backend=backend,
                    delegated=internal_authorization,
                    execution_allowed=False,
                    execute_requested=execute_requested,
                    extra={"internal_authorization": internal_authorization},
                )
            arguments["authorization_ticket_path"] = internal_authorization["ticket_path"]

    engine_result = engine_call(
        engine=engine,
        action="analyze",
        arguments=arguments,
    )
    return _project_gromacs_analysis_result(arguments=arguments, project_root=project_root, task_id=task_id, engine=engine, workdir=workdir, backend=backend, execute_requested=execute_requested, remote_workdir=remote_workdir, output_name=output_name, engine_result=engine_result, internal_authorization=internal_authorization, project_authorization=project_authorization, lease_block=lease_block, checksum_tool=checksum_tool, download=download)


def _project_gromacs_analysis_result(*, arguments, project_root, task_id, engine, workdir, backend, execute_requested, remote_workdir, output_name, engine_result, internal_authorization, project_authorization, lease_block, checksum_tool, download):
    """Collect and parse only the analysis artifact bound to this task and operation."""
    extra: JsonDict = {}
    if project_authorization:
        extra["project_authorization"] = project_authorization
    elif internal_authorization:
        extra["internal_authorization"] = internal_authorization
    result_payload = _project_facade_result_payload(engine_result)
    execution = result_payload.get("execution")
    if isinstance(execution, dict) and execution.get("status") == "failed":
        extra["gromacs_execution"] = {
            key: execution[key]
            for key in (
                "status",
                "failure_class",
                "exit_code",
                "stdout",
                "stderr",
                "duration_seconds",
            )
            if key in execution
        }
    if (
        execute_requested
        and backend != "local"
        and remote_workdir
        and output_name
        and str(result_payload.get("status") or "").lower() in {"ok", "completed"}
    ):
        from project_layout import analysis_directory

        local_dir_value = optional_string(arguments.get("local_dir")) or str(
            analysis_directory(arguments)
        )
        local_dir, local_dir_error = _project_facade_resolve_local_path(
            local_dir_value,
            project_root=project_root,
            field="local_dir",
        )
        if local_dir_error is not None or local_dir is None:
            engine_result = {
                **engine_result,
                "result": {
                    **result_payload,
                    "status": "blocked",
                    "blockers": [
                        *list(result_payload.get("blockers") or []),
                        *(
                            list(local_dir_error.get("blockers") or ["local_dir_invalid"])
                            if local_dir_error
                            else ["local_dir_invalid"]
                        ),
                    ],
                },
            }
        else:
            transfer_arguments = dict(arguments)
            transfer_arguments["artifact_names"] = [output_name]
            engine_result, collection, handoff = _project_facade_collect_gromacs_artifacts(
                engine_result,
                arguments=transfer_arguments,
                project_root=project_root,
                local_dir=local_dir,
                remote_workdir=str(arguments.get("analysis_dir") or remote_workdir),
            checksum_tool=checksum_tool, download=download)
            analysis_result = _project_facade_result_payload(engine_result).get(
                "analysis_result", result_payload.get("analysis_result", {})
            )
            analysis_result = _project_facade_gromacs_plot_result(
                analysis_result, collection=collection
            )
            if analysis_result.get("output_binding_error"):
                engine_result = {
                    **engine_result,
                    "status": "blocked",
                    "result_status": "blocked",
                    "result": {
                        "status": "blocked",
                        "blockers": [analysis_result["output_binding_error"]],
                    },
                }
            extra.update(
                {
                    **{
                        key: analysis_result[key]
                        for key in (
                            "output_identity",
                            "output_origin",
                            "parser_contract",
                            "analysis_input_identity",
                            "parser_parameters",
                        )
                        if key in analysis_result
                    },
                    "gromacs_analysis": collection,
                    "analysis_handoff": handoff,
                    "analysis_result": analysis_result,
                    "analysis_feedback": _project_facade_gromacs_analysis_feedback(
                        analysis_result,
                        collection_status=collection.get("collection_status"),
                        scientific_warnings=list(
                            _project_facade_result_payload(engine_result).get(
                                "scientific_warnings", []
                            )
                        ),
                    ),
                    "analyze_executed": bool(engine_result.get("side_effects_executed")),
                }
            )
    elif result_payload.get("analysis_result") is not None:
        extra["analysis_result"] = result_payload["analysis_result"]
        extra["analysis_feedback"] = _project_facade_gromacs_analysis_feedback(
            result_payload["analysis_result"],
            collection_status="not_transferred",
            scientific_warnings=list(result_payload.get("scientific_warnings") or []),
        )
    if internal_authorization:
        extra["internal_authorization"] = internal_authorization
    return _project_facade_projection(
        action="analyze",
        project_root=project_root,
        task_id=task_id,
        engine=engine,
        workdir=workdir,
        backend=backend,
        delegated=engine_result,
        execution_allowed=lease_block is None,
        execute_requested=execute_requested,
        extra=extra or None,
    )
