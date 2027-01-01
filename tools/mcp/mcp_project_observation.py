"""Project task status and current running-job observations."""

from __future__ import annotations

import posixpath
import tempfile
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

from chem_compute_core.execution_mode import (
    ExecutionMode,
    active_execution_mode,
    configured_execution_mode,
    normalize_execution_mode,
)
from chem_mcp_shared import JsonDict
from mcp_lifecycle_status import chem_compute_real_run_status as chem_compute_real_run_status
from mcp_operation_values import optional_string as optional_string
from mcp_profiles import PROJECT_FACADE_CONTRACT_VERSION as PROJECT_FACADE_CONTRACT_VERSION
from mcp_project_adapters import _project_facade_engine_call, _shared_project_application_result
from mcp_project_analysis_ports import (
    _project_facade_gaussian_analyze,
    _project_facade_vasp_analyze,
)
from mcp_project_context import (
    _project_facade_compose_arguments as _project_facade_compose_arguments,
)
from mcp_project_context import (
    _project_facade_delegated_blocked as _project_facade_delegated_blocked,
)
from mcp_project_context import _project_facade_project_and_task as _project_facade_project_and_task
from mcp_project_context import _project_facade_projection as _project_facade_projection
from mcp_project_context import (
    _project_facade_remote_ml_manifest_error as _project_facade_remote_ml_manifest_error,
)
from mcp_project_context import _project_facade_result_payload as _project_facade_result_payload
from mcp_project_context import normalize_engine_name as normalize_engine_name
from mcp_transfer_ports import resolve_remote_transfer_source as resolve_remote_transfer_source
from project_host import project_task_call
from servers.authorization import project_authorization_call


def chem_compute_project_status(arguments: JsonDict) -> JsonDict:
    """Observe a project task, recording the observation by default."""
    overview = any(k in arguments for k in (
        "expected_jobs", "task_ids", "monitor_id", "status_scope", "page_cursor", "since_cursor",
    ))
    filtered = any(arguments.get(k) for k in (
        "anomalies_only", "anomaly_reasons", "node_filter", "changes_only", "since_token", "page_token",
    ))
    if overview or filtered:
        from project_status_overview import project_status_overview

        if not overview and "task_id" in arguments:
            arguments = dict(arguments)
            arguments["task_ids"] = [arguments.pop("task_id")]
        return project_status_overview(arguments)
    return _tracked_project_status({"execute": True, **arguments})


@project_authorization_call
@partial(project_task_call, action_name="status")
def _tracked_project_status(arguments: JsonDict) -> JsonDict:
    if shared := _shared_project_application_result("status", arguments):
        return shared
    project_root, task_id, workdir, error = _project_facade_project_and_task(arguments)
    engine = normalize_engine_name(arguments.get("engine"))
    backend = optional_string(arguments.get("backend")) or "remote"
    if error is not None or project_root is None or task_id is None or workdir is None:
        return {
            "contract_version": PROJECT_FACADE_CONTRACT_VERSION,
            "action": "status",
            "engine": engine,
            **(error or {"status": "blocked", "blockers": ["project_context_invalid"]}),
            "execution_allowed": False,
            "execute_requested": arguments.get("execute") is True,
            "quality_status": "not_evaluated",
            "scientific_warnings": [],
            "evidence_level": "none",
            "can_promote_to_success": False,
        }
    manifest_error = _project_facade_remote_ml_manifest_error(
        arguments,
        backend=backend,
        action="status",
    )
    if engine == "ml" and manifest_error is not None:
        return _project_facade_projection(
            action="status",
            project_root=project_root,
            task_id=task_id,
            engine=engine,
            workdir=workdir,
            backend=backend,
            delegated=manifest_error,
            execution_allowed=False,
            execute_requested=arguments.get("execute") is True,
        )
    normalized_arguments, argument_error = _project_facade_compose_arguments(
        arguments,
        project_root=project_root,
        task_id=task_id,
        workdir=workdir,
        backend=backend,
    )
    if argument_error is not None:
        return _project_facade_projection(
            action="status",
            project_root=project_root,
            task_id=task_id,
            engine=engine,
            workdir=workdir,
            backend=backend,
            delegated=argument_error,
            execution_allowed=False,
            execute_requested=arguments.get("execute") is True,
        )
    observe = (
        normalized_arguments.get("execute") is not False
        and normalized_arguments.get("dry_run") is not True
    )
    arguments = {**normalized_arguments, "execute": observe}
    require_authenticated_source = arguments.get("require_authenticated_source", False)
    if type(require_authenticated_source) is not bool:
        return _project_facade_projection(
            action="status",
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
            execute_requested=arguments.get("execute") is True,
        )
    if engine not in {"vasp", "gaussian"}:
        engine_result = _project_facade_engine_call(
            engine=engine,
            action="status",
            arguments=arguments,
        )
        payload = _project_facade_result_payload(engine_result)
        scheduler = payload.get("scheduler")
        extra: JsonDict = {}
        if observe and engine == "md" and isinstance(scheduler, dict):
            extra["observed_at"] = scheduler.get("observed_at") or datetime.now(UTC).isoformat()
            if (
                payload.get("status") == "ok"
                and scheduler.get("job_id") == payload.get("job_id")
                and scheduler.get("status")
            ):
                extra["status"] = scheduler["status"]
                if (
                    payload.get("status_evidence_complete") is True
                    and payload.get("scheduler_terminal_confirmed") is True
                    and scheduler.get("job_id")
                ):
                    extra["scheduler_terminal_confirmed"] = True
        return _project_facade_projection(
            action="status",
            project_root=project_root,
            task_id=task_id,
            engine=engine,
            workdir=workdir,
            backend=backend,
            delegated=engine_result,
            execution_allowed=False,
            execute_requested=observe,
            extra=extra,
        )
    remote_workdir = optional_string(arguments.get("remote_workdir"))
    job_ids = [str(item) for item in arguments.get("job_ids") or []]
    mode = normalize_execution_mode(
        arguments.get("execution_mode"),
        default=active_execution_mode() or configured_execution_mode(),
    )
    default_progress = (
        len(job_ids) == 1
        and bool(remote_workdir)
        and backend == "remote"
        and mode in {ExecutionMode.ASSIST, ExecutionMode.REPRODUCIBLE}
    )
    status_arguments: JsonDict = {
        "engine": engine,
        "target": optional_string(arguments.get("target")),
        "job_ids": job_ids,
        "status_only": bool(job_ids),
        "workdir": str(workdir),
        "workdirs": [remote_workdir] if remote_workdir else [],
        "remote_workdir": remote_workdir,
        "remote_root": optional_string(arguments.get("remote_root")),
        "input_file": arguments.get("input_file"),
        "timeout_seconds": arguments.get("timeout_seconds"),
        "backend": backend,
        "include_scheduler": arguments.get("include_scheduler", True),
        "include_progress": arguments.get("include_progress", default_progress) is True,
        "include_failure_diagnosis": arguments.get("include_progress", engine == "vasp" and default_progress) is True,
        "execute": observe,
    }
    if engine == "vasp":
        from vasp_run_inspection import inspection_options

        status_arguments.update({k: arguments[k] for k in inspection_options() if k in arguments})
    if arguments.get("manifest_path") is not None:
        status_arguments["manifest_path"] = arguments["manifest_path"]
    if engine == "vasp" and arguments.get("scheduler_workdir") and len(job_ids) == 1:
        from project_status_overview_records import record_context
        from project_tasks import latest_task
        from servers.remote_monitor_snapshot import ARRAY_DIRECTORIES

        record = latest_task(arguments) or {}
        control = record_context(record, job_ids[0], engine).get("scheduler_workdir")
        if (not control or record.get("job_ids") != job_ids or record.get("submission_uncertain")
                or (record.get("context") or {}).get("remote_workdir") != remote_workdir):
            return {"status": "blocked", "blockers": ["array_child_binding_mismatch"]}
        token = ARRAY_DIRECTORIES.set({job_ids[0]: (control, remote_workdir)})
        try:
            delegated = chem_compute_real_run_status(status_arguments)
        finally:
            ARRAY_DIRECTORIES.reset(token)
    else:
        delegated = chem_compute_real_run_status(status_arguments)
    status_extra: JsonDict = {"status_executed": observe}
    if observe and engine == "vasp" and backend == "remote":
        snapshot = (delegated.get("monitor_snapshot") or {}).get("result") or {}
        receipt = snapshot.get("transport_receipt") or {}
        if receipt.get("transport") == "fixture":
            status_extra["source_mode"] = "fixture"
        elif (
            receipt.get("transport") == "ssh_command"
            and receipt.get("execution_location") == "remote_target"
            and receipt.get("status") in {"completed", "partial"}
        ):
            status_extra["source_mode"] = "real.remote"
    observation = delegated.get("scheduler_observation")
    if observe and isinstance(observation, dict):
        if delegated.get("job_summary"):
            status_extra["job_summary"] = delegated["job_summary"]
            if delegated.get("inspection_schema") and len(delegated["tasks"]) == 1:
                status_extra["job_summary"]["inspection"] = delegated["tasks"][0]
            status_extra["next_step"] = delegated["job_summary"]["next_step"]
        if engine == "vasp":
            from quantum_failure_diagnosis import vasp_launch_evidence

            status_extra["launch_evidence"] = vasp_launch_evidence(delegated)
            if delegated.get("neb_progress"):
                status_extra["neb_progress"] = delegated["neb_progress"]
        status_extra["observed_at"] = (
            observation.get("observed_at") or datetime.now(UTC).isoformat()
        )
        if (
            engine == "vasp"
            and backend == "remote"
            and status_arguments["include_scheduler"]
            and not status_arguments["include_progress"]
            and observation.get("status") == "unknown"
            and status_arguments["job_ids"]
            and status_arguments["target"]
            and status_arguments["remote_root"]
            and remote_workdir
        ):
            status_extra["next_step"] = "调度状态待核实。可先读取已绑定目录的 VASP 输出。"
            status_extra["next_call"] = {
                "tool": "chem_compute_call_tool",
                "arguments": {
                    "server": "remote-cluster",
                    "tool": "remote_vasp_progress",
                    "arguments": {
                        "target": status_arguments["target"],
                        "remote_root": status_arguments["remote_root"],
                        "workdirs": [remote_workdir],
                    },
                },
            }
        evidence_blockers = delegated.get("status_evidence_blockers")
        if isinstance(evidence_blockers, list):
            ignored = {
                blocker
                for enabled, blocker in (
                    (status_arguments["include_scheduler"], "scheduler_evidence_missing"),
                    (status_arguments["include_progress"], "engine_progress_evidence_missing"),
                )
                if not enabled
            }
            delegated = {
                **delegated,
                "status_evidence_blockers": [
                    blocker for blocker in evidence_blockers if blocker not in ignored
                ],
            }
    projected = _project_facade_projection(
        action="status",
        project_root=project_root,
        task_id=task_id,
        engine=engine,
        workdir=workdir,
        backend=backend,
        delegated=delegated,
        execution_allowed=False,
        execute_requested=observe,
        extra=status_extra,
    )
    return _project_facade_observe_running(
        arguments,
        projected,
        project_root=project_root,
        task_id=task_id,
        engine=engine,
        workdir=workdir,
        backend=backend,
    )


def _project_facade_observe_running(
    arguments: JsonDict,
    result: JsonDict,
    *,
    project_root: Path,
    task_id: str,
    engine: str,
    workdir: Path,
    backend: str,
) -> JsonDict:
    """A best-effort read is part of observation, never a terminal DAG event."""
    mode = normalize_execution_mode(
        arguments.get("execution_mode"),
        default=active_execution_mode() or configured_execution_mode(),
    )
    if (
        arguments.get("execute") is not True
        or arguments.get("dry_run") is True
        or arguments.get("include_intermediate") is not True
        or mode not in {ExecutionMode.ASSIST, ExecutionMode.REPRODUCIBLE}
        or result.get("status") != "running"
        or len(arguments.get("job_ids") or []) != 1
        or backend == "local"
    ):
        return result
    output = dict(result)
    output.update(
        intermediate_observation_status="unavailable",
        output_identity={},
        output_origin=None,
        parser_contract=None,
    )
    if arguments.get("require_authenticated_source") is True:
        output.update(
            intermediate_observation_status="blocked",
            intermediate_observation_blockers=[
                "authenticated_source_required_for_project_observation"
            ],
            source_issuance_authenticated=False,
        )
        return output
    warning = "计算运行中: 能量和结构仅为临时观察, 不代表最终收敛或自由能结果"
    output["warnings"] = [
        *result.get("warnings", []),
        "计算仍在运行, 本次未取得稳定的中途输出; 如有此前观察则继续保留, 稍后重查。",
    ]
    options = {
        **arguments,
        "timeout_seconds": min(int(arguments.get("timeout_seconds") or 15), 15),
        "_observation_max_bytes": 8_000_000,
        "analysis_kind": "output",
        "parser": "text_summary",
        "max_bytes": 8_000_000,
    }
    # A status request cannot smuggle a separate analysis destination or path.
    options.pop("analyze_arguments", None)
    try:
        if engine == "vasp":
            names = []
            for name in ("OUTCAR", "OSZICAR", "CONTCAR"):
                probe = resolve_remote_transfer_source(
                    optional_string(arguments.get("target")),
                    posixpath.join(str(arguments.get("remote_workdir") or ""), name),
                    timeout_seconds=options["timeout_seconds"],
                    max_file_bytes=options["_observation_max_bytes"],
                )
                if probe.get("status") == "completed" and probe.get("path"):
                    names.append(name)
            if not names:
                output["intermediate_observation_blockers"] = ["intermediate_outputs_unavailable"]
                return output
            options["artifact_names"] = names
            analyze = _project_facade_vasp_analyze
        else:
            options["gaussian_log_name"] = (
                Path(str(arguments.get("input_file") or "input.gjf")).stem + ".log"
            )
            analyze = _project_facade_gaussian_analyze
        with tempfile.TemporaryDirectory(prefix=".chem-observe-", dir=project_root) as temporary:
            from project_layout import OBSERVATION_DIRECTORY

            options["local_dir"] = temporary
            token = OBSERVATION_DIRECTORY.set(Path(temporary))
            try:
                observation = analyze(
                    options,
                    project_root=project_root,
                    task_id=task_id,
                    workdir=workdir,
                    backend=backend,
                    execute_requested=True,
                )
            finally:
                OBSERVATION_DIRECTORY.reset(token)
            observation["output_identity"] = {
                name: {k: v for k, v in item.items() if k not in {"path", "local_path"}}
                for name, item in (observation.get("output_identity") or {}).items()
            }
    except Exception as exc:
        output["intermediate_observation_blockers"] = [
            "intermediate_read_failed:" + type(exc).__name__
        ]
        return output
    if (
        _project_facade_delegated_blocked(observation)
        or not observation.get("output_identity")
        or not observation.get("parser_contract")
    ):
        output["intermediate_observation_blockers"] = observation.get("blockers") or [
            "intermediate_output_not_bound"
        ]
        return output
    for key in (
        "analysis_result",
        "output_identity",
        "output_origin",
        "parser_contract",
        "visualization_structures",
        "structure_preview_unavailable",
    ):
        if key in observation:
            output[key] = observation[key]
    output["parser_parameters"] = {
        **observation.get("parser_parameters", {}),
        "intermediate_observation": True,
    }
    output["warnings"] = [*result.get("warnings", []), warning]
    output.update(intermediate_observation=True, intermediate_observation_status="observed")
    return output
