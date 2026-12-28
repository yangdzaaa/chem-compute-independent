"""Project collection and analysis actions over retained original sources."""
from __future__ import annotations

from functools import partial, wraps
from pathlib import Path
from uuid import uuid4

from chem_compute_core.execution_mode import (
    active_execution_mode,
    configured_execution_mode,
    normalize_execution_mode,
)
from chem_compute_ops.project_task_store import analysis_metrics
from chem_compute_ops.task_record_storage import project_result_receipt
from chem_mcp_shared import JsonDict
from mcp_lifecycle_collect import chem_compute_real_run_collect as chem_compute_real_run_collect
from mcp_md_collection import (
    _project_facade_collect_gromacs_artifacts as implementation__project_facade_collect_gromacs_artifacts,
)
from mcp_operation_values import ordered_local_reads
from mcp_profiles import PROJECT_FACADE_CONTRACT_VERSION
from mcp_project_adapters import _project_facade_engine_call, _shared_project_application_result
from mcp_project_analysis import (
    chem_compute_project_analyze as implementation_chem_compute_project_analyze,
)
from mcp_project_collection import _project_facade_collect as implementation__project_facade_collect
from mcp_project_context import _project_facade_dry_run as _project_facade_dry_run
from mcp_project_context import _project_facade_project_and_task, _project_facade_resolve_local_path
from mcp_router_call import lifecycle_delegate_tool as lifecycle_delegate_tool
from mcp_transfer_ports import remote_checksum as remote_checksum
from mcp_transfer_ports import remote_transfer_get as remote_transfer_get
from mcp_transfer_ports import resolve_remote_transfer_source as resolve_remote_transfer_source
from project_host import project_task_call
from servers.authorization import project_authorization_call


def _project_facade_collect_gromacs_artifacts(
    delegated: JsonDict,
    *,
    arguments: JsonDict,
    project_root: Path,
    local_dir: Path,
    remote_workdir: str,
) -> tuple[JsonDict, JsonDict, JsonDict]:
    # Compatibility port binding until the public host exports are assembled in R12.
    return implementation__project_facade_collect_gromacs_artifacts(delegated, arguments=arguments, project_root=project_root, local_dir=local_dir, remote_workdir=remote_workdir, checksum_tool=remote_checksum, download=remote_transfer_get)


def _result_receipt(handler):
    @wraps(handler)
    def call(arguments):
        result = handler(arguments)
        if (
            arguments.get("receipt_detail") == "summary"
            and result.get("action") == "analyze"
            and result.get("status") in {"ok", "completed"}
            and str(result.get("task_record_ref", "")).startswith("chem-task://")
            and (result.get("project_root") or arguments.get("project_root"))
            and isinstance(result.get("analysis_result"), dict)
        ):
            metrics = analysis_metrics(result)
            if metrics:
                raw = result["analysis_result"]
                for key in ("scientific_warnings", "warnings", "blockers", "limitations", "status"):
                    if key in raw:
                        metrics[key] = raw[key]
                # Reduce only after the complete engine result has been recorded.
                compact = {k: v for k, v in result.items() if k not in {
                    "analysis_result", "visualization_structures", "task_card", "parser_parameters",
                }}
                feedback = compact.get("analysis_feedback")
                if isinstance(feedback, dict):
                    compact["analysis_feedback"] = {
                        k: v for k, v in feedback.items()
                        if k not in {"observations", "possible_explanation", "experiment_correspondence"}
                    }
                receipt = project_result_receipt(dict(compact, analysis_result=metrics))
                receipt.update(analysis_detail="summary", details_call={
                    "tool": "chem_compute_project_tasks",
                    "arguments": {
                        "project_root": result.get("project_root") or arguments["project_root"],
                        "record_ref": result["task_record_ref"], "view": "full",
                    },
                })
                return receipt
        return result if arguments.get("receipt_detail") == "full" else project_result_receipt(result)
    return call


@_result_receipt
def chem_compute_project_collect(arguments: JsonDict) -> JsonDict:
    """Collect project outputs, optionally parsing the verified bytes in the same call."""

    if arguments.get("parse") is not True:
        return _project_facade_collect(arguments)
    analyze_arguments = {
        **arguments,
        "execute": arguments.get("execute") is True and not _project_facade_dry_run(arguments),
    }
    result = _collect_and_analyze(analyze_arguments)
    return {**result, "action": "collect", "parse_requested": True}


@project_authorization_call
@partial(project_task_call, action_name="analyze")
def _collect_and_analyze(arguments: JsonDict) -> JsonDict:
    # Hydration selects the adapter that prepared the task. Never initiate a
    # download from the standalone analyze tool.
    return _run_analysis(arguments, native_action="collect")


@project_authorization_call
@partial(project_task_call, action_name="collect")
def _project_facade_collect(arguments: JsonDict) -> JsonDict:
    # Compatibility port binding until the public host exports are assembled in R12.
    return implementation__project_facade_collect(arguments, engine_call=_project_facade_engine_call, native_application=_shared_project_application_result, legacy_collect=chem_compute_real_run_collect, checksum_tool=remote_checksum, download=remote_transfer_get, resolve_source=resolve_remote_transfer_source)


def chem_compute_project_analyze(arguments: JsonDict) -> JsonDict:
    checks = arguments.get("trajectory_checks", {})
    if "trajectory_checks" in arguments:
        fields = {"bonds", "adsorbate_indices_1based", "surface_normal"}
        if (arguments.get("engine") != "vasp" or not isinstance(arguments.get("local_outputs"), dict)
                or arguments.get("analysis_kind") not in (None, "output", "convergence")
                or not isinstance(checks, dict) or not checks or set(checks) - set(arguments["local_outputs"])
                or fields.intersection(arguments)
                or any(not isinstance(row, dict) or not row or set(row) - fields for row in checks.values())):
            return {"status": "blocked", "blockers": ["trajectory_checks_require_scoped_vasp_outputs"],
                    "execution_performed": False}
    if "local_outputs" not in arguments:
        return _analyze_one(arguments)
    engine = arguments.get("engine")
    outputs = arguments["local_outputs"]
    mode = normalize_execution_mode(
        arguments.get("execution_mode"),
        default=active_execution_mode() or configured_execution_mode(),
    )
    execute = arguments.get("execute") is True and not _project_facade_dry_run(arguments)
    base = dict(
        contract_version=PROJECT_FACADE_CONTRACT_VERSION,
        action="analyze",
        run_id="analyze." + uuid4().hex,
        execution_mode=mode.value,
        execute_requested=execute,
        execution_allowed=False,
        execution_performed=False,
        can_promote_to_success=False,
    )
    field = {"vasp": "vasp_output_dir", "gaussian": "log_path", "orca": "log_path"}.get(engine)
    if (
        not field
        or not arguments.get("project_root")
        or not isinstance(outputs, dict)
        or not 1 <= len(outputs) <= 100
        or arguments.get("backend", "local") != "local"
        or any(
            k in arguments
            for k in (
                "task_id",
                "workdir",
                "remote_workdir",
                "remote_root",
                "vasp_output_dir",
                "log_path",
                "target",
                "local_dir",
                "logical_task_id",
                "analysis_source_path",
            )
        )
        or arguments.get("analysis_kind")
        not in (
            (None, "log", "output") if engine == "orca" else
            (None, "log") if engine == "gaussian" else (None, "output", "convergence", "dos", "neb")
        )
    ):
        return dict(base, status="blocked", blockers=["local_analysis_batch_conflict"])
    requests = []
    allowed_options = (
        {"checks", "use_cclib", "spin_tolerance", "irc_directions"}
        if engine == "gaussian"
        else set()
    )
    if set(arguments.get("analyze_arguments") or {}) - allowed_options:
        return dict(base, status="blocked", blockers=["batch_per_task_override_not_allowed"])
    workers = min(len(outputs), arguments.get("max_workers", 1))
    base["max_workers"] = workers
    common = {k: v for k, v in arguments.items()
              if k not in {"local_outputs", "run_id", "max_workers", "trajectory_checks"}}
    # Resolve all paths before the first task write. Each child still goes through
    # the ordinary project authorization, context checks, snapshots and recording.
    for task, raw in outputs.items():
        path = None
        child = dict(common, task_id=task, backend="local", receipt_detail="full", execute=execute)
        child.update(checks.get(task, {}))
        root, _, _, error = _project_facade_project_and_task(child)
        if not error:
            path, error = _project_facade_resolve_local_path(raw, project_root=root, field=field)
        if error or not path:
            return dict(
                base,
                status="blocked",
                blockers=(error or {}).get("blockers") or ["invalid_batch_path"],
                task_id=task,
            )
        requests.append({**child, field: str(path)})
    if not execute:
        return dict(base, status="planned", task_ids=list(outputs), total=len(requests))
    rows = []
    allowed = False
    retry = []
    review = []
    analyses = ordered_local_reads(_analyze_one, requests, workers)
    for child, result in zip(requests, analyses, strict=True):
        allowed |= result.get("execution_allowed") is True
        row = {
            k: result[k]
            for k in (
                "status",
                "analysis_id",
                "task_record_ref",
                "blockers",
                "scientific_warnings",
                "parse_reused",
                "parse_seconds",
                "output_parsed",
                "execution_performed",
                "mutating_side_effects_executed",
                "next_step",
            )
            if k in result
        }
        row["task_id"] = child["task_id"]
        unverified = bool(result.get("recording_error") or result.get("persistence_status") == "failed")
        if unverified:
            # A reference can already exist when the read-back fails. Do not
            # present it as a verified record or encourage an automatic retry.
            if row.get("status") in {"ok", "completed"}:
                row["status"] = "partial"
            row.update(
                persistence_status="failed",
                retry_permitted=False,
                blockers=[*(row.get("blockers") or []), "analysis_record_unverified"],
            )
        row["analysis_recorded"] = bool(
            not unverified
            and result.get("status") in {"ok", "completed"}
            and result.get("analysis_result")
            and result.get("task_record_ref")
        )
        if row["analysis_recorded"]:
            row["metrics"] = analysis_metrics(result)
        elif unverified:
            review.append(child["task_id"])
        else:
            retry.append(child["task_id"])
        rows.append(row)
    base.update(
        execution_allowed=allowed,
        execution_performed=any(r.get("execution_performed") for r in rows),
        mutating_side_effects_executed=any(r.get("mutating_side_effects_executed") for r in rows),
    )
    return dict(
        base,
        status="ok" if not (retry or review) else "blocked" if len(retry) == len(rows) else "partial",
        results=rows,
        total=len(rows),
        recorded_count=len(rows) - len(retry) - len(review),
        retry_task_ids=retry,
        **({"review_task_ids": review} if review else {}),
    )


@_result_receipt
@project_authorization_call
@partial(project_task_call, action_name="analyze")
def _analyze_one(arguments: JsonDict) -> JsonDict:
    return _run_analysis(arguments, native_action="analyze")


def _run_analysis(arguments: JsonDict, *, native_action: str) -> JsonDict:
    return implementation_chem_compute_project_analyze(
        arguments,
        engine_call=_project_facade_engine_call,
        native_application=lambda _action, values: _shared_project_application_result(native_action, values),
        delegate=lifecycle_delegate_tool,
        checksum_tool=remote_checksum,
        download=remote_transfer_get,
        resolve_source=resolve_remote_transfer_source,
    )
