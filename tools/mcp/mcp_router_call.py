"""Mode-aware domain dispatch and internal lifecycle delegation."""
from __future__ import annotations

from time import monotonic

from chem_compute_core.execution_mode import (
    ExecutionMode,
    active_execution_mode,
    configured_execution_mode,
    normalize_execution_mode,
)
from chem_compute_core.result_fields import select_result_fields
from chem_mcp_shared import JsonDict
from execution_authority import (
    active_decision_authority_receipt,
    active_decision_context,
    authority_error,
    decision_authority_scope,
    execution_authority_required,
    internal_execution_scope,
    internal_execution_scope_active,
    readback_decision_authority,
)
from mcp_authority_runtime import (
    _authority_error_with_diagnostics as _authority_error_with_diagnostics,
)
from mcp_authority_runtime import _ensure_controlled_authority as _ensure_controlled_authority
from mcp_discovery import compute_domain_servers as compute_domain_servers
from mcp_discovery import normalize_compute_server_name as normalize_compute_server_name
from mcp_discovery import raw_compute_server_name as raw_compute_server_name
from mcp_discovery import suggest_compute_server as suggest_compute_server
from mcp_invocation import invoke_mcp_tool as invoke_mcp_tool
from mcp_operation_values import ordered_local_reads
from mcp_profiles import LOCAL_BATCH_TOOLS, PURE_LOCAL_READS, local_read_arguments
from mcp_read_cache import LocalReadCache
from mcp_results import SCHEDULER_EXIT_FIELDS
from mcp_results import canonical_mcp_error as canonical_mcp_error
from mcp_results import mcp_invocation_envelope as mcp_invocation_envelope
from mcp_schemas import normalize_tool_call_name as normalize_tool_call_name
from mcp_tool_registry import build_tools, dispatch_tools


def _select_fields(response: JsonDict, fields: list[str]) -> None:
    result = response.get("result")
    job_read = response.get("canonical_tool") in {"remote_job_detail", "remote_slurm_queue"}
    if response["status"] != "ok" and not (job_read and response["status"] == "partial"):
        return
    if response.get("result_status") == "unknown":
        return
    if not isinstance(result, dict):
        return
    # Preserve complete failure receipts and the identity of any external operation.
    if any(result.get(k) for k in (
        "job_id", "scheduler_job_id", "submission_attempted", "submission_performed", "execution_performed",
        "mutating_side_effects_executed", "scheduler_request_sent", "files_written", "process_started",
        "recording_error", "__mcp_content__", "scheduler_accepted", "retry_permitted", "lease_id",
    )):
        return
    keep = {
        "status", "blockers", "problems", "warnings", "scientific_warnings", "errors", "error",
        "gate", "checks", "can_promote_to_success", "scientific_qualification_passed", "unit",
        "scientific_qualification_status", "units", "source", "completeness", "truncated",
        "validation_scope", "scientifically_qualified", "scientific_gate_status",
        "can_promote_to_claim_evidence",
        "details_path", "details_sha256", "limitations", "missing_evidence", "failure_class",
        "observed_at", "quality_status", "uncertainty", "convergence", "identity",
        "job_id", "JobId", "task_id", "candidate_id", "id", "job_ids", "missing_job_ids",
        "workdir_mismatch_job_ids", "accounting_unavailable", "parse_failures", "issues",
        "fatal_markers", "warning_classes", "failure_reason", "stage_response", "retry_permitted",
        "force_source", "energy_source", "ionic_steps_source", "threshold_source",
        "newer_force_block_incomplete", "path_status", "resolved_workdir",
        "deadline_exceeded", "timed_out", "terminal_state", "freshness_status",
        "scheduler_terminal_confirmed", "can_unlock_dependencies",
        "gate_status", "missing_parameters", "qualification_ceiling", "publication_ready",
        "resubmission_permitted", "scheduler_submit_outcome_known", "submission_uncertain",
    }
    if response["status"] == "partial":
        keep.update({"failed_by_job", "observations_by_job", "execution"})
    if response.get("canonical_tool") == "remote_node_status":
        keep.update({"node", "query", "parse_status", "execution_status", "eligible_reason"})
    if response.get("canonical_tool") in {"remote_vasp_monitor_snapshot", "remote_vasp_progress"}:
        keep.update({"workdir", "requested_job_ids", "queue_completeness", "errors_by_job"})
    if response.get("canonical_tool") == "remote_job_detail":
        keep.update({
            "SchedulerJobId", "ArrayJobId", "ArrayTaskId", "scheduler_timezone", "target",
            *SCHEDULER_EXIT_FIELDS,
        })
    response["result"], response["selection"] = select_result_fields(result, fields, keep)


def _invalid_mode(exc: ValueError, server, requested_server, tool) -> JsonDict:
    return mcp_invocation_envelope({
        "requested_tool": tool, "canonical_tool": None, "compatibility_alias_used": False,
        "handler_executed": False, "call_status": "error", "result_status": "failed",
        "error": canonical_mcp_error(
            code="invalid_execution_mode", message=str(exc),
            details={"allowed_modes": [item.value for item in ExecutionMode]},
        ),
    }, server=server, requested_server=requested_server)


def _local_batch(arguments: JsonDict) -> JsonDict:
    mixed = "server" not in arguments and "tool" not in arguments
    requested_server = arguments.get("server")
    server = "compute" if mixed else normalize_compute_server_name(requested_server)
    tool = "chem_compute_call_tool" if mixed else arguments.get("tool", "")
    try:
        mode = normalize_execution_mode(
            arguments.get("execution_mode"), default=active_execution_mode() or configured_execution_mode()
        )
    except ValueError as exc:
        return _invalid_mode(exc, server, requested_server, tool)
    common = arguments.get("arguments") or {}
    items = arguments["batch"]
    valid = (
        (
            (mixed and "arguments" not in arguments and "decision_context" not in arguments)
            or (not mixed and tool in LOCAL_BATCH_TOOLS.get(server, ()))
        )
        and "execution_binding" not in arguments
        and isinstance(items, list) and 1 <= len(items) <= 100
        and all(isinstance(i, dict) and isinstance(i.get("id"), str) and i["id"].strip()
                and isinstance(i.get("arguments"), dict)
                and (
                    all(isinstance(i.get(k), str) and i[k].strip() for k in ("server", "tool"))
                    if mixed else not {"server", "tool"}.intersection(i)
                ) for i in items)
        and len({i["id"] for i in items}) == len(items)
    )
    calls = [common | item["arguments"] for item in items] if valid else []
    if not calls or (not mixed and not all(
        local_read_arguments(tool, call, allow_cursor=True) for call in calls
    )):
        return mcp_invocation_envelope({
            "requested_tool": tool, "canonical_tool": None, "compatibility_alias_used": False,
            "handler_executed": False, "call_status": "error", "result_status": "failed",
            "error": canonical_mcp_error(
                code="invalid_local_batch",
                message="Use unique IDs and local read arguments. Specify the route once or on every item.",
                details={"supported_tools": list(LOCAL_BATCH_TOOLS.get(server, ()))},
            ),
        }, server=server, requested_server=requested_server, execution_mode=mode.value)
    reuse_requested = arguments.get("reuse_execution") is True

    def refusal(route, name, *, reuse=False):
        if reuse:
            error = canonical_mcp_error(
                code="execution_reuse_unavailable",
                message="The selected tool does not advertise deterministic local execution reuse.",
                details={"server": route, "tool": name, "retry_with": {"reuse_execution": False}},
            )
        else:
            error = canonical_mcp_error(
                code="invalid_local_batch_item",
                message="Select a canonical local batch read and use read-only arguments.",
                details={"server": route, "tool": name, "next_call": {
                    "tool": "chem_compute_list_tools",
                    "arguments": {"server": route, "tool": name, "detail": "full"},
                }},
            )
        return mcp_invocation_envelope({
            "requested_tool": name, "canonical_tool": name if reuse else None,
            "compatibility_alias_used": False, "handler_executed": False,
            "call_status": "error", "result_status": "failed", "error": error,
        }, server=route, requested_server=route, execution_mode=mode.value)

    if not mixed and reuse_requested and (server, tool) not in PURE_LOCAL_READS:
        return refusal(server, tool, reuse=True)

    routes = [
        (normalize_compute_server_name(item["server"]), item["tool"]) if mixed else (server, tool)
        for item in items
    ]
    # Resolve each permitted catalog once so concurrent discovery refresh cannot
    # change the definitions between rows of the same request.
    catalogs, caches, jobs = {}, {}, []
    for (route, name), call in zip(routes, calls, strict=True):
        error = None
        if mixed and (
            name not in LOCAL_BATCH_TOOLS.get(route, ()) or not local_read_arguments(name, call)
        ):
            error = refusal(route, name)
        elif reuse_requested and (route, name) not in PURE_LOCAL_READS:
            error = refusal(route, name, reuse=True)
        else:
            if route not in catalogs:
                catalogs[route] = _domain_catalog(route)
            if (route, name) not in caches:
                caches[route, name] = (
                    LocalReadCache.open(route, name, mode.value)
                    if reuse_requested and "decision_context" not in arguments else None
                )
        jobs.append((route, name, call, error))

    rows = []
    unsuccessful = []
    workers = min(len(calls), arguments.get("max_workers", 1))
    base = {"execution_mode": mode.value}
    if "decision_context" in arguments:
        base["decision_context"] = arguments["decision_context"]

    def dispatch(job):
        route, name, kwargs, error = job
        if error is not None:
            return error
        reply = _dispatch_domain_call(
            dict(base, server=route if mixed else requested_server, tool=name, arguments=kwargs),
            catalog=catalogs[route],
            read_cache=caches[route, name],
        )
        if arguments.get("fields"):
            _select_fields(reply, arguments["fields"])
        return reply

    replies = ordered_local_reads(dispatch, jobs, workers, shared_pool=True)
    for item, (route, name), reply in zip(items, routes, replies, strict=True):
        row = {k: reply[k] for k in ("status", "handler_executed", "run_id", "result")}
        if mixed:
            row.update(server=route, tool=name, stage_response=reply["stage_response"])
            if reuse_requested:
                row["execution_cache_available"] = caches.get((route, name)) is not None
        if reply.get("execution_reused"):
            row["execution_reused"] = True
        if reply["status"] != "ok" or reply["result_status"] != "ok":
            unsuccessful.append(item["id"])
            row.update(error=reply["error"], result_status=reply["result_status"])
        if reply.get("selection", {}).get("missing"):
            row["missing_fields"] = reply["selection"]["missing"]
            if "missing_count" in reply["selection"]:
                row["missing_count"] = reply["selection"]["missing_count"]
        rows.append(dict(row, id=item["id"]))
    status = "ok" if not unsuccessful else "failed" if len(unsuccessful) == len(rows) else "partial"
    return mcp_invocation_envelope({
        "requested_tool": tool, "canonical_tool": tool, "compatibility_alias_used": False,
        "handler_executed": any(r["handler_executed"] for r in rows),
        "call_status": "ok", "result_status": status, "error": None,
        "payload": {"status": status, "items": rows, "unsuccessful_ids": unsuccessful,
                    "max_workers": workers,
                    **({"execution_cache_available": caches.get((server, tool)) is not None}
                       if reuse_requested and not mixed else {}),
                    "fields": arguments.get("fields"), "can_promote_to_success": False},
    }, server=server, requested_server=requested_server, execution_mode=mode.value)


def chem_compute_call_tool(arguments: JsonDict) -> JsonDict:
    started = monotonic()
    if "result_ref" in arguments:
        from mcp_delivery import read_result

        result = read_result(arguments)
        response = mcp_invocation_envelope({
            "call_status": "ok", "result_status": result["status"], "payload": result,
            "requested_tool": "chem_compute_call_tool", "canonical_tool": "chem_compute_call_tool",
            "compatibility_alias_used": False, "handler_executed": True, "error": None,
        }, server="compute", requested_server="compute")
    elif "batch" in arguments:
        response = _local_batch(arguments)
    else:
        response = _dispatch_domain_call(arguments)
        if arguments.get("fields"):
            _select_fields(response, arguments["fields"])
    response["router_elapsed_s"] = monotonic() - started
    return response


def _domain_catalog(server: str) -> dict | None:
    try:
        return dispatch_tools(server, build_tools)
    except (ImportError, FileNotFoundError):
        return None


_LOAD_CATALOG = object()


def _dispatch_domain_call(
    arguments: JsonDict, *, catalog=_LOAD_CATALOG, read_cache: LocalReadCache | None = None,
) -> JsonDict:
    raw_server = raw_compute_server_name(arguments.get("server"))
    server = normalize_compute_server_name(arguments.get("server"))
    raw_tool = str(arguments.get("tool") or "").strip()
    try:
        execution_mode = normalize_execution_mode(
            arguments.get("execution_mode"), default=active_execution_mode() or configured_execution_mode()
        )
    except ValueError as exc:
        return _invalid_mode(exc, server, raw_server, raw_tool)
    if server not in compute_domain_servers():
        outcome: JsonDict = {
            "requested_tool": raw_tool,
            "canonical_tool": None,
            "compatibility_alias_used": False,
            "handler_executed": False,
            "call_status": "error",
            "result_status": "failed",
            "payload": None,
            "error": canonical_mcp_error(
                code="unknown_server",
                message="The requested Chem Compute MCP server is not available.",
                details={
                    "suggested_server": suggest_compute_server(raw_server),
                    "available_servers": compute_domain_servers(),
                },
            ),
        }
        return mcp_invocation_envelope(
            outcome,
            server=server,
            requested_server=raw_server,
            server_alias_used=raw_server if raw_server and raw_server != server else None,
            execution_mode=execution_mode.value,
        )
    tools = _domain_catalog(server) if catalog is _LOAD_CATALOG else catalog
    if tools is None:
        return mcp_invocation_envelope({
            "requested_tool": raw_tool, "canonical_tool": None,
            "compatibility_alias_used": False, "handler_executed": False,
            "call_status": "error", "result_status": "failed", "payload": None,
            "error": canonical_mcp_error(
                code="domain_catalog_unavailable",
                message="The domain catalog could not be loaded for execution.",
                retryable=True,
                details={"next_call": {
                    "tool": "chem_compute_list_tools",
                    "arguments": {"server": server, "tool": raw_tool, "detail": "full", "refresh": True},
                }},
            ),
        }, server=server, requested_server=raw_server, execution_mode=execution_mode.value)
    effective_decision_context = arguments.get("decision_context")
    if effective_decision_context is None:
        effective_decision_context = active_decision_context()
    canonical_target_tool = normalize_tool_call_name(server, raw_tool, tools)
    # Internal delegation is carried by the process-local contextvar.  A
    # caller-supplied argument must never be able to forge this trust boundary.
    internal_scope = internal_execution_scope_active()
    authority_receipt = active_decision_authority_receipt()
    if (
        canonical_target_tool in tools
        and not internal_scope
        and execution_authority_required(
            server=server,
            tool=canonical_target_tool,
            arguments={
                **dict(arguments.get("arguments") or {}),
                "execution_mode": execution_mode.value,
            },
            mode=execution_mode,
        )
    ):
        _ensure_controlled_authority(execution_mode, effective_decision_context)
        if active_decision_context() != effective_decision_context or authority_receipt is None:
            authority_receipt = readback_decision_authority(effective_decision_context)
        error = _authority_error_with_diagnostics(
            authority_error(
                effective_decision_context,
                require_readback=True,
                readback=authority_receipt,
            )
        )
        if error is not None:
            outcome = {
                "requested_tool": raw_tool,
                "canonical_tool": canonical_target_tool,
                "compatibility_alias_used": raw_tool != canonical_target_tool,
                "handler_executed": False,
                "call_status": "error",
                "result_status": "failed",
                "payload": None,
                "error": error,
            }
            return mcp_invocation_envelope(
                outcome,
                server=server,
                requested_server=raw_server,
                server_alias_used=raw_server if raw_server and raw_server != server else None,
                execution_mode=execution_mode.value,
            )
    target_arguments = dict(arguments.get("arguments") or {})
    target_arguments.pop("decision_context", None)
    target_arguments.pop("execution_mode", None)
    execution_binding = arguments.get("execution_binding")
    scope = (
        internal_execution_scope()
        if internal_scope
        else decision_authority_scope(effective_decision_context, authority_receipt)
    )
    with scope:
        outcome = invoke_mcp_tool(
            server=server,
            requested_tool=raw_tool,
            tools=tools,
            arguments=target_arguments,
            execution_mode=execution_mode,
            execution_binding=execution_binding if isinstance(execution_binding, dict) else None,
            **({"read_cache": read_cache} if read_cache is not None else {}),
        )
    return mcp_invocation_envelope(
        outcome,
        server=server,
        requested_server=raw_server,
        server_alias_used=raw_server if raw_server and raw_server != server else None,
        execution_mode=execution_mode.value,
    )


def lifecycle_delegate_tool(
    *,
    server: str,
    tool: str,
    arguments: JsonDict,
) -> JsonDict:
    delegated_arguments = dict(arguments)
    requested_mode = delegated_arguments.pop("execution_mode", None)
    mode = normalize_execution_mode(
        requested_mode,
        default=active_execution_mode() or configured_execution_mode(),
    )
    with internal_execution_scope():
        delegated = chem_compute_call_tool(
            {
                "server": server,
                "tool": tool,
                "arguments": delegated_arguments,
                "execution_mode": mode.value,
            }
        )
    return {
        "server": delegated.get("server", server),
        "tool": delegated.get("canonical_tool") or tool,
        "requested_tool": delegated.get("requested_tool", tool),
        "canonical_tool": delegated.get("canonical_tool"),
        "call_status": delegated.get("call_status"),
        "result_status": delegated.get("result_status"),
        "error": delegated.get("error"),
        "result": delegated.get("result"),
    }
