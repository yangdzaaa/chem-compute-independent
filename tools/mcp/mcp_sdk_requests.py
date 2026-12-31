"""MCP SDK request context thread binding and protocol composition."""

from __future__ import annotations

import re
from collections import ChainMap
from collections.abc import Mapping
from functools import partial
from typing import Any

import anyio
from chem_mcp_shared import JsonDict, ToolSpec
from mcp.server import Server
from mcp_discovery import _digest, _schema_scope
from mcp_discovery import normalize_compute_server_name as normalize_compute_server_name
from mcp_identity import runtime_server_version as runtime_server_version
from mcp_invocation import invoke_mcp_tool as invoke_mcp_tool
from mcp_operation_values import local_read_check_cancelled, submission_job_id
from mcp_operation_values import optional_string as optional_string
from mcp_profiles import _DIRECT_SLURM_SUBMIT_TOOLS as _DIRECT_SLURM_SUBMIT_TOOLS
from mcp_profiles import _REQUEST_CONTEXT_BINDING_TOOLS as _REQUEST_CONTEXT_BINDING_TOOLS
from mcp_profiles import LOCAL_BATCH_TOOLS, LOCAL_CURSOR_TOOLS, local_read_arguments
from mcp_profiles import SERVER_CHOICES as SERVER_CHOICES
from mcp_protocol import run_sdk_mcp_server as serve_sdk_mcp
from mcp_results import canonical_mcp_error as canonical_mcp_error
from mcp_results import mcp_error_call_result as mcp_error_call_result
from mcp_results import mcp_success_call_result as mcp_success_call_result
from mcp_results import project_local_batch_versions
from mcp_schemas import normalize_tool_call_name as normalize_tool_call_name
from mcp_tool_registry import build_tools, dispatch_tools
from project_background import sdk_monitor_thread_binding
from project_monitor_handoff import take_for_reply

from mcp import types as mcp_types

_THREAD_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")


_REQUEST_THREAD_ID_KEYS = ("threadId", "codex_thread_id", "thread_id")
_UNCONDITIONAL_BINDING_TOOLS = (
    _REQUEST_CONTEXT_BINDING_TOOLS
    | _DIRECT_SLURM_SUBMIT_TOOLS
    | {"chem_compute_project_prepare", "chem_compute_research_orchestrate"}
)
_BINDING_CANDIDATES = dict.fromkeys(
    _UNCONDITIONAL_BINDING_TOOLS | {"chem_compute_project_workflow"}
)


def _writes_batch_cursor(server: str, tool: str, arguments: JsonDict) -> bool:
    if "batch" not in arguments or server != "vasp" or tool not in LOCAL_CURSOR_TOOLS:
        return False
    common = arguments.get("arguments", {})
    items = arguments.get("batch")
    if not isinstance(common, dict) or not isinstance(items, list) or not 1 <= len(items) <= 100:
        return False  # Normal input validation reports the malformed request.
    for item in items:
        override = item.get("arguments") if isinstance(item, dict) else None
        if isinstance(override, dict):
            request = ChainMap(override, common)
            if request.get("incremental") is True and request.get("persistent_cursor") is True:
                return True
    return False


def _local_read_requests(
    payload: JsonDict,
    arguments: JsonDict,
    execution_binding: object,
) -> list[Mapping[str, Any]] | None:
    if (
        payload.get("contract_version") != "chem.mcp.invocation.v1"
        or payload.get("execution_mode") not in {"assist", "reproducible"}
        or execution_binding is not None
        or "decision_context" in arguments
        or "result_ref" in arguments
        or payload.get("call_status") != "ok"
    ):
        return None
    if payload.get("server") == "compute" and payload.get("canonical_tool") == "chem_compute_call_tool":
        # Mixed batches already check every route before dispatch. Failed rows
        # are never eligible for result-version omission.
        return [item["arguments"] for item in arguments["batch"]]
    tool = payload.get("canonical_tool")
    if tool not in LOCAL_BATCH_TOOLS.get(payload.get("server"), ()):
        return None
    stage = payload.get("stage_response") or {}
    if any(
        stage.get(key) for key in ("files_written", "scheduler_accepted", "claim_release_allowed")
    ):
        return None
    common = arguments.get("arguments") or {}
    requests = (
        [ChainMap(item["arguments"], common) for item in arguments["batch"]]
        if "batch" in arguments
        else [common]
    )
    return requests if all(local_read_arguments(tool, request) for request in requests) else None


def _metadata_mapping(value: object) -> Mapping[str, object]:
    """Return request metadata without relying on a particular MCP model version."""
    if isinstance(value, Mapping):
        return value
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        for kwargs in ({"by_alias": True}, {}):
            try:
                dumped = model_dump(**kwargs)
            except TypeError:
                continue
            if isinstance(dumped, Mapping):
                return dumped
    return {}


def _request_context_thread_identifiers(app: Server) -> list[tuple[str, object]]:
    """Read every host-provided thread identifier without collapsing aliases."""
    try:
        context = app.request_context
    except (AttributeError, LookupError, RuntimeError):
        return []
    identifiers: list[tuple[str, object]] = []
    # MCP SDK versions expose the host metadata in slightly different places:
    # the current RequestContext.meta field, the request/params _meta alias,
    # or host adapters that attach the resolved thread directly to the context.
    # Flatten only the metadata aliases; never infer identity from request_id
    # or the transport session, which are not Codex chat identifiers.
    candidates = (
        getattr(context, "meta", None),
        getattr(context, "_meta", None),
        getattr(getattr(context, "request", None), "meta", None),
        getattr(getattr(context, "request", None), "_meta", None),
        getattr(getattr(getattr(context, "request", None), "params", None), "meta", None),
        getattr(getattr(getattr(context, "request", None), "params", None), "_meta", None),
        {
            key: getattr(context, key, None)
            for key in _REQUEST_THREAD_ID_KEYS
            if getattr(context, key, None) is not None
        },
    )

    def collect(value: object) -> None:
        mapping = _metadata_mapping(value)
        for key, item in mapping.items():
            if key in {"_meta", "meta"}:
                collect(item)
            elif key in _REQUEST_THREAD_ID_KEYS:
                identifiers.append((str(key), item))

    for candidate in candidates:
        collect(candidate)
    return identifiers


def _validated_thread_id(value: object, *, source: str) -> str | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if not isinstance(value, str) or not _THREAD_ID_PATTERN.fullmatch(value.strip()):
        raise ValueError(f"{source}_thread_id_invalid")
    return value.strip()


def _host_thread(app: Server) -> tuple[str | None, JsonDict | None]:
    identifiers = _request_context_thread_identifiers(app)
    host_thread_id = None
    host_identifier_keys: set[str] = set()
    for key, raw_value in identifiers:
        candidate = _validated_thread_id(raw_value, source="request_context")
        if candidate is None:
            continue
        host_identifier_keys.add(key)
        if host_thread_id is not None and candidate != host_thread_id:
            return None, {
                "code": "request_context_thread_id_conflict",
                "message": "The MCP request metadata contains conflicting Codex thread identifiers.",
                "details": {"keys": sorted(host_identifier_keys)},
            }
        host_thread_id = candidate
    return host_thread_id, None


def _sdk_request_thread_binding(
    app: Server,
    canonical_tool: str,
    arguments: Mapping[str, object],
) -> tuple[str | None, JsonDict | None]:
    """Resolve a wakeup target from this request, never from shared process state."""
    if canonical_tool not in _UNCONDITIONAL_BINDING_TOOLS and not (
        canonical_tool == "chem_compute_project_workflow" and arguments.get("action") in ("create", "acknowledge")
    ):
        return None, None
    host_thread_id, error = _host_thread(app)
    if error:
        return None, error

    explicit_present = "codex_thread_id" in arguments
    explicit_thread_id = (
        _validated_thread_id(arguments.get("codex_thread_id"), source="argument")
        if explicit_present
        else None
    )
    if explicit_thread_id and host_thread_id and explicit_thread_id != host_thread_id:
        return None, {
            "code": "request_context_thread_id_conflict",
            "message": "codex_thread_id conflicts with the host-provided MCP request session identifier.",
            "details": {
                "argument_thread_id": explicit_thread_id,
                "request_context_thread_id": host_thread_id,
            },
        }
    if host_thread_id:
        return host_thread_id, None
    # A tool argument is not evidence of the current SDK session. Keep the
    # submission path alive, but force monitor registration to report an
    # unbound session instead of targeting an arbitrary thread.
    # An explicit empty value prevents project_background's legacy environment
    # fallback. Slurm registration will then return a binding failure.
    return "", None


def _register_direct_slurm_submit_monitor(
    arguments: Mapping[str, object], payload: JsonDict, *, codex_thread_id: str | None
) -> None:
    """Attach follow-up to a direct domain submit using only returned IDs."""
    # A refused request with no job ID has no submission to preserve.
    ids: list[str] = []

    def collect(value: object) -> None:
        if isinstance(value, Mapping):
            status = str(value.get("status") or "").lower()
            if status in {"submission_result_unknown", "uncertain", "blocked", "block", "rejected"}:
                return
            blockers = value.get("blockers")
            if isinstance(blockers, (list, tuple)) and "scheduler_receipt_unconfirmed" in blockers:
                return
            if value.get("submission_performed") is not False and status not in {"failed", "error"}:
                raw = value.get("job_ids")
                items = list(raw) if isinstance(raw, (list, tuple)) else []
                items.extend((value.get("job_id"), value.get("scheduler_job_id")))
                ids.extend(job for item in items if (job := submission_job_id(item)))
            for key in ("result", "submission", "submissions", "tasks"):
                collect(value.get(key))
        elif isinstance(value, (list, tuple)):
            for item in value:
                collect(item)

    collect(payload)
    job_ids = list(dict.fromkeys(ids))
    if not job_ids:
        return

    monitor_requested = arguments.get("background_monitor", True)
    if type(monitor_requested) is not bool:
        payload["background_monitor"] = {
            "status": "failed",
            "reason": "background_monitor_invalid",
            "submission_preserved": True,
        }
        return
    if not monitor_requested:
        payload["background_monitor"] = {
            "status": "skipped",
            "reason": "background_monitor_disabled",
            "submission_preserved": True,
        }
        return
    project_root = optional_string(arguments.get("project_root"))
    if not project_root:
        payload["background_monitor"] = {
            "status": "failed",
            "reason": "project_root_required_for_background_monitor",
            "submission_preserved": True,
        }
        return

    submitted = {
        "scheduler": "slurm",
        "submission_performed": True,
        "job_ids": job_ids,
        "job_id": job_ids[0],
        "task_record_path": payload.get("task_record_path"),
        "task_record_paths": payload.get("task_record_paths"),
        "task_record_ref": payload.get("task_record_ref"),
        "task_record_refs": payload.get("task_record_refs"),
    }
    from project_background import register_submission_monitor

    monitor_arguments = {
        **dict(arguments),
        "project_root": project_root,
        "execute": True,
        "backend": arguments.get("backend", "remote"),
        "target": arguments.get("target"),
        "codex_thread_id": codex_thread_id or "",
    }
    payload["background_monitor"] = register_submission_monitor(monitor_arguments, submitted)


async def _handle_sdk_call_tool(
    app: Server,
    server: str,
    tools: dict[str, ToolSpec],
    name: str,
    arguments: dict[str, Any] | None,
    *,
    local_batch_limiter: anyio.CapacityLimiter | None = None,
) -> mcp_types.CallToolResult | JsonDict:
    call_arguments = dict(arguments or {})
    execution_mode = call_arguments.pop("execution_mode", None)
    canonical_tool = normalize_tool_call_name(server, name, tools)
    # The router validates and consumes this field when invoking the domain
    # tool. Removing it here would start a new attempt on every lifecycle step.
    routed = server == "compute" and canonical_tool == "chem_compute_call_tool"
    execution_binding = (
        call_arguments.get("execution_binding")
        if routed
        else call_arguments.pop("execution_binding", None)
    )
    if server == "compute" and canonical_tool == "chem_compute_project_analyze":
        call_arguments.setdefault(
            "receipt_detail", "full" if call_arguments.get("include_force_reference") else "summary"
        )
    binding_tool = canonical_tool
    binding_arguments: Mapping[str, object] = call_arguments
    nested_arguments: dict[str, object] | None = None
    if routed:
        if "batch" in call_arguments and execution_binding is not None:
            return mcp_error_call_result(
                {
                    "requested_tool": name,
                    "canonical_tool": canonical_tool,
                    "compatibility_alias_used": name != canonical_tool,
                    "handler_executed": False,
                    "call_status": "error",
                    "result_status": "failed",
                    "payload": None,
                    "error": canonical_mcp_error(
                        code="invalid_local_batch",
                        message="Local batches cannot bind execution attempts.",
                    ),
                }
            )
        nested_server = normalize_compute_server_name(call_arguments.get("server"))
        nested_name = str(call_arguments.get("tool") or "").strip()
        # Cursor persistence is internal parser state. Ordinary batches must
        # still advance it, but client-held result versions cannot stand in for it.
        if (
            call_arguments.get("result_versions") or "known_result_versions" in call_arguments
        ) and (_writes_batch_cursor(nested_server, nested_name, call_arguments)):
            return mcp_error_call_result(
                {
                    "requested_tool": name,
                    "canonical_tool": canonical_tool,
                    "compatibility_alias_used": name != canonical_tool,
                    "handler_executed": False,
                    "call_status": "error",
                    "result_status": "failed",
                    "payload": None,
                    "error": canonical_mcp_error(
                        code="invalid_local_batch",
                        message="Omit result_versions and known_result_versions for persistent cursors. "
                        "Use if_observation_version per item or set persistent_cursor=false.",
                    ),
                }
            )
        possible_binding = normalize_tool_call_name(nested_server, nested_name, _BINDING_CANDIDATES)
        binding_tool = nested_name
        if nested_server in SERVER_CHOICES and possible_binding in _BINDING_CANDIDATES:
            nested_tools = await anyio.to_thread.run_sync(
                dispatch_tools, nested_server, build_tools
            )
            binding_tool = normalize_tool_call_name(nested_server, nested_name, nested_tools)
        raw_nested_arguments = call_arguments.get("arguments")
        if isinstance(raw_nested_arguments, dict):
            nested_arguments = dict(raw_nested_arguments)
            binding_arguments = nested_arguments
    try:
        thread_id, binding_error = _sdk_request_thread_binding(app, binding_tool, binding_arguments)
    except ValueError as exc:
        return mcp_error_call_result(
            {
                "requested_tool": name,
                "canonical_tool": canonical_tool,
                "compatibility_alias_used": name != canonical_tool,
                "handler_executed": False,
                "call_status": "error",
                "result_status": "failed",
                "payload": None,
                "error": canonical_mcp_error(
                    code=str(exc),
                    message="The host-provided MCP request session identifier is invalid.",
                ),
            }
        )
    if binding_error is not None:
        return mcp_error_call_result(
            {
                "requested_tool": name,
                "canonical_tool": canonical_tool,
                "compatibility_alias_used": name != canonical_tool,
                "handler_executed": False,
                "call_status": "error",
                "result_status": "failed",
                "payload": None,
                "error": canonical_mcp_error(
                    code=str(binding_error["code"]),
                    message=str(binding_error["message"]),
                    details=binding_error.get("details"),
                ),
            }
        )
    if canonical_tool in _REQUEST_CONTEXT_BINDING_TOOLS and not (
        canonical_tool == "chem_compute_background_monitor"
        and call_arguments.get("action") != "start"
    ):
        call_arguments["codex_thread_id"] = thread_id
    elif nested_arguments is not None and binding_tool in _REQUEST_CONTEXT_BINDING_TOOLS and not (
        binding_tool == "chem_compute_background_monitor"
        and nested_arguments.get("action", "start") != "start"
    ):
        nested_arguments["codex_thread_id"] = thread_id
        call_arguments["arguments"] = nested_arguments

    local_batch = (
        server == "compute"
        and canonical_tool == "chem_compute_call_tool"
        and "batch" in call_arguments
    )

    def invoke() -> JsonDict:
        token = (
            local_read_check_cancelled.set(anyio.from_thread.check_cancelled)
            if local_batch
            else None
        )
        try:
            with sdk_monitor_thread_binding(thread_id or None):
                outcome = invoke_mcp_tool(
                    server,
                    name,
                    tools,
                    call_arguments,
                    execution_mode=execution_mode,
                    execution_binding=execution_binding
                    if not routed and isinstance(execution_binding, dict)
                    else None,
                )
                if binding_tool in _DIRECT_SLURM_SUBMIT_TOOLS and outcome.get("call_status") == "ok":
                    payload = outcome.get("payload")
                    if isinstance(payload, dict):
                        source_arguments = nested_arguments if nested_arguments is not None else call_arguments
                        _register_direct_slurm_submit_monitor(
                            source_arguments, payload, codex_thread_id=thread_id
                        )
                return outcome
        finally:
            if token is not None:
                local_read_check_cancelled.reset(token)

    outcome = await anyio.to_thread.run_sync(
        invoke, limiter=local_batch_limiter if local_batch else None
    )
    if outcome["call_status"] == "error":
        return mcp_error_call_result(outcome)
    receipt_arguments = nested_arguments if nested_arguments is not None else call_arguments
    payload = outcome["payload"]
    read_requests = (
        _local_read_requests(payload, call_arguments, execution_binding)
        if server == "compute" and canonical_tool == "chem_compute_call_tool"
        else None
    )
    if read_requests:
        # The worker owns its bounded cleanup. Avoid serializing an abandoned read receipt.
        await anyio.lowlevel.checkpoint_if_cancelled()

    def render() -> mcp_types.CallToolResult:
        rendered = payload
        if (
            read_requests
            and local_batch
            and (call_arguments.get("result_versions") or "known_result_versions" in call_arguments)
        ):
            binding = _digest(
                [
                    runtime_server_version(),
                    _schema_scope(),
                    payload["server"],
                    payload["canonical_tool"],
                    payload["execution_mode"],
                    call_arguments.get("fields"),
                ]
            )
            rendered = project_local_batch_versions(
                payload,
                known=call_arguments.get("known_result_versions", {}),
                binding=binding,
                project_roots=dict(
                    zip(
                        (item["id"] for item in call_arguments["batch"]),
                        (request.get("project_root") for request in read_requests),
                        strict=True,
                    )
                ),
            )
        return mcp_success_call_result(
            rendered,
            full_receipt=receipt_arguments.get("receipt_detail") == "full",
            summarize_command_preview=(
                routed
                and call_arguments.get("text_mode") != "full"
                and "fields" not in call_arguments
                and "result_ref" not in call_arguments
            ),
            summarize_discovery_text=(
                server == "compute"
                and canonical_tool == "chem_compute_list_tools"
                and call_arguments.get("text_mode") == "summary"
            ),
            summarize_local_read_text=bool(read_requests)
            and call_arguments.get("text_mode") == "summary",
        )

    reply = await anyio.to_thread.run_sync(render, limiter=local_batch_limiter) if local_batch else render()
    if server == "compute" and isinstance(reply, mcp_types.CallToolResult) and not reply.isError:
        # Desktop hosts without a control socket can carry one pending alert
        # on the bound thread's next response. Never alter the tool payload.
        if thread_id is None:
            try:
                thread_id, _ = _host_thread(app)
            except ValueError:
                return reply
        if thread_id and (alert := await anyio.to_thread.run_sync(take_for_reply, thread_id)):
            reply.content.append(mcp_types.TextContent(type="text", text=alert))
    return reply


async def run_sdk_mcp_server(server: str) -> None:
    load_tools = partial(dispatch_tools, server, build_tools)
    active_batches = anyio.CapacityLimiter(4)
    admitted_batches = anyio.CapacityLimiter(8)

    async def handler(app, route, tools, name, arguments):
        is_batch = (
            route == "compute"
            and arguments is not None
            and "batch" in arguments
            and normalize_tool_call_name(route, name, tools) == "chem_compute_call_tool"
        )
        if not is_batch:
            return await _handle_sdk_call_tool(app, route, tools, name, arguments)
        try:
            admitted_batches.acquire_nowait()
        except anyio.WouldBlock:
            return mcp_error_call_result(
                {
                    "requested_tool": name,
                    "canonical_tool": "chem_compute_call_tool",
                    "compatibility_alias_used": name != "chem_compute_call_tool",
                    "handler_executed": False,
                    "call_status": "error",
                    "result_status": "failed",
                    "payload": None,
                    "error": canonical_mcp_error(
                        code="local_batch_busy",
                        message="Retry the batch after an outstanding batch finishes.",
                        retryable=True,
                        details={
                            "max_active_batches": active_batches.total_tokens,
                            "max_admitted_batches": admitted_batches.total_tokens,
                        },
                    ),
                }
            )
        try:
            return await _handle_sdk_call_tool(
                app,
                route,
                tools,
                name,
                arguments,
                local_batch_limiter=active_batches,
            )
        finally:
            admitted_batches.release()

    await serve_sdk_mcp(server, load_tools, handler, runtime_server_version())
