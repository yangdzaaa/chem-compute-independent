"""SDK stdio lifecycle; dispatch and tool bindings are supplied by the host."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import Any

import anyio
from chem_compute_core.execution_mode import configured_execution_mode
from chem_compute_ops.sqlite_durable_state_store import DurableStateIntegrityError
from chem_mcp_shared import JsonDict, ToolSpec
from mcp.server import InitializationOptions, NotificationOptions, Server
from mcp.server.stdio import stdio_server
from mcp_delivery import bounded_reply
from mcp_schemas import mcp_sdk_tool as mcp_sdk_tool
from monitor_storage import database_unavailable
from project_background import recover_background_monitors
from project_worker import recover_project_workflows

from mcp import types as mcp_types

_COMPUTE_INSTRUCTIONS = (
    "Use Chem Compute MCP first for every calculation operation, including read-only "
    "inspection, submission, monitoring, file transfer and collection. Use the matching "
    "project or domain tool and correct request errors using its live schema. Direct SSH "
    "is a fallback only for the same authorized operation and scope after a demonstrated "
    "tool gap. Reconcile uncertain submissions before retrying. Read structuredContent once. "
    "If delivery.inline is false, use delivery.next_call with result_path for exact fields. "
    "Never repeat an action to expand a preview."
)


def _bounded_client(app: Server) -> bool:
    """Codex consumes structuredContent. Text-only clients retain the normal SDK encoding."""
    mode = os.environ.get("CHEM_COMPUTE_RESPONSE_MODE", "auto")
    if mode in {"full", "bounded"}:
        return mode == "bounded"
    client = getattr(app.request_context.session, "client_params", None)
    return "codex" in str(getattr(getattr(client, "clientInfo", None), "name", "")).lower()


def _discovery_defaults(name: str, arguments: JsonDict | None) -> JsonDict | None:
    """Keep every tool reachable without injecting an entire catalog by default."""
    if name == "chem_compute_list_servers":
        return {"compact": True, **(arguments or {})}
    if name != "chem_compute_list_tools" or not arguments:
        return arguments
    if any(k in arguments for k in ("tool", "tools", "selections")):
        return {"detail": "input", **arguments}
    if "server" in arguments:
        return {"limit": 16, **arguments}
    return arguments


def _advertise_delivery(tool: mcp_types.Tool) -> mcp_types.Tool:
    schema = tool.outputSchema
    if schema is not None:
        # Keep local references relative to the schema root.
        definitions = {k: v for k, v in schema.items() if k in {"definitions", "$defs"}}
        tool.outputSchema = {
            "type": "object", **definitions, "anyOf": [
                {k: v for k, v in schema.items() if k not in definitions},
                {"required": ["delivery", "can_promote_to_success"], "properties": {
                    "delivery": {"type": "object", "required": ["inline", "sha256", "storage"]},
                    "can_promote_to_success": {"const": False},
                }},
            ],
        }
    return tool


def _recover_persisted_work(server: str) -> None:
    try:
        recover_background_monitors()
    except DurableStateIntegrityError as exc:
        reason = (
            "task database unavailable"
            if database_unavailable(exc)
            else "task database read failed"
        )
        logging.getLogger(__name__).warning("Monitor recovery deferred: %s", reason)
    if server == "compute":
        recover_project_workflows()


async def run_sdk_mcp_server(
    server: str,
    load_tools: Callable[[], dict[str, ToolSpec]],
    call_tool_handler: Callable,
    server_version: str,
) -> None:
    server_name = "chem-compute" if server == "compute" else f"chem-{server}-mcp"
    app = Server(server_name)
    tools: dict[str, ToolSpec] | None = None
    schemas: dict[str, list[mcp_types.Tool]] = {}
    registration = anyio.Lock()

    async def registered_tools() -> dict[str, ToolSpec]:
        nonlocal tools
        if tools is None:
            async with registration:
                if tools is None:
                    tools = await anyio.to_thread.run_sync(load_tools)
        return tools

    @app.list_tools()
    async def list_tools() -> list[mcp_types.Tool]:
        registered = await registered_tools()
        bounded = server == "compute" and _bounded_client(app)
        mode = configured_execution_mode().value + ("-bounded" if bounded else "")
        if mode not in schemas:
            async with registration:
                if mode not in schemas:
                    schemas[mode] = await anyio.to_thread.run_sync(
                        lambda: [
                            mcp_sdk_tool(server, registered[name]) for name in sorted(registered)
                        ]
                    )
                    if bounded:
                        schemas[mode] = [_advertise_delivery(tool) for tool in schemas[mode]]
        return schemas[mode]

    @app.call_tool(validate_input=False)
    async def call_tool(
        name: str, arguments: dict[str, Any] | None
    ) -> mcp_types.CallToolResult | JsonDict:
        bounded = server == "compute" and _bounded_client(app)
        if bounded:
            arguments = _discovery_defaults(name, arguments)
        result = await call_tool_handler(app, server, await registered_tools(), name, arguments)
        if bounded and isinstance(result, mcp_types.CallToolResult):
            options = arguments or {}
            return await anyio.to_thread.run_sync(
                lambda: bounded_reply(
                    result,
                    full_text=options.get("text_mode") == "full",
                    full_receipt=options.get("receipt_detail") == "full" or bool(options.get("fields")),
                )
            )
        return result

    async def recover() -> None:
        await anyio.to_thread.run_sync(_recover_persisted_work, server, abandon_on_cancel=True)

    async with (
        stdio_server() as (read_stream, write_stream),
        anyio.create_task_group() as background,
    ):
        # The persisted registry can wait for its database while the MCP
        # transport continues to serve discovery and unrelated tools.
        background.start_soon(recover)
        try:
            await app.run(
                read_stream,
                write_stream,
                InitializationOptions(
                    server_name=server_name,
                    server_version=server_version,
                    instructions=_COMPUTE_INSTRUCTIONS if server == "compute" else None,
                    capabilities=app.get_capabilities(
                        notification_options=NotificationOptions(),
                        experimental_capabilities={},
                    ),
                ),
            )
        finally:
            background.cancel_scope.cancel()
