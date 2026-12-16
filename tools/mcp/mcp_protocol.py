"""SDK stdio lifecycle; dispatch and tool bindings are supplied by the host."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import anyio
from chem_compute_core.execution_mode import configured_execution_mode
from chem_compute_ops.sqlite_durable_state_store import DurableStateIntegrityError
from chem_mcp_shared import JsonDict, ToolSpec
from mcp.server import InitializationOptions, NotificationOptions, Server
from mcp.server.stdio import stdio_server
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
    "tool gap. Reconcile uncertain submissions before retrying."
)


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
        mode = configured_execution_mode().value
        if mode not in schemas:
            async with registration:
                if mode not in schemas:
                    schemas[mode] = await anyio.to_thread.run_sync(
                        lambda: [
                            mcp_sdk_tool(server, registered[name]) for name in sorted(registered)
                        ]
                    )
        return schemas[mode]

    @app.call_tool(validate_input=False)
    async def call_tool(
        name: str, arguments: dict[str, Any] | None
    ) -> mcp_types.CallToolResult | JsonDict:
        return await call_tool_handler(app, server, await registered_tools(), name, arguments)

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
