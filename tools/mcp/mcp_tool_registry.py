"""Resolve each existing tool catalog on demand, without importing the startup host."""
from __future__ import annotations

from collections.abc import Callable

import mcp_loader
from chem_mcp_shared import ToolSpec
from mcp_loader import load_server_module_tools
from mcp_profiles import SERVER_MODULES


def dispatch_tools(
    server: str, catalog: Callable[[str], dict[str, ToolSpec]]
) -> dict[str, ToolSpec]:
    """Share discovery's raw catalog and refresh boundary, never a call or decision."""
    from mcp_discovery import _MCP_DISCOVERY_CACHE_LOCK, _mcp_discovery_catalog

    with _MCP_DISCOVERY_CACHE_LOCK:
        return _mcp_discovery_catalog(server, catalog, mcp_loader.load_server_module)


def build_tools(server: str) -> dict[str, ToolSpec]:
    if server == "compute":
        from mcp_router_catalog import compute_router_tools

        return {tool.name: tool for tool in compute_router_tools()}
    if server == "design-kb":
        from mcp_design_knowledge import design_kb_tools

        return {tool.name: tool for tool in design_kb_tools()}
    if server == "legacy-reuse":
        from mcp_legacy_reuse import legacy_reuse_tools

        return {tool.name: tool for tool in legacy_reuse_tools()}
    if server == "local-runtime":
        from mcp_local_runtime import local_runtime_tools

        return {tool.name: tool for tool in local_runtime_tools()}
    if server == "wsl-runtime":
        from mcp_wsl_runtime import wsl_runtime_tools

        return {tool.name: tool for tool in wsl_runtime_tools()}
    if server == "remote-cluster":
        from mcp_remote_operations import remote_cluster_tools

        return {tool.name: tool for tool in remote_cluster_tools()}
    if server == "remote-transfer":
        from mcp_transfer_catalog import remote_transfer_tools

        return {tool.name: tool for tool in remote_transfer_tools()}
    if server == "vaspkit-vtst":
        from mcp_vaspkit_tools import vaspkit_vtst_tools

        return {tool.name: tool for tool in vaspkit_vtst_tools()}
    if server in SERVER_MODULES:
        return {tool.name: tool for tool in load_server_module_tools(server)}
    raise ValueError(f"unknown server: {server}")
