"""MCP server aliases and cached tool discovery without business handlers."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Any

import mcp_loader
from chem_compute_core.execution_mode import (
    ExecutionMode,
    active_execution_mode,
    configured_execution_mode,
    normalize_execution_mode,
)
from chem_mcp_shared import JsonDict
from mcp_identity import runtime_server_version as runtime_server_version
from mcp_profiles import MCP_DISCOVERY_DETAILS as MCP_DISCOVERY_DETAILS
from mcp_profiles import MCP_DISCOVERY_STAGE_TOOLS as MCP_DISCOVERY_STAGE_TOOLS
from mcp_profiles import SERVER_CHOICES as SERVER_CHOICES
from mcp_results import canonical_mcp_error as canonical_mcp_error
from mcp_schemas import _mcp_discovery_detail as _mcp_discovery_detail
from mcp_schemas import mcp_tool_discovery_row as mcp_tool_discovery_row
from mcp_schemas import normalize_tool_call_name as normalize_tool_call_name


def compute_domain_servers() -> list[str]:
    return [server for server in SERVER_CHOICES if server != "compute"]


def normalize_compute_server_name(value: Any) -> str:
    # Accept the underscore spelling used by MCP tool names before removing
    # the optional router prefix and suffix.
    text = str(value or "").strip().replace("_", "-")
    if text.startswith("chem-"):
        text = text[len("chem-") :]
    if text.endswith("-mcp"):
        text = text[: -len("-mcp")]
    aliases = {
        "remote": "remote-cluster",
        "remote-cluster": "remote-cluster",
        "cluster": "remote-cluster",
        "slurm": "remote-cluster",
        "transfer": "remote-transfer",
        "remote-transfer": "remote-transfer",
        "compute": "compute",
        "md": "md-engine",
        "literature": "literature-source",
    }
    return aliases.get(text, text)


def raw_compute_server_name(value: Any) -> str:
    text = str(value or "").strip()
    if text.startswith("chem-"):
        text = text[len("chem-") :]
    if text.endswith("-mcp"):
        text = text[: -len("-mcp")]
    return text.replace("_", "-")


def suggest_compute_server(server: str) -> str | None:
    if server in {"remote", "cluster", "slurm"}:
        return "remote-cluster"
    if server in {"gauss", "g16"}:
        return "gaussian"
    if server in {"xfer", "transfer"}:
        return "remote-transfer"
    for available in compute_domain_servers():
        if server and (server in available or available in server):
            return available
    return None


def chem_compute_list_servers(arguments: JsonDict) -> JsonDict:
    servers = compute_domain_servers()
    metadata = {
        "access": "chem_compute_internal_route",
        "recommended_entrypoint": "chem-compute",
        "separate_mcp_registration": False,
    }
    return {
        "contract_version": "chem.mcp.router.v1",
        "server_version": runtime_server_version(),
        "status": "ok",
        "servers": servers,
        "server_count": len(servers),
        "router_server": "chem-compute",
        "router_only": True,
        **({"shared_metadata": metadata} if arguments.get("compact") is True else {
            "server_metadata": {server: metadata.copy() for server in servers}
        }),
        "boundary": (
            "register only chem-compute; these are internal engine/domain routes discovered and invoked "
            "through the same MCP session"
        ),
        "can_promote_to_success": False,
    }


@dataclass(frozen=True)
class _MCPDiscoveryView:
    available_names: tuple[str, ...]
    tool_count: int = 0
    rows_json: str = "[]"
    schema_version: str | None = None


_MCP_DISCOVERY_CACHE_LOCK = Lock()
_DEFAULT_LOADER = mcp_loader.load_server_module


def _schema_slot(arguments: JsonDict, mode: ExecutionMode, catalog: Callable):
    """Persist only exact public schema requests. Never deserialize a handler."""
    from mcp_tool_registry import build_tools

    root = os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT")
    if (not root or not Path(root).is_absolute() or mode is ExecutionMode.CONTROLLED
            or catalog is not build_tools or mcp_loader.load_server_module is not _DEFAULT_LOADER
            or not any(k in arguments for k in ("tool", "tools", "selections"))):
        return None
    directory = Path(root) / "mcp-schemas"
    if directory.is_symlink():
        return None
    # Preserve grouped selection order. A runtime change invalidates old definitions.
    request = {k: v for k, v in arguments.items() if k not in ("refresh", "if_schema_version")}
    key = hashlib.sha256(json.dumps([
        runtime_server_version(), sys.version, mode.value, request,
    ]).encode()).hexdigest()
    return directory / (key[:2] + ".json"), key


def _read_schemas(path: Path, key: str) -> JsonDict | None:
    try:
        if path.is_symlink() or path.stat().st_size > 2_000_000:
            return None
        digest, body = path.read_bytes().split(b"\n", 1)
        if digest != hashlib.sha256(key.encode() + body).hexdigest().encode():
            return None
        result = json.loads(body)
        if isinstance(result, dict) and result.get("schema_version") and result.get("tools"):
            return result
    except (OSError, ValueError, RecursionError):
        pass
    return None


def _save_schemas(path: Path, key: str, result: JsonDict) -> None:
    body = json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode()
    if len(body) > 1_999_900:
        return
    temporary = None
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(hashlib.sha256(key.encode() + body).hexdigest().encode() + b"\n" + body)
        temporary.replace(path)
    except OSError:
        if temporary is not None:
            from contextlib import suppress

            with suppress(OSError):
                temporary.unlink(missing_ok=True)


@lru_cache(maxsize=64)
def _mcp_discovery_catalog(server: str, catalog: Callable, loader: Callable) -> dict:
    # The catalog can delegate through a scoped loader. Never reuse its tools
    # (or derived schemas) after that loader has been replaced.
    return catalog(server)


def _clear_discovery_caches() -> None:
    _mcp_discovery_view.cache_clear()
    _mcp_discovery_catalog.cache_clear()


def _canonical_group(
    server: str, names: list[str], catalog: Callable, loader: Callable
) -> tuple[str, ...]:
    available = _mcp_discovery_catalog(server, catalog, loader)
    return tuple(dict.fromkeys(
        normalize_tool_call_name(server, name.strip(), available) for name in names
    ))


@lru_cache(maxsize=64)
def _mcp_discovery_view(
    server: str,
    mode: ExecutionMode,
    stage: str | None,
    requested_tool: str | tuple[str, ...] | None,
    detail: str,
    catalog: Callable,
    loader: Callable,
    query: str | None = None,
) -> _MCPDiscoveryView:
    available_tools = _mcp_discovery_catalog(server, catalog, loader)
    available_names = tuple(sorted(available_tools))
    selected_names = available_names
    canonical_tool = None
    if requested_tool is not None:
        canonical_tool = requested_tool
        selected_names = (requested_tool,) if isinstance(requested_tool, str) else requested_tool
        if any(name not in available_tools for name in selected_names):
            return _MCPDiscoveryView(available_names)
    if stage is not None:
        selected_names = tuple(
            name for name in selected_names if name in MCP_DISCOVERY_STAGE_TOOLS[stage]
        )
    if query:
        terms = query.casefold().split()

        def matches(name: str) -> bool:
            text = f"{name} {available_tools[name].description}".casefold()
            return all(term in text for term in terms)

        selected_names = tuple(filter(matches, selected_names))
    rows = [
        mcp_tool_discovery_row(server, available_tools[name], mode=mode, detail=detail)
        for name in selected_names
    ]
    rows_json = json.dumps(rows, ensure_ascii=False, separators=(",", ":"))
    # This single MCP catalog is keyed by its actual execution mode, query and schemas.
    selection = json.dumps(
        [
            runtime_server_version(), server, mode.value, canonical_tool, stage, detail,
            available_names, *([query] if query else []),
        ]
    )
    schema_version = hashlib.sha256((selection + rows_json).encode()).hexdigest()
    return _MCPDiscoveryView(available_names, len(selected_names), rows_json, schema_version)


def _selected_tools(
    arguments: JsonDict, result: JsonDict, mode: ExecutionMode, catalog: Callable
) -> JsonDict:
    """Reuse named views, never enumerate unrelated servers or decode unchanged schemas."""
    groups = arguments["selections"]
    invalid = canonical_mcp_error(
        code="invalid_tool_selection",
        message="Use selections alone with 1-32 tool names grouped by distinct servers.",
    )
    if (
        not isinstance(groups, dict) or not 1 <= len(groups) <= 32
        or any(key in arguments for key in ("tool", "tools", "server", "stage", "query"))
    ):
        return dict(result, error=invalid)
    requests = {}
    count = 0
    for raw_server, names in groups.items():
        server = normalize_compute_server_name(raw_server)
        if server not in SERVER_CHOICES:
            return dict(result, error=canonical_mcp_error(
                code="unknown_server", message="Unknown server in selections.",
                details={"server": raw_server, "suggested_server": suggest_compute_server(server)},
            ))
        if (
            server in requests or not isinstance(names, list) or not 1 <= len(names) <= 32 - count
            or not all(isinstance(name, str) and name.strip() for name in names)
        ):
            return dict(result, error=invalid)
        count += len(names)
        requests[server] = names

    views = {}
    refresh = arguments.get("refresh") is True
    with _MCP_DISCOVERY_CACHE_LOCK:
        if refresh:
            _clear_discovery_caches()
        loader = mcp_loader.load_server_module
        for server, names in requests.items():
            canonical = _canonical_group(server, names, catalog, loader)
            view = _mcp_discovery_view(server, mode, None, canonical, result["detail"], catalog, loader)
            if view.schema_version is None:
                from difflib import get_close_matches

                missing = next(name for name in canonical if name not in view.available_names)
                return dict(result, error=canonical_mcp_error(
                    code="unknown_tool", message="Unknown tool in selections.",
                    details={"server": server, "canonical_tool": missing,
                             "suggestions": get_close_matches(missing, view.available_names, n=5)},
                ))
            views[server] = view

    version = hashlib.sha256("".join(v.schema_version for v in views.values()).encode()).hexdigest()
    unchanged = not refresh and arguments.get("if_schema_version") == version
    rows = [] if unchanged else [
        {**row, "server": server,
         "call_with": "direct" if server == "compute" else "chem_compute_call_tool"}
        for server, view in views.items() for row in json.loads(view.rows_json)
    ]
    return dict(
        result, status="ok", server="multiple", requested_server=None,
        available_tool_count=sum(len(v.available_names) for v in views.values()),
        schema_version=version, not_modified=unchanged, tools=rows, tool_count=len(rows),
    )


def chem_compute_list_tools(arguments: JsonDict, *, catalog: Callable) -> JsonDict:
    raw_server = raw_compute_server_name(arguments.get("server"))
    server = normalize_compute_server_name(arguments.get("server"))
    requested_tool = str(arguments.get("tool") or "").strip() or None
    stage = str(arguments.get("stage") or "").strip().lower() or None
    if raw_server == "md" and stage == "analyze":
        server = "md-analysis"
    result: JsonDict = {
        "contract_version": "chem.mcp.discovery.v1",
        "status": "error",
        "requested_server": raw_server,
        "server": server,
        "server_alias_used": raw_server if raw_server and raw_server != server else None,
        "requested_tool": requested_tool,
        "tool_count": 0,
        "available_tool_count": 0,
        "tools": [],
        "execution_mode": None,
        "detail": None,
        "error": None,
        "can_promote_to_success": False,
    }
    try:
        execution_mode = normalize_execution_mode(
            arguments.get("execution_mode"),
            default=active_execution_mode() or configured_execution_mode(),
        )
        detail = _mcp_discovery_detail(arguments)
    except ValueError as exc:
        invalid_mode = "execution mode" in str(exc)
        result["error"] = canonical_mcp_error(
            code="invalid_execution_mode" if invalid_mode else "invalid_discovery_detail",
            message=str(exc),
            details=(
                {"allowed_modes": [item.value for item in ExecutionMode]}
                if invalid_mode else {"allowed_details": list(MCP_DISCOVERY_DETAILS)}
            ),
        )
        return result
    result.update(execution_mode=execution_mode.value, detail=detail)
    slot = _schema_slot(arguments, execution_mode, catalog)
    if slot and arguments.get("refresh") is not True:
        cached = _read_schemas(*slot)
        if cached is not None:
            if arguments.get("if_schema_version") == cached["schema_version"]:
                cached.update(tools=[], tool_count=0, not_modified=True)
            return dict(cached, schema_reused=True)
    response = _discover(arguments, result, execution_mode, catalog, stage)
    if slot and response["status"] == "ok" and response["tools"]:
        _save_schemas(*slot, response)
    return response


def _discover(
    arguments: JsonDict, result: JsonDict, execution_mode: ExecutionMode, catalog: Callable,
    stage: str | None,
) -> JsonDict:
    raw_server = result["requested_server"]
    server = result["server"]
    requested_tool = result["requested_tool"]
    detail = result["detail"]
    if "selections" in arguments:
        return _selected_tools(arguments, result, execution_mode, catalog)
    query = arguments.get("query")
    if "query" in arguments and (
        not isinstance(query, str) or not query.strip() or len(query) > 128
        or "tool" in arguments or "tools" in arguments
    ):
        return dict(result, error=canonical_mcp_error(
            code="invalid_tool_selection",
            message="Use a nonempty query of up to 128 characters without tool or tools.",
        ))
    if stage is not None and stage not in MCP_DISCOVERY_STAGE_TOOLS:
        result["error"] = canonical_mcp_error(
            code="invalid_discovery_stage",
            message="The requested Chem Compute workflow stage is not available.",
            details={"allowed_stages": list(MCP_DISCOVERY_STAGE_TOOLS)},
        )
        return result
    if server not in SERVER_CHOICES:
        result["error"] = canonical_mcp_error(
            code="unknown_server",
            message="The requested Chem Compute MCP server is not available.",
            details={
                "suggested_server": suggest_compute_server(raw_server),
                "available_servers": ["chem-compute", *compute_domain_servers()],
            },
        )
        return result
    group = arguments.get("tools")
    if "tools" in arguments:
        if ("tool" in arguments or not isinstance(group, list) or not 1 <= len(group) <= 32
                or not all(isinstance(name, str) and name.strip() for name in group)):
            result["error"] = canonical_mcp_error(
                code="invalid_tool_selection", message="Use tool or a list of 1-32 tools.",
                details={},
            )
            return result
        result["requested_tools"] = group
    refresh = arguments.get("refresh") is True
    with _MCP_DISCOVERY_CACHE_LOCK:
        if refresh:
            _clear_discovery_caches()
        loader = mcp_loader.load_server_module
        if requested_tool is not None:
            requested_tool = normalize_tool_call_name(
                server, requested_tool, _mcp_discovery_catalog(server, catalog, loader))
        selection = _canonical_group(server, group, catalog, loader) if group else requested_tool
        view = _mcp_discovery_view(server, execution_mode, stage, selection, detail, catalog, loader, query)
    result["available_tool_count"] = len(view.available_names)
    if view.schema_version is None:
        result["error"] = canonical_mcp_error(
            code="unknown_tool",
            message="The requested Chem Compute MCP tool is not available.",
            details={
                "canonical_tool": next((n for n in selection if n not in view.available_names),
                                       None) if group else requested_tool,
                "available_tools": list(view.available_names),
            },
        )
        return result
    not_modified = not refresh and arguments.get("if_schema_version") == view.schema_version
    result.update(
        status="ok",
        tool_count=0 if not_modified else view.tool_count,
        tools=[] if not_modified else json.loads(view.rows_json),
        stage=stage,
        schema_version=view.schema_version,
        not_modified=not_modified,
        call_with="direct" if server == "compute" else "chem_compute_call_tool",
    )
    if query and view.tool_count == 0:
        result["empty_reason"] = "query_matches_no_tools"
    elif stage is not None and view.tool_count == 0:
        result["empty_reason"] = "stage_filter_matches_no_tools"
        result["next_call"] = {
            "tool": "chem_compute_list_tools",
            "arguments": {
                "server": "chem-compute" if server == "compute" else server,
                "detail": "full" if selection else "index",
                **({"tools": group} if group else {}),
                **({"tool": requested_tool} if requested_tool else {}),
            },
        }
    return result
