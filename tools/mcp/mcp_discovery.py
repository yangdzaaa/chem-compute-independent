"""MCP server aliases and cached tool discovery without business handlers."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import sys
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from difflib import get_close_matches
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
from mcp_paths import PROJECT_ROOT, RUNTIME_ROOT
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
        **(
            {"shared_metadata": metadata}
            if arguments.get("compact") is True
            else {"server_metadata": {server: metadata.copy() for server in servers}}
        ),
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
_DISCOVERY_SCOPE: str | None = None
_MAX_SCHEMA_BYTES = 2_000_000
_VERSION = re.compile(r"[a-f0-9]{64}\Z")
_SCHEMA_CONFIG_PATHS = (
    "CHEM_COMPUTE_STRUCTURE_REVIEW_CONFIG",
    "CHEM_COMPUTE_VASP_SUBMISSION_CONFIG",
)


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def _schema_scope() -> str:
    """Partition public schema reuse by the active local configuration and identity."""
    # Scope public version tokens to paths and policy. Never derive them from credentials.
    settings = {
        name: os.getenv(name)
        for name in (
            "CHEM_COMPUTE_EVIDENCE_ROOT",
            "CHEM_COMPUTE_AUTHORITY_DB",
            "CHEM_COMPUTE_TASK_AUTHORITY_SCHEMA",
            "CHEM_COMPUTE_AUTHORIZATION_TICKET_ROOT",
        )
    }
    for name in _SCHEMA_CONFIG_PATHS:
        value = os.getenv(name)
        if not value:
            continue
        # External configuration may be replaced at the same path.
        path = Path(value).absolute()
        try:
            stamp = path.stat()
            settings[name] = [
                str(path),
                stamp.st_dev,
                stamp.st_ino,
                stamp.st_mode,
                stamp.st_size,
                stamp.st_mtime_ns,
                stamp.st_ctime_ns,
            ]
        except OSError:
            settings[name] = [str(path), None]
    return _digest(
        [
            getattr(os, "geteuid", lambda: None)(),
            getattr(os, "getegid", lambda: None)(),
            sorted(getattr(os, "getgroups", tuple)()),
            str(Path.home()),
            str(PROJECT_ROOT),
            str(RUNTIME_ROOT),
            str(Path(os.getenv("CHEM_COMPUTE_PROJECT_ROOT") or Path.cwd()).resolve()),
            sys.prefix,
            sys.version,
            settings,
        ]
    )


@lru_cache(maxsize=1)
def _schema_runtime() -> str:
    from importlib.metadata import version

    from runtime_parity import runtime_content_sha256

    return _digest(
        [
            runtime_server_version(),
            runtime_content_sha256(RUNTIME_ROOT, PROJECT_ROOT / "packages"),
            str(RUNTIME_ROOT),
            str(PROJECT_ROOT),
            version("pydantic"),
            version("mcp"),
        ]
    )


def _schema_directory(mode: ExecutionMode, catalog: Callable) -> Path | None:
    """Persist only public definitions built by the unmodified runtime registry."""
    from mcp_tool_registry import build_tools

    root = os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT")
    if (
        not root
        or not Path(root).is_absolute()
        or mode is ExecutionMode.CONTROLLED
        or catalog is not build_tools
        or mcp_loader.load_server_module is not _DEFAULT_LOADER
        or not hasattr(os, "geteuid")
        or not hasattr(os, "O_NOFOLLOW")
    ):
        return None
    directory = Path(root) / "mcp-schemas"
    try:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = directory.lstat()
    except OSError:
        return None
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        return None
    return directory


def _schema_slot(
    directory: Path, server: str, name: str, mode: ExecutionMode, detail: str, scope: str
):
    # A bounded set of slots allows atomic replacement across runtime versions.
    address = _digest([scope, server, name, mode.value, detail])
    return directory / (address[:4] + ".json"), _digest([address, _schema_runtime()])


def _read_schemas(path: Path, key: str) -> JsonDict | None:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.geteuid()
                or info.st_mode & 0o077
                or info.st_size > _MAX_SCHEMA_BYTES
            ):
                return None
            digest, body = stream.read(_MAX_SCHEMA_BYTES + 1).split(b"\n", 1)
        if digest != hashlib.sha256(key.encode() + body).hexdigest().encode():
            return None
        result = json.loads(body)
        if (
            isinstance(result, dict)
            and isinstance(result.get("row"), dict)
            and isinstance(result.get("available"), list)
            and isinstance(result.get("schema_version"), str)
            and _VERSION.fullmatch(result["schema_version"])
        ):
            return result
    except (OSError, ValueError, RecursionError):
        pass
    return None


def _save_schemas(path: Path, key: str, result: JsonDict) -> None:
    body = json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode()
    if len(body) > _MAX_SCHEMA_BYTES - 65:
        return
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(hashlib.sha256(key.encode() + body).hexdigest().encode() + b"\n" + body)
        temporary.replace(path)
    except OSError:
        if temporary is not None:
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
    _named_tool.cache_clear()


def _use_discovery_scope(scope: str, refresh: bool) -> None:
    global _DISCOVERY_SCOPE
    if refresh or (_DISCOVERY_SCOPE is not None and scope != _DISCOVERY_SCOPE):
        _clear_discovery_caches()
    _DISCOVERY_SCOPE = scope


@dataclass(frozen=True)
class _NamedTool:
    name: str
    available: tuple[str, ...]
    row_json: str = ""
    schema_version: str = ""
    from_disk: bool = False


@lru_cache(maxsize=160)
def _named_tool(
    server: str,
    name: str,
    mode: ExecutionMode,
    detail: str,
    scope: str,
    catalog: Callable,
    loader: Callable,
    directory: Path | None,
    refresh: bool,
) -> _NamedTool:
    slot = _schema_slot(directory, server, name, mode, detail, scope) if directory else None
    saved = _read_schemas(*slot) if slot and not refresh else None
    if saved is not None:
        row, available = saved["row"], tuple(saved["available"])
        version = saved["schema_version"]
    else:
        tools = _mcp_discovery_catalog(server, catalog, loader)
        available = tuple(sorted(tools))
        name = normalize_tool_call_name(server, name, tools)
        if name not in tools:
            return _NamedTool(name, available)
        row = mcp_tool_discovery_row(server, tools[name], mode=mode, detail=detail)
        version = _digest([scope, server, mode.value, detail, row])
        if slot:
            _save_schemas(*slot, {"row": row, "available": available, "schema_version": version})
    row_json = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
    return _NamedTool(row["name"], available, row_json, version, saved is not None)


def _client_tool_versions(arguments: JsonDict) -> dict[tuple[str, str], str]:
    if "known_tool_versions" not in arguments:
        return {}
    groups = arguments["known_tool_versions"]
    if (
        "if_schema_version" in arguments
        or not isinstance(groups, dict)
        or not 1 <= len(groups) <= 32
    ):
        raise ValueError(
            "Use known_tool_versions for exact tool selections without if_schema_version."
        )
    result: dict[tuple[str, str], str] = {}
    servers = set()
    for raw_server, tools in groups.items():
        server = normalize_compute_server_name(raw_server)
        if (
            server not in SERVER_CHOICES
            or server in servers
            or not isinstance(tools, dict)
            or not 1 <= len(tools) <= 32 - len(result)
        ):
            raise ValueError("Use at most 32 known tool versions grouped by distinct servers.")
        servers.add(server)
        for name, version in tools.items():
            if (
                not isinstance(name, str)
                or not name.strip()
                or len(name) > 160
                or not isinstance(version, str)
                or not _VERSION.fullmatch(version)
            ):
                raise ValueError(
                    "Known versions require canonical tool names and lowercase SHA-256 digests."
                )
            result[server, name] = version
    return result


def _discovery_call(server: str, **arguments: Any) -> JsonDict:
    return {"tool": "chem_compute_list_tools", "arguments": {"server": server, **arguments}}


def _call_with(server: str) -> str:
    return "direct" if server == "compute" else "chem_compute_call_tool"


def _named_selection(
    arguments: JsonDict,
    result: JsonDict,
    requests: dict[str, list[str]],
    mode: ExecutionMode,
    catalog: Callable,
    stage: str | None = None,
) -> JsonDict:
    try:
        known = _client_tool_versions(arguments)
    except ValueError as exc:
        return dict(
            result, error=canonical_mcp_error(code="invalid_tool_versions", message=str(exc))
        )
    scope = _schema_scope()
    directory = _schema_directory(mode, catalog)
    detail = result["detail"]
    refresh = arguments.get("refresh") is True
    selected = {}
    available_by_server = {}
    grouped = "selections" in arguments
    with _MCP_DISCOVERY_CACHE_LOCK:
        _use_discovery_scope(scope, refresh)
        loader = mcp_loader.load_server_module
        for server, names in requests.items():
            for name in names:
                item = _named_tool(
                    server, name.strip(), mode, detail, scope, catalog, loader, directory, refresh
                )
                available_by_server[server] = item.available
                if not item.schema_version:
                    suggestions = get_close_matches(item.name, item.available, n=5)
                    return dict(
                        result,
                        available_tool_count=sum(map(len, available_by_server.values())),
                        error=canonical_mcp_error(
                            code="unknown_tool",
                            message="The requested Chem Compute MCP tool is not available.",
                            details={
                                "server": server,
                                "canonical_tool": item.name,
                                "suggestions": suggestions,
                                **({} if grouped else {"available_tools": list(item.available)}),
                            },
                        ),
                        next_call=_discovery_call(
                            server,
                            execution_mode=mode.value,
                            **(
                                {"tool": suggestions[0], "detail": "full"}
                                if suggestions
                                else {"detail": "index"}
                            ),
                        ),
                    )
                if stage is None or item.name in MCP_DISCOVERY_STAGE_TOOLS[stage]:
                    selected.setdefault((server, item.name), item)

    version = _digest(
        [
            runtime_server_version(),
            scope,
            mode.value,
            detail,
            stage,
            grouped,
            list(available_by_server.items()),
            [[key, item.schema_version] for key, item in selected.items()],
        ]
    )
    unchanged = not refresh and arguments.get("if_schema_version") == version
    rows, reused = [], []
    if not unchanged:
        for position, ((server, name), item) in enumerate(selected.items()):
            if not refresh and known.get((server, name)) == item.schema_version:
                reused.append(
                    dict(
                        server=server,
                        name=name,
                        schema_version=item.schema_version,
                        position=position,
                        call_with=_call_with(server),
                    )
                )
                continue
            row = dict(json.loads(item.row_json), schema_version=item.schema_version)
            if grouped:
                row.update(server=server, call_with=_call_with(server))
            rows.append(row)
    output = dict(
        result,
        status="ok",
        schema_version=version,
        not_modified=unchanged,
        available_tool_count=sum(map(len, available_by_server.values())),
        tools=rows,
        tool_count=len(rows),
        **({"reused_tools": reused} if known else {}),
    )
    if disk_hits := sum(item.from_disk for item in selected.values()):
        output["schema_reused"] = True
        output["schema_cache_hits"] = disk_hits
    if grouped:
        output.update(server="multiple", requested_server=None)
    else:
        server = result["server"]
        output.update(stage=stage, call_with=_call_with(server))
    if stage is not None and not selected:
        output.update(
            empty_reason="stage_filter_matches_no_tools",
            next_call=_discovery_call(
                result["server"],
                detail="full",
                execution_mode=mode.value,
                **(
                    {"tools": arguments["tools"]}
                    if "tools" in arguments
                    else {"tool": arguments["tool"]}
                ),
            ),
        )
    return output


@lru_cache(maxsize=64)
def _mcp_discovery_view(
    server: str,
    mode: ExecutionMode,
    stage: str | None,
    detail: str,
    catalog: Callable,
    loader: Callable,
    scope: str,
    query: str | None = None,
    stage_tools: frozenset[str] | None = None,
) -> _MCPDiscoveryView:
    available_tools = _mcp_discovery_catalog(server, catalog, loader)
    available_names = tuple(sorted(available_tools))
    selected_names = available_names
    if stage_tools is not None:
        selected_names = tuple(name for name in selected_names if name in stage_tools)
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
            runtime_server_version(),
            scope,
            server,
            mode.value,
            stage,
            detail,
            available_names,
            *([query] if query else []),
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
        not isinstance(groups, dict)
        or not 1 <= len(groups) <= 32
        or any(key in arguments for key in ("tool", "tools", "server", "stage", "query"))
    ):
        return dict(result, error=invalid)
    requests = {}
    count = 0
    for raw_server, names in groups.items():
        server = normalize_compute_server_name(raw_server)
        if server not in SERVER_CHOICES:
            return dict(
                result,
                error=canonical_mcp_error(
                    code="unknown_server",
                    message="Unknown server in selections.",
                    details={
                        "server": raw_server,
                        "suggested_server": suggest_compute_server(server),
                    },
                ),
                next_call={"tool": "chem_compute_list_servers", "arguments": {"compact": True}},
            )
        if (
            server in requests
            or not isinstance(names, list)
            or not 1 <= len(names) <= 32 - count
            or not all(isinstance(name, str) and name.strip() for name in names)
        ):
            return dict(result, error=invalid)
        count += len(names)
        requests[server] = names

    return _named_selection(arguments, result, requests, mode, catalog)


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
                if invalid_mode
                else {"allowed_details": list(MCP_DISCOVERY_DETAILS)}
            ),
        )
        return result
    result.update(execution_mode=execution_mode.value, detail=detail)
    return _discover(arguments, result, execution_mode, catalog, stage)


def _discover(
    arguments: JsonDict,
    result: JsonDict,
    execution_mode: ExecutionMode,
    catalog: Callable,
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
        not isinstance(query, str)
        or not query.strip()
        or len(query) > 128
        or "tool" in arguments
        or "tools" in arguments
    ):
        return dict(
            result,
            error=canonical_mcp_error(
                code="invalid_tool_selection",
                message="Use a nonempty query of up to 128 characters without tool or tools.",
            ),
        )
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
        result["next_call"] = {"tool": "chem_compute_list_servers", "arguments": {"compact": True}}
        return result
    group = arguments.get("tools")
    if "tools" in arguments:
        if (
            "tool" in arguments
            or not isinstance(group, list)
            or not 1 <= len(group) <= 32
            or not all(isinstance(name, str) and name.strip() for name in group)
        ):
            result["error"] = canonical_mcp_error(
                code="invalid_tool_selection",
                message="Use tool or a list of 1-32 tools.",
                details={},
            )
            return result
        result["requested_tools"] = group
    if group or requested_tool:
        return _named_selection(
            arguments,
            result,
            {server: group or [requested_tool]},
            execution_mode,
            catalog,
            stage,
        )
    if "known_tool_versions" in arguments:
        return dict(
            result,
            error=canonical_mcp_error(
                code="invalid_tool_versions",
                message="Use known_tool_versions with tool, tools or selections.",
            ),
        )
    refresh = arguments.get("refresh") is True
    scope = _schema_scope()
    with _MCP_DISCOVERY_CACHE_LOCK:
        _use_discovery_scope(scope, refresh)
        loader = mcp_loader.load_server_module
        view = _mcp_discovery_view(
            server,
            execution_mode,
            stage,
            detail,
            catalog,
            loader,
            scope,
            query,
            frozenset(MCP_DISCOVERY_STAGE_TOOLS[stage]) if stage else None,
        )
    result["available_tool_count"] = len(view.available_names)
    not_modified = not refresh and arguments.get("if_schema_version") == view.schema_version
    result.update(
        status="ok",
        tool_count=0 if not_modified else view.tool_count,
        tools=[] if not_modified else json.loads(view.rows_json),
        stage=stage,
        schema_version=view.schema_version,
        not_modified=not_modified,
        call_with=_call_with(server),
    )
    if query and view.tool_count == 0:
        result["empty_reason"] = "query_matches_no_tools"
    elif stage is not None and view.tool_count == 0:
        result["empty_reason"] = "stage_filter_matches_no_tools"
        result["next_call"] = _discovery_call(
            "chem-compute" if server == "compute" else server,
            detail="index",
            execution_mode=execution_mode.value,
        )
    return result
