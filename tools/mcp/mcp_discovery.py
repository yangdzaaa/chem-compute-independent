"""MCP server aliases and cached tool discovery without business handlers."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import sys
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import dataclass
from difflib import get_close_matches
from functools import lru_cache, partial
from itertools import pairwise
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
from mcp_schemas import (
    mcp_discovery_description,
    mcp_discovery_index_row,
    mcp_tool_compatibility_prefixes,
)
from mcp_schemas import mcp_tool_discovery_row as mcp_tool_discovery_row
from mcp_schemas import normalize_tool_call_name as normalize_tool_call_name


def compute_domain_servers() -> list[str]:
    return [server for server in SERVER_CHOICES if server != "compute"]


def normalize_compute_server_name(value: Any, *, stage: str | None = None) -> str:
    # Normalize separators before unwrapping aliases, including staged MD discovery.
    text = raw_compute_server_name(str(value or "").replace("_", "-"))
    aliases = {
        "remote": "remote-cluster",
        "remote-cluster": "remote-cluster",
        "cluster": "remote-cluster",
        "slurm": "remote-cluster",
        "transfer": "remote-transfer",
        "remote-transfer": "remote-transfer",
        "compute": "compute",
        "md": "md-analysis" if stage == "analyze" else "md-engine",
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


def _skill_binding() -> JsonDict:
    """Locate guides belonging to this process, independent of cwd and user copies."""
    deployment = RUNTIME_ROOT.parents[1]
    shared = os.environ.get("CHEM_COMPUTE_SHARED_SKILLS_ROOT")
    if shared and Path(shared).is_absolute():
        root, kind = Path(shared), "shared"
    elif (deployment / "install-manifest.json").is_file():
        root, kind = deployment / "skills", "portable"
    else:
        root, kind = deployment / ".codex" / "skills", "source"
    # Shared guides can change during a session. Probe just the entry point,
    # without parsing or executing any code from the skills directory.
    guide = Path("chem-knowledge/assets/chemexpert-73/guide.py")
    try:
        names = sorted(
            child.name for child in root.iterdir()
            if not child.name.startswith(".") and (child / "SKILL.md").is_file()
        )
    except OSError:
        names = []
    return {
        "kind": kind, "root": str(root), "status": "available" if names else "unavailable",
        "names": names[:32], "truncated": len(names) > 32,
        **({"guide": guide.as_posix()} if "chem-knowledge" in names and (root / guide).is_file() else {}),
    }


def chem_compute_list_servers(arguments: JsonDict) -> JsonDict:
    servers = compute_domain_servers()
    metadata = {
        "access": "chem_compute_internal_route",
        "recommended_entrypoint": "chem-compute",
        "separate_mcp_registration": False,
    }
    if arguments.get("compact") is True:
        binding = _skill_binding()
        details: JsonDict = {"shared_metadata": metadata, "skill_binding": binding}
        release = RUNTIME_ROOT.parents[1]
        if (
            binding["kind"] == "shared" and release.parent.name == "releases"
            and os.environ.get("CHEM_COMPUTE_INSTALL_ROOT") == str(release)
        ):
            from runtime_parity import managed_session_binding

            details["session_binding"] = managed_session_binding(release)
    else:
        details = {"server_metadata": {server: metadata.copy() for server in servers}}
    return {
        "contract_version": "chem.mcp.router.v1",
        "server_version": runtime_server_version(),
        "status": "ok",
        "servers": servers,
        "server_count": len(servers),
        "router_server": "chem-compute",
        "router_only": True,
        **details,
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
    index_from_disk: bool = False


_MCP_DISCOVERY_CACHE_LOCK = Lock()
_DEFAULT_LOADER = mcp_loader.load_server_module
_DISCOVERY_SCOPE: str | None = None
_REFRESH_GENERATIONS: dict[str, int] = {}
_MAX_SCHEMA_BYTES = 2_000_000
_SCHEMA_SLOT_COUNT = 4096
_INDEX_MODES = (ExecutionMode.ASSIST, ExecutionMode.REPRODUCIBLE)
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

    dependency_dirs = []
    for path in map(Path, sys.path):
        if path.name in {"site-packages", "dist-packages"}:
            with suppress(OSError):
                stamp = path.stat()
                dependency_dirs.append((str(path.resolve()), stamp.st_mtime_ns, stamp.st_ctime_ns))
    return _digest(
        [
            runtime_server_version(),
            runtime_content_sha256(RUNTIME_ROOT, PROJECT_ROOT / "packages"),
            str(RUNTIME_ROOT),
            str(PROJECT_ROOT),
            version("pydantic"),
            version("mcp"),
            dependency_dirs,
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
) -> tuple[Path, str]:
    # A bounded set of slots allows atomic replacement across runtime versions.
    address = _digest([scope, server, name, mode.value, detail])
    # A search can span every server. Keep its indexes from evicting one
    # another or being overwritten by the named schemas fetched afterwards.
    named_slots = max(1, _SCHEMA_SLOT_COUNT - len(SERVER_CHOICES) * len(_INDEX_MODES))
    if detail == "catalog-index" and not name and mode in _INDEX_MODES and server in SERVER_CHOICES:
        slot = named_slots + SERVER_CHOICES.index(server) * len(_INDEX_MODES) + _INDEX_MODES.index(mode)
    else:
        slot = int(address[:8], 16) % named_slots
    slot %= _SCHEMA_SLOT_COUNT
    return directory / f"{slot:03x}.json", _digest([address, _schema_runtime()])


def _read_schemas(path: Path, key: str) -> _NamedTool | None:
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
        header, row_json = body.decode().split("\n", 1)
        result = json.loads(header)
        if (
            isinstance(result, dict)
            and isinstance(result.get("name"), str)
            and isinstance(result.get("available"), list)
            and all(isinstance(name, str) for name in result["available"])
            and isinstance(result.get("schema_version"), str)
            and _VERSION.fullmatch(result["schema_version"])
            and row_json.startswith("{")
            and row_json.endswith("}")
        ):
            return _NamedTool(
                result["name"],
                tuple(result["available"]),
                row_json,
                result["schema_version"],
                from_disk=True,
            )
    except (OSError, ValueError, RecursionError):
        pass
    return None


def _save_schemas(path: Path, key: str, item: _NamedTool) -> None:
    header = json.dumps(
        dict(name=item.name, available=item.available, schema_version=item.schema_version),
        separators=(",", ":"),
    )
    body = (header + "\n" + item.row_json).encode()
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


def _mcp_discovery_catalog(server: str, catalog: Callable, loader: Callable) -> dict:
    return _registered_catalog(server, catalog, loader, _REFRESH_GENERATIONS.get(server, 0))


@lru_cache(maxsize=64)
def _registered_catalog(server: str, catalog: Callable, loader: Callable, generation: int) -> dict:
    # The catalog can delegate through a scoped loader. Never reuse its tools
    # (or derived schemas) after that loader has been replaced.
    return catalog(server)


def _clear_discovery_caches() -> None:
    _mcp_discovery_view.cache_clear()
    _registered_catalog.cache_clear()
    _named_tool.cache_clear()
    _catalog_index.cache_clear()


def _use_discovery_scope(scope: str, refresh_servers=()) -> None:
    global _DISCOVERY_SCOPE
    if _DISCOVERY_SCOPE is not None and scope != _DISCOVERY_SCOPE:
        _clear_discovery_caches()
        _REFRESH_GENERATIONS.clear()
    _DISCOVERY_SCOPE = scope
    for server in refresh_servers:
        _REFRESH_GENERATIONS[server] = _REFRESH_GENERATIONS.get(server, 0) + 1


@dataclass(frozen=True)
class _NamedTool:
    name: str
    available: tuple[str, ...]
    row_json: str = ""
    schema_version: str = ""
    from_disk: bool = False


def _input_terms(schema: JsonDict) -> list[str]:
    """Index public input names, not values from examples, defaults or output schemas."""
    words: set[str] = set()
    pending = [schema]
    visited: set[int] = set()
    while pending:
        node = pending.pop()
        if not isinstance(node, dict) or id(node) in visited:
            continue
        visited.add(id(node))
        fields = node.get("properties", {})
        words.update(name.casefold() for name in fields)
        pending.extend(fields.values())
        for key in ("anyOf", "oneOf", "allOf", "prefixItems"):
            pending.extend(node.get(key, []))
        for key in ("items", "additionalProperties", "if", "then", "else"):
            if key in node:
                pending.append(node[key])
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/"):
            # Follow local references only; don't index unused definitions.
            target = schema
            for part in ref[2:].split("/"):
                if not isinstance(target, dict):
                    break
                target = target.get(part.replace("~1", "/").replace("~0", "~"), {})
            pending.append(target)
        for key in ("operation", "action", "task_family", "schema", "mode"):
            field = fields.get(key)
            if isinstance(field, dict):
                values = [field.get("const"), *field.get("enum", [])]
                words.update(v.casefold() for v in values if isinstance(v, str) and v.isidentifier())
    return sorted(words)


@dataclass(frozen=True)
class _CatalogIndex:
    descriptions: dict[str, str]
    available: tuple[str, ...]
    description_versions: dict[str, str]
    definition_versions: dict[str, str]
    from_disk: bool
    matches: Callable[[str | None, frozenset[str] | None], tuple[tuple[str, int], ...]]

    @classmethod
    def read(cls, rows: dict, *, from_disk: bool):
        descriptions = {name: mcp_discovery_description(name, row[0]) for name, row in rows.items()}
        return cls(
            descriptions,
            tuple(descriptions),
            {
                name: hashlib.sha256(description.encode()).hexdigest()
                for name, description in descriptions.items()
            },
            {name: row[1] for name, row in rows.items()},
            from_disk,
            # One catalog snapshot owns its query results. Refresh and scope
            # changes replace the index, including these ordered name tuples.
            lru_cache(maxsize=8)(partial(
                _matching_descriptions, descriptions, {name: frozenset(row[2]) for name, row in rows.items()}
            )),
        )


@lru_cache(maxsize=64)
def _catalog_index(
    server: str,
    mode: ExecutionMode,
    scope: str,
    catalog: Callable,
    loader: Callable,
    directory: Path | None,
    generation: int,
) -> _CatalogIndex:
    # The index pins definition changes without expanding or storing complete schemas.
    slot = _schema_slot(directory, server, "", mode, "catalog-index", scope) if directory else None
    saved = _read_schemas(*slot) if slot and not generation else None
    if saved is not None:
        with suppress(ValueError, RecursionError):
            rows = json.loads(saved.row_json)
            if (
                isinstance(rows, dict)
                and tuple(rows) == saved.available
                and all(
                    isinstance(row, list)
                    and len(row) == 3
                    and isinstance(row[2], list)
                    and all(isinstance(term, str) for term in row[2])
                    and isinstance(row[0], str)
                    and isinstance(row[1], str)
                    and _VERSION.fullmatch(row[1])
                    for row in rows.values()
                )
            ):
                return _CatalogIndex.read(rows, from_disk=True)
    tools = _mcp_discovery_catalog(server, catalog, loader)
    rows = {}
    for name, tool in sorted(tools.items()):
        definition = [
            tool.description,
            tool.input_schema,
            tool.output_schema,
            tool.annotations,
            tool.examples,
        ]
        rows[name] = [tool.description, _digest(definition), _input_terms(tool.input_schema)]
    if slot:
        encoded = json.dumps(rows, ensure_ascii=False, separators=(",", ":"))
        _save_schemas(*slot, _NamedTool(server, tuple(rows), encoded, _digest(rows)))
    return _CatalogIndex.read(rows, from_disk=False)


def _index_tool(
    server: str, name: str, mode: ExecutionMode, scope: str, index: _CatalogIndex
) -> _NamedTool:
    descriptions = index.descriptions
    name = normalize_tool_call_name(server, name, descriptions)
    if name not in descriptions:
        return _NamedTool(name, index.available)
    row = mcp_discovery_index_row(name, descriptions[name])
    return _NamedTool(
        name,
        index.available,
        json.dumps(row, ensure_ascii=False),
        _digest([scope, server, mode.value, "index", row]),
        index.from_disk,
    )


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
    generation: int,
) -> _NamedTool:
    if detail == "index":
        index = _catalog_index(server, mode, scope, catalog, loader, directory, generation)
        return _index_tool(server, name, mode, scope, index)
    slot = _schema_slot(directory, server, name, mode, detail, scope) if directory else None
    saved = _read_schemas(*slot) if slot and not generation else None
    if saved is not None and saved.name == name and _schema_row_matches(saved, detail):
        return saved
    if directory and not generation:
        for prefix in mcp_tool_compatibility_prefixes(server):
            if name.startswith(prefix):
                candidate = name[len(prefix) :].lstrip("._-")
                alias_slot = _schema_slot(directory, server, candidate, mode, detail, scope)
                saved = _read_schemas(*alias_slot)
                if (
                    saved is not None
                    and normalize_tool_call_name(server, name, dict.fromkeys(saved.available))
                    == saved.name
                    and _schema_row_matches(saved, detail)
                ):
                    return saved
    tools = _mcp_discovery_catalog(server, catalog, loader)
    available = tuple(sorted(tools))
    requested_name = name
    name = normalize_tool_call_name(server, name, tools)
    if name not in tools:
        return _NamedTool(name, available)
    row = mcp_tool_discovery_row(server, tools[name], mode=mode, detail=detail, copy_input=False)
    version = _digest([scope, server, mode.value, detail, row])
    row_json = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
    item = _NamedTool(name, available, row_json, version)
    if slot:
        if name != requested_name:
            slot = _schema_slot(directory, server, name, mode, detail, scope)
        _save_schemas(*slot, item)
    return item


def _schema_row_matches(item: _NamedTool, detail: str) -> bool:
    if item.name not in item.available:
        return False
    with suppress(ValueError, RecursionError):
        row = json.loads(item.row_json)
        if not isinstance(row, dict) or row.get("name") != item.name:
            return False
        if detail in {"full", "contract"}:
            base = (
                row.get("schema_detail") == detail
                and isinstance(row.get("inputSchema"), dict)
                and "outputSchema" in row
                and isinstance(row.get("annotations"), dict)
            )
            return base and (
                detail != "full"
                or (
                    row.get("canonical_name") == item.name
                    and isinstance(row.get("examples"), list)
                    and isinstance(row.get("defaults"), dict)
                    and isinstance(row.get("compatibility_aliases"), list)
                )
            )
        if detail == "input":
            return isinstance(row.get("inputSchema"), dict)
        if detail == "summary":
            return row.get("schema_detail") == detail and isinstance(
                row.get("input_schema_summary"), dict
            )
        return isinstance(row.get("description"), str)
    return False


def _client_tool_versions(arguments: JsonDict, stage: str | None) -> dict[tuple[str, str], str]:
    if "known_tool_versions" not in arguments:
        return {}
    groups = arguments["known_tool_versions"]
    if (
        "if_schema_version" in arguments
        or not isinstance(groups, dict)
        or not 1 <= len(groups) <= 32
    ):
        raise ValueError(
            "Use known_tool_versions for named selections or paged search without if_schema_version."
        )
    result: dict[tuple[str, str], str] = {}
    servers = set()
    for raw_server, tools in groups.items():
        server = normalize_compute_server_name(raw_server, stage=stage)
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


def _retry_versions(
    known: dict[tuple[str, str], str], arguments: JsonDict, servers: set[str]
) -> None:
    retry = defaultdict(dict)
    for (server, name), version in known.items():
        if server in servers:
            retry[server][name] = version
    if retry:
        arguments["known_tool_versions"] = dict(retry)


def _discovery_call(server: str, **arguments: Any) -> JsonDict:
    return {"tool": "chem_compute_list_tools", "arguments": {"server": server, **arguments}}


def _call_with(server: str) -> str:
    return "direct" if server == "compute" else "chem_compute_call_tool"


def _unavailable_domain(server: str, failure: Exception) -> JsonDict:
    # An unavailable registry cannot establish absence or invalidate a client-held definition.
    reason = (
        "catalog_files_unavailable"
        if isinstance(failure, FileNotFoundError)
        else "optional_dependency_unavailable"
    )
    return {"server": server, "reason": reason}


def _project_tools(selected, known, invalidated, *, include_route, unchanged, refresh):
    rows, reused = [], []
    if not unchanged:
        for position, (server, item) in enumerate(selected):
            held = known.get((server, item.name))
            routing = dict(server=server, call_with=_call_with(server))
            if not refresh and held == item.schema_version:
                reused.append(
                    dict(
                        routing,
                        name=item.name,
                        schema_version=item.schema_version,
                        position=position,
                    )
                )
                continue
            if held is not None and held != item.schema_version:
                invalidated.append(dict(server=server, name=item.name, reason="version_mismatch"))
            row = dict(json.loads(item.row_json), schema_version=item.schema_version)
            if include_route:
                row.update(routing)
            rows.append(row)
    return dict(
        tools=rows,
        tool_count=len(rows),
        **({"reused_tools": reused} if known else {}),
        **({"invalidated_tools": invalidated} if invalidated else {}),
    )


def _named_selection(
    arguments: JsonDict,
    result: JsonDict,
    requests: dict[str, list[str]],
    mode: ExecutionMode,
    catalog: Callable,
    stage: str | None = None,
) -> JsonDict:
    try:
        known = _client_tool_versions(arguments, stage)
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
    missing = []
    unavailable = []
    proposed = defaultdict(list)
    unique_repairs = True
    grouped = "selections" in arguments
    with _MCP_DISCOVERY_CACHE_LOCK:
        _use_discovery_scope(scope, requests if refresh else ())
        loader = mcp_loader.load_server_module
        for server, names in requests.items():
            try:
                items = [
                    _named_tool(
                        server,
                        name.strip(),
                        mode,
                        detail,
                        scope,
                        catalog,
                        loader,
                        directory,
                        _REFRESH_GENERATIONS.get(server, 0),
                    )
                    for name in names
                ]
            except (ImportError, FileNotFoundError) as exc:
                unavailable.append(_unavailable_domain(server, exc))
                continue
            for item in items:
                available_by_server[server] = item.available
                if not item.schema_version:
                    suggestions = get_close_matches(item.name, item.available, n=5)
                    close = get_close_matches(item.name, suggestions, n=2, cutoff=0.88)
                    if len(close) == 1:
                        proposed[server].append(close[0])
                    else:
                        unique_repairs = False
                    missing.append(
                        dict(server=server, canonical_tool=item.name, suggestions=suggestions)
                    )
                elif stage is None or item.name in MCP_DISCOVERY_STAGE_TOOLS[stage]:
                    selected.setdefault((server, item.name), item)
                    proposed[server].append(item.name)

    invalidated = [
        dict(server=server, name=name, reason="unavailable")
        for server, name in known
        if server in available_by_server and name not in available_by_server[server]
    ]
    if unavailable and not missing and not selected:
        return dict(
            result,
            error=canonical_mcp_error(
                code="domain_catalog_unavailable",
                message="The requested domain catalog could not be loaded.",
                retryable=True,
            ),
            unavailable_servers=unavailable,
            next_call=dict(tool="chem_compute_list_tools", arguments=dict(arguments, refresh=True)),
        )
    if missing:
        first = missing[0]
        server = first["server"]
        suggestions = first["suggestions"]
        follow_up = _discovery_call(
            server,
            execution_mode=mode.value,
            **({"tool": suggestions[0], "detail": "full"} if suggestions else {"detail": "index"}),
        )
        return_partial = bool(selected) and arguments.get("allow_partial") is True
        if selected and not return_partial:
            remaining = {}
            for selected_server, name in selected:
                remaining.setdefault(selected_server, []).append(name)
            correction = (
                {"selections": remaining}
                if grouped
                else {
                    "server": result["server"],
                    "tools": next(iter(remaining.values())),
                    **({"stage": stage} if stage else {}),
                }
            )
            follow_up = dict(
                tool="chem_compute_list_tools",
                arguments=dict(
                    correction,
                    detail=detail,
                    execution_mode=mode.value,
                ),
            )
            if known:
                follow_up["arguments"]["known_tool_versions"] = arguments["known_tool_versions"]
        if "text_mode" in arguments:
            follow_up["arguments"]["text_mode"] = arguments["text_mode"]
        correction_call = {}
        if unique_repairs and not unavailable and sum(map(len, proposed.values())) > 1:
            corrected = {route: list(dict.fromkeys(names)) for route, names in proposed.items()}
            retry = (
                {"selections": corrected}
                if grouped
                else {
                    "server": result["server"],
                    "tools": next(iter(corrected.values())),
                    **({"stage": stage} if stage else {}),
                }
            )
            retry.update(detail=detail, execution_mode=mode.value)
            for key in ("known_tool_versions", "text_mode"):
                if key in arguments:
                    retry[key] = arguments[key]
            correction_call = {
                "correction_call": dict(tool="chem_compute_list_tools", arguments=retry)
            }
        partial_rows = (
            _project_tools(
                ((route, item) for (route, _), item in selected.items()),
                known,
                invalidated,
                include_route=grouped,
                unchanged=False,
                refresh=refresh,
            )
            if return_partial
            else ({"invalidated_tools": invalidated} if invalidated else {})
        )
        return dict(
            result,
            status="partial" if return_partial else "error",
            **(
                (
                    {"server": "multiple", "requested_server": None}
                    if grouped
                    else {"call_with": _call_with(result["server"]), "stage": stage}
                )
                if return_partial
                else {}
            ),
            available_tool_count=sum(map(len, available_by_server.values())),
            error=canonical_mcp_error(
                code="unknown_tool",
                message="One or more requested Chem Compute MCP tools are unavailable.",
                details={**first, "missing_tools": missing},
            ),
            next_call=follow_up,
            **partial_rows,
            **({"unavailable_servers": unavailable} if unavailable else {}),
            **correction_call,
        )

    version = _digest(
        [
            runtime_server_version(),
            scope,
            mode.value,
            detail,
            stage,
            grouped,
            unavailable,
            list(available_by_server.items()),
            [[key, item.schema_version] for key, item in selected.items()],
        ]
    )
    unchanged = not refresh and not unavailable and arguments.get("if_schema_version") == version
    output = dict(
        result,
        status="ok",
        schema_version=version,
        not_modified=unchanged,
        available_tool_count=sum(map(len, available_by_server.values())),
        **_project_tools(
            ((server, item) for (server, _), item in selected.items()),
            known,
            invalidated,
            include_route=grouped,
            unchanged=unchanged,
            refresh=refresh,
        ),
    )
    if disk_hits := sum(item.from_disk for item in selected.values()):
        output["schema_reused"] = True
        output["schema_cache_hits"] = disk_hits
    if grouped:
        output.update(server="multiple", requested_server=None)
    else:
        server = result["server"]
        output.update(stage=stage, call_with=_call_with(server))
    if unavailable:
        retry_servers = [entry["server"] for entry in unavailable]
        retry = dict(
            selections={server: requests[server] for server in retry_servers},
            detail=detail,
            execution_mode=mode.value,
        )
        _retry_versions(known, retry, set(retry_servers))
        if "text_mode" in arguments:
            retry["text_mode"] = arguments["text_mode"]
        output.update(
            status="partial",
            unavailable_servers=unavailable,
            next_call=dict(tool="chem_compute_list_tools", arguments=retry),
        )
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
    directory: Path | None = None,
    generation: int = 0,
) -> _MCPDiscoveryView:
    index_from_disk = False
    if detail == "index":
        index = _catalog_index(server, mode, scope, catalog, loader, directory, generation)
        descriptions, index_from_disk = index.descriptions, index.from_disk
        match = index.matches
        available_names = index.available
    else:
        available_tools = _mcp_discovery_catalog(server, catalog, loader)
        available_names = tuple(sorted(available_tools))
        match = partial(
            _matching_descriptions,
            {name: mcp_discovery_description(name, tool.description) for name, tool in available_tools.items()},
            {name: frozenset(_input_terms(tool.input_schema)) for name, tool in available_tools.items()}
            if query else {},
        )
    for search in _question_variants(query):
        selected_names = [name for name, _ in match(search, stage_tools)]
        if selected_names:
            break
    if detail == "index":
        rows = [mcp_discovery_index_row(name, descriptions[name]) for name in selected_names]
    else:
        rows = [
            mcp_tool_discovery_row(
                server, available_tools[name], mode=mode, detail=detail, copy_input=False
            )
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
    return _MCPDiscoveryView(
        available_names, len(selected_names), rows_json, schema_version, index_from_disk
    )


_JOB_NUMBER = r"[0-9]{1,20}(?:[_+][0-9]{1,20})?"
_JOB_LIST = re.compile(rf"{_JOB_NUMBER}(?:(?:\s*[,、\uff0c和及]\s*|\s+){_JOB_NUMBER})*")
_RESTART_QUESTION = re.compile(r"续算|接着算|(?:失败|中断|超时|没收敛).*继续")
_NEB_TOKEN = re.compile(r"(?<![a-z0-9_])neb(?![a-z0-9_])", re.I)


def _band_question(query: str) -> bool:
    """Distinguish reaction-path images from file paths and ordinary diagrams."""
    return bool(
        (_NEB_TOKEN.search(query) or ("路径" in query and re.search(r"图像|哪张图|中间图", query)))
        and re.search(r"共同步|最后一步|最高|峰值|缺.*(?:输出|文件)", query)
    )


def _collection_job_ids(query: str) -> list[str]:
    """Recognize one collection list or an explicitly labelled restart or band review."""
    match = _JOB_LIST.search(query)
    if not match:
        return []
    left = query[:match.start()].rstrip(" :\uff1a")
    right = query[match.end():].lstrip(" ,、\uff0c")
    intent = re.sub(r"(?i)\bslurm\s*(?=作业)", "", left) + right
    band = _band_question(query)
    if band:
        intent = _NEB_TOKEN.sub("", intent)
    if not re.fullmatch(r"[\u4e00-\u9fff\s,\uff0c?\uff1f。]+", intent):
        return []  # Preserve other identifiers, parameter names, units and extra numbers.
    ids = list(dict.fromkeys(re.findall(_JOB_NUMBER, match[0])))
    explicit = re.search(r"作业(?:号|编号)?$", left) or re.match(r"(?:这(?:几|批|些)个?)?作业", right)
    if re.match(r"(?:号?原子|度|摄氏|开尔文|号?订单|号?样品)", right):
        return []
    if band or _RESTART_QUESTION.search(intent):
        labelled = re.search(r"作业(?:号|编号)?$", left) or (
            not left and re.match(r"(?:这(?:几[个项]?|两[个项]|些|批))?作业", right)
        )
        if not labelled or re.match(r"号?(?:步|模型|温度|帧|层|轮|次|图)", right):
            return []
        return ids
    # A bare number plus "补缺" could be a step count or an unrelated file.
    file_repair = (re.search(r"作业(?:号|编号)$", left) and "文件" in intent
                   and re.search(r"补[齐回上]?缺", intent) and not re.match(r"号?(?:步|模型|温度|帧|层|轮|次)", right))
    if not file_repair and not re.search(r"取回|收回|收齐|收全|补收|回收|还缺|缺文件", intent):
        return []
    # Without a job label require both a batch receipt question and missing
    # output context. A list of atom indices or a bare number isn't enough.
    if not explicit and not (
        not left and len(ids) > 1 and re.fullmatch(
            r"(?:哪些|哪几个|哪几项)(?:已经|已)?(?:收回|收齐|取回)了?[, \uff0c]*(?:还)?缺(?:什么|哪些|啥)(?:文件|输出)?[?\uff1f。]?",
            right,
        )
    ):
        return []
    return ids


_SCRIPT_DIGITS = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹", "01234567890123456789")
_SCRIPT_RUN = re.compile(r"[₀-₉⁰¹²³⁴-⁹⁺⁻₊₋]+[+\u2212-]?")


def _search_notation(text: str) -> str:
    # Search copies only. Do not collapse a signed run (e.g. O²⁻ vs O₂⁻)
    # or normalize other Unicode in molecule labels, paths or tool arguments.
    return _SCRIPT_RUN.sub(lambda m: m[0].translate(_SCRIPT_DIGITS) if m[0].isdigit() else m[0], text)


def _named_submission_question(query: str) -> bool:
    """One mixed-language calculation label, followed by a submission status question."""
    match = re.fullmatch(
        r"([一-鿿a-zA-Z0-9_. \-]{2,128}?)[,\uff0c ]*"
        r"(?:交上去?|提交(?:成功)?|投递(?:成功)?)了?(?:没(?:有)?|吗)[?\uff1f。]?",
        query.strip(),
    )
    if not match:
        return False
    subject = match[1]
    # Do not swallow other identifiers, parameter assignments or numeric job IDs.
    labels = re.findall(r"[a-zA-Z0-9_.-]+", subject)
    return bool(
        len(labels) == 1 and re.search("[a-zA-Z]", labels[0])
        and (re.search(r"(?:单点|弛豫|结构优化)(?:计算|任务|作业)?$|计算任务|集群作业", subject.rstrip())
             or (re.search(r"任务|作业", subject)
                 and re.search(r"[_-](?:static|relax|neb)(?:$|[_-])", labels[0], re.I)))
    )


def _vasp_copy_review(query: str) -> list[str] | None:
    """Recognize retained-file identity questions, optionally scoped to labelled jobs."""
    prose, count = re.subn(r"(?<![a-z0-9_])vasp(?![a-z0-9_])", "", query, flags=re.I)
    if (count != 1 or re.search(r"参数|路径|目录|任务号|任务编号", prose)
            or not re.search(r"收回|取回|回收|收齐", prose)
            or not re.search(r"文件|输出|结果|原件", prose)
            or not re.search(r"确认|核对|检查|查查|看看|有没有|是否|哪些|是不是|没有|[吗呢?\uff1f]", prose)
            or not re.search(r"被换|换过|替换|改过|改动|修改|变了|变化|一致|一样", prose)):
        return None
    # Never turn an unresolved selector (another engine, a path, a number,
    # or a parameter assignment) into a project-wide file inspection.
    if re.fullmatch(r"[一-鿿\s,\uff0c?\uff1f。]+", prose):
        return []
    jobs = _collection_job_ids(prose)
    return jobs if 0 < len(jobs) <= 100 else None


def _question_variants(query: str | None) -> Iterator[str | None]:
    """Only retry an empty search. Keep the original query in pagination and cache identities."""
    yield query
    if query and (_named_submission_question(query) or _vasp_copy_review(query) is not None):
        yield "chem_compute_project_tasks"
        return
    if not query or not re.search(r"吸附|位点|顶位|桥位|晶面|表面", query):
        return
    if not re.search(r"帮我|我想|请|比较|对比|哪些|怎么|如何|枚举|预览|[吗呢?\uff1f]", query):
        return  # Keep keyword lists as AND filters.
    # Match a case-sensitive element and three compact Miller indices only.
    # Do not import a chemistry engine during public catalog discovery.
    elements = (
        " H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
        "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm "
        "Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No "
        "Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og "
    )
    # In a task lookup the facet is a record qualifier, not a modeling intent.
    facet = "" if re.search(r"任务|作业", query) and re.search(r"查|找", query) else "晶面"
    prose = re.sub(
        r"(?<![a-zA-Z0-9_])([A-Z][a-z]?)\((?!000)[0-9]{3}\)(?![a-zA-Z0-9_])",
        lambda m: facet if f" {m[1]} " in elements else m[0], query,
    )
    if prose == query:
        return
    prose = re.sub(r"(?<=[一-鿿])\s+(?=晶面)|(?<=晶面)\s+(?=[一-鿿])", "", prose)
    if not facet:
        prose = re.sub(r"(?<=[一-鿿])\s+(?=[一-鿿])", "", prose)
    yield re.sub(r"(?<=[一-鿿])\s+([A-Z][a-zA-Z0-9]{0,7})\s+(?=[一-鿿])", r"\1", prose).strip()


def _question_text(terms: list[str]) -> str:
    # Chinese prose often pads an inline engine name with spaces. Keep keyword
    # lists as AND searches and every identifier mandatory.
    question = " ".join(terms)
    # An explicit conformer count is not a model or peak identifier.
    if "谱" in question and re.search(r"算完|补算|补哪|代表整体", question):
        question = re.sub(r"(?<![a-z0-9_.+-])[0-9]+ *(?=个(?:候选|构象))", "", question)
    # A paired X-H -> X-D substitution supplies isotope context between
    # the two inline identifiers. Keep both and every additional parameter
    # mandatory; this is a search hint, not approval to reuse the Hessian.
    if change := re.search(
        r"(?<![a-z0-9_])([chonspf]|cl|br)[-\u2010-\u2014\u2212]h *(?:换[成为]?|改为|→|->) *"
        r"\1[-\u2010-\u2014\u2212]d(?![a-z0-9_])", question,
    ):
        question = question[:change.start()] + change[0].replace(" ", "") + question[change.end():]
        question = re.sub(r"(?<![a-z0-9_])pyscf +hessian(?![a-z0-9_])", "pyscf同位素氘代hessian", question)
    # An explicitly labelled molecule is query data, not a required tool
    # name. Limit this to discovery; never rewrite the case-sensitive input.
    if "smiles" in question:
        ir = re.search(r"(?:红外|(?<![a-z0-9_])ir)\s*(?:吸收)?(?:峰|强度|光谱)", question)
        if ir or re.search(r"极小值|构象|振动频率|振动峰", question):
            # Whitespace can delimit an embedded SMILES before Chinese prose.
            # Keep any following identifier mandatory (including unknown fields).
            # The explicit molecular label is independent evidence for a short
            # query like 红外峰, whose two bigrams otherwise overlap.
            question, count = re.subn(
                r"(?<![a-z0-9_])smiles\s*[:=\uff1a]\s*[a-z0-9@+%#=:/\\()\[\]*-]{1,512}"
                r"(?: +(?=[一-鿿])| *(?=$|[,;\uff0c\u3002\uff1b\uff1f?]))",
                "smiles分子" if ir else "smiles", question,
            )
            if count:
                question = re.sub(r"(?<=[一-鿿]) (?=smiles)", "", question)
    # In a Chinese sampling window, the duration is observation data, not
    # a tool identifier. Keep the unit and leave bare IDs and formulas intact.
    question = re.sub(r"(?<=[前后每]) *[0-9]+(?:\.[0-9]+)? *(?=分钟|小时|秒钟)", ",", question)
    # A model-qualified request may be declarative ("...的 XYZ, ...").
    # Join whitespace around inline notation but keep every model token mandatory.
    if len(terms) > 1 and re.search(
        r"的 *[a-z0-9_]+[,;\uff0c\uff1b]|是不是|是否|怎么|如何|为何|为什么|哪些|能不能|帮我|什么|[吗呢?\uff1f]", question
    ):
        question = re.sub(r"(?<=[一-鿿]) (?=[a-z0-9_])|(?<=[a-z0-9_⁺⁻₊₋+\u2212-]) (?=[一-鿿])", "", question)
    if " " in question or not re.search(r"[一-鿿]", question):
        return ""
    return re.sub(
        r"(?:怎么|怎样|如何)比较(?=[?\uff1f。]?$)|能不能|不能|是否|怎么|怎样|如何|可以|需要|应该|已有|查看|检查|提取|支持|使用|推荐", " ", question
    )


def _question_score(pairs: list[tuple[int, str]], text: str, context_end: int) -> int:
    """Weight distinct evidence and continuous phrases, not repetitions."""
    hits = [(i, pair) for i, pair in pairs if pair in text]
    if len(hits) < 2:
        return 0

    def independent(sentence, *, cross_sentence=False):
        # Two distinct non-overlapping pairs in both question and description.
        spans = [(i, pair, sentence.find(pair), sentence.rfind(pair))
                 for i, pair in hits if pair in sentence
                 and not (cross_sentence and (i < context_end or "的" in pair))]
        return any(
            j >= i + 2 and j >= context_end and left != right
            and (end_b >= start_a + 2 or end_a >= start_b + 2)
            for i, left, start_a, end_a in spans
            for j, right, start_b, end_b in spans
        )

    # A condition or grammatical fragment (e.g. 的 + the first character
    # of a noun) should not connect unrelated sentences in a multi-topic card.
    if not independent(text, cross_sentence=True) and not any(independent(part) for part in text.split("。")):
        return 0
    triples = {left + right[1] for (i, left), (j, right) in pairwise(hits)
               if j == i + 1 and left + right[1] in text}
    return len({word for _, word in hits}) + len(triples)


def _question_matches(
    question: str,
    names: list[str],
    descriptions: dict[str, str],
    inputs: dict[str, frozenset[str]],
) -> tuple[tuple[str, int], ...]:
    """Conservative fallback for a single unsegmented Chinese query, never a route."""
    pairs = [(m.start(), m[1]) for m in re.finditer(r"(?=([一-鿿]{2}))", question)]
    if len(pairs) < 2:
        return ()
    # A leading condition ends at punctuation or a removed question/action
    # word. Do not split domain words merely because they contain 时 or 下.
    prefix = re.match(r"[一-鿿]{2,12}?(?:下|时|期间)(?=\W)", question)
    context_end = prefix.end() if prefix else 0
    identifiers = re.findall(r"[a-z0-9_₀-₉⁰¹²³⁴-⁹⁺⁻₊₋]+(?:[+\u2212-](?![a-z0-9_]))?", question)
    scores = {}
    for name in names:
        text = _search_notation(f"{name} {descriptions[name]}".casefold())
        if not all(term in text or term in inputs[name] for term in identifiers):
            continue
        if score := _question_score(pairs, text, context_end):
            scores[name] = score
    return tuple(sorted(scores.items(), key=lambda row: -row[1]))


def _matching_descriptions(
    descriptions: dict[str, str],
    inputs: dict[str, frozenset[str]],
    query: str | None,
    stage_tools: frozenset[str] | None,
) -> tuple[tuple[str, int], ...]:
    terms = _search_notation(query or "").casefold().split()
    names = sorted(
        descriptions.keys() if stage_tools is None else descriptions.keys() & stage_tools
    )
    if not terms:
        return tuple((name, 0) for name in names)
    matches = []
    parameter_matches = []
    for name in names:
        text = _search_notation(f"{name} {descriptions[name]}".casefold())
        if all(term in text for term in terms):
            matches.append(name)
        elif all(term in text or term in inputs[name] for term in terms):
            parameter_matches.append(name)
    if (not matches and not parameter_matches and "chem_compute_project_tasks" in names
            and "job_ids" in inputs["chem_compute_project_tasks"] and query and _collection_job_ids(query)):
        return (("chem_compute_project_tasks", 0),)
    if not matches and not parameter_matches and (question := _question_text(terms)):
        return _question_matches(question, names, descriptions, inputs)
    return tuple((name, 0) for name in matches + parameter_matches)


def _catalog_search(
    arguments: JsonDict, result: JsonDict, mode: ExecutionMode, catalog: Callable, stage: str | None
) -> JsonDict:
    global_query = bool(arguments.get("query")) and not {"server", "search_servers"}.intersection(arguments)
    multi = global_query or "search_servers" in arguments
    requested = SERVER_CHOICES if global_query else arguments.get("search_servers", [result["server"]])
    limit, offset = arguments.get("limit", 16), arguments.get("offset", 0)
    if (
        any(key in arguments for key in ("selections", "tool", "tools"))
        or (multi and "server" in arguments)
        or not isinstance(requested, list)
        or (not global_query and not 1 <= len(requested) <= 8)
        or any(not isinstance(server, str) or not server.strip() for server in requested)
        or type(limit) is not int
        or not 1 <= limit <= 100
        or type(offset) is not int
        or offset < 0
    ):
        return dict(
            result,
            error=canonical_mcp_error(
                code="invalid_catalog_search",
                message="Use query, server or up to eight search_servers. Request 1 to 100 results, served in pages of at most 32.",
            ),
        )
    limit = min(limit, 32)
    servers = (
        [normalize_compute_server_name(server, stage=stage) for server in requested] if multi else requested
    )
    if len(set(servers)) != len(servers) or any(server not in SERVER_CHOICES for server in servers):
        return dict(
            result,
            error=canonical_mcp_error(
                code="invalid_catalog_search",
                message="Provide distinct servers from the current catalog.",
            ),
            next_call=dict(tool="chem_compute_list_servers", arguments={"compact": True}),
        )
    try:
        known = _client_tool_versions(arguments, stage)
    except ValueError as exc:
        return dict(
            result, error=canonical_mcp_error(code="invalid_tool_versions", message=str(exc))
        )
    query = arguments.get("query")
    detail = result["detail"]
    scope = _schema_scope()
    refresh = arguments.get("refresh") is True
    stage_tools = frozenset(MCP_DISCOVERY_STAGE_TOOLS[stage]) if stage else None
    directory = _schema_directory(mode, catalog)
    unavailable = []
    catalogs = {}
    index_hits = 0
    with _MCP_DISCOVERY_CACHE_LOCK:
        _use_discovery_scope(scope, servers if refresh else ())
        loader = mcp_loader.load_server_module
        for server in servers:
            try:
                index = _catalog_index(
                    server,
                    mode,
                    scope,
                    catalog,
                    loader,
                    directory,
                    _REFRESH_GENERATIONS.get(server, 0),
                )
                catalogs[server] = index
                index_hits += index.from_disk
            except (ImportError, FileNotFoundError) as exc:
                unavailable.append(_unavailable_domain(server, exc))
        for search in _question_variants(query):
            ranked = [
                (server, name, score)
                for server, index in catalogs.items()
                for name, score in index.matches(search, stage_tools)
            ]
            if ranked:
                break
        # Rank fallback questions across domains before slicing. Exact matches
        # and parameter/keyword requests retain the original catalog order.
        if ranked and all(score for _, _, score in ranked):
            ranked.sort(key=lambda row: -row[2])
        matches = [(server, name) for server, name, _ in ranked]
        catalog_version = _digest(
            [
                _schema_runtime() if directory else runtime_server_version(),
                scope,
                mode.value,
                servers,
                stage,
                query,
                detail,
                unavailable,
                [
                    [
                        server,
                        name,
                        (
                            catalogs[server].description_versions
                            if detail == "index"
                            else catalogs[server].definition_versions
                        )[name],
                    ]
                    for server, name in matches
                ],
            ]
        )
        if arguments.get("catalog_version", catalog_version) != catalog_version:
            restart = {
                key: value
                for key, value in arguments.items()
                if key not in {"offset", "catalog_version", "if_schema_version"}
            }
            return dict(
                result,
                error=canonical_mcp_error(
                    code="catalog_version_mismatch",
                    message="The catalog selection changed. Restart from the first page.",
                ),
                next_call=dict(tool="chem_compute_list_tools", arguments=restart),
            )
        page = []
        for server, name in matches[offset : offset + limit]:
            if detail == "index":
                item = _index_tool(server, name, mode, scope, catalogs[server])
            else:
                try:
                    item = _named_tool(
                        server,
                        name,
                        mode,
                        detail,
                        scope,
                        catalog,
                        loader,
                        directory,
                        _REFRESH_GENERATIONS.get(server, 0),
                    )
                except (ImportError, FileNotFoundError) as exc:
                    issue = _unavailable_domain(server, exc)
                    if issue not in unavailable:
                        unavailable.append(issue)
                    continue
            if item.schema_version:
                page.append((server, item))
    schema_version = _digest(
        [catalog_version, offset, limit, [item.schema_version for _, item in page]]
    )
    unchanged = (
        not refresh and not unavailable and arguments.get("if_schema_version") == schema_version
    )
    unavailable_set = {entry["server"] for entry in unavailable}
    invalidated = [
        dict(server=server, name=name, reason="unavailable")
        for server, name in known
        if server in catalogs
        and server not in unavailable_set
        and name not in catalogs[server].descriptions
    ]
    output = dict(
        result,
        status="partial" if unavailable else "ok",
        server="multiple" if multi else servers[0],
        requested_server=None if multi else result["requested_server"],
        stage=stage,
        available_tool_count=sum(len(index.descriptions) for index in catalogs.values()),
        **_project_tools(
            page, known, invalidated, include_route=True, unchanged=unchanged, refresh=refresh
        ),
        schema_version=schema_version,
        not_modified=unchanged,
        catalog_version=catalog_version,
        match_count=len(matches),
        offset=offset,
        **({"unavailable_servers": unavailable} if unavailable else {}),
        **({"catalog_cache_hits": index_hits} if index_hits else {}),
    )
    if unavailable:
        retry = {
            key: value
            for key, value in arguments.items()
            if key
            not in {
                "server",
                "search_servers",
                "offset",
                "catalog_version",
                "if_schema_version",
                "known_tool_versions",
            }
        }
        retry.update(
            search_servers=[entry["server"] for entry in unavailable],
            refresh=True,
            execution_mode=mode.value,
            detail=detail,
        )
        _retry_versions(known, retry, unavailable_set)
        if len(unavailable) > 8:
            retry.pop("search_servers")
        output["retry_call"] = dict(tool="chem_compute_list_tools", arguments=retry)
    if offset + limit < len(matches):
        next_offset = offset + limit
        follow_up = {
            key: value
            for key, value in arguments.items()
            if key not in {"refresh", "if_schema_version", "known_tool_versions"}
        }
        if known:
            remaining_versions = defaultdict(dict)
            for server, name in matches[next_offset:]:
                if (server, name) in known:
                    remaining_versions[server][name] = known[server, name]
            if remaining_versions:
                follow_up["known_tool_versions"] = dict(remaining_versions)
        follow_up.update(offset=next_offset, catalog_version=catalog_version)
        output["next_call"] = dict(tool="chem_compute_list_tools", arguments=follow_up)
    elif offset >= len(matches) and offset:
        output.update(
            empty_reason="catalog_offset_exhausted",
            next_call=dict(
                tool="chem_compute_list_tools",
                arguments={
                    key: value
                    for key, value in arguments.items()
                    if key not in {"offset", "catalog_version", "if_schema_version"}
                },
            ),
        )
    elif not matches and unavailable:
        output.update(empty_reason="catalog_coverage_incomplete", next_call=output["retry_call"])
    elif not matches:
        output["empty_reason"] = (
            "query_matches_no_tools" if query else "stage_filter_matches_no_tools"
        )
        if query:
            needle = "_".join(query.casefold().split())
            routes = defaultdict(list)
            for server, index in catalogs.items():
                for name in index.descriptions:
                    routes[name].append(server)
            nearest = get_close_matches(needle, routes, n=1)
            if nearest:
                name = nearest[0]
                output["next_call"] = (
                    _discovery_call(
                        routes[name][0], tool=name, detail="full", execution_mode=mode.value
                    )
                    if len(routes[name]) == 1
                    else dict(
                        tool="chem_compute_list_tools",
                        arguments=dict(
                            detail="input",
                            execution_mode=mode.value,
                            selections={server: [name] for server in routes[name]},
                        ),
                    )
                )
        if global_query:
            output.setdefault("next_call", dict(tool="chem_compute_list_servers", arguments={"compact": True}))
        elif "next_call" not in output:
            listing = {"search_servers": requested} if multi else {"server": servers[0]}
            output["next_call"] = dict(
                tool="chem_compute_list_tools",
                arguments=dict(listing, detail="index", limit=limit, execution_mode=mode.value),
            )
    return output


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
        or any(
            key in arguments
            for key in (
                "tool",
                "tools",
                "server",
                "stage",
                "query",
                "search_servers",
                "limit",
                "offset",
                "catalog_version",
            )
        )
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
    requested_tool = str(arguments.get("tool") or "").strip() or None
    stage = str(arguments.get("stage") or "").strip().lower() or None
    server = normalize_compute_server_name(arguments.get("server"), stage=stage)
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
    # The SDK moves the request's execution mode into the invocation context.
    # Pin it again so continuations and restart calls survive a different default.
    page = _discover(dict(arguments, execution_mode=execution_mode.value), result, execution_mode, catalog, stage)
    # Attach the read suggestion to this query only, never to a cached tool schema.
    if (page.get("status") in {"ok", "partial"} and not page.get("next_call")
            and any(item["name"] == "chem_compute_project_tasks"
                    for item in [*page["tools"], *page.get("reused_tools", [])])
            and arguments.get("query")):
        query = arguments["query"]
        if _named_submission_question(query):
            # A label is not a task ID. Compare scoped records across pages;
            # do not infer a project from the server's working directory.
            root = os.environ.get("CHEM_COMPUTE_PROJECT_ROOT", "").strip()
            if Path(root).is_absolute():
                page["next_call"] = {
                    "tool": "chem_compute_project_tasks",
                    "arguments": {"project_root": root, "execution_mode": execution_mode.value, "view": "full",
                                  "fields": ["context.display_name", "context.remote_name",
                                             "objective_ref", "branch_ref", "event_id"]},
                }
            return page
        if (jobs := _vasp_copy_review(query)) is not None:
            root = os.environ.get("CHEM_COMPUTE_PROJECT_ROOT", "").strip()
            # Do not widen a dated/labelled request or opt in to hashing
            # when the question only permits looking at stored records.
            if not Path(root).is_absolute() or re.search(
                r"昨天|昨日|昨晚|今天|今日|前天|上周|日期|时间|标签|指定|只看|只查|只读记录|"
                r"(?:不|别|免|禁止).{0,6}(?:读|扫|打开|访问|哈希|校验)", query
            ):
                return page
            check = {"project_root": root, "execution_mode": execution_mode.value,
                     "engine": "vasp", "view": "results",
                     "fields": ["collection_repair", "collection_repair.local_files"]}
            if jobs:
                check["job_ids"] = jobs
            elif re.search(r"优化|弛豫", query):
                check["review_filter"] = {"task_family": ["relax", "adsorption", "cell_relax"]}
            page["next_call"] = {"tool": "chem_compute_project_tasks", "arguments": check}
            return page
        if not (jobs := _collection_job_ids(query)):
            return page
        # A copied lookup must not silently follow a new session's defaults.
        # Request recorded evidence only, not executable task continuations.
        root = os.environ.get("CHEM_COMPUTE_PROJECT_ROOT", "").strip() or str(Path.cwd())
        fields = ["target", "recorded_at_ns", "review.collection", "metrics", "recovery_children"]
        if _band_question(arguments["query"]):
            fields.extend(["task_record_ref", "collection_repair", "collection_repair.local_files"])
        elif _RESTART_QUESTION.search(arguments["query"]):
            fields.extend(["restart_review", "vasp_evidence"])
        page["next_call"] = {
            "tool": "chem_compute_project_tasks",
            "arguments": {"project_root": root, "execution_mode": execution_mode.value,
                          "view": "results", "job_ids": jobs,
                          "fields": fields},
        }
    return page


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
    if "tool" in arguments and not requested_tool:
        return dict(
            result,
            error=canonical_mcp_error(
                code="invalid_tool_selection",
                message="Use a nonempty tool name or omit tool to browse the catalog.",
            ),
        )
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
    if (query and "server" not in arguments) or any(
        key in arguments for key in ("search_servers", "limit", "offset", "catalog_version")
    ):
        return _catalog_search(arguments, result, execution_mode, catalog, stage)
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
    directory = _schema_directory(execution_mode, catalog) if detail == "index" else None
    with _MCP_DISCOVERY_CACHE_LOCK:
        _use_discovery_scope(scope, (server,) if refresh else ())
        loader = mcp_loader.load_server_module
        try:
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
                directory,
                _REFRESH_GENERATIONS.get(server, 0),
            )
        except (ImportError, FileNotFoundError) as exc:
            return dict(
                result,
                error=canonical_mcp_error(
                    code="domain_catalog_unavailable",
                    message="The requested domain catalog could not be loaded.",
                    retryable=True,
                ),
                unavailable_servers=[_unavailable_domain(server, exc)],
                next_call=dict(
                    tool="chem_compute_list_tools", arguments=dict(arguments, refresh=True)
                ),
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
    if view.index_from_disk:
        result["catalog_cache_hits"] = 1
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
