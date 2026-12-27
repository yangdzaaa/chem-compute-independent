from __future__ import annotations

import os
import re
import stat
import tomllib
from pathlib import Path

from chem_mcp_shared import JsonDict, ToolSpec, object_schema

CODEX_HOME = Path.home() / ".codex"
CODEX_CONFIG = CODEX_HOME / "config.toml"
CODEX_MCP_ROOT = CODEX_HOME / "mcp"
SKILL_ROOTS = [
    CODEX_HOME / "skills",
    Path.home() / ".codex-switcher" / "skills",
    Path.home() / ".agents" / "skills",
    Path.home() / ".cc-switch" / "skills",
]
if (shared_skills := os.environ.get("CHEM_COMPUTE_SHARED_SKILLS_ROOT")) and Path(shared_skills).is_absolute():
    SKILL_ROOTS.insert(0, Path(shared_skills))
elif (source_skills := Path(__file__).resolve().parents[3] / ".codex" / "skills").is_dir():
    SKILL_ROOTS.insert(0, source_skills)


def tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="codex_ops_profile",
            description="Return Codex home, config, MCP root, and skill roots.",
            input_schema=object_schema({}),
            handler=codex_ops_profile,
        ),
        ToolSpec(
            name="codex_ops_list_mcp_config",
            description="List top-level Codex MCP server names from valid TOML, omitting settings and subtables.",
            input_schema=object_schema({}),
            handler=codex_ops_list_mcp_config,
        ),
        ToolSpec(
            name="codex_ops_list_skills",
            description="List distinct Codex skill files. Search managed shared or source skills first, then user skills.",
            input_schema=object_schema(
                {
                    "filter": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 500},
                }
            ),
            handler=codex_ops_list_skills,
        ),
        ToolSpec(
            name="codex_ops_check_wrapper",
            description="Check a regular wrapper file inside the local MCP root.",
            input_schema=object_schema({"script": {"type": "string", "pattern": r"\S"}}, required=["script"]),
            handler=codex_ops_check_wrapper,
        ),
        ToolSpec(
            name="codex_ops_read_config_snippet",
            description=(
                "Show up to five matches of a bare key or table name in Codex config.toml. Values and comments "
                "are redacted. Use context_lines=0 for matching lines only."
            ),
            input_schema=object_schema(
                {
                    "marker": {"type": "string", "pattern": r"\S"},
                    "context_lines": {"type": "integer", "minimum": 0, "maximum": 20, "default": 3},
                },
                required=["marker"],
            ),
            handler=codex_ops_read_config_snippet,
        ),
    ]


def codex_ops_profile(_arguments: JsonDict) -> JsonDict:
    return {
        "status": "ok",
        "codex_home": str(CODEX_HOME),
        "config": {"path": str(CODEX_CONFIG), "exists": CODEX_CONFIG.exists()},
        "mcp_root": {"path": str(CODEX_MCP_ROOT), "exists": CODEX_MCP_ROOT.exists()},
        "skill_roots": [{"path": str(path), "exists": path.exists()} for path in SKILL_ROOTS],
    }


def _read_config() -> tuple[str, str, JsonDict]:
    try:
        if not stat.S_ISREG(CODEX_CONFIG.stat().st_mode):
            return "invalid_configuration", "", {}
        text = CODEX_CONFIG.read_text(encoding="utf-8")
        return "ok", text, tomllib.loads(text)
    except FileNotFoundError:
        return "missing", "", {}
    except OSError:
        return "invalid_configuration", "", {}
    except (tomllib.TOMLDecodeError, UnicodeDecodeError):
        return "format_error", "", {}


def codex_ops_list_mcp_config(_arguments: JsonDict) -> JsonDict:
    # Only expose actual server table names, never lines of unparsed configuration.
    status, _, config = _read_config()
    tables = config.get("mcp_servers", {})
    if not isinstance(tables, dict) or not all(isinstance(value, dict) for value in tables.values()):
        status, tables = "format_error", {}
    servers = list(tables)
    return {
        "status": status,
        "config_path": str(CODEX_CONFIG),
        "server_count": len(servers),
        "servers": servers,
    }


def codex_ops_list_skills(arguments: JsonDict) -> JsonDict:
    filter_text = str(arguments.get("filter") or "").lower()
    limit = int(arguments.get("limit") or 100)
    skills = []
    seen = set()
    for root in SKILL_ROOTS:
        if not root.exists():
            continue
        for skill_file in root.rglob("SKILL.md"):
            name = skill_file.parent.name
            if (
                filter_text
                and filter_text not in name.lower()
                and filter_text not in str(skill_file).lower()
            ):
                continue
            try:
                resolved = skill_file.resolve(strict=True)
            except (OSError, RuntimeError):
                continue
            if resolved in seen or not resolved.is_file():
                continue
            seen.add(resolved)
            if len(skills) >= limit:
                return {"status": "ok", "skills": skills, "truncated": True}
            skills.append({"name": name, "path": str(skill_file)})
    return {"status": "ok", "skills": skills, "truncated": False}


def codex_ops_check_wrapper(arguments: JsonDict) -> JsonDict:
    script = str(arguments["script"])
    path = CODEX_MCP_ROOT / script
    try:
        if not path.is_relative_to(CODEX_MCP_ROOT) or ".." in path.parts:
            raise ValueError("outside wrapper directory")
        resolved = path.resolve()
        if not resolved.is_relative_to(CODEX_MCP_ROOT.resolve()):
            raise ValueError("outside wrapper directory")
        info = resolved.stat()
    except (FileNotFoundError, NotADirectoryError):
        info = None
    except (OSError, ValueError, RuntimeError):
        return {"status": "invalid", "script": script, "exists": None, "size": None}
    exists = info is not None and stat.S_ISREG(info.st_mode)
    return {
        "status": "ok" if exists else "missing",
        "script": script,
        "path": str(path),
        "exists": exists,
        "size": info.st_size if exists else None,
    }


# Apply only after tomllib validation. Mask all strings, including a triple
# quote or a comment marker inside another string, without shifting line numbers.
_TOML_LITERAL = re.compile(
    r'#[^\n]*'
    r'|"""(?:\\[\s\S]|(?!""")[^\\])*"{3,5}'
    r"|'''[\s\S]*?'{3,5}"
    r'|"(?:\\.|[^"\\])*"'
    r"|'[^']*'"
)


def _config_outline(text: str) -> list[tuple[str, str]]:
    """Pair searchable TOML names with redacted display lines at the original offsets."""
    outline = _TOML_LITERAL.sub(lambda m: "" if m[0].startswith("#") else "*" + "\n" * m[0].count("\n"), text)
    lines = []
    depth = 0
    for line, original in zip(outline.split("\n"), text.split("\n"), strict=True):
        # A numeric array element such as [123] also looks like a table.
        in_array = depth > 0
        depth += line.count("[") - line.count("]")
        if in_array:
            lines.append(("", "[redacted]" if original.strip() else ""))
            continue
        header = re.fullmatch(r"\s*\[([a-zA-Z0-9_.-]+)\]\s*", line)
        if header:
            name = f"[{header[1]}]"
            lines.append((name, name))
            continue
        field = re.match(r"\s*([a-zA-Z0-9_-]+)\s*=", line)
        if field:
            lines.append((field[1], f"{field[1]} = [redacted]"))
        else:
            lines.append(("", "[redacted]" if original.strip() else ""))
    if text.endswith("\n"):
        lines.pop()
    return lines


def codex_ops_read_config_snippet(arguments: JsonDict) -> JsonDict:
    marker = str(arguments["marker"])
    context = int(arguments.get("context_lines", 3))
    status, text, _ = _read_config()
    if status != "ok":
        return {"status": status, "marker": marker, "match_count": 0, "snippets": []}
    lines = _config_outline(text)
    matches = [index for index, (name, _) in enumerate(lines) if name and marker in name]
    snippets = []
    for index in matches[:5]:
        start = max(0, index - context)
        end = min(len(lines), index + context + 1)
        snippets.append({"line": index + 1, "text": "\n".join(line for _, line in lines[start:end])})
    return {
        "status": "ok", "marker": marker, "match_count": len(matches), "snippets": snippets,
        "truncated": len(snippets) < len(matches),
    }
