"""Bounded read-only lookup of existing legacy source references."""
from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
from pathlib import Path

import yaml
from chem_mcp_shared import JsonDict, ToolSpec
from mcp_operation_values import compact_text as compact_text
from mcp_operation_values import local_command_path as local_command_path
from mcp_operation_values import optional_string as optional_string
from mcp_paths import PROJECT_ROOT as PROJECT_ROOT
from mcp_runtime_inventory import DEFAULT_DESIGN_ROOT as DEFAULT_DESIGN_ROOT
from mcp_support_catalog import legacy_reuse_tools as catalog_legacy_reuse_tools
from mcp_text_files import (
    flatten_yaml_items,
    iter_text_files,
    read_text_window,
    resolve_under_any_root,
)

DEFAULT_LEGACY_ROOT = Path(
    os.environ.get("CHEM_COMPUTE_LEGACY_ROOT") or PROJECT_ROOT / "legacy"
).resolve()


def legacy_reuse_tools() -> list[ToolSpec]:
    return catalog_legacy_reuse_tools({
        'legacy_anchor_lookup': legacy_anchor_lookup,
        'legacy_list_roots': legacy_list_roots,
        'legacy_read_file': legacy_read_file,
        'legacy_search': legacy_search,
    })


def legacy_roots(arguments: JsonDict | None = None) -> list[Path]:
    roots = []
    if arguments:
        for raw in arguments.get("roots") or []:
            roots.append(Path(str(raw)))
    if not roots:
        roots.append(DEFAULT_LEGACY_ROOT)
    return [root for root in roots if root.exists()]


def legacy_search(arguments: JsonDict) -> JsonDict:
    query = str(arguments["query"])
    pattern = query.lower()
    max_results = int(arguments.get("max_results") or 30)
    max_file_bytes = int(arguments.get("max_file_bytes") or 1_000_000)
    results: list[JsonDict] = []
    roots = legacy_roots(arguments)
    requested = arguments.get("roots") or [DEFAULT_LEGACY_ROOT]
    missing = [str(path) for path in requested if Path(path) not in roots]
    for root in roots:
        rg = local_command_path("rg")
        if rg != "rg" or shutil.which("rg"):
            rg_result = subprocess.run(
                [
                    rg,
                    "--fixed-strings",
                    "--ignore-case",
                    "--line-number",
                    "--json",
                    "--max-count",
                    str(max_results + 1 - len(results)),
                    "--max-filesize",
                    str(max_file_bytes),
                    "--",
                    query,
                    str(root),
                ],
                cwd=str(PROJECT_ROOT),
                text=True,
                capture_output=True,
                timeout=20,
                check=False,
            )
            # If rg failed, the fallback will scan the same files. Do not
            # append partial stdout from that attempt a second time.
            for line in rg_result.stdout.split("\n") if rg_result.returncode == 0 else ():
                if len(results) > max_results:
                    break
                if not line:
                    continue
                event = json.loads(line)
                if event["type"] != "match":
                    continue
                match = event["data"]
                raw_path = match["path"].get("text")
                if raw_path is None:
                    raw_path = os.fsdecode(base64.b64decode(match["path"]["bytes"]))
                preview = match["lines"].get("text")
                if preview is None:
                    preview = base64.b64decode(match["lines"]["bytes"]).decode(errors="replace")
                results.append(
                    {
                        "path": raw_path,
                        "root": str(root),
                        "line": match["line_number"],
                        "preview": compact_text(preview.rstrip("\r\n")),
                    }
                )
            if len(results) > max_results:
                break
            if rg_result.returncode in {0, 1}:
                continue
        for path in iter_text_files(root):
            if len(results) > max_results:
                break
            try:
                if path.is_symlink() or path.stat().st_size > max_file_bytes:
                    continue
                for line_number, line in enumerate(
                    path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1
                ):
                    if pattern in line.lower():
                        results.append(
                            {
                                "path": str(path),
                                "root": str(root),
                                "line": line_number,
                                "preview": compact_text(line),
                            }
                        )
                        if len(results) > max_results:
                            break
            except OSError:
                continue
        if len(results) > max_results:
            break
    return {
        "status": "not_ready" if not roots else "partial" if missing else "ok",
        "missing_roots": missing,
        "query": query,
        "results": results[:max_results],
        "truncated": len(results) > max_results,
        "boundary": "legacy hits are behavior references; do not import legacy packages as production dependencies",
    }


def legacy_read_file(arguments: JsonDict) -> JsonDict:
    allowed_roots = [*legacy_roots(), DEFAULT_DESIGN_ROOT]
    path = resolve_under_any_root(str(arguments["path"]), allowed_roots)
    return read_text_window(
        path=path,
        start_line=int(arguments.get("start_line") or 1),
        max_lines=int(arguments.get("max_lines") or 200),
        max_chars=int(arguments.get("max_chars") or 20000),
    )


def legacy_anchor_lookup(arguments: JsonDict) -> JsonDict:
    anchor_path = DEFAULT_DESIGN_ROOT / "08_实施规格" / "05_LEGACY_CODE_ANCHOR_MAP.yaml"
    if not anchor_path.resolve().is_relative_to(DEFAULT_DESIGN_ROOT.resolve()):
        return {"status": "blocked", "blockers": ["anchor_map_outside_design_root"]}
    if not anchor_path.is_file():
        return {"status": "not_ready", "error": f"missing anchor map: {anchor_path}"}
    anchor_id = optional_string(arguments.get("anchor_id"))
    query = optional_string(arguments.get("query"))
    if not anchor_id and not query:
        return {
            "status": "ok", "anchor_map": str(anchor_path), "truncated": False,
            "results": [{"summary": "provide anchor_id or query", "map_bytes": anchor_path.stat().st_size}],
        }
    data = yaml.safe_load(anchor_path.read_text(encoding="utf-8")) or {}
    max_results = int(arguments.get("max_results") or 20)
    matches: list[JsonDict] = []
    for item in flatten_yaml_items(data):
        if anchor_id and str(item.get("anchor_id", item.get("id", ""))) != anchor_id:
            continue
        if query and query.lower() not in yaml.safe_dump(item, allow_unicode=True, sort_keys=False).lower():
            continue
        matches.append(item)
        if len(matches) > max_results:
            break
    return {
        "status": "ok", "anchor_map": str(anchor_path), "results": matches[:max_results],
        "truncated": len(matches) > max_results,
    }


def legacy_list_roots() -> JsonDict:
    return {
        "status": "ok",
        "roots": [
            {"path": str(DEFAULT_LEGACY_ROOT), "exists": DEFAULT_LEGACY_ROOT.exists()},
            {"path": str(DEFAULT_DESIGN_ROOT), "exists": DEFAULT_DESIGN_ROOT.exists()},
        ],
        "authority_hint": "Use legacy_search/read_file for old code and design_kb tools for target design.",
    }
