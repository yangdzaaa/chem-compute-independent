"""Portable local reference lookup and report checks."""

import json
import os
from pathlib import Path

import pytest
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    skill_example,
    start_mcp_server,
)


def test_legacy_search_returns_readable_source_locations(tmp_path):
    ref = tmp_path / ("reference.md" if os.name == "nt" else "reference:Si.md")
    ref.write_text("index\n--energy: Si\nEnergy: 0\n", encoding="utf-8")
    args = skill_example("chem-real-compute-orchestration", "legacy_search",
                         case="literal-legacy-flag", reference="methods.md")
    with start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_LEGACY_ROOT": str(tmp_path),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "ev"),
    }) as proc:
        initialize_mcp(proc)
        for term in ("Si", "--energy"):
            args["arguments"]["query"] = term
            page = call_mcp_tool(proc, "chem_compute_call_tool", args, 2)
            match, = page["result"]["results"]
            assert Path(match["path"]) == ref and match["line"] == 2
            assert "--energy: Si" in match["preview"]
            result = call_mcp_tool(proc, "chem_compute_call_tool", {
                "server": "legacy-reuse", "tool": "legacy_read_file",
                "arguments": {"path": match["path"], "start_line": match["line"], "max_lines": 1},
            }, 3)
            assert result["result_status"] == "ok" and "--energy: Si" in str(result["result"])


def test_legacy_rg_preserves_drive_prefix_and_limits_results(tmp_path, monkeypatch):
    legacy = load_mcp_module("mcp_legacy_reuse")
    filename = r"C:\work\source.md"

    def search(command, **kwargs):
        assert "--json" in command
        assert command[command.index("--") + 1:] == ["--help", str(tmp_path)]
        lines = [{"type": "match", "data": {
            "path": {"text": filename}, "line_number": n, "lines": {"text": "--help: text\n"},
        }} for n in (12, 18)]
        return legacy.subprocess.CompletedProcess(command, 0, "\n".join(map(json.dumps, lines)))

    monkeypatch.setattr(legacy, "local_command_path", lambda _: "test-rg")
    monkeypatch.setattr(legacy.subprocess, "run", search)
    response = legacy.legacy_search({"roots": [str(tmp_path)], "query": "--help", "max_results": 1})
    row, = response["results"]
    assert row["path"] == filename and row["line"] == 12


@pytest.mark.parametrize("available", [True, False])
def test_report_compiler_selection_is_offline(tmp_path, monkeypatch, available):
    render = load_mcp_module("servers.report_render")
    monkeypatch.setattr(render.tempfile, "mkdtemp", lambda **kw: str(tmp_path))
    monkeypatch.setattr(render, "local_command_path", lambda name: name)
    monkeypatch.setattr(render.shutil, "which", lambda name: name if available or name == "tectonic" else None)
    monkeypatch.setattr(render, "run_process", lambda **kwargs: kwargs)
    result = render.report_render_latex_smoke({"timeout_seconds": 14})
    expected = "pdflatex" if available else "tectonic"
    assert result["command"][0] == result["tool_id"] == result["compiler"] == expected
    assert result["timeout_seconds"] == 14
    if not available:
        assert {"--only-cached", "--untrusted"} <= set(result["command"])
