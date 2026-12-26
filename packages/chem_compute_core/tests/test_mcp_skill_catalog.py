"""Binding and location checks for examples. Never dispatch tools from Skill documents."""

import json
from pathlib import Path

import _mcp_test_helpers as helpers
import pytest
from tools.portable_install_smoke import skill_bindings


def _example(path: Path, tool: str, args: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"```json mcp={tool} case=demo\n{json.dumps(args)}\n```\n", encoding="utf-8")


def _snapshot():
    return {
        "public": {"chem_compute_call_tool": {"inputSchema": {}}},
        "rows": {
            "compute": {"chem_compute_call_tool": {"canonical_name": "chem_compute_call_tool", "inputSchema": {}}},
            "one": {"read": {
                "canonical_name": "read",
                "inputSchema": {"required": ["x"], "properties": {"x": {"type": "integer"}}},
            }},
        },
    }


def test_reference_locations_do_not_change_default_lookup(tmp_path):
    for root in (tmp_path / "source", tmp_path / "installed"):
        _example(root / "sample/SKILL.md", "read", {"x": 1})
        _example(root / "sample/references/workflows.md", "other", {"x": 2})
        _example(root / "sample/references/sub/extra.md", "read", {"x": 3})
    src, dest = tmp_path / "source", tmp_path / "installed"
    assert helpers.skill_example("sample", "read", case="demo", skills_root=src) == {"x": 1}
    assert helpers.skill_example("sample", "other", case="demo", skills_root=src) == {"x": 2}
    assert helpers.skill_example(
        "sample", "read", case="demo", skills_root=src, reference="sub/extra.md"
    ) == {"x": 3}
    assert len(helpers.skill_example_keys(src)) == 3
    snapshot = _snapshot()
    snapshot["rows"]["one"]["other"] = {"canonical_name": "other", "inputSchema": {}}
    assert skill_bindings(snapshot, src, dest, helpers)["examples"] == 3
    _example(dest / "sample/references/sub/extra.md", "read", {"x": 4})
    with pytest.raises(AssertionError, match=r"sub/extra\.md"):
        skill_bindings(snapshot, src, dest, helpers)


def test_binding_reports_ambiguous_domain_and_validates_mixed_batch_rows(tmp_path):
    snapshot = _snapshot()
    snapshot["rows"]["two"] = {"read": {"canonical_name": "read", "inputSchema": {"required": ["y"]}}}
    source = tmp_path / "sample/SKILL.md"
    _example(source, "read", {"y": 2})
    with pytest.raises(AssertionError, match="ambiguous"):
        skill_bindings(snapshot, tmp_path, tmp_path, helpers)
    _example(source, "read", {"server": "two", "tool": "read", "arguments": {"y": 2}})
    batch = [
        {"id": "a", "server": "two", "tool": "read", "arguments": {"y": 2}},
        {"id": "b", "server": "one", "tool": "read", "arguments": {"x": "wrong"}},
    ]
    path = tmp_path / "sample/references/cases.md"
    _example(path, "chem_compute_call_tool", {"batch": batch})
    with pytest.raises(AssertionError, match=r"cases.md.*batch\[1\].*wrong"):
        skill_bindings(snapshot, tmp_path, tmp_path, helpers)
    batch[1]["arguments"]["x"] = 3
    _example(path, "chem_compute_call_tool", {"batch": batch})
    assert skill_bindings(snapshot, tmp_path, tmp_path, helpers)["examples"] == 2
    snapshot["rows"]["one"]["read"]["call_with"] = "chem_compute_call_tool"
    with pytest.raises(AssertionError, match="does not support local batches"):
        skill_bindings(snapshot, tmp_path, tmp_path, helpers)
    batch[1].update(server="compute", tool="chem_compute_call_tool")
    _example(path, "chem_compute_call_tool", {"batch": batch})
    with pytest.raises(AssertionError, match="must be called directly"):
        skill_bindings(snapshot, tmp_path, tmp_path, helpers)
