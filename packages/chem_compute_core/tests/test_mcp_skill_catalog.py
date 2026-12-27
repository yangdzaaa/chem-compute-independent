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


def test_binding_reads_each_document_once_and_reloads_next_time(tmp_path, monkeypatch):
    roots = (tmp_path / "source", tmp_path / "installed")
    files = []
    for root in roots:
        entry = root / "sample/SKILL.md"
        ref = root / "sample/references/workflows.md"
        _example(entry, "read", {"x": 1})
        _example(ref, "read", {"x": 2})
        entry.write_text(entry.read_text().replace("demo", "first") + "[more](references/workflows.md)\n")
        files.extend([entry, ref])
    reads = []
    original = Path.read_text

    def count(path, *args, **kwargs):
        if path in files:
            reads.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", count)
    assert skill_bindings(_snapshot(), *roots, helpers)["examples"] == 2
    assert sorted(reads) == sorted(files)
    reads.clear()
    skill_bindings(_snapshot(), roots[0], roots[0], helpers)
    assert sorted(reads) == sorted(files[:2])
    _example(files[-1], "read", {"x": 3})
    with pytest.raises(AssertionError, match=r"workflows\.md"):
        skill_bindings(_snapshot(), *roots, helpers)


def test_bulk_lookup_rejects_duplicate_default_marker_and_unclosed_example(tmp_path):
    entry = tmp_path / "sample/SKILL.md"
    ref = entry.parent / "references/workflows.md"
    for file in (entry, ref):
        _example(file, "read", {"x": 1})
    with pytest.raises(AssertionError, match="exactly one"):
        skill_bindings(_snapshot(), tmp_path, tmp_path, helpers)
    ref.write_text('```json mcp=read case=unique\n{"x":1}\n')
    with pytest.raises(ValueError, match="unclosed"):
        skill_bindings(_snapshot(), tmp_path, tmp_path, helpers)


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
