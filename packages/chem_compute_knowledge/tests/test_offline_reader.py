"""Exercise the standalone reader without a personal catalogue or network."""

import importlib
import json
import sys
from pathlib import Path

import pytest

ASSETS = Path(__file__).resolve().parents[3] / ".codex/skills/chem-knowledge/assets/chemexpert-73"


@pytest.fixture
def reader(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ASSETS))
    previous = set(sys.modules)
    monkeypatch.setenv("CHEM_COMPUTE_KNOWLEDGE_ROOT", str(tmp_path))
    try:
        module = importlib.import_module("search")
        assert Path(module.__file__).resolve() == ASSETS / "search.py"
        monkeypatch.setattr(module, "__file__", str(tmp_path / "search.py"))
        (tmp_path / "integration").mkdir()
        (tmp_path / "integration/library.sqlite3").touch()
        yield module
    finally:
        for name in set(sys.modules) - previous:
            if name in {"search", "integration"} or name.startswith("integration."):
                sys.modules.pop(name)


@pytest.mark.parametrize("raw", ["null", "[]", "{}", "[false]", '[{"row":1,"row":2}]', "[NaN]"])
def test_invalid_selectors_never_run_an_unfiltered_lookup(reader, monkeypatch, capsys, raw):
    monkeypatch.setattr(reader, "search_library", lambda *_a, **_k: pytest.fail("unexpected lookup"))
    monkeypatch.setattr(sys, "argv", ["search.py", "key", "--action", "fields", "--requirements", raw])
    with pytest.raises(SystemExit) as error:
        reader.main()
    assert error.value.code == 2
    assert "--requirements" in capsys.readouterr().err


def test_workflow_preserves_order_and_explicit_method(reader, monkeypatch, capsys):
    conditions = [{"record_id": "b"}, {"record_id": "a"}]

    def query(text, **kwargs):
        assert text == "chem-orca"
        assert kwargs["action"] == "workflow" and kwargs["mode"] == "hybrid"
        assert kwargs["requirements"] == conditions
        return {"action": "workflow", "hits": [], "selection": conditions}

    monkeypatch.setattr(reader, "search_library", query)
    monkeypatch.setattr(sys, "argv", [
        "search.py", "chem-orca", "--action", "workflow", "--mode", "hybrid",
        "--other", "Hessian", "--requirements", json.dumps(conditions),
    ])
    reader.main()
    assert json.loads(capsys.readouterr().out)["selection"] == conditions


def test_text_result_identifies_its_scope_and_continuation(reader, monkeypatch, capsys):
    def query(text, **kwargs):
        return {
            "action": "search", "index_only": True, "snapshot": 73, "next_offset": 5,
            "hits": [dict(id="entry", title="A", subject="B", level_label="C",
                          locator="p.1", excerpt="value", file="local")],
        }

    monkeypatch.setattr(reader, "search_library", query)
    monkeypatch.setattr(sys, "argv", ["search.py", "value"])
    reader.main()
    output = capsys.readouterr().out
    assert "entry" in output and "快照 73" in output
    assert "仅索引" in output and "--offset 5" in output
