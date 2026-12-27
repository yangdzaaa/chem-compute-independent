"""Knowledge asset checks independent of personal databases and downloaded weights."""

import importlib
import sqlite3
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def offline(monkeypatch):
    root = Path(__file__).resolve().parents[3] / ".codex/skills/chem-knowledge/assets/chemexpert-73"
    monkeypatch.syspath_prepend(str(root))
    modules = set(sys.modules)
    try:
        yield importlib.import_module("integration.offline.library_neural")
    finally:
        for name in set(sys.modules) - modules:
            if name == "integration" or name.startswith("integration.offline"):
                sys.modules.pop(name, None)


def test_offline_model_lookup_after_catalog_migration(tmp_path, monkeypatch, offline):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("CHEM_COMPUTE_KNOWLEDGE_MODELS", raising=False)
    local = tmp_path / ".local/share/chem-compute/knowledge-models" / offline.REVISION
    local.mkdir(parents=True)
    with sqlite3.connect(":memory:") as db:
        db.execute("create table config (key text primary key, value text)")
        db.execute("insert into config values ('encoder', 'other')")
        assert offline.model_root(db) is None
        db.execute("update config set value=?", (offline.REVISION,))
        db.execute("insert into config values ('model_directory', 'relative/old')")
        assert offline.model_root(db) == local
        db.execute("update config set value=? where key='model_directory'", (str(tmp_path),))
        assert offline.model_root(db) == tmp_path
        monkeypatch.setenv("CHEM_COMPUTE_KNOWLEDGE_MODELS", "relative/requested")
        assert offline.model_root(db) is None
        monkeypatch.setenv("CHEM_COMPUTE_KNOWLEDGE_MODELS", str(local))
        assert offline.model_root(db) == local


@pytest.mark.parametrize("values", [[[float("nan")]], [[float("inf")]], [[1, 2]], [[2], [3]]])
def test_reranker_never_publishes_invalid_scores(offline, monkeypatch, values, tmp_path):
    monkeypatch.setattr(offline, "_forward", lambda *_: (np.array(values), None))
    with pytest.raises(ValueError, match="reranker"):
        offline.rerank(tmp_path, "query", ["document"])


@pytest.mark.parametrize("key", ["part", "offset"])
def test_overflow_rejected_before_database_open(offline, key, monkeypatch):
    library = importlib.import_module("integration.offline.local_library")
    monkeypatch.setattr(library, "connect", lambda *args: pytest.fail("database touched"))
    with pytest.raises(ValueError, match="invalid library"):
        library.search_library("", action="browse", **{key: 2**80})


@pytest.mark.parametrize("action", ["diagnose", "cases", "search", "workflow"])
@pytest.mark.parametrize("has_report", [True, False])
def test_exact_log_signal_never_falls_back_to_ranked_text(offline, tmp_path, monkeypatch,
                                                         action, has_report):
    library = importlib.import_module("integration.offline.local_library")
    monkeypatch.setattr(library, "library_root", lambda: tmp_path)
    monkeypatch.setattr(library, "snapshot", lambda _: 73)
    monkeypatch.setattr(library, "_rank", lambda *_: pytest.fail("unrelated text match"))
    report = {"bindings": {"missing": {}}, "alerts": {}} if has_report else {}
    monkeypatch.setattr(library.diagnostics, "load", lambda _: report)
    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE TABLE config (k, v)")
        db.execute("CREATE TABLE current (id, kind, visibility)")
        monkeypatch.setattr(library, "connect", lambda _: nullcontext(db))
        opts = {"action": action, "query": "ORCA Hessian incomplete"}
        if action == "search":
            opts["kind"] = "diagnostic"
        if action == "workflow":
            opts.update(query="chem-orca", kind="diagnostic", other=opts["query"])
        result = library.search_library(**opts)
        assert result["hits"] == [] and result["returned"] == 0
        assert result.get("task_search", result)["signal"] == "orca_incomplete_hessian"
        assert ("case_diagnostic_index_unavailable" in result.get("gaps", [])) != has_report
        if action == "workflow":
            opts["other"] = "ORCA 正常退出是否表示 Hessian 完整?"
            result = library.search_library(**opts)
            assert ("case_diagnostic_index_unavailable" in result["gaps"]) != has_report
    finally:
        db.close()


def test_exact_signal_is_bound_to_the_current_record_and_log(offline, tmp_path):
    diagnostics = importlib.import_module("integration.offline.library_diagnostics")
    code = "orca_incomplete_hessian"
    digest = "a" * 64
    report = {
        "bindings": {key: {"fingerprint": key, "sha256": digest}
                     for key in ("changed", "different", "same", "unavailable")},
        "alerts": {digest: {"failures": [{"code": code}]}},
        "parser": "example", "scope": "test",
    }
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    try:
        db.execute("CREATE TABLE current (id, fp, visibility, meta)")
        for key in report["bindings"]:
            db.execute(
                "INSERT INTO current VALUES (?, ?, ?, json_object('sha256', ?))",
                (key, "new" if key == "changed" else key,
                 "missing" if key == "unavailable" else "available",
                 "b" * 64 if key == "different" else digest),
            )
        rows = diagnostics.matches(db, tmp_path, code, "1", [], report=report)
        assert [r["id"] for r in rows] == ["same"]
        assert not diagnostics.matches(db, tmp_path, code, "r.id != ?", ["same"], report=report)
    finally:
        db.close()
