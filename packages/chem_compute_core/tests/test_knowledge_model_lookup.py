"""Knowledge asset checks independent of personal databases and downloaded weights."""

import importlib
import sqlite3
import sys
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
