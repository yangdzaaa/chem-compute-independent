"""Project-file reconciliation must preserve edit order and evidence."""

import json

import pytest
from chem_compute_ops.project_file_store import ProjectFileError

from .test_project_file_store import _store


def _pending(files, monkeypatch, content="first", base=None):
    def fail(*args):
        raise OSError("temporary outage")

    with monkeypatch.context() as patch:
        patch.setattr(files, "_write_state", fail)
        result = files.save("note", {"content": content, "base_sha256": base})
    assert result["recording_status"] == "pending"
    return result


@pytest.mark.parametrize("with_original", [False, True])
def test_late_reconciliation_preserves_save_order(tmp_path, monkeypatch, with_original):
    files = _store(tmp_path / "project", tmp_path / "evidence")
    initial = files.save("note", {"content": "before"}) if with_original else {}
    first = _pending(files, monkeypatch, base=initial.get("hash"))
    second = files.save("note", {"content": "second", "base_sha256": first["hash"]})
    reopened = _store(files.root, files.evidence_root)
    replay, = reopened.reconcile()
    assert replay["recording_status"] == "recorded"
    assert [item["id"] for item in reopened.list_revisions("note")] == [
        item["revision_id"] for item in [initial, first, second] if item
    ]
    assert reopened.read_revision("note", first["revision_id"]) == b"first"
    assert reopened.get("note")["content"] == "second"
    assert reopened.reconcile() == []


def test_pending_saves_replay_in_order_after_an_untracked_original(tmp_path, monkeypatch):
    files = _store(tmp_path / "project", tmp_path / "evidence")
    (files.root / "note").write_bytes(b"raw")
    first = _pending(files, monkeypatch, base=files.get("note")["hash"])
    second = _pending(files, monkeypatch, content="second", base=first["hash"])
    assert len(files.reconcile()) == 2
    original, a, b = files.list_revisions("note")
    assert files.read_revision("note", original["id"]) == b"raw"
    assert (a["id"], b["id"]) == (first["revision_id"], second["revision_id"])


def test_reconciliation_requires_valid_blob_and_journal_identity(tmp_path, monkeypatch):
    files = _store(tmp_path / "project", tmp_path / "evidence")
    first = _pending(files, monkeypatch)
    directory = files.directory
    path = directory / "intents" / (first["revision_id"] + ".json")
    original = path.read_bytes()
    path.write_text(json.dumps({**json.loads(original), "id": "f" * 32}))
    with pytest.raises(ProjectFileError, match="revision_intent"):
        files.reconcile()
    assert files.list_revisions("note") == []
    path.write_bytes(original)
    blob = directory / "blobs" / first["hash"]
    blob.write_bytes(b"bad")
    with pytest.raises(ProjectFileError, match="revision_blob_integrity_error"):
        files.reconcile()
    assert files.list_revisions("note") == []
    blob.write_bytes(b"first")
    assert files.reconcile()[0]["recording_status"] == "recorded"
