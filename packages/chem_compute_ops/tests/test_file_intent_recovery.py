"""Project-file reconciliation must preserve edit order and evidence."""

import errno
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from chem_compute_ops.project_file_store import ProjectFileError

from .test_project_file_store import _store


def test_reopened_revision_keeps_valid_bytes_when_notification_and_decoding_fail(tmp_path):
    def offline(change):
        assert change["action"] == "save"
        raise OSError("offline")

    files = _store(tmp_path / "project", tmp_path / "evidence", on_change=offline, max_file_bytes=128)
    with files.lock():
        assert files.list() == []
    payload = {"value": -12.3456, "unit": "eV"}
    result = files.save("result.json", {"content": payload, "format": "json"})
    assert result["saved"] and "file_saved_change_notification_pending" in result["blockers"]
    assert files.get("result.json", format="json")["content"] == payload
    for model, code in [
        ({"format": "json", "content": {"value": float("nan")}}, "contents_json_invalid"),
        ({"format": "base64", "content": "bad@@"}, "contents_base64_invalid"),
        ({"format": "unsupported"}, "contents_model_invalid"),
        ({"type": "notebook"}, "contents_type_not_supported"),
        ({"content": "a" * 129}, "file_size_limit_exceeded"),
    ]:
        with pytest.raises(ProjectFileError, match=code):
            files.save("result.json", {**model, "base_sha256": result["hash"]})
    reopened = _store(files.root, files.evidence_root)
    assert reopened.reconcile() == []
    assert json.loads(reopened.read_revision("result.json", result["revision_id"])) == payload
    assert len(reopened.list_revisions("result.json")) == 1
    with pytest.raises(ProjectFileError, match="revision_not_found"):
        reopened.read_revision("result.json", "missing")
    with pytest.raises(ProjectFileError, match="checkpoint_not_found"):
        reopened.restore_checkpoint("result.json", "missing", base_sha256=result["hash"])
    with pytest.raises(ProjectFileError, match="checkpoint_not_found"):
        reopened.delete_checkpoint("result.json", "missing")
    (files.root / "raw.bin").write_bytes(b"\xff")
    assert reopened.get("raw.bin")["content"] == reopened.get("raw.bin", format="base64")["content"] == "/w=="
    with pytest.raises(ProjectFileError, match="file_not_utf8"):
        reopened.get("raw.bin", format="text")
    with pytest.raises(ProjectFileError, match="contents_format_not_supported"):
        reopened.get("raw.bin", format="raw")
    (files.root / "raw.bin").write_bytes(b"partial")
    with pytest.raises(ProjectFileError, match="file_not_json"):
        reopened.get("raw.bin", format="json")


def test_conflicting_directory_edits_and_missing_streams_leave_bytes_unchanged(tmp_path):
    files = _store(tmp_path / "project", tmp_path / "evidence")
    assert files.save("bundle", {"type": "directory"})["type"] == "directory"
    with pytest.raises(ProjectFileError, match="destination_exists"):
        files.save("bundle", {"type": "directory"})
    with pytest.raises(ProjectFileError, match="new_untitled_options_invalid"):
        files.new_untitled(ext="/tmp")
    child = files.new_untitled("bundle", ext="json")
    assert child["path"].endswith(".json")
    assert files.rename("bundle", "bundle")["type"] == "directory"
    for operation, code in [
        (lambda: files.list(child["path"]), "contents_type_mismatch"),
        (lambda: files.rename("bundle", "bundle/next"), "directory_rename_into_itself"),
        (lambda: files.copy("bundle"), "directory_copy_not_supported"),
        (lambda: files.delete("bundle"), "directory_not_empty"),
    ]:
        with pytest.raises(ProjectFileError, match=code):
            operation()
    with (pytest.raises(ProjectFileError, match="external_file_changed_during_read"),
          files.open_binary(child["path"])):
        (files.root / child["path"]).unlink()
    with pytest.raises(ProjectFileError, match="file_not_found"), files.open_binary(child["path"]):
        pytest.fail("opened a missing file")
    assert files.delete("bundle")["deleted"]
    assert files.reconcile() == []


@pytest.mark.parametrize("action", ["rename", "replace_destination", "delete", "no_op"])
def test_editor_racing_prepared_intent_cannot_lose_bytes_or_claim_a_revision(tmp_path, monkeypatch, action):
    files = _store(tmp_path / "project", tmp_path / "evidence")
    base = files.save("report", {"content": "old"})["hash"]
    target = "next" if action == "replace_destination" else "report"
    journal = files._journal

    def edit_after_journal(operation):
        journal(operation)
        if operation["phase"] == "prepared":
            (files.root / target).write_bytes(b"new")

    monkeypatch.setattr(files, "_journal", edit_after_journal)
    with pytest.raises(ProjectFileError) as error:
        if action == "delete":
            files.delete("report", base_sha256=base)
        elif action == "no_op":
            files.save("report", {"content": "old", "base_sha256": base})
        else:
            files.rename("report", "next", base_sha256=base)
    assert error.value.status_code == 409
    assert (files.root / target).read_bytes() == b"new"
    if action == "delete":
        # A later unrelated deletion must not confirm this rejected operation.
        (files.root / target).unlink()
    reopened = _store(files.root, files.evidence_root)
    assert reopened.reconcile() == []
    assert len(reopened.list_revisions("report")) == 1
    assert not reopened.list_revisions("next")


def test_rename_timeout_after_move_reconciles_once(tmp_path, monkeypatch):
    files = _store(tmp_path / "project", tmp_path / "evidence")
    base = files.save("report", {"content": "energy"})["hash"]
    rename = os.rename

    def accepted(*args, **kwargs):
        rename(*args, **kwargs)
        raise TimeoutError(errno.ETIMEDOUT, "lost acknowledgement")

    with monkeypatch.context() as patch:
        patch.setattr(os, "rename", accepted)
        with pytest.raises(TimeoutError):
            files.rename("report", "next", base_sha256=base)
    reopened = _store(files.root, files.evidence_root)
    receipt, = reopened.reconcile()
    assert receipt["recording_status"] == "recorded"
    assert reopened.read_revision("next", receipt["revision_id"]) == b"energy"
    assert reopened.reconcile() == []
    assert not (files.root / "report").exists()


def test_terminated_writer_cannot_poison_future_revision_bytes(tmp_path):
    files = _store(tmp_path / "project", tmp_path / "evidence")
    program = """
import os, sys
from pathlib import Path
from packages.chem_compute_ops.tests.test_project_file_store import _store
files = _store(Path(sys.argv[1]), Path(sys.argv[2]))
original = os.fdopen
def partial(fd, mode, *args, **kwargs):
    if mode == "wb":
        os.write(fd, b"part")
        os._exit(79)
    return original(fd, mode, *args, **kwargs)
os.fdopen = partial
files.save("report", {"content": "partial write test"})
"""
    child = subprocess.run(
        [sys.executable, "-c", program, str(files.root), str(files.evidence_root)],
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(Path(__file__).resolve().parents[3]), *sys.path])},
        timeout=30, check=False,
    )
    assert child.returncode == 79
    assert not (files.root / "report").exists()
    content = b"partial write test"
    digest = hashlib.sha256(content).hexdigest()
    assert not (files.directory / "blobs" / digest).exists()
    recovered = _store(files.root, files.evidence_root)
    assert not recovered.reconcile()
    result = recovered.save("report", {"content": content.decode()})
    assert recovered.read_revision("report", result["revision_id"]) == content
    assert len(recovered.list_revisions("report")) == 1


def test_existing_damaged_blob_cannot_be_overwritten_by_retry(tmp_path):
    files = _store(tmp_path / "project", tmp_path / "evidence")
    digest = hashlib.sha256(b"intended").hexdigest()
    blob = files.directory / "blobs" / digest
    blob.write_bytes(b"wrong")
    with pytest.raises(ProjectFileError, match="revision_blob_integrity_error"):
        files.save("report", {"content": "intended"})
    assert blob.read_bytes() == b"wrong"
    assert not (files.root / "report").exists()


@pytest.mark.parametrize("failure", ["collision", "unsupported", "disk_full", "short_write"])
def test_publication_failure_preserves_existing_evidence_and_project(tmp_path, monkeypatch, failure):
    files = _store(tmp_path / "project", tmp_path / "evidence")
    directory = files.directory / "blobs"

    def collide(staged, destination):
        if failure == "disk_full":
            raise OSError(errno.ENOSPC, "disk full")
        destination.write_bytes(b"external")
        if failure == "unsupported":
            raise OSError(errno.ENOTSUP, "no hard links")
        raise FileExistsError

    original = os.fdopen

    def partial(fd, mode):
        stream = original(fd, mode)
        stream.write = lambda data: 0
        return stream

    if failure == "short_write":
        monkeypatch.setattr(os, "fdopen", partial)
    else:
        monkeypatch.setattr(os, "link", collide)
    if failure == "disk_full":
        with pytest.raises(OSError, match="disk full"):
            files.save("report", {"content": "intended"})
    else:
        with pytest.raises(ProjectFileError, match="revision_blob_integrity_error"):
            files.save("report", {"content": "intended"})
    assert not (files.root / "report").exists()
    assert [p.read_bytes() for p in directory.iterdir()] == (
        [b"external"] if failure in {"collision", "unsupported"} else []
    )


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


@pytest.mark.parametrize("order", [(1, 2, 3), (2, 1, 3), (3, 2, 1)])
def test_outage_then_successful_save_never_manufactures_an_original(
    tmp_path, monkeypatch, order,
):
    files = _store(tmp_path / "project", tmp_path / "evidence")
    journal = files._journal
    numbers = iter(order)

    def ordered_ids(operation):
        if operation["phase"] == "prepared":
            operation["id"] = f"{next(numbers):032x}"
        journal(operation)

    rows = []
    digest = None
    with monkeypatch.context() as patch:
        patch.setattr(files, "_journal", ordered_ids)
        for value in ("one", "two", "three"):
            row = _pending(files, monkeypatch, value, digest)
            rows.append(row)
            digest = row["hash"]
    rows.append(files.save("note", {"content": "four", "base_sha256": digest}))
    reopened = _store(files.root, files.evidence_root)
    assert len(reopened.reconcile()) == 3
    revisions = reopened.list_revisions("note")
    assert [item["id"] for item in revisions] == [row["revision_id"] for row in rows]
    assert [reopened.read_revision("note", item["id"]) for item in revisions] == [
        b"one", b"two", b"three", b"four",
    ]
    assert reopened.reconcile() == []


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
    blob.unlink()
    with pytest.raises(ProjectFileError, match="revision_blob_integrity_error"):
        files.reconcile()
    assert path.read_bytes() == original and files.list_revisions("note") == []
    blob.write_bytes(b"bad")
    with pytest.raises(ProjectFileError, match="revision_blob_integrity_error"):
        files.reconcile()
    assert files.list_revisions("note") == []
    blob.write_bytes(b"first")
    assert files.reconcile()[0]["recording_status"] == "recorded"
