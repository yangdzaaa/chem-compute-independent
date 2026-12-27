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
