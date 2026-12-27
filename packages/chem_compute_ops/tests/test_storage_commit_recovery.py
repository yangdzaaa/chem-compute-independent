"""Recovery at the file publication and workbench event boundaries."""
from __future__ import annotations

import errno
import json
import os
import stat
import subprocess
import sys
from datetime import UTC, datetime

import pytest
from chem_compute_core.durable_state import DurableStateWriteRequest
from chem_compute_ops.project_file_store import ProjectFileError
from chem_compute_ops.workbench_projection import record_project_operation_result

from .test_project_file_store import _store


@pytest.mark.skipif(os.name == "nt", reason="POSIX directory fsync")
def test_revision_and_intent_directories_synced_before_publication(tmp_path, monkeypatch):
    files = _store(tmp_path / "project", tmp_path / "evidence")
    fsync = os.fsync
    calls = []
    paths = {p.stat().st_ino: p.name for p in (
        files.root, files.directory / "blobs", files.directory / "intents",
    )}

    def observe(fd):
        info = os.fstat(fd)
        if stat.S_ISDIR(info.st_mode) and info.st_ino in paths:
            calls.append((paths[info.st_ino], (files.root / "note").exists()))
        return fsync(fd)

    monkeypatch.setattr(os, "fsync", observe)
    files.save("note", {"content": "payload"})
    assert calls[:3] == [("blobs", False), ("intents", False), ("project", True)]
    assert calls[-1] == ("intents", True)


def test_writer_exits_between_publish_and_metadata_then_editor_changes_bytes(tmp_path):
    files = _store(tmp_path / "project", tmp_path / "evidence")
    program = """
import os, sys
from chem_compute_ops.project_file_store import ProjectFileStore
from chem_compute_ops.sqlite_durable_state_store import SqliteDurableStateStore
backend = SqliteDurableStateStore(database_path=sys.argv[3])
store = ProjectFileStore(sys.argv[1], sys.argv[2], durable_store=backend)
store._write_state = lambda *args: os._exit(73)
store.save("note", {"content": "saved before exit"})
"""
    child = subprocess.run([
        sys.executable, "-c", program, str(files.root), str(files.evidence_root),
        str(files.durable_store.database_path),
    ], check=False, timeout=20)
    assert child.returncode == 73
    assert (files.root / "note").read_bytes() == b"saved before exit"
    assert not files.list_revisions("note")
    (files.root / "note").write_bytes(b"external editor")
    reopened = _store(files.root, files.evidence_root)
    row, = reopened.reconcile()
    assert row["external_change_detected"] and row["recording_status"] == "recorded"
    assert reopened.read_revision("note", row["revision_id"]) == b"saved before exit"
    assert (files.root / "note").read_bytes() == b"external editor"
    assert not reopened.reconcile()


@pytest.mark.parametrize("published", [False, True])
def test_interrupted_delete_cannot_claim_an_unrelated_later_removal(tmp_path, monkeypatch, published):
    files = _store(tmp_path / "project", tmp_path / "evidence")
    row = files.save("note", {"content": "original"})
    (files.root / "new").mkdir()
    files.rename("note", "new/note", base_sha256=row["hash"])
    unlink = os.unlink

    def lose_ack(path, **options):
        if path == "note":
            if published:
                unlink(path, **options)
            raise TimeoutError("interrupted deletion")
        return unlink(path, **options)

    with monkeypatch.context() as patch:
        patch.setattr(os, "unlink", lose_ack)
        with pytest.raises(TimeoutError):
            files.delete("new/note", base_sha256=row["hash"])
    if not published:
        (files.root / "new/note").unlink()
    reopened = _store(files.root, files.evidence_root)
    assert len(reopened.reconcile()) == int(published)
    assert reopened.read_revision("new/note", row["revision_id"]) == b"original"
    assert reopened.list_revisions("new/note")[-1]["action"] == ("delete" if published else "rename")
    assert reopened.reconcile() == []


@pytest.mark.skipif(os.name == "nt", reason="POSIX directory fsync")
@pytest.mark.parametrize("error", [errno.ENOTSUP, errno.EIO])
def test_unsupported_directory_sync_is_distinct_from_a_real_io_failure(tmp_path, monkeypatch, error):
    files = _store(tmp_path / "project", tmp_path / "evidence")
    sync = os.fsync

    def fail(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(error, "directory sync failed")
        return sync(fd)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fail)
        if error == errno.EIO:
            with pytest.raises(OSError, match="directory sync failed"):
                files.save("note", {"content": "initial"})
            assert not (files.root / "note").exists()
            assert not files.list_revisions("note")
        else:
            assert files.save("note", {"content": "initial"})["recording_status"] == "recorded"
    assert not files.reconcile()


def test_failed_replace_does_not_attribute_matching_external_bytes(tmp_path, monkeypatch):
    files = _store(tmp_path / "project", tmp_path / "evidence")
    base = files.save("note", {"content": "old"})
    replace = os.replace

    def disrupted(src, dst, **options):
        if dst == "note":
            (files.root / "note").write_text("new")
            raise OSError(errno.EIO, "publication interrupted")
        return replace(src, dst, **options)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", disrupted)
        with pytest.raises(OSError, match="publication interrupted"):
            files.save("note", {"base_sha256": base["hash"], "content": "new"})
    assert not files.reconcile()
    assert (files.root / "note").read_text() == "new"
    assert [row["id"] for row in files.list_revisions("note")] == [base["revision_id"]]


@pytest.mark.parametrize("mode", ["create", "replace", "no_links"])
def test_post_publish_timeout_preserves_one_revision(tmp_path, monkeypatch, mode):
    files = _store(tmp_path / "project", tmp_path / "evidence")
    base = files.save("note", {"content": "before"}) if mode == "replace" else {}
    link, replace = os.link, os.replace

    def publish(*args, **kwargs):
        if args[1] != "note":
            return (link if mode == "create" else replace)(*args, **kwargs)
        (link if mode == "create" else replace)(*args, **kwargs)
        raise TimeoutError(errno.ETIMEDOUT, "lost file receipt")

    def unsupported(*args, **kwargs):
        if args[1] == "note":
            raise OSError(errno.ENOTSUP, "unsupported")
        return link(*args, **kwargs)

    with monkeypatch.context() as patch:
        if mode == "no_links":
            patch.setattr(os, "link", unsupported)
        patch.setattr(os, "link" if mode == "create" else "replace", publish)
        with pytest.raises(TimeoutError):
            files.save("note", {"base_sha256": base.get("hash"), "content": "after"})
    assert (files.root / "note").read_bytes() == b"after"
    reopened = _store(files.root, files.evidence_root)
    receipt, = reopened.reconcile()
    assert receipt["recording_status"] == "recorded"
    assert reopened.read_revision("note", receipt["revision_id"]) == b"after"
    if base:
        assert reopened.read_revision("note", base["revision_id"]) == b"before"
    assert len(reopened.list_revisions("note")) == 1 + bool(base)
    assert reopened.reconcile() == []


def test_foreign_revision_schema_is_not_silently_downgraded(tmp_path):
    files = _store(tmp_path / "project", tmp_path / "evidence")
    files.save("note", {"content": "initial"})
    key = files._key("note")
    prior = files.durable_store.read(key)
    files.durable_store.compare_and_set(DurableStateWriteRequest(
        key=key, schema_ref="chem_compute.ops.project_file_revisions.v2",
        payload={**prior.payload, "future_field": 2},
        expected_revision=prior.revision, recorded_at=datetime.now(UTC),
    ))
    newer = files.durable_store.read(key)
    assert newer.revision == prior.revision + 1
    reopened = _store(files.root, files.evidence_root)
    with pytest.raises(ProjectFileError, match="revision_schema") as error:
        reopened.create_checkpoint("note")
    assert error.value.status_code == 409
    assert reopened.durable_store.read(key) == newer


@pytest.mark.parametrize("drift", ["revision_id", "sha256", "id"])
def test_misbound_checkpoint_cannot_replace_current_file(tmp_path, drift):
    files = _store(tmp_path / "project", tmp_path / "evidence")
    first = files.save("note", {"content": "original"})
    checkpoint = files.create_checkpoint("note")
    second = files.save("note", {"content": "other", "base_sha256": first["hash"]})
    latest = files.save("note", {"content": "current", "base_sha256": second["hash"]})
    key = files._key("note")
    record = files.durable_store.read(key)
    different = {"revision_id": second["revision_id"], "sha256": second["hash"], "id": "a" * 32}
    changed = {**checkpoint, drift: different[drift]}
    imported = files.durable_store.compare_and_set(DurableStateWriteRequest(
        key=key, schema_ref=record.schema_ref,
        payload={**record.payload, "checkpoints": {checkpoint["id"]: changed}},
        expected_revision=record.revision, recorded_at=datetime.now(UTC),
    ))
    reopened = _store(files.root, files.evidence_root)
    with pytest.raises(ProjectFileError, match="checkpoint_identity") as error:
        reopened.restore_checkpoint("note", checkpoint["id"], base_sha256=latest["hash"])
    assert error.value.status_code == 409
    assert (reopened.root / "note").read_text() == "current"
    assert reopened.durable_store.read(key) == imported.record
    assert reopened.read_revision("note", first["revision_id"]) == b"original"


@pytest.mark.parametrize("hint", [{}, {"current_event_recorded_at_ns": 101, "current_status": "failed"}])
def test_delayed_status_cannot_replace_newer_workspace_warnings(tmp_path, hint):
    args = dict(project_root=tmp_path, task_id="run", engine="vasp", action="status")
    path = record_project_operation_result(**args, result={
        "task_event_recorded_at_ns": 101, "status": "failed", "job_id": "23",
        "scheduler_terminal_confirmed": True, "blockers": ["new_failure"],
    })
    latest = json.loads(path.read_text())
    assert latest["blockers"] and latest["tasks"][0]["current_event_recorded_at_ns"] == 101
    record_project_operation_result(**args, result={
        "task_event_recorded_at_ns": 100, "status": "running", "job_id": "22", **hint,
    })
    assert json.loads(path.read_text()) == latest
    record_project_operation_result(**args, result={
        "task_event_recorded_at_ns": 102, "status": "running", "job_id": "24",
    })
    updated = json.loads(path.read_text())
    assert updated["tasks"][0]["current_event_recorded_at_ns"] == 102
    assert updated["tasks"][0]["status"] == "running"
