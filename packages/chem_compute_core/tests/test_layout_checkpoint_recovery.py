"""Restart at persisted move and reference boundaries, with real project files."""

from pathlib import Path

import pytest
from test_database_task_records import database_project as database_project

pytest_plugins = ["test_project_execution_flow"]


def _move(project, *, archive=False):
    from project_layout import ensure_project

    _, args, _ = project
    root = Path(args["project_root"])
    ensure_project(root)
    source = root / "legacy"
    source.mkdir()
    destination = root / ("回收站/retired/legacy.tar.gz" if archive else "04_分析/recovered")
    return source, destination, {
        "project_root": str(root),
        "execute": True,
        "layout_moves": [{
            "source": str(source), "destination": str(destination),
            "reason": "retain original analysis", "archive": archive,
        }],
    }


def _interrupt(migration, monkeypatch, request, stage="rebind_records"):
    def fail(*args, **kwargs):
        raise RuntimeError("lost connection")

    with monkeypatch.context() as patch:
        patch.setattr(migration, stage, fail)
        with pytest.raises(RuntimeError, match="lost connection"):
            migration.organize_project(request)


def test_retry_after_rewriting_relocated_references(project, monkeypatch):
    import project_layout_migration as migration

    source, destination, request = _move(project)
    (source / "data").write_bytes(b"raw")
    (source / "report.md").write_text(f"See {source}/data\n")
    (source / "link").symlink_to(source / "data")
    unrelated = source.parent / "unrelated"
    unrelated.symlink_to(source.parent / "unchanged")
    _interrupt(migration, monkeypatch, request)
    assert (destination / "report.md").read_text() == f"See {destination}/data\n"
    assert (destination / "link").readlink() == Path("data")
    assert unrelated.readlink() == source.parent / "unchanged"
    result = migration.organize_project(request)
    assert result["moves"][0]["state"] == "done"
    assert (destination / "link").read_bytes() == b"raw"
    assert migration.organize_project(request)["moves"] == result["moves"]


def test_retry_rejects_unrecorded_edits_after_reference_update(project, monkeypatch):
    import project_layout_migration as migration

    source, destination, request = _move(project)
    (source / "report.md").write_text(f"{source}/data")
    _interrupt(migration, monkeypatch, request)
    (destination / "report.md").write_text("new content")
    with pytest.raises(ValueError, match="migration_destination_verification_failed"):
        migration.organize_project(request)
    assert (destination / "report.md").read_text() == "new content"


def test_archive_keeps_unrelated_partial_and_original_on_collision(project):
    import project_layout_migration as migration

    source, destination, request = _move(project, archive=True)
    (source / "raw").write_bytes(b"history")
    destination.parent.mkdir(exist_ok=True)
    unrelated = destination.with_name(destination.name + ".partial")
    unrelated.write_bytes(b"other writer")
    assert migration.organize_project(request)["moves"][0]["state"] == "done"
    assert unrelated.read_bytes() == b"other writer"
    assert destination.is_file() and not source.exists()


def test_retry_does_not_rearchive_recreated_source(project, monkeypatch):
    import project_layout_migration as migration

    source, destination, request = _move(project, archive=True)
    (source / "raw").write_bytes(b"history")
    _interrupt(migration, monkeypatch, request)
    assert destination.is_file() and not source.exists()
    source.mkdir()
    (source / "raw").write_bytes(b"history")
    migration.organize_project(request)
    assert (source / "raw").read_bytes() == b"history"


def test_resume_rechecks_destination_parent_before_creating_archive(project, monkeypatch):
    import project_layout_migration as migration

    source, destination, request = _move(project, archive=True)
    (source / "raw").write_bytes(b"history")
    _interrupt(migration, monkeypatch, request, "_archive")
    other = source.parent.parent / "unrelated"
    other.mkdir()
    destination.parent.rmdir()
    destination.parent.symlink_to(other, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        migration.organize_project(request)
    assert (source / "raw").read_bytes() == b"history"
    assert not list(other.iterdir())


def test_finished_replay_leaves_new_references_to_reused_source_alone(database_project):
    import project_layout_migration as migration

    source, destination, request = _move(database_project)
    (source / "data").write_bytes(b"retained")
    report = destination.parent / "notes.md"
    report.write_text(f"Original {source}/data")
    link = destination.parent / "input"
    link.symlink_to(source / "data")
    result = migration.organize_project(request)
    assert report.read_text() == f"Original {destination}/data"
    assert link.read_bytes() == b"retained"
    source.mkdir()
    (source / "data").write_bytes(b"later")
    report.write_text(f"New input {source}/data")
    link.unlink()
    link.symlink_to(source / "data")
    replay = migration.organize_project(request)
    assert replay["migration_ref"] == result["migration_ref"]
    assert replay["status"] == "migration_pending"
    assert report.read_text() == f"New input {source}/data"
    assert link.read_bytes() == b"later"
    assert (destination / "data").read_bytes() == b"retained"


def test_lost_archive_checkpoint_cannot_retire_recreated_input(database_project, monkeypatch):
    import project_layout_migration as migration

    source, destination, request = _move(database_project, archive=True)
    (source / "raw").write_bytes(b"history")
    save = migration.save_layout_state

    def disconnect(backend, key, current, state):
        if state["moves"][0]["state"] == "moved":
            raise OSError("lost checkpoint")
        return save(backend, key, current, state)

    # Keep a distinct inode live across the interruption, even on filesystems
    # which immediately recycle the original directory's inode.
    other = source.parent / "other"
    other.mkdir()
    (other / "raw").write_bytes(b"history")
    with monkeypatch.context() as patch:
        patch.setattr(migration, "save_layout_state", disconnect)
        with pytest.raises(OSError, match="lost checkpoint"):
            migration.organize_project(request)
    assert not source.exists()
    initial_archive = destination.read_bytes()
    other.rename(source)
    with pytest.raises(ValueError, match="migration_source_changed"):
        migration.organize_project(request)
    assert (source / "raw").read_bytes() == b"history"
    assert destination.read_bytes() == initial_archive
    source.rename(other)
    resumed = migration.organize_project(request)
    assert resumed["moves"][0]["state"] == "done"
    assert (other / "raw").read_bytes() == b"history"


@pytest.mark.parametrize("fault", ["unsupported", "collision", "disk_full"])
def test_archive_publish_failure_never_retires_unverified_source(tmp_path, monkeypatch, fault):
    import errno
    import tarfile

    import project_layout_migration as migration

    source = tmp_path / "source"
    source.write_bytes(b"original bytes")
    destination = tmp_path / "archive.tar.gz"

    def blocked_link(_, target):
        if fault == "collision":
            target.write_bytes(b"concurrent archive")
            raise FileExistsError
        raise OSError(errno.ENOTSUP if fault == "unsupported" else errno.ENOSPC, "publish")

    def publish():
        migration._archive(
            source, destination, migration.tree_identity(source),
            source_identity=migration._archive_source_identity(source),
        )

    with monkeypatch.context() as patch:
        patch.setattr(migration.os, "link", blocked_link)
        if fault == "unsupported":
            publish()
            with tarfile.open(destination) as archive:
                assert archive.extractfile(source.name).read() == b"original bytes"
            assert not source.exists()
        elif fault == "collision":
            with pytest.raises(ValueError, match="migration_destination_conflict"):
                publish()
            assert destination.read_bytes() == b"concurrent archive"
        else:
            with pytest.raises(OSError, match="publish"):
                publish()
            assert not destination.exists()
    if fault != "unsupported":
        assert source.read_bytes() == b"original bytes"
    assert not list(tmp_path.glob(".chem-archive-*"))


def test_archive_resume_rejects_missing_redirected_and_duplicate_entries(tmp_path):
    import tarfile

    import project_layout_migration as migration

    source = tmp_path / "source"
    source.write_bytes(b"still present")
    destination = tmp_path / "archive.tar.gz"
    expected = migration.tree_identity(source)
    with pytest.raises(ValueError, match="migration_archive_missing"):
        migration._archive(source, destination, expected, moved=True)
    destination.symlink_to(source)
    with pytest.raises(ValueError, match="migration_destination_conflict"):
        migration._archive(source, destination, expected)
    assert destination.is_symlink()
    destination.unlink()
    with tarfile.open(destination, "x:gz") as archive:
        archive.add(source, arcname=source.name)
        archive.add(source, arcname=source.name)
    with pytest.raises(ValueError, match="migration_archive_member_invalid"):
        migration._archive(source, destination, expected)
    assert source.read_bytes() == b"still present"
