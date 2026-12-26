"""Restart at persisted move and reference boundaries, with real project files."""

from pathlib import Path

import pytest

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
    _interrupt(migration, monkeypatch, request)
    assert (destination / "report.md").read_text() == f"See {destination}/data\n"
    assert (destination / "link").readlink() == Path("data")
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
