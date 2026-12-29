"""Byte identity, publication and recovery of task input evidence."""
from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from chem_compute_core import file_output
from chem_compute_ops import project_task_events as events

pytestmark = pytest.mark.skipif(os.name != "posix", reason="descriptor-relative publication")


def snapshot(source, data, **metadata):
    return {"snapshot_path": str(source), "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data), **metadata}


def retain(root, item, name="INCAR"):
    return events._retain_input_snapshots(root, {"input_identity": {name: item}}, {})[name]


def test_one_source_read_and_hot_observations_recheck_binding(tmp_path, monkeypatch):
    source = tmp_path / "input"
    data = b"NSW = 10\n"
    source.write_bytes(data)
    item = snapshot(source, data)
    item["sha256"] = item["sha256"].upper()
    del item["bytes"]
    root = tmp_path / "task"
    reads = []
    read = file_output.PinnedOutputDirectory.read_bytes

    def observe(parent, name, **kw):
        result = read(parent, name, **kw)
        reads.append(parent.path / name)
        return result

    monkeypatch.setattr(file_output.PinnedOutputDirectory, "read_bytes", observe)
    entry = retain(root, item)
    target = root / "inputs" / item["sha256"].lower() / "INCAR"
    assert entry == snapshot(target, data)
    assert reads == [source, target]
    previous = {"input_identity": {"INCAR": entry}}
    source.unlink()
    for _ in range(12):
        assert events._retain_input_snapshots(root, {}, previous) == previous["input_identity"]
    assert reads == [source, target]
    events._retained_digest.cache_clear()
    assert retain(root, item) == entry  # expired probe, cold retained copy
    assert reads == [source, target, target]
    stamp = target.stat()
    target.write_bytes(b"NSW = 11\n")
    os.utime(target, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    with pytest.raises(ValueError, match="retained_input_identity_mismatch"):
        events._retain_input_snapshots(root, {}, previous)
    assert reads[-1] == target and len(reads) == 4
    assert item["snapshot_path"] == str(source)


@pytest.mark.parametrize("overrides", [
    {"bytes": 1}, {"bytes": 4.0}, {"size": False}, {"size": 1}, {"bytes": -1},
    {"sha256": "0" * 64}, {"sha256": "bad"}, {"snapshot_path": "../INCAR"},
])
def test_bad_claim_never_publishes(tmp_path, overrides):
    source = tmp_path / "input"
    source.write_bytes(b"data")
    with pytest.raises(ValueError):
        retain(tmp_path / "record", snapshot(source, b"data", **overrides))
    assert not (tmp_path / "record").exists()


@pytest.mark.parametrize("name", ["..", "/INCAR", "../INCAR", r"..\INCAR", "00/../POSCAR"])
def test_input_name_cannot_escape(tmp_path, name):
    source = tmp_path / "input"
    source.write_bytes(b"data")
    with pytest.raises(ValueError):
        retain(tmp_path / "record", snapshot(source, b"data"), name)


@pytest.mark.parametrize("alias", ["source", "source_parent", "source_hardlink", "dest",
                                  "dest_hardlink", "inputs", "digest", "fifo", "directory"])
def test_no_aliases_or_special_files_even_with_matching_content(tmp_path, alias):
    origin = tmp_path / "origin"
    origin.mkdir()
    source = origin / "input"
    source.write_bytes(b"data")
    item = snapshot(source, b"data")
    root = tmp_path / "task"
    target = root / "inputs" / item["sha256"] / "INCAR"
    target.parent.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    if alias == "source":
        (origin / "link").symlink_to(source)
        item["snapshot_path"] = str(origin / "link")
    elif alias == "source_parent":
        (tmp_path / "link").symlink_to(origin)
        item["snapshot_path"] = str(tmp_path / "link" / "input")
    elif alias == "source_hardlink":
        (origin / "alias").hardlink_to(source)
    elif alias == "dest":
        target.symlink_to(source)
    elif alias == "dest_hardlink":
        target.write_bytes(b"data")
        (origin / "alias").hardlink_to(target)
    elif alias in {"inputs", "digest"}:
        target.parent.rmdir()
        if alias == "inputs":
            (root / "inputs").rmdir()
            (root / "inputs").symlink_to(outside)
        else:
            target.parent.symlink_to(outside)
    elif alias == "fifo":
        os.mkfifo(target)
    else:
        target.mkdir()
    with pytest.raises((OSError, ValueError)):
        retain(root, item)
    assert source.read_bytes() == b"data"
    assert not list(outside.iterdir())


def test_source_change_after_read_cannot_change_published_content(tmp_path, monkeypatch):
    source = tmp_path / "input"
    source.write_bytes(b"data")
    item = snapshot(source, b"data")
    read = file_output.PinnedOutputDirectory.read_bytes

    def switch(parent, name, **kw):
        result = read(parent, name, **kw)
        if name == source.name:
            source.write_bytes(b"swap")
        return result

    monkeypatch.setattr(file_output.PinnedOutputDirectory, "read_bytes", switch)
    result = retain(tmp_path / "task", item)
    assert Path(result["snapshot_path"]).read_bytes() == b"data"
    with pytest.raises(ValueError, match="input_snapshot_identity_mismatch"):
        retain(tmp_path / "task", item)


def test_incar_text_for_parser_must_match_snapshot_even_after_cache_hit(tmp_path):
    source = tmp_path / "input"
    data = b"NSW=10\r\n"
    source.write_bytes(data)
    item = snapshot(source, data, text="NSW=10\n")
    root = tmp_path / "task"
    retained = retain(root, item)
    assert retained["text"] == "NSW=10\n"
    for claimed in (item, retained):
        with pytest.raises(ValueError, match="input_snapshot_text_mismatch"):
            retain(root, {**claimed, "text": "NSW=0\n"})


def test_over_budget_and_special_source_cannot_become_a_snapshot(tmp_path):
    root = tmp_path / "task"
    source = tmp_path / "input"
    with source.open("wb") as stream:
        stream.truncate(128_000_001)
    with pytest.raises(ValueError, match="bounded regular"):
        retain(root, snapshot(source, b""))
    source.unlink()
    os.mkfifo(source)
    with pytest.raises(ValueError, match="bounded regular"):
        retain(root, snapshot(source, b""))
    assert not root.exists()


def test_interrupted_publish_then_parallel_retry_and_neb_name(tmp_path, monkeypatch):
    source = tmp_path / "input"
    source.write_bytes(b"data")
    item = snapshot(source, b"data", size=4)
    root = tmp_path / "record"
    target = root / "inputs" / item["sha256"] / "01" / "POSCAR"

    def interrupted(*args, **kwargs):
        assert not target.exists()
        raise OSError("injected link failure")

    with monkeypatch.context() as mp:
        mp.setattr(os, "link", interrupted)
        with pytest.raises(OSError, match="injected"):
            retain(root, item, "01/POSCAR")
    assert list(target.parent.iterdir()) == []
    with ThreadPoolExecutor(max_workers=4) as workers:
        results = list(workers.map(lambda _: retain(root, item, "01/POSCAR"), range(8)))
    assert all(result == snapshot(target, b"data", size=4) for result in results)
    assert list(target.parent.iterdir()) == [target]
    assert target.read_bytes() == b"data" and target.stat().st_nlink == 1


def test_competing_wrong_winner_is_not_overwritten(tmp_path, monkeypatch):
    source = tmp_path / "input"
    source.write_bytes(b"data")
    item = snapshot(source, b"data")
    root = tmp_path / "record"
    target = root / "inputs" / item["sha256"] / "INCAR"
    publish = events.publish_new_bytes

    def race(*args, **kw):
        target.write_bytes(b"swap")
        return publish(*args, **kw)

    monkeypatch.setattr(events, "publish_new_bytes", race)
    with pytest.raises(ValueError, match="retained_input_identity_mismatch"):
        retain(root, item)
    assert target.read_bytes() == b"swap"
    assert list(target.parent.iterdir()) == [target]


def test_swap_of_pinned_parent_aborts_before_visibility(tmp_path, monkeypatch):
    source = tmp_path / "input"
    source.write_bytes(b"data")
    item = snapshot(source, b"data")
    root = tmp_path / "task"
    folder = root / "inputs" / item["sha256"]
    moved, outside = tmp_path / "moved", tmp_path / "outside"
    outside.mkdir()
    sync = file_output._write_and_sync

    def switch(handle, data):
        status = sync(handle, data)
        folder.rename(moved)
        folder.symlink_to(outside)
        return status

    monkeypatch.setattr(file_output, "_write_and_sync", switch)
    with pytest.raises(ValueError, match="directory identity changed"):
        retain(root, item)
    assert not list(outside.iterdir()) and not list(moved.iterdir())


def test_hot_cache_does_not_hide_a_new_link_or_changed_claim(tmp_path):
    source = tmp_path / "input"
    source.write_bytes(b"data")
    item = snapshot(source, b"data")
    root = tmp_path / "task"
    entry = retain(root, item)
    with pytest.raises(ValueError, match="size_mismatch"):
        retain(root, {**entry, "bytes": 1})
    target = Path(entry["snapshot_path"])
    target.unlink()
    target.symlink_to(source)
    with pytest.raises(ValueError):
        retain(root, entry)


def test_unavailable_potential_keeps_remote_identity_and_legacy_poll_preserves_size(tmp_path):
    root = tmp_path / "task"
    item = snapshot(tmp_path / "expired" / "POTCAR", b"potential")
    assert retain(root, item, "POTCAR") == {k: v for k, v in item.items() if k != "snapshot_path"}
    source = tmp_path / "input"
    source.write_bytes(b"data")
    item = retain(root, snapshot(source, b"data", size=4))
    del item["bytes"]
    previous = {"input_identity": {"INCAR": item}}
    assert events._retain_input_snapshots(root, {}, previous) == previous["input_identity"]
