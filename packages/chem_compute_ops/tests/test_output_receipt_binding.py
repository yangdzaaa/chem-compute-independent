"""Exercise collection and parser boundaries with the same real output files."""

from __future__ import annotations

import hashlib
import mmap
import os
from pathlib import Path

import pytest

from chem_compute_ops import output_identity as outputs
from chem_compute_ops import project_task_store as tasks
from chem_compute_ops import retained_collection as retained


def _artifact(root, name, data=b"ab"):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    return {
        "name": name, "local_path": str(path), "local_sha256": digest,
        "remote_sha256": digest, "size": len(data),
    }


def _collection(directory, *entries):
    return {
        "collection_status": "completed", "local_dir": str(directory),
        "remote_workdir": "/fixture/run", "expected": [item["name"] for item in entries],
        "missing": [], "artifacts": list(entries), "hash_verification": "sha256",
    }


def _identity(receipt, root):
    return outputs.collected_file_identity(receipt, project_root=root)


@pytest.mark.parametrize(("changes", "error"), [
    ({"bytes": 19}, "size"), ({"byte_size": 19}, "size"), ({"size_bytes": 19}, "size"),
    ({"size": None, "bytes": 1}, "size"), ({"remote_size": False}, "size"),
    ({"bytes": 2.0}, "size"), ({"sha256": "a"*64}, "hash"),
    ({"remote_sha256": "g"*64}, "hash"), ({"remote_path": "/other/run/OUTCAR"}, "path"),
    ({"path": "b/OUTCAR"}, "path"), ({"relative_path": "b/OUTCAR"}, "path"),
    ({"path": "a/../a/OUTCAR"}, "path"), ({"path": ""}, "path"),
])
def test_aliases_cannot_disagree_in_collection_or_parser(tmp_path, changes, error):
    entry = _artifact(tmp_path / "a", "OUTCAR")
    _artifact(tmp_path / "b", "OUTCAR")
    receipt = _collection(tmp_path / "a", {**entry, **changes})
    with pytest.raises(ValueError, match=f"output_manifest_{error}_mismatch"):
        _identity(receipt, tmp_path)
    with (pytest.raises(ValueError, match=f"output_manifest_{error}_mismatch"),
          outputs.verified_output_snapshot([Path(entry["local_path"])], collection=receipt)):
        pytest.fail("contradictory receipt reached parser")


def test_scope_is_exact_and_mixed_directory_fault_precedes_any_content_read(tmp_path, monkeypatch):
    first = _artifact(tmp_path / "a", "OUTCAR")
    second = _artifact(tmp_path / "b", "CONTCAR")
    paths = [Path(entry["local_path"]) for entry in (first, second)]
    # No single declared destination in a legacy multi-source import.
    assert set(_identity({"artifacts": [first, second]}, tmp_path)) == {"OUTCAR", "CONTCAR"}
    with outputs.verified_output_snapshot(paths) as snapshot:
        assert set(snapshot.identity) == {"OUTCAR", "CONTCAR"}
    receipt = _collection(tmp_path / "a", first, second)
    monkeypatch.setattr(outputs, "_open_source", lambda *_: pytest.fail("unbound read"))
    with pytest.raises(ValueError, match="output_manifest_path_mismatch"):
        _identity(receipt, tmp_path)
    with (pytest.raises(ValueError, match="output_manifest_path_mismatch"),
          outputs.verified_output_snapshot(paths[:1], collection=receipt)):
        pytest.fail("mixed receipt reached parser")


def test_relative_and_absolute_aliases_and_neb_nested_paths(tmp_path, monkeypatch):
    root = tmp_path / "series"
    first = _artifact(root, "01/OUTCAR")
    second = _artifact(root, "102/OUTCAR", b"cd")
    paths = [Path(first["local_path"]), Path(second["local_path"])]
    first.update(path="series/01/OUTCAR", bytes=2, sha256=first["local_sha256"].upper())
    second.update(local_path="102/OUTCAR", byte_size=2)
    receipt = _collection("series", first, second)
    elsewhere = tmp_path / "wrong"
    _artifact(elsewhere / "series", "102/OUTCAR", b"xx")
    monkeypatch.chdir(elsewhere)
    facts = _identity(receipt, tmp_path)
    with outputs.verified_output_snapshot(paths, collection=receipt, relative_root=root) as snapshot:
        assert snapshot.identity == facts
        assert (snapshot.directory / "01/OUTCAR").read_bytes() == b"ab"
        assert (snapshot.directory / "102/OUTCAR").read_bytes() == b"cd"
    assert not snapshot.directory.exists()


def test_duplicate_candidates_fail_in_both_orders_but_exact_repeats_are_safe(tmp_path):
    a = Path(_artifact(tmp_path / "a", "OUTCAR")["local_path"])
    b = Path(_artifact(tmp_path / "b", "OUTCAR")["local_path"])
    for paths in ([a, b], [b, a]):
        with (pytest.raises(ValueError, match="output_manifest_name_invalid"),
              outputs.verified_output_snapshot(paths)):
            pytest.fail("ambiguous parser source")
    with outputs.verified_output_snapshot([a, a]) as snapshot:
        assert list(snapshot.identity) == ["OUTCAR"]


@pytest.mark.parametrize("alias", ["directory", "file", "fifo", "outside", "nested"])
def test_directory_or_file_substitution_is_rejected(tmp_path, alias):
    root = tmp_path / "project"
    folder = root / "a"
    entry = _artifact(folder, "OUTCAR")
    source = folder / "OUTCAR"
    outside = Path(_artifact(tmp_path / "outside", "OUTCAR")["local_path"])
    if alias == "directory":
        folder.rename(root / "original")
        folder.symlink_to(outside.parent)
    elif alias == "file":
        source.unlink()
        source.symlink_to(outside)
    elif alias == "fifo":
        if not hasattr(os, "mkfifo"):
            pytest.skip("requires FIFO support")
        source.unlink()
        os.mkfifo(source)
    elif alias == "outside":
        entry["local_path"] = str(outside)
        folder = outside.parent
    else:
        entry["local_path"] = _artifact(folder / "nested", "OUTCAR")["local_path"]
    with pytest.raises(ValueError, match="output_"):
        _identity(_collection(folder, entry), root)
    assert outside.read_bytes() == b"ab"


@pytest.mark.parametrize("fault", ["expected", "missing", "hash_verification"])
def test_completed_collection_cannot_contradict_its_scope(tmp_path, fault):
    entry = _artifact(tmp_path, "OUTCAR")
    receipt = _collection(tmp_path, entry)
    receipt[fault] = "none" if fault == "hash_verification" else ["CONTCAR"]
    with pytest.raises(ValueError, match="output_"):
        _identity(receipt, tmp_path)


def test_change_of_earlier_file_during_later_hash_is_detected_and_retry_works(tmp_path, monkeypatch):
    a = _artifact(tmp_path, "OUTCAR")
    b = _artifact(tmp_path, "CONTCAR")
    receipt = _collection(tmp_path, a, b)
    path = Path(a["local_path"])
    before = path.stat()
    read = hashlib.file_digest
    calls = []

    def change_on_second_file(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            path.write_bytes(b"xx")
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        return read(*args, **kwargs)

    monkeypatch.setattr(hashlib, "file_digest", change_on_second_file)
    with pytest.raises(ValueError, match="output_changed_during_capture"):
        _identity(receipt, tmp_path)
    path.write_bytes(b"ab")
    assert len(_identity(receipt, tmp_path)) == 2


def test_parser_rejects_replacement_with_restored_mtime(tmp_path):
    path = Path(_artifact(tmp_path, "OUTCAR")["local_path"])
    before = path.stat()
    with (pytest.raises(ValueError, match="output_changed_during_parse"),
          outputs.verified_output_snapshot([path]) as snapshot):
        replacement = path.with_name("new")
        replacement.write_bytes(b"xx")
        os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
        replacement.replace(path)
        assert (snapshot.directory / "OUTCAR").read_bytes() == b"ab"
    assert not snapshot.directory.exists()


def test_parser_rechecks_bytes_even_with_an_open_writable_mapping(tmp_path):
    path = Path(_artifact(tmp_path, "OUTCAR", b"x"*4096)["local_path"])
    with path.open("r+b") as source, mmap.mmap(source.fileno(), 4096) as mapping:
        mapping[:2] = b"ab"
        with (pytest.raises(ValueError, match="output_changed_during_parse"),
              outputs.verified_output_snapshot([path]) as snapshot):
            mapping[:2] = b"cd"
            assert (snapshot.directory / "OUTCAR").read_bytes()[:2] == b"ab"
            assert path.read_bytes()[:2] == b"cd"


def test_case_aliases_never_overwrite_a_different_parser_input(tmp_path):
    contents = {"OUTCAR": b"ab", "outcar": b"cd"}
    identity = {name: {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
                for name, data in contents.items()}
    (tmp_path / "probe").touch()
    snapshot = outputs.verified_output_bytes_snapshot(
        contents, identity=identity, max_bytes=2, max_total_bytes=4, temporary_root=tmp_path,
    )
    if (tmp_path / "PROBE").exists():
        with pytest.raises(ValueError, match="output_manifest_name_invalid"), snapshot:
            pytest.fail("one name shadowed the other")
        assert list(tmp_path.iterdir()) == [tmp_path / "probe"]
    else:
        with snapshot as result:
            assert {n: (result.directory / n).read_bytes() for n in contents} == contents


def test_projection_does_not_publish_conflicting_claims():
    clean = {"sha256": "f" * 64, "bytes": 2}
    assert outputs.safe_file_identity({
        "OUTCAR": clean, "CONTCAR": {**clean, "size": 3},
        "other": {**clean, "local_sha256": "d" * 64},
    }) == {"OUTCAR": clean}


def test_collector_can_check_raw_claims_before_dropping_aliases_without_rereading(tmp_path, monkeypatch):
    item = _artifact(tmp_path, "OUTCAR")
    facts = dict(project_root=tmp_path, local_dir=tmp_path, remote_workdir="/fixture/run",
                 sha256=item["local_sha256"], size=item["size"])
    monkeypatch.setattr(outputs, "_open_source", lambda *_: pytest.fail("duplicate read"))
    outputs.verify_collection_file_claims(item, **facts)
    with pytest.raises(ValueError, match="size_mismatch"):
        outputs.verify_collection_file_claims({**item, "bytes": 19}, **facts)
    with pytest.raises(ValueError, match="path_mismatch"):
        outputs.verify_collection_file_claims({**item, "path": "b/OUTCAR"}, **facts)


def _task():
    context = dict(engine="vasp", backend="remote", target="fixture", remote_workdir="/fixture/run")
    record = dict(context=context, task_id="task", job_ids=["123"], event_id="e", recorded_at_ns=1)
    record["calculation_id"] = tasks._calculation_id(record)
    return record


def _bind(tmp_path, collection, *, action="collect", **values):
    record = _task()
    payload = dict(record=record, event_id="e", event_recorded_at_ns=1)
    return retained.retain_vasp_collection(
        record, record, action, dict(vasp_collection=collection, **values), tmp_path,
        authority={"payload": payload}, execution_mode="assist",
    )


def test_retained_binding_reads_once_then_reopens_and_revalidates(tmp_path, monkeypatch):
    item = _artifact(tmp_path / "run", "OUTCAR")
    entry = {**item, "local_path": "OUTCAR"}
    receipt = _collection("run", entry)
    read = hashlib.file_digest
    calls = []

    def track(*args, **kwargs):
        calls.append(1)
        return read(*args, **kwargs)

    monkeypatch.setattr(hashlib, "file_digest", track)
    binding = _bind(tmp_path, receipt)
    assert len(calls) == 1 and binding["artifacts"][0]["relative_path"] == "run/OUTCAR"
    record = _task()
    record["retained_vasp_collection"] = binding
    monkeypatch.setattr(retained, "_trusted_task", lambda _: record)
    args = dict(project_root=str(tmp_path), task_id="task", execution_mode="assist")
    assert retained.load_retained_vasp_collection(args)[0] == tmp_path / "run"
    assert len(calls) == 2
    binding["artifacts"][0]["size"] = 7
    with pytest.raises(ValueError, match="manifest_invalid"):
        retained.load_retained_vasp_collection(args)
    assert len(calls) == 2
    del binding["artifacts"][0]["size"]
    Path(item["local_path"]).write_bytes(b"xx")
    with pytest.raises(ValueError, match="hash_mismatch"):
        retained.load_retained_vasp_collection(args)


@pytest.mark.parametrize("changes", [{"sha256": "0"*64}, {"bytes": 1}, {"size": 1}])
def test_parsed_identity_cannot_supersede_retained_bytes(tmp_path, changes):
    entry = _artifact(tmp_path, "OUTCAR")
    claims = {"sha256": entry["local_sha256"], "bytes": 2, **changes}
    with pytest.raises(ValueError, match="output_manifest_"):
        _bind(tmp_path, _collection(tmp_path, entry), action="analyze", output_identity={"OUTCAR": claims})


def test_conflicting_active_identity_quarantined_but_verified_receipt_recoverable(tmp_path):
    record = _task()
    payload = dict(record=record, event_id="e", event_recorded_at_ns=1)
    entry = _artifact(tmp_path, "OUTCAR")
    claims = {"sha256": "0" * 64, "bytes": 2}
    result = dict(vasp_collection=_collection(tmp_path, entry), output_identity={"OUTCAR": claims})
    binding = retained.retain_vasp_collection(
        record, record, "collect", result, tmp_path, authority={"payload": payload},
        execution_mode="assist",
    )
    assert binding["artifacts"][0]["sha256"] == entry["local_sha256"]
    assert record["job_ids"] == ["123"]
    assert result["status"] == record["status"] == "blocked"
    assert result["output_identity"] == {} and result["analysis_id"] is None
    assert "output_manifest_hash_mismatch" in record["blockers"]


@pytest.mark.parametrize(("key", "value"), [
    ("target", "different"), ("task_id", "other"), ("calculation_id", "wrong"),
    ("project_root_sha256", "a" * 64),
])
def test_declared_binding_must_match_authority(tmp_path, key, value):
    receipt = _collection(tmp_path, _artifact(tmp_path, "OUTCAR"))
    receipt[key] = value
    with pytest.raises(ValueError, match="retained_vasp_collection_binding_mismatch"):
        _bind(tmp_path, receipt)


def test_partial_receipt_keeps_verified_bytes_without_authorizing_parse(tmp_path):
    item = _artifact(tmp_path, "OUTCAR")
    partial = _collection(tmp_path, item)
    partial.update(collection_status="partial", expected=["OUTCAR", "CONTCAR"], missing=["CONTCAR"])
    assert _identity(partial, tmp_path)["OUTCAR"]["sha256"] == item["remote_sha256"]
    with (pytest.raises(ValueError, match="output_collection_incomplete"),
          outputs.verified_output_snapshot([Path(item["local_path"])], collection=partial)):
        pytest.fail("incomplete transfer reached parser")
    retry = _collection(tmp_path, item, _artifact(tmp_path, "CONTCAR", b"cd"))
    paths = [Path(row["local_path"]) for row in retry["artifacts"]]
    with outputs.verified_output_snapshot(paths, collection=retry) as snapshot:
        assert snapshot.identity == _identity(retry, tmp_path)


def test_filename_alias_on_same_inode_does_not_count_as_two_files(tmp_path):
    item = _artifact(tmp_path, "OUTCAR")
    alias = tmp_path / "outcar"
    if not alias.exists():
        alias.hardlink_to(tmp_path / "OUTCAR")
    receipt = _collection(tmp_path, item, {**item, "name": alias.name, "local_path": str(alias)})
    with pytest.raises(ValueError, match="output_manifest_name_invalid"):
        _identity(receipt, tmp_path)


def test_replacement_after_stat_but_before_open_cannot_be_read(tmp_path, monkeypatch):
    source = _artifact(tmp_path, "OUTCAR")
    path = Path(source["local_path"])
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"ab")
    real_open = os.open

    def swap(name, *args, **kwargs):
        if Path(name).name == "OUTCAR":
            replacement.replace(path)
        return real_open(name, *args, **kwargs)

    monkeypatch.setattr(os, "open", swap)
    monkeypatch.setattr(hashlib, "file_digest", lambda *_: pytest.fail("replacement read"))
    with pytest.raises(ValueError, match="output_changed_during_capture"):
        _identity(_collection(tmp_path, source), tmp_path)


@pytest.mark.parametrize("kind", ["file", "memory"])
@pytest.mark.parametrize("fault", ["size", "rewrite"])
def test_parser_cannot_change_its_private_receipt_or_replace_the_staged_input(tmp_path, kind, fault):
    item = _artifact(tmp_path, "OUTCAR")
    path = Path(item["local_path"])
    context = (outputs.verified_output_snapshot([path]) if kind == "file"
               else outputs.verified_output_bytes_snapshot(
                   {"OUTCAR": b"ab"}, identity=_identity(_collection(tmp_path, item), tmp_path),
                   max_bytes=2, max_total_bytes=2,
               ))
    with pytest.raises(ValueError, match="output_changed_during_parse"), context as snapshot:
        if fault == "size":
            snapshot.identity["OUTCAR"]["bytes"] = 19
        else:
            (snapshot.directory / "OUTCAR").write_bytes(b"cd")
    assert not snapshot.directory.exists() and path.read_bytes() == b"ab"


def test_first_source_can_change_during_final_hash_of_later_file(tmp_path, monkeypatch):
    paths = [Path(_artifact(tmp_path, name)["local_path"]) for name in ("OUTCAR", "CONTCAR")]
    stream_hash = hashlib.file_digest
    calls = []

    def change(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            paths[0].write_bytes(b"cd")
        return stream_hash(*args, **kwargs)

    with (pytest.raises(ValueError, match="output_changed_during_parse"),
          outputs.verified_output_snapshot(paths) as snapshot):
        monkeypatch.setattr(hashlib, "file_digest", change)
        assert len(snapshot.identity) == 2
