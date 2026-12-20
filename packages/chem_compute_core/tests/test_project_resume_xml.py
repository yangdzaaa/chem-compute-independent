import hashlib
import os
import shlex
import subprocess
from pathlib import Path

import pytest
from _mcp_router_helpers import load_mcp_module


@pytest.mark.parametrize("changed", [False, True])
@pytest.mark.parametrize("filename", ["vasprun.xml", "OUTCAR"])
def test_partial_xml_reget_only_on_identical_source(tmp_path, changed, filename):
    transfer = load_mcp_module("mcp_transfer")
    dest = tmp_path / filename
    contents = b"<xml>final</xml>"
    digest = hashlib.sha256(contents).hexdigest()
    calls = []

    def transport(**kwargs):
        calls.append(kwargs["tool_id"])
        path = Path(kwargs["expected_outputs"][0])
        if len(calls) == 1:
            path.write_bytes(contents[:6])
            raise subprocess.TimeoutExpired(kwargs["command"], 15)
        if changed:
            assert not path.exists()
            path.write_bytes(contents)
        else:
            assert shlex.split(kwargs["stdin_text"]) == ["reget", "/fixture/"+filename, str(path)]
            with path.open("ab") as stream:
                stream.write(contents[6:])
        return {"status": "completed"}

    def download():
        return transfer._resume_output(target="fixture", remote_path="/fixture/"+filename,
                                    destination=dest, digest=digest, timeout=15,
                                    process_executor=transport, max_bytes=100)

    partial = download()
    assert partial["bytes_present"] == 6
    assert not dest.exists()
    if changed:
        contents = b"<xml>other</xml>"
        digest = hashlib.sha256(contents).hexdigest()
    final = download()
    assert final["other_source_partial"] is changed
    assert final["resume_offset"] == (0 if changed else 6)
    assert dest.read_bytes() == contents
    assert download()["bytes_received"] == 0
    assert calls == ["scp", "scp" if changed else "sftp"]
    assert load_mcp_module("mcp_results").mcp_business_result_status(partial) == "partial"


@pytest.fixture
def growing_output(tmp_path):
    if os.name != "posix":
        pytest.skip("guard fixture uses Bash")
    module = load_mcp_module("mcp_transfer")
    root = tmp_path / "local"
    remote = tmp_path / "remote"
    root.mkdir()
    remote.mkdir()
    previous = root / "OUTCAR"
    previous.write_bytes(b"step one\n")
    source = remote / "OUTCAR"
    source.write_bytes(previous.read_bytes() + b"step two\n")
    dest = root / "next" / "OUTCAR"
    sent = []
    changes = []

    def probe(**kw):
        # Execute only the generated read guard against this temporary fixture.
        result = subprocess.run(shlex.split(kw["remote_command"]), capture_output=True, text=True)
        return {"status": "completed" if result.returncode == 0 else "failed",
                "stdout": result.stdout, "stderr": result.stderr}

    def fetch(**kw):
        staged = Path(kw["expected_outputs"][0])
        offset = staged.stat().st_size if staged.exists() else 0
        if offset:
            assert shlex.split(kw["stdin_text"]) == ["reget", str(source), str(staged)]
        sent.append(offset)
        chunk = source.read_bytes()[offset:]
        if changes:
            chunk = changes.pop(0)(source, chunk)
        with staged.open("ab") as out:
            out.write(chunk)
        if len(chunk) == 1:
            raise TimeoutError
        return {"status": "completed"}

    def run(**overrides):
        args = dict(target="fixture", remote_path=str(source), remote_root=str(remote),
                    allowed_local_root=str(root), local_path="next/OUTCAR", create_parents=True)
        if not overrides.get("incremental"):
            args["previous_local_path"] = "OUTCAR"
        return module.remote_transfer_get({**args, **overrides}, process_executor=fetch, remote_executor=probe)

    return run, previous, source, dest, sent, changes


def test_incremental_download_does_not_wait_behind_quiet_transfer(growing_output):
    from concurrent.futures import ThreadPoolExecutor

    from chem_compute_ops._file_lock import project_file_lock

    run, _, _, dest, sent, _ = growing_output
    dest.parent.mkdir()
    transfer = load_mcp_module("mcp_transfer")
    with (
        ThreadPoolExecutor(max_workers=1) as pool,
        project_file_lock(transfer._download_lock(dest)),
    ):
        busy = pool.submit(run).result(timeout=3)
        assert busy["status"] == "in_progress" and not sent
    assert run()["status"] == "completed"


def test_incremental_deadline_leaves_verified_bytes_for_recheck(growing_output, monkeypatch):
    from types import SimpleNamespace

    run, _, _, dest, sent, changes = growing_output
    clock = [0]
    module = load_mcp_module("mcp_transfer")
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=lambda _: None))

    def delayed(_, data):
        clock[0] += 10
        return data

    changes.append(delayed)
    result = run(timeout_seconds=5)
    assert result["status"] == "timeout" and not dest.exists()
    assert run(timeout_seconds=5)["status"] == "completed"
    assert len(sent) == 1


def test_verified_suffix_and_retry_after_interruption(growing_output):
    run, previous, source, dest, sent, changes = growing_output
    changes.append(lambda _, data: data[:1])
    partial = run()
    assert partial["status"] == "timeout" and not dest.exists()
    if os.name == "posix":
        assert not list(dest.parent.glob(".chem-download-*.lock"))
    done = run()
    assert done["status"] == "completed", done
    assert done["bytes_received"] == len(b"tep two\n")
    assert sent == [9, 10]
    if os.name == "posix":
        assert not list(dest.parent.glob(".chem-download-*.lock"))
    assert dest.read_bytes() == source.read_bytes()
    assert previous.read_bytes() == b"step one\n"
    assert done["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert run()["bytes_received"] == 0
    assert sent == [9, 10]


@pytest.mark.skipif(os.name != "posix", reason="POSIX transient lock lifecycle")
def test_transient_transfer_lock_does_not_enter_on_a_replaced_inode(tmp_path, monkeypatch):
    from chem_compute_core import file_lock

    path = tmp_path / "transfer"
    marker = tmp_path / "transfer.lock"
    original = file_lock._lock_file

    def replace_while_open(handle, blocking):
        marker.unlink()
        marker.write_text("different holder")
        original(handle, blocking)

    with monkeypatch.context() as patch:
        patch.setattr(file_lock, "_lock_file", replace_while_open)
        with pytest.raises(BlockingIOError), file_lock.project_file_lock(path, blocking=False, transient=True):
            pytest.fail("stale lock descriptor")
    with file_lock.project_file_lock(path, blocking=False, transient=True):
        assert marker.read_text() == "different holder"
    assert marker.read_text() == "different holder"


@pytest.mark.parametrize("new", [b"short", b"a different run with a new identity"])
def test_no_reuse_after_prefix_changes(growing_output, new):
    run, previous, source, dest, sent, _ = growing_output
    source.write_bytes(new)
    result = run()
    assert result["status"] == "blocked"
    assert not dest.exists() and not sent and previous.read_bytes() == b"step one\n"


@pytest.mark.parametrize("append", [False, True])
def test_changes_while_fetching_must_not_certify_stale_bytes(growing_output, append):
    run, previous, source, dest, _, changes = growing_output
    original = source.read_bytes()

    def update(path, chunk):
        path.write_bytes(original + b"step three\n" if append else original.replace(b"one", b"XXX"))
        return chunk

    changes.append(update)
    result = run()
    if append:
        assert result["status"] == "completed" and result["snapshot_current"] is False
        assert result["source_change"] == "appended_during_transfer"
        assert dest.read_bytes() == original
    else:
        assert result["status"] == "blocked" and not dest.exists()
    assert previous.read_bytes() == b"step one\n"


def test_same_size_replacement_is_distinct_from_transport_corruption(growing_output):
    run, previous, source, destination, _, changes = growing_output
    original = source.read_bytes()

    def replace_source(path, chunk):
        replacement = path.with_suffix(".replacement")
        replacement.write_bytes(original[:-len(chunk)] + b"x" * len(chunk))
        replacement.replace(path)
        return b"x" * len(chunk)

    changes.append(replace_source)
    changed = run()
    assert changed["failure_class"] == "source_changed" and not destination.exists()
    changes.append(lambda _source, chunk: b"y" * len(chunk))
    corrupt = run()
    assert corrupt["failure_class"] == "checksum_mismatch" and not destination.exists()
    assert run()["status"] == "completed"
    assert destination.read_bytes() == source.read_bytes()
    assert previous.read_bytes() == b"step one\n"


def test_project_snapshot_growth_keeps_final_path_free_for_retry(growing_output):
    run, _, source, destination, _, changes = growing_output
    original = source.read_bytes()

    def append(path, chunk):
        path.write_bytes(original + b"later output\n")
        return chunk

    changes.append(append)
    interrupted = run(_require_current_snapshot=True)
    assert interrupted["status"] == "interrupted"
    assert interrupted["source_change"] == "appended_during_transfer"
    assert interrupted["artifacts"] == []
    assert not destination.exists()
    final = run(_require_current_snapshot=True)
    assert final["status"] == "completed"
    assert destination.read_bytes() == source.read_bytes()


def test_incremental_download_checks_local_scope_before_transfer(growing_output):
    run, previous, source, dest, sent, _ = growing_output
    for path in (source, previous.with_name("alias") / "OUTCAR"):
        if path != source:
            path.parent.symlink_to(source.parent, target_is_directory=True)
        result = run(previous_local_path=str(path))
        assert result["status"] == "blocked"
    assert not sent and not dest.exists()


def test_incremental_schema_and_initial_full_download(growing_output):
    server = load_mcp_module("chem_mcp_server")
    schema = server.build_tools("remote-transfer")["remote_transfer_get"].input_schema
    assert {"incremental", "previous_local_path", "remote_root"} <= set(schema["properties"])
    run, previous, source, dest, sent, _ = growing_output
    result = run(incremental=True, previous_local_path="OUTCAR", expected_sha256="a" * 64)
    assert result["blockers"] == ["snapshot_digest_changed"] and not sent
    result = run(local_path="OUTCAR")
    assert result["status"] == "blocked" and not sent
    assert previous.read_bytes() == b"step one\n"
    assert not dest.exists() and source.is_file()
    result = run(incremental=True)
    assert result["status"] == "completed" and sent == [0]
    assert result["snapshot_current"] and dest.read_bytes() == source.read_bytes()


def test_append_crossing_download_eof_publishes_only_verified_snapshot(growing_output):
    run, _, source, dest, sent, changes = growing_output
    original = source.read_bytes()

    def update(path, chunk):
        path.write_bytes(original + b"more")
        return chunk + b"more"

    changes.append(update)
    result = run()
    assert result["status"] == "completed"
    assert sent == [9] and result["bytes_received"] == len(original) - 9 + 4
    assert not result["snapshot_current"] and dest.read_bytes() == original
