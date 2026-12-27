"""Local publication and snapshot recovery. The transport never opens a network connection."""

import errno
import os
from hashlib import sha256
from pathlib import Path

import pytest
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from test_mcp_transfer_recovery import transfer_stdio_fixture as transfer_stdio_fixture


@pytest.mark.parametrize("method", ["scp", "sftp", "rsync", "rclone"])
@pytest.mark.parametrize("fault", ["disk_full", "late", "replaced", "tree"])
def test_incomplete_local_publication_is_recoverable(tmp_path, monkeypatch, method, fault):
    transfer = load_mcp_module("mcp_transfer")
    destination = tmp_path / "result"
    monkeypatch.setattr(transfer, "local_command_path", lambda name: name)
    received = False

    def fetch(**request):
        nonlocal received
        assert request["command"][0] == method
        staged = Path(request["expected_outputs"][0])
        if fault == "tree":
            (staged / "nested").mkdir(parents=True)
            (staged / "nested" / "first").write_bytes(b"one")
            (staged / "nested" / "second").write_bytes(b"two")
        else:
            staged.write_bytes(b"fixture")
        received = True
        return dict(status="completed", exit_code=0, artifacts=[{"path": str(staged)}])

    def run(budget):
        return transfer._get_unverified(
            {"_scp_compress": True}, "fixture", "/test/file", "/test/file", destination,
            tmp_path, method, budget, fetch, 3,
        )

    def budget():
        if received and fault == "late":
            raise TimeoutError
        return 3

    copies = 0

    def fail(reader, writer, remaining):
        nonlocal copies
        copies += 1
        if fault == "tree" and copies == 1:
            writer.write(reader.read())
            return
        writer.write(reader.read(2))
        if fault == "replaced":
            destination.unlink()
            destination.write_bytes(b"other")
        raise OSError(errno.ENOSPC, "fixture")

    with monkeypatch.context() as patch:
        if fault != "late":
            patch.setattr(transfer, "_copy_download_bytes", fail)
        result = run(budget)
    assert result["status"] != "completed" and result["artifacts"] == []
    assert (Path(result["staging_path"]) / destination.name).exists()
    if fault == "replaced":
        assert destination.read_bytes() == b"other"
        assert run(lambda: 3)["blockers"] == ["local_destination_exists"]
        assert destination.read_bytes() == b"other"
        return
    assert not destination.exists()
    if fault == "late":
        assert result["failure_class"] == "timeout"
    else:
        assert result["failure_class"] == "local_storage_exhausted"
    assert run(lambda: 3)["status"] == "completed"
    if fault == "tree":
        assert (destination / "nested" / "first").read_bytes() == b"one"
        assert (destination / "nested" / "second").read_bytes() == b"two"
    else:
        assert destination.read_bytes() == b"fixture"


def test_revision_recovery_only_reuses_literal_checkpoint_name(tmp_path, monkeypatch):
    transfer = load_mcp_module("mcp_transfer")
    monkeypatch.setattr(transfer, "local_command_path", lambda name: name)
    destination = tmp_path / "run[1]"
    prefix = b"A" * (4 * 1024 * 1024)
    payload = prefix + b"changed"
    offsets = []

    def fetch(**request):
        staged = Path(request["expected_outputs"][0])
        offsets.append(staged.stat().st_size if staged.exists() else 0)
        if len(offsets) == 1:
            staged.write_bytes(prefix + b"old")
            return dict(status="failed", exit_code=1)
        with staged.open("ab") as output:
            output.write(payload[offsets[-1]:])
        return dict(status="completed", exit_code=0)

    def run(content):
        return transfer._resume_output(
            target="fixture", remote_path="/test/file", destination=destination,
            digest=sha256(content).hexdigest(), timeout=3, process_executor=fetch,
            max_bytes=len(payload), method="sftp",
            verified_segments=lambda: (len(prefix), [sha256(prefix).hexdigest()]),
        )

    first = run(prefix + b"old data")
    assert first["status"] == "interrupted" and not destination.exists()
    previous = Path(first["staging_path"])
    decoy = previous.with_name("run1")
    decoy.write_bytes(prefix + b"other")
    completed = run(payload)
    assert completed["status"] == "completed" and destination.read_bytes() == payload
    assert offsets == [0, len(prefix)] and completed["bytes_received"] == len(b"changed")
    assert completed["verified_prefix_bytes"] == len(prefix)
    assert not previous.exists() and decoy.read_bytes() == prefix + b"other"


@pytest.mark.skipif(os.name != "posix", reason="local executable fixtures")
def test_snapshot_skill_rechecks_revision_after_client_restart(transfer_stdio_fixture):
    remote, local, source, env = transfer_stdio_fixture
    request = skill_example(
        "chem-real-compute-orchestration", "remote_transfer_get", case="resumable_file_snapshot")
    request["arguments"].update(
        remote_root=str(remote), remote_path=str(source), allowed_local_root=str(local))
    dest = local / "OUTCAR"
    with start_mcp_server("compute", env_overrides=env) as first:
        initialize_mcp(first)
        schema = call_mcp_tool(first, "chem_compute_list_tools", {
            "server": request["server"], "tool": request["tool"], "detail": "full",
        }, 1)
        assert "incremental" in schema["tools"][0]["inputSchema"]["properties"]
        lost = call_mcp_tool(first, "chem_compute_call_tool", request, 2)["result"]
        assert lost["bytes_present"] == 7 and not dest.exists()
    original = source.read_bytes()
    revision = b"UPDATED" + original[7:]
    source.write_bytes(revision)
    with start_mcp_server("compute", env_overrides=env) as second:
        initialize_mcp(second)
        fresh = call_mcp_tool(second, "chem_compute_call_tool", request, 1)["result"]
        assert fresh["status"] == "interrupted" and fresh["resume_offset"] == 0
        assert fresh["bytes_present"] == 7 and not dest.exists()
        assert fresh["source_sha256"] != lost["source_sha256"]
        complete = call_mcp_tool(second, "chem_compute_call_tool", request, 2)["result"]
        assert complete["status"] == "completed" and dest.read_bytes() == revision
        assert complete["resume_offset"] == 7 and complete["bytes_received"] == len(revision) - 7
        assert complete["artifacts"][0]["sha256"] == sha256(revision).hexdigest()
        repeated = call_mcp_tool(second, "chem_compute_call_tool", request, 3)["result"]
        assert repeated["transfer_status"] == "reused" and repeated["bytes_received"] == 0
        source.write_bytes(original)
        conflict = call_mcp_tool(second, "chem_compute_call_tool", request, 4)["result"]
        assert conflict["status"] != "completed" and dest.read_bytes() == revision


@pytest.mark.parametrize("fault", ["copy_error", "client_unavailable", "client_full", "copy_timeout"])
def test_unverified_staged_data_is_never_a_failed_transfer_artifact(tmp_path, monkeypatch, fault):
    transfer = load_mcp_module("mcp_transfer")
    monkeypatch.setattr(transfer, "local_command_path", lambda name: name)
    target = tmp_path / "fixture"
    data = b"x" * (2 * 1024 * 1024)
    observed_sizes = []

    def fetch(**request):
        staged = Path(request["expected_outputs"][0])
        if fault == "client_unavailable":
            raise FileNotFoundError(errno.ENOENT, "fixture")
        staged.write_bytes(data)
        if fault == "client_full":
            raise OSError(errno.ENOSPC, "fixture")
        if fault == "copy_error":
            return {"status": "failed", "exit_code": 1, "artifacts": [{"path": str(staged)}]}
        return {"status": "completed", "exit_code": 0}

    def budget():
        if target.exists():
            observed_sizes.append(target.stat().st_size)
            if observed_sizes[-1]:
                raise TimeoutError
        return 5

    result = transfer._get_unverified(
        {}, "fixture", "/test/file", "/test/file", target, tmp_path, "scp", budget, fetch, 5)
    assert result["status"] != "completed" and not result["artifacts"] and not target.exists()
    assert result["can_promote_to_success"] is False
    if fault == "copy_timeout":
        assert 0 < observed_sizes[-1] < len(data) and result["failure_class"] == "timeout"
    if fault == "client_full":
        assert result["failure_class"] == "local_storage_exhausted"
