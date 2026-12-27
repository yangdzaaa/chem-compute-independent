"""Inject contradictory or missing transport receipts without a network client."""

from hashlib import sha256
from pathlib import Path

import pytest
from _mcp_router_helpers import load_mcp_module
from test_transfer_probe_integrity import _frame


@pytest.mark.parametrize("fault", [None, {}, {"timed_out": True}, {"failure_class": "timeout"},
                                   {"exit_code": 1}, {"exit_code": False}, {"exit_code": 0.0}])
def test_batched_source_guard_rejects_incomplete_success_receipt(fault):
    plan = load_mcp_module("mcp_transfer_plan")
    calls = []
    frame = _frame([[1, sha256(b"x").hexdigest(), None]])

    def probe(**request):
        calls.append(request["tool_id"])
        if not fault:
            return fault
        return {"status": "completed", "stdout": frame, "exit_code": 0, **fault}

    rows, receipt = plan._probe_batch("fixture.invalid", "/test", ["file"], probe, lambda: 0.05)
    assert rows is None and receipt["status"] != "completed"
    assert receipt["failure_class"] and len(calls) == 1


@pytest.mark.parametrize("fault", ["none", "nonzero", "timed_out", "truncated", "invalid_size"])
def test_single_snapshot_rejects_unverified_probe(tmp_path, fault):
    transfer = load_mcp_module("mcp_transfer")
    digest = sha256(b"").hexdigest()
    size = "9" * 5000 if fault == "invalid_size" else "0"
    probe = dict(status="completed", stdout=f"chem_snapshot|{size}|{digest}|{digest}\n/test/file",
                 stdout_truncated=fault == "truncated", exit_code=1 if fault == "nonzero" else 0,
                 timed_out=fault == "timed_out")
    result = transfer.remote_transfer_get(
        dict(target="fixture.invalid", remote_root="/test", remote_path="/test/file",
             local_path=str(tmp_path / "file"), allowed_local_root=str(tmp_path), incremental=True),
        remote_executor=lambda **kw: None if fault == "none" else probe,
        process_executor=lambda **kw: pytest.fail("must not fetch"),
    )
    assert result["status"] != "completed" and not result.get("artifacts")
    assert not (tmp_path / "file").exists()


def test_truncated_destination_guard_does_not_reveal_a_usable_prefix():
    paths = load_mcp_module("mcp_transfer_paths")
    result = paths.resolve_remote_transfer_destination(
        "fixture.invalid", "/test/file", remote_root="/test",
        process_executor=lambda **kw: pytest.fail("must not copy"),
        remote_executor=lambda **kw: dict(
            status="completed", exit_code=0, stdout="/test/file", stdout_truncated=True,
        ),
    )
    assert result["path"] is None and result["status"] == "blocked"
    assert result["blockers"] == ["invalid_destination_probe"]


@pytest.mark.parametrize("fault", ["ok", "none", "nonzero", "timed_out", "disconnected"])
def test_interrupted_copy_does_not_publish_a_partial_file(tmp_path, monkeypatch, fault):
    transfer = load_mcp_module("mcp_transfer")
    monkeypatch.setattr(transfer, "local_command_path", lambda tool: tool)
    target = tmp_path / "local"

    def copy(**request):
        staged = Path(request["expected_outputs"][0])
        assert staged.is_relative_to(tmp_path) and staged != target
        staged.write_bytes(b"fixture")
        if fault == "none":
            return None
        if fault == "disconnected":
            raise ConnectionError("lost receipt")
        return dict(status="completed", exit_code=1 if fault == "nonzero" else 0,
                    timed_out=fault == "timed_out", artifacts=[{"path": str(staged)}])

    receipt = transfer._get_unverified(
        {}, "fixture.invalid", "/test/file", "/test/file", target, tmp_path, "scp", lambda: 3, copy, 3,
    )
    if fault == "ok":
        assert receipt["status"] == "completed" and target.read_bytes() == b"fixture"
    else:
        assert receipt["status"] != "completed" and not target.exists() and not receipt["artifacts"]
        assert (Path(receipt["staging_path"]) / target.name).read_bytes() == b"fixture"
