from __future__ import annotations

from types import SimpleNamespace

import pytest
from _mcp_router_helpers import load_mcp_module


@pytest.mark.parametrize("case", ["delayed", "stale-pid", "exited", "reported-then-exited"])
def test_workflow_start_requires_current_child_confirmation(tmp_path, monkeypatch, case):
    worker = load_mcp_module("project_worker")
    worker.atomic_json(tmp_path / "state.json", {
        "status": "ready", "source_sha256": "fixture", "deadline": 300,
    })
    monkeypatch.setattr(worker, "source_fingerprint", lambda: "fixture")
    # Advance only this adapter's handshake timer, without sleeping or launching jobs.
    ticks = iter((0, 1, 3))
    monkeypatch.setattr(worker, "time", SimpleNamespace(
        time=lambda: 0, monotonic=lambda: next(ticks), sleep=lambda _: None,
    ))

    def launch(*args, **kwargs):
        if case in {"stale-pid", "reported-then-exited"}:
            launch_id = "previous" if case == "stale-pid" else kwargs["env"]["CHEM_COMPUTE_WORKFLOW_LAUNCH_ID"]
            worker.atomic_json(tmp_path / "process.json", {"pid": 733, "launch_id": launch_id})
        return SimpleNamespace(pid=733, poll=lambda: 1 if case.endswith("exited") else None)

    monkeypatch.setattr(worker, "subprocess", SimpleNamespace(Popen=launch, DEVNULL=-3,
                                                             CREATE_NEW_PROCESS_GROUP=1, DETACHED_PROCESS=2))
    result = worker._start_workflow(tmp_path, repeat_create=True)
    assert result["status"] == "blocked"
    reason = "failed" if case.endswith("exited") else "unconfirmed"
    assert result["blockers"] == ["workflow_worker_launch_" + reason]
    assert result["next_tool"] == "chem_compute_project_workflow"
    assert "pid" not in result
