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


def test_status_does_not_create_worker_lock_or_mistake_access_denial_for_a_worker(
    tmp_path, monkeypatch,
):
    from pathlib import Path

    worker = load_mcp_module("project_worker")
    tasks = load_mcp_module("project_tasks")
    monkeypatch.setattr(tasks, "task_directory", lambda _: (tmp_path, tmp_path))
    directory = tmp_path / "workflow"
    directory.mkdir()
    worker.atomic_json(directory / "state.json", {
        "status": "ready", "source_sha256": "fixture", "deadline": 1e12,
    })
    lock = directory / "worker.lock"
    args = {"workflow_id": "analysis", "action": "status"}
    assert worker.workflow_control(args)["worker_running"] is False
    assert not lock.exists()
    with worker.worker_lock(directory):
        assert worker.workflow_control(args)["worker_running"] is True
        assert worker._start_workflow(directory)["status"] == "already_running"
    before = lock.stat().st_size
    assert worker.workflow_control(args)["worker_running"] is False
    assert lock.stat().st_size == before

    original = Path.open

    def deny(path, *args, **kwargs):
        if path == lock:
            raise PermissionError("denied")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", deny)
    status = worker.workflow_control(args)
    assert status["worker_running"] is None
    assert status["progression_status"] == "worker_status_unknown"
    start = worker._start_workflow(directory)
    assert start["status"] == "blocked"
    assert start["blockers"] == status["blockers"] == ["workflow_worker_lock_unavailable"]
    assert not (directory / "start-requested").exists()


def test_windows_lock_contention_is_not_an_open_error(tmp_path, monkeypatch):
    import errno
    import os
    import sys

    worker = load_mcp_module("project_worker")
    lock = tmp_path / "worker.lock"
    lock.write_bytes(b"0")

    def contend(*args):
        raise PermissionError(errno.EACCES, "busy")

    monkeypatch.setattr(worker, "os", SimpleNamespace(name="nt", fstat=os.fstat))
    monkeypatch.setitem(sys.modules, "msvcrt", SimpleNamespace(locking=contend, LK_NBLCK=2))
    with pytest.raises(BlockingIOError), worker.worker_lock(tmp_path, probe=True):
        pytest.fail("contended lock was acquired")
    assert lock.read_bytes() == b"0"
