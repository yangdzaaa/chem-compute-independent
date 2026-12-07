"""Regressions from real project queue and monitor observations."""

from __future__ import annotations

import importlib
import os
import subprocess

from _mcp_router_helpers import load_mcp_module


def test_long_project_queue_uses_complete_bounded_transport(monkeypatch):
    load_mcp_module("mcp_results")
    cluster = importlib.import_module("servers.remote_cluster")
    rows = "\n".join(
        f"{1000 + index}|cpu|job-{index}|owner|PENDING|0:00|1|Priority|/project/calculations/run-{index}"
        for index in range(600)
    )
    calls = []

    def read_complete(**kwargs):
        calls.append(kwargs)
        return {"status": "completed", "stdout": rows, "exit_code": 0}

    def read_compact(**kwargs):
        return {"status": "completed", "stdout": rows[:20_000], "exit_code": 0}

    monkeypatch.setattr(cluster, "run_remote_snapshot_process", read_complete)
    monkeypatch.setattr(cluster, "run_remote_process", read_compact)
    monkeypatch.setattr(cluster, "normalize_remote_target", lambda target: target)
    result = cluster.remote_slurm_queue({"target": "fixture-cluster", "user": "owner"})
    assert result["completeness"] == "complete"
    assert len(result["jobs"]) == 600
    assert len(calls) == 1


def test_partial_queue_is_partial_in_router_envelope():
    results = load_mcp_module("mcp_results")
    assert results.mcp_business_result_status(
        {"status": "parse_warning", "completeness": "partial", "jobs": []}
    ) == "partial"
    assert results.mcp_business_result_status(
        {"status": "ok", "completeness": "partial", "jobs": []}
    ) == "partial"


def test_generated_monitor_frame_roundtrips_through_real_shell():
    monitor = importlib.import_module("servers.remote_monitor_snapshot")
    script = monitor.build_remote_vasp_monitor_snapshot_script(
        [], [], 8, include_shared_sources=False,
    )
    script += "\n" + monitor._emit_command(
        "log", "/project/a path/OSZICAR", "read_failed", "printf 'line one\\nline two\\n'",
    )
    completed = subprocess.run(["bash", "-c", script], capture_output=True, check=True, timeout=10)
    frames = monitor.parse_remote_vasp_monitor_frames(completed.stdout)
    assert len(frames) == 1
    assert frames[0]["key"] == "/project/a path/OSZICAR"
    assert frames[0]["payload"] == "line one\nline two"
    assert frames[0]["status"] == "observed"


def test_monitor_queue_queries_only_remote_owner(tmp_path):
    monitor = importlib.import_module("servers.remote_monitor_snapshot")
    queue = tmp_path / "squeue"
    queue.write_text(
        '#!/bin/sh\n'
        'test "$1" = -u && test "$2" = "$(id -un)" || exit 65\n'
        "printf '100|cpu|own-job|owner|RUNNING|0:01|1|node|/project/run\\n'\n",
        encoding="utf-8",
    )
    queue.chmod(0o755)
    script = monitor.build_remote_vasp_monitor_snapshot_script([], [], 8)
    completed = subprocess.run(
        ["bash", "-c", script], capture_output=True, check=True, timeout=10,
        env={**os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"]},
    )
    frames = monitor.parse_remote_vasp_monitor_frames(completed.stdout)
    frame = next(frame for frame in frames if frame["source"] == "queue")
    assert frame["status"] == "observed"
    assert "own-job" in frame["payload"]
