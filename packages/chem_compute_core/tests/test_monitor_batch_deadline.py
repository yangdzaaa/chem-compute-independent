from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "mcp"))

from test_project_mcp_remote import monitor_snapshot_frame  # noqa: E402


def test_monitor_batches_share_deadline_and_keep_completed_evidence(monkeypatch):
    monitor = importlib.import_module("servers.remote_monitor_snapshot")
    cluster = importlib.import_module("servers.remote_cluster")
    now = [0.0]
    calls = []
    workdirs = [f"/test/run-{index}" for index in range(3)]
    monkeypatch.setattr(monitor.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(monitor, "_monitor_request_batches", lambda *a, **kw: [([], [p]) for p in workdirs])

    def run(**kwargs):
        calls.append(kwargs)
        now[0] += 6
        return {"status": "completed", "stdout": monitor_snapshot_frame(
            source="queue", payload="1|cpu|vasp|user|RUNNING|00:01|1|node|/test/run-0"
        )}

    monkeypatch.setattr(cluster, "run_remote_snapshot_process", run)
    result = cluster.remote_vasp_monitor_snapshot({
        "target": "default", "remote_root": "/test", "workdirs": workdirs, "timeout_seconds": 10,
    })
    assert [call["timeout_seconds"] for call in calls] == [10, 4]
    assert result["deadline_exceeded"] is True
    assert result["status"] == "partial"
    assert result["queue"]["jobs"][0]["job_id"] == "1"
    assert result["tasks"][-1]["status"] == "timeout"
    assert 'squeue -u "$(id -un)" -h' in calls[0]["remote_command"]
    assert "squeue -u" not in calls[1]["remote_command"]


def test_terminal_outcar_scan_can_use_its_own_budget_within_deadline(monkeypatch):
    monitor = importlib.import_module("servers.remote_monitor_snapshot")
    cluster = importlib.import_module("servers.remote_cluster")
    calls = []
    monkeypatch.setattr(monitor.time, "monotonic", lambda: 0.)

    def run(**kwargs):
        calls.append(kwargs)
        return {"status": "completed", "stdout": monitor_snapshot_frame(source="queue", payload="")}

    monkeypatch.setattr(cluster, "run_remote_snapshot_process", run)
    for total in (100, 9):
        cluster.remote_vasp_monitor_snapshot({
            "target": "default", "remote_root": "/test", "workdirs": ["/test/run"],
            "include_convergence_evidence": True, "timeout_seconds": total,
        })
    for call, seconds in zip(calls, [25, 9], strict=True):
        assert 'if [ "$source" = convergence ]' in call["remote_command"]
        assert f"timeout --kill-after=1s {seconds}.000s" in call["remote_command"]
        assert "timeout --kill-after=1s 5.000s" in call["remote_command"]


def test_monitor_script_bounds_sources_and_reads_structures_before_accounting():
    monitor = importlib.import_module("servers.remote_monitor_snapshot")
    script = monitor.build_remote_vasp_monitor_snapshot_script(
        ["123"], ["/test/run"], 8, include_structure_files=True,
    )
    assert "timeout --kill-after=1s 5.000s" in script
    assert "monitor_source_timeout" in script
    assert script.index("POSCAR") < script.index("sacct -j")


def test_adaptive_pending_sample_skips_accounting_nodes_and_scientific_files(tmp_path):
    monitor = importlib.import_module("servers.remote_monitor_snapshot")
    counts = tmp_path / "calls"
    fixture = (
        'squeue() { echo squeue >> "$CHEM_SAMPLE_CALLS"; }\n'
        'scontrol() { echo scontrol >> "$CHEM_SAMPLE_CALLS"; echo "JobId=123 JobState=PENDING WorkDir=/test/run"; }\n'
        'sacct() { echo sacct >> "$CHEM_SAMPLE_CALLS"; }\n'
        'sinfo() { echo sinfo >> "$CHEM_SAMPLE_CALLS"; }\n'
        'export -f squeue scontrol sacct sinfo\n'
    )
    script = monitor.build_remote_vasp_monitor_snapshot_script(
        ["123"], ["/test/run"], 8, adaptive_sampling=True, include_convergence_evidence=True)
    completed = subprocess.run(["bash", "-c", fixture + script], capture_output=True,
        text=True, check=True, timeout=10, env={**os.environ, "CHEM_SAMPLE_CALLS": str(counts)})
    frames = {frame["source_id"]: frame for frame in monitor.parse_remote_vasp_monitor_frames(completed.stdout)}
    assert counts.read_text().splitlines() == ["squeue", "scontrol"]
    for name in ("sacct:123", "nodes", "partitions", "progress:/test/run", "images:/test/run", "convergence:/test/run"):
        assert frames[name]["status"] == "not_applicable"
        assert not monitor._source_observation(frames[name]).required
    report = os.environ.get("CHEM_COMPUTE_SAMPLING_REPORT")
    if report:
        Path(report).write_text(json.dumps({"commands": counts.read_text().splitlines(),
                                           "reply_bytes": len(completed.stdout.encode())}))


def test_monitor_script_skips_remaining_accounting_after_connection_refused():
    monitor = importlib.import_module("servers.remote_monitor_snapshot")
    script = monitor.build_remote_vasp_monitor_snapshot_script(
        ["123", "124"], [], 8, include_shared_sources=False,
    )
    shell_fixture = (
        'scontrol() { echo "JobId=$3 JobState=RUNNING"; }\n'
        "sacct() { echo 'sacct: error: slurmdbd: Connection refused' >&2; return 1; }\n"
        "export -f scontrol sacct\n"
    )
    result = subprocess.run(
        ["bash", "-c", shell_fixture + script], capture_output=True, check=True, text=True, timeout=10,
    )
    frames = {frame["source_id"]: frame for frame in monitor.parse_remote_vasp_monitor_frames(result.stdout)}
    assert frames["scontrol:124"]["status"] == "observed"
    assert "Connection refused" in frames["sacct:123"]["payload"]
    assert frames["sacct:124"]["payload"] == ""
    assert frames["sacct:124"]["failure_class"] == "scheduler_accounting_unavailable"


def test_queue_truncated_at_valid_row_reports_partial(monkeypatch):
    cluster = importlib.import_module("servers.remote_cluster")
    monkeypatch.setattr(cluster, "remote_text_or_fixture", lambda *a, **kw: (
        "1|cpu|vasp|user|PENDING|00:00|1|Priority|/test/run\n",
        {"status": "completed", "stdout_truncated": True},
    ))
    result = cluster.remote_slurm_queue({})
    assert result["status"] == "partial"
    assert result["completeness"] == "partial"
    assert result["jobs"][0]["job_id"] == "1"


def test_snapshot_malformed_queue_rows_cannot_claim_completed():
    cluster = importlib.import_module("servers.remote_cluster")
    result = cluster.remote_vasp_monitor_snapshot({"fixture_stdout": monitor_snapshot_frame(
        source="queue", payload="1|cpu|vasp|user|RUNNING|00:01|1|node|/test/run\ntruncated"
    )})
    assert result["status"] == "partial"
    assert result["queue"]["completeness"] == "partial"
    assert result["queue"]["jobs"][0]["job_id"] == "1"


def test_scheduler_sources_share_one_deadline(monkeypatch):
    from chem_compute_ops import remote_slurm_monitor as monitor

    now = [0.0]
    calls = []
    monkeypatch.setattr(monitor.time, "monotonic", lambda: now[0])

    def run(arguments, command, **kwargs):
        calls.append(arguments["timeout_seconds"])
        now[0] += 6
        return "", {"status": "completed", "exit_code": 0}

    monkeypatch.setattr(monitor.remote_cluster, "remote_text_or_fixture", run)
    result = monitor.remote_slurm_monitor_snapshot({
        "target": "default", "job_ids": ["1", "2"], "timeout_seconds": 10,
    })
    assert calls == [10, 4]
    assert result["status"] == "partial"
    assert result["jobs"]["errors_by_job"]["2"]["failure_class"] == "monitor_deadline_exceeded"


def test_compact_queue_receipt_retains_truncation():
    from chem_compute_ops.remote_observation import compact_process_result

    receipt = compact_process_result({"status": "completed", "stdout_truncated": True})
    assert receipt["stdout_truncated"] is True


def test_truncated_scheduler_output_is_unknown(monkeypatch):
    from chem_compute_ops import remote_slurm_monitor as monitor

    monkeypatch.setattr(monitor.remote_cluster, "remote_text_or_fixture", lambda *a, **kw: (
        "JobId=1 JobState=COMPLETED", {"status": "completed", "exit_code": 0, "stdout_truncated": True},
    ))
    result = monitor.remote_slurm_monitor_snapshot({"target": "default", "job_ids": ["1"]})
    assert result["jobs"]["lookup_by_job"]["1"] is None
    assert result["jobs"]["errors_by_job"]["1"]["failure_class"] == "scheduler_output_truncated"
