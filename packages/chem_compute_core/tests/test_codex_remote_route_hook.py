from __future__ import annotations

import json

import pytest
from tools.mcp.codex_remote_route_hook import _process

_BASE = {"session_id": "session-a", "turn_id": "turn-a", "cwd": "/project"}
_TARGETS = {"compute-host"}


def shell(command, *, turn="turn-a", post=False):
    return {
        **_BASE, "turn_id": turn, "hook_event_name": "PostToolUse" if post else "PreToolUse",
        "tool_name": "Bash", "tool_input": {"command": command},
    }


def result(tool, arguments, output, *, server="remote-cluster"):
    return {
        **_BASE, "hook_event_name": "PostToolUse", "tool_name": "mcp__chem_compute__chem_compute_call_tool",
        "tool_input": {"server": server, "tool": tool, "arguments": {"target": "compute-host", **arguments}},
        "tool_response": {"content": [{"type": "text", "text": json.dumps(output)}]},
    }


def test_queue_gap_is_limited_to_same_target_turn_and_operation(tmp_path):
    queue = shell("/usr/bin/ssh -x -o BatchMode=yes user@compute-host 'squeue -h'")
    assert _process(queue, _TARGETS, tmp_path)
    _process(result("remote_slurm_queue", {}, {"status": "partial", "completeness": "partial"}), _TARGETS, tmp_path)
    assert _process(queue, _TARGETS, tmp_path) is None
    assert _process({**queue, "turn_id": "turn-b"}, _TARGETS, tmp_path)
    assert _process(shell("ssh compute-host 'cd /project/a && sbatch job.slurm'"), _TARGETS, tmp_path)
    assert _process(shell("ssh another-compute squeue"), {"compute-host", "another-compute"}, tmp_path)
    _process(result("remote_slurm_queue", {}, {"status": "ok", "completeness": "complete"}), _TARGETS, tmp_path)
    assert _process(queue, _TARGETS, tmp_path)


@pytest.mark.parametrize(
    ("code", "server"),
    [("schema_validation_failed", "remote-cluster"), ("unknown_tool", "vasp"),
     ("authorization_scope_denied", "remote-cluster")],
)
def test_non_gap_keeps_the_route_reminder(tmp_path, code, server):
    _process(result("remote_slurm_queue", {}, {"status": "error", "error": {"code": code}}, server=server), _TARGETS, tmp_path)
    assert "additionalContext" in _process(shell("ssh compute-host squeue"), _TARGETS, tmp_path)


def test_submit_requires_non_execution_at_same_directory_and_expires_on_fallback(tmp_path):
    args = {"remote_workdir": "/project/a", "dry_run": False}
    command = "/usr/bin/ssh compute-host 'cd /project/a && sbatch do.pbs'"
    known_gap = {"status": "error", "handler_executed": False, "error": {"code": "unknown_tool"}}
    tool = "remote_submit_canonical_vasp_task"
    _process(result(tool, args, {**known_gap, "handler_executed": True}, server="vasp"), _TARGETS, tmp_path)
    assert _process(shell(command), _TARGETS, tmp_path)
    _process(result(tool, args, known_gap, server="vasp"), _TARGETS, tmp_path)
    assert _process(shell(command.replace("/project/a", "/project/b")), _TARGETS, tmp_path)
    assert _process(shell(command), _TARGETS, tmp_path) is None
    _process(shell(command, post=True), _TARGETS, tmp_path)
    assert _process(shell(command), _TARGETS, tmp_path)


def test_file_timeout_does_not_release_other_paths_or_cancel(tmp_path):
    timeout = {"status": "failed", "execution": {"failure_class": "timeout"}}
    _process(result("remote_tail_file", {"path": "/project/a/OUTCAR"}, timeout), _TARGETS, tmp_path)
    assert _process(shell("ssh compute-host 'tail /project/a/OUTCAR'"), _TARGETS, tmp_path) is None
    assert _process(shell("ssh compute-host 'tail /project/a/OSZICAR'"), _TARGETS, tmp_path)
    assert _process(shell("ssh compute-host 'scancel 123'"), _TARGETS, tmp_path)


@pytest.mark.parametrize("command", [
    "git push origin HEAD", "ssh office-host uptime", "rg 'ssh compute-host' README.md",
    "ssh compute-host", "ssh compute-host 'id -un && sbatch --version'",
    "ssh compute-host 'module load orca/6.1.1 && orca --version'",
    "ssh compute-host 'sbatch --test-only orca-smoke.slurm'",
])
def test_unrelated_commands_unchanged(tmp_path, command):
    assert _process(shell(command), _TARGETS, tmp_path) is None


@pytest.mark.parametrize("command", [
    "scp compute-host:/project/a/OUTCAR ./", "rsync ./INCAR compute-host:/project/a/",
    "true;\nssh compute-host squeue", "bash -lc 'ssh compute-host squeue'", "timeout 5 ssh compute-host squeue",
])
def test_direct_cluster_commands_without_mcp_evidence_get_a_reminder(tmp_path, command):
    feedback = _process(shell(command), _TARGETS, tmp_path)
    assert "additionalContext" in feedback
    assert "permissionDecision" not in feedback


def test_uncertain_mcp_submission_stops_repeat_for_same_directory(tmp_path):
    args = {"remote_workdir": "/project/a", "dry_run": False}
    _process(result(
        "remote_submit_canonical_vasp_task", args,
        {"result_status": "unknown", "result": {"status": "uncertain", "submission_uncertain": True}},
        server="vasp",
    ), _TARGETS, tmp_path)
    command = "ssh compute-host 'cd /project/a && sbatch do.slurm'"
    feedback = _process(shell(command), _TARGETS, tmp_path)
    assert feedback["permissionDecision"] == "deny"
    assert "chem_compute_project_reconcile" in feedback["permissionDecisionReason"]
    assert "additionalContext" in _process(shell(command.replace("/project/a", "/project/b")), _TARGETS, tmp_path)


def test_job_detail_timeout_uses_per_job_receipt(tmp_path):
    _process(result("remote_job_detail", {"job_ids": ["123"]}, {
        "result_status": "partial",
        "result": {"status": "partial_ok", "failed_by_job": {"123": {"primary": {"failure_class": "timeout"}}}},
    }), _TARGETS, tmp_path)
    assert _process(shell("ssh compute-host 'scontrol show job 123 -o'"), _TARGETS, tmp_path) is None
    assert "additionalContext" in _process(shell("ssh compute-host 'scontrol show job 124 -o'"), _TARGETS, tmp_path)
