"""Authorization identity at the boundary between staging and the scheduler."""

from pathlib import Path

import pytest
from chem_compute_ops.project_authorization import record_project_execution
from chem_compute_ops.project_task_actions import _ProjectTaskActions
from test_project_lease_replay_isolation import lease_case as lease_case


@pytest.mark.parametrize("changes", [
    {"action": "adjust_queue"}, {"job_id": "777"}, {"job_id": None},
    {"job_ids": ["777"]}, {"remote_paths": ["/scratch/project/other"]},
])
def test_terminal_event_must_match_the_started_action(lease_case, changes):
    _, args = lease_case
    start = dict(args, action="cancel_own_job", operation="cancel", job_id="123", job_ids=["123"])
    r = record_project_execution(dict(start, event="started"))
    assert r["status"] == "ok", r
    path = Path(r["record_path"])
    before = path.read_bytes()
    outcome = dict(start, event="completed")
    refused = record_project_execution({**outcome, **changes})
    assert refused["status"] == "denied" and path.read_bytes() == before
    assert record_project_execution(outcome)["status"] == "ok"


@pytest.mark.parametrize("changes", [
    {"task_path": "/scratch/other"}, {"task_path": "/scratch/project/sibling"},
    {"remote_paths": False}, {"remote_paths": ""}, {"remote_paths": [None]},
    {"resources": []}, {"target": None}, {"event": "sent"}, {"run_id": ""},
])
def test_out_of_scope_start_cannot_create_an_execution_log(lease_case, changes):
    lease, args = lease_case
    result = record_project_execution({**args, "event": "started", **changes})
    assert result["status"] == "denied"
    assert not list(Path(lease["ticket_root"]).glob("*.project-execution.jsonl"))


@pytest.mark.parametrize("tool", ["scontrol", "scancel", "squeue"])
@pytest.mark.parametrize("fault", [
    {"failure_class": "timeout"}, {"stderr_truncated": True}, {"blockers": ["denied"]},
    {"exit_code": False}, {"timed_out": True}, {"exit_code": 1},
])
def test_contradictory_lease_action_receipts_remain_unconfirmed(tool, fault):
    actions = _ProjectTaskActions(lambda **kw: {"status": "completed", "exit_code": 0, **fault})
    result = actions._scheduler_request(tool_id=tool)
    assert result["status"] == "unknown" and result["error"] == "scheduler_receipt_incomplete"


@pytest.mark.parametrize(("backend", "command", "expected"), [
    ("remote", "sha256sum task/input.gjf", "P3_remote_or_transfer"),
    ("remote", "python -V", "P3_remote_or_transfer"),
    ("local", "sha256sum task/input.gjf", "P2_local_or_unknown"),
    ("remote", "sbatch job", "P4_real_compute_or_scheduler_submit"),
    ("remote", "qdel 123.test", "P5_dangerous_requires_explicit_text"),
])
def test_explicit_remote_execution_is_visible_in_authorization_preview(backend, command, expected):
    from chem_compute_ops.project_authorization import authorization_side_effect_preview

    result = authorization_side_effect_preview({"command": command, "backend": backend})
    assert result["side_effect_level"] == expected
