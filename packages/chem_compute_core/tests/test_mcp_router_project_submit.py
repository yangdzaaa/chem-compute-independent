from __future__ import annotations

from pathlib import Path

import pytest
from _mcp_router_cases import _NonPrimitiveJobId
from _mcp_router_cases import router_project_identity as router_project_identity
from _mcp_router_helpers import load_mcp_module


def test_compute_router_project_submit_accepts_opaque_safe_job_id_only() -> None:

    assert load_mcp_module('mcp_project_context')._project_submission_job_id({"scheduler_job_id": "job-123"}) == "job-123"
    assert load_mcp_module('mcp_project_context')._project_submission_job_id({"job_ids": ["123_4"]}) == "123_4"
    assert load_mcp_module('mcp_project_context')._project_submission_job_id({"job_id": "job-123_4.step:1+1"}) == (
        "job-123_4.step:1+1"
    )
    assert load_mcp_module('mcp_project_context')._project_submission_job_id({"job_id": 123}) == "123"
    assert load_mcp_module('mcp_project_context')._project_submission_job_id({"scheduler_job_id": "job;rm -rf /"}) is None
    assert load_mcp_module('mcp_project_context')._project_submission_job_id({"scheduler_job_id": ""}) is None


@pytest.mark.parametrize("field", ["job_id", "scheduler_job_id", "job_ids"])
@pytest.mark.parametrize("invalid_job", [None, False, True, _NonPrimitiveJobId()])
def test_compute_router_untrusted_submit_job_keeps_submission_uncertain(
    tmp_path: Path, field: str, invalid_job: object,
) -> None:

    result = load_mcp_module('mcp_project_context')._project_facade_projection(
        action="submit",
        project_root=tmp_path,
        task_id="vasp-01",
        engine="vasp",
        workdir=tmp_path / "task",
        backend="remote",
        delegated={
            "status": "submitted",
            field: [invalid_job] if field == "job_ids" else invalid_job,
        },
        execution_allowed=True,
        execute_requested=True,
    )

    assert result["status"] == "uncertain"
    assert result["next_action"] == "reconcile"
    assert "job_id" not in result
    assert "job_ids" not in result


@pytest.mark.parametrize("conflict", [
    {"job_id": "123", "scheduler_job_id": "124"}, {"job_id": "123", "job_ids": ["124"]},
    {"job_id": "123", "job_ids": ["123", "124"]}, {"job_id": "123", "submission_uncertain": True},
    {"job_id": "123", "scheduler_accepted": False}, {"job_id": "123", "scheduler_request_sent": False},
    {"job_id": "123", "scheduler_submit_outcome_known": False}, {"job_id": "123", "exit_code": 1},
    {"job_id": "123", "execution": {"status": "completed", "stdout": "124;site", "exit_code": 0}},
    {"job_id": "123", "execution": {"status": "completed", "stdout": "123", "stderr_truncated": True}},
    {"job_id": "123", "execution": {"status": "failed", "stdout": "123", "exit_code": 1}},
])
def test_project_contradictory_submit_keeps_hints_only(tmp_path, conflict):
    delegated = {"status": "submitted", **conflict}
    result = load_mcp_module("mcp_project_context")._project_facade_projection(
        action="submit", project_root=tmp_path, task_id="trial", engine="orca", workdir=tmp_path,
        backend="remote", execution_allowed=True, execute_requested=True,
        delegated={"result": delegated},
    )
    assert result["status"] == "uncertain" and result["next_action"] == "reconcile"
    assert result["retry_permitted"] is False and result["submit_executed"] is False
    assert result["scheduler_accepted"] is not True and not result.get("execution_allowed")
    assert "job_id" not in result and "job_ids" not in result
    assert result["details"]["submission"] == delegated
