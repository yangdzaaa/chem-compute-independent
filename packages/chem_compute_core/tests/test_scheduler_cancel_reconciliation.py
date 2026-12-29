"""Cancel receipt validation with a call recorder, never a scheduler."""

import pytest
from _mcp_router_helpers import load_mcp_module

OK = {"status": "completed", "exit_code": 0, "stderr": "warning: changed limits"}


@pytest.mark.parametrize("scheduler,job", [("slurm", "17_1"), ("pbs", "17.site")])
@pytest.mark.parametrize("fault", [
    None, "disconnect", {"job_id": "18"}, {"scheduler_request_sent": False}, {"scheduler_accepted": False},
    {"timed_out": True}, {"exit_code": False}, {"stderr_truncated": True}, {"job_ids": ["17", "17"]},
    {"target": "foreign.invalid"}, {"transport_receipt": {"status": "partial"}},
    {"stderr": "scancel: error: invalid job id"}, {"stderr": "qdel: Unknown Job Id 17.site"},
    {"status": "failed", "exit_code": 65, "stderr": "JOB_OWNER_OR_WORKDIR_MISMATCH", "stdout_truncated": True},
    {"status": "failed", "exit_code": 65, "stderr": "warning: JOB_OWNER_OR_WORKDIR_MISMATCH in output"},
    {},
])
def test_cancellation_distinguishes_request_terminal_and_uncertain(monkeypatch, scheduler, job, fault):
    api = load_mcp_module("mcp_scheduler")
    gaussian = load_mcp_module("mcp_gaussian_observation")
    calls = []
    monkeypatch.setattr(api, "admit_remote_mutation", lambda *a, **kw: (None, {}))

    def execute(**kwargs):
        calls.append(kwargs["tool_id"])
        if fault == "disconnect":
            raise TimeoutError("response lost")
        return {**OK, "job_id": job, **fault} if fault is not None else None

    def dispatch(arguments):
        return api.remote_scheduler(arguments, process_executor=None, remote_executor=execute)

    monkeypatch.setattr(gaussian, "remote_scheduler", dispatch)
    result = gaussian.remote_cancel_own_gaussian_job(dict(
        scheduler=scheduler, job_id=job, target="fixture.invalid", remote_workdir="/test/x",
        pbs_ctime="Tue Nov 10 07:08:09 2026",
    ))
    assert calls == ["qdel" if scheduler == "pbs" else "scancel"]
    assert result["status"] == ("cancel_requested" if fault == {} else "cancel_unconfirmed")
    assert result["scheduler_terminal_confirmed"] is False and not result["retry_permitted"]
    assert result["next_action"] == "reconcile" and result["job_id"] == job
    execution = result["execution"]
    assert execution["scheduler_terminal_confirmed"] is False
    assert execution["retry_permitted"] is False and execution["next_action"] == "reconcile"
    if fault != {}:
        assert execution["status"] == "unknown" and execution["blockers"]
        assert result["remote_scheduler_mutation_executed"] is None


@pytest.mark.parametrize("reason", [
    "JOB_OWNER_OR_WORKDIR_MISMATCH", "SCHEDULER_ALLOCATION_UNCONFIRMED", "FEDERATED_CANCEL_SCOPE_UNVERIFIED",
])
def test_complete_identity_guard_block(monkeypatch, reason):
    api = load_mcp_module("mcp_scheduler")
    monkeypatch.setattr(api, "admit_remote_mutation", lambda *a, **kw: (None, {}))
    result = api.remote_scheduler(
        dict(scheduler_command="scancel", args=["17"], workdir="/test/x", target="fixture.invalid"),
        process_executor=None, remote_executor=lambda **kw: {"status": "failed", "exit_code": 65, "stderr": reason + "\n"},
    )
    assert result["status"] == "BLOCK" and result["remote_scheduler_mutation_executed"] is False


@pytest.mark.parametrize("args,directory", [
    (["0"], "/test/x"), (["00_1"], "/test/x"), (["17", "017"], "/test/x"), (["17"], "/"),
    (["17"], "///"), (["17"], "/test/../x"),
])
def test_unsafe_cancel_scope(args, directory):
    assert load_mcp_module("mcp_scheduler").guarded_scancel(args, directory) is None


@pytest.mark.parametrize("extra,expected", [
    ({"job_ids": ["17_0", "17_3"], "stderr": "scancel: warning: delayed"}, "completed"),
    ({"job_ids": ["17_3", "17_0"]}, "completed"),
    ({"job_ids": ["17_0"]}, "unknown"),
    ({"job_ids": ["17_0", "17_0"]}, "unknown"),
    ({"job_id": "17_0"}, "unknown"),
])
def test_array_cancel_cannot_claim_the_group_from_one_echo(monkeypatch, extra, expected):
    api = load_mcp_module("mcp_scheduler")
    monkeypatch.setattr(api, "admit_remote_mutation", lambda *a, **kw: (None, {}))
    calls = []
    result = api.remote_scheduler(
        dict(scheduler_command="scancel", args=["--state=PENDING", "--", "17_0", "17_3"], workdir="/test/x",
             target="fixture.invalid"), process_executor=None,
        remote_executor=lambda **kw: calls.append(kw["remote_command"]) or {**OK, **extra},
    )
    assert len(calls) == 1 and calls[0].count("squeue --local") == 2
    assert result["status"] == expected and result["scheduler_terminal_confirmed"] is False
    assert result["next_action"] == "reconcile" and result["retry_permitted"] is False


def test_legacy_cancel_omitted_exit_is_not_an_ack(monkeypatch):
    api = load_mcp_module("mcp_scheduler")
    monkeypatch.setattr(api, "admit_remote_mutation", lambda *a, **kw: (None, {}))
    result = api.remote_scheduler(
        dict(scheduler_command="scancel", args=["17"], workdir="/test/x", target="fixture.invalid"),
        process_executor=None, remote_executor=lambda **kw: {"status": "completed"},
    )
    assert result["status"] == "completed" and result["blockers"] == ["cancel_exit_code_missing"]
    assert result["remote_scheduler_mutation_executed"] is None
    assert result["retry_permitted"] is False and result["next_action"] == "reconcile"
