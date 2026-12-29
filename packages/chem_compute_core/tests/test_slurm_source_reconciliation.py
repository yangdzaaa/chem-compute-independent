"""Read-only Slurm reconciliation with independent controller and accounting replies."""

import pytest
from _mcp_router_helpers import load_mcp_module
from test_project_mcp_remote import monitor_snapshot_frame as frame
from test_remote_slurm_monitor import job_result, source

GONE = "slurm_load_jobs error: Invalid job id specified"
HEADER = "JobID|JobName|State|ExitCode|NodeList|WorkDir|Start|Submit|AllocCPUS|ElapsedRaw|JobIDRaw"
ROW = "8|x|FAILED|127:0|n|/case|2026-01-01T00:01:00|2026-01-01T00:00:00|2|10|8"
LIVE = ("JobId=8 JobState=FAILED ExitCode=255:0 WorkDir=/case "
        "StartTime=2026-01-01T00:01:00 SubmitTime=2026-01-01T00:00:00")
STEPS = "8.0|x|COMPLETED|0:0|n||||2|9|8.0\n8.batch|x|FAILED|127:0|n||||2|10|8.batch"
HISTORY = f"{HEADER}\n{STEPS}\n{ROW}\n"


def detail(monkeypatch, control, account):
    cluster = load_mcp_module("servers.remote_cluster")
    calls = []

    def run(**kwargs):
        calls.append(kwargs["tool_id"])
        return control if kwargs["tool_id"] == "scontrol" else dict(status="completed", exit_code=0, stdout=account)

    monkeypatch.setattr(cluster, "run_remote_process", run)
    result = cluster.remote_job_detail(dict(target="offline", job_ids=["8"], include_sacct=True))
    assert calls == ["scontrol", "sacct"]
    return result


def test_eviction_alone_is_not_a_failed_lookup(monkeypatch):
    receipt = dict(status="failed", exit_code=1, stderr=GONE)
    result = detail(monkeypatch, receipt, HISTORY)
    assert result["status"] == "ok" and not result["failed_by_job"]
    primary = result["observations_by_job"]["8"]["primary"]
    assert primary["status"] == "failed" and primary["resolved_by"] == "sacct:8"
    assert result["execution"]["results"][0]["stderr"] == GONE
    row, = result["jobs"]
    assert row["exit_code_sources"] == {"sacct": "127:0", "sacct_batch": "127:0"}
    assert row["BatchExitCode"] == "127:0" and not result["can_promote_to_success"]


def test_mixed_batch_reordered_steps_and_eviction(monkeypatch):
    cluster = load_mcp_module("servers.remote_cluster")
    payload = (
        frame(source="scontrol", key="9", status="failed", failure_class="scheduler_job_lookup_failed", payload=GONE)
        + frame(source="sacct", key="8,9", payload=HISTORY + ROW.replace("8", "9") + "\n")
        + frame(source="scontrol", key="8", payload=LIVE)
    )
    calls = []

    def batch(**kwargs):
        calls.append(kwargs["tool_id"])
        return dict(status="completed", exit_code=0, stdout=payload)

    monkeypatch.setattr(cluster, "run_remote_snapshot_process", batch)
    result = cluster.remote_job_detail(dict(target="offline", job_ids=["8", "9", "8"], include_sacct=True))
    assert result["status"] == "ok" and not result["failed_by_job"]
    assert calls == ["scontrol"] and result["found_job_ids"] == ["8", "9"]
    assert result["reconciliation_required_job_ids"] == ["8"]
    assert result["observations_by_job"]["9"]["primary"]["resolved_by"] == "sacct:9"
    first, second = result["jobs"]
    assert first["ExitCode"] == "255:0" and first["accounting"]["ExitCode"] == "127:0"
    assert first["BatchExitCode"] == "127:0"
    assert first["accounting"]["steps"][0]["ExitCode"] == "0:0"
    assert first["exit_conflicts"] and "exit_conflicts" not in second
    assert "scheduler_observations_conflict" in first["warnings"] and "warnings" not in second
    assert first["exit_code_sources"] == {"scontrol": "255:0", "sacct": "127:0", "sacct_batch": "127:0"}
    assert second["exit_code_sources"] == {"sacct": "127:0"}


@pytest.mark.parametrize("changes", [
    {"timed_out": True}, {"stderr_truncated": True}, {"exit_code": 255},
    {"stderr": "Permission denied\n" + GONE}, {"failure_class": "timeout"},
])
def test_disconnect_or_permission_cannot_masquerade_as_eviction(monkeypatch, changes):
    primary = {"status": "failed", "exit_code": 1, "stderr": GONE, **changes}
    result = detail(monkeypatch, primary, HISTORY)
    assert result["status"] == "partial_ok"
    assert "resolved_by" not in result["failed_by_job"]["8"]["primary"]


@pytest.mark.parametrize("row", [
    ROW.replace("/case", "/case/.."), ROW.replace("FAILED", "RUNNING"),
    ROW.replace("00:00:00", "00:02:00"), ROW.replace("127:0", "bad"),
    ROW.replace("FAILED", "COMPLETED"), ROW + "\n" + ROW, ROW[:-1],
])
def test_ambiguous_accounting_cannot_resolve_eviction(monkeypatch, row):
    result = detail(monkeypatch, dict(status="failed", exit_code=1, stderr=GONE), HEADER + "\n" + row)
    assert result["status"] == "partial_ok"
    assert "resolved_by" not in result["failed_by_job"]["8"]["primary"]


def test_background_retains_both_signal_sources(monkeypatch):
    result = job_result(monkeypatch, "8", controller=source(LIVE.replace("255:0", "0:9")),
                        accounting=source(HISTORY.replace("127:0", "0:11")))
    row = result["jobs"]["lookup_by_job"]["8"]
    assert row["ExitCode"] == "0:9" and row["exit_conflicts"]
    assert row["exit_code_sources"] == {"scontrol": "0:9", "sacct": "0:11", "sacct_batch": "0:11"}
    assert result["jobs"]["accounting_by_job"]["8"]["BatchExitCode"] == "0:11"


@pytest.mark.parametrize("cause", ["disconnect", "permission", "invalid_time", "missing_time", "raw_missing"])
def test_unresolved_accounting_does_not_unlock_background_terminal(monkeypatch, cause):
    from chem_compute_ops.remote_slurm_monitor import confirmed_slurm_state

    control = source("", status="failed", exit_code=255 if cause == "disconnect" else 1)
    control[1]["stderr"] = "Permission denied" if cause == "permission" else GONE
    row = {
        "invalid_time": ROW.replace("00:00:00", "00:05:00"),
        "missing_time": ROW.replace("2026-01-01T00:00:00", "Unknown"),
        "raw_missing": ROW[:-1],
    }.get(cause, ROW)
    result = job_result(monkeypatch, "8", controller=control, accounting=source(HEADER + "\n" + row))
    assert result["status"] == ("failed" if cause == "raw_missing" else "partial")
    assert not result["sources"][0].get("resolved_by")
    if cause == "raw_missing":
        assert result["jobs"]["errors_by_job"]["8"]["failure_class"] == "scheduler_allocation_identity_mismatch"
    selected = result["jobs"]["lookup_by_job"]["8"]
    assert not selected or confirmed_slurm_state(selected) == "UNKNOWN"


def test_offset_equivalence_and_drift_do_not_merge_across_allocations(monkeypatch):
    from chem_compute_ops.remote_slurm_monitor import confirmed_slurm_state

    live = LIVE.replace("255:0", "127:0").replace("T00:01:00", "T08:01:00+08:00").replace(
        "T00:00:00", "T08:00:00+08:00"
    )
    account = HISTORY.replace("T00:01:00", "T00:01:00Z").replace("T00:00:00", "T00:00:00Z")
    for shift in ["00Z", "01Z", "00"]:
        history = account.replace("T00:01:00Z", "T00:01:" + shift)
        result = job_result(monkeypatch, "8", controller=source(live), accounting=source(history))
        primary = result["jobs"]["lookup_by_job"]["8"]
        actual = result["jobs"]["accounting_by_job"]["8"]
        if shift == "00Z":
            assert result["status"] == "completed"
            assert actual["allocation_epoch"] == primary["allocation_epoch"]
            assert confirmed_slurm_state(primary) == "FAILED"
        else:
            assert result["status"] == "partial" and actual is None
            assert "sacct" not in primary["exit_code_sources"]


@pytest.mark.parametrize("payload", ["", GONE])
def test_monitor_does_not_confirm_an_old_number_after_controller_timeout(payload):
    cluster = load_mcp_module("servers.remote_cluster")
    frames = (
        frame(source="queue") + frame(source="nodes", status="not_applicable")
        + frame(source="partitions", status="not_applicable")
        + frame(source="scontrol", key="8", status="failed", failure_class="timeout", payload=payload)
        + frame(source="sacct", key="8", payload=HISTORY)
    )
    result = cluster.remote_vasp_monitor_snapshot(dict(status_only=True, job_ids=["8"], fixture_stdout=frames))
    assert result["status"] == "partial"
    assert result["jobs"]["errors_by_job"]["8"]["failure_class"] == "timeout"
    assert result["jobs"]["lookup_by_job"]["8"] is None
    assert result["jobs"]["accounting_by_job"]["8"]["ExitCode"] == "127:0"


def test_only_exact_step_ids_contribute_to_batch_exit(monkeypatch):
    controller = dict(status="completed", exit_code=0, stdout=LIVE.replace("255:0", "127:0"))
    result = detail(monkeypatch, controller, HISTORY.replace("|8.batch", "|9.batch"))
    row, = result["jobs"]
    assert "sacct_batch" not in row["exit_code_sources"] and row["exit_conflicts"]
    assert "BatchExitCode" not in row["accounting"]


def test_signal_on_cancelled_batch_does_not_change_allocation_exit(monkeypatch):
    history = HISTORY.replace("FAILED", "CANCELLED").replace("127:0", "0:0").replace(
        "8.batch|x|CANCELLED|0:0", "8.batch|x|CANCELLED|0:15",
    )
    result = detail(monkeypatch, dict(status="failed", exit_code=1, stderr=GONE), history)
    row, = result["jobs"]
    assert row["ExitCode"] == "0:0" and row["BatchExitCode"] == "0:15"
    assert not result["reconciliation_required_job_ids"]
    assert not row.get("exit_conflicts")


def test_reordered_legacy_columns_resolve_a_successful_empty_control(monkeypatch):
    from test_remote_slurm_monitor import SACCT_HEADER, sacct_row

    result = detail(monkeypatch, dict(status="completed", exit_code=0, stdout=""),
                    SACCT_HEADER + "\n" + sacct_row("8", "COMPLETED"))
    assert result["status"] == "ok" and not result["failed_by_job"]
    assert result["observations_by_job"]["8"]["primary"]["resolved_by"] == "sacct:8"
    assert "AllocCPUS" not in result["jobs"][0]


@pytest.mark.parametrize("kind", ["wrong_job", "stale_time", "wrong_owner"])
def test_no_old_cost_after_identifier_reuse(monkeypatch, kind):
    live = LIVE + " UserId=user(7)"
    history = HEADER + "|User\n" + ROW + "|user"
    if kind == "wrong_job":
        live = live.replace("JobId=8", "JobId=18")
    elif kind == "stale_time":
        history = history.replace("T00:00:00", "T00:00:01")
    else:
        history = history.replace("|user", "|other")
    result = detail(monkeypatch, dict(status="completed", exit_code=0, stdout=live), history)
    assert result["status"] == "partial_ok"
    row, = result["jobs"]
    if kind == "wrong_job":
        assert row["reconciliation_required"]
        assert result["failed_by_job"]["8"]["primary"]["lookup_failure"] == "scheduler_job_not_found"
    else:
        assert not row.get("accounting") and "ElapsedRaw" not in row
        assert result["failed_by_job"]["8"]["fallback"]["failure_class"] == "scheduler_allocation_identity_mismatch"


def test_batch_transport_failure_cannot_resolve_eviction(monkeypatch):
    cluster = load_mcp_module("servers.remote_cluster")
    payload = (
        frame(source="scontrol", key="8", status="failed", failure_class="scheduler_job_lookup_failed", payload=GONE)
        + frame(source="sacct", key="8,9", payload=HISTORY)
    )

    def timeout(**kwargs):
        return dict(status="failed", exit_code=255, stdout=payload, failure_class="timeout")

    monkeypatch.setattr(cluster, "run_remote_snapshot_process", timeout)
    result = cluster.remote_job_detail(dict(target="offline", job_ids=["8", "9"], include_sacct=True))
    assert result["status"] == "partial_ok" and result["missing_job_ids"] == ["9"]
    assert result["reconciliation_required_job_ids"] == ["8"]
    assert "resolved_by" not in result["failed_by_job"]["8"]["primary"]
    assert result["failed_by_job"]["9"]["primary"]["failure_class"] == "timeout"


def test_status_only_skipped_lookup_needs_a_valid_terminal_date():
    cluster = load_mcp_module("servers.remote_cluster")
    frames = (
        frame(source="queue") + frame(source="nodes", status="not_applicable")
        + frame(source="partitions", status="not_applicable")
        + frame(source="scontrol", key="8", status="not_applicable")
        + frame(source="sacct", key="8", payload=HISTORY.replace("2026-01-01", "2026-13-01"))
    )
    result = cluster.remote_vasp_monitor_snapshot(dict(status_only=True, job_ids=["8"], fixture_stdout=frames))
    assert result["status"] == "partial" and result["jobs"]["lookup_by_job"]["8"] is None
    assert result["jobs"]["errors_by_job"]["8"]["failure_class"] == "scheduler_terminal_state_unconfirmed"


def test_monitor_and_inspection_keep_step_scope_on_dual_source_conflict():
    from chem_compute_ops.remote_slurm_monitor import confirmed_slurm_state
    from chem_compute_vasp.run_inspection import inspect_job

    cluster = load_mcp_module("servers.remote_cluster")
    frames = (
        frame(source="queue") + frame(source="nodes", status="not_applicable")
        + frame(source="partitions", status="not_applicable")
        + frame(source="scontrol", key="8", payload=LIVE)
        + frame(source="sacct", key="8", payload=HISTORY)
    )
    result = cluster.remote_vasp_monitor_snapshot(dict(status_only=True, job_ids=["8"], fixture_stdout=frames))
    assert result["status"] == "completed" and not result["can_unlock_dependencies"]
    selected = result["jobs"]["lookup_by_job"]["8"]
    assert confirmed_slurm_state(selected) == "UNKNOWN"
    assert "scheduler_observations_conflict" in selected["warnings"]
    summary = dict(job_id="8", workdir="/case", status="failed", identity="matched", scheduler_state="FAILED")
    inspected = inspect_job(summary, {}, selected)["scheduler"]
    assert inspected["exit_code"] == "255:0" and inspected["batch_exit_code"] == "127:0"


def test_unrelated_array_steps_never_supply_a_signal(monkeypatch):
    controller = dict(status="completed", exit_code=0, stdout=LIVE.replace("255:0", "127:0"))
    result = detail(monkeypatch, controller, HISTORY.replace("8.batch", "8_1.batch"))
    row, = result["jobs"]
    assert "BatchExitCode" not in row and "sacct_batch" not in row["exit_code_sources"]
    assert [s["JobId"] for s in row["accounting"]["steps"]] == ["8.0"]


def test_disagreeing_terminal_states_are_not_joint_confirmation(monkeypatch):
    from chem_compute_ops.remote_slurm_monitor import confirmed_slurm_state

    result = detail(monkeypatch, dict(status="completed", exit_code=0, stdout=LIVE.replace("255:0", "127:0")),
                    HISTORY.replace("FAILED", "TIMEOUT"))
    row, = result["jobs"]
    assert row["exit_conflicts"] == [{"field": "state", "values": {"scontrol": "FAILED", "sacct": "TIMEOUT"}}]
    assert result["status"] == "ok" and confirmed_slurm_state(row) == "UNKNOWN"


@pytest.mark.parametrize("timestamp", ["2026-13-01T00:01:00", "2026-01-01T00:01:00+", "2026-01-01T00:01:60"])
def test_invalid_concrete_time_does_not_attach_accounting(monkeypatch, timestamp):
    history = HISTORY.replace("2026-01-01T00:01:00", timestamp)
    result = detail(monkeypatch, dict(status="completed", exit_code=0, stdout=LIVE), history)
    assert result["status"] == "partial_ok" and not result["jobs"][0].get("accounting")
    assert result["failed_by_job"]["8"]["fallback"]["failure_class"] == "scheduler_allocation_identity_mismatch"


def test_pending_estimated_start_does_not_identify_an_allocation(monkeypatch):
    controller = LIVE.replace("FAILED", "PENDING").replace("2026-01-01T00:01:00", "Unknown")
    result = detail(monkeypatch, dict(status="completed", exit_code=0, stdout=controller),
                    HISTORY.replace("FAILED", "PENDING"))
    assert result["status"] == "ok" and result["jobs"][0]["accounting"]["JobState"] == "PENDING"


@pytest.mark.parametrize("code", ["0:9", "1:0", "0:"])
def test_completed_label_with_nonzero_or_invalid_allocation_exit_needs_reconciliation(monkeypatch, code):
    from chem_compute_ops.remote_slurm_monitor import confirmed_slurm_state

    live = LIVE.replace("FAILED", "COMPLETED").replace("255:0", code)
    history = HISTORY.replace("FAILED", "COMPLETED").replace("127:0", code)
    result = detail(monkeypatch, dict(status="completed", exit_code=0, stdout=live), history)
    row, = result["jobs"]
    assert row["ExitCode"] == code and row["accounting"]["ExitCode"] == code
    assert result["reconciliation_required_job_ids"] == ["8"]
    assert confirmed_slurm_state(row) == "UNKNOWN"
