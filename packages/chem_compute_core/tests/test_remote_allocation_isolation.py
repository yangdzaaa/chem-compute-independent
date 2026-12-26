"""Keep job detail, background monitoring and VASP snapshots on one allocation."""

import pytest
from _mcp_router_helpers import load_mcp_module
from test_project_mcp_remote import monitor_snapshot_frame as frame
from test_remote_slurm_monitor import SACCT_HEADER, job_result, sacct_row, scontrol_row, source

JOB = "123"
SCOPE = "/scratch/project/run"
MISMATCH = "scheduler_allocation_identity_mismatch"


def _receipts(change):
    controller = scontrol_row(JOB, "COMPLETED") + f" WorkDir={SCOPE}"
    account = sacct_row(JOB, "COMPLETED")
    if change == "directory":
        account = account.replace(SCOPE, SCOPE + "-other")
    if change == "submit":
        account = account.replace("2026-11-17", "2026-11-16")
    if change == "start":
        account = account.replace("10:01:00", "10:01:10")
    if change == "trailing_slash":
        account = account.replace(SCOPE, SCOPE + "/")
    if change == "pending":
        controller = controller.replace("COMPLETED", "PENDING").replace("10:01:00", "10:01:10")
    return controller, f"{SACCT_HEADER}\n{account}\n"


@pytest.mark.parametrize("change", ["directory", "submit", "start", "trailing_slash", "pending", "same"])
def test_detail_does_not_merge_another_allocation(monkeypatch, change):
    cluster = load_mcp_module("servers.remote_cluster")
    controller, account = _receipts(change)

    def run(**request):
        assert request["tool_id"] in {"scontrol", "sacct"}
        stdout = controller if request["tool_id"] == "scontrol" else account
        return dict(status="completed", stdout=stdout, exit_code=0)

    monkeypatch.setattr(cluster, "run_remote_process", run)
    result = cluster.remote_job_detail(dict(job_ids=[JOB], target="offline", include_sacct=True))
    assert result["found_job_ids"] == [JOB]
    assert result["jobs"][0]["WorkDir"] == SCOPE
    if change in {"directory", "submit", "start"}:
        assert result["status"] == "partial_ok" and not result["jobs"][0].get("accounting")
        assert result["failed_by_job"][JOB]["fallback"]["failure_class"] == MISMATCH
    else:
        assert result["status"] == "ok"
        assert result["jobs"][0]["accounting"]["JobId"] == JOB


@pytest.mark.parametrize("change", ["directory", "submit", "start", "trailing_slash", "same"])
def test_background_authoritative_controller_survives_conflicting_accounting(monkeypatch, change):
    controller, account = _receipts(change)
    result = job_result(monkeypatch, JOB, controller=source(controller), accounting=source(account))
    assert result["jobs"]["lookup_by_job"][JOB]["JobState"] == "COMPLETED"
    if change in {"directory", "submit", "start"}:
        assert result["status"] == "partial" and not result["jobs"]["accounting_by_job"][JOB]
        assert result["sources"][-1]["error"]["failure_class"] == MISMATCH
    else:
        assert result["status"] == "completed"
        assert result["jobs"]["accounting_by_job"][JOB]["JobId"] == JOB


def test_batched_controller_conflict_must_not_fall_back_to_older_accounting(monkeypatch):
    from chem_compute_ops import remote_slurm_monitor as monitor

    cluster = load_mcp_module("servers.remote_cluster")
    primary = frame(source="scontrol", key=JOB, payload=scontrol_row(JOB, "RUNNING"))
    frames = primary + primary + frame(source="scontrol", key="124", payload=scontrol_row("124", "RUNNING"))
    probes = []

    def older(*args, **kwargs):
        probes.append(kwargs["tool_id"])
        return source(_receipts("same")[1])

    monkeypatch.setattr(monitor.remote_cluster, "remote_text_or_fixture", older)
    monkeypatch.setattr(cluster, "run_remote_snapshot_process",
                        lambda **kwargs: dict(status="completed", stdout=frames, exit_code=0))
    result = monitor.remote_slurm_monitor_snapshot(
        dict(job_ids=[JOB, "124"], target="offline"), controller_batch=cluster._JobDetailBatch,
    )
    jobs = result["jobs"]
    assert jobs["lookup_by_job"]["124"]["JobState"] == "RUNNING"
    assert jobs["lookup_by_job"][JOB] is None and not probes
    assert jobs["errors_by_job"][JOB]["failure_class"] == "scheduler_job_duplicate"


def test_accounting_directory_with_spaces_retains_the_complete_identity(monkeypatch):
    controller, account = _receipts("same")
    path = SCOPE + " set 1"
    result = job_result(monkeypatch, JOB, controller=source(controller.replace(SCOPE, path) + " Restarts=0"),
                        accounting=source(account.replace(SCOPE, path)))
    assert result["status"] == "completed"
    assert result["jobs"]["lookup_by_job"][JOB]["WorkDir"] == path


def test_terminal_array_raw_id_disagreement_is_not_a_matching_allocation(monkeypatch):
    result = job_result(
        monkeypatch, "123_4",
        controller=source(scontrol_row("127", "COMPLETED", array_job_id="123", array_task_id="4")),
        accounting=source(SACCT_HEADER + "\n" + sacct_row("123_4", "COMPLETED", raw_job_id="129")),
    )
    assert result["status"] == "partial"
    assert result["jobs"]["lookup_by_job"]["123_4"]["SchedulerJobId"] == "127"
    assert result["jobs"]["accounting_by_job"]["123_4"] is None
    assert result["sources"][-1]["error"]["failure_class"] == MISMATCH


@pytest.mark.parametrize("source_kind", ["monitor", "snapshot", "repeated_frame"])
def test_ambiguous_accounting_is_partial_without_losing_the_controller(monkeypatch, source_kind):
    controller, account = _receipts("same")
    if source_kind != "repeated_frame":
        account += sacct_row(JOB, "FAILED") + "\n"
    if source_kind == "monitor":
        result = job_result(monkeypatch, JOB, controller=source(controller), accounting=source(account))
    else:
        cluster = load_mcp_module("servers.remote_cluster")
        frames = (
            frame(source="queue") + frame(source="nodes", status="not_applicable")
            + frame(source="partitions", status="not_applicable")
            + frame(source="scontrol", key=JOB, payload=controller)
            + frame(source="sacct", key=JOB, payload=account) * (2 if source_kind == "repeated_frame" else 1)
        )
        result = cluster.remote_vasp_monitor_snapshot(dict(status_only=True, job_ids=[JOB], fixture_stdout=frames))
    assert result["status"] == "partial"
    assert result["jobs"]["accounting_by_job"][JOB] is None
    assert result["jobs"]["lookup_by_job"][JOB]["JobState"] == "COMPLETED"
    assert result["sources"][-1]["error"]["failure_class"] == "scheduler_job_duplicate"


@pytest.mark.parametrize("change", ["directory", "submit", "start", "duplicate", "trailing_slash", "same"])
def test_snapshot_isolates_only_the_conflicting_job(change):
    cluster = load_mcp_module("servers.remote_cluster")
    controller, account = _receipts(change)
    primary = frame(source="scontrol", key=JOB, payload=controller)
    frames = (
        frame(source="queue") + frame(source="nodes", status="not_applicable")
        + frame(source="partitions", status="not_applicable")
        + primary + (primary if change == "duplicate" else "")
        + frame(source="scontrol", key="124", payload="JobId=124 JobState=RUNNING")
        + frame(source="sacct", key="123,124", payload=account)
    )
    result = cluster.remote_vasp_monitor_snapshot(dict(status_only=True, job_ids=[JOB, "124"], fixture_stdout=frames))
    jobs = result["jobs"]
    assert jobs["lookup_by_job"]["124"]["JobState"] == "RUNNING"
    if change == "duplicate":
        assert jobs["lookup_by_job"][JOB] is None and jobs["accounting_by_job"][JOB] is None
        assert jobs["errors_by_job"][JOB]["failure_class"] == "scheduler_job_duplicate"
    elif change in {"directory", "submit", "start"}:
        assert result["status"] == "partial" and jobs["accounting_by_job"][JOB] is None, jobs["lookup_by_job"][JOB]
        assert jobs["lookup_by_job"][JOB]["WorkDir"] == SCOPE
        row = next(item for item in result["sources"] if item["source_id"] == "sacct:123")
        assert row["error"]["failure_class"] == MISMATCH
    else:
        assert jobs["accounting_by_job"][JOB]["JobId"] == JOB
