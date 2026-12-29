"""Missed joins between scheduler data, transfer receipts and historical costs."""
import pytest
from _mcp_test_helpers import skill_example
from chem_compute_campaign.result_cost import evaluate_efficiency
from test_bridge_replay import matrix


def archive():
    return skill_example("chem-real-compute-orchestration", "chem_compute_campaign_evidence_matrix",
                         case="historical-pagination")["efficiency"]["history"]


@pytest.mark.parametrize("field,value", [
    ("JobIDRaw", "99"), ("JobIdRaw", "99"), ("JobID", "13"), ("User", "other"),
])
def test_historical_mismatch_never_charges_the_batch(field, value):
    spec = archive()
    spec["receipts"][0]["UserId"] = "me(9)"
    spec["allocations"][0][field] = value
    response = matrix(efficiency=dict(history=spec))
    assert response["status"] == "BLOCK"
    assert response["reason"] == "historical_job_identity_mismatch"
    diagnostic = response["history_diagnostics"]
    assert diagnostic["conflicts"] == [dict(job_id="12", reason=response["reason"])]
    assert diagnostic["unaffected"]["receipts"] == 1
    assert diagnostic["unaffected"]["dft_core_hours"]["sum"] is None
    assert "efficiency" not in response


def task():
    return dict(system_id="case", engine="vasp", task_id="x", attempt=1, job_id="21",
                remote_workdir="/run", scheduler_receipt=dict(
                    JobId="21", WorkDir="/run", JobState="COMPLETED", ElapsedRaw=900,
                    AllocCPUS=4, UserId="me(55)", SLUID="one", target="site-a"))


@pytest.mark.parametrize("extra", [
    dict(allocation_epoch="two"), dict(target="site-b"), dict(User="other"), dict(job_id="22"),
])
def test_collection_identity_must_agree_with_entire_allocation(extra):
    row = task()
    row["collection_receipt"] = dict(task_id="x", status="ok", result=dict(
        transfer_summary=dict(transferred_bytes=200, transfer_retries=1), **extra))
    with pytest.raises(ValueError, match=r"identity_mismatch|receipt_mismatch"):
        evaluate_efficiency([row], {})


@pytest.mark.parametrize("alias", ["SLUID", "sluid", "allocation_epoch"])
@pytest.mark.parametrize("invalid", ["", "  ", False, 2, ["one"]])
def test_invalid_allocation_id_is_detected_before_identity_comparison(alias, invalid):
    row = task()
    row[alias] = invalid
    with pytest.raises(ValueError, match="invalid_scheduler_allocation_epoch"):
        evaluate_efficiency([row], {})


def test_lower_case_scheduler_id_cannot_hide_a_requeue_from_accounting():
    row = task()
    job = row["scheduler_receipt"]
    job["sluid"] = job.pop("SLUID")
    row["allocation_epoch"] = "other"
    with pytest.raises(ValueError, match="scheduler_receipt_mismatch"):
        evaluate_efficiency([row], {})
    row["allocation_epoch"] = "one"
    assert evaluate_efficiency([row], {})["costs"]["dft_core_hours"]["sum"] == 1
    job["SLUID"] = "two"
    with pytest.raises(ValueError, match="conflicting_scheduler_allocation_epoch"):
        evaluate_efficiency([row], {})


def test_retry_payload_deduplicates_by_event_and_never_swaps_attempts():
    row = task()
    first = dict(event_id="first", calculation_id="c", task_id="x", status="partial",
                 collect_executed=True, integrity_passed=True,
                 transfer_summary=dict(target="site-a", remote_workdir="/run", job_id="21",
                                       scope="verified_payload_this_call", transferred_bytes=28, transfer_seconds=2.0))
    last = dict(first, status="collected", event_id="last",
                transfer_summary=dict(first["transfer_summary"], transferred_bytes=25, transfer_seconds=1.0))
    row["collection_receipt"] = [first, last, first]
    report = evaluate_efficiency([row], dict(closed=True))
    assert report["transfer_bytes_bounds"] == [53, None]
    assert report["transfer_s_bounds"] == [3.0, None]
    for change in (dict(calculation_id="d"), dict(event_id="first"), dict(task_id="y"),
                   dict(event_id="first", transfer_summary=first["transfer_summary"]),
                   dict(transfer_summary=dict(last["transfer_summary"], job_id="23"))):
        row["collection_receipt"] = [first, dict(last, **change)]
        with pytest.raises(ValueError, match=r"collection_receipt|conflicting_receipts"):
            evaluate_efficiency([row], {})


def test_arrays_keep_distinct_raw_ids_and_repeat_receipts_do_not_double_charge():
    row = task()
    row["job_id"] = "21_1"
    row["scheduler_receipt"].update(JobId="21_1", JobIDRaw="101")
    row["queue_episodes"] = [dict(episode_id=1, queued_s=1, cancelled_s=11)] * 2
    row["collection_receipt"] = dict(task_id="x", status="ok", result=dict(
        transfer_summary=dict(transferred_bytes=200, transfer_retries=1, repeated_bytes=12),
        allocation_epoch="one", User="me", target="site-a"))
    costs = evaluate_efficiency([row, row], dict(closed=True))["costs"]
    assert costs["dft_core_hours"]["sum"] == 1
    assert costs["queue_s"]["sum"] == 10
    assert costs["transfer_bytes"]["sum"] == 200 and costs["repeated_bytes"]["sum"] == 12
    assert costs["transfer_retries"]["sum"] == 1


@pytest.mark.parametrize("change", [
    {"ExitCode": "0:9"}, {"DerivedExitCode": "2:0"}, {"JobState": "COMPLETED+"},
    {"JobState": "COMPLETED INCOMPLETE"}, {"JobState": "OOM"},
])
def test_exit_signal_and_clipped_state_cannot_supply_a_valid_result(change):
    row = task()
    row["scheduler_receipt"].update(change)
    charged = evaluate_efficiency([row], dict(closed=True))
    expected = None if change.get("JobState", "").startswith("COMPLETED") else 1
    assert charged["costs"]["dft_core_hours"]["sum"] == expected
    with pytest.raises(ValueError, match="receipt_outcome_conflict"):
        evaluate_efficiency([dict(row, accepted=True, result_id="x")], dict(closed=True))
    spec = archive()
    spec["allocations"][0].update(change)
    assert matrix(efficiency=dict(history=spec))["reason"] == "historical_review_allocation_conflict"


@pytest.mark.parametrize("conflict", [
    {"sluid": "old"}, {"cluster": "other"}, {"owner": "other"},
    {"job_id": "22"}, {"workdir": "/unrelated"}, {"target": "site-b"},
])
def test_adopted_context_records_are_bound_before_joining_cost(conflict):
    row = task()
    row["scheduler_receipt"]["Cluster"] = "cluster"
    identity = dict(sluid="one", cluster="cluster", owner="me", job_id="21",
                    workdir="/run", target="site-a")
    row["task_record"] = dict(task_id="x", job_ids=["21"], scheduler_identity=identity,
                              context=dict(workdir="/local", remote_workdir="/run", target="site-a"))
    del row["job_id"], row["remote_workdir"]
    assert evaluate_efficiency([row], {})["costs"]["dft_core_hours"]["sum"] == 1
    identity.update(conflict)
    with pytest.raises(ValueError, match="scheduler_receipt_mismatch"):
        evaluate_efficiency([row], {})


@pytest.mark.parametrize("status", ["collected", "partial"])
def test_verified_payload_is_only_a_lower_bound_on_attempt_cost(status):
    row = task()
    row.update(accepted=True, result_id="x")
    row["collection_receipt"] = dict(task_id="x", status=status, collect_executed=True,
        integrity_passed=True, transfer_summary=dict(
            scope="verified_payload_this_call", transferred_bytes=200, transfer_seconds=1.25))
    report = evaluate_efficiency([row], dict(closed=True))
    assert report["costs"]["transfer_bytes"]["sum"] is None
    assert report["transfer_bytes_bounds"] == [200, None]
    assert report["cost_per_valid_result_bounds"]["transfer_s"] == [1.25, None]
    row["collection_receipt"]["integrity_passed"] = False
    with pytest.raises(ValueError, match="collection_receipt_cost_identity_mismatch"):
        evaluate_efficiency([row], {})
