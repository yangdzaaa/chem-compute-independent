"""Typed cost receipts must not change meaning with replay order."""
from copy import deepcopy
from itertools import permutations

import pytest
from chem_compute_campaign.historical_cost import _index
from chem_compute_campaign.paired_screening import evaluate_pairs
from chem_compute_campaign.result_cost import evaluate_efficiency

EVENT = dict(event_id=0, kind="engine_timeout", prediction=True, review=True, human_s=3)
REPAIR = dict(fault_id="timeout", attempt=1, followup_complete=True, accepted=True,
              recurred=False, core_hours=4, human_s=2)
REUSE = dict(demand_id="geometry", verified=True, eligible=True, replaced=True, result_id="digest",
             prepared_s=7, accepted_s=9, fee=0.5, currency="CNY")
TASK = dict(system_id="geometry", attempt=1, task_id="calc", state="DONE", submitted=True,
            accepted=True, result_id="digest", dft_core_hours=1, fee=2, currency="CNY")
FLOW = dict(id="chain", stages=["geometry"], currency="CNY")


@pytest.mark.parametrize(("key", "row", "field", "wrong"), [
    ("tasks", TASK, "attempt", True), ("tasks", TASK, "attempt", 1.0),
    ("tasks", TASK, "dft_core_hours", True), ("tasks", TASK, "accepted", 1),
    ("tasks", TASK, "task_id", " "), ("tasks", TASK, "job_id", True),
    ("tasks", TASK, "system_id", False), ("tasks", TASK, "result_id", " "),
    ("tasks", TASK, "scheduler_accepted", 1), ("tasks", TASK, "submitted", 1),
    ("tasks", TASK, "acceptance_withdrawn", 0),
    ("events", EVENT, "review", 1), ("events", EVENT, "prediction", 1.0),
    ("events", EVENT, "event_id", False), ("events", EVENT, "kind", "  "),
    ("events", EVENT, "event_id", " "), ("events", EVENT, "event_id", []),
    ("repairs", REPAIR, "fault_id", " "), ("repairs", REPAIR, "attempt", True),
    ("repairs", REPAIR, "attempt", 1.0), ("repairs", REPAIR, "accepted", 1),
    ("repairs", REPAIR, "recurred", 0), ("repairs", REPAIR, "followup_complete", 1),
    ("repairs", REPAIR, "observed_s", False), ("repairs", REPAIR, "followup_until_s", -1),
    ("reuse", REUSE, "demand_id", " "), ("reuse", REUSE, "result_id", True),
    ("reuse", REUSE, "eligible", 1), ("reuse", REUSE, "verified", 1),
    ("reuse", REUSE, "replaced", 1), ("reuse", REUSE, "result_id", "\t"),
    ("reuse", REUSE, "fee", -1), ("workflows", FLOW, "id", " "),
    ("workflows", FLOW, "stages", "geometry"), ("workflows", FLOW, "currency", " "),
])
def test_invalid_even_if_python_compares_equal(key, row, field, wrong):
    bad = dict(row, **{field: wrong})
    for rows in ([bad], [row, bad], [bad, row]):
        with pytest.raises(ValueError):
            evaluate_efficiency(rows if key == "tasks" else [], {} if key == "tasks" else {key: rows})


def test_matching_receipts_keep_exactly_one_charge():
    for items in permutations([dict(EVENT, event_id=1), dict(EVENT, event_id="1")]):
        with pytest.raises(ValueError, match="conflicting_receipts"):
            evaluate_efficiency([], dict(events=items))
    rows = [dict(EVENT, event_id=i, review=None) for i in range(1000)]
    rows.append(dict(EVENT, event_id=1000, review=False))
    report = evaluate_efficiency([], dict(closed=True, events=rows + deepcopy(rows)))
    diagnosis = report["diagnostics"]["engine_timeout"]
    assert diagnosis["unknown"] == 1000 and diagnosis["fp"] == 1
    assert diagnosis["precision_bounds"] == [0, 1000 / 1001]
    assert diagnosis["intervention_seconds_bounds"] == [3003, 3003]
    assert report["repairs"]["scientific_success"]["final_rate"] is None
    assert report["reuse"]["final_rate"] is None


def test_last_window_controls_success_but_not_recorded_recurrence():
    old = dict(REPAIR, accepted=False, recurred=True, observed_s=120, followup_until_s=200)
    latest = dict(REPAIR, attempt=2, observed_s=125, followup_until_s=125, core_hours=1)
    independent = dict(REPAIR, fault_id="disk", accepted=False)
    expected = None
    for rows in permutations((old, latest, independent)):
        report = evaluate_efficiency([], dict(closed=True, repairs=[*rows, deepcopy(old)]))["repairs"]
        assert report["scientific_success"]["final_rate"] == 0.5
        assert report["same_failure"]["final_rate"] == 0.5
        assert report["core_hours"]["sum"] == 9 and report["attempts"] == 3
        assert report["intervention_seconds_bounds"] == [6, 6]
        if expected is None:
            expected = report
        assert report == expected
    for patch in (dict(state="RUNNING"), dict(scheduler_state="running"), dict(acceptance_withdrawn=True),
                  dict(observed_s=124.99), dict(observed_s=None), dict(attempt=3)):
        report = evaluate_efficiency([], dict(closed=True, repairs=[old, dict(latest, **patch)]))["repairs"]
        assert report["scientific_success"]["final_rate"] is None and report["pending"] == 1
        assert report["same_failure"]["final_rate"] == 1
        assert report["intervention_seconds_bounds"] == [4, None]
    for patch in (dict(state="TIMEOUT"), dict(identity_retained=False, intact_target=True)):
        report = evaluate_efficiency([], dict(closed=True, repairs=[dict(REPAIR, **patch)]))
        assert report["repairs"]["scientific_success"]["final_rate"] == 0
    with pytest.raises(ValueError, match="invalid_repair_followup"):
        evaluate_efficiency([], dict(repairs=[dict(old, observed_s=-1), latest]))


def test_verified_replacement_fee_and_withdrawn_result():
    def check(reuse, tasks=()):
        return evaluate_efficiency(tasks, dict(closed=True, workflows=[FLOW], reuse=[reuse, deepcopy(reuse)]))

    declared = dict(REUSE)
    del declared["result_id"]
    self_report = check(declared)
    assert self_report["reuse"]["yes"] == 1 and self_report["verified_reuse_with_result_id"] == 0
    assert self_report["workflows"][0]["incomplete"] == ["geometry"]
    for patch in (dict(accepted=False), dict(acceptance_withdrawn=True), dict(state="RUNNING"),
                  dict(state="FAILED"), dict(verified=False), dict(identity_retained=False, intact_target=True)):
        result = check(dict(REUSE, **patch))
        assert not result["verified_reuse_with_result_id"] and not result["workflows"][0]["reused"]
    revoked = dict(TASK, acceptance_withdrawn=True, withdrawal_source_ref="review-revoked")
    result = check(REUSE, [revoked])
    assert not result["verified_reuse_with_result_id"] and result["unique_valid"] == 0
    assert result["workflows"][0]["fee_bounds"] == [2, 2]
    failed = dict(TASK, state="TIMEOUT", accepted=False, prepared_s=0)
    result = check(REUSE, [failed, deepcopy(failed)])
    assert result["verified_reuse_with_result_id"] == 1
    assert result["workflows"][0]["fee_bounds"] == [2.5, 2.5]
    assert result["workflows"][0]["elapsed_s"] == 9
    active = check(REUSE, [dict(failed, state=" Running ")])
    assert active["workflows"][0]["fee_bounds"] == [2.5, None]
    assert active["workflows"][0]["incomplete"] == ["geometry"]
    with pytest.raises(ValueError, match="ambiguous_reuse"):
        check(REUSE, [TASK])


def test_same_intervention_cannot_be_assigned_to_two_attempts():
    event = dict(event_id=0, task_id="calc", human_s=3, source_ref="review")
    other = dict(event, event_id=1, human_s=6)
    base = dict(TASK, intervention_events=[event, other, deepcopy(event)])
    reverse = dict(base, intervention_events=[other, event])
    assert evaluate_efficiency([base, reverse], dict(closed=True))["human_seconds_bounds"] == [9, 9]
    for rows in ([base, dict(reverse, attempt=2)], [base, dict(reverse, intervention_events=[dict(event, human_s=9)])]):
        with pytest.raises(ValueError):
            evaluate_efficiency(rows, dict(closed=True))
    new_event = dict(event, task_id="independent")
    separate = dict(TASK, system_id="other", task_id="independent", intervention_events=[new_event])
    assert evaluate_efficiency([base, separate], dict(closed=True))["human_seconds_bounds"] == [12, 12]


def test_collection_event_cannot_be_charged_to_two_attempts():
    summary = dict(target="site", remote_workdir="/run", job_id="21", scope="verified_payload_this_call",
                   transferred_bytes=28, transfer_seconds=2.0)
    first = dict(event_id="first", calculation_id="c", task_id=TASK["task_id"], status="partial",
                 collect_executed=True, integrity_passed=True, transfer_summary=summary)
    second = dict(first, event_id="second", status="collected")
    base = dict(TASK, collection_receipt=[first])
    retry = dict(TASK, collection_receipt=[second], attempt=2)
    rows = [base, retry, deepcopy(base)]
    for order in (rows, rows[::-1]):
        report = evaluate_efficiency(order, {"closed": True})
        assert report["transfer_bytes_bounds"] == [56, None]
        assert report["transfer_s_bounds"] == [4, None]
    for receipt in ([first], first):
        with pytest.raises(ValueError, match="collection_event_reused"):
            evaluate_efficiency([base, dict(retry, collection_receipt=receipt)], {})
    for other in (dict(first, event_id="other"), dict(first, transfer_summary=dict(summary, job_id="32"))):
        with pytest.raises(ValueError, match="conflicting_receipts"):
            evaluate_efficiency([base, dict(base, collection_receipt=[other])], {})
    for bad in (dict(target=" "), dict(remote_workdir=True)):
        call = dict(first, transfer_summary=dict(summary, **bad))
        with pytest.raises(ValueError, match="identity_mismatch"):
            evaluate_efficiency([dict(base, collection_receipt=[call])], {})


def test_historical_duplicate_cannot_hide_boolean_in_nested_receipt():
    receipt = dict(job_id=41, metadata=dict(values=[True, 2]))
    same = dict(receipt, job_id="41")
    assert _index([receipt, same], "job_id") == {"41": same}
    for pair in permutations([receipt, dict(same, metadata=dict(values=[1, 2]))]):
        with pytest.raises(ValueError, match="conflicting_receipts"):
            _index(pair, "job_id")


def test_final_geometry_recovery_requires_consistent_reports_and_input_hashes():
    original, relaxed = "a" * 64, "b" * 64
    report = dict(parent_task_id="first", source_contcar_sha256=relaxed, geometry_checked=True,
                  readback_verified=True, submission_performed=False, incar_changes={},
                  parent_sha256={"POSCAR": original}, child_sha256={"POSCAR": relaxed})
    lineage = dict(parent_task_id="first", recovery_mode="final_geometry", recovery_report=report,
                   source_artifact=dict(name="CONTCAR", sha256=relaxed),
                   parent_input_identity={"POSCAR": {"sha256": original}},
                   child_input_identity={"POSCAR": {"sha256": relaxed}})
    parent = dict(TASK, task_id="first", state="FAILED", accepted=False, dft_core_hours=4)
    child = dict(TASK, attempt=2, lineage=lineage, dft_core_hours=2)
    for patch in (dict(lineage=["bad"]), dict(lineage=dict(lineage, recovery_report={})),
                  dict(lineage=dict(lineage, source_artifact={})),
                  dict(lineage=dict(lineage, recovery_report=dict(report, incar_changes=1))),
                  dict(lineage=dict(lineage, recovery_report=dict(report, incar_changes={"NSW": True}))),
                  dict(lineage=dict(lineage, parent_input_identity=["bad"])),
                  dict(recovery_report=dict(report, readback_verified=1)),
                  dict(input_identity={"POSCAR": 1}), dict(input_identity={"POSCAR": {}})):
        with pytest.raises(ValueError, match="recovery_"):
            evaluate_efficiency([parent, dict(child, **patch)], dict(closed=True))
    # A running attempt has consumed at least two core-hours. Withdrawing
    # scientific acceptance from a finished attempt does not reopen its bill.
    for patch, final in (
        (dict(state="RUNNING"), None),
        (dict(state="UNKNOWN"), None),
        (dict(acceptance_withdrawn=True, withdrawal_source_ref="review"), 2),
    ):
        pending = evaluate_efficiency([dict(child, **patch), parent], dict(closed=True))
        assert pending["dft_core_hours_per_valid"] is None
        assert pending["pending_costs"]["dft_core_hours"]["sum"] == 2
        assert pending["costs"]["dft_core_hours"]["sum"] == 6
        recovery, = pending["recoveries"]
        assert recovery["retry_core_hours"] == final
        assert recovery["retry_core_hours_bounds"] == [2, final]
        assert recovery["avoided_core_hours"] is None
    restored = evaluate_efficiency([parent, child, deepcopy(child)], dict(closed=True))
    assert restored["dft_core_hours_per_valid"] == 6 and len(restored["recoveries"]) == 1


def test_pair_task_deduplication_and_matching_fields():
    origin = dict(pair_id="p", parent_id="clean", initial_hash="hash", metal="Cu", facet="111",
                  adsorbate="H", dft_settings_hash="PBE", acceptance_rule="intact", environment="cpu")
    plan = dict(origins=[origin], from_tasks=True, holdout_metals=["Cu"], closed=True)
    task = dict(TASK, **origin, arm="A")
    result = evaluate_pairs(plan, [task, deepcopy(task)])
    assert result["comparisons"][0]["arm_summary"]["A"]["dft_core_hours_bounds"] == [1, 1]
    for patch in (dict(accepted=1), dict(attempt=1.0), dict(preview=1), dict(result_id=" ")):
        for pair in permutations([task, dict(task, **patch)]):
            with pytest.raises(ValueError):
                evaluate_pairs(plan, pair)
    for field in ("parent_id", "initial_hash", "pair_id"):
        with pytest.raises(ValueError):
            evaluate_pairs(dict(plan, origins=[dict(origin, **{field: " "})]), [task])
    missing = dict(task, dft_core_hours=None)
    screen = dict(pair_id="p", arm="A", observed_core_hours=1)
    bound = dict(plan, runs=[screen])
    with pytest.raises(ValueError, match="unbound_paired_task_evidence"):
        evaluate_pairs(bound, [missing])
    observed = evaluate_pairs(bound, [dict(missing, observed_core_hours=1)])
    assert observed["comparisons"][0]["arm_summary"]["A"]["dft_core_hours_bounds"] == [1, None]
    with pytest.raises(ValueError, match="unbound_paired_task_evidence"):
        evaluate_pairs(dict(plan, runs=[dict(origin, arm="A", dft_core_hours_lower=9)]), [])


def test_traceability_and_cost_ledgers_survive_reordering():
    task = dict(TASK, job_id=3, initial_hash="a", artifact_hash="b", dft_settings_hash="c", model_version="v",
                phase="single", queue_episodes=[dict(episode_id="a", queued_s=1, started_s=2)])
    second = dict(task, system_id="other", task_id="child", job_id=4, phase="retry", result_id="another")
    for key, value in (("artifact_hash", " "), ("initial_hash", True), ("model_version", False)):
        partial = dict(second, **{key: value})
        result = evaluate_efficiency([task, partial], {"closed": True})
        assert result == evaluate_efficiency([partial, task, deepcopy(partial)], {"closed": True})
        assert result["traceability"] == {"complete": 1, "total": 2, "rate": 0.5}
        assert result["dft_core_hours_per_valid"] == 1


@pytest.mark.parametrize(("field", "value"), [
    ("artifact_hash", " Unknown "), ("dft_settings_hash", "?"), ("initial_hash", "<NA>"),
    ("model_version", "N/A"), ("job_id", "(null)"), ("result_id", "none"),
])
def test_placeholder_does_not_trace_or_reject_an_accepted_result(field, value):
    task = dict(TASK, job_id=3, initial_hash="a", artifact_hash="b", dft_settings_hash="c", model_version="v")
    result = evaluate_efficiency([dict(task, **{field: value})], {"closed": True})
    assert result["traceability"] == {"complete": 0, "total": 1, "rate": 0}
    assert result["unique_valid"] == 1 and result["P_first"]["yes"] == 1


@pytest.mark.parametrize(("change", "complete"), [
    ({}, 1), ({"initial_hash": None}, 0), ({"artifact_hash": "other"}, 0), ({"job_id": None}, 0),
])
def test_repeated_result_needs_consistent_provenance_across_deliveries(change, complete):
    task = dict(TASK, job_id=3, initial_hash="a", artifact_hash="b", dft_settings_hash="c", model_version="Na")
    second = dict(task, system_id="other", task_id="child", job_id="4")
    for rows in permutations([task, dict(second, **change)]):
        result = evaluate_efficiency(rows, {"closed": True})
        assert result["traceability"] == {"complete": complete, "total": 1, "rate": complete}
        assert result["unique_valid"] == 1 and result["dft_core_hours_per_valid"] == 2


def test_queue_replay_order_and_invalid_duplicates():
    first = dict(episode_id=0, queued_s=0, started_s=2)
    second = dict(episode_id=1, queued_s=4, cancelled_s=8)
    a = dict(TASK, queue_episodes=[first, second])
    b = dict(TASK, queue_episodes=[second, first, first])
    for rows in ([a, b], [b, a]):
        result = evaluate_efficiency(rows, {"closed": True})
        assert result["queue_s_bounds"] == [6, 6]
        assert result["queue_history"][0]["episodes"] == [first, second]
        assert result["costs"]["dft_core_hours"]["sum"] == 1
    with pytest.raises(ValueError, match="queue_count"):
        evaluate_efficiency([dict(TASK, queue_episodes=[first], queue_count=True)], {})
    with pytest.raises(ValueError, match="ambiguous_fault_identity"):
        evaluate_efficiency([], dict(repairs=[dict(REPAIR, fault_id=1), dict(REPAIR, fault_id="1", attempt=2)]))


def test_direct_comparison_cannot_finalize_a_running_scheduler_observation():
    origin = dict(pair_id="p", parent_id="clean", initial_hash="hash", metal="Cu", facet="111",
                  adsorbate="H", dft_settings_hash="PBE", acceptance_rule="intact", environment="cpu")
    a = dict(origin, arm="A", accepted=True, dft_core_hours=2, result_id="a")
    b = dict(a, arm="B", result_id="b")

    def review(state):
        runs = [a, dict(b, scheduler_state=state)]
        result = evaluate_pairs(dict(origins=[origin], holdout_metals=["Cu"], runs=runs))
        assert result["causal_savings"] is None
        return result["comparisons"][0]["arm_summary"]["B"]

    for state in ("running", "SUBMISSION_UNCERTAIN"):
        pending = review(state)
        assert pending["acceptance"]["pending"] == 1 and pending["dft_core_hours_bounds"] == [2, None]
    assert review("FAILED")["acceptance"]["final_rate"] == 0
    assert review("COMPLETED")["acceptance"]["final_rate"] == 1
    del b["result_id"]
    unknown_id = review("COMPLETED")
    assert unknown_id["unique_valid"] is None
    assert all(type(n) is int for n in unknown_id["roster_unique_valid_bounds"])
    assert unknown_id["roster_unique_valid_bounds"] == [1, 1]
    assert evaluate_efficiency([dict(TASK, state="cancelled by 123")], dict(closed=True))["unique_valid"] == 0


def test_fractional_allocation_requires_consistent_pre_attribution_evidence():
    receipt = dict(JobId="77_4", JobIdRaw="101", WorkDir="/fixture", target="lab", SLUID="epoch",
                   JobState="COMPLETED", ElapsedRaw=3600, AllocCPUS=4, observed_s=1)
    a = dict(system_id="a", attempt=1, job_id="77_4", engine="vasp", scheduler_receipt=receipt,
             remote_workdir="/fixture", allocation_share=dict(fraction=0.25, source_ref="shares"))
    b = dict(a, system_id="b", allocation_share=dict(fraction=0.75, source_ref="shares"))
    for rows in ([a, b, a], [b, a, b]):
        assert evaluate_efficiency(rows, {})["costs"]["dft_core_hours"]["sum"] == 4
    for patch in (dict(dft_core_hours_lower=True), dict(scheduler_receipt=dict(receipt, observed_s=True)),
                  dict(scheduler_receipt=dict(receipt, target=True)), dict(scheduler_receipt=dict(receipt, hardware=1)),
                  dict(scheduler_receipt=dict(receipt, source_ref=" ")),
                  dict(scheduler_receipt=dict(receipt, JobIdRaw="102"))):
        for pair in permutations((a, dict(b, **patch))):
            with pytest.raises(ValueError):
                evaluate_efficiency(pair, {})
    assert evaluate_efficiency([a], {})["costs"]["dft_core_hours"]["sum"] == 1
    for bad in (True, -1, 5):
        with pytest.raises(ValueError):
            evaluate_efficiency([dict(a, observed_core_hours=bad)], {})
    # A 25% slice of a partial allocation keeps its greatest measured
    # lower bound, without counting either of its two representations twice.
    partial = dict(a, observed_core_hours=3, dft_core_hours_lower=2,
                   scheduler_receipt=dict(receipt, JobState="RUNNING", ElapsedRaw=None))
    costs = evaluate_efficiency([partial], dict(closed=True, focus_system_ids=["a"]))
    assert costs["focused_attempts"]["a"]["cost_bounds"]["dft_core_hours"] == [0.75, None]


def test_intact_target_counts_only_the_matching_endpoint_not_the_dissociated_branch():
    def endpoint(changed):
        return dict(
            original_species_status="changed" if changed else "declared_checks_passed",
            retain_original_label=not changed,
            original_species_metric_eligible=not changed,
            project_original_species_metric_eligible=not changed,
            endpoint_identity=dict(
                classification="dissociation" if changed else "intact",
                changes=["dissociation"] if changed else [], evidence_gaps=[],
                geometry_blockers=["chemical_bond_changed:2:3"] if changed else [],
                original_species_status="changed" if changed else "declared_checks_passed",
                retain_original_label=not changed,
            ),
        )

    # Both attempts delivered converged energies. The second broke the N-O bond.
    intact = dict(TASK, intact_target=True, **endpoint(False))
    other = dict(TASK, intact_target=True, task_id="split", system_id="second", result_id="other")

    def check(**evidence):
        return evaluate_efficiency([intact, {**other, **evidence}], {"closed": True})

    for conflict in (endpoint(True), dict(endpoint(True), identity_retained=True),
                     dict(endpoint(False), identity_retained=False),
                     dict(identity_retained=True, scientific_assessment=endpoint(True))):
        report = check(**conflict)
        assert report["unique_valid"] == 1 and report["pending_outcomes"] == 0
        assert report["dft_core_hours_per_valid"] == 2
        assert report["P_first"]["final_rate"] == 0.5
    for gap in ({}, dict(original_species_status="not_evaluated", identity_retained=True),
                dict(endpoint(False), project_original_species_metric_eligible=False)):
        report = check(**gap)
        assert report["unique_valid"] == 1 and report["pending_outcomes"] == 1
        assert report["P_first"]["final_rate"] is None
    assert check(identity_retained=True)["unique_valid"] == 2
    assert check(intact_target=False, **endpoint(True))["unique_valid"] == 2
