"""Cost replay must not borrow accounting from a different scheduler attempt."""

from _mcp_test_helpers import skill_example
from test_bridge_replay import matrix


def test_cost_focus_checks_project_attempt_against_scheduler():
    request = skill_example("chem-reaction-kinetics", "chem_compute_campaign_evidence_matrix", case="kinetic-cost-focus")
    task = request["tasks"][0]
    identity = dict(job_id="12", workdir=task["remote_workdir"], submit_time="2026-01-01T12:00:00",
                    start_time="2026-01-01T13:00:00.123", submit_time_clock="UTC", restarts="0")
    task.update(task_record=dict(task_id="path", job_ids=["12"], scheduler_identity=identity))

    def assess(**fields):
        task["scheduler_receipt"] = dict(JobId="12", WorkDir=task["remote_workdir"],
                                         AllocCPUS=20, ElapsedRaw=7200, **fields)
        return matrix(**request)

    def bounds(result):
        return result["efficiency"]["focused_attempts"]["hop"]["cost_bounds"]["dft_core_hours"]

    for source in (
        {}, dict(RestartCnt=0), dict(Restarts="00", SubmitTime="2026-01-01T12:00:00.456"),
        dict(Submit="2026-01-01T20:00:00+08:00", Start="2026-01-01T13:00:00Z"),
        dict(StartTime="Unknown", Restarts="4294967294"),
    ):
        assert bounds(assess(JobState="TIMEOUT", **source)) == [40, 40]
    for source in (
        dict(Restarts=1), dict(RestartCnt="1"), dict(restarts="1"), dict(SubmitTime="2026-01-01T12:01:00"),
        dict(StartTime="2026-01-01T13:00:00.124"),
        dict(Submit="2026-01-01T20:00:01+08:00"), dict(Start="2026-01-01T14:00:00Z"),
    ):
        failed = assess(JobState="TIMEOUT", **source)
        assert failed["reason"] == "scheduler_receipt_mismatch" and "efficiency" not in failed
    forecast = assess(JobState="PENDING", StartTime="2026-01-01T15:00:00")
    assert bounds(forecast) == [0, None]


def test_analyzed_files_do_not_turn_a_cancelled_job_into_a_success():
    request = skill_example("chem-reaction-kinetics", "chem_compute_campaign_evidence_matrix", case="kinetic-cost-focus")
    task = request["tasks"][0]
    record = dict(task_id="hop", job_ids=["12"], scheduler_terminal_confirmed=True, lifecycle_stage="collected",
                  scheduler_failure_stage="cancelled", output_origin="collected")
    task.update(task_record=record, result_id="claimed", accepted=True)
    job = task["scheduler_receipt"]
    job["allocation_segments"].append(dict(
        segment_id="last", start_s=900, end_s=1800, AllocCPUS=8, AllocTRES="gres/gpu=1",
    ))
    job["allocation_segments_complete"] = True
    assert matrix(**request)["reason"] == "receipt_outcome_conflict"
    job["JobState"] = "CANCELLED"
    task["accepted"] = False
    costs = matrix(**request)["efficiency"]
    assert costs["unique_valid"] == 0
    assert costs["focused_attempts"]["hop"]["cost_bounds"]["dft_core_hours"] == [3, 3]
    # A cancellation request alone does not contradict a later completion.
    record.pop("scheduler_failure_stage")
    record.update(operation_results={"cancel": {"status": "cancel_requested"}})
    job["JobState"] = "COMPLETED"
    task["accepted"] = True
    assert matrix(**request)["efficiency"]["unique_valid"] == 1
    record.pop("operation_results")
    record.update(lifecycle_stage="cancelled")
    assert matrix(**request)["reason"] == "receipt_outcome_conflict"
    record.update(lifecycle_stage="completed")
    assert matrix(**request)["efficiency"]["unique_valid"] == 1
