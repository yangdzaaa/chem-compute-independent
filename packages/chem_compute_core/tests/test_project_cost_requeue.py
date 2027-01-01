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


def test_project_geometry_retry_cost_is_not_a_final_charge_until_exit(tmp_path, monkeypatch):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
    from chem_compute_ops.project_recovery import geometry_recovery_report
    from chem_compute_ops.project_task_store import latest_task, save_task_event

    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(root))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    monkeypatch.delenv("CHEM_COMPUTE_TASK_AUTHORITY_DSN", raising=False)
    args = dict(project_root=str(root), engine="vasp", backend="remote", target="fixture",
                remote_root="/calc", remote_workdir="/calc/same", task_id="parent")
    old, new = "a" * 64, "b" * 64
    before, after = ({"POSCAR": {"sha256": h, "bytes": 10}} for h in (old, new))
    save_task_event(args, action="submit", result=dict(status="submitted", job_id="11", input_identity=before))
    report = geometry_recovery_report(args, {"POSCAR": old}, new, after, {}, readback=True)
    lineage = dict(parent_task_id="parent", parent_calculation_id=latest_task(args)["calculation_id"],
                   recovery_mode="final_geometry", recovery_report=report,
                   source_artifact=dict(name="CONTCAR", sha256=new),
                   parent_input_identity=before, child_input_identity=after)
    save_task_event(dict(args, task_id="child"), action="submit",
                    result=dict(status="submitted", job_id="12", input_identity=after, lineage=lineage))
    with start_mcp_server("compute") as process:
        initialize_mcp(process)
        parent, child = call_mcp_tool(process, "chem_compute_project_tasks", dict(
            project_root=str(root), task_ids=["parent", "child"], view="full",
        ), 2)["tasks"]
        job = dict(JobId="11", WorkDir="/calc/same", JobState="TIMEOUT", AllocCPUS=4, ElapsedRaw=900)
        retry = dict(job, JobId="12", JobState="RUNNING", AllocCPUS=8)
        rows = [dict(system_id="s", attempt=1, task_record=parent, scheduler_receipt=job),
                dict(system_id="s", attempt=2, task_record=child, scheduler_receipt=retry)]

        def run(i):
            return call_mcp_tool(process, "chem_compute_campaign_evidence_matrix", dict(
                tasks=rows, efficiency=dict(closed=True, focus_system_ids=["s"]),
            ), i)

        result = run(3)["efficiency"]
        recovery, = result["recoveries"]
        assert recovery["retry_core_hours"] is None and recovery["retry_core_hours_bounds"] == [2, None]
        assert recovery["checkpoint_reuse"] is None and recovery["avoided_core_hours"] is None
        focused = result["focused_attempts"]["s"]
        assert focused["states"] == {"TIMEOUT": 1, "RUNNING": 1}
        assert focused["cost_status"] == "partial" and focused["cost_bounds"]["dft_core_hours"] == [3, None]
        retry.update(JobId="11")
        assert run(4)["reason"] == "scheduler_receipt_mismatch"
        retry.update(JobId="12", JobState="COMPLETED")
        assert run(5)["efficiency"]["recoveries"][0]["retry_core_hours"] == 2
        job.pop("ElapsedRaw")
        partial = run(6)["efficiency"]["focused_attempts"]["s"]
        assert partial["cost_status"] == "partial" and partial["cost_bounds"]["dft_core_hours"] == [2, None]
        child["lineage"]["parent_calculation_id"] = "another"
        assert not run(7)["efficiency"]["recoveries"]

        # A restart conflict can preserve yesterday's terminal accounting
        # row on the task. Replaying that row cannot settle today's charge.
        child_args = dict(args, task_id="child")
        save_task_event(child_args, action="status", result=dict(
            status="completed", job_ids=["12"], scheduler_terminal_confirmed=True,
            scheduler_identity_verified=True, scheduler_states=["COMPLETED"],
            scheduler={"jobs": {"lookup_by_job": {"12": retry}}},
        ))
        save_task_event(child_args, action="status", result=dict(
            status="unknown", job_ids=["12"], submission_uncertain=True,
            blockers=["scheduler_restart_identity_mismatch"],
        ))
        query = dict(project_root=str(root), view="full", limit=1)
        first = call_mcp_tool(process, "chem_compute_project_tasks", query, 8)
        second = call_mcp_tool(process, "chem_compute_project_tasks", dict(query, cursor=first["next_cursor"]), 9)
        current = {r["task_id"]: r for r in first["tasks"] + second["tasks"]}
        assert current["child"]["last_observation_attempt"]["retained_previous"]
        retained = current["child"]["last_observation"]["scheduler"]["jobs"]["lookup_by_job"]["12"]
        assert retained["JobState"] == "COMPLETED"
        rows[1].update(task_record=current["child"], scheduler_receipt=retained)
        rows.append(dict(rows[1]))
        job["ElapsedRaw"] = 900
        result = run(10)["efficiency"]
        focused = result["focused_attempts"]["s"]
        assert focused["states"] == {"TIMEOUT": 1, "SUBMISSION_UNCERTAIN": 1}
        assert focused["cost_bounds"]["dft_core_hours"] == [3, None]
        assert result["recoveries"][0]["retry_core_hours_bounds"] == [2, None]
        rows.pop()
        rows[1].update(accepted=True, result_id="stale")
        assert run(11)["reason"] == "receipt_outcome_conflict"
