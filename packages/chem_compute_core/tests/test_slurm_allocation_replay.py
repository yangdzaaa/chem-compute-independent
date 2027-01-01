"""Allocation-level evidence, isolated launch scripts and failed Slurm jobs."""

import os
import subprocess

import pytest
import test_vasp_submission
from _mcp_router_helpers import load_mcp_module

submission_case = test_vasp_submission.submission_case


@pytest.mark.skipif(os.name != "posix", reason="Generated Bash program")
@pytest.mark.parametrize("whole_node", [False, True])
def test_mpi_allocation_consistency_and_failed_stack_setup(submission_case, tmp_path, monkeypatch, whole_node):
    module, args, directory, _ = submission_case
    node = dict(node="n", cpus=64, state="idle", eligible_partitions=["short"])
    receipt = dict(node_status={"status": "completed"}, queue={"status": "completed"})
    monkeypatch.setattr(module.vasp, "collect_vasp_scheduler_snapshot", lambda *a: ([node], [], receipt))
    if whole_node:
        args["resources"].pop("ntasks")
        args["resources"].update(whole_node=True, max_ntasks=64)
    else:
        args["resources"]["ntasks"] = 64
    inherited = module.submit_vasp_job(args)
    plan = module.submit_vasp_job(dict(args, stack_limit="4096"))
    assert plan["status"] == "planned", plan["blockers"]
    assert plan["resource_plan_sha256"] != inherited["resource_plan_sha256"]
    assert plan["script_sha256"] != inherited["script_sha256"]
    assert "ulimit -S -s" not in inherited["slurm_script"]
    tools = tmp_path / "bin"
    tools.mkdir()
    for name, script in {
        "vasp_std": "exit 0",
        "srun": 'if [ "$1" != --version ]; then echo "running $SLURM_NTASKS mpi-ranks" > OUTCAR; fi',
    }.items():
        path = tools / name
        path.write_text("#!/bin/sh\n" + script + "\n")
        path.chmod(0o755)

    def launch(n, *, fail_limit=False):
        env = dict(os.environ, PATH=str(tools) + ":" + os.environ["PATH"],
                   SLURM_CPUS_ON_NODE=str(n), SLURM_NTASKS="1" if whole_node else str(n))
        prefix = "ulimit() { return 1; }\n" if fail_limit else ""
        return subprocess.run(["bash", "-c", prefix + plan["slurm_script"]], env=env, cwd=directory,
                              text=True, capture_output=True, timeout=10)

    failed = launch(64, fail_limit=True)
    assert failed.returncode == 97 and "vasp_stack_limit_failed" in failed.stderr
    invalid = launch(65 if whole_node else 1)
    assert invalid.returncode == 97 and "vasp_mpi_rank_mismatch" in invalid.stderr
    assert not (directory / "OUTCAR").exists()
    ok = launch(64)
    assert ok.returncode == 0, ok.stderr
    assert "ntasks=64" in ok.stderr and "stack_kib=4096" in ok.stderr
    assert (directory / "OUTCAR").read_text().strip() == "running 64 mpi-ranks"


def diagnose(directory, job_id, *, state="FAILED", **faults):
    reader = load_mcp_module("quantum_failure_diagnosis")

    def local(**kw):
        response = subprocess.run(["sh", "-c", kw["remote_command"]], check=True, text=True,
                                  capture_output=True, timeout=10)
        return {**dict(status="completed", exit_code=0, stdout=response.stdout), **faults}

    return reader.quantum_failure_diagnosis(
        engine="vasp", remote_root=str(directory.parent), arguments={"remote_workdir": str(directory)},
        observation={"jobs": [dict(status="failed", job_id=job_id, terminal_confirmed=True, raw_state=state,
                                   source_kind="remote", exit_code="127:0", workdir=str(directory))]},
        run_remote=local,
    )


@pytest.mark.parametrize("first", [9, 11])
def test_scheduler_oom_preserves_signals_and_does_not_offer_segv_retry(tmp_path, first):
    from chem_compute_ops.workbench_result_notes import safe_failure_diagnosis

    (tmp_path / "slurm-13.out").write_text(
        f"vasp.6.2\n entering main loop\nKILLED BY SIGNAL: {first}\nKILLED BY SIGNAL: 9\n"
    )
    issue = diagnose(tmp_path, "13", state="OUT_OF_MEMORY")
    assert issue["failure_class"] == "scheduler_out_of_memory"
    assert issue["first_observed_signal"] == first and issue["failure_domain"] == "resource"
    assert issue["phase"] == "unknown" and "recovery" not in issue
    saved = safe_failure_diagnosis(issue, job_ids=["13"])
    assert saved["failure_class"] == "scheduler_out_of_memory" and "9" in saved["signal_counts"]
    assert not issue["root_cause_confirmed"] and not issue["retry_performed"]


def test_exit_after_main_loop_keeps_bound_outcar_iteration(tmp_path):
    reader = load_mcp_module("quantum_failure_diagnosis")
    (tmp_path / "slurm-13.out").write_text("vasp.6.2\n entering main loop\nKILLED BY SIGNAL: 11\n")
    issue = diagnose(tmp_path, "13")
    assert issue["failure_class"] == "vasp_segmentation_fault" and issue["phase"] == "unknown"
    workdir = str(tmp_path)
    task = dict(workdir=workdir, resolved_workdir=workdir, path_status="observed",
                outcar_tail="vasp.6.2\n--- Iteration    1(  1) ---\n")
    job = dict(WorkDir=workdir, JobId="13", JobState="FAILED")
    snapshot = dict(jobs={"lookup_by_job": {"13": job}}, progress=[task])
    delegated = dict(scheduler_observation={"jobs": [dict(job_id="13", status="failed", workdir=workdir)]},
                     monitor_snapshot=dict(result=snapshot), failure_diagnosis=issue)
    row, = reader.vasp_launch_evidence(delegated)
    assert row["electronic_step_observed"] is True and row["phase"] == "failed_after_iterations"
    task["resolved_workdir"] = "/other"
    row, = reader.vasp_launch_evidence(delegated)
    assert row["electronic_step_observed"] is None and row["phase"] == "failure_phase_unknown"


def test_job_log_does_not_inherit_segv_from_old_generic_stderr(tmp_path):
    (tmp_path / "stderr").write_text("KILLED BY SIGNAL: 11 (Segmentation fault)\n")
    (tmp_path / "slurm-99.out").write_text("KILLED BY SIGNAL: 9\n" * 64)
    issue = diagnose(tmp_path, "99")
    assert issue["signal_counts"] == {"9": 64}
    assert issue["failure_class"] == "signal_9"
    assert "recovery" not in issue
    for flag in ("timed_out", "stdout_truncated"):
        assert "signal_counts" not in diagnose(tmp_path, "99", **{flag: True})


def test_four_job_replay_never_infers_cause_from_exit_code(tmp_path):
    from chem_compute_ops.workbench_result_notes import safe_failure_diagnosis

    overview = load_mcp_module("project_status_overview")
    records = load_mcp_module("project_status_overview_records")
    rows = []
    for job_id, segv in [("46566", 8), ("46567", 16), ("46574", 8), ("46575", 16), ("99", 0)]:
        directory = tmp_path / job_id
        directory.mkdir()
        (directory / f"slurm-{job_id}.out").write_text(
            "vasp.6.2.1\nrunning 64 mpi-ranks\neach image running on 8 cores\nDAV: 1 -20\n"
            + "KILLED BY SIGNAL: 11\n" * segv + "KILLED BY SIGNAL: 9\n" * (64 - segv)
        )
        issue = diagnose(directory, job_id)
        assert issue["signal_counts"].get("11", 0) == segv
        assert issue["signal_counts"]["9"] == 64 - segv
        assert issue["signal_scan_complete"] and issue["phase"] == "electronic"
        fingerprint = issue["startup"]["fingerprint"]
        assert fingerprint["ranks_per_image"] == "8" and fingerprint["ranks"] == "64"
        assert "NPAR" not in fingerprint and "node" not in fingerprint
        assert not issue["root_cause_confirmed"] and not issue["retry_performed"]
        assert ("recovery" in issue) == bool(segv)
        record = dict(failure_diagnosis=safe_failure_diagnosis(issue, job_ids=[job_id]),
                      last_observation=dict(job_ids=[job_id]))
        rows.append(dict(job_id=job_id, target="offline", status="failed",
                         recorded_evidence=records.record_context(record, job_id, "vasp")))
    group, = overview._repeated_signals(rows)
    assert {j["job_id"] for j in group["jobs"]} == {"46566", "46567", "46574", "46575"}
    assert not group["cross_node"] and not group["root_cause_confirmed"]


def test_queue_to_allocated_cost_through_stdio(tmp_path):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from test_slurm_partition_matching import domain_call

    project = "chem-real-compute-orchestration"
    query = skill_example(project, "remote_slurm_queue", case="verify_directory")
    query["arguments"].update(fixture_stdout=(
        "__CHEM_QUEUE_UTC__2026-04-05T11:20:00\n"
        "123_0|new|job|owner|PENDING|0:00|1|Resources|/project/./run_a|none|submitted:2026-04-05T11:00:00\n"
        "123_1|old|job|owner|RUNNING|30:00|1|n|/project/run_b/.|none"
    ))
    tool = "chem_compute_campaign_evidence_matrix"

    def attempt(i, state, valid, cpus, gpus, elapsed):
        path = f"/project/run_{i}"
        return dict(system_id=str(i), engine="vasp", attempt=1, job_id=str(i), remote_workdir=path,
                    submitted=True, scheduler_receipt=dict(
                        JobId=str(i), WorkDir=path, JobState=state, AllocCPUS=cpus,
                        AllocTRES=f"cpu={cpus},gres/gpu={gpus}", ElapsedRaw=elapsed),
                    **(dict(accepted=valid, result_id=str(i)) if valid is not None else {}))

    with start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "", "CHEM_COMPUTE_COMMAND_SSH": str(tmp_path / "disabled"),
    }) as proc:
        initialize_mcp(proc)
        response = domain_call(proc, query, 2)
        assert response["completeness"] == "complete"
        summary = response["expected_job_summary"]
        assert summary["pending"] == summary["running"] == 1
        assert summary["open_wait_unknown"] == 0
        assert summary["observed_at"] == "2026-04-05T11:20:00+00:00"
        assert summary["open_wait_s"] == 1200
        rows = [attempt(11, "COMPLETED", True, 64, 2, 1800), attempt(12, "FAILED", False, 8, 1, 3600)]

        def report(tasks, seq):
            result = call_mcp_tool(proc, tool, dict(tasks=tasks, efficiency=dict(closed=True)), seq)
            assert result["status"] == "ok", result
            return result["efficiency"]

        closed = report(rows, 4)
        assert closed["unique_valid"] == 1 and closed["dft_core_hours_per_valid"] == 40
        assert closed["costs"]["gpu_hours"]["sum"] == 2
        assert report(rows[1:], 5)["dft_core_hours_per_valid"] is None
        running = attempt(13, "RUNNING", None, 16, 1, 1800)
        pending = dict(system_id="a", attempt=1, state="PENDING", submitted=True,
                       queue_episodes=[dict(episode_id=1, queued_s=0, observed_s=summary["open_wait_s"])])
        partial = report([*rows, running, pending], 6)
        assert partial["pending_costs"]["dft_core_hours"]["sum"] == 8
        assert partial["pending_costs"]["gpu_hours"]["sum"] == 0.5
        assert partial["observations"]["open_wait_s"]["sum"] == summary["open_wait_s"]
        assert partial["dft_core_hours_per_valid"] is None

        # A repaired launch succeeds on a second allocation. Neither the
        # retry nor a pre-existing result belongs in the first-dispatch rate.
        failed = dict(rows[1], failure_domain="cluster_environment",
                      failure_codes=["vasp_dynamic_library_missing"])
        queued = attempt(14, "PENDING", None, 16, 0, 0)
        prior = dict(system_id="previous", attempt=1, submitted=False, state="COMPLETED",
                     accepted=True, result_id="previous-result")
        mixed = [failed, running, queued, prior, dict(prior)]
        retry = dict(attempt(15, "COMPLETED", None, 8, 1, 900), system_id=failed["system_id"], attempt=2)
        unreviewed = report([*mixed, retry], 7)
        assert unreviewed["unique_valid"] == 1 and unreviewed["pending_outcomes"] == 3
        for seq, phase in enumerate(("COMPLETING", "SUSPENDED", "STAGE_OUT", "SIGNALING"), 8):
            reviewed = dict(retry, state=phase, accepted=True, result_id="repaired")
            result = report([*mixed, reviewed], seq)
            received = result["first_scheduler_acceptance"]
            scientific = result["first_scientific_acceptance"]
            assert received["yes"] == received["n"] == 3
            assert (scientific["n"], scientific["yes"], scientific["pending"]) == (3, 0, 2)
            assert scientific["final_rate"] is None
            assert result["unique_valid"] == 2 and result["pending_outcomes"] == 2
            assert result["states"] == {"FAILED": 1, "RUNNING": 1, "PENDING": 1, "COMPLETED": 2}

        # Same scheduler state and elapsed seconds: only one of these two
        # running jobs has actually shown calculation steps.
        def observed(row, steps, collection=None):
            job, path = row["job_id"], row["remote_workdir"]
            observation = dict(job_ids=[job], scheduler_identity_verified=True,
                               progress={"ionic_steps": steps} if steps else {})
            record = dict(task_id="task-" + job, job_ids=[job], last_observation=observation,
                          context=dict(engine="vasp", remote_workdir=path))
            result = dict(row, task_record=record)
            if collection:
                result["collection_receipt"] = dict(
                    task_id=record["task_id"], status=collection, collect_executed=True,
                    integrity_passed=True, transfer_summary=dict(
                        scope="verified_payload_this_call", remote_workdir=path, job_id=job, transferred_bytes=127,
                    ),
                )
            return result

        computing = observed(attempt(16, "RUNNING", None, 16, 1, 1800), 2)
        collected = observed(attempt(17, "COMPLETED", None, 16, 1, 1800), 3, "partial")
        batch = [observed(queued, 0), observed(running, 0), failed, computing, collected,
                 observed(rows[0], 4, "collected"), observed(reviewed, 6, "collected"), dict(computing)]
        result = report(batch, 12)
        assert result["first_scheduler_acceptance"]["yes"] == 6
        assert result["first_dispatch_evidence"] == {
            "n": 6, "vasp_iteration_observed": 3, "collected": 1, "partial_collection_only": 1,
        }
        assert result["P_first"]["yes"] == 1 and result["P_first"]["pending"] == 4
        assert result["P_first"]["final_rate"] is None and result["unique_valid"] == 2
        computing["task_record"]["last_observation"]["job_ids"] = ["99"]
        assert report(batch, 13)["first_dispatch_evidence"]["vasp_iteration_observed"] == 2
