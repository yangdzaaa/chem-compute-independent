"""Job-specific MPI signal accounting and allocation-bound history."""

import json
import subprocess

import pytest
from _mcp_router_helpers import load_mcp_module


def diagnose(directory, job_id, *, transport_path=None, target=None):
    reader = load_mcp_module("quantum_failure_diagnosis")
    workdir = transport_path or str(directory)

    def local(**kw):
        import shlex

        script = kw["remote_command"]
        if transport_path:
            command = shlex.split(script)
            assert command[:2] == ["python3", "-c"] and command[3] == transport_path
            command[3] = str(directory)
            script = shlex.join(command)
        response = subprocess.run(["sh", "-c", script], check=True, text=True,
                                  capture_output=True, timeout=10)
        return dict(status="completed", exit_code=0, stdout=response.stdout)

    return reader.quantum_failure_diagnosis(
        engine="vasp", remote_root="/calc" if transport_path else str(directory.parent),
        arguments={"remote_workdir": workdir, "target": target},
        observation={"jobs": [dict(status="failed", job_id=job_id, terminal_confirmed=True, raw_state="FAILED",
                                   source_kind="remote", exit_code="127:0", workdir=workdir)]},
        run_remote=local,
    )


@pytest.mark.parametrize("padding", [0, 3000, 6000])
def test_signal_rank_dedup_and_first_phase_through_clipping(tmp_path, padding):
    from chem_compute_ops.workbench_result_notes import safe_failure_diagnosis

    (tmp_path / "slurm-7.out").write_text(
        "vasp.6.4.3\nCHEM_FP NPAR=4\nCHEM_FP compiler=private compiler name\n"
        "CHEM_FP library=libmpi.so /private/build\n"
        + "noise\n" * padding
        + "DAV: 1\n= RANK 0 PID 12 RUNNING AT n\n= KILLED BY SIGNAL: 11\n"
        "rank 0: KILLED BY SIGNAL: 11\n1 F= -2\n[1] KILLED BY SIGNAL: 9\n"
        + "noise\n" * padding
    )
    (tmp_path / "stderr").write_text("CHEM_START node=wrong launcher=old executable=old module=old\n")
    issue = diagnose(tmp_path, "7")
    assert issue["signal_counts"] == {"11": 1, "9": 1}
    assert issue["signal_count_unit"] == "ranks" and issue["signal_scan_complete"]
    assert issue["logs"][-1]["scan"]["counts"] == {"11": 2, "9": 1}
    assert issue["phase"] == "electronic" and issue["possible_mpi_cleanup"]
    assert "node" not in issue["startup"]
    saved = safe_failure_diagnosis(issue, job_ids=["7"])
    assert saved == safe_failure_diagnosis(saved, job_ids=["7"])
    assert not safe_failure_diagnosis(issue, job_ids=["8"])
    assert saved["scheduler_exit_code"] == "127:0"
    assert saved["signal_context"]["NPAR"] == "4"
    assert len(saved["signal_context"]["library_sha256"]) == 64
    assert "private" not in json.dumps(saved)


@pytest.mark.parametrize("log", [
    None, "vasp.6.4.3\n", "DAV: 1\nKILLED BY SIGNAL: 1",
    "DAV: 1\nrank 0 KILLED BY SIGNAL: 11\nrank 0 KILLED BY SIGNAL: 9\n",
    "DAV: 1\nKILLED BY SIGNAL: 11\nKILLED BY SIGNAL: 9",
    "DAV: 1\nKILLED BY SIGNAL: 9\nKILLED BY SIGNAL: 11\n",
])
def test_no_recovery_for_unbound_cut_conflicting_or_secondary_signal(tmp_path, log):
    (tmp_path / "stderr").write_text("KILLED BY SIGNAL: 11 (Segmentation fault)\n")
    if log is not None:
        (tmp_path / "slurm-7.out").write_text(log)
    issue = diagnose(tmp_path, "7")
    assert issue["scheduler_exit_code"] == "127:0" and "recovery" not in issue
    if not log or "11" not in log:
        assert "failure_class" not in issue and "signal_counts" not in issue
    elif log.startswith("DAV: 1\nKILLED BY SIGNAL: 9"):
        assert issue["first_observed_signal"] == 9 and not issue["possible_mpi_cleanup"]
    else:
        assert not issue["signal_scan_complete"]
        assert issue["signal_rank_conflict"] == ("rank" in log)


@pytest.mark.parametrize(("stage", "phase"), [
    ("vasp.6.4.3", "startup"),
    ("vasp.6.4.3\n entering main loop", "unknown"),
    ("DAV: 2\n 1 F= -5", "ionic"),
    (" 1 F= -5\n RMM: 1", "electronic"),
])
def test_latest_phase_before_first_signal_and_anonymous_counts(tmp_path, stage, phase):
    (tmp_path / "slurm-1.out").write_text(
        stage + "\nKILLED BY SIGNAL: 11\nDAV: 1\nrank 3 KILLED BY SIGNAL: 9\n"
    )
    issue = diagnose(tmp_path, "1")
    assert issue["phase"] == phase and issue["signal_count_unit"] == "mixed"
    assert bool(issue["recovery"]["incar_candidate"]) == (phase in {"startup", "electronic"})


@pytest.mark.parametrize("fault", ["rewrite", "timeout", "damaged", "wrong_source", "nonzero", "truncated"])
def test_clipped_signal_recheck_rejects_changed_file_and_recovers(tmp_path, fault):
    reader = load_mcp_module("quantum_failure_diagnosis")
    path = tmp_path / "slurm-77.out"
    path.write_text("DAV: 1\nKILLED BY SIGNAL: 11\n" + "noise\n" * 9000)
    calls = []

    def changed(**kwargs):
        calls.append(kwargs["tool_id"])
        if len(calls) == 2 and fault == "rewrite":
            path.write_text("DAV: 2\nKILLED BY SIGNAL: 9\n")
        response = subprocess.run(["sh", "-c", kwargs["remote_command"]], text=True,
                                  capture_output=True, timeout=10)
        result = dict(status="completed", exit_code=response.returncode, stdout=response.stdout)
        if len(calls) == 2 and fault != "rewrite":
            if fault == "timeout":
                raise TimeoutError
            if fault == "wrong_source":
                result["stdout"] = json.dumps(dict(json.loads(response.stdout), name="slurm-3.out"))
            elif fault == "damaged":
                result["stdout"] = response.stdout[:15]
            elif fault == "nonzero":
                result["exit_code"] = 2
            else:
                result["stdout_truncated"] = True
        return result

    job = dict(status="failed", job_id="77", terminal_confirmed=True, raw_state="FAILED",
               source_kind="remote", exit_code="127:0", workdir=str(tmp_path))
    issue = reader.quantum_failure_diagnosis(
        engine="vasp", remote_root=str(tmp_path.parent), arguments={"remote_workdir": str(tmp_path)},
        observation={"jobs": [job]}, run_remote=changed,
    )
    assert calls == ["vasp-failure-logs"] * 2
    assert not issue["signal_scan_complete"] and "recovery" not in issue
    assert issue["logs"][-1]["scan"]["counts"] == {"11": 1}
    fresh = diagnose(tmp_path, "77")
    assert fresh["signal_count_unit"] == "records" and fresh["signal_scan_complete"]
    assert fresh["signal_counts"] == ({"9": 1} if fault == "rewrite" else {"11": 1})


def test_multiple_launches_do_not_bind_a_recovery_to_an_earlier_exit(tmp_path):
    (tmp_path / "slurm-1.out").write_text(
        "vasp.6.2\nDAV: 1\nrank 2 KILLED BY SIGNAL: 11\n"
        "vasp.6.4\nDAV: 1\nrank 4 KILLED BY SIGNAL: 9\n"
    )
    issue = diagnose(tmp_path, "1")
    assert issue["signal_multiple_launches"] and not issue["signal_scan_complete"]
    assert not issue["possible_mpi_cleanup"] and issue["phase"] == "unknown"
    assert "recovery" not in issue


def test_identity_mismatch_prevents_probe_and_stale_launch_advice(tmp_path):
    reader = load_mcp_module("quantum_failure_diagnosis")
    record = load_mcp_module("project_status_overview_records")
    job = dict(status="failed", job_id="7", terminal_confirmed=True, source_kind="remote",
               workdir=str(tmp_path), target="alpha", raw_state="FAILED")
    for args in ({"target": "beta"}, {"job_ids": ["8"]}, {"job_ids": ["7", "8"]}):
        issue = reader.quantum_failure_diagnosis(
            engine="vasp", observation={"jobs": [job]}, arguments=dict(remote_workdir=str(tmp_path), **args),
            remote_root=str(tmp_path.parent), run_remote=lambda **kw: pytest.fail("unexpected read"),
        )
        assert issue["log_observation"] == "scheduler_identity_conflict"
    (tmp_path / "slurm-7.out").write_text("DAV: 1\nKILLED BY SIGNAL: 11\n")
    issue = diagnose(tmp_path, "7", target="alpha")
    for context in ({"target": "beta"}, {"remote_workdir": "/other"}):
        receipt = dict(last_observation={"job_ids": ["7"]}, context=context, failure_diagnosis=issue)
        assert "failure" not in record.record_context(receipt, "7", "vasp")
    delegated = dict(scheduler_observation={"jobs": [dict(job, workdir="/other")]}, failure_diagnosis=issue)
    assert reader.vasp_launch_evidence(delegated)[0]["electronic_step_observed"] is None


def test_group_requires_current_observed_signal_and_site_identity(tmp_path):
    from chem_compute_ops.workbench_result_notes import safe_failure_diagnosis

    overview = load_mcp_module("project_status_overview")
    records = load_mcp_module("project_status_overview_records")
    (tmp_path / "slurm-7.out").write_text("vasp.6.4.3\nDAV: 1\nKILLED BY SIGNAL: 11\n")
    raw = diagnose(tmp_path, "7")
    issue = safe_failure_diagnosis(raw, job_ids=["7"])
    record = dict(failure_diagnosis=issue, last_observation=dict(job_ids=["7"]))
    before = records.record_context(record, "7", "vasp")
    for wrong in (dict(raw, signal_source="stderr"), dict(raw, signal_source="slurm-8.out"), dict(raw, job_id="8")):
        assert "failure" not in records.record_context(dict(record, failure_diagnosis=wrong), "7", "vasp")
    first = dict(job_id="7", site="alpha", node="cn1", identity="matched", status="failed", recorded_evidence=before)
    other = dict(first, site="beta")
    group, = overview._repeated_signals([first, other, first])
    assert group["cross_node"] and len(group["jobs"]) == 2
    assert {row["target"] for row in group["jobs"]} == {"alpha", "beta"}
    assert not overview._repeated_signals([first, other, dict(first, allocation_epoch="other")])
    for fault in (dict(binding_change="job_id_reused"), dict(status="completed"), dict(identity="unknown"),
                  dict(workdir="/different"), dict(allocation_epoch="2099-03-04T12:00:00Z")):
        assert not overview._repeated_signals([first, dict(other, **fault)])
    for fault in (dict(signal_scan_complete=False), dict(phase="unknown"), dict(phase="ionic"),
                  dict(signal_context={"vasp_version": "5.4"}), dict(first_observed_signal=9)):
        evidence = dict(before, failure=dict(before["failure"], **fault))
        assert not overview._repeated_signals([first, dict(other, recorded_evidence=evidence)])


def test_failed_signal_survives_task_record_without_reusing_a_new_attempt(tmp_path, monkeypatch):
    from chem_compute_ops.project_task_store import latest_task, save_task_event

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    monkeypatch.setenv("CHEM_COMPUTE_EXECUTION_MODE", "assist")
    records = load_mcp_module("project_status_overview_records")
    args = dict(project_root=str(project), engine="vasp", backend="remote", task_id="sample",
                target="offline-fixture", remote_root="/calc", remote_workdir="/calc/1")
    (tmp_path / "slurm-1.out").write_text(
        "CHEM_FP compiler=compiler build marker\nvasp.6.4.3\nDAV: 1\nrank 2 KILLED BY SIGNAL: 11\n"
    )
    issue = diagnose(tmp_path, "1", transport_path=args["remote_workdir"], target=args["target"])
    save_task_event(args, action="status", result=dict(
        status="failed", job_ids=["1"], scheduler_states=["FAILED"], scheduler_terminal_confirmed=True,
        scheduler_identity_verified=True, details={"failure_diagnosis": issue},
    ))
    saved = latest_task(args)
    assert "compiler build marker" not in json.dumps(saved)
    failure = records.record_context(saved, "1", "vasp")["failure"]
    assert failure["signal_counts"] == {"11": 1} and failure["signal_count_unit"] == "ranks"
    assert failure["signal_context"]["vasp_version"] == "6.4.3"
    assert "failure" not in records.record_context(saved, "2", "vasp")


def test_failure_comparison_through_stdio(tmp_path):
    from _mcp_test_helpers import call_mcp_tool, skill_example
    from chem_compute_ops.workbench_result_notes import safe_failure_diagnosis
    from test_project_status_overview import _source_status_server

    records = []
    for i in range(3):
        job = str(i + 1)
        (tmp_path / f"slurm-{job}.out").write_text(
            f"CHEM_FP node=worker-{i}\nCHEM_FP NPAR={i % 2 + 1}\n"
            f"CHEM_FP input_sha256={str(i % 2) * 64}\nvasp.6.4.3\nDAV: 1\n"
            + "rank 0: KILLED BY SIGNAL: 11\n"
            + "".join(f"rank {rank}: KILLED BY SIGNAL: {11 if rank <= i else 9}\n" for rank in range(5))
        )
        raw = diagnose(tmp_path, job, transport_path=f"/calc/{job}", target="offline-fixture")
        issue = safe_failure_diagnosis(raw, job_ids=[job])
        records.append(dict(
            task_id=f"task-{job}", project_root=str(tmp_path), job_ids=[job],
            context=dict(engine="vasp", target="offline-fixture", remote_root="/calc", remote_workdir=f"/calc/{job}"),
            last_observation=dict(job_ids=[job], failure_diagnosis=issue),
        ))
    payload = dict(records=records, count=0, states={row["job_ids"][0]: "FAILED" for row in records})
    spec = tmp_path / "case.json"
    spec.write_text(json.dumps(payload))
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    tool = "chem_compute_project_status"
    args = skill_example("chem-real-compute-orchestration", tool, case="multi_engine_status")
    args.update(project_root=str(tmp_path), receipt_detail="full")
    process = _source_status_server(tmp_path, evidence)
    try:
        def discover(query):
            return call_mcp_tool(process, "chem_compute_list_tools", {"query": query, "detail": "index"}, next(ids))["tools"]

        ids = iter(range(10, 20))
        card, = discover("这几份挂掉的 VASP 是不是同一个问题")
        assert card["name"] == tool and card["call_with"] == "direct"
        assert "repeated_signals" in card["description"] and "task_ids" in card["description"]
        for query in ("这几个 VASP 作业失败的原因相同吗", "这批VASP故障的首发信号相同吗"):
            assert discover(query) == [card]
        for query in ("这几份 VASP 发票是不是同一个问题", "这几份挂掉的 TYPO 是不是同一个问题", "故障 VASP 未知字段"):
            assert not discover(query)
        result = call_mcp_tool(process, card["name"], args, 1)
        group, = result["repeated_signals"]
        assert result["counts"]["failed"] == 3
        assert group["cross_node"] and not group["root_cause_confirmed"]
        assert set(group["different_fields"]) == {"input_sha256", "node", "NPAR"}
        assert group["distinct_input_fingerprints"] == 2
        assert sorted(j["matching_input_fingerprint_jobs"] for j in group["jobs"]) == [1, 2, 2]
        assert {"compiler_sha256", "mpi_type", "stack_limit"} <= set(group["unknown_fields"])
        assert sorted(j["signal_counts"]["11"] for j in group["jobs"]) == [1, 2, 3]
        part = call_mcp_tool(process, tool, dict(args, limit=1), 2)
        preview, = part["repeated_signals"]
        assert preview["job_count"] == 3 and preview["jobs_not_shown"] == 2
        assert preview["different_fields"] == group["different_fields"]
        assert [item["job_id"] for item in preview["jobs"]] == [part["jobs"][0]["job_id"]]
        payload["states"]["2"] = "RUNNING"
        spec.write_text(json.dumps(payload))
        fresh = call_mcp_tool(process, tool, args, 3)
        assert {j["job_id"] for j in fresh["repeated_signals"][0]["jobs"]} == {"1", "3"}
        (tmp_path / "slurm-3.out").write_text(
            "entering main loop\nrank 0 KILLED BY SIGNAL: 9\nrank 1 KILLED BY SIGNAL: 11\n"
        )
        raw = diagnose(tmp_path, "3", transport_path="/calc/3", target="offline-fixture")
        records[2]["last_observation"]["failure_diagnosis"] = safe_failure_diagnosis(raw, job_ids=["3"])
        spec.write_text(json.dumps(payload))
        compare = call_mcp_tool(process, tool, args, 4)
        across, = compare["repeated_signals"]
        assert across["comparison_scope"] == "coobserved_sigsegv_sigkill"
        assert sorted(j["first_observed_signal"] for j in across["jobs"]) == [9, 11]
        assert {"phase", "vasp_version"} <= set(across["unknown_fields"])
    finally:
        process.communicate(timeout=10)


def test_mixed_signals_compare_fragments_without_upgrading_a_strict_group(tmp_path):
    from chem_compute_ops.workbench_result_notes import safe_failure_diagnosis

    records = load_mcp_module("project_status_overview_records")
    overview = load_mcp_module("project_status_overview")
    rows = []
    for job, prefix, signals in (
        ("1", "vasp.6.3\nDAV: 2", [11, 9, 9]),
        ("2", "vasp.6.3\nDAV: 1", [11, 11, 9]),
        ("3", "entering main loop", [9, 11]),
        ("4", "vasp.6.4\nentering main loop", [9, 11, 9]),
        ("5", "vasp.6.3\nDAV: 1", [9, 9]),
    ):
        text = prefix + "\n" + "".join(
            f"rank {rank} KILLED BY SIGNAL: {signal}\n" for rank, signal in enumerate(signals)
        )
        if job == "3":
            text += "rank 2 KILLED BY SIGNAL: 1"
        (tmp_path / f"slurm-{job}.out").write_text(text)
        saved = safe_failure_diagnosis(diagnose(tmp_path, job), job_ids=[job])
        record = dict(last_observation=dict(job_ids=[job], failure_diagnosis=saved))
        rows.append(dict(job_id=job, status="failed", recorded_evidence=records.record_context(record, job, "vasp")))
    strict, comparison = overview._repeated_signals(rows)
    assert strict["comparison_scope"] == "same_phase_and_first_signal"
    assert [j["job_id"] for j in strict["jobs"]] == ["1", "2"]
    assert comparison["comparison_scope"] == "coobserved_sigsegv_sigkill"
    assert {j["job_id"] for j in comparison["jobs"]} == {"1", "2", "3", "4"}
    assert comparison["first_observed_signal"] is None and comparison["phase"] is None
    assert {"phase", "vasp_version"} <= set(comparison["unknown_fields"])
    assert {"first_observed_signal", "vasp_version"} <= set(comparison["different_fields"])
    assert comparison["incomplete_scan_count"] == 1 and not comparison["root_cause_confirmed"]
    fragments, = overview._repeated_signals(rows[2:])
    assert fragments["job_count"] == 2 and fragments["comparison_scope"] == "coobserved_sigsegv_sigkill"
    assert all(j["phase"] == "unknown" and j["main_loop_observed"] for j in fragments["jobs"])
    assert not fragments["jobs"][0]["signal_scan_complete"]
    assert all(j["first_observed_signal"] == 9 for j in fragments["jobs"])


@pytest.mark.parametrize(("padding", "label"), [(0, "PID"), (0, "pid"), (9000, "Pid")])
def test_same_rank_different_pids_do_not_confirm_one_process(tmp_path, padding, label):
    path = tmp_path / "slurm-7.out"
    log = (
        "vasp.6.4\nDAV: 1\n" + "noise\n" * padding
        + f"= RANK 3 {label} 123 RUNNING AT n\n= KILLED BY SIGNAL: 11\n"
        "rank 3 PID 456 KILLED BY SIGNAL: 11\nrank 4 KILLED BY SIGNAL: 9\n"
    )
    path.write_text(log)
    issue = diagnose(tmp_path, "7")
    assert issue["signal_rank_conflict"] and not issue["signal_scan_complete"]
    assert "recovery" not in issue and not issue["possible_mpi_cleanup"]
    path.write_text(log.replace("PID 456", "PID 123"))
    good = diagnose(tmp_path, "7")
    assert good["signal_counts"] == {"11": 1, "9": 1}
    assert good["signal_scan_complete"] and good["possible_mpi_cleanup"]


@pytest.mark.parametrize("prior", [
    "CHEM_START node=x launcher=old executable=old module=old\n",
    "vasp.6.2\n",
    "vasp.6.2\n entering main loop\n",
])
def test_duplicate_startup_does_not_bind_previous_input_to_later_signal(tmp_path, prior):
    current = "CHEM_START node=y launcher=new executable=new module=new\nvasp.6.4\n entering main loop\nDAV: 1\n"
    path = tmp_path / "slurm-7.out"
    path.write_text(prior + current + "rank 3 KILLED BY SIGNAL: 11\n")
    issue = diagnose(tmp_path, "7")
    assert issue["signal_multiple_launches"] and not issue["signal_scan_complete"]
    assert issue["phase"] == "unknown" and "recovery" not in issue
    path.write_text(current + "rank 3 KILLED BY SIGNAL: 11\n")
    assert diagnose(tmp_path, "7")["signal_scan_complete"]


def test_reused_job_with_unknown_start_still_checks_submission_time(tmp_path):
    overview = load_mcp_module("project_status_overview")
    records = load_mcp_module("project_status_overview_records")
    (tmp_path / "slurm-7.out").write_text("vasp.6.4\nDAV: 1\nrank 3 KILLED BY SIGNAL: 11\n")
    record = dict(failure_diagnosis=diagnose(tmp_path, "7"), last_observation=dict(job_ids=["7"]))
    first = dict(job_id="7", site="a", status="failed", recorded_evidence=records.record_context(record, "7", "vasp"))
    other = dict(first, site="b", allocation_epoch="Unknown", allocation_submit_time="2099-01-01T00:00:00Z")
    assert not overview._repeated_signals([first, other])
    other["allocation_submit_time"] = "2000-01-01T00:00:00Z"
    assert len(overview._repeated_signals([first, other])) == 1


@pytest.mark.parametrize(("rank", "host", "conflict"), [
    (0, "other", True), (1, "node", True), (1, "other", False), (0, "NODE", False),
])
@pytest.mark.parametrize("padding", [0, 9000])
def test_rank_identity_scoped_to_host_and_cg_phase(tmp_path, rank, host, conflict, padding):
    (tmp_path / "slurm-7.out").write_text(
        "vasp.6.4\n1 F= -2\n" + "noise\n" * padding
        + " CG : 2 -1.5 -0.1E-02 -0.2E-02 1 0.1E-07\n"
        "= RANK 0 PID 71 RUNNING AT node\n= KILLED BY SIGNAL: 11\n"
        "rank 0 KILLED BY SIGNAL: 11\n"
        f"= RANK {rank} PID 71 RUNNING AT {host}\n= KILLED BY SIGNAL: 11\n"
        + "noise\n" * padding + "rank 2 KILLED BY SIGNAL: 9\n"
    )
    issue = diagnose(tmp_path, "7")
    assert issue["phase"] == "electronic"
    assert issue["signal_rank_conflict"] is conflict
    assert issue["signal_scan_complete"] is not conflict
    assert issue["possible_mpi_cleanup"] is not conflict
    if conflict:
        assert "recovery" not in issue
    else:
        assert issue["signal_counts"] == {"11": rank + 1, "9": 1}
