"""Source-backed status adaptation: query success is not job completion."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from _mcp_router_helpers import load_mcp_module

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools/mcp"))
from quantum_failure_diagnosis import quantum_failure_diagnosis
from quantum_job_status import scheduler_observation


def row(job="123", state="COMPLETED", exit_code="0:0", **extra):
    return {"JobId": job, "JobState": state, "ExitCode": exit_code, **extra}


def gaussian(*rows, primary="completed", fallback=None):
    evidence = {"primary": {"status": primary, "exit_code": 0 if primary == "completed" else 1}}
    if fallback:
        evidence["fallback"] = {
            "status": fallback,
            "exit_code": 0 if fallback == "completed" else 1,
        }
    return {
        "call_status": "ok",
        "result": {
            "status": "partial_ok" if fallback else "ok",
            "jobs": list(rows),
            "failed_by_job": {str(r["JobId"]): evidence for r in rows},
        },
    }


def vasp(primary, account=None):
    return {
        "call_status": "ok",
        "result": {
            "status": "ok",
            "lookup_by_job": {"123": primary},
            "accounting_by_job": {"123": account},
            "errors_by_job": {},
            "execution": {"status": "completed"},
        },
    }


@pytest.mark.parametrize("accounting", [True, False])
def test_current_and_legacy_scheduler_evidence_have_same_success_boundary(accounting):
    job = row(detail_source="sacct" if accounting else "scontrol")
    receipt = gaussian(job, primary="failed", fallback="completed") if accounting else gaussian(job)
    payload = receipt["result"]
    legacy = scheduler_observation(receipt, ["123"])
    payload["observations_by_job"] = payload.pop("failed_by_job")
    assert scheduler_observation(receipt, ["123"]) == legacy
    assert legacy["jobs"][0]["terminal_confirmed"] is True
    payload["failed_by_job"] = gaussian(job)["result"]["failed_by_job"]
    source = payload["observations_by_job"]["123"]["fallback" if accounting else "primary"]
    for problem in ({"stdout_truncated": True}, {"timed_out": True}, {"exit_code": False}):
        saved = source.copy()
        source.update(problem)
        assert not scheduler_observation(receipt, ["123"])["jobs"][0]["terminal_confirmed"]
        source.clear()
        source.update(saved)
    conflict = [{"field": "exit_code", "values": {"job_detail": "0:0", "accounting": "1:0"}}]
    job["exit_conflicts"] = conflict
    observed, = scheduler_observation(receipt, ["123"])["jobs"]
    assert observed["status"] == "unknown" and not observed["terminal_confirmed"]
    assert observed["reason"] == "scheduler_observations_conflict"
    assert observed["conflicts"] == conflict


@pytest.mark.parametrize(
    "state,exit_code,expected,terminal",
    [
        ("COMPLETED", "0:0", "completed", True),
        ("COMPLETED", "", "unknown", False),
        ("COMPLETED", "1:0", "unknown", False),
        ("COMPLETED", "0:9", "unknown", False),
        ("FAILED", "1:0", "failed", True),
        ("TIMEOUT", "", "failed", True),
        ("OUT_OF_MEMORY", "", "failed", True),
        ("CANCELLED by 12", "", "cancelled", True),
        ("RUNNING", "0:0", "running", False),
        ("COMPLETING", "0:0", "running", False),
        ("PENDING", "0:0", "pending", False),
        ("REQUEUED", "0:0", "pending", False),
        ("SUSPENDED", "0:0", "waiting", False),
        ("FAILED+", "1:0", "unknown", False),
    ],
)
def test_terminal_requires_exact_evidence(state, exit_code, expected, terminal):
    result = scheduler_observation(gaussian(row(state=state, exit_code=exit_code)), ["123"])
    assert result["status"] == expected
    assert result["terminal_confirmed"] is terminal
    assert result["jobs"][0]["job_id"] == "123"


@pytest.mark.parametrize("job", ["123.batch", "123.extern", "124", "123_0"])
def test_wrong_or_step_id_never_becomes_parent(job):
    result = scheduler_observation(gaussian(row(job=job)), ["123"])
    assert result["status"] == "unknown"
    assert not result["terminal_confirmed"]


def test_exact_array_element_and_duplicate_request():
    result = scheduler_observation(gaussian(row(job="123_4")), ["123_4"])
    assert result["job_id"] == "123_4" and result["terminal_confirmed"]
    assert scheduler_observation(gaussian(row()), ["123", "123"])["status"] == "unknown"
    array = row(job="999", ArrayJobId="123", ArrayTaskId="4")
    wrapper = gaussian(array)
    wrapper["result"]["failed_by_job"]["123_4"] = wrapper["result"]["failed_by_job"]["999"]
    assert scheduler_observation(wrapper, ["123_4"])["status"] == "completed"
    array["JobId"] = "999.batch"
    assert scheduler_observation(wrapper, ["123_4"])["status"] == "unknown"


def test_duplicate_or_failed_transport_text_is_not_evidence():
    for wrapper in [
        gaussian(row(), row()),
        gaussian(row(), primary="failed"),
        gaussian(row(detail_source="sacct"), primary="failed", fallback="failed"),
    ]:
        assert scheduler_observation(wrapper, ["123"])["status"] == "unknown"
    wrapper = gaussian(row())
    wrapper["call_status"] = "error"
    assert scheduler_observation(wrapper, ["123"])["status"] == "unknown"


def test_successful_accounting_fallback_survives_failed_scontrol():
    result = scheduler_observation(
        gaussian(row(detail_source="sacct"), primary="failed", fallback="completed"), ["123"]
    )
    assert result["status"] == "completed" and result["terminal_confirmed"]


@pytest.mark.parametrize("flag", ["allocation", "row", "manifest"])
def test_job_reconciliation_flags_block_only_the_affected_allocation(flag):
    first = row(exit_code_sources={"scontrol": "0:0"})
    wrapper = gaussian(first, row("456"))
    data = wrapper["result"]
    data["observations_by_job"] = data.pop("failed_by_job")
    if flag == "allocation":
        fallback = {"status": "failed", "failure_class": "scheduler_allocation_identity_mismatch"}
        data["observations_by_job"]["123"]["fallback"] = fallback
        data["failed_by_job"] = {"123": data["observations_by_job"]["123"]}
        data["status"] = "partial_ok"
    elif flag == "row":
        first["reconciliation_required"] = True
    else:
        data["reconciliation_required_job_ids"] = ["123"]
    a, b = scheduler_observation(wrapper, ["123", "456"])["jobs"]
    assert not a["terminal_confirmed"] and a["reason"] == "scheduler_observations_conflict"
    assert a["exit_code_sources"] == first["exit_code_sources"]
    assert a["recommended_recheck"]["job_ids"] == ["123"]
    assert b["terminal_confirmed"] and b["status"] == "completed"


def test_historical_allocation_exit_and_batch_are_preserved_without_mutating_evidence():
    accounting = row(state="FAILED", exit_code="127:0", WorkDir="/case", steps=[
        {"JobId": "123.0", "ExitCode": "0:0"}, {"JobId": "123.batch", "ExitCode": "127:0"},
    ])
    first = row(state="FAILED", exit_code="255:0", WorkDir="/case", accounting=accounting)
    wrapper = gaussian(first, row("456"), fallback="completed")
    before = json.dumps(wrapper)
    a, b = scheduler_observation(wrapper, ["123", "456"])["jobs"]
    assert not a["terminal_confirmed"] and a["status"] == "unknown"
    assert a["conflicts"] == [{"field": "exit_code", "values": {"scontrol": "255:0", "sacct": "127:0"}}]
    assert a["exit_code_sources"] == {"scontrol": "255:0", "sacct": "127:0", "sacct_batch": "127:0"}
    assert b["terminal_confirmed"] and json.dumps(wrapper) == before
    first["ExitCode"] = "127:0"
    assert scheduler_observation(wrapper, ["123"])["status"] == "failed"
    for change in ({"JobId": "456"}, {"WorkDir": "/other"}, {"steps": [None]}, {"ExitCode": []}):
        first["accounting"] = accounting | change
        assert not scheduler_observation(wrapper, ["123"])["terminal_confirmed"]


def test_job_exit_only_projection_retains_conflicting_sources():
    sources = {"scontrol": "255:0", "sacct": "127:0", "sacct_batch": "127:0"}
    first = row(state="FAILED", exit_code="255:0", BatchExitCode="127:0", exit_code_sources=sources,
                exit_conflicts=[{"field": "exit_code", "values": sources}], reconciliation_required=True)
    data = gaussian(first)["result"]
    data["observations_by_job"] = data.pop("failed_by_job")
    data["reconciliation_required_job_ids"] = ["123"]
    data["target"] = "local-fixture"
    status = load_mcp_module("mcp_results").mcp_business_result_status(data)
    assert status == "partial"
    receipt = {"status": status, "canonical_tool": "remote_job_detail", "result": data}
    load_mcp_module("mcp_router_call")._select_fields(receipt, ["jobs.ExitCode"])
    narrow = receipt["result"]
    assert narrow["target"] == data["target"]
    assert narrow["reconciliation_required_job_ids"] == ["123"]
    for key in ("ExitCode", "BatchExitCode", "exit_code_sources", "exit_conflicts", "reconciliation_required"):
        assert narrow["jobs"][0][key] == first[key]


@pytest.mark.parametrize("original", ["ok", "partial"])
def test_cached_exit_projection_still_explains_reconciliation(tmp_path, monkeypatch, original):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    results, delivery = (load_mcp_module(name) for name in ("mcp_results", "mcp_delivery"))
    sources = {"scontrol": "255:0", "sacct": "127:0", "sacct_batch": "127:0"}
    first = row(state="FAILED", exit_code="255:0", exit_code_sources=sources, BatchExitCode="127:0",
                exit_conflicts=[{"field": "exit_code", "values": sources}])
    body = dict(status="ok", jobs=[first, row("456")], scheduler_timezone="site_local",
                target="example", reconciliation_required_job_ids=["123"], log="x" * 30000)
    envelope = dict(contract_version="chem.mcp.invocation.v1", canonical_tool="remote_job_detail",
                    call_status="ok", status=original, result_status=original, result=body)
    preview = delivery.bounded_reply(results.mcp_success_call_result(envelope)).structuredContent
    assert preview["result"]["reconciliation_required_job_ids"] == ["123"]
    assert preview["result"]["row_previews"]["jobs"]["rows"][0]["exit_code_sources"] == sources
    read = preview["delivery"]["next_call"]["arguments"]
    for path, key in ((["result"], "jobs.ExitCode"), (["result", "jobs"], "ExitCode")):
        selected = delivery.read_result(dict(read, result_path=path, fields=[key]))
        assert selected["source_status"] == original
        if original == "ok":
            assert selected["source_result_status"] == "partial"
        assert selected["source_diagnostics"]["reconciliation_required_job_ids"] == ["123"]
        projection = selected["value"]["data"]
        pair = projection["jobs"] if path == ["result"] else projection
        assert pair[0]["exit_code_sources"] == sources and pair[0]["exit_conflicts"] == first["exit_conflicts"]
        assert pair[1] == {"JobId": "456", "ExitCode": "0:0"}


def test_long_reconciliation_list_is_counted_and_recoverable(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    results, delivery = (load_mcp_module(name) for name in ("mcp_results", "mcp_delivery"))
    ids = [str(100000 + i) for i in range(250)]
    body = dict(status="ok", jobs=[row(j) for j in ids], reconciliation_required_job_ids=ids, log="x" * 30000)
    envelope = dict(contract_version="chem.mcp.invocation.v1", canonical_tool="remote_job_detail",
                    call_status="ok", status="partial", result_status="partial", result=body)
    preview = delivery.bounded_reply(results.mcp_success_call_result(envelope)).structuredContent
    assert preview["result"]["reconciliation_required_job_ids_count"] == len(ids)
    read = preview["delivery"]["next_call"]["arguments"]
    selected = delivery.read_result(dict(read, result_path=["result", "reconciliation_required_job_ids"]))
    assert selected["source_diagnostics"]["reconciliation_required_job_ids_count"] == len(ids)
    assert selected["value"] == ids


def test_vasp_nested_snapshot_conflict_and_missing_exit():
    assert scheduler_observation(vasp(row()), ["123"])["status"] == "completed"
    assert scheduler_observation(vasp(row(exit_code=""), row()), ["123"])["status"] == "completed"
    assert scheduler_observation(vasp(row(state="RUNNING"), row()), ["123"])["status"] == "unknown"
    assert (
        scheduler_observation(vasp(row(WorkDir="/a"), row(WorkDir="/b")), ["123"])["status"]
        == "unknown"
    )
    wrapper = vasp(row())
    wrapper["result"]["errors_by_job"]["123"] = {"failure_class": "duplicate"}
    assert scheduler_observation(wrapper, ["123"])["status"] == "unknown"


@pytest.mark.parametrize("state", ["TIMEOUT", "FAILED", "COMPLETED"])
def test_vasp_accounting_fills_missing_fields_and_preserves_source_times(state):
    wrapper = vasp(row(state="", exit_code=""), row(state=state, WorkDir="/project/task"))
    wrapper["result"].update(
        snapshot_id="monitor-snapshot:fixture",
        observed_at="2026-11-24T04:37:01Z",
        queue={"jobs": []},
        sources=[
            {"source_id": "scontrol:123", "status": "observed", "raw_completed_at": "2026-11-24T04:37:00Z"},
            {"source_id": "sacct:123", "status": "observed", "raw_completed_at": "2026-11-24T04:37:01Z"},
            {"source_id": "queue", "status": "observed", "raw_completed_at": "2026-11-24T04:36:59Z"},
        ],
    )
    result = scheduler_observation(wrapper, ["123"])
    assert result["status"] == ("completed" if state == "COMPLETED" else "failed")
    assert result["terminal_confirmed"] is True
    observed = result["jobs"][0]
    assert observed["raw_state"] == state
    assert observed["workdir"] == "/project/task"
    assert observed["exit_code"] == "0:0"
    assert observed["source_observations"] == wrapper["result"]["sources"]
    assert result["observed_at"] == "2026-11-24T04:37:01Z"


@pytest.mark.parametrize("field", ["job_id", "state", "exit_code", "workdir", "queue_state"])
def test_vasp_true_conflicts_block_terminal_and_explain_bounded_recheck(field):
    primary, account = row(WorkDir="/a"), row(WorkDir="/a")
    if field == "job_id":
        primary["JobId"] = "124"
    elif field == "state":
        primary["JobState"] = "TIMEOUT"
    elif field == "exit_code":
        account["ExitCode"] = "1:0"
    elif field == "workdir":
        account["WorkDir"] = "/b"
    wrapper = vasp(primary, account)
    wrapper["result"].update(
        observed_at="2026-11-24T04:37:01Z",
        sources=[{"source_id": "sacct:123", "raw_completed_at": "2026-11-24T04:37:01Z"}],
        queue={"jobs": [{"job_id": "123", "state": "RUNNING"}]} if field == "queue_state" else {},
    )
    result = scheduler_observation(wrapper, ["123"])
    assert result["status"] == "unknown" and not result["terminal_confirmed"]
    observed = result["jobs"][0]
    assert observed["reason"] == "scheduler_observations_conflict"
    conflict = next(item for item in observed["conflicts"] if item["field"] == field)
    assert conflict["observed_at"] == wrapper["result"]["observed_at"]
    assert "sacct:123" in conflict["sources"]
    assert conflict["source_observations"] == wrapper["result"]["sources"]
    assert observed["recommended_recheck"]["read_only"] is True
    assert observed["recommended_recheck"]["job_ids"] == ["123"]
    assert observed["recommended_recheck"]["max_attempts"] == 1


def test_vasp_terminal_is_not_confirmed_when_queue_observation_failed():
    wrapper = vasp(row(state="TIMEOUT"), row(state="TIMEOUT"))
    wrapper["result"].update(
        sources=[
            {"source_id": "sacct:123", "status": "observed"},
            {
                "source_id": "queue",
                "status": "failed",
                "raw_completed_at": "2026-11-24T04:37:01Z",
                "error": {"failure_class": "monitor_queue_command_failed"},
            },
        ],
        queue={"jobs": []},
    )
    result = scheduler_observation(wrapper, ["123"])
    assert result["status"] == "unknown"
    assert result["terminal_confirmed"] is False
    assert result["jobs"][0]["reason"] == "scheduler_queue_observation_unavailable"
    assert result["jobs"][0]["missing_observations"][0]["source_id"] == "queue"
    assert result["jobs"][0]["recommended_recheck"]["read_only"] is True


@pytest.mark.parametrize(
    "states,expected,terminal",
    [
        (["FAILED", "RUNNING"], "running", False),
        (["COMPLETED", "PENDING"], "pending", False),
        (["COMPLETED", "FAILED"], "failed", True),
        (["COMPLETED", "CANCELLED"], "cancelled", True),
        (["COMPLETED", "COMPLETED"], "completed", True),
    ],
)
def test_multiple_jobs_are_not_early_terminal(states, expected, terminal):
    result = scheduler_observation(
        gaussian(*(row(job=str(123 + i), state=s) for i, s in enumerate(states))), ["123", "124"]
    )
    assert result["status"] == expected and result["terminal_confirmed"] is terminal
    assert "job_id" not in result
    assert len(result["jobs"]) == 2


def test_missing_one_job_blocks_aggregate_terminal():
    result = scheduler_observation(gaussian(row()), ["123", "124"])
    assert result["status"] == "unknown" and not result["terminal_confirmed"]


@pytest.mark.parametrize(
    "engine,name,text,code",
    [
        ("vasp", "OUTCAR", "ZBRENT: fatal error token=secret", "vasp_zbrent_fatal_error"),
        (
            "gaussian",
            "molecule.log",
            "Convergence failure -- Error termination l502.exe token=secret",
            "gaussian_scf_convergence",
        ),
    ],
)
def test_bounded_domain_markers_never_copy_raw_logs(tmp_path, engine, name, text, code):
    directory = tmp_path / "run"
    directory.mkdir()
    (directory / name).write_text("a" * 40000 + "\n" + text)
    observation = scheduler_observation(gaussian(row(state="FAILED")), ["123"])
    calls = []

    def local_reader(**kwargs):
        calls.append(kwargs)
        result = subprocess.run(
            ["sh", "-c", kwargs["remote_command"]], capture_output=True, text=True, check=True
        )
        return {"status": "completed", "exit_code": 0, "stdout": result.stdout}

    diagnosis = quantum_failure_diagnosis(
        engine=engine,
        observation=observation,
        remote_root=str(tmp_path),
        run_remote=local_reader,
        arguments={"remote_workdir": str(directory), "input_file": "molecule.gjf"},
    )
    assert len(calls) == 1
    assert code in [r["code"] for r in diagnosis["observations"]]
    assert "secret" not in json.dumps(diagnosis)
    observed = [r for r in diagnosis["logs"] if r["status"] == "observed"]
    assert len(observed) == 1 and observed[0]["truncated"]
    assert observed[0]["captured_bytes"] == 32768
    assert diagnosis["root_cause_confirmed"] is False and diagnosis["retry_performed"] is False


@pytest.mark.parametrize("segv", [0, 8, 16])
def test_slurm_signals_survive_head_and_tail_clipping(tmp_path, segv):
    from project_status_overview import _repeated_signals

    directory = tmp_path / "job"
    directory.mkdir()
    (directory / "slurm-123.out").write_text(
        "CHEM_START node=cn1 launcher=mpirun executable=vasp_std module=VASP/6.2.1\n"
        "CHEM_LIMITS stack_kib=unlimited threads=1 binary=/bin/vasp_std\n"
        "vasp.6.2.1 secret\n" + "noise\n" * 9000 + "DAV: 1 -100\n"
        + "KILLED BY SIGNAL: 11 (Segmentation fault)\n" * segv
        + "noise\n" * 9000 + "KILLED BY SIGNAL: 9\n" * (64 - segv)
    )

    def reader(**kwargs):
        result = subprocess.run(["sh", "-c", kwargs["remote_command"]], capture_output=True, text=True, check=True)
        return {"status": "completed", "exit_code": 0, "stdout": result.stdout}

    diagnosis = quantum_failure_diagnosis(
        engine="vasp", observation=scheduler_observation(gaussian(row(state="FAILED", exit_code="127:0")), ["123"]),
        remote_root=str(tmp_path), run_remote=reader, arguments={"remote_workdir": str(directory)},
    )
    assert "secret" not in json.dumps(diagnosis)
    assert diagnosis["signal_counts"].get("11", 0) == segv
    assert diagnosis["signal_counts"]["9"] == 64 - segv
    assert diagnosis["phase"] == "electronic" and diagnosis["startup"]["vasp_version"] == "6.2.1"
    assert diagnosis["startup"]["stack_limit"] == "unlimited"
    assert ("recovery" in diagnosis) == bool(segv)
    if segv:
        assert diagnosis["possible_mpi_cleanup"]
        assert diagnosis["recovery"]["incar_candidate"] == {"LSCALAPACK": ".FALSE."}
        from chem_compute_ops.workbench_result_notes import safe_failure_diagnosis
        from project_status_overview_records import record_context

        rows = []
        for i in ("1", "2"):
            safe = safe_failure_diagnosis(dict(diagnosis, job_id=i), job_ids=[i])
            record = {"failure_diagnosis": safe, "last_observation": {"job_ids": [i]}}
            rows.append({"job_id": i, "resources": {"node_list": "n" + i},
                         "recorded_evidence": record_context(record, i, "vasp")})
        assert _repeated_signals(rows)[0]["cross_node"]
        rows[0]["identity"] = "mismatch"
        assert not _repeated_signals(rows)


def test_failed_band_status_stdio(tmp_path):
    from _mcp_router_helpers import router_monitor_frame
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    root = tmp_path.resolve()
    directory = root / "band"
    directory.mkdir()
    (directory / "slurm-123.out").write_text(
        "CHEM_FP cpu=Test Processor\nCHEM_FP library=libmpi.so /opt/libmpi.so\n"
        "vasp.6.2.1\nrunning 64 mpi-ranks\nDAV: 1 -20\n" + "KILLED BY SIGNAL: 11\n" * 8
        + "noise\n" * 10000 + "KILLED BY SIGNAL: 9\n" * 56
    )
    frame = router_monitor_frame
    frames = (
        frame(source="queue")
        + frame(source="scontrol", key="123", payload=f"JobId=123 JobState=FAILED ExitCode=127:0 WorkDir={directory}")
        + frame(source="sacct", key="123", payload=f"JobID|State|ExitCode|WorkDir\n123|FAILED|127:0|{directory}")
        + frame(source="progress", key=str(directory), payload=f"__CHEM_TASK__|{directory}")
        + frame(source="images", key=str(directory))
    )
    ssh = root / "test-transport"
    ssh.write_text(
        f"#!{sys.executable}\nimport sys, shlex, os\n"
        "command = shlex.split(sys.argv[-1])\n"
        "if command[:2] == ['python3', '-c'] and command[-1] == 'signals':\n"
        f"    assert command[3] == {str(directory)!r}\n"
        "    os.execv(sys.executable, [sys.executable, *command[1:]])\n"
        f"sys.stdout.write({frames!r})\n"
    )
    ssh.chmod(0o700)
    args = skill_example("chem-vasp-real-compute-runbook", "chem_compute_real_run_status", case="vasp_inspection")
    args.update(target="test-cluster", remote_root=str(root), workdirs=[str(directory)], job_ids=["123"], inspection_level="summary")
    with start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_COMMAND_SSH": str(ssh), "CHEM_COMPUTE_EVIDENCE_ROOT": str(root / "evidence")
    }) as process:
        initialize_mcp(process)
        result = call_mcp_tool(process, "chem_compute_real_run_status", args, 1)
        diagnosis = result["failure_diagnosis"]
        assert diagnosis["signal_counts"] == {"11": 8, "9": 56}
        assert diagnosis["scheduler_exit_code"] == "127:0"
        assert diagnosis["startup"]["observed_mpi_ranks"] == 64
        assert diagnosis["startup"]["fingerprint"]["cpu"] == "Test Processor"
        assert not diagnosis["retry_performed"]
        path = directory / "slurm-123.out"
        conflict = (
            "vasp.6.2.1\nDAV: 1\n= RANK 0 PID 71 RUNNING AT node\n= KILLED BY SIGNAL: 11\n"
            "rank 0 PID 72 KILLED BY SIGNAL: 11\nrank 1 KILLED BY SIGNAL: 9\n"
        )
        path.write_text(conflict)
        ambiguous = call_mcp_tool(process, "chem_compute_real_run_status", args, 2)["failure_diagnosis"]
        assert ambiguous["signal_rank_conflict"] and not ambiguous["signal_scan_complete"]
        assert "recovery" not in ambiguous
        path.write_text(conflict.replace("PID 72", "PID 71"))
        matched = call_mcp_tool(process, "chem_compute_real_run_status", args, 3)["failure_diagnosis"]
        assert matched["signal_counts"] == {"11": 1, "9": 1}
        assert matched["signal_scan_complete"] and not matched["signal_rank_conflict"]


def test_diagnosis_does_not_probe_conflicting_directory_or_fixture(tmp_path):
    def forbidden(**kwargs):
        pytest.fail("must not read additional logs")

    wrapper = gaussian(row(state="FAILED", WorkDir="/other/run"))
    observation = scheduler_observation(wrapper, ["123"])
    result = quantum_failure_diagnosis(
        engine="gaussian",
        observation=observation,
        remote_root=str(tmp_path),
        run_remote=forbidden,
        arguments={"remote_workdir": str(tmp_path)},
    )
    assert result["log_observation"] == "scheduler_workdir_conflict"
    assert [r["name"] for r in result["logs"]] == ["stdout", "stderr"]
    observation["jobs"][0]["source_kind"] = "fixture"
    quantum_failure_diagnosis(
        engine="vasp",
        observation=observation,
        remote_root=str(tmp_path),
        run_remote=forbidden,
        arguments={"remote_workdir": "/other/run"},
    )


def test_boot_failure_is_classified_as_scheduler_environment_failure(tmp_path):
    observation = scheduler_observation(gaussian(row(state="BOOT_FAIL")), ["123"])

    diagnosis = quantum_failure_diagnosis(
        engine="vasp",
        observation=observation,
        remote_root=str(tmp_path),
        run_remote=lambda **_: pytest.fail("boot failure must not trigger a retry"),
        arguments={},
    )

    assert diagnosis["observations"] == [
        {"code": "scheduler_boot_failure", "source": "scheduler", "certainty": "observed"}
    ]
    assert diagnosis["failure_domain"] == "cluster_environment"
    assert diagnosis["retry_performed"] is False


@pytest.mark.parametrize(("error", "expected"), [
    ("mpirun: command not found", "vasp_launcher_missing"),
    ("CHEM_START node=cn1 launcher=mpirun executable=vasp_std module=vasp/6\n"
     "vasp_std: error while loading shared libraries: libiomp5.so: cannot open shared object file: No such file or directory",
     "vasp_dynamic_library_missing"),
])
def test_launcher_failure_is_classified_as_cluster_environment_failure(tmp_path, error, expected):
    directory = tmp_path / "run"
    directory.mkdir()
    (directory / "stderr").write_text(error + "\n")
    observation = scheduler_observation(gaussian(row(state="FAILED")), ["123"])

    def local_reader(**kwargs):
        result = subprocess.run(
            ["sh", "-c", kwargs["remote_command"]], capture_output=True, text=True, check=True
        )
        return {"status": "completed", "exit_code": 0, "stdout": result.stdout}

    diagnosis = quantum_failure_diagnosis(
        engine="vasp",
        observation=observation,
        remote_root=str(tmp_path),
        run_remote=local_reader,
        arguments={"remote_workdir": str(directory)},
    )

    assert expected in {item["code"] for item in diagnosis["observations"]}
    if expected == "vasp_dynamic_library_missing":
        assert diagnosis["startup"]["node"] == "cn1"
        assert diagnosis["startup"]["missing_library"] == "libiomp5.so"
    assert diagnosis["failure_domain"] == "cluster_environment"
    assert diagnosis["retry_performed"] is False


@pytest.mark.parametrize("status", ["pending", "running", "unknown"])
def test_launch_evidence_requires_matching_job_and_progress(status):
    from quantum_failure_diagnosis import vasp_launch_evidence

    snapshot = {"jobs": {"lookup_by_job": {"3": {"WorkDir": "/run", "JobState": status.upper()}}},
                "progress": [{"workdir": "/run", "resolved_workdir": "/run", "path_status": "observed",
                              "outcar_tail": " vasp.6.4.3\nIteration    1(   1)"}]}
    job = {"job_id": "3", "status": status, "workdir": "/run"}
    result = {"scheduler_observation": {"jobs": [job]}, "monitor_snapshot": {"result": snapshot}}
    evidence = vasp_launch_evidence(result)[0]
    assert evidence["electronic_step_observed"] is (True if status == "running" else None)
    job["workdir"] = "/other"
    assert vasp_launch_evidence(result)[0]["electronic_step_observed"] is None


@pytest.mark.parametrize(
    "state", ["FAILED", "CANCELLED", "TIMEOUT", "COMPLETED", "RUNNING"]
)
def test_source_project_status_to_workbench_and_durable_task(monkeypatch, tmp_path, state):
    from _mcp_router_helpers import load_chem_mcp_server
    from chem_compute_ops.workbench_projection import workbench_projection_path

    server = load_chem_mcp_server()
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(project))
    monkeypatch.setenv("CHEM_COMPUTE_EXECUTION_MODE", "assist")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    (tmp_path / "evidence").mkdir()
    calls = []

    def delegate(**kwargs):
        calls.append(kwargs)
        assert kwargs["tool"] == "remote_gaussian_status"
        assert kwargs["arguments"]["include_sacct"] is True
        return gaussian(
            row(state=state, detail_source="sacct"), primary="failed", fallback="completed"
        )

    monkeypatch.setattr(load_mcp_module('mcp_lifecycle_status'), "lifecycle_delegate_tool", delegate)
    monkeypatch.setattr(load_mcp_module('mcp_project_adapters'), "lifecycle_delegate_tool", delegate)
    monkeypatch.setattr(load_mcp_module('mcp_project_analysis_ports'), "lifecycle_delegate_tool", delegate)
    monkeypatch.setattr(load_mcp_module('mcp_lifecycle_status'), "run_remote_process", lambda **kwargs: {"status": "failed"})
    monkeypatch.setattr(load_mcp_module('mcp_project_adapters'), "run_remote_process", lambda **kwargs: {"status": "failed"})
    monkeypatch.setattr(load_mcp_module('mcp_transfer_ports'), "run_remote_process", lambda **kwargs: {"status": "failed"})
    result = server.chem_compute_project_status(
        {
            "project_root": str(project),
            "task_id": "molecule",
            "engine": "gaussian",
            "job_ids": ["123"],
            "include_progress": False,
            "execute": True,
            "remote_workdir": "/home/gengzi/yzw/.chem-compute-developer-validation/molecule",
        }
    )
    assert calls and result["job_id"] == "123", result
    expected_status = {
        "FAILED": "failed",
        "CANCELLED": "cancelled",
        "TIMEOUT": "failed",
        "COMPLETED": "completed",
        "RUNNING": "running",
    }[state]
    assert result["scheduler_terminal_confirmed"] is (state != "RUNNING")
    assert result["details"]["scheduler_observation"]["status"] == expected_status
    assert result["details"]["scheduler_observation"]["jobs"][0]["raw_state"] == state
    projection = json.loads(workbench_projection_path(project).read_text())
    assert projection["tasks"][0]["status"] == expected_status
    assert not projection["figures"]
    assert result.get("task_record_ref") and "recording_error" not in result
    assert result["task_card"]["next_action"] == (
        "review"
        if state in {"FAILED", "CANCELLED", "TIMEOUT"}
        else "collect"
        if state == "COMPLETED"
        else "monitor"
    )


def test_monitor_rejects_duplicate_rows_before_lookup_loses_them():
    from servers import remote_cluster, remote_monitor_snapshot

    frames = [
        {
            "source_id": "scontrol:123",
            "status": "observed",
            "payload": "JobId=123 JobState=COMPLETED ExitCode=0:0\nJobId=123 JobState=COMPLETED ExitCode=0:0",
        }
    ]
    result = remote_monitor_snapshot._job_observations(remote_cluster, frames, ["123"])
    assert result.lookup_by_job["123"] is None
    assert result.errors_by_job["123"].failure_class == "scheduler_job_duplicate"


def test_vasp_framed_snapshot_preserves_completed_allocation(monkeypatch):
    from _mcp_router_helpers import load_chem_mcp_server, router_vasp_snapshot_fixture

    server = load_chem_mcp_server()
    monkeypatch.setattr(
        load_mcp_module('mcp_lifecycle_status'),
        "run_remote_process",
        lambda **kwargs: pytest.fail("fixture must not read remote logs"),
    )
    result = server.chem_compute_real_run_status(
        {
            "engine": "vasp",
            "job_ids": ["12345"],
            "execute": True,
            "snapshot_arguments": {
                "fixture_stdout": router_vasp_snapshot_fixture(
                    job_id="12345", workdir="/home/gengzi/yzw/fixture", state="COMPLETED"
                )
            },
        }
    )
    assert result["scheduler_observation"]["status"] == "completed"
    assert result["scheduler_terminal_confirmed"] is True
    assert result["scheduler_completed_is_scientific_success"] is False
    # include_sacct must be accepted by the real delegated tool schema.
    schema = server.build_tools("remote-cluster")["remote_gaussian_status"].input_schema
    assert not server.validate_mcp_arguments(schema, {"job_ids": ["123"], "include_sacct": True})


@pytest.mark.parametrize("state,code", [
    ("CANCELLED", "scheduler_cancelled"), ("PREEMPTED", "scheduler_preempted"),
    ("TIMEOUT", "scheduler_time_limit"),
])
def test_diagnosis_only_attributes_cancellation_from_bound_allocation(state, code):
    binding = dict(WorkDir="/calc/123", StartTime="2026-01-01T00:01:00", SubmitTime="2026-01-01T00:00:00")
    primary = row(state=state, UserId="lab(234)", **binding)
    account = row(state="CANCELLED by 876" if state == "CANCELLED" else state, **binding,
                  steps=[dict(JobId="123.batch", State="CANCELLED by 999")])
    observation = scheduler_observation(vasp(primary, account), ["123"])
    diagnosis = quantum_failure_diagnosis(engine="vasp", observation=observation, arguments={},
                                          remote_root="/calc", run_remote=lambda **kw: pytest.fail("remote"))
    assert diagnosis["log_observation"] == "task_directory_unavailable"
    assert diagnosis["observations"][0]["code"] == code
    if state != "CANCELLED":
        assert "cancellation" not in diagnosis
        return
    assert diagnosis["cancellation"]["requester_uid"] == "876"
    assert not diagnosis["cancellation"]["reason_confirmed"]
    assert primary["JobState"] == "CANCELLED" and account["JobState"] == "CANCELLED by 876"
    for other in (None, dict(account, JobState="CANCELLED"), dict(account, StartTime="2026-01-01T00:02:00")):
        entry, = scheduler_observation(vasp(primary, other), ["123"])["jobs"]
        assert entry["cancellation"]["requester_uid"] is None
    conflict = vasp(dict(primary, JobState="CANCELLED by 222"), account)
    assert scheduler_observation(conflict, ["123"])["jobs"][0]["cancellation"]["requester_uid"] is None
