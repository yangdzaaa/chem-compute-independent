"""Running observations update the view without ending the scheduler wait."""

import inspect
import subprocess
from datetime import datetime
from pathlib import Path

import pytest
from _mcp_router_helpers import load_chem_mcp_server, load_mcp_module
from test_quantum_job_status import gaussian, row, vasp

pytest_plugins = ["test_project_execution_flow"]


def status_call(server, root, **extra):
    return inspect.unwrap(load_mcp_module('mcp_project_observation')._tracked_project_status)(
        {
            "project_root": str(root),
            "task_id": "water",
            "engine": "gaussian",
            "backend": "remote",
            "target": "fixture",
            "remote_workdir": "/project/water",
            "job_ids": ["123"],
            "execution_mode": "assist",
            **extra,
        }
    )


@pytest.fixture
def running(tmp_path, monkeypatch):
    server = load_chem_mcp_server()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(
        load_mcp_module('mcp_project_observation'),
        "chem_compute_real_run_status",
        lambda _: {
            "status": "observed",
            "scheduler_terminal_confirmed": False,
            "scheduler_observation": {"status": "running", "terminal_confirmed": False},
        },
    )
    seen = []

    def analyze(arguments, **kwargs):
        seen.append(arguments)
        return {
            "status": "ok",
            "analysis_result": {"last_scf_energy_hartree": -75.0},
            "output_identity": {"input.log": {"sha256": "a" * 64, "bytes": 100}},
            "output_origin": "collected",
            "parser_contract": "test.parser.v1",
        }

    monkeypatch.setattr(load_mcp_module('mcp_project_observation'), "_project_facade_gaussian_analyze", analyze)
    return server, tmp_path, seen


@pytest.mark.parametrize(
    ("engine", "scheduler_tool"),
    [("vasp", "remote_vasp_monitor_snapshot"), ("gaussian", "remote_gaussian_status")],
)
def test_explicit_scheduler_only_status_without_reading_calculation_outputs(
    project, monkeypatch, engine, scheduler_tool
):
    server, args, _ = project
    observation_count = []
    diagnosis_count = []

    def observe(**request):
        observation_count.append(request)
        job = row(state="FAILED", exit_code="1:0")
        if engine == "vasp":
            snapshot = vasp(job)
            return {
                **snapshot,
                "result": {
                    "status": "ok",
                    "jobs": snapshot["result"],
                    "transport_receipt": snapshot["result"]["execution"],
                },
            }
        return gaussian(job)

    def diagnose(**request):
        diagnosis_count.append(request)
        return {"reason": "terminal_job"}

    monkeypatch.setattr(load_mcp_module('mcp_lifecycle_status'), "lifecycle_delegate_tool", observe)
    monkeypatch.setattr(load_mcp_module('mcp_project_adapters'), "lifecycle_delegate_tool", observe)
    monkeypatch.setattr(load_mcp_module('mcp_project_analysis_ports'), "lifecycle_delegate_tool", observe)
    monkeypatch.setattr(load_mcp_module('mcp_lifecycle_status'), "quantum_failure_diagnosis", diagnose)
    values = {**args, "engine": engine, "job_ids": ["123"], "include_progress": False}
    values.pop("execute", None)
    result = server.chem_compute_project_status(values)

    (call,) = observation_count
    assert call["tool"] == scheduler_tool
    if engine == "vasp":
        assert call["arguments"]["workdirs"] == []
        assert call["arguments"]["status_only"] is True
    assert result["status"] == "failed"
    assert result["job_id"] == "123"
    assert datetime.fromisoformat(result["observed_at"]).tzinfo is not None
    assert result["blockers"] == []
    assert result["scheduler_terminal_confirmed"] is True
    assert result.get("task_record_ref")
    assert diagnosis_count == []

    plan = server.chem_compute_project_status({**values, "execute": False})
    assert plan["status"] == "planned"
    assert len(observation_count) == 1
    assert "observed_at" not in plan

    detailed = server.chem_compute_project_status({**values, "include_progress": True})
    assert detailed["details"]["failure_diagnosis"] == {"reason": "terminal_job"}
    assert len(diagnosis_count) == 1


def test_running_query_parses_once_without_changing_lifecycle(running):
    server, root, seen = running
    result = status_call(server, root, include_intermediate=True, include_progress=False)
    assert result["status"] == "running"
    assert result["scheduler_terminal_confirmed"] is False
    assert result["intermediate_observation"] is True
    assert result["analysis_result"]["last_scf_energy_hartree"] == -75.0
    assert result["can_promote_to_success"] is False
    assert len(seen) == 1
    assert seen[0]["gaussian_log_name"] == "input.log"
    assert seen[0]["timeout_seconds"] <= 15
    assert seen[0]["_observation_max_bytes"] == 8_000_000
    assert Path(seen[0]["local_dir"]).is_relative_to(root)
    status_call(server, root, include_intermediate=True)
    assert seen[0]["local_dir"] != seen[1]["local_dir"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"include_intermediate": False, "include_progress": True},
        {"execute": False},
        {"dry_run": True},
        {"execution_mode": "controlled"},
        {"job_ids": ["123", "124"]},
        {"job_ids": []},
    ],
)
def test_disabled_or_ambiguous_queries_do_not_collect(running, overrides):
    server, root, seen = running
    status_call(server, root, **{"include_intermediate": True, **overrides})
    assert seen == []


@pytest.mark.parametrize("state", ["queued", "completed", "failed", "unknown", "blocked"])
def test_nonrunning_queries_do_not_collect(running, monkeypatch, state):
    server, root, seen = running
    monkeypatch.setattr(
        load_mcp_module('mcp_project_observation'),
        "chem_compute_real_run_status",
        lambda _: {"scheduler_observation": {"status": state, "terminal_confirmed": False}},
    )
    assert status_call(server, root, include_intermediate=True)["status"] == state
    assert seen == []


@pytest.mark.parametrize("failure", ["missing", "exception", "unbound"])
def test_interim_read_failure_keeps_running_state(running, monkeypatch, failure):
    server, root, _ = running

    def fail(*args, **kwargs):
        if failure == "exception":
            raise OSError("transport unavailable")
        if failure == "unbound":
            return {"status": "ok", "analysis_result": {"energy_ev": -9}}
        return {"status": "blocked", "blockers": ["output_changed_during_capture"]}

    monkeypatch.setattr(load_mcp_module('mcp_project_observation'), "_project_facade_gaussian_analyze", fail)
    result = status_call(server, root, include_intermediate=True)
    assert result["status"] == "running"
    assert result["blockers"] == []
    assert result["intermediate_observation_status"] == "unavailable"
    assert "analysis_result" not in result


def test_vasp_reads_only_available_outputs_with_same_size_limit(running, monkeypatch):
    server, root, seen = running
    probes = []

    def probe(target, path, **kwargs):
        probes.append((path, kwargs))
        return (
            {"status": "completed", "path": path}
            if path.endswith("OSZICAR")
            else {"status": "failed"}
        )

    def analyze(arguments, **kwargs):
        seen.append(arguments)
        return {
            "status": "review",
            "analysis_result": {"energy_ev": -10},
            "output_identity": {"OSZICAR": {"sha256": "a" * 64, "bytes": 20}},
            "parser_contract": "test.parser.v1",
        }

    monkeypatch.setattr(load_mcp_module("mcp_project_observation"), "resolve_remote_transfer_source", probe)
    monkeypatch.setattr(load_mcp_module("mcp_project_observation"), "_project_facade_vasp_analyze", analyze)
    default = status_call(server, root, engine="vasp")
    assert default["status"] == "running"
    assert "intermediate_observation" not in default
    assert probes == []
    result = status_call(server, root, engine="vasp", include_intermediate=True)
    assert result["intermediate_observation"] is True
    assert result["status"] == "running"
    assert seen[0]["artifact_names"] == ["OSZICAR"]
    assert all(options["max_file_bytes"] == 8_000_000 for _, options in probes)


def test_authenticated_source_requirement_blocks_running_remote_probe(running, monkeypatch):
    server, root, _seen = running
    probes = []

    def probe(*args, **kwargs):
        probes.append((args, kwargs))
        pytest.fail("authenticated observation must stop before remote file probing")

    monkeypatch.setattr(load_mcp_module("mcp_project_observation"), "resolve_remote_transfer_source", probe)
    monkeypatch.setattr(
        load_mcp_module('mcp_project_observation'),
        "_project_facade_gaussian_analyze",
        lambda *args, **kwargs: pytest.fail(
            "authenticated observation must stop before parser delegation"
        ),
    )
    result = status_call(
        server,
        root,
        include_intermediate=True,
        require_authenticated_source=True,
    )
    assert result["status"] == "running"
    assert result["intermediate_observation_status"] == "blocked"
    assert result["intermediate_observation_blockers"] == [
        "authenticated_source_required_for_project_observation"
    ]
    assert result["source_issuance_authenticated"] is False
    assert probes == []


def test_status_contract_exposes_optional_intermediate_read():
    server = load_chem_mcp_server()
    tool = server.build_tools("compute")["chem_compute_project_status"]
    assert tool.input_schema["properties"]["execute"]["default"] is True
    assert tool.input_schema["properties"]["include_intermediate"]["default"] is False
    assert tool.input_schema["properties"]["include_progress"]["default"] is True
    assert tool.input_schema["properties"]["require_authenticated_source"] == {"type": "boolean"}


def running_snapshot(path):
    job = row(state="RUNNING", WorkDir=path, RunTime="02:01", NumCPUs="64", Partition="compute")
    return {
        "status": "completed",
        "jobs": vasp(job)["result"],
        "transport_receipt": {"status": "completed"},
        "queue": {"jobs": [{"job_id": "123", "state": "RUNNING", "workdir": path}]},
        "progress": [
            {
                "status": "ok",
                "workdir": path,
                "resolved_workdir": path,
                "path_status": "observed",
                "latest_outcar_iteration": "Iteration 4( 7)",
                "outcar_nelm": "NELM = 100",
                "outcar_tail": "TOTAL-FORCE\n---\n0 0 0 .3 .4 0\n---\n",
                "oszicar_tail": "1 F= -5 E0= -5\n2 F= -6 E0= -6\n3 F= -7 E0= -7\nDAV: 7 -7.1",
            }
        ],
        "warning_classes": [
            {"warning_class": "first", "source_refs": [f"progress:{path}:outcar_tail"]},
            {"warning_class": "other", "source_refs": [f"progress:{path}x:outcar_tail"]},
        ],
    }


def test_snapshot_summary_checks_output_identity_and_incomplete_sources():
    summary = load_mcp_module("mcp_lifecycle_status").job_progress_summary
    path = "/p/a"
    snapshot = running_snapshot(path)
    assert summary(snapshot, "123", path)["warnings"] == ["first"]
    snapshot["progress"][0]["excluded_outputs"] = {"vasp.err":{"failure_class":"stale_output"}}
    assert "stale_output:vasp.err" in summary(snapshot, "123", path)["warnings"]
    assert summary(snapshot, "123", "/p/b")["status"] == "unknown"
    assert summary(snapshot, "123", "/p/b")["progress"] == {}
    assert summary(snapshot, "124", path)["identity"] == "unknown"
    assert summary(snapshot, "124", path)["progress"] == {}
    task = snapshot["progress"][0]
    task.update(
        recent_outcar_forces="\n".join(
            f"FORCES: max atom, RMS {x} 0.01" for x in (0.7, 0.6, 0.4, 0.3, 0.2)
        ),
        recent_oszicar_ionic="1 F= -5 E0= -5\n2 F= -6 E0= -6\n3 F= -7 E0= -7",
    )
    details = summary(snapshot, "123", path)["progress"]
    assert details["energy_trend"]["finite_ionic_energy_samples"] == 3
    assert details["max_force_ev_per_ang"] == 0.2
    assert details["raw_max_force_ev_per_ang"] == 0.5
    assert details["force_trend"]["label"] == "down"
    task["files"] = {
        name: {"path_status": "observed", "resolved_path": f"/else/{name}"}
        for name in ("OUTCAR", "OSZICAR")
    }
    assert summary(snapshot, "123", path)["progress"] == {}
    snapshot = running_snapshot(path)
    snapshot["queue"]["jobs"][0]["workdir"] = "/p/b"
    assert summary(snapshot, "123", path)["identity"] == "mismatch"
    snapshot["queue"]["jobs"] = []
    snapshot["progress"][0]["outcar_tail"] = "TOTAL-FORCE\n---\n0 0 0 1 2 3"
    assert summary(snapshot, "123", path)["progress"].get("max_force_ev_per_ang") is None
    snapshot["jobs"]["lookup_by_job"]["123"]["JobState"] = "PENDING"
    assert summary(snapshot, "123", path)["progress"] == {}
    snapshot["jobs"]["lookup_by_job"]["123"]["JobState"] = "COMPLETED"
    snapshot["queue"]["completeness"] = "partial"
    assert summary(snapshot, "123", path)["status"] == "unknown"


@pytest.mark.parametrize("engine", ["gaussian", "vasp"])
def test_single_status_returns_bounded_progress(project, monkeypatch, engine):
    server, args, _ = project
    path = args["remote_workdir"]
    calls = []

    def observe(**request):
        calls.append(request)
        if engine == "vasp":
            return {"call_status": "ok", "result": running_snapshot(path)}
        if request["tool"] == "remote_gaussian_status":
            return gaussian(row(state="RUNNING", WorkDir=path))
        return {
            "call_status": "ok",
            "result": {
                "status": "ok",
                "jobs": [
                    {
                        "job_id": "123",
                        "workdir": path,
                        "log_path": path + "/input.log",
                        "log_stage": {"scf_cycle": 7, "opt_step": 3},
                        "stderr_tail": "long" * 1000,
                    }
                ],
            },
        }

    monkeypatch.setattr(load_mcp_module("mcp_lifecycle_status"), "lifecycle_delegate_tool", observe)
    payload = server.chem_compute_project_status({**args, "engine": engine, "job_ids": ["123"]})
    assert payload["status"] == "running"
    compact = server.mcp_success_call_result(payload).structuredContent
    result = compact["job_summary"]
    assert result["status"] == "running" and result["progress_status"] == "observed"
    assert result["progress"]["electronic_steps"] == 7
    assert result["progress"]["ionic_steps"] == 3
    assert "longlong" not in str(compact) and "outcar_tail" not in str(compact)
    full = server.mcp_success_call_result(payload, full_receipt=True).structuredContent
    if engine == "vasp":
        assert len(calls) == 1 and calls[0]["arguments"]["status_only"]
        assert result["progress"]["energy_ev"] == -7
        assert result["progress"]["energy_trend"]["total_change_ev"] == -2
        assert result["progress"]["max_force_ev_per_ang"] == 0.5
        assert result["resources"]["cpus"] == "64" and result["elapsed"] == "02:01"
        assert "queue" not in full["details"]["scheduler"]["result"]
        assert full["details"]["monitor_snapshot"]["result"]["queue"]["jobs"]
        assert payload["details"]["scheduler"]["result"]["queue"]["jobs"]
    else:
        assert "longlong" in str(full)


def test_terminal_gaussian_job_does_not_need_an_active_queue_entry(project, monkeypatch):
    server, args, _ = project
    calls = []

    def observe(**request):
        calls.append(request["tool"])
        if request["tool"] == "remote_gaussian_status":
            return gaussian(row(state="COMPLETED", WorkDir=args["remote_workdir"]))
        return {"call_status": "ok", "result": {"status": "ok", "jobs": [
            {"job_id": "123", "workdir": None, "log_path": None, "scheduler": {}}
        ]}}

    monkeypatch.setattr(load_mcp_module("mcp_lifecycle_status"), "lifecycle_delegate_tool", observe)
    payload = server.chem_compute_project_status({**args, "engine": "gaussian", "job_ids": ["123"]})
    result = server.mcp_success_call_result(payload).structuredContent["job_summary"]
    assert result["status"] == "completed"
    assert not result["anomalies"] and result["progress_status"] == "unavailable"
    assert "engine_progress_evidence_missing" not in payload["blockers"]
    assert result["scientific_status"] == "not_evaluated"
    assert calls == ["remote_gaussian_status"]


@pytest.mark.parametrize("directory", [None, "/project/other"])
def test_gaussian_missing_progress_path_is_distinct_from_a_conflict(directory):
    status = load_mcp_module("mcp_lifecycle_status")
    scheduler = gaussian(row(state="RUNNING", WorkDir="/project/water"))
    observation = status.scheduler_observation(scheduler, ["123"])
    task = {"job_id": "123", "workdir": directory, "log_stage": {"scf_cycle": 3}}
    progress = {"call_status": "ok", "result": {"status": "ok", "jobs": [task]}}
    summary = status._gaussian_job_summary(
        scheduler, observation, progress, "123", "/project/water"
    )
    assert summary["progress_status"] == "unavailable" and summary["progress"] == {}
    assert ("progress_directory_mismatch" in summary["anomalies"]) == bool(directory)


def test_compact_collection_keeps_reuse_and_diagnosis(project):
    server, _, _ = project
    analysis = {
        "diagnostic_summary": {"force_trend": "unknown"},
        "suggested_next_action": "review",
        "parse_seconds": 0.1,
    }
    payload = {
        "contract_version": server.PROJECT_FACADE_CONTRACT_VERSION,
        "execution_mode": "assist",
        "status": "ok",
        "action": "collect",
        "engine": "vasp",
        "parse_requested": True,
        "parse_reused": True,
        "analysis_result": {**analysis, "log": "long"},
    }
    receipt = server.mcp_success_call_result(payload).structuredContent
    assert receipt["analysis_result"] == analysis
    assert receipt["parse_reused"] is True


def test_interim_binding_changes_with_bytes_and_cannot_inherit_old_parser(project):
    _, args, _ = project
    from project_host import project_task_call
    from project_tasks import latest_task, save_task_event

    save_task_event(args, action="submit", result={"status": "submitted", "job_id": "123"})
    output = {
        "status": "running",
        "intermediate_observation": True,
        "output_identity": {"OUTCAR": {"sha256": "a" * 64, "bytes": 100}},
        "output_origin": "collected",
        "parser_contract": "test.parser.v1",
    }

    @project_task_call
    def fake_project_status(values):
        return dict(output)

    first = fake_project_status({**args, "execute": True})
    assert first["analysis_id"].startswith("analysis.")
    output["output_identity"]["OUTCAR"]["sha256"] = "b" * 64
    second = fake_project_status({**args, "execute": True})
    assert first["analysis_id"] != second["analysis_id"]
    assert first["calculation_id"] == second["calculation_id"]
    assert latest_task(args)["status"] == "running"
    output.clear()
    output.update(status="running", intermediate_observation_status="unavailable")
    last = fake_project_status({**args, "execute": True})
    assert not last.get("analysis_id")
    assert not last.get("output_identity")


def test_size_guard_checks_file_before_transfer_and_rejects_directories(tmp_path):
    server = load_chem_mcp_server()
    source = tmp_path / "OUTCAR"
    source.write_bytes(b"12345")
    for limit, expected in [(5, 0), (4, 71)]:
        command = server.build_guarded_remote_transfer_source_command(
            str(source), remote_root=str(tmp_path), max_file_bytes=limit
        )
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        assert result.returncode == expected, result.stderr
    command = server.build_guarded_remote_transfer_source_command(
        str(tmp_path), remote_root=str(tmp_path), max_file_bytes=5
    )
    assert subprocess.run(command, shell=True, capture_output=True).returncode != 0
