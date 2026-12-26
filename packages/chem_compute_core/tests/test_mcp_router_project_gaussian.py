from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from _mcp_router_cases import router_project_identity as router_project_identity
from _mcp_router_helpers import load_chem_mcp_server, load_mcp_module, router_stub_result
from chem_compute_core.execution_mode import execution_mode_scope


def test_gaussian_project_rechecks_gates_on_verified_parse_reuse(tmp_path, monkeypatch):
    server = load_chem_mcp_server()
    toolkit = load_mcp_module("servers.gaussian_input_tools").toolkit
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    project = tmp_path / "project"
    project.mkdir()
    log = project / "sample.log"
    original = " SCF Done: E(RHF) = -12.34 A.U. after 5 cycles\n Normal termination of Gaussian 16\n"
    log.write_text(original)
    reads, checks = [], []
    scan, gate = toolkit.scan_text_log, toolkit.gate_gaussian_result

    def read(*args, **kwargs):
        reads.append(args[0])
        return scan(*args, **kwargs)

    def check(name, args):
        checks.append(name)
        return gate(name, args)

    monkeypatch.setattr(toolkit, "scan_text_log", read)
    monkeypatch.setattr(toolkit, "gate_gaussian_result", check)

    def run(**overrides):
        args = dict(
            project_root=str(project), task_id="reuse", engine="gaussian", backend="local",
            log_path=log.name, execute=True,
            analyze_arguments=dict(use_cclib=False, checks=["minimum"]),
        )
        return server.chem_compute_project_analyze({**args, **overrides})

    first = run()
    assert first["status"] == "ok", first.get("blockers")
    second = run()
    assert not first["parse_reused"] and second["parse_reused"]
    for receipt in (first, second):
        assert receipt["source_mode"] == "real.local" and receipt["output_parsed"]
        assert receipt["integrity_passed"] and not receipt.get("scientific_qualification_passed")
    assert len(reads) == 1 and checks == ["minimum", "minimum"]
    assert second["analysis_result"] == first["analysis_result"]
    assert second["analysis_result"]["checks"]["minimum"]["status"] == "BLOCK"
    assert not second["can_promote_to_success"]
    cache, = (tmp_path / "gaussian-parses").glob("*.json")
    assert "checks" not in cache.read_text() and "chem-output-parse-" not in cache.read_text()
    cache.write_text(cache.read_text().replace("-12.34", "-99.99"))
    assert not run()["parse_reused"]
    assert not run(task_id="other")["parse_reused"]
    assert not run(reuse_parsed=False)["parse_reused"]
    assert not run(max_bytes=1024)["parse_reused"]
    log.write_text(original.replace("-12.34", "-14.56"))
    changed = run(max_bytes=1024)
    assert not changed["parse_reused"]
    assert changed["analysis_result"]["last_scf_energy_hartree"] == -14.56
    log.write_text(" Error termination\n")
    assert not run()["parse_reused"] and not run()["parse_reused"]
    assert len(reads) == 8
    log.write_text(original + " SCF Done: E(RHF) = -84.12 A.U.\n")
    for _ in range(2):
        ambiguous = run()
        assert not ambiguous["parse_reused"]
        assert ambiguous["output_parsed"] and not ambiguous["integrity_passed"]
        assert "ambiguous_restart_after_termination" in ambiguous["analysis_result"]["scientific_warnings"]


def test_gaussian_reuse_requires_verified_native_parse_outside_controlled_mode(tmp_path, monkeypatch):
    parse = load_mcp_module("mcp_gaussian_parse")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    log = tmp_path / "sample.log"
    log.write_text(" Normal termination of Gaussian 16\n")
    calls = []
    data = dict(
        source_unchanged=True, truncated=False, normal_termination=True, error_termination=False,
        source_bytes=log.stat().st_size, consumed_bytes=log.stat().st_size,
        source_sha256=hashlib.sha256(log.read_bytes()).hexdigest(),
    )

    def delegate(**kwargs):
        calls.append(kwargs)
        return {"call_status": "ok", "result": {"status": "ok", "parsed": dict(data)}}

    def run(*, execute=True, **options):
        return parse._project_facade_gaussian_parse_snapshot(
            log, parser_tool="gaussian_parse_log_summary", delegate=delegate,
            execute_requested=execute,
            options={"project_root": str(tmp_path), "task_id": "task", "use_cclib": False, **options},
        )["output_binding"]["parse_reused"]

    data["truncated"] = True
    assert not run() and not run()
    data["truncated"] = False
    data["consumed_bytes"] -= 1
    assert not run() and not run()
    data["consumed_bytes"] += 1
    assert not run() and run()
    assert not run(execute=False)
    assert not run(dry_run=True)
    assert not run(execution_mode="controlled")
    with execution_mode_scope("controlled"):
        assert not run()
    assert not run(use_cclib=True) and not run(use_cclib=True)
    assert run() and len(calls) == 11
    monkeypatch.setattr(parse, "_parser_version", lambda: ["changed"])
    assert not run() and run()
    cache, = (tmp_path / "gaussian-parses").glob("*.json")
    cache.write_text("{")
    assert not run() and run()
    cache.unlink()
    cache.mkdir()
    assert not run() and not run()
    assert len(calls) == 15


@pytest.mark.parametrize("flag", [{"simulation_only": True}, {"source_mode": "fixture"}])
def test_gaussian_simulated_result_cannot_seed_verified_parse(tmp_path, monkeypatch, flag):
    parse = load_mcp_module("mcp_gaussian_parse")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    log = tmp_path / "example.log"
    log.write_text(" Normal termination of Gaussian 16\n")
    parsed = dict(
        normal_termination=True, error_termination=False, source_unchanged=True, truncated=False,
        source_bytes=log.stat().st_size, consumed_bytes=log.stat().st_size,
        source_sha256=hashlib.sha256(log.read_bytes()).hexdigest(),
    )
    for flags in (flag, {}):
        binding = parse._project_facade_gaussian_parse_snapshot(
            log, parser_tool="gaussian_parse_log_summary", execute_requested=True,
            delegate=lambda flags=flags, **kw: {
                "result": {"status": "ok", "parsed": dict(parsed), **flags}
            },
            options={"project_root": str(tmp_path), "task_id": "task", "use_cclib": False},
        )["output_binding"]
        assert not binding["parse_reused"]
        assert bool(binding.get("integrity_passed")) == (not flags)
        assert binding.get("source_mode") == (None if flags else "real.local")


def test_one_gaussian_read_returns_requested_checks_and_total_frequency_count(
    tmp_path, monkeypatch
):
    server = load_chem_mcp_server()
    toolkit = load_mcp_module("servers.gaussian_input_tools").toolkit
    calls = []
    scan = toolkit.scan_text_log

    def counted(*args, **kwargs):
        calls.append(args[0])
        return scan(*args, **kwargs)

    monkeypatch.setattr(toolkit, "scan_text_log", counted)
    monkeypatch.setattr(
        toolkit, "parse_with_cclib_bridge", lambda *a, **kw: pytest.fail("cclib disabled")
    )
    log = tmp_path / "sample.log"
    log.write_text(
        " SCF Done: E(RHF) = -12.34 A.U. after 5 cycles\n"
        " Optimization completed.\n Stationary point found.\n"
        + " Frequencies -- 123.0 456.0 789.0\n" * 6
        + " Normal termination of Gaussian 16\n"
    )
    args = dict(
        project_root=str(tmp_path), task_id="joint-log", engine="gaussian", backend="local",
        log_path=log.name, execute=True,
        analyze_arguments=dict(use_cclib=False, checks=["minimum", "thermochemistry"]),
    )
    result = server.chem_compute_project_analyze(args)
    assert result["status"] == "ok", result
    analysis = result["analysis_result"]
    assert len(calls) == 1 and len(analysis["frequencies_cm1"]) == 12
    assert "gaussian_frequency_count:18" in analysis["observations"]
    assert analysis["checks"]["minimum"]["status"] == "PASS"
    thermal = analysis["checks"]["thermochemistry"]
    assert thermal["status"] == "BLOCK" and "thermochemistry_data_missing" in thermal["blockers"]
    assert "parsed" not in thermal
    assert "gaussian_check_blocked" in result["scientific_warnings"]
    assert not result["can_promote_to_success"]


def test_compute_router_project_gaussian_analyze_parses_local_log_and_returns_feedback(
    monkeypatch,
    tmp_path: Path,
) -> None:
    mcp_server = load_chem_mcp_server()
    project_root = tmp_path / "project"
    project_root.mkdir()
    log_path = project_root / "04_分析" / "job.log"
    log_path.parent.mkdir()
    log_path.write_text("Gaussian log fixture", encoding="utf-8")
    delegated_calls: list[dict[str, object]] = []

    def fake_delegate(**kwargs):
        delegated_calls.append(kwargs)
        return router_stub_result(
            mcp_server,
            kwargs,
            {
                "status": "ok",
                "parsed": {
                    "normal_termination": True,
                    "error_termination": False,
                    "last_scf_energy_hartree": -40.123456,
                    "frequencies_cm1": [120.0, 240.0],
                    "imaginary_frequency_count": 0,
                    "thermochemistry": {
                        "zero_point_correction_hartree": 0.0123,
                        "sum_electronic_thermal_gibbs_hartree": -40.1111,
                    },
                    "route_metadata": {
                        "route_line": "#p B3LYP/6-31G(d) opt freq",
                        "method": "B3LYP",
                        "basis": "6-31G(d)",
                        "job_keywords": ["opt", "freq"],
                    },
                    "failure_class": "none",
                    "job_type": "opt_freq",
                },
            },
        )

    monkeypatch.setattr(load_mcp_module('mcp_project_adapters'), "lifecycle_delegate_tool", fake_delegate)
    monkeypatch.setattr(load_mcp_module('mcp_project_results'), "lifecycle_delegate_tool", fake_delegate)

    result = mcp_server.chem_compute_project_analyze(
        {
            "project_root": str(project_root),
            "task_id": "gaussian-local-feedback",
            "engine": "gaussian",
            "backend": "local",
            "log_path": "04_分析/job.log",
            "parser": "text_summary",
            "execute": True,
        }
    )

    assert result["status"] == "ok"
    assert result["action"] == "analyze"
    assert result["analysis_result"]["last_scf_energy_hartree"] == -40.123456
    assert result["analysis_result"]["route_metadata"]["method"] == "B3LYP"
    assert result["analysis_feedback"]["observations"]
    assert result["analysis_feedback"]["experiment_correspondence"]
    assert result["analysis_feedback"]["can_promote_to_success"] is False
    assert result["analysis_feedback"]["publication_ready"] is False
    assert result["can_promote_to_success"] is False
    assert len(delegated_calls) == 1
    assert delegated_calls[0]["server"] == "gaussian"
    assert delegated_calls[0]["tool"] == "gaussian_parse_log_summary"
    assert Path(delegated_calls[0]["arguments"]["path"]).name == log_path.name
    assert delegated_calls[0]["arguments"]["path"] != str(log_path.resolve())
    assert (
        result["output_identity"][log_path.name]["sha256"]
        == hashlib.sha256(log_path.read_bytes()).hexdigest()
    )


def test_compute_router_project_gaussian_analyze_blocks_log_path_escape(
    monkeypatch,
    tmp_path: Path,
) -> None:
    mcp_server = load_chem_mcp_server()
    project_root = tmp_path / "project"
    project_root.mkdir()
    outside_log = tmp_path / "outside.log"
    outside_log.write_text("outside project fixture", encoding="utf-8")
    monkeypatch.setattr(
        load_mcp_module('mcp_project_adapters'),
        "lifecycle_delegate_tool",
        lambda **kwargs: pytest.fail("Gaussian log path escape must stop before parser call"),
    )
    monkeypatch.setattr(
        load_mcp_module('mcp_project_results'),
        "lifecycle_delegate_tool",
        lambda **kwargs: pytest.fail("Gaussian log path escape must stop before parser call"),
    )

    result = mcp_server.chem_compute_project_analyze(
        {
            "project_root": str(project_root),
            "task_id": "gaussian-path-escape",
            "engine": "gaussian",
            "backend": "local",
            "log_path": str(outside_log),
            "execute": True,
        }
    )

    assert result["status"] == "blocked"
    assert "log_path_outside_project" in result["blockers"]
    assert result["can_promote_to_success"] is False


def test_compute_router_project_gaussian_analyze_keeps_parser_warnings_non_blocking(
    monkeypatch,
    tmp_path: Path,
) -> None:
    mcp_server = load_chem_mcp_server()
    project_root = tmp_path / "project"
    project_root.mkdir()
    log_path = project_root / "incomplete.log"
    log_path.write_text("Gaussian incomplete fixture", encoding="utf-8")

    def fake_delegate(**kwargs):
        return router_stub_result(
            mcp_server,
            kwargs,
            {
                "status": "ok",
                "parsed": {
                    "normal_termination": False,
                    "error_termination": True,
                    "last_scf_energy_hartree": -12.0,
                    "frequencies_cm1": [-88.0, 130.0],
                    "imaginary_frequency_count": 1,
                    "thermochemistry": {},
                    "route_metadata": {"route_line": "#p HF/3-21G opt"},
                    "failure_class": "scf_failure",
                    "job_type": "opt",
                },
            },
        )

    monkeypatch.setattr(load_mcp_module('mcp_project_adapters'), "lifecycle_delegate_tool", fake_delegate)
    monkeypatch.setattr(load_mcp_module('mcp_project_results'), "lifecycle_delegate_tool", fake_delegate)

    result = mcp_server.chem_compute_project_analyze(
        {
            "project_root": str(project_root),
            "task_id": "gaussian-warning-feedback",
            "engine": "gaussian",
            "backend": "local",
            "log_path": "incomplete.log",
            "execute": True,
        }
    )

    assert result["status"] == "ok"
    assert result["blockers"] == []
    assert "gaussian_normal_termination_missing" in result["scientific_warnings"]
    assert "imaginary_frequencies" in result["scientific_warnings"]
    assert result["analysis_feedback"]["uncertainty"]
    assert result["can_promote_to_success"] is False


def test_compute_router_project_gaussian_analyze_collects_remote_log_before_parsing(
    monkeypatch,
    tmp_path: Path,
) -> None:
    mcp_server = load_chem_mcp_server()
    project_root = tmp_path / "project"
    project_root.mkdir()
    remote_workdir = "/home/gengzi/yzw/gaussian/feedback"
    local_dir = project_root / "04_分析" / "gaussian-remote"
    log_bytes = b"Gaussian remote fixture"
    log_sha256 = hashlib.sha256(log_bytes).hexdigest()
    call_order: list[str] = []

    monkeypatch.setattr(
        "mcp_gaussian_analysis._project_facade_remote_lease_block",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "mcp_gaussian_analysis.issue_project_operation_ticket",
        lambda *args, **kwargs: {
            "status": "authorized",
            "ticket_path": str(tmp_path / "internal-ticket.yaml"),
        },
    )

    def fake_delegate(**kwargs):
        tool = str(kwargs["tool"])
        call_order.append(tool)
        if tool == "remote_collect_gaussian_outputs":
            destination = local_dir / "job.log"
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(log_bytes)
            payload = {
                "status": "collected",
                "artifact_manifest": {
                    "expected": ["job.log"],
                    "missing": [],
                    "present": [
                        {
                            "name": "job.log",
                            "path": str(destination),
                            "local_sha256": log_sha256,
                            "remote_sha256": log_sha256,
                        }
                    ],
                },
                "artifacts": [
                    {
                        "name": "job.log",
                        "path": str(destination),
                        "local_sha256": log_sha256,
                        "remote_sha256": log_sha256,
                    }
                ],
            }
        else:
            payload = {
                "status": "ok",
                "parsed": {
                    "normal_termination": True,
                    "last_scf_energy_hartree": -20.0,
                    "frequencies_cm1": [],
                    "imaginary_frequency_count": 0,
                    "thermochemistry": {},
                    "route_metadata": {"route_line": "#p HF/3-21G sp"},
                    "failure_class": "none",
                },
            }
        return router_stub_result(mcp_server, kwargs, payload)

    monkeypatch.setattr(load_mcp_module('mcp_project_adapters'), "lifecycle_delegate_tool", fake_delegate)
    monkeypatch.setattr(load_mcp_module('mcp_project_results'), "lifecycle_delegate_tool", fake_delegate)

    result = mcp_server.chem_compute_project_analyze(
        {
            "project_root": str(project_root),
            "task_id": "gaussian-remote-feedback",
            "engine": "gaussian",
            "backend": "remote",
            "execution_mode": "controlled",
            "target": "yzw-cluster",
            "remote_workdir": remote_workdir,
            "gaussian_log_name": "job.log",
            "local_dir": "04_分析/gaussian-remote",
            "execute": True,
        }
    )

    assert result["status"] == "ok"
    assert result["gaussian_collection"]["artifacts"][0]["local_sha256"] == log_sha256
    assert result["analysis_result"]["normal_termination"] is True
    assert result["analysis_feedback"]["possible_explanation"]
    assert result["can_promote_to_success"] is False
    assert call_order == ["remote_collect_gaussian_outputs", "gaussian_parse_log_summary"]


@pytest.mark.parametrize("entry", ["analyze", "collect", "resume"])
def test_compute_router_project_gaussian_assist_analyze_reads_declared_log_per_file(
    monkeypatch,
    tmp_path: Path,
    entry: str,
) -> None:
    mcp_server = load_chem_mcp_server()
    project_root = tmp_path / "project"
    project_root.mkdir()
    remote_workdir = "/home/gengzi/yzw/gaussian/assist-read"
    local_dir = project_root / "04_分析" / "gaussian-assist"
    log_bytes = b"Gaussian assist fixture"
    log_sha256 = hashlib.sha256(log_bytes).hexdigest()
    transfer_calls: list[dict[str, object]] = []
    resolved_paths: list[str] = []

    def fail_lease(*args, **kwargs):
        pytest.fail("assist Gaussian analysis must not require a project lease")

    def fail_ticket(*args, **kwargs):
        pytest.fail("assist Gaussian analysis must not issue an authorization ticket")

    def fake_resolve(target, path, *, timeout_seconds=120, scan_descendants=True, remote_root=None):
        resolved_paths.append(path)
        return {"status": "completed", "path": path}

    def fake_transfer(arguments: dict[str, object]) -> dict[str, object]:
        transfer_calls.append(arguments)
        destination = Path(str(arguments["local_path"]))
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(log_bytes)
        return {
            "status": "completed",
            "local_path": str(destination),
            "resolved_remote_path": arguments["remote_path"],
        }

    def fake_checksum(arguments: dict[str, object]) -> dict[str, object]:
        return {
            "status": "completed",
            "stdout": f"{log_sha256}  {arguments['path']}\n",
        }

    def fake_delegate(**kwargs):
        assert kwargs["tool"] == "gaussian_parse_log_summary"
        return router_stub_result(
            mcp_server,
            kwargs,
            {
                "status": "ok",
                "parsed": {
                    "normal_termination": True,
                    "error_termination": False,
                    "source_unchanged": True,
                    "truncated": False,
                    "source_bytes": len(log_bytes),
                    "consumed_bytes": len(log_bytes),
                    "source_sha256": log_sha256,
                    "last_scf_energy_hartree": -20.0,
                    "frequencies_cm1": [],
                    "imaginary_frequency_count": 0,
                    "thermochemistry": {},
                    "route_metadata": {"route_line": "#p HF/3-21G sp"},
                    "failure_class": "none",
                },
            },
        )

    monkeypatch.setattr(load_mcp_module('mcp_gaussian_analysis'), "_project_facade_remote_lease_block", fail_lease)
    monkeypatch.setattr(load_mcp_module('mcp_project_analysis'), "_project_facade_remote_lease_block", fail_lease)
    monkeypatch.setattr(load_mcp_module('mcp_vasp_analysis'), "_project_facade_remote_lease_block", fail_lease)
    monkeypatch.setattr(load_mcp_module('mcp_vaspkit_analysis'), "_project_facade_remote_lease_block", fail_lease)
    monkeypatch.setattr(load_mcp_module('mcp_gaussian_analysis'), "issue_project_operation_ticket", fail_ticket)
    monkeypatch.setattr(load_mcp_module('mcp_project_analysis'), "issue_project_operation_ticket", fail_ticket)
    monkeypatch.setattr(load_mcp_module('mcp_vasp_analysis'), "issue_project_operation_ticket", fail_ticket)
    monkeypatch.setattr(load_mcp_module('mcp_project_results'), "resolve_remote_transfer_source", fake_resolve)
    monkeypatch.setattr(load_mcp_module('mcp_transfer'), "resolve_remote_transfer_source", fake_resolve)
    monkeypatch.setattr(load_mcp_module('mcp_project_results'), "remote_transfer_get", fake_transfer)
    monkeypatch.setattr(load_mcp_module('mcp_project_results'), "remote_checksum", fake_checksum)
    monkeypatch.setattr(load_mcp_module('mcp_project_adapters'), "lifecycle_delegate_tool", fake_delegate)
    monkeypatch.setattr(load_mcp_module('mcp_project_results'), "lifecycle_delegate_tool", fake_delegate)

    arguments = {
        "project_root": str(project_root),
        "task_id": "gaussian-assist-read",
        "engine": "gaussian",
        "backend": "remote",
        "execution_mode": "assist",
        "target": "yzw-cluster",
        "remote_workdir": remote_workdir,
        "local_dir": "04_分析/gaussian-assist",
        "execute": True,
    }
    if entry == "resume":
        from project_tasks import save_task_event

        evidence_root = tmp_path / "evidence"
        evidence_root.mkdir()
        monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(evidence_root))
        identity = {key: arguments[key] for key in ("project_root", "task_id")}
        context = {
            **arguments,
            "workdir": str(local_dir),
            "remote_root": "/home/gengzi/yzw/gaussian",
            "input_file": "job.gjf",
        }
        save_task_event(context, action="submit", result={"status": "submitted", "job_id": "123"})
        tools = mcp_server.build_tools("compute")
        submitted = mcp_server.invoke_mcp_tool("compute", "chem_compute_project_tasks", tools, identity)
        assert submitted["payload"]["task"]["next_call"]["tool"] == "chem_compute_project_status"
        save_task_event(
            context,
            action="status",
            result={"status": "completed", "scheduler_terminal_confirmed": True},
        )
        terminal = mcp_server.invoke_mcp_tool("compute", "chem_compute_project_tasks", tools, identity)
        call = terminal["payload"]["task"]["next_call"]
        assert call["tool"] == "chem_compute_project_collect"
        assert call["arguments"]["parse"] is True
        outcome = mcp_server.invoke_mcp_tool("compute", call["tool"], tools, call["arguments"])
        assert outcome["call_status"] == "ok", outcome["error"]
        result = outcome["payload"]
        recovered = mcp_server.invoke_mcp_tool("compute", "chem_compute_project_tasks", tools, identity)
        card = recovered["payload"]["task"]
        assert card["stage"] == "collected"
        assert card["next_action"] == "review"
        assert "next_call" not in card
    elif entry == "collect":
        outcome = mcp_server.invoke_mcp_tool(
            "compute",
            "chem_compute_project_collect",
            mcp_server.build_tools("compute"),
            arguments | {"parse": True, "artifact_names": ["job.log"]},
        )
        assert outcome["call_status"] == "ok", outcome["error"]
        result = outcome["payload"]
        assert result["action"] == "collect"
        receipt = mcp_server.mcp_success_call_result(result).structuredContent
        assert receipt["analysis_result"]["last_scf_energy_hartree"] == -20.0
        assert receipt["collection"]["artifact_count"] == 1
    else:
        result = mcp_server.chem_compute_project_analyze(
            arguments | {"gaussian_log_name": "job.log"}
        )

    assert result["status"] == "ok"
    assert result["gaussian_collection"]["collection_status"] == "completed"
    assert result["gaussian_collection"]["artifacts"][0]["remote_sha256"] == log_sha256
    assert result["analysis_result"]["normal_termination"] is True
    stage = mcp_server.mcp_success_call_result(result).structuredContent["stage_response"]
    assert stage["source_mode"] == "real.remote"
    assert stage["output_collected"] and stage["output_parsed"] and stage["integrity_passed"]
    assert not stage["execution_completed"] and not stage["scientific_qualification_passed"]
    assert result["can_promote_to_success"] is False
    assert resolved_paths == [remote_workdir, f"{remote_workdir}/job.log"]
    assert len(transfer_calls) == 1
    assert transfer_calls[0]["remote_path"] == f"{remote_workdir}/job.log"
    assert transfer_calls[0]["allowed_local_root"] == str(local_dir.resolve())


def test_compute_router_project_gaussian_controlled_analyze_keeps_authorized_archive_path(
    monkeypatch,
    tmp_path: Path,
) -> None:
    mcp_server = load_chem_mcp_server()
    project_root = tmp_path / "project"
    project_root.mkdir()
    local_dir = project_root / "04_分析" / "gaussian-controlled"
    remote_workdir = "/home/gengzi/yzw/gaussian/controlled-read"
    log_bytes = b"Gaussian controlled fixture"
    log_sha256 = hashlib.sha256(log_bytes).hexdigest()
    lease_calls: list[str] = []
    ticket_calls: list[str] = []
    delegated_tools: list[str] = []
    lease_path = str(tmp_path / "controlled-lease.yaml")

    def fake_lease(*args, **kwargs):
        lease_calls.append(str(kwargs["engine"]))
        return None

    def fake_ticket(*args, **kwargs):
        ticket_calls.append(str(kwargs["action"]))
        return {
            "status": "authorized",
            "ticket_path": str(tmp_path / "controlled-ticket.yaml"),
        }

    def fake_validate(arguments, *, target, engine, operation, remote_paths, resources=None, **kwargs):
        lease_calls.append(str(engine))
        return {
            "status": "authorized",
            "mode": "project_lease",
            "lease_id": "controlled-lease",
            "lease_path": lease_path,
            "project_root": str(project_root),
            "target": target,
            "remote_root": "/home/gengzi/yzw/gaussian",
            "resource_limits": {},
            "blockers": [],
        }

    def fake_delegate(**kwargs):
        delegated_tools.append(str(kwargs["tool"]))
        tool = str(kwargs["tool"])
        if tool == "remote_collect_gaussian_outputs":
            assert kwargs["arguments"]["project_lease_path"] == lease_path
            assert "authorization_ticket_path" not in kwargs["arguments"]
            destination = local_dir / "job.log"
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(log_bytes)
            payload = {
                "status": "collected",
                "artifacts": [
                    {
                        "name": "job.log",
                        "path": str(destination),
                        "local_sha256": log_sha256,
                        "remote_sha256": log_sha256,
                    }
                ],
            }
        else:
            payload = {
                "status": "ok",
                "parsed": {
                    "normal_termination": True,
                    "last_scf_energy_hartree": -20.0,
                    "frequencies_cm1": [],
                    "imaginary_frequency_count": 0,
                    "thermochemistry": {},
                    "route_metadata": {"route_line": "#p HF/3-21G sp"},
                    "failure_class": "none",
                },
            }
        return router_stub_result(mcp_server, kwargs, payload)

    monkeypatch.setattr("mcp_gaussian_analysis._project_facade_remote_lease_block", fake_lease)
    monkeypatch.setattr("mcp_gaussian_analysis.validate_project_lease_scope", fake_validate)
    monkeypatch.setattr(
        "mcp_gaussian_analysis.issue_project_operation_ticket",
        lambda *args, **kwargs: pytest.fail("controlled project analysis must reuse its lease"),
    )
    monkeypatch.setattr(load_mcp_module('mcp_project_adapters'), "lifecycle_delegate_tool", fake_delegate)
    monkeypatch.setattr(load_mcp_module('mcp_project_results'), "lifecycle_delegate_tool", fake_delegate)

    with execution_mode_scope("controlled"):
        result = mcp_server.chem_compute_project_analyze(
            {
                "project_root": str(project_root),
                "task_id": "gaussian-controlled-read",
                "engine": "gaussian",
                "project_lease_path": lease_path,
                "backend": "remote",
                "target": "yzw-cluster",
                "remote_workdir": remote_workdir,
                "gaussian_log_name": "job.log",
                "local_dir": "04_分析/gaussian-controlled",
                "execute": True,
            }
        )

    assert result["status"] == "ok"
    assert lease_calls == ["gaussian", "gaussian"]
    assert ticket_calls == []
    assert delegated_tools == ["remote_collect_gaussian_outputs", "gaussian_parse_log_summary"]
    assert result["project_authorization"]["lease_path"] == lease_path
    assert result["gaussian_collection"]["collection_status"] == "completed"
    assert result["can_promote_to_success"] is False


def test_compute_router_project_gaussian_assist_blocks_resolved_remote_escape(
    monkeypatch,
    tmp_path: Path,
) -> None:
    mcp_server = load_chem_mcp_server()
    project_root = tmp_path / "project"
    project_root.mkdir()
    remote_workdir = "/home/gengzi/yzw/gaussian/assist-read"

    def fake_resolve(target, path, *, timeout_seconds=120, scan_descendants=True, remote_root=None):
        if path == remote_workdir:
            return {"status": "completed", "path": remote_workdir}
        return {
            "status": "completed",
            "path": "/home/gengzi/yzw/gaussian/other/job.log",
        }

    monkeypatch.setattr(load_mcp_module('mcp_project_results'), "resolve_remote_transfer_source", fake_resolve)
    monkeypatch.setattr(load_mcp_module('mcp_transfer'), "resolve_remote_transfer_source", fake_resolve)
    monkeypatch.setattr(
        load_mcp_module('mcp_project_results'),
        "remote_transfer_get",
        lambda arguments: pytest.fail("remote escape must stop before transfer"),
    )
    monkeypatch.setattr(
        load_mcp_module('mcp_project_adapters'),
        "lifecycle_delegate_tool",
        lambda **kwargs: pytest.fail("remote escape must stop before parser"),
    )
    monkeypatch.setattr(
        load_mcp_module('mcp_project_results'),
        "lifecycle_delegate_tool",
        lambda **kwargs: pytest.fail("remote escape must stop before parser"),
    )

    result = mcp_server.chem_compute_project_analyze(
        {
            "project_root": str(project_root),
            "task_id": "gaussian-assist-remote-escape",
            "engine": "gaussian",
            "backend": "remote",
            "execution_mode": "assist",
            "remote_workdir": remote_workdir,
            "gaussian_log_name": "job.log",
            "execute": True,
        }
    )

    assert result["status"] == "blocked"
    assert "remote_artifact_outside_workdir:job.log" in result["blockers"]
    assert result["can_promote_to_success"] is False


def test_compute_router_project_gaussian_assist_blocks_existing_local_log(
    monkeypatch,
    tmp_path: Path,
) -> None:
    mcp_server = load_chem_mcp_server()
    project_root = tmp_path / "project"
    project_root.mkdir()
    local_dir = project_root / "04_分析" / "gaussian-assist"
    local_dir.mkdir(parents=True)
    (local_dir / "job.log").write_bytes(b"existing")
    remote_workdir = "/home/gengzi/yzw/gaussian/assist-read"

    monkeypatch.setattr(
        load_mcp_module('mcp_project_results'),
        "resolve_remote_transfer_source",
        lambda target, path, **kwargs: {"status": "completed", "path": path},
    )
    monkeypatch.setattr(
        load_mcp_module('mcp_transfer'),
        "resolve_remote_transfer_source",
        lambda target, path, **kwargs: {"status": "completed", "path": path},
    )
    monkeypatch.setattr(
        load_mcp_module('mcp_project_results'),
        "remote_checksum",
        lambda arguments: {
            "status": "completed",
            "stdout": f"{'0' * 64}  {arguments['path']}\n",
        },
    )
    monkeypatch.setattr(
        load_mcp_module('mcp_project_results'),
        "remote_transfer_get",
        lambda arguments: pytest.fail("existing local log must not be overwritten"),
    )
    monkeypatch.setattr(
        load_mcp_module('mcp_project_adapters'),
        "lifecycle_delegate_tool",
        lambda **kwargs: pytest.fail("existing local log must stop before parser"),
    )
    monkeypatch.setattr(
        load_mcp_module('mcp_project_results'),
        "lifecycle_delegate_tool",
        lambda **kwargs: pytest.fail("existing local log must stop before parser"),
    )

    result = mcp_server.chem_compute_project_analyze(
        {
            "project_root": str(project_root),
            "task_id": "gaussian-assist-existing-log",
            "engine": "gaussian",
            "backend": "remote",
            "execution_mode": "assist",
            "remote_workdir": remote_workdir,
            "gaussian_log_name": "job.log",
            "local_dir": "04_分析/gaussian-assist",
            "execute": True,
        }
    )

    assert result["status"] == "blocked"
    assert "collection_existing_content_conflict:job.log" in result["blockers"]
    assert (local_dir / "job.log").read_bytes() == b"existing"


def test_compute_router_project_gaussian_assist_blocks_remote_hash_mismatch(
    monkeypatch,
    tmp_path: Path,
) -> None:
    mcp_server = load_chem_mcp_server()
    project_root = tmp_path / "project"
    project_root.mkdir()
    remote_workdir = "/home/gengzi/yzw/gaussian/assist-read"

    monkeypatch.setattr(
        load_mcp_module('mcp_project_results'),
        "resolve_remote_transfer_source",
        lambda target, path, **kwargs: {"status": "completed", "path": path},
    )
    monkeypatch.setattr(
        load_mcp_module('mcp_transfer'),
        "resolve_remote_transfer_source",
        lambda target, path, **kwargs: {"status": "completed", "path": path},
    )

    def fake_transfer(arguments: dict[str, object]) -> dict[str, object]:
        destination = Path(str(arguments["local_path"]))
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"local bytes")
        return {"status": "completed", "local_path": str(destination)}

    monkeypatch.setattr(load_mcp_module('mcp_project_results'), "remote_transfer_get", fake_transfer)
    monkeypatch.setattr(
        load_mcp_module('mcp_project_results'),
        "remote_checksum",
        lambda arguments: {"status": "completed", "stdout": f"{'0' * 64}  {arguments['path']}\n"},
    )
    monkeypatch.setattr(
        load_mcp_module('mcp_project_adapters'),
        "lifecycle_delegate_tool",
        lambda **kwargs: pytest.fail("hash mismatch must stop before parser"),
    )
    monkeypatch.setattr(
        load_mcp_module('mcp_project_results'),
        "lifecycle_delegate_tool",
        lambda **kwargs: pytest.fail("hash mismatch must stop before parser"),
    )

    result = mcp_server.chem_compute_project_analyze(
        {
            "project_root": str(project_root),
            "task_id": "gaussian-assist-hash-mismatch",
            "engine": "gaussian",
            "backend": "remote",
            "execution_mode": "assist",
            "remote_workdir": remote_workdir,
            "gaussian_log_name": "job.log",
            "execute": True,
        }
    )

    assert result["status"] == "blocked"
    assert "gaussian_artifact_hash_mismatch:job.log" in result["blockers"]
    assert result["can_promote_to_success"] is False
