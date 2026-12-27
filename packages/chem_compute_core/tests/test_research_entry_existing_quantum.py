from __future__ import annotations

import hashlib
import json
import os
from copy import deepcopy
from pathlib import Path

import pytest
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import skill_example, write_completed_vasp_task
from chem_compute_campaign.autonomous_orchestration import (
    AutonomousResearchRequest,
    build_autonomous_research_plan,
)
from chem_compute_ops.research_plan_store import ResearchPlanStore

pytest_plugins = ["test_project_execution_flow"]


@pytest.mark.parametrize("suffix", ["只做预览", "just show the plan", "dry-run"])
def test_preview_words_override_stored_workflow_launch_flags(project, monkeypatch, suffix):
    server, args, _ = project
    params = skill_example("chem-real-compute-orchestration", "chem_compute_research_orchestrate",
                           case="continue_vasp_chain", reference="workflows.md")
    params.update(project_root=args["project_root"], execute=True)
    params["research_question"] += " " + suffix
    params["available_resources"]["start_on_create"] = True
    monkeypatch.setattr(load_mcp_module("mcp_research_execution"), "invoke_mcp_tool",
                        lambda *a, **kw: pytest.fail("preview invoked a tool"))
    result = server.chem_compute_research_orchestrate(params)
    assert result["status"] == "planned" and result["execution_skipped_reason"] == "preview_only"
    assert result["resume_token"] is None and result["side_effects_executed"] is False
    assert "execute=true" not in result["next_action"]
    step, = result["plan"]["steps"]
    assert step["arguments"]["start_on_create"] is step["arguments"]["execute"] is False
    saved = ResearchPlanStore(Path(args["project_root"])).read(result["plan_id"])
    expected = deepcopy(step)
    for stage in expected["arguments"]["branches"][0]["stages"]:
        stage["remote_workdir"] = "[redacted]"
    assert saved["steps"] == [expected]
    assert saved["redacted_step_ids"] == [step["step_id"]]


def test_doscar_skill_reads_only_requested_source_and_refreshes_changed_curve(project):
    server, args, _ = project
    root = Path(args["project_root"])
    directory = root / "Si"
    directory.mkdir()
    source = directory / "DOSCAR"
    header = "2 -2 2 1.0 0\n"
    source.write_text("1 1 1 0\n" + "header\n" * 4 + header + "0 7 1\n2 8 2\n"
                      + header + "0 1 2 3\n2 2 3 4\n")
    xml = directory / "vasprun.xml"
    xml.write_text("unrelated XML")
    values = skill_example("chem-real-compute-orchestration", "chem_compute_research_orchestrate",
                           case="existing_doscar", reference="workflows.md")
    values["project_root"] = str(root)
    first = server.chem_compute_research_orchestrate(values)
    assert first["status"] == "completed"
    step, = first["completed_steps"]
    assert step["tool_name"] == "chem_compute_project_analyze"
    result = step["result"]
    assert result["output_parsed"] and list(result["output_identity"]) == ["DOSCAR"]
    plot = result["analysis_result"]["plot_data"]
    assert plot["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert [s["label"] for s in plot["series"]] == ["Total", "s", "p", "d"]
    assert plot["series"][2]["points"] == [[-1.0, 2.0], [1.0, 3.0]]
    projection = json.loads((root / ".chem-compute/workbench/projection.json").read_bytes())
    assert any(len(fig["series"]) == 4 for fig in projection["figures"])
    xml.write_text("changed but still unrelated")
    assert server.chem_compute_research_orchestrate(values)["plan_id"] == first["plan_id"]
    before = source.stat()
    source.write_bytes(source.read_bytes().replace(b"0 7 1", b"0 9 1"))
    os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
    fresh = server.chem_compute_research_orchestrate(values)
    assert fresh["plan_id"] != first["plan_id"]
    assert fresh["completed_steps"][0]["result"]["analysis_result"]["plot_data"]["series"][0][
        "points"
    ][0] == [-1.0, 9.0]
    direct = skill_example("chem-vasp-real-compute-runbook", "chem_compute_project_analyze",
                           case="doscar_only")
    direct.update(project_root=str(root), receipt_detail="summary")
    short = server.chem_compute_project_analyze(direct)["analysis_result"]
    assert short["plot_data_available"] and short["plot_row_count"] == 2
    assert "plot_data" not in short
    source.write_text("truncated")
    assert server.chem_compute_research_orchestrate(values)["status"] != "completed"


@pytest.mark.parametrize("engine", ["vasp", "gaussian"])
@pytest.mark.parametrize("remote", [False, True])
def test_existing_output_call_matches_public_schema(project, engine, remote):
    server, args, _ = project
    source = (
        {
            "remote_workdir": "/isolated/results",
            "target": "test-cluster",
            "artifact_names": ["OUTCAR"],
            "gaussian_log_name": "input.log",
        }
        if remote
        else {"vasp_output_dir": "results"}
        if engine == "vasp"
        else {"log_path": "input.log"}
    )
    plan = build_autonomous_research_plan(
        AutonomousResearchRequest(
            research_question=f"Analyze existing {engine} output",
            available_resources={
                "project_root": args["project_root"],
                "backend": "remote" if remote else "local",
                **source,
            },
        )
    )
    assert plan.planning_status == "ready", plan.needs_information
    spec = server.build_tools("compute")["chem_compute_project_analyze"]
    assert not server.validate_mcp_arguments(spec.input_schema, plan.steps[0].arguments)


@pytest.mark.parametrize("engine", ["vasp", "gaussian", "orca"])
def test_existing_local_output_runs_actual_parser_then_reopens_completed_plan(
    project, engine, monkeypatch
):
    server, args, _ = project
    root = Path(args["project_root"])
    if engine == "vasp":
        source = root / "outputs"
        write_completed_vasp_task(source, task_family="static", logical_task_id="existing")
        inputs = {"vasp_output_dir": str(source)}
    elif engine == "orca":
        source = root / "water.out"
        source.write_text("FINAL SINGLE POINT ENERGY -1.117\n****ORCA TERMINATED NORMALLY****\n")
        inputs = {"log_path": source.name}
    else:
        source = root / "input.log"
        source.write_text(
            "#p HF/STO-3G SP\n-----\nCharge = 0 Multiplicity = 1\nSCF Done: E(RHF) = -1.117 A.U.\nNormal termination of Gaussian 16\n"
        )
        inputs = {"log_path": str(source)}
    values = {
        "research_question": f"Analyze existing {engine} output",
        "available_resources": {
            "project_root": str(root),
            "task_id": "existing",
            "backend": "local",
            **inputs,
        },
        "execute": True,
    }
    calls = []
    invoke = load_mcp_module("mcp_research_execution").invoke_mcp_tool

    def observed(*positional, **kwargs):
        name = positional[1] if len(positional) > 1 else kwargs["requested_tool"]
        if name.startswith("chem_compute_project_"):
            calls.append(name)
        return invoke(*positional, **kwargs)

    monkeypatch.setattr(load_mcp_module("mcp_research_execution"), "invoke_mcp_tool", observed)
    first = server.chem_compute_research_orchestrate(values)
    assert first["status"] == "completed", first
    assert calls == ["chem_compute_project_analyze"]
    result = first["completed_steps"][0]["result"]
    assert result["analysis_id"]
    assert result["analysis_result"]
    assert result["output_identity"]
    assert first["publication_ready"] is False
    saved = ResearchPlanStore(root).read(first["plan_id"])
    assert saved["latest_receipt"]["status"] == "completed"
    again = server.chem_compute_research_orchestrate(values)
    assert again["status"] == "completed"
    assert again["side_effects_executed"] is False
    assert again["completed_steps"][0]["result"]["analysis_id"] == result["analysis_id"]
    assert calls == ["chem_compute_project_analyze"]

    if engine in {"gaussian", "orca"}:
        original_time = source.stat().st_mtime_ns
        source.write_text(source.read_text().replace("-1.117", "-2.718"))
        os.utime(source, ns=(original_time, original_time))
    else:
        # A previously absent optional file also changes the parser's input.
        (source / "vasp.err").write_text("note: updated\n")
    changed = server.chem_compute_research_orchestrate(values)
    assert changed["status"] == "completed", changed
    fresh = changed["completed_steps"][0]["result"]
    assert fresh["output_identity"] != result["output_identity"]
    assert fresh["analysis_id"] != result["analysis_id"]
    assert changed["plan_id"] != first["plan_id"]
    assert changed["plan"]["parent_plan_id"] == first["plan_id"]
    repeated = server.chem_compute_research_orchestrate(values)
    assert repeated["plan_id"] == changed["plan_id"]
    assert repeated["completed_steps"][0]["result"]["analysis_id"] == fresh["analysis_id"]
    assert calls == ["chem_compute_project_analyze"] * 2
    if engine == "gaussian":
        assert fresh["analysis_result"]["last_scf_energy_hartree"] == pytest.approx(-2.718)
        source.unlink()
    elif engine == "orca":
        assert fresh["analysis_result"]["energy_hartree"] == pytest.approx(-2.718)
        assert fresh["analysis_result"]["energy_selection"]["label"] == "FINAL SINGLE POINT ENERGY"
        assert fresh["analysis_result"]["thermochemistry"]["status"] == "unavailable"
        source.unlink()
    else:
        assert "vasp.err" in fresh["output_identity"]
        source.rename(root / "moved")
    missing = server.chem_compute_research_orchestrate(values)
    assert missing["status"] != "completed"
    assert not any(s.get("result", {}).get("analysis_result") for s in missing.get("completed_steps", []))
    assert ResearchPlanStore(root).read(first["plan_id"])["latest_receipt"]["status"] == "completed"


def test_orca_local_output_guards_and_batch_isolation(project):
    server, args, _ = project
    root = Path(args["project_root"])
    good = root / "sp.out"
    good.write_text("FINAL SINGLE POINT ENERGY -11.5\n****ORCA TERMINATED NORMALLY****\n")
    (root / "partial.out").write_text("FINAL SINGLE POINT ENERGY -123.0\n")
    (root / "foreign.out").write_text("SCF Done: E(RHF) = -1.0 A.U.\nNormal termination of Gaussian 16\n")
    run = server.chem_compute_project_analyze
    params = dict(project_root=str(root), engine="orca", task_id="read", log_path=good.name)
    preview = run({**params, "execute": False})
    assert preview["status"] == "planned" and not preview.get("analysis_result")
    for edit in (
        {"log_path": "partial.out"}, {"log_path": "foreign.out"}, {"log_path": "../other.out"},
        {"remote_workdir": "/jobs/other"}, {"analysis_kind": "dos"},
        {"analyze_arguments": {"log_path": "other.out"}}, {"require_authenticated_source": True},
    ):
        result = run({**params, "execute": True, **edit})
        assert result["status"] == "blocked" and not result.get("analysis_result"), edit
    batch = run(dict(project_root=str(root), engine="orca", execute=True, max_workers=2,
                     local_outputs={"good": good.name, "bad": "partial.out"}))
    assert batch["status"] == "partial" and batch["retry_task_ids"] == ["bad"]
    assert batch["results"][0]["metrics"]["energy_hartree"] == pytest.approx(-11.5)
    assert batch["results"][0]["metrics"]["energy_selection"]["unit"] == "hartree"
    assert "metrics" not in batch["results"][1]


def test_orca_skill_rejects_changed_source_and_binds_repaired_output(project, monkeypatch):
    from chem_compute_orca import scientific_reader

    server, args, _ = project
    root = Path(args["project_root"])
    request = skill_example("chem-orca", "chem_compute_project_analyze", case="existing_project_output")
    request["project_root"] = str(root)
    source = root / request["log_path"]
    source.write_text("FINAL SINGLE POINT ENERGY -1.0\n****ORCA TERMINATED NORMALLY****\n")
    original = scientific_reader.read_scientific

    def change_during_parse(*args, **kwargs):
        source.write_text("FINAL SINGLE POINT ENERGY -2.0\n****ORCA TERMINATED NORMALLY****\n")
        return original(*args, **kwargs)

    with monkeypatch.context() as changes:
        changes.setattr(scientific_reader, "read_scientific", change_during_parse)
        blocked = server.chem_compute_project_analyze(request)
    assert "output_changed_during_parse" in blocked["blockers"]
    assert not blocked.get("analysis_result")
    retry = server.chem_compute_project_analyze(request)
    assert retry["analysis_result"]["energy_hartree"] == -2.0
    assert retry["output_identity"][source.name]["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    orchestrate = skill_example("chem-real-compute-orchestration", "chem_compute_research_orchestrate",
                                case="existing_orca_energy")
    answer = server.chem_compute_research_orchestrate(dict(orchestrate, project_root=str(root)))
    step, = answer["completed_steps"]
    assert step["tool_name"] == "chem_compute_project_analyze"
    assert step["result"]["output_identity"] == retry["output_identity"]
    assert answer["publication_ready"] is False
    monkeypatch.setattr(scientific_reader, "VERSION", "test.updated")
    updated = server.chem_compute_research_orchestrate(dict(orchestrate, project_root=str(root)))
    assert updated["plan_id"] != answer["plan_id"]
    assert updated["completed_steps"][0]["result"]["parser_contract"] == "test.updated"


def test_explicit_queue_read_refreshes_observation_without_replaying_submissions(project, monkeypatch):
    server, args, _ = project
    values = {
        "research_question": "只看 Slurm 队列\uff0c不要提交计算",
        "available_resources": {"project_root": args["project_root"]},
        "execute": True,
    }
    calls = []

    def observe(server, name, *args, **kwargs):
        calls.append(name)
        return {"call_status": "ok", "payload": {"status": "ok", "total": len(calls)}}

    monkeypatch.setattr(load_mcp_module("mcp_research_execution"), "invoke_mcp_tool", observe)
    for index in (1, 2):
        reply = server.chem_compute_research_orchestrate(values)
        assert reply["completed_steps"][0]["result"]["total"] == index
    assert calls == ["chem_compute_project_status"] * 2


def test_gibbs_request_preserves_electronic_energy_and_leaves_queue_empty(project):
    from _mcp_test_helpers import skill_example

    server, args, _ = project
    root = Path(args["project_root"])
    (root / "water.log").write_text(
        "#p HF/STO-3G SP\n-----\nCharge = 0 Multiplicity = 1\n"
        "SCF Done: E(RHF) = -74.965 A.U.\nNormal termination of Gaussian 16\n"
    )
    request = skill_example("chem-real-compute-orchestration", "chem_compute_research_orchestrate",
                            case="existing_gaussian_gibbs")
    reply = server.chem_compute_research_orchestrate({**request, "project_root": str(root)})
    analyzed, = reply["completed_steps"]
    assert analyzed["tool_name"] == "chem_compute_project_analyze"
    result = analyzed["result"]
    assert result["analysis_result"]["last_scf_energy_hartree"] == pytest.approx(-74.965)
    assert "gaussian_thermochemistry_unavailable" in result["scientific_warnings"]
    status = server.chem_compute_research_orchestrate({
        "research_question": "只看 Slurm 队列\uff0c不要提交计算", "project_root": str(root),
        "available_resources": {"project_root": str(root)}, "execute": True,
    })
    step, = status["completed_steps"]
    assert step["tool_name"] == "chem_compute_project_status"
    assert step["result"]["status"] == "ok"
    assert step["result"]["total"] == step["result"]["reads"] == 0
    assert not step["result"]["skipped_tasks"]


def test_joint_view_retains_ionic_and_dos_results_in_one_bound_analysis(project, monkeypatch):
    """DOS is a fixture oracle here; OSZICAR, facade, authority and projection are real code."""
    import hashlib
    import json

    server, args, _ = project
    root = Path(args["project_root"])
    source = root / "outputs"
    write_completed_vasp_task(source, task_family="static", logical_task_id="joint")
    (source / "OSZICAR").write_text(
        " 1 F= -10.1 E0= -10.0 d E = -0.1\n 2 F= -10.05 E0= -9.95 d E = 0.05\n"
    )
    (source / "vasprun.xml").write_text("<fixture-oracle/>")
    original_delegate = load_mcp_module("mcp_project_results").lifecycle_delegate_tool
    delegated = []

    def oracle(*, server: str, tool: str, arguments):
        delegated.append(tool)
        if tool != "vasp_parse_dos":
            return original_delegate(server=server, tool=tool, arguments=arguments)
        return {
            "status": "ok",
            "result": {
                "plot_data": {
                    "schema_version": "chem.compute.vasp.dos-plot.v1",
                    "source_sha256": arguments["source_sha256"],
                    "projection": "total",
                    "elements": [],
                    "energy_reference": "E-E_F",
                    "fermi_energy_ev": 0.0,
                    "x_axis_unit": "eV",
                    "y_axis_unit": "states/eV/cell",
                    "series": [{"label": "fixture DOS", "points": [[-1.0, 1.0], [1.0, 2.0]]}],
                }
            },
        }

    monkeypatch.setattr(load_mcp_module("mcp_project_results"), "lifecycle_delegate_tool", oracle)
    values = {
        "research_question": "Check convergence and plot DOS from existing VASP output",
        "available_resources": {
            "project_root": str(root),
            "task_id": "joint",
            "backend": "local",
            "vasp_output_dir": str(source),
        },
        "execute": True,
    }
    req = AutonomousResearchRequest(
        research_question=values["research_question"],
        available_resources=values["available_resources"],
        execute_requested=True,
    )
    plan = build_autonomous_research_plan(req)
    spec = server.build_tools("compute")["chem_compute_project_analyze"]
    assert not server.validate_mcp_arguments(spec.input_schema, plan.steps[0].arguments)
    first = server.chem_compute_research_orchestrate(values)
    assert first["status"] == "completed", first
    assert len(first["completed_steps"]) == 1
    response = first["completed_steps"][0]["result"]
    assert response["analysis_result"]["convergence"]
    assert response["analysis_result"]["plot_data"]
    digest = hashlib.sha256((source / "OSZICAR").read_bytes()).hexdigest()
    assert response["output_identity"]["OSZICAR"]["sha256"] == digest
    projection = json.loads((root / ".chem-compute/workbench/projection.json").read_text())
    assert {f["figure_type"] for f in projection["figures"]} >= {"dos", "convergence_curve"}
    assert all(f["analysis_id"] == response["analysis_id"] for f in projection["figures"])
    before = list(delegated)
    again = server.chem_compute_research_orchestrate(values)
    assert again["status"] == "completed" and again["side_effects_executed"] is False
    assert again["completed_steps"][0]["result"]["analysis_id"] == response["analysis_id"]
    assert delegated == before and before.count("vasp_parse_dos") == 1
    assert first["publication_ready"] is False
