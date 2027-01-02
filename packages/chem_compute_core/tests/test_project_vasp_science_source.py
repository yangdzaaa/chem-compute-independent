"""Public scientific assessment and continuation use retained collected outputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_project_execution_flow as project_cases
from _mcp_router_helpers import load_mcp_module
from test_project_usability import STATIC_PARAMETER_REASONS, scientific_source

project = project_cases.project


def test_successful_prepare_without_model_identity_clears_previous_binding(project):
    from project_tasks import latest_task, save_task_event

    _, arguments, _ = project
    bound_identity = {
        "schema_version": "chem.compute.vasp-model-identity.v1",
        "model_sha256": "a" * 64,
    }
    save_task_event(
        arguments,
        action="prepare",
        result={"status": "prepared", "model_identity": bound_identity},
    )
    assert latest_task(arguments)["model_identity"] == bound_identity

    save_task_event(arguments, action="prepare", result={"status": "prepared"})

    assert "model_identity" not in latest_task(arguments)


@pytest.mark.parametrize("override", ["omitted", "same", "none", "empty", "changed", "deleted"])
def test_saved_remote_hashes_survive_hydration_and_reject_caller_override(project, override):
    from project_tasks import hydrate_task, latest_task, save_task_event

    _, arguments, _ = project
    expected = {"POTCAR": "a" * 64, "CHGCAR": "b" * 64}
    save_task_event(
        {**arguments, "expected_remote_hashes": expected},
        action="prepare",
        result={"status": "prepared"},
    )
    request = {key: arguments[key] for key in ("project_root", "task_id")}
    overrides = {
        "same": dict(expected),
        "none": None,
        "empty": {},
        "changed": {**expected, "POTCAR": "c" * 64},
        "deleted": {"POTCAR": expected["POTCAR"]},
    }
    if override != "omitted":
        request["expected_remote_hashes"] = overrides[override]
    if override in {"omitted", "same"}:
        hydrated, _ = hydrate_task(request)
        assert hydrated["expected_remote_hashes"] == expected
    else:
        with pytest.raises(ValueError, match=r"^task_context_conflict:expected_remote_hashes$"):
            hydrate_task(request)
    assert latest_task(arguments)["context"]["expected_remote_hashes"] == expected


@pytest.fixture(
    params=[
        pytest.param(("assist", "full"), id="assist-full"),
        pytest.param(("assist", "outputs"), id="assist-outputs"),
        pytest.param(("reproducible", "full"), id="reproducible-full"),
        pytest.param(("reproducible", "outputs"), id="reproducible-outputs"),
    ]
)
def science_source_case(request, project, monkeypatch):
    server, arguments, _ = project
    mode, layout = request.param
    monkeypatch.setenv("CHEM_COMPUTE_EXECUTION_MODE", mode)
    run_directory = Path(arguments["project_root"]) / "03_计算" / "Cu111_纯Cu_结构优化_01"
    arguments.update(
        task_family="relax",
        display_name="Cu111_纯Cu_结构优化",
        remote_name="Cu111_clean_relax",
        remote_workdir="/scratch/project/calculations/Cu111_clean_relax_01",
    )
    arguments, original = scientific_source(arguments, workdir=run_directory)
    original_geometry = (original / "POSCAR").read_bytes()
    final_geometry = original_geometry.replace(b"0 0 0 T T T", b"0.1 0 0 T T T")
    assert final_geometry != original_geometry
    payloads = {
        "OUTCAR": (original / "OUTCAR")
        .read_bytes()
        .replace(b"0 0 0 .04", b"0.1 0 0 .04"),
        "CONTCAR": final_geometry + b"\n0.01 0.02 0.03\n",
    }
    if layout == "full":
        payloads.update(
            {name: (original / name).read_bytes() for name in ("INCAR", "POSCAR", "KPOINTS")}
        )
    (original / "OUTCAR").unlink()
    (original / "CONTCAR").unlink()
    collected_directory = original
    calls = []

    def resolve(target, path, **kwargs):
        calls.append(("resolve", path))
        return {"status": "completed", "path": path}

    def transfer(values):
        name = Path(values["local_path"]).name
        calls.append(("transfer", name))
        destination = Path(values["local_path"])
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payloads[name])
        return {
            "status": "completed",
            "local_path": str(destination),
            "resolved_remote_path": values["remote_path"],
        }

    def checksum(values):
        name = Path(values["path"]).name
        calls.append(("checksum", name))
        digest = hashlib.sha256(payloads[name]).hexdigest()
        return {"status": "completed", "stdout": f"{digest}  {values['path']}\n"}

    monkeypatch.setattr(load_mcp_module("mcp_project_results"), "resolve_remote_transfer_source", resolve)
    monkeypatch.setattr(load_mcp_module("mcp_project_results"), "remote_transfer_get", transfer)
    monkeypatch.setattr(load_mcp_module("mcp_project_results"), "remote_checksum", checksum)
    return SimpleNamespace(
        server=server,
        arguments=arguments,
        mode=mode,
        layout=layout,
        original=original,
        original_geometry=original_geometry,
        final_geometry=final_geometry,
        payloads=payloads,
        collected_directory=collected_directory,
        calls=calls,
    )


def _public(case, name, arguments):
    response = case.server.invoke_mcp_tool(
        "compute",
        "chem_compute_project_" + name,
        case.server.build_tools("compute"),
        arguments,
        execution_mode=case.mode,
    )
    assert response["call_status"] == "ok", json.dumps(response)
    return response["payload"]


def _collect(case, monkeypatch):
    result = _public(
        case,
        "collect",
        {
            "project_root": case.arguments["project_root"],
            "task_id": case.arguments["task_id"],
            "artifact_names": list(case.payloads),
            "local_dir": str(case.collected_directory),
            "execute": True,
        },
    )
    assert result["status"] in {"ok", "collected"}, result
    import project_tasks

    record = project_tasks.latest_task(case.arguments)
    assert record["retained_vasp_collection"]["calculation_id"] == record["calculation_id"]
    assert all((case.collected_directory / name).read_bytes() == content for name, content in case.payloads.items())

    def forbidden(*args, **kwargs):
        pytest.fail("scientific assessment or continuation attempted remote access")

    for name in ("resolve_remote_transfer_source", "remote_transfer_get", "remote_checksum"):
        monkeypatch.setattr(load_mcp_module("mcp_project_results"), name, forbidden)


def test_project_task_card_connects_vasp_status_collection_and_assessment(
    science_source_case, monkeypatch
):
    from project_tasks import save_task_event

    case = science_source_case
    identity = {key: case.arguments[key] for key in ("project_root", "task_id")}

    def follow(card):
        call = card["next_call"]
        assert {key: call["arguments"][key] for key in identity} == identity
        return _public(case, call["tool"].removeprefix("chem_compute_project_"), call["arguments"])

    submitted = _public(case, "tasks", identity)["task"]
    assert submitted["next_call"]["tool"] == "chem_compute_project_status"
    assert case.calls == []
    save_task_event(
        case.arguments,
        action="reconcile",
        result={
            "status": "observed",
            "job_ids": ["123"],
            "scheduler_terminal_confirmed": True,
            "accounting": {"123": {"state": "COMPLETED", "exit_code": "0:0"}},
        },
    )
    terminal = _public(case, "tasks", identity)["task"]
    assert terminal["next_call"]["tool"] == "chem_compute_project_collect"
    collected = follow(terminal)
    assert collected["status"] == "collected", collected
    assert collected["task_card"]["next_call"]["tool"] == "chem_compute_project_vasp_assess"
    transfers = list(case.calls)
    assessed = follow(collected["task_card"])
    assert assessed["status"] == "accepted", assessed
    assert assessed["scientific_qualification_passed"] is True
    assert "next_call" not in assessed["task_card"]
    assert case.calls == transfers


def test_public_assessment_revalidates_declared_model_in_prepared_task(project):
    from chem_compute_vasp.model_identity import bind_model_identity
    from project_tasks import latest_task, save_task_event

    server, arguments, _ = project
    arguments, source = scientific_source(arguments)
    scientific_spec = {**arguments["scientific_spec"], "model_identity": {
        "adsorbate_name": "H",
        "coverage_monolayers": 0.25,
        "slab_layers": 1,
        "fixed_bottom_layers": 0,
        "lattice_angstrom": [[10, 0, 0], [0, 10, 0], [0, 0, 10]],
        "vacuum_angstrom": 10,
    }}
    case = SimpleNamespace(server=server, mode="assist")
    request = {key: arguments[key] for key in ("project_root", "task_id")}
    unbound = _public(case, "vasp_assess", {**request, "scientific_spec": scientific_spec})
    assert unbound["blockers"] == ["vasp_model_identity_not_prepared"]

    input_identity = latest_task(arguments)["input_identity"]
    bound = bind_model_identity(scientific_spec, input_identity)
    save_task_event(
        {**arguments, "scientific_spec": scientific_spec},
        action="prepare",
        result={"status": "prepared", "input_identity": input_identity, "model_identity": bound},
    )
    assessed = _public(case, "vasp_assess", request)
    assert assessed["status"] == "accepted", assessed
    assert assessed["model_identity"]["model_sha256"] == bound["model_sha256"]

    different_model = {**scientific_spec, "method_version": "2"}
    rejected = _public(case, "vasp_assess", {**request, "scientific_spec": different_model})
    assert rejected["blockers"] == ["vasp_model_identity_changed"]
    (source / "KPOINTS").write_text("different sampling\n")
    changed_input = _public(case, "vasp_assess", request)
    assert changed_input["blockers"] == ["assessed_scientific_input_changed"]


@pytest.mark.parametrize("revision", ["inputs", "job"])
def test_reassessment_preserves_only_this_runs_evidence(science_source_case, monkeypatch, revision):
    from project_tasks import latest_task, save_task_event

    case = science_source_case
    _collect(case, monkeypatch)
    minimal = {key: case.arguments[key] for key in ("project_root", "task_id")}
    collected = latest_task(minimal)
    submitted = case.arguments["scientific_spec"]
    relaxed = {**submitted, "force_threshold_ev_per_ang": 0.06}
    strict = {**submitted, "force_threshold_ev_per_ang": 0.01}

    def reassess(spec):
        return _public(case, "vasp_assess", {**minimal, "execute": True, "scientific_spec": spec})

    assert reassess(relaxed)["status"] == "accepted"
    accepted = latest_task(minimal)
    assert accepted["calculation_id"] == collected["calculation_id"]
    assert accepted["context"]["scientific_spec"] == submitted
    assert accepted["retained_vasp_collection"] == collected["retained_vasp_collection"]
    assert accepted["scientific_qualification_passed"] is True
    assert "ionic_or_active_force_not_converged" in reassess(strict)["blockers"]
    rejected = latest_task(minimal)
    assert rejected["assessment"] is None
    assert rejected["scientific_qualification_passed"] is False
    assert rejected["lifecycle_stage"] != "scientifically_qualified"
    save_task_event(minimal, action="status", result={"status": "completed"})
    assert _public(case, "vasp_assess", minimal)["status"] == "blocked"
    blocked = _public(case, "advance", minimal | {"new_task_id": "strict-static"})
    assert "ionic_or_active_force_not_converged" in blocked["blockers"]
    partial = _public(case, "advance", minimal | {"new_task_id": "unchanged-threshold",
                                                "scientific_spec": {"bonds": []}})
    assert "ionic_or_active_force_not_converged" in partial["blockers"]
    from chem_compute_ops.project_task_store import task_review

    save_task_event(minimal, action="assess", result={"status": "blocked", "original_species_status": "changed"})
    save_task_event(minimal, action="status", result={"status": "completed"})
    assert "species_changed" in task_review(latest_task(minimal))["findings"]
    assert reassess(submitted)["status"] == "accepted"
    assert "species_changed" not in task_review(latest_task(minimal))["findings"]
    if revision == "inputs":
        save_task_event(minimal, action="prepare", result={
            "status": "prepared", "input_identity": {"POSCAR": {"sha256": "e" * 64, "bytes": 1}},
        })
    else:
        save_task_event(minimal, action="submit", result={"status": "submitted", "job_id": "456"})
    changed = latest_task(minimal)
    assert changed["calculation_id"] != collected["calculation_id"]
    assert not changed.get("retained_vasp_collection")
    assert not changed.get("vasp_assessment_spec")
    assert changed["assessment"] is None and not changed["scientific_qualification_passed"]
    assert not changed["output_identity"]


def test_partial_reassessment_keeps_last_constraints(science_source_case, monkeypatch):
    from project_tasks import latest_task

    case = science_source_case
    _collect(case, monkeypatch)
    request = {key: case.arguments[key] for key in ("project_root", "task_id")}
    strict = {"force_threshold_ev_per_ang": 0.01}
    for patch in (strict, {"method_profile": "test", "method_version": "1",
                           "temperature_k": 300}):
        result = _public(case, "vasp_assess", request | {"scientific_spec": patch, "execute": True})
        assert "ionic_or_active_force_not_converged" in result["blockers"]
    assert latest_task(request)["vasp_assessment_spec"]["force_threshold_ev_per_ang"] == 0.01
    assert latest_task(request)["context"]["scientific_spec"]["force_threshold_ev_per_ang"] == 0.05
    assert "ionic_or_active_force_not_converged" in _public(
        case, "advance", request | {"new_task_id": "strict-child"}
    )["blockers"]


@pytest.mark.parametrize("settings", ["IBRION=0;NSW=50", "IBRION=44;NSW=10", "IBRION=7;NSW=1",
                                      "IBRION=-1;NSW=0.8", "IBRION=2.1;NSW=100", "IBRION=2;NSW=inf"])
def test_unrelated_or_fractional_stage_is_not_an_optimization(project, settings):
    from vasp_science_source import infer_vasp_stage

    _, args, _ = project
    folder = Path(args["project_root"]) / "independent"
    folder.mkdir()
    (folder / "INCAR").write_text(settings)
    with pytest.raises(ValueError, match="scientific_stage_identity_required"):
        infer_vasp_stage(args, None, folder)


def test_advance_keeps_alignment_in_parent_only(project):
    from test_project_usability import tool

    _, args, _ = project
    args, path = scientific_source(args)
    poscar = "OH\n1\n10 0 0\n0 10 0\n0 0 10\nO H\n1 1\nCartesian\n0 0 0\n1 0 0\n"
    for name in ("POSCAR", "CONTCAR"):
        (path / name).write_text(poscar)
    out = path / "OUTCAR"
    out.write_text(out.read_text().replace("0 0 0 .04 0 0", "0 0 0 .04 0 0\n1 0 0 0 0 0"))
    alignment = {"candidate_poscar": poscar, "candidate_indices_in_dft_order_1based": [1, 2],
                 "stable_substrate_1based": [1], "adsorbate_indices_1based": [2],
                 "surface_normal": [0, 0, 1], "max_stable_residual_ang": 0.01}
    request = {**args, "scientific_spec": {"endpoint_alignment": alignment},
               "new_task_id": "static-next", "new_remote_workdir": "/scratch/project/calculations/static_next_01",
               "stage_incar_overrides": {"IBRION": -1, "NSW": 0, "ISTART": 0, "ICHARG": 2}}
    result = tool("advance", None)(request)
    assert result["status"] == "planned", result
    local = result["static_preview"]
    assert local["source_binding"] == "local_workdir"
    assert local["source_contcar_sha256"] == local["planned_poscar_sha256"] == hashlib.sha256(poscar.encode()).hexdigest()
    assert result["assessment"]["endpoint_alignment"]["dft_gate_passed"]
    assert result["next_task"]["scientific_spec"] == args["scientific_spec"]
    assert "endpoint_alignment" in request["scientific_spec"]


def test_mismatched_collected_force_geometry_cannot_advance(science_source_case, monkeypatch):
    case = science_source_case
    case.payloads["OUTCAR"] = case.payloads["OUTCAR"].replace(
        b"0.1 0 0 .04", b"3.1 0 0 .04"
    )
    _collect(case, monkeypatch)
    request = {key: case.arguments[key] for key in ("project_root", "task_id")}
    assessment = _public(case, "vasp_assess", request | {"execute": True})
    assert assessment["status"] == "blocked", assessment
    assert assessment["blockers"] == ["relaxation_final_force_geometry_mismatch"]
    assert assessment["scientific_qualification_passed"] is False

    next_task_id = "mismatched-static-next"
    result = _public(case, "advance", request | {"execute": True, "new_task_id": next_task_id})
    assert result["status"] == "blocked", result
    assert result["blockers"] == assessment["blockers"]
    assert result["submission_performed"] is False

    from project_tasks import latest_task

    assert not latest_task(request | {"task_id": next_task_id})


def test_unrecorded_assessment_cannot_keep_engineering_qualification(science_source_case, monkeypatch):
    from chem_compute_ops import project_task_store

    case = science_source_case
    _collect(case, monkeypatch)

    def reject(*args, **kwargs):
        assert kwargs["action"] == "assess"
        raise OSError("assessment_record_unavailable")

    monkeypatch.setattr(project_task_store, "save_task_event", reject)
    args = {key: case.arguments[key] for key in ("project_root", "task_id")}
    result = _public(case, "vasp_assess", dict(args, execute=True))
    assert result["status"] == "blocked" and result["recording_error"] == "assessment_record_unavailable"
    assert result["scientific_qualification_passed"] is False
    assert result["qualification_ceiling"] == "not_qualified"


def test_retained_assessment_skill_reports_local_check_and_failed_reassessment(
    science_source_case, monkeypatch
):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    case = science_source_case
    _collect(case, monkeypatch)
    tool = "chem_compute_project_vasp_assess"
    args = skill_example("chem-real-compute-orchestration", tool, case="retained_assessment")
    args.update({key: case.arguments[key] for key in ("project_root", "task_id")})
    with start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": args["project_root"],
    }) as process:
        initialize_mcp(process)
        accepted = call_mcp_tool(process, tool, args, 1)
        assert accepted["status"] == "accepted", accepted
        projection = accepted["stage_response"]
        assert projection["scientific_qualification_passed"] and not projection["blockers"]
        assert projection["output_hash"] == accepted["output_identity"]["OUTCAR"]["sha256"]
        assert not projection["claim_release_allowed"]
        strict = dict(case.arguments["scientific_spec"], force_threshold_ev_per_ang=0.001)
        failed = call_mcp_tool(process, tool, dict(args, scientific_spec=strict), 2)
        assert failed["status"] == "blocked" and not failed["scientific_qualification_passed"]
        assert not failed["stage_response"]["scientific_qualification_passed"]


def test_public_collected_source_reaches_actual_assessment_and_continuation(
    science_source_case, monkeypatch
):
    case = science_source_case
    _collect(case, monkeypatch)
    minimal = {"project_root": case.arguments["project_root"], "task_id": case.arguments["task_id"]}
    assessment = _public(case, "vasp_assess", minimal | {"execute": True})
    assert assessment["status"] == "accepted", assessment
    assert assessment["stage"] == "relax", assessment
    assert assessment["geometry"]["blockers"] == [], assessment
    assert assessment["scientific_qualification_passed"] is True
    assert assessment["qualification_ceiling"] == "engineering_validation"
    assert assessment["publication_ready"] is False
    stage = assessment["stage_response"]
    assert stage["source_mode"] == "real.local" and stage["backend"] == "local.file"
    assert stage["output_hash"] == hashlib.sha256(case.payloads["OUTCAR"]).hexdigest()
    assert stage["execution_completed"] and stage["output_parsed"] and stage["integrity_passed"]
    assert stage["scientific_qualification_passed"] and stage["evidence_recorded"]
    assert stage["qualification_ceiling"] == assessment["qualification_ceiling"]
    assert not stage["scheduler_accepted"] and not stage["claim_release_allowed"]
    assert not stage["blockers"]
    assert "chem.compute.retained-vasp-collection.v1" not in json.dumps(assessment)
    from project_tasks import latest_task, save_task_event, task_recovery_card

    record = latest_task(minimal)
    assert record["action"] == "assess"
    assert record["lifecycle_stage"] == "scientifically_qualified"
    assert record["qualification_ceiling"] == "engineering_validation"
    assert assessment["task_card"]["next_action"] == "done"
    save_task_event(minimal, action="status", result={"status": "completed"})
    assert task_recovery_card(latest_task(minimal))["next_action"] == "done"
    continuation = minimal | {
        "new_task_id": "retained-static-next",
        "new_remote_workdir": "/scratch/project/calculations/Cu111_clean_static_01",
        "stage_incar_overrides": {"IBRION": -1, "NSW": 0, "ISTART": 0, "ICHARG": 2},
        "parameter_reasons": STATIC_PARAMETER_REASONS,
        "vasp_version": "6.6.1",
    }
    parent = latest_task(minimal)
    preview = _public(case, "advance", continuation)
    assert preview["status"] == "planned", preview
    link = preview["static_preview"]
    assert link["source_binding"] == "retained_collection"
    assert link["parent_task_id"] == minimal["task_id"]
    assert link["parent_calculation_id"] == parent["calculation_id"]
    pinned = _public(case, "tasks", {
        "project_root": minimal["project_root"], "record_ref": link["parent_record_ref"],
        "view": "full", "fields": ["event_id", "output_identity.CONTCAR"],
    })["task"]
    assert pinned["event_id"] == parent["event_id"] == latest_task(minimal)["event_id"]
    assert pinned["output_identity"]["CONTCAR"]["sha256"] == link["source_contcar_sha256"]
    assert link["planned_poscar_sha256"] != link["source_contcar_sha256"]
    assert not latest_task(dict(minimal, task_id=continuation["new_task_id"]))
    assert "chem.compute.retained-vasp-collection.v1" not in json.dumps(preview)
    destination = Path(preview["next_task"]["workdir"])
    assert destination.relative_to(case.arguments["project_root"]).parts == (
        "03_计算", "Cu111_纯Cu_静态计算_01"
    )
    assert not destination.exists()
    missing = _public(
        case, "advance", continuation | {"execute": True, "parameter_reasons": {}}
    )
    assert missing["blockers"] == ["missing_incar_parameter_reasons"]
    assert set(missing["missing_incar_parameter_reasons"]) == set(STATIC_PARAMETER_REASONS)
    assert not destination.exists()
    # Keep the unpinned legacy path covered as well as exact receipt replay.
    pin = {"expected_static_preview": link} if case.layout == "outputs" else {}
    prepared = _public(case, "advance", continuation | pin | {"execute": True, "submit_next": False})
    assert prepared["status"] == "stage_inputs_prepared", prepared
    assert not prepared["submission_performed"]
    assert (destination / "POSCAR").read_bytes() == case.final_geometry
    assert hashlib.sha256((destination / "POSCAR").read_bytes()).hexdigest() == link["planned_poscar_sha256"]
    assert (case.collected_directory / "CONTCAR").read_bytes() == case.payloads["CONTCAR"]
    assert (case.original / "POSCAR").read_bytes() == case.original_geometry
    assert (destination / "KPOINTS").read_bytes() == (case.original / "KPOINTS").read_bytes()
    incar = (destination / "INCAR").read_text(encoding="utf-8")
    assert incar == preview["incar_preview"]
    assert any(
        line.startswith("IBRION = -1") and "在已优化结构上只计算静态电子能量。" in line
        for line in incar.splitlines()
    )
    if case.layout == "full":
        assert prepared["next_task"]["remote_input_sources"] == {
            "POTCAR": case.arguments["remote_workdir"] + "/POTCAR"
        }
        assert prepared["next_task"]["expected_remote_hashes"] == {
            "POTCAR": hashlib.sha256((case.original / "POTCAR").read_bytes()).hexdigest()
        }


@pytest.mark.parametrize("science_source_case", [("assist", "outputs")], indirect=True)
def test_assess_rejects_stage_label_conflicting_with_trusted_incar(
    science_source_case, monkeypatch
):
    case = science_source_case
    _collect(case, monkeypatch)
    result = _public(
        case,
        "vasp_assess",
        {
            "project_root": case.arguments["project_root"],
            "task_id": case.arguments["task_id"],
            "stage": "static",
        },
    )
    assert result["status"] == "blocked", result
    assert "scientific_stage_identity_conflict" in json.dumps(result)


@pytest.mark.parametrize("science_source_case", [("assist", "outputs")], indirect=True)
def test_advance_rejects_conflicting_stage_before_creating_destination(
    science_source_case, monkeypatch
):
    case = science_source_case
    _collect(case, monkeypatch)
    destination = Path(case.arguments["project_root"]) / "03_计算" / "Cu111_纯Cu_静态计算_01"
    result = _public(
        case,
        "advance",
        {
            "project_root": case.arguments["project_root"],
            "task_id": case.arguments["task_id"],
            "stage": "static",
            "new_task_id": destination.name,
            "new_remote_workdir": "/scratch/project/calculations/Cu111_clean_static_01",
            "stage_incar_overrides": {"IBRION": -1, "NSW": 0, "ISTART": 0, "ICHARG": 2},
            "execute": True,
            "submit_next": False,
        },
    )
    assert result["status"] == "blocked", result
    assert "scientific_stage_identity_conflict" in json.dumps(result)
    assert not destination.exists()


@pytest.mark.parametrize(
    "science_source_case,fault",
    [
        (("assist", "full"), "input"),
        (("assist", "full"), "output"),
        (("assist", "outputs"), "input"),
        (("assist", "outputs"), "output"),
    ],
    indirect=["science_source_case"],
)
def test_retained_science_revalidates_bound_run_inputs_and_outputs(
    science_source_case, monkeypatch, fault
):
    case = science_source_case
    _collect(case, monkeypatch)
    path = case.original / ("POSCAR" if fault == "input" else "OUTCAR")
    path.write_bytes(path.read_bytes() + b"\nchanged after original binding\n")
    result = _public(
        case,
        "vasp_assess",
        {"project_root": case.arguments["project_root"], "task_id": case.arguments["task_id"]},
    )
    assert result["status"] == "blocked", result


@pytest.mark.parametrize("science_source_case", [("assist", "full")], indirect=True)
def test_retained_science_rejects_collected_input_not_matching_original(
    science_source_case, monkeypatch
):
    case = science_source_case
    case.payloads["INCAR"] += b"# different collected input bytes\n"
    result = _public(case, "collect", {
        "project_root": case.arguments["project_root"],
        "task_id": case.arguments["task_id"],
        "artifact_names": list(case.payloads),
        "local_dir": str(case.collected_directory),
        "execute": True,
    })
    assert result["status"] == "blocked", result
    assert "collection_existing_content_conflict:INCAR" in json.dumps(result)
    assert (case.original / "INCAR").read_bytes() != case.payloads["INCAR"]


@pytest.mark.parametrize("science_source_case", [("assist", "outputs")], indirect=True)
def test_incomplete_retained_outputs_never_fall_back_to_original_workdir(
    science_source_case, monkeypatch
):
    case = science_source_case
    original_contcar = case.payloads.pop("CONTCAR")
    _collect(case, monkeypatch)
    (case.original / "OUTCAR").write_bytes(case.payloads["OUTCAR"])
    (case.original / "CONTCAR").write_bytes(original_contcar)
    minimal = {"project_root": case.arguments["project_root"], "task_id": case.arguments["task_id"]}
    assessment = _public(case, "vasp_assess", minimal)
    assert assessment["status"] == "blocked", assessment
    assert "retained_scientific_outputs_incomplete" in json.dumps(assessment)
    continuation = _public(
        case,
        "advance",
        minimal
        | {
            "new_task_id": "incomplete-source-next",
            "new_remote_workdir": "/scratch/project/calculations/Cu111_clean_static_01",
            "stage_incar_overrides": {"IBRION": -1, "NSW": 0, "ISTART": 0, "ICHARG": 2},
            "execute": True,
            "submit_next": False,
        },
    )
    assert continuation["status"] == "blocked", continuation
    assert "retained_scientific_outputs_incomplete" in json.dumps(continuation)
    assert not (
        Path(case.arguments["project_root"]) / "03_计算" / "Cu111_纯Cu_静态计算_01"
    ).exists()


@pytest.mark.parametrize("science_source_case", [("assist", "outputs")], indirect=True)
def test_retained_science_ignores_caller_substituted_input_workdir(
    science_source_case, monkeypatch
):
    case = science_source_case
    _collect(case, monkeypatch)
    replacement = case.original.with_name("caller-inputs")
    replacement.mkdir()
    for name in ("INCAR", "POSCAR", "KPOINTS"):
        (replacement / name).write_bytes((case.original / name).read_bytes())
    (replacement / "INCAR").write_bytes(b"# caller replacement\nNSW=1\nIBRION=0\n")
    result = _public(
        case,
        "vasp_assess",
        {
            "project_root": case.arguments["project_root"],
            "task_id": case.arguments["task_id"],
            "workdir": str(replacement),
        },
    )
    assert result["status"] == "accepted", result
    assert Path(result["input_dir"]) == case.original
    prepared = _public(
        case,
        "advance",
        {
            "project_root": case.arguments["project_root"],
            "task_id": case.arguments["task_id"],
            "workdir": str(replacement),
            "new_task_id": "trusted-input-next",
            "new_remote_workdir": "/scratch/project/calculations/Cu111_clean_static_01",
            "stage_incar_overrides": {"IBRION": -1, "NSW": 0, "ISTART": 0, "ICHARG": 2},
            "parameter_reasons": STATIC_PARAMETER_REASONS,
            "execute": True,
        },
    )
    assert prepared["status"] == "stage_inputs_prepared", prepared
    destination = Path(prepared["next_task"]["workdir"])
    assert (destination / "POSCAR").read_bytes() == case.final_geometry
    assert b"caller replacement" not in (destination / "INCAR").read_bytes()


@pytest.mark.parametrize("science_source_case", [("assist", "outputs")], indirect=True)
def test_advance_revalidates_collected_source_after_assessment_before_creating_directory(
    science_source_case, monkeypatch
):
    import project_vasp

    case = science_source_case
    _collect(case, monkeypatch)
    scoped = project_vasp.scoped_paths
    changes = []

    def change_after_assessment(*args, **kwargs):
        result = scoped(*args, **kwargs)
        output = case.collected_directory / "OUTCAR"
        output.write_bytes(output.read_bytes() + b"changed before next directory\n")
        changes.append(True)
        return result

    monkeypatch.setattr(project_vasp, "scoped_paths", change_after_assessment)
    result = _public(
        case,
        "advance",
        {
            "project_root": case.arguments["project_root"],
            "task_id": case.arguments["task_id"],
            "new_task_id": "changed-source-next",
            "new_remote_workdir": "/scratch/project/calculations/Cu111_clean_static_01",
            "stage_incar_overrides": {"IBRION": -1, "NSW": 0, "ISTART": 0, "ICHARG": 2},
            "parameter_reasons": STATIC_PARAMETER_REASONS,
            "execute": True,
        },
    )
    assert changes, result
    assert result["status"] == "blocked", result
    assert not (
        Path(case.arguments["project_root"]) / "03_计算" / "Cu111_纯Cu_静态计算_01"
    ).exists()


@pytest.mark.parametrize("science_source_case", [("assist", "full")], indirect=True)
@pytest.mark.parametrize("displacement", [0.015, "NaN", "Inf"])
def test_static_to_frequency_uses_original_static_poscar_and_retains_remote_potcar_hash(
    science_source_case, monkeypatch, displacement
):
    import project_tasks

    case = science_source_case
    incar = b"IBRION=-1\nNSW=0\nISTART=0\nICHARG=2\n"
    (case.original / "INCAR").write_bytes(incar)
    case.payloads["INCAR"] = incar
    potcar_digest = hashlib.sha256((case.original / "POTCAR").read_bytes()).hexdigest()
    (case.original / "POTCAR").unlink()
    project_tasks.save_task_event(
        case.arguments, action="submit_intent", result={"status": "submitted", "job_id": "123"}
    )
    _collect(case, monkeypatch)
    result = _public(
        case,
        "advance",
        {
            "project_root": case.arguments["project_root"],
            "task_id": case.arguments["task_id"],
            "stage": "static",
            "new_task_id": "frequency-next",
            "new_remote_workdir": "/scratch/project/calculations/Cu111_clean_phonon_01",
            "stage_incar_overrides": {
                "IBRION": 5,
                "NFREE": 2,
                "NSW": 7,
                "POTIM": displacement,
                "ISTART": 0,
                "ICHARG": 2,
            },
            "parameter_reasons": {
                "IBRION": "用该已收集静态结构的有限差分计算振动频率。",
                "NFREE": "使用正负两个位移计算中心差分。",
                "NSW": "按当前活动自由度设置足够的离子步上限。",
                "POTIM": "采用该频率测试指定的位移步长。",
                "ISTART": "父静态输入对应的波函数文件未被保留。本阶段重新初始化。",
                "ICHARG": "父静态计算未提供核对过的 CHGCAR。本阶段从原子电荷叠加开始。",
            },
            "execute": True,
        },
    )
    if isinstance(displacement, str):
        assert result["status"] == "blocked" and "explicit_stage_incar_parameters_required" in result["blockers"]
        assert not result.get("submission_performed")
        return
    assert result["status"] == "stage_inputs_prepared", result
    next_task = result["next_task"]
    assert not result["submission_performed"]
    assert (Path(next_task["workdir"]) / "POSCAR").read_bytes() == case.original_geometry
    assert (Path(next_task["workdir"]) / "POSCAR").read_bytes() != case.final_geometry
    assert next_task["expected_remote_hashes"]["POTCAR"] == potcar_digest
    from chem_compute_ops.project_task_store import _task_next_call

    terminal = {"task_id": next_task["task_id"], "project_root": next_task["project_root"],
                "context": next_task, "scheduler_terminal_confirmed": True}
    call = _task_next_call(terminal, "collect", stop_after=None)
    assert call and call["tool"] == "chem_compute_project_collect"
    assert call["arguments"]["artifact_names"] == ["OUTCAR"]
    hydrated, _ = project_tasks.hydrate_task(
        {"project_root": case.arguments["project_root"], "task_id": "frequency-next"}
    )
    assert hydrated["expected_remote_hashes"]["POTCAR"] == potcar_digest
    assert (
        hydrated["remote_input_sources"]["POTCAR"] == case.arguments["remote_workdir"] + "/POTCAR"
    )


@pytest.mark.parametrize("science_source_case", [("assist", "outputs")], indirect=True)
def test_explicit_unbound_local_scientific_directory_remains_supported(science_source_case):
    case = science_source_case
    directory = case.original.with_name("explicit-local-result")
    directory.mkdir()
    for name in ("INCAR", "POSCAR", "KPOINTS"):
        (directory / name).write_bytes((case.original / name).read_bytes())
    for name, content in case.payloads.items():
        (directory / name).write_bytes(content)
    result = _public(
        case,
        "vasp_assess",
        {
            "project_root": case.arguments["project_root"],
            "task_id": case.arguments["task_id"],
            "source_dir": str(directory),
        },
    )
    assert result["status"] == "accepted", result


@pytest.mark.parametrize("science_source_case", [("assist", "outputs")], indirect=True)
def test_explicit_unbound_local_scientific_directory_cannot_advance(
    science_source_case, monkeypatch
):
    case = science_source_case
    directory = case.original.with_name("explicit-local-result-for-advance")
    directory.mkdir()
    for name in ("INCAR", "POSCAR", "KPOINTS"):
        (directory / name).write_bytes((case.original / name).read_bytes())
    for name, content in case.payloads.items():
        (directory / name).write_bytes(content)
    destination = Path(case.arguments["project_root"]) / "unbound-next"
    result = _public(
        case,
        "advance",
        {
            "project_root": case.arguments["project_root"],
            "task_id": case.arguments["task_id"],
            "source_dir": str(directory),
            "new_task_id": destination.name,
            "new_remote_workdir": "/scratch/project/calculations/unbound_next_01",
            "stage_incar_overrides": {"IBRION": -1, "NSW": 0, "ISTART": 0, "ICHARG": 2},
            "execute": True,
            "submit_next": False,
        },
    )
    assert result["status"] == "blocked", result
    assert "scientific_source_binding_required_for_advance" in json.dumps(result)
    assert not destination.exists()


def test_local_static_preview_rechecks_source_and_version_before_writing(project, monkeypatch):
    from project_tasks import latest_task, save_task_event

    server, args, _ = project
    case = SimpleNamespace(server=server, mode="assist")
    args.update(task_family="relax", remote_workdir="/scratch/project/calculations/Cu111_clean_relax_01",
                display_name="Cu111_纯Cu_结构优化", remote_name="Cu111_clean_relax")
    args, source = scientific_source(args, workdir=Path(args["project_root"]) / "03_计算" / "Cu111_纯Cu_结构优化_01")
    request = {
        "project_root": args["project_root"], "task_id": args["task_id"], "new_task_id": "static-next",
        "new_remote_workdir": "/scratch/project/calculations/Cu111_clean_static_01",
        "stage_incar_overrides": {"IBRION": -1, "NSW": 0, "ISTART": 0, "ICHARG": 2},
        "parameter_reasons": STATIC_PARAMETER_REASONS, "submit_next": False,
    }
    preview = _public(case, "advance", request)
    pin = preview["static_preview"]
    target = Path(preview["next_task"]["workdir"])
    child = dict(project_root=args["project_root"], task_id=request["new_task_id"])

    def blocked(expected, *changes):
        result = _public(case, "advance", dict(request, execute=True, expected_static_preview=expected))
        assert result["status"] == "blocked" and not result.get("submission_performed")
        assert not target.exists() and not latest_task(child)
        if changes:
            assert result["blockers"] == ["static_preview_changed"]
            assert result["changed_fields"] == sorted(changes)
        else:
            assert result["blockers"] == ["invalid_expected_static_preview"]

    blocked({k: v for k, v in pin.items() if k != "parent_record_ref"})
    blocked(dict(pin, planned_poscar_sha256=[]))
    contcar, outcar = source / "CONTCAR", source / "OUTCAR"
    original, output = contcar.read_text(), outcar.read_text()
    contcar.write_text(original + "\n0.1 0.2 0.3\n")
    blocked(pin, "source_contcar_sha256")
    contcar.write_text(original.replace("0 0 0 T T T", "0.2 0 0 T T T"))
    outcar.write_text(output.replace("0 0 0 .04", "0.2 0 0 .04"))
    blocked(pin, "source_contcar_sha256", "planned_poscar_sha256")
    contcar.write_text(original)
    outcar.write_text(output)
    save_task_event(args, action="status", result={"status": "completed"})
    blocked(pin, "parent_record_ref")

    current = _public(case, "advance", request)["static_preview"]
    # The event may also advance while the scientific source is being read.
    import project_vasp

    scoped = project_vasp.scoped_paths

    def refresh(*values, **options):
        result = scoped(*values, **options)
        save_task_event(args, action="status", result={"status": "completed", "scheduler_terminal_confirmed": True})
        assert not current["parent_record_ref"].endswith(latest_task(args)["event_id"])
        return result

    with monkeypatch.context() as patch:
        patch.setattr(project_vasp, "scoped_paths", refresh)
        race = _public(case, "advance", dict(request, execute=True, expected_static_preview=current))
        assert race["blockers"] == ["task_context_changed_during_operation"]
        assert not target.exists() and not latest_task(child)

    current = _public(case, "advance", request)["static_preview"]
    # A later edit cannot substitute new bytes between the check and the write.
    import chem_compute_core.file_output as output_port

    write = output_port.write_new_bytes

    def edit_then_write(path, content):
        contcar.write_text("changed after review")
        write(path, content)

    monkeypatch.setattr(output_port, "write_new_bytes", edit_then_write)
    execute = dict(request, execute=True, expected_static_preview=current)
    made = _public(case, "advance", execute)
    assert made["status"] == "stage_inputs_prepared" and not made["submission_performed"]
    assert (target / "POSCAR").read_text() == original and contcar.read_text() != original
    contcar.write_text(original)
    save_task_event(child, action="submit", result={"status": "submitted", "job_id": "124"})
    old = latest_task(child)
    retry = _public(case, "advance", execute)
    assert retry["blockers"] == ["new_task_identity_required"]
    assert latest_task(child)["event_id"] == old["event_id"] and old["job_ids"] == ["124"]


def test_static_preview_pins_structure_not_cutoff_or_sampling(project):
    from _mcp_test_helpers import skill_example
    from project_tasks import latest_task, save_task_event

    server, args, _ = project
    case = SimpleNamespace(server=server, mode="assist")
    args, template = scientific_source(args)
    source = Path(args["project_root"]) / "03_计算" / "Cu111_纯Cu_结构优化_01"
    source.mkdir(parents=True)
    for name in ("POSCAR", "CONTCAR", "POTCAR", "OUTCAR"):
        (source / name).write_bytes((template / name).read_bytes())
    (source / "INCAR").write_text((template / "INCAR").read_text() + "ENCUT=400\n")
    grid = b"mesh\n0\nGamma\n2 2 1\n0 0 0\n"
    (source / "KPOINTS").write_bytes(grid)
    args.update(task_id="parent", task_family="relax", workdir=str(source), display_name="Cu111_纯Cu_结构优化",
                remote_name="Cu111_clean_relax", remote_workdir="/scratch/project/calculations/Cu111_clean_relax_01")
    save_task_event(args, action="submit_intent", result={"status": "submitted", "job_id": "125"})
    request = skill_example("chem-vasp-real-compute-runbook", "chem_compute_project_advance", case="relax_to_static")
    request.update(project_root=args["project_root"], task_id="parent", new_task_id="static-next",
                   new_remote_workdir="/scratch/project/calculations/Cu111_clean_static_01",
                   parameter_reasons={**STATIC_PARAMETER_REASONS, "ENCUT": "核查截断能对静态结果的影响。",
                                      "KSPACING": "对照继承网格的优先顺序。"})
    first = _public(case, "advance", request)
    assert "ENCUT = 400" in first["incar_preview"]
    inherited = first["inherited_kpoints"]
    assert inherited["mesh"] == [2, 2, 1] and inherited["centering"] == "Gamma"
    assert inherited["sha256"] == hashlib.sha256(grid).hexdigest()
    pinned = dict(request, expected_static_preview=first["static_preview"])
    assert _public(case, "advance", pinned)["status"] == "planned"
    tags = request["stage_incar_overrides"]
    for execute in (False, True):
        conflict = _public(case, "advance", dict(pinned, execute=execute,
                                                 stage_incar_overrides={**tags, "kpoints": [5, 5, 1]}))
        assert conflict["blockers"] == ["kpoints_not_an_incar_override"]
        assert conflict["inherited_kpoints"] == inherited and not conflict["submission_performed"]
    assert not Path(first["next_task"]["workdir"]).exists()
    assert not latest_task(dict(args, task_id="static-next"))

    revised = dict(pinned, stage_incar_overrides={**tags, "ENCUT": 500, "KSPACING": 0.2})
    plan = _public(case, "advance", revised)
    assert plan["static_preview"] == first["static_preview"]
    assert "ENCUT = 500" in plan["incar_preview"]
    review = plan["sampling_review"]
    assert review["effective_source"] == "KPOINTS" and review["mesh"] == [2, 2, 1]
    assert review["ignored_incar"] == {"KSPACING": "0.2"}
    prepared = _public(case, "advance", dict(revised, execute=True))
    assert prepared["status"] == "stage_inputs_prepared" and not prepared["submission_performed"]
    assert prepared["sampling_review"] == review and prepared["inherited_kpoints"] == inherited
    folder = Path(prepared["next_task"]["workdir"])
    assert (folder / "KPOINTS").read_bytes() == grid == (source / "KPOINTS").read_bytes()
    assert (folder / "INCAR").read_text() == plan["incar_preview"]
    assert "ENCUT=400" in (source / "INCAR").read_text()


@pytest.mark.parametrize("static", [False, True])
def test_advance_checks_saved_local_assessment_outcar(project, monkeypatch, static):
    from project_tasks import latest_task, save_task_event

    server, args, _ = project
    case = SimpleNamespace(server=server, mode="assist")
    args, path = scientific_source(args)
    if static:
        (path / "INCAR").write_text("IBRION=-1\nNSW=0\nISTART=0\nICHARG=2\n")
        save_task_event(args, action="submit_intent", result={"status": "submitted", "job_id": "123"})
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", args["project_root"])
    key = {"task_id": args["task_id"]}
    outcar = path / "OUTCAR"
    body = outcar.read_text()
    outcar.write_text("vasp.6.4.3\n" + body)
    request = dict(
        key, new_task_id="next", execute=False,
        new_remote_workdir="/scratch/project/calculations/next_01",
        stage_incar_overrides={"ISTART": 0, "ICHARG": 2, **(
            {"IBRION": 5, "NSW": 7, "NFREE": 2, "POTIM": 0.015} if static else {"IBRION": -1, "NSW": 0}
        )},
    )
    assert _public(case, "advance", request)["status"] == "planned"  # no recorded assessment
    old = _public(case, "vasp_assess", dict(key, execute=True))
    preview = _public(case, "advance", request)
    assert preview["status"] == "planned"
    outcar.write_text("vasp.5.4.4\n" + body)
    current = _public(case, "vasp_assess", key)
    assert current["status"] == "accepted" and not current["scientific_qualification_passed"]
    for options in ([{}] if static else [{}, {"expected_static_preview": preview["static_preview"]}]):
        changed = _public(case, "advance", dict(request, **options))
        assert changed["status"] == "blocked" and not changed["submission_performed"]
        assert changed["blockers"] == ["saved_assessment_source_changed:OUTCAR"]
        assert changed["saved_outcar_sha256"] == old["summary"]["source_sha256"]
        assert changed["assessment"]["summary"]["version_line"] == "vasp.5.4.4"
        assert "next_task" not in changed and "static_preview" not in changed
    assert not latest_task(dict(args, task_id="next"))
    assert not Path(preview["next_task"]["workdir"]).exists()
    _public(case, "vasp_assess", dict(key, execute=True))
    assert _public(case, "advance", request)["status"] == "planned"


def test_read_only_assessment_reports_saved_local_file_differences(project, monkeypatch):
    server, args, _ = project
    case = SimpleNamespace(server=server, mode="assist")
    args, path = scientific_source(args)
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", args["project_root"])
    key = {"task_id": args["task_id"]}

    def read(**opts):
        return _public(case, "vasp_assess", dict(key, **opts))

    out = path / "OUTCAR"
    body = out.read_text()
    out.write_text("vasp.6.4.3\n" + body)
    assert "saved_assessment_check" not in read()
    old = read(execute=True)
    assert old["status"] == "accepted"
    same = read()["saved_assessment_check"]
    assert same["status"] == "matched" and same["reuse_authorized"] is False
    assert same["saved_sha256"] == same["current_sha256"]
    assert same["saved_sha256"]["CONTCAR"] == old["input_sha256"][str(path / "CONTCAR")]
    other = path.parent / "independent"
    other.mkdir()
    for name in ("INCAR", "POSCAR", "OUTCAR", "CONTCAR", "KPOINTS"):
        (other / name).write_bytes((path / name).read_bytes())
    assert "saved_assessment_check" not in read(source_dir=str(other))
    out.write_text("vasp.5.4.4\n" + body)
    changed = read()
    assert changed["status"] == "accepted" and not changed["scientific_qualification_passed"]
    diff = changed["saved_assessment_check"]
    assert diff["status"] == "changed" and diff["changed"] == ["OUTCAR"]
    assert (diff["saved_version_line"], diff["current_version_line"]) == ("vasp.6.4.3", "vasp.5.4.4")
    out.write_text("vasp.6.4.3\nIteration 1( 1)\n")
    partial = read()
    assert partial["status"] == "blocked" and "relaxation_final_ionic_step_incomplete" in partial["blockers"]
    assert partial["saved_assessment_check"]["changed"] == ["OUTCAR"]
    out.unlink()
    missing = read()
    assert missing["blockers"] == ["scientific_input_missing_or_symlink:OUTCAR"]
    diff = missing["saved_assessment_check"]
    assert diff["status"] == "incomplete" and diff["missing_or_unavailable"] == ["OUTCAR"]
    assert "POSCAR" in diff["unchecked"] and not diff["changed"]
    assert diff["saved_sha256"]["OUTCAR"] == old["summary"]["source_sha256"]
    task = _public(case, "tasks", dict(key, view="full"))["task"]
    assert task["event_id"] == old["event_id"]


@pytest.mark.parametrize("science_source_case", [("assist", "full")], indirect=True)
def test_batch_rechecks_accepted_collections_only_on_request(science_source_case, monkeypatch):
    from project_tasks import latest_task, save_task_event

    from chem_compute_ops import output_identity

    case = science_source_case
    keys = []
    for number, name in enumerate(("changed", "missing", "unbound"), 2):
        folder = case.original.parent / f"Cu111_纯Cu_结构优化_{number:02d}"
        folder.mkdir()
        args = dict(case.arguments, task_id=name, workdir=str(folder),
                    remote_workdir=f"/scratch/project/calculations/Cu111_clean_relax_{number:02d}")
        for file in ("POSCAR", "INCAR", "KPOINTS"):
            (folder / file).write_bytes(case.payloads[file])
        job = str(150 + number)
        save_task_event(args, action="submit_intent", result={"status": "submitted", "job_id": job})
        save_task_event(args, action="reconcile", result=dict(
            status="observed", job_ids=[job], scheduler_terminal_confirmed=True,
            accounting={job: dict(state="COMPLETED", exit_code="0:0")},
        ))
        key = dict(project_root=args["project_root"], task_id=name)
        keys.append(key)
        if name != "unbound":
            result = _public(case, "collect", dict(key, artifact_names=list(case.payloads),
                                                    local_dir=str(folder), execute=True))
            assert result["status"] == "collected"
            assert _public(case, "vasp_assess", dict(key, execute=True))["scientific_qualification_passed"]

    before = [latest_task(key) for key in keys]
    case.calls.clear()
    hashed = []
    original = output_identity.collected_file_identity

    def observe(collection, **kwargs):
        hashed.append(collection["local_dir"])
        return original(collection, **kwargs)

    monkeypatch.setattr(output_identity, "collected_file_identity", observe)

    def read(**options):
        result = _public(case, "tasks", dict(project_root=case.arguments["project_root"],
                                             task_ids=[k["task_id"] for k in keys], view="results", **options))
        return {row["task_id"]: row for row in result["tasks"]}

    fields = ["collection_repair", "collection_repair.local_files", "next_call"]
    assert read()["changed"]["assessment_status"] == "accepted" and not hashed
    original_rows = read(fields=fields)
    assert original_rows["changed"]["collection_repair"]["status"] == "local_digests_match"
    outcar = Path(before[0]["context"]["workdir"]) / "OUTCAR"
    outcar.write_bytes(outcar.read_bytes().replace(b"11.0", b"15.0"))
    (Path(before[1]["context"]["workdir"]) / "CONTCAR").unlink()
    rows = read(fields=fields)
    for name, file, reason in (("changed", "OUTCAR", "changed"), ("missing", "CONTCAR", "missing")):
        row = rows[name]
        assert row["assessment_status"] == "accepted" and row["next_action"] == "review"
        assert row["collection_repair"]["local_files"][file] == reason
        assert "next_call" not in row and not row["can_promote_to_success"]
    assert rows["unbound"]["collection_repair"]["status"] == "retained_manifest_unavailable"
    assert [latest_task(key) for key in keys] == before and not case.calls


@pytest.mark.parametrize("science_source_case", [("assist", "full")], indirect=True)
def test_assessment_preview_preserves_workbench(science_source_case, monkeypatch):
    from project_tasks import latest_task, save_task_event

    case = science_source_case
    key = {k: case.arguments[k] for k in ("project_root", "task_id")}
    projection = Path(key["project_root"]) / ".chem-compute" / "workbench" / "projection.json"

    def snapshot():
        return projection.stat().st_mtime_ns, projection.read_bytes()

    save_task_event(case.arguments, action="reconcile", result=dict(
        status="observed", job_ids=["123"], scheduler_terminal_confirmed=True,
        accounting={"123": dict(state="COMPLETED", exit_code="0:0")},
    ))
    _collect(case, monkeypatch)
    case.calls.clear()
    before = snapshot()
    saved = _public(case, "vasp_assess", dict(key, execute=True))
    assert saved["status"] == "accepted" and saved["workbench_projection_updated"]
    after = snapshot()
    assert before[1] != after[1]
    record = latest_task(key)
    assert record["event_id"] == saved["event_id"]
    outcar = case.collected_directory / "OUTCAR"
    for changed in (False, True):
        if changed:
            outcar.write_bytes(outcar.read_bytes().replace(b"11.0", b"15.0"))
        for flags in ({}, {"execute": False}):
            result = _public(case, "vasp_assess", key | flags)
            if changed:
                assert "output_manifest_hash_mismatch" in result["blockers"]
            else:
                assert result["status"] == "accepted"
            assert "workbench_projection_updated" not in result
            assert snapshot() == after
            assert latest_task(key) == record
    assert not case.calls
