"""NEB facade integration; source fixtures are parser evidence, never a real run."""

from __future__ import annotations

import errno
import hashlib
import json
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import pytest
from _mcp_router_helpers import load_chem_mcp_server, load_mcp_module
from chem_compute_vasp.modeling import (
    LocalStructureSnapshot,
    NebInterpolationRequest,
    build_neb_candidate_path,
    interpolate_neb_candidates,
    review_neb_candidate_path,
)


@pytest.fixture
def neb_facade(monkeypatch, tmp_path):
    server = load_chem_mcp_server()
    project = tmp_path / "project"
    project.mkdir()
    potcar = project / "POTCAR.fixture"
    potcar.write_text("TITEL = PAW_PBE H 01Jan2000\nVRHFIN =H: s1\nEnd of Dataset\n")
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(project))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(evidence))
    monkeypatch.setenv("CHEM_COMPUTE_EXECUTION_MODE", "assist")
    monkeypatch.delenv("CHEM_COMPUTE_AUTHORIZATION_TICKET_ROOT", raising=False)
    initial = LocalStructureSnapshot.from_payload(
        structure_id="facade.initial",
        species=("H",),
        lattice_angstrom=((10, 0, 0), (0, 10, 0), (0, 0, 10)),
        fractional_coordinates=((0.1, 0.1, 0.1),),
    )
    final = initial.model_copy(
        update={
            "structure_id": "facade.final",
            "fractional_coordinates": ((0.15, 0.1, 0.1),),
        }
    )
    request = NebInterpolationRequest(
        request_id="facade-neb",
        initial_structure=initial,
        final_structure=final,
        intermediate_image_count=1,
    )
    path = build_neb_candidate_path(request, interpolate_neb_candidates(request))
    bundle = project / "03_计算" / "Cu111_反应路径_01"
    bundle.parent.mkdir()
    arguments = {
        "project_root": str(project),
        "task_id": "facade-neb",
        "engine": "vasp",
        "task_family": "neb",
        "backend": "local",
        "workdir": str(bundle),
        "local_bundle_dir": str(bundle),
        "neb_path": path.model_dump(mode="json"),
        "execute": False,
        "input_bundle_arguments": {
            "potcar_path": str(potcar), "defer_potcar": True, "prefer_vaspkit": False,
        },
    }
    monkeypatch.setattr(
        load_mcp_module('mcp_project_preparation'),
        "chem_compute_real_run_preflight",
        lambda _: {"status": "planned", "blockers": [], "side_effects_executed": False},
    )
    return SimpleNamespace(
        server=server,
        project=project,
        bundle=bundle,
        arguments=arguments,
        path=path,
        review=review_neb_candidate_path(path),
    )


def _image_data(case):
    contents = {item["image_id"] + "/POSCAR": item["poscar_content"].encode()
                for item in case.review["images"]}
    identity = {name: {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
                for name, data in contents.items()}
    return contents, identity


@pytest.mark.parametrize("restart", [False, True])
def test_remote_band_requires_complete_transport_and_exact_image_set(neb_facade, monkeypatch, restart):
    band = load_mcp_module("servers.vasp_neb_band")
    contents, identity = _image_data(neb_facade)
    snapshot = {
        "incar": "IMAGES = 1\n", "kpoints": "mesh\n0\nGamma\n1 1 1\n",
        "images": {name[:2]: {"poscar": value.decode()} for name, value in contents.items()},
    }
    for name in ("INCAR", "KPOINTS"):
        identity[name] = {"sha256": hashlib.sha256(snapshot[name.lower()].encode()).hexdigest()}
    record = {
        "context": {"engine": "vasp", "backend": "remote", "task_family": "neb",
                    "target": "cluster.fixture", "remote_root": "/validation",
                    "remote_workdir": "/validation/band"},
        "job_ids": ["523"], "input_identity": identity,
    }
    good = {"status": "completed", "exit_code": 0, "stdout": json.dumps(snapshot)}
    monkeypatch.setattr(band, "run_remote_snapshot_process", lambda **kw: receipt)
    receipt = good
    assert band._remote_band(record, restart, 3, restart) == snapshot
    for fault in ({"exit_code": 1}, {"exit_code": False}, {"timed_out": True},
                  {"stderr_truncated": True}, {"failure_class": "remote_disconnected"}):
        receipt = {**good, **fault}
        with pytest.raises(ValueError, match="neb_snapshot_failed"):
            band._remote_band(record, restart, 3, restart)
    for incomplete in (None, {"status": "completed", "stdout": good["stdout"]}):
        receipt = incomplete
        with pytest.raises(ValueError, match="neb_snapshot_failed"):
            band._remote_band(record, restart, 3, restart)
    for broken in (None, {"images": []}, {**snapshot, "images": []},
                   {**snapshot, "images": {**snapshot["images"], "01": {}}},
                   {**snapshot, "images": {k: v for k, v in snapshot["images"].items() if k != "01"}},
                   {**snapshot, "images": {**snapshot["images"], "01": None}}):
        receipt = {**good, "stdout": json.dumps(broken)}
        with pytest.raises(ValueError, match="neb_snapshot_invalid"):
            band._remote_band(record, restart, 3, restart)
    receipt = good
    identity["01/POSCAR"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="neb_parent_input_changed:01/POSCAR"):
        band._remote_band(record, restart, 3, restart)


def test_neb_potcar_verifies_remote_images_without_local_manifest(neb_facade, monkeypatch):
    case = neb_facade
    contents, identity = _image_data(case)
    contents["neb-path.json"] = case.path.model_dump_json().encode()
    identity.update({name: {"sha256": "a" * 64} for name in ("INCAR", "POSCAR", "KPOINTS")})
    intent = SimpleNamespace(arguments={"remote_root": "/example"}, nested_preflight={}, input_bundle_arguments={},
                             remote_workdir="/example/neb", local_bundle_path=case.bundle,
                             neb_contents=contents, candidate_source_path=None)
    monkeypatch.setattr("servers.vasp_submit_authorization.validate_vasp_mutation_authorization",
                        lambda *args, **kw: {"status": "authorized"})
    monkeypatch.setattr(load_mcp_module("project_vasp"), "stage_remote_inputs",
                        lambda *_: {"readback_verified": True, "input_identity": identity})

    def generate(**_):
        return {"status": "ok", "result": {
            "status": "written", "output": {"sha256": "b" * 64, "byte_size": 4},
            "verification": {"status": "ok", "potcar_sha256": "b" * 64}}}

    stage = load_mcp_module("mcp_vasp_staging")._stage_remote_potcar
    options = dict(project_root=case.project, target="example", delegate=generate, remote_executor=None)
    assert stage(intent, None, {}, **options) is None
    identity["01/POSCAR"]["sha256"] = "c" * 64
    assert stage(intent, None, {}, **options)[0]["status"] == "blocked"


def test_neb_restore_preserves_endpoint_roles_and_binds_output(neb_facade, monkeypatch):
    case = neb_facade
    case.bundle.mkdir()
    _, identity = _image_data(case)
    saved = {"name": "01/OUTCAR", "sha256": "a" * 64, "remote_sha256": "a" * 64, "bytes": 4}
    task = {"calculation_id": "band", "context": dict(case.arguments, target="example", remote_workdir="/example"),
            "retained_vasp_collection": {"task_id": "facade-neb", "calculation_id": "band", "target": "example",
                                         "remote_workdir": "/example", "artifacts": [saved]},
            "input_identity": identity}
    monkeypatch.setattr(load_mcp_module("project_tasks"), "latest_task", lambda _: task)
    snapshot = SimpleNamespace(directory=case.bundle, identity={"01/OUTCAR": {"sha256": saved["sha256"], "bytes": 4}})
    restore = load_mcp_module("mcp_vasp_parse")._restore_neb_images
    args = (case.project, "facade-neb", {"remote_workdir": "/example"}, snapshot)
    assert restore(*args) == identity
    assert (case.bundle / "00/POSCAR").exists() and (case.bundle / "02/POSCAR").exists()
    task["calculation_id"] = "resubmitted"
    with pytest.raises(ValueError, match="path_binding_mismatch"):
        restore(*args)
    task["calculation_id"] = "band"
    saved["remote_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="output_binding_mismatch"):
        restore(*args)
    saved["remote_sha256"] = saved["sha256"]
    identity["02/POSCAR"]["sha256"] = "c" * 64
    with pytest.raises(ValueError, match="image_hash_mismatch"):
        restore(*args)


def test_neb_saddle_task_binding_rejects_stale_or_unbound_images(neb_facade, monkeypatch):
    from servers.vasp_family_checks import _project_saddle_runs

    from chem_compute_ops import project_task_store

    case = neb_facade
    case.bundle.mkdir()
    contents, identity = _image_data(case)
    for name, data in {**contents, "POSCAR": contents["00/POSCAR"], "KPOINTS": b"gamma", "INCAR": b"IMAGES=1"}.items():
        file = case.bundle / name
        file.parent.mkdir(exist_ok=True)
        file.write_bytes(data)
        identity[name] = {"sha256": hashlib.sha256(data).hexdigest()}
    identity["POTCAR"] = {"sha256": "a" * 64}
    context = {"engine": "vasp", "target": "sample", "remote_workdir": "/example", "local_bundle_dir": str(case.bundle)}
    collection = {"task_id": "band", "calculation_id": "one", "target": "sample", "remote_workdir": "/example",
                  "directory_relative": str(case.bundle.relative_to(case.project))}
    record = dict(calculation_id="one", scheduler_terminal_confirmed=True, retained_vasp_collection=collection,
                  context=context, input_identity=identity, preparation_plan={"local_hashes": {"POTCAR": "a" * 64}})
    monkeypatch.setattr(project_task_store, "selected_latest_tasks", lambda _: [record])
    args = (case.bundle, {"project_tasks": {"path": "band"}}, "neb", "acceptance", {})
    assert _project_saddle_runs(*args)[0]["path"] == case.bundle
    record["calculation_id"] = "two"
    with pytest.raises(ValueError, match="unbound_saddle_task"):
        _project_saddle_runs(*args)
    record["calculation_id"] = "one"
    del identity["01/POSCAR"]
    with pytest.raises(ValueError, match="saddle_task_input_changed"):
        _project_saddle_runs(*args)


def test_restart_defer_is_only_a_remote_preview_default(neb_facade, monkeypatch):
    compiler = load_mcp_module("mcp_vasp_input_compile")
    monkeypatch.setattr(compiler, "local_vaspkit_pbe_library", lambda: {})
    intent = SimpleNamespace(
        arguments={"neb_path": {"operation": "neb_contcar_restart"}}, input_bundle_arguments={},
        nested_preflight={}, remote_input_sources={}, execute=False, remote_workdir="/example",
        local_bundle_path=neb_facade.bundle, explicit_local_poscar=None, local_poscar_exists=False,
        inline_poscar="test",
    )
    plan, error = compiler._plan_potential_inputs(intent, backend="remote")
    assert not error and plan.remote_potcar_generation
    assert compiler._plan_potential_inputs(intent, backend="local")[0] is None
    intent.execute = True
    assert compiler._plan_potential_inputs(intent, backend="remote")[0] is None
    intent.execute = False
    intent.input_bundle_arguments = {"defer_potcar": False}
    assert compiler._plan_potential_inputs(intent, backend="remote")[0] is None
    intent.input_bundle_arguments = {"potcar_path": str(neb_facade.project / "POTCAR.fixture")}
    plan, error = compiler._plan_potential_inputs(intent, backend="remote")
    assert not error and not plan.remote_potcar_generation


def test_neb_diagnosis_restart_and_batch_skills_stdio(neb_facade):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from jsonschema import validate

    root = neb_facade.project
    parent = root / "03_计算/band_01"
    for image in neb_facade.review["images"]:
        path = parent / image["image_id"]
        path.mkdir(parents=True)
        (path / "POSCAR").write_text(image["poscar_content"])
    (parent / "INCAR").write_text("IMAGES=1\nENCUT=450\nEDIFFG=-0.03\nIBRION=1\nPOTIM=0.1\nSPRING=-5\nLCLIMB=F\n")
    (parent / "KPOINTS").write_text("mesh\n0\nGamma\n2 2 1\n0 0 0\n")
    image = parent / "01"
    (image / "CONTCAR").write_bytes((image / "POSCAR").read_bytes())
    (image / "OSZICAR").write_text(" 1 F= -1 E0= -1 mag= 0\n 2 F= -2 E0= -2 mag= 1.5\n")
    (image / "OUTCAR").write_text(
        " Iteration 2( 4)\n magnetization (x)\n # of ion s p d tot\n ----\n 1 0 0 -0.4 -0.4\n ----\n"
        " tot 0 0 -0.4 -0.4\n POSITION TOTAL-FORCE\n ---\n 1 1 1 0.8 0 0\n ---\n"
        " free  energy TOTEN = -2.000000 eV\n NEB: Tangent\n ---\n 1 0 0\n ---\n"
        " NEB: projections on to tangent (spring, REAL) 0.012 0.8\n FORCES: max atom, RMS 0.012 0.01\n"
        " Iteration 3( 1)\n" + " DAV\n"*3000)
    skill = "chem-vasp-real-compute-runbook"
    diagnose = skill_example(skill, "vasp_neb_band_diagnostics")
    diagnose["arguments"]["project_root"] = str(root)
    prepare = skill_example(skill, "chem_compute_project_prepare", case="neb_restart")
    prepare["project_root"] = str(root)
    batch = skill_example("chem-real-compute-orchestration", "chem_compute_project_batch", case="shared_vasp")
    batch["project_root"] = str(root)
    for row in batch["tasks"]:
        values = row["input_bundle_arguments"]
        values["poscar_path"] = values["poscar_path"].replace("/project/", str(root)+"/")
    with start_mcp_server("compute") as process:
        initialize_mcp(process)
        assert "vasp" in call_mcp_tool(process, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
        query = {"server": "vasp", "tools": [diagnose["tool"]], "detail": "full"}
        tool, = call_mcp_tool(process, "chem_compute_list_tools", query, 3)["tools"]
        validate(diagnose["arguments"], tool["inputSchema"])
        result = call_mcp_tool(process, "chem_compute_call_tool", diagnose, 4)["result"]
        assert result["common_step"] == 2 and result["force_ratio"] == pytest.approx(0.4)
        assert result["images"][0]["magnetization_change_mu_b"] == 1.5
        assert result["images"][0]["local_moments"]["atoms"][0]["history_mu_b"] == [None, -0.4]
        assert "defer_potcar" not in prepare["input_bundle_arguments"]
        assert result["images"][0]["atoms"][0]["atom_1based"] == 1
        plan = call_mcp_tool(process, "chem_compute_project_prepare", prepare, 5)
        assert plan["status"] == "planned", str(plan)[:1200]
        assert not plan["execution_performed"]
        assert plan["prepare_stages"]["remote_potcar_source"] == "vaspkit_default"
        receipt = plan["neb_restart"]
        assert receipt["parent_grid"]["mesh"] == [2, 2, 1]
        assert receipt["incar_overrides"]["ENCUT"] == {"before": "450", "after": 480}
        assert receipt["path_sha256"] == plan["prepare_stages"]["neb_review"]["path_sha256"]
        potcar = root / "POTCAR.fixture"
        original = potcar.read_bytes()
        explicit = {**prepare, "input_bundle_arguments": {
            **prepare["input_bundle_arguments"], "potcar_path": str(potcar), "potential_family": "PBE",
        }}
        checked = call_mcp_tool(process, "chem_compute_project_prepare", explicit, 10)
        assert checked["status"] == "planned", checked.get("blockers")
        assert not checked["execution_performed"] and not Path(checked["workdir"]).exists()
        assert checked["neb_restart"]["contcar_sha256"] == receipt["contcar_sha256"]
        stages = checked["prepare_stages"]
        assert "remote_potcar_source" not in stages
        assert stages["local_potcar_identity"]["sha256"] == hashlib.sha256(original).hexdigest()
        assert "VRHFIN" not in json.dumps(checked) and potcar.read_bytes() == original
        for index, (raw, issue) in enumerate((
            (original.replace(b"=H:", b"=O:"), "potcar_symbol_order_mismatch"),
            (original.split(b"End of Dataset")[0], "potcar_dataset_terminator_mismatch"),
            (original.replace(b"PAW_PBE", b"PAW_LDA"), "potential_family_mismatch"),
        ), 11):
            invalid = root / f"wrong-{index}.fixture"
            invalid.write_bytes(raw)
            explicit["input_bundle_arguments"]["potcar_path"] = str(invalid)
            rejected = call_mcp_tool(process, "chem_compute_project_prepare", explicit, index)
            assert rejected["status"] == "blocked" and issue in rejected["blockers"]
            assert not rejected["execution_performed"] and not Path(checked["workdir"]).exists()
        grouped = {**batch, "tasks": [prepare]}
        preview = call_mcp_tool(process, "chem_compute_project_batch", grouped, 9)
        assert preview["status"] == "completed", str(preview)[:1000]
        nested = preview["tasks"][0]["preparation"]
        assert nested["neb_restart"]["path_sha256"] == receipt["path_sha256"]
        assert "images" not in nested["prepare_stages"]["neb_review"]
        prepare["neb_restart"]["expected_step"] = 3
        blocked = call_mcp_tool(process, "chem_compute_project_prepare", prepare, 6)
        assert "neb_restart_ionic_step_mismatch:01" in blocked["blockers"]
        prepare["neb_restart"]["expected_step"] = 2
        (parent / "INCAR").write_text((parent / "INCAR").read_text().replace("LCLIMB=F", ""))
        blocked = call_mcp_tool(process, "chem_compute_project_prepare", prepare, 8)
        assert "neb_inheritance_requires_explicit_profile_values:LCLIMB" in blocked["blockers"]
        result = call_mcp_tool(process, "chem_compute_project_batch", batch, 7)
        assert result["status"] == "completed", str(result)[:1400]
        assert len(result["tasks"]) == 2
        assert all(not item["submission_attempted"] for item in result["tasks"])


def test_materialized_neb_restart_preserves_inputs_and_applies_overrides(neb_facade):
    case = neb_facade
    source = case.project / "03_计算/parent_01"
    for image in case.review["images"]:
        path = source / image["image_id"]
        path.mkdir(parents=True)
        (path / "POSCAR").write_text(image["poscar_content"])
    contcar = (source / "01/POSCAR").read_text().replace("0.1250000000000000", "0.1300000000000000")
    (source / "01/CONTCAR").write_text(contcar)
    (source / "01/OSZICAR").write_text(" 2 F= -2 E0= -2\n")
    (source / "INCAR").write_text(
        "IMAGES = 1\nENCUT = 450 # 原有截断能\nEDIFF = 1E-6 # 保持电子能量精度\n"
        "POTIM = 0.1 # 保持原有离子步长\nIBRION = 1 # 保持原有优化器\n"
        "SPRING = -5 # 保持路径间距\nLCLIMB = False # 普通弹性带\n")
    (source / "KPOINTS").write_text("mesh\n0\nGamma\n2 2 1\n0 0 0\n")
    args = {k: v for k, v in case.arguments.items() if k != "neb_path"}
    args.update(neb_restart=dict(source_dir=str(source), expected_step=2, inherit_settings=True), execute=True,
                input_bundle_arguments={"potcar_path": str(case.project / "POTCAR.fixture"),
                                        "incar_overrides": {"ENCUT": 480},
                                        "parameter_reasons": {"ENCUT": "提高截断能以核对路径基组误差。"}})
    for key, entries, reason in [
        ("incar_overrides", {"encut": 350, "ENCUT": 480}, "duplicate_incar_tag:ENCUT"),
        ("parameter_reasons", {"encut": "旧依据", "ENCUT": "新依据"}, "duplicate_incar_tag:ENCUT"),
        ("parameter_reasons", {"ENCUT": "basis accuracy check"}, "incar_parameter_reason_requires_chinese:ENCUT"),
    ]:
        invalid = {**args["input_bundle_arguments"], key: entries}
        rejected = case.server.chem_compute_project_prepare({**args, "input_bundle_arguments": invalid})
        assert rejected["status"] == "blocked" and reason in rejected["blockers"]
        assert not case.bundle.exists()
    result = case.server.chem_compute_project_prepare(args)
    assert result["status"] == "planned", str(result)[:1100]
    assert "ENCUT = 480" in (case.bundle / "INCAR").read_text()
    assert "POTIM = 0.1" in (case.bundle / "INCAR").read_text()
    assert "EDIFF = 1E-6" in (case.bundle / "INCAR").read_text()
    assert "2 2 1" in (case.bundle / "KPOINTS").read_text()
    path = json.loads((case.bundle / "neb-path.json").read_text())
    assert path["operation"] == "neb_contcar_restart"
    assert path["candidates"][0]["structure"]["fractional_coordinates"][0][0] == pytest.approx(0.13)
    assert (source / "01/CONTCAR").read_text() == contcar


def test_neb_prepare_preview_runs_real_compiler_and_review_without_input_writes(neb_facade, monkeypatch):
    case = neb_facade
    generated_incar = []
    delegate = case.server.lifecycle_delegate_tool

    def capture_compiler(**kwargs):
        result = delegate(**kwargs)
        if kwargs["tool"] == "vasp_input_bundle_compile":
            assert not result["result"].get("blockers"), result["result"].get("blockers")
            generated_incar.append(result["result"]["files"]["INCAR"]["content"])
        return result

    monkeypatch.setattr(load_mcp_module('mcp_lifecycle_preflight'), "lifecycle_delegate_tool", capture_compiler)
    monkeypatch.setattr(load_mcp_module('mcp_project_adapters'), "lifecycle_delegate_tool", capture_compiler)
    monkeypatch.setattr(load_mcp_module('mcp_project_preparation'), "lifecycle_delegate_tool", capture_compiler)
    result = case.server.chem_compute_project_prepare(case.arguments)
    assert result["status"] == "planned", result
    assert result["execution_performed"] is False
    assert not case.bundle.exists()
    stages = result["prepare_stages"]
    assert stages["neb_review"]["status"] == "ok"
    assert stages["neb_review"]["path_sha256"] == case.path.content_sha256
    assert stages["local_generation"]["profile"] == "neb"
    assert stages["local_generation"]["files"]["INCAR"]["written"] is False
    assert "IMAGES = 1" in generated_incar[0]
    assert "content" not in stages["local_generation"]["files"]["INCAR"]
    assert "IMAGES" not in stages["local_generation"]["missing_incar_parameter_reasons"]
    assert "ENCUT" in stages["local_generation"]["missing_incar_parameter_reasons"]


def test_neb_prepare_public_schema_accepts_project_lease_fields(neb_facade):
    case = neb_facade
    tool = next(
        item for item in case.server.compute_router_tools()
        if item.name == "chem_compute_project_prepare"
    )
    errors = case.server.validate_mcp_arguments(
        tool.input_schema,
        {
            "task_id": "neb-authorized-prepare",
            "engine": "vasp",
            "project_lease_path": str(case.project / "lease.yaml"),
            "lease_id": "neb-prepare",
        },
    )
    assert errors == []


def test_neb_prepare_execute_writes_exact_images_when_hardlinks_are_unsupported(
    neb_facade, monkeypatch
):
    case = neb_facade
    source = case.project / "potcar-fixture"
    source.write_text("TITEL = PAW_PBE H 01Jan2000\nVRHFIN =H: s1\nEnd of Dataset\n")
    import chem_compute_core.file_output

    def unsupported_hardlink(*_args, **_kwargs):
        raise OSError(errno.ENOTSUP, "hard links are unsupported by this filesystem")

    monkeypatch.setattr(chem_compute_core.file_output.os, "link", unsupported_hardlink)
    rejected = case.server.chem_compute_project_prepare(
        {
            **case.arguments,
            "execute": True,
            "input_bundle_arguments": {"potcar_path": str(source)},
        }
    )
    assert rejected["status"] == "blocked", rejected
    generation = rejected["prepare_stages"]["local_generation"]
    assert generation["blockers"] == ["missing_incar_parameter_reasons"]
    assert set(generation["missing_incar_parameter_reasons"]) == {
        "ENCUT", "EDIFF", "IBRION", "POTIM", "LCLIMB", "SPRING",
    }
    assert not case.bundle.exists()
    result = case.server.chem_compute_project_prepare(
        {
            **case.arguments,
            "execute": True,
            "input_bundle_arguments": {
                "potcar_path": str(source),
                "parameter_reasons": {
                    "ENCUT": "每张图像沿用氢原子的相同截断能以固定比较路径能量时的基组。",
                    "EDIFF": "各图像采用同一电子收敛阈值以统一电子误差控制标准。",
                    "IBRION": "用该路径测试指定的简化动力学积分器处理图像坐标。",
                    "POTIM": "用该路径测试指定的短积分步长限制每一步位移。",
                    "LCLIMB": "使路径上能量最高的中间图像向鞍点爬升。",
                    "SPRING": "通过同一弹簧参数维持两端点之间图像的间隔。",
                },
            },
        }
    )
    assert result["status"] == "planned", result
    assert result["prepare_stages"]["local_generation"]["status"] == "compiled"
    assert result["files_written"] is True
    assert result["execution_performed"] is True
    for image in case.review["images"]:
        assert (case.bundle / image["image_id"] / "POSCAR").read_bytes() == image[
            "poscar_content"
        ].encode()
    assert json.loads((case.bundle / "neb-path.json").read_text()) == case.arguments["neb_path"]
    assert (case.bundle / "POSCAR").read_bytes() == (case.bundle / "00/POSCAR").read_bytes()
    assert "IMAGES = 1" in (case.bundle / "INCAR").read_text()


@pytest.mark.parametrize("fault", ["images", "family", "sidecar", "endpoint_hash"])
def test_neb_prepare_rejects_identity_or_image_setting_before_writing(neb_facade, fault):
    case = neb_facade
    arguments = json.loads(json.dumps(case.arguments))
    arguments["execute"] = True
    if fault == "images":
        arguments["input_bundle_arguments"]["incar_overrides"] = {"IMAGES": 2}
    elif fault == "family":
        arguments["input_bundle_arguments"]["task_family"] = "static"
    elif fault == "sidecar":
        case.bundle.mkdir()
        (case.bundle / "neb-path.json").write_text("preserve conflicting file\n")
    else:
        arguments["neb_path"]["request"]["final_structure"]["content_sha256"] = "0" * 64
    result = case.server.chem_compute_project_prepare(arguments)
    assert result["status"].lower() in {"blocked", "block"}, result
    assert not (case.bundle / "INCAR").exists()
    assert not (case.bundle / "00").exists()
    if fault == "sidecar":
        assert (case.bundle / "neb-path.json").read_text() == "preserve conflicting file\n"
    else:
        assert not case.bundle.exists()


@pytest.fixture
def neb_collection(neb_facade, monkeypatch):
    case = neb_facade
    fixture = (
        Path(__file__).resolve().parents[2]
        / "chem_compute_vasp/src/chem_compute_vasp/reference_fixtures/neb_project_qualification"
    )
    names = ["INCAR"]
    for image_id in ("00", "01", "02"):
        names.extend(f"{image_id}/{name}" for name in ("POSCAR", "OSZICAR", "OUTCAR"))
    names.append("01/CONTCAR")
    contents = {name: (fixture / name).read_bytes() for name in names}
    arguments = {
        "project_root": str(case.project),
        "task_id": "fixture-neb-collection",
        "engine": "vasp",
        "task_family": "neb",
        "backend": "remote",
        "target": "cluster.fixture",
        "remote_root": "/validation",
        "remote_workdir": "/validation/fixture-neb-collection",
        "artifact_names": names,
        "local_dir": "03_计算/fixture_neb_01",
        "analysis_kind": "neb",
        "execute": True,
    }
    import project_tasks

    project_tasks.save_task_event(
        arguments, action="submit", result={"status": "submitted", "job_id": "123"}
    )
    calls = []

    def relative(remote_path):
        return str(PurePosixPath(remote_path).relative_to(arguments["remote_workdir"]))

    def resolve(target, path, **kwargs):
        calls.append("resolve")
        return {"status": "completed", "path": path}

    def checksum(arguments):
        calls.append("checksum")
        data = contents[relative(arguments["path"])]
        digest = hashlib.sha256(data).hexdigest()
        return {"status": "completed", "stdout": f"{digest}  {arguments['path']}\n"}

    def transfer(arguments):
        calls.append("transfer")
        destination = Path(arguments["local_path"])
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(contents[relative(arguments["remote_path"])])
        return {
            "status": "completed",
            "local_path": str(destination),
            "resolved_remote_path": arguments["remote_path"],
        }

    monkeypatch.setattr(load_mcp_module("mcp_project_results"), "resolve_remote_transfer_source", resolve)
    monkeypatch.setattr(load_mcp_module("mcp_project_results"), "remote_checksum", checksum)
    monkeypatch.setattr(load_mcp_module("mcp_project_results"), "remote_transfer_get", transfer)
    case.collection_arguments = arguments
    case.contents = contents
    case.calls = calls
    case.output = case.project / arguments["local_dir"]
    return case


def assert_reusable_observation(result):
    from chem_compute_vasp.neb_observation import VaspNebObservation

    raw = result["analysis_result"]
    assert "chem-output-parse-" not in json.dumps(raw)
    if isinstance(raw["transport_receipt"]["observations"], dict):
        assert raw["transport_receipt"]["observations"]["record_ref"]
        assert raw["requested_workdir"] == "."
        assert all(row["requested_workdir"] == row["image_id"] for row in raw["images"])
        return
    parsed = VaspNebObservation.model_validate(raw)
    assert "paths_relative_to_verified_snapshot" in parsed.limitations
    assert parsed.requested_workdir == "."
    assert all(image.requested_workdir == image.image_id for image in parsed.images)
    for item in parsed.transport_receipt.observations:
        if item.requested_path:
            assert not PurePosixPath(item.requested_path).is_absolute()
            assert ".." not in PurePosixPath(item.requested_path).parts
        if item.exists is False:
            assert item.resolved_path is None
    assert (Path(result["source_dir"]) / parsed.images[1].requested_workdir / "OUTCAR").is_file()


def test_neb_nested_collection_reaches_actual_parser_and_reuses_retained_bytes(neb_collection):
    case = neb_collection
    collected = case.server.chem_compute_project_collect(case.collection_arguments)
    assert collected["status"] in {"ok", "collected"}, collected
    assert collected["vasp_collection"]["collection_status"] == "completed"
    for artifact in collected["vasp_collection"]["artifacts"]:
        assert (
            artifact["local_sha256"] == hashlib.sha256(case.contents[artifact["name"]]).hexdigest()
        )
    calls = list(case.calls)
    # A new session may only know the task ID. Keep the image tree and
    # never downgrade the calculation to a scalar read of the root INCAR.
    restored = {k: case.collection_arguments[k] for k in ("project_root", "task_id", "execute")}
    for request in (case.collection_arguments, restored, {**restored, "analysis_kind": "output", "receipt_detail": "full"}):
        result = case.server.chem_compute_project_analyze(request)
        assert result["status"] == "ok", result
        assert result["output_origin"] == "collected"
        assert result["parser_contract"] == "chem_compute_vasp.neb_observation.v1"
        assert_reusable_observation(result)
        assert result["source_mode"] == "real.local"
        assert result["output_parsed"] is True
        assert result["analysis_result"]["status"] == "completed"
        assert len(result["analysis_result"]["images"]) == 3
        assert set(result["output_identity"]) == set(case.contents)
        assert result["scientific_qualification_passed"] is False
        assert result["publication_ready"] is False
    assert case.calls == calls


@pytest.mark.parametrize("separate_endpoints,unfinished", [(True, True), (True, False), (False, True)])
def test_neb_readable_images_remain_diagnostic_only(neb_collection, separate_endpoints, unfinished):
    case = neb_collection
    if separate_endpoints:
        for image in ("00", "02"):
            for name in ("OUTCAR", "OSZICAR"):
                case.contents.pop(f"{image}/{name}")
    if unfinished:
        case.contents["01/OUTCAR"] = case.contents["01/OUTCAR"].replace(b"reached required accuracy", b"")
    case.collection_arguments["artifact_names"] = list(case.contents)
    collected = case.server.chem_compute_project_collect(case.collection_arguments)
    assert collected["vasp_collection"]["collection_status"] == "completed"
    calls = list(case.calls)
    result = case.server.chem_compute_project_analyze(case.collection_arguments)
    assert result["status"] == "partial"
    assert result["output_parsed"] is True and result["output_parse_scope"] == "internal_images"
    assert_reusable_observation(result)
    assert result["neb_readout"] == {
        "common_step": 7, "internal_image_count": 1,
        "missing_endpoint_outputs": ["00", "02"] if separate_endpoints else [],
        "unconverged_images": ["01"] if unfinished else [],
    }
    assert Path(result["source_dir"]).samefile(case.output)
    assert result["analysis_result"]["images"][1]["final_energy_ev"] == pytest.approx(-255.97297811)
    assert result["blockers"] and set(result["blockers"]) == set(result["analysis_result"]["parser_blockers"])
    assert result["scientific_qualification_passed"] is False and result["publication_ready"] is False
    assert "势垒" in result["next_step"]
    assert case.calls == calls


@pytest.mark.parametrize("fault", ["bad_force", "bad_incar", "pending_scf", "fatal"])
def test_neb_diagnostic_scope_rejects_damaged_image_or_ambiguous_input(neb_collection, fault):
    case = neb_collection
    for image in ("00", "02"):
        for name in ("OUTCAR", "OSZICAR"):
            case.contents.pop(f"{image}/{name}")
    if fault == "bad_force":
        case.contents["01/OUTCAR"] = case.contents["01/OUTCAR"].replace(b"TOTAL-FORCE", b"broken")
    elif fault == "bad_incar":
        case.contents["INCAR"] += b"\nIMAGES=2;IMAGES=1\n"
    elif fault == "pending_scf":
        case.contents["01/OSZICAR"] += b"\n DAV:   1    -3.0   0.1\n"
    else:
        case.contents["01/OUTCAR"] += b"\n BRMIX: very serious problems\n"
    case.collection_arguments["artifact_names"] = list(case.contents)
    case.server.chem_compute_project_collect(case.collection_arguments)
    result = case.server.chem_compute_project_analyze(case.collection_arguments)
    assert result["status"] == "blocked" and result["blockers"]
    assert not result.get("output_parsed") and "neb_readout" not in result


def test_neb_only_aligned_finite_rows_are_readable(neb_collection):
    from mcp_vasp_parse import _neb_internal_readout

    case = neb_collection
    case.contents.pop("00/OSZICAR")
    case.contents.pop("00/OUTCAR")
    case.collection_arguments["artifact_names"] = list(case.contents)
    case.server.chem_compute_project_collect(case.collection_arguments)
    result = case.server.chem_compute_project_analyze(case.collection_arguments)
    observation = result["analysis_result"]
    initial, middle, final = observation["images"]
    second = dict(middle, image_id="02")
    ids = ["00", "01", "02", "03"]
    observation = {**observation, "images": [initial, middle, second, dict(final, image_id="03")]}
    assert _neb_internal_readout(observation, ids)["internal_image_count"] == 2
    for fault in ({"ionic_step": 8}, {"ionic_step": True}, {"max_force_ev_per_ang": None},
                  {"final_energy_ev": float("nan")}, {"runtime_fatal_status": "observed"},
                  {"role": "final"}, {"image_id": "01"}):
        observation["images"][2] = {**second, **fault}
        assert _neb_internal_readout(observation, ids) is None


def test_neb_local_import_reaches_actual_parser_with_optional_missing_root_files(neb_collection):
    case = neb_collection
    imported = case.project / "imported-neb-fixture"
    for name, data in case.contents.items():
        destination = imported / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    result = case.server.chem_compute_project_analyze(
        {
            "project_root": str(case.project),
            "task_id": "imported-neb-fixture",
            "engine": "vasp",
            "task_family": "neb",
            "backend": "local",
            "analysis_kind": "neb",
            "vasp_output_dir": str(imported),
            "receipt_detail": "full",
            "execute": True,
        }
    )
    assert result["status"] == "ok", result
    assert result["output_origin"] == "local_import"
    assert result["analysis_result"]["status"] == "completed"
    assert len(result["analysis_result"]["images"]) == 3
    assert_reusable_observation(result)
    assert result["scientific_qualification_passed"] is False
    assert not case.calls


def test_neb_retained_image_hash_drift_blocks_before_parser_or_download(
    neb_collection, monkeypatch
):
    case = neb_collection
    collected = case.server.chem_compute_project_collect(case.collection_arguments)
    assert collected["status"] in {"ok", "collected"}, collected
    image = case.output / "01/OUTCAR"
    image.write_bytes(image.read_bytes() + b"changed after collection\n")
    calls = list(case.calls)
    monkeypatch.setattr(
        load_mcp_module('mcp_lifecycle_collect'),
        "lifecycle_delegate_tool",
        lambda **kwargs: pytest.fail("hash drift must block before parser"),
    )
    monkeypatch.setattr(
        load_mcp_module('mcp_project_adapters'),
        "lifecycle_delegate_tool",
        lambda **kwargs: pytest.fail("hash drift must block before parser"),
    )
    monkeypatch.setattr(
        load_mcp_module('mcp_project_results'),
        "lifecycle_delegate_tool",
        lambda **kwargs: pytest.fail("hash drift must block before parser"),
    )
    result = case.server.chem_compute_project_analyze(case.collection_arguments)
    assert result["status"].lower() in {"blocked", "block"}, result
    assert not result.get("analysis_id")
    assert not result.get("output_identity")
    assert case.calls == calls


def test_partial_neb_collection_reopens_numbered_scope_without_remote_checks(neb_collection, monkeypatch):
    from chem_compute_ops.project_task_store import latest_task, save_task_event
    from chem_compute_ops.task_record_storage import (
        incomplete_collection_names,
        interrupted_artifact_names,
    )

    case = neb_collection
    args = case.collection_arguments
    save_task_event(args, action="status", result={
        "status": "completed", "job_ids": ["123"], "scheduler_terminal_confirmed": True,
        "scheduler_identity_verified": True, "scheduler_states": ["COMPLETED"],
    })
    ports = load_mcp_module("mcp_project_results")
    resolve = ports.resolve_remote_transfer_source

    def source(target, path, **kwargs):
        if path.endswith("/01/OUTCAR"):
            return {"status": "failed", "exit_code": 65, "stderr": "remote_transfer_read_block|source_missing"}
        if path.endswith("/02/OUTCAR"):
            return {"status": "timeout"}
        return resolve(target, path, **kwargs)

    monkeypatch.setattr(ports, "resolve_remote_transfer_source", source)
    collected = case.server.chem_compute_project_collect(args)
    assert collected["status"] == "blocked"
    calls = list(case.calls)
    record = latest_task(args)
    assert record["incomplete_collection"] == sorted(case.contents)
    legacy = dict(record, incomplete_collection=["INCAR"])
    assert incomplete_collection_names(legacy) == set(case.contents)
    unsafe = {"vasp_collection": {"expected": ["INCAR", "00/OUTCAR", "01/../OUTCAR", "03/secret", "/OUTCAR"]}}
    assert interrupted_artifact_names(unsafe) == {"INCAR"}
    assert interrupted_artifact_names(unsafe, neb=True) == {"INCAR", "00/OUTCAR"}

    (case.output / "00/OUTCAR").unlink()
    (case.output / "01/CONTCAR").write_bytes(b"")
    tools = case.server.build_tools("compute")

    def call(tool, arguments):
        response = case.server.invoke_mcp_tool("compute", tool, tools, arguments, execution_mode="assist")
        assert response["call_status"] == "ok", response.get("error")
        return response["payload"]

    row, = call("chem_compute_project_tasks", {
        "project_root": str(case.project), "view": "results", "job_ids": ["123"], "fields": ["collection_repair"],
    })["tasks"]
    repair = row["collection_repair"]
    scope = repair["collection"]
    assert scope["expected_names"] == sorted(case.contents)
    assert scope["inspect_fields"] == ["collection_repair"]
    assert scope["missing"] == ["01/OUTCAR"] and scope["unverified"] == ["02/OUTCAR"]
    assert scope["without_recorded_identity"] == ["01/OUTCAR", "02/OUTCAR"]
    check = repair["local_check"]
    files = call(check["tool"], check["arguments"])["files"]
    by_name = {Path(f["path"]).relative_to(case.output).as_posix(): f for f in files}
    assert by_name["00/OUTCAR"]["status"] == "missing"
    assert by_name["01/CONTCAR"]["size"] == 0
    preview = repair["preview"]
    assert preview["arguments"]["execute"] is False
    assert preview["arguments"]["artifact_names"] == args["artifact_names"]
    assert set(preview["arguments"]["expected_partial_sha256"]) == set(by_name) == set(record["output_identity"])
    assert call(preview["tool"], preview["arguments"])["status"] == "planned"
    assert case.calls == calls and latest_task(args)["event_id"] == record["event_id"]


def test_job_number_to_bound_neb_last_common_sample(neb_collection, monkeypatch):
    import project_tasks

    case = neb_collection
    args = case.collection_arguments
    # Image 01 is one step ahead. Comparing latest energies would pick image 02.
    case.contents.clear()
    case.contents["INCAR"] = b"IMAGES=2; EDIFFG=-0.02\n"
    for image in ("00", "01", "02", "03"):
        case.contents[image + "/POSCAR"] = b"test\n1\n10 0 0\n0 10 0\n0 0 10\nH O\n1 1\nDirect\n0.2 0 0\n0.8 0.8 0.8\n"
        if image in ("00", "03"):
            continue
        log = " vasp.6.2.1\n executed on Linux\n"
        summary = ""
        for step, energy in enumerate(([-1, -2] if image == "01" else [-1.5]), 1):
            summary += f" {step} F= {energy} E0= {energy}\n"
            log += (f" Iteration {step}( 1)\n POSITION TOTAL-FORCE\n ---\n 2 0 0 0.3 0 0\n 8 8 8 0 0 0\n ---\n"
                    f" total drift: 0 0 0\n free energy TOTEN = {energy} eV\n NEB: Tangent\n"
                    " NEB: projections on to tangent (spring, REAL) 0.03 0.3\n"
                    " FORCES: max atom, RMS 0.3 0.01\n LOOP+: cpu time 8: real time 1\n")
        case.contents[image + "/OSZICAR"] = summary.encode()
        case.contents[image + "/OUTCAR"] = log.encode()
    args["artifact_names"] = list(case.contents)
    project_tasks.save_task_event(args, action="status", result=dict(
        status="completed", job_ids=["123"], scheduler_terminal_confirmed=True,
    ))
    assert case.server.chem_compute_project_collect(args)["status"] == "collected"
    before = project_tasks.latest_task(args)
    case.calls.clear()
    tools = case.server.build_tools("compute")
    module = load_mcp_module("servers.vasp_neb_band")
    monkeypatch.setattr(module, "_remote_band", lambda *_: pytest.fail("must be offline"))

    def call(tool, arguments):
        response = case.server.invoke_mcp_tool("compute", tool, tools, arguments, execution_mode="assist")
        assert response["call_status"] == "ok", response.get("error")
        return response["payload"]

    def discover(q):
        return call("chem_compute_list_tools", dict(query=q, detail="index")).get("next_call", {})

    for q in ("作业号123的NEB路径最后一步哪张图能量最高\uff0c缺哪些文件\uff1f",
              "作业号123\uff0c上次算的路径最后一步哪张图最高\uff0c哪里缺原始输出\uff1f"):
        lookup = discover(q)
        assert lookup["tool"] == "chem_compute_project_tasks"
        assert lookup["arguments"]["job_ids"] == ["123"] and "execute" not in lookup["arguments"]
    for q in ("路径第123步哪张图最高", "作业号123 NEB 最高 unknown_parameter", "温度123度 NEB 最高",
              "模型编号123 作业NEB路径最高图像"):
        assert discover(q).get("tool") != "chem_compute_project_tasks"
    row, = call(**lookup)["tasks"]
    follow = row["collection_repair"]["next_call"]
    inputs = follow["arguments"]["arguments"]
    assert inputs == {"project_root": str(case.project), "collection_record_ref": row["task_record_ref"]}
    # Only recorded image files may enter the diagnostic snapshot.
    (case.output / "04").mkdir()
    band = call(**follow)["result"]
    assert band["common_step"] is None
    assert band["last_common_sample"]["highest_internal_images"] == ["01"]
    assert band["last_common_sample"]["step"] == 1
    assert not band["internal_energy_profile"]["barrier_verified"] and not band["can_promote_to_success"]
    assert band["source"]["output_identity"] == before["output_identity"]
    for extra in (dict(parent_task_id=args["task_id"]), dict(source_dir=args["local_dir"]),
                  dict(collection_record_ref=row["task_record_ref"].rsplit("/", 1)[0])):
        spec = dict(follow["arguments"], arguments={**inputs, **extra})
        assert call(follow["tool"], spec)["result"]["status"] == "blocked"
    changed = case.output / "01/OUTCAR"
    original = changed.rename(case.output / "backup")
    changed.symlink_to(original)
    assert call(**follow)["result"]["status"] == "blocked"
    changed.unlink()
    changed.write_bytes(original.read_bytes().replace(b"TOTEN = -1", b"TOTEN = -9"))
    assert call(**follow)["result"]["status"] == "blocked"
    (case.output / "02/OSZICAR").unlink()
    altered, = call(**lookup)["tasks"]
    repair = altered["collection_repair"]
    assert "next_call" not in repair and repair["local_files"]["01/OUTCAR"] == "changed"
    assert repair["preview"]["arguments"]["artifact_names"] == ["02/OSZICAR"]
    assert not case.calls and project_tasks.latest_task(args) == before

    changed.write_bytes(case.contents["01/OUTCAR"])
    (case.output / "02/OSZICAR").write_bytes(case.contents["02/OSZICAR"])
    project_tasks.save_task_event(args, action="status", result=dict(
        status="completed", job_ids=["123"], scheduler_terminal_confirmed=True,
    ))
    assert call(**follow)["result"]["blockers"] == ["current_retained_neb_event_required"]
    assert not case.calls
