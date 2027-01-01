"""Bound, local electronic handoff from existing VASP inputs and observations."""

import hashlib
from pathlib import Path

from _mcp_router_helpers import load_mcp_module
from test_electronic_adsorption import xml


def test_preview_checks_large_sources_once_without_loading_checkpoint_bytes(tmp_path, monkeypatch):
    from chem_compute_vasp.electronic_descriptors import digest_at
    from pymatgen.io.vasp.outputs import Chgcar

    def source(name, body):
        path = tmp_path / name
        path.write_text(body)
        return dict(id=name, path=name, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    parent = source("vasprun.xml", xml(["H"], -2, 1))
    pot = source("POTCAR", "TITEL = PAW_PBE H 2005\nVRHFIN = H: s1\nEnd of Dataset\n")
    charge = source("CHGCAR", "H\n1\n4 0 0\n0 4 0\n0 0 4\nH\n1\nDirect\n0 0 0\n\n1 1 2\n1 1\n")
    charge.pop("id")
    next_step = dict(
        directory="03_计算/bands",
        target="bands",
        potcar=pot,
        charge=charge,
        kpath="line\n20\nLine-mode\nreciprocal\n0 0 0 ! G\n0.5 0 0 ! X\n",
    )
    request = dict(
        workdir=str(tmp_path), analysis_batch=dict(samples=[dict(parent, next=next_step)])
    )
    call = load_mcp_module("servers.electronic_post").electronic_prepare_followup
    seen = []
    digest = hashlib.file_digest
    read = Path.read_bytes

    def count(handle, *args, **kwargs):
        seen.append(Path(handle.name).name)
        return digest(handle, *args, **kwargs)

    def checked(path):
        assert path.name != "CHGCAR"
        return read(path)

    digest_at.cache_clear()
    monkeypatch.setattr(hashlib, "file_digest", count)
    monkeypatch.setattr(Path, "read_bytes", checked)
    result = call(request)
    assert result["ready_inputs"] == 1, result
    assert seen.count("CHGCAR") == seen.count("vasprun.xml") == 1
    assert not (tmp_path / next_step["directory"]).exists()
    parse = Chgcar.from_file

    def changed(path):
        data = parse(path)
        Path(path).write_text("changed while reading")
        return data

    monkeypatch.setattr(Chgcar, "from_file", changed)
    refused = call(request)
    assert "source_changed_during_read" in refused["records"][0]["preparation"]["blockers"]


def _relaxation(root):
    parent = root / "03_计算" / "relax"
    parent.mkdir(parents=True)
    structure = (
        "FeO\n1\n4 0 0\n0 4 0\n0 0 4\nFe O\n1 1\nSelective dynamics\nDirect\n"
        "0 0 0 F T F\n0.5 0.5 0.5 T T T\n"
    )
    (parent / "POSCAR").write_text(structure.replace("0.5 0.5", "0.4 0.5"))
    (parent / "CONTCAR").write_text(structure)
    (parent / "INCAR").write_text("ENCUT=450\nEDIFF=1E-5\nNSW=4\nIBRION=2\nICHARG=2\n")
    (parent / "KPOINTS").write_text("Gamma\n0\nGamma\n1 4 4\n0 0 0\n")
    (parent / "POTCAR").write_text(
        "".join(
            f"TITEL = PAW_PBE {s} 2005\nVRHFIN = {s}: s1\nEnd of Dataset\n" for s in ("Fe", "O")
        )
    )
    selective = '<varray type="logical" name="selective"><v>F T F</v><v>T T T</v></varray>'
    (parent / "vasprun.xml").write_text(
        xml(["Fe", "O"], -3, 1)
        .replace('name="NSW">0', 'name="NSW">4')
        .replace('name="IBRION">-1', 'name="IBRION">2')
        .replace("<v>.5 .5 .5</v>", "<v>.4 .5 .5</v>", 1)
        .replace("</structure>", selective + "</structure>", 1)
    )
    return parent


def test_reuse_relaxation_static_and_postprocessing_through_compute(tmp_path):
    import json
    from itertools import count

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    root = tmp_path / "project"
    parent = _relaxation(root)
    final = parent / "CONTCAR"
    selected = final.read_bytes()
    static = root / "03_计算" / "scf"
    skill = "chem-vasp-real-compute-runbook"
    env = {
        "CHEM_COMPUTE_PROJECT_ROOT": str(root),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    }
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        ids = count(4)

        def call(request):
            reply = call_mcp_tool(server, "chem_compute_call_tool", request, next(ids))
            assert reply["handler_executed"] and reply["result"], reply.get("error")
            return reply["result"]

        def audit(directory, family):
            spec = skill_example(
                skill, "vasp_task_readiness_audit", case="local_electronic_sources"
            )
            spec["arguments"].update(workdir=str(directory), task_family=family)
            result = call(spec)["electronic_handoff"]
            assert not result["same_run_verified"]
            assert "TITEL" not in json.dumps(result)
            return result

        def plan(directory=parent, family="static", name="CONTCAR"):
            spec = skill_example(skill, "vasp_recommend_task_settings", case="relax_to_scf")
            spec["arguments"].update(
                workdir=str(directory), task_family=family, structure_path=name
            )
            return call(spec)["application_plan"]["electronic_next"]

        def prepare(source, next_step, dest, *, write=False):
            # The synthetic fixture supplies the independent run identity.
            intent = dict(next_step, directory=dest, potcar=source["potcar_candidate"])
            args = dict(
                workdir=str(root),
                execute=write,
                analysis_batch=dict(
                    samples=[dict(source["xml_sample"], next=intent)],
                ),
            )
            request = dict(
                server="electronic-post", tool="electronic_prepare_followup", arguments=args
            )
            return call(request)["records"][0]["preparation"]

        observed = audit(parent, "relax")
        assert "charge_candidate" not in observed
        scf = plan()
        assert scf["mesh"] == [1, 4, 4]
        # Copy the complete readback, not only divisions. Vacuum is the first axis.
        grid = dict(mesh=[1, 4, 6], centering="Monkhorst", shift=[0, .5, 0])
        scf.update(grid)
        vacuum = prepare(observed, dict(scf, shift=[.5, 0, 0]), "03_计算/scf", write=True)
        assert "vacuum_axis_a_requires_one_point_zero_shift" in vacuum["blockers"]
        ready = prepare(observed, scf, "03_计算/scf")
        assert ready["kpoints_verified"] and ready["arguments"]["expected_kpoints"] == grid
        assert not ready["blockers"] and not static.exists()
        final.write_bytes(selected.replace(b"0.5 0.5", b"1.5 0.5"))
        stale = prepare(observed, scf, "03_计算/scf", write=True)
        assert "source_hash_mismatch" in stale["blockers"]
        wrong = prepare(observed, plan(), "03_计算/scf", write=True)
        assert "selected_structure_coordinates_mismatch" in wrong["blockers"]
        final.write_bytes(selected.replace(b"F T F", b"T F F"))
        wrong = prepare(observed, plan(), "03_计算/scf", write=True)
        assert "selected_structure_constraints_mismatch" in wrong["blockers"]
        assert not static.exists()
        final.write_bytes(selected)
        written = prepare(observed, scf, "03_计算/scf", write=True)
        assert written["written"] and written["structure_identity"]["matches_xml_geometry"]
        assert (static / "POSCAR").read_bytes() == selected
        assert written["input_sha256"] == ready["input_sha256"]
        def grid_readback(folder):
            checked = call(dict(server="vasp", tool="vasp_validate_input_set", arguments=dict(
                workdir=str(folder), periodic_boundary_flags=[False, True, True], expected_kpoints=grid,
            )))
            assert checked["status"] == "ok", checked["problems"]
            return checked["input_settings"]["kpoints"]

        assert grid_readback(static) == grid
        task = dict(written["project_prepare"], project_root=str(root), task_id="scf-geometry")
        project = call_mcp_tool(server, "chem_compute_project_prepare", task, next(ids))
        assert project["status"] == "planned" and not project["execute_requested"]
        assert project["parent_geometry"]["sha256"] == scf["structure"]["source_sha256"]

        # Simulate a collected static run. No engine or scheduler is started.
        (static / "vasprun.xml").write_text(xml(["Fe", "O"], -3, 1))
        (static / "CHGCAR").write_text(
            "FeO\n1\n4 0 0\n0 4 0\n0 0 4\nFe O\n1 1\nDirect\n0 0 0\n.5 .5 .5\n\n1 1 2\n16 16\n"
        )
        (static / "DOSCAR").write_text("header\n" * 5 + "5 -5 2 0.2 1\n0 1 2\n1 2 3\n")
        eigen = static / "EIGENVAL"
        eigen.write_text("header\n" * 5 + "2 1 2\n0 0 0 1\n1 -1 2\n2 0.5 0\n")
        result = audit(static, "static")
        assert result["charge_candidate"]["path"] == str(static / "CHGCAR")
        readback = call(result["xml_readback"])
        assert readback["records"][0]["source_sha256"] == result["xml_sample"]["source_sha256"]
        pair = dict(
            server="vasp",
            tool="vasp_parse_dos_band",
            arguments=result["native_pair_arguments_after_review"],
        )
        assert call(pair)["band_gap"] == 1.5
        eigen.write_text("stale")
        assert "source_hash_mismatch:EIGENVAL" in call(pair)["parser_blockers"]
        dos = prepare(result, plan(static, "dos", "POSCAR"), "03_计算/dos")
        assert not dos["blockers"] and dos["project_prepare"]["task_family"] == "dos"
        assert not (root / "03_计算/dos").exists()

        selected_dos = dict(plan(static, "dos", "POSCAR"), **grid_readback(static))
        mesh_dos = prepare(result, selected_dos, "03_计算/dos-mp", write=True)
        assert mesh_dos["written"] and grid_readback(root / "03_计算/dos-mp") == grid

        # Use the same collected static artifacts for a separate line-mode band calculation.
        band = skill_example(skill, "vasp_recommend_task_settings", case="scf_to_bands")
        band["arguments"].update(workdir=str(static), points_per_segment=24)
        recommendation = call(band)
        path_plan = recommendation["application_plan"]
        source = path_plan["electronic_next"]
        assert source["target"] == "bands" and "mesh" not in source and "charge" not in source
        assert source["structure"]["source_sha256"] == hashlib.sha256(selected).hexdigest()
        preview_args = path_plan["preview_parameters"]
        assert not {"kpoints", "shift", "expected_kpoints"} & preview_args.keys()
        band_preview = call(dict(server="vasp", tool=path_plan["preview_tool"],
                                 arguments=dict(preview_args, workdir=str(root / "preview"))))
        assert band_preview["files"]["KPOINTS"]["content"] == source["kpath"]
        bands = "03_计算/bands"
        assert "matching_chgcar_missing" in prepare(result, source, bands)["blockers"]
        bound = dict(source, charge=result["charge_candidate"])
        mixed = prepare(result, dict(bound, **grid), bands, write=True)
        assert "invalid_followup:line_mode_requires_path_without_mesh_or_shift" in mixed["blockers"]
        ready = prepare(result, bound, bands)
        assert ready["kpoints_verified"] and not ready["blockers"] and not (root / bands).exists()
        prepared = prepare(result, bound, bands, write=True)
        assert prepared["written"] and prepared["input_sha256"] == ready["input_sha256"]
        for name in ("POSCAR", "CHGCAR"):
            assert (root / bands / name).read_bytes() == (static / name).read_bytes()
        from pymatgen.io.vasp.inputs import Incar, Kpoints

        kp = Kpoints.from_file(root / bands / "KPOINTS")
        assert kp.num_kpts == 24 and kp.labels == ["G", "Y", "Y", "M"]
        assert kp.kpts == [(0, 0, 0), (0, .5, 0), (0, .5, 0), (0, .5, .5)]
        band_settings = Incar.from_file(root / bands / "INCAR")
        assert band_settings["ENCUT"] == 450 and band_settings["ICHARG"] == 11
        assert prepared["project_prepare"]["task_family"] == "band"
        job = dict(prepared["project_prepare"], project_root=str(root), task_id="band-path")
        task = call_mcp_tool(server, "chem_compute_project_prepare", job, next(ids))
        assert task["status"] == "planned" and not task["execute_requested"], task.get("blockers")
        band["arguments"]["periodic_boundary_flags"] = [True, False, True]
        wrong = call(band)
        assert "low_dimensional_line_path_requires_periodic_axis_review" in wrong["blockers"]
        assert wrong["application_plan"]["preview_parameters"] is None

        # This separate route deliberately chooses ICHARG=11, not a new SCF DOS.
        fixed = result["fixed_density_dos_after_review"]
        assert fixed["requires_same_run_and_method_review"] and not result["same_run_verified"]
        request = fixed["recommendation_request"]
        request["arguments"].update(
            periodic_boundary_flags=[False, True, True],
            maximum_reciprocal_spacing_inv_angstrom=.3,
        )
        recipe = call(request)["application_plan"]
        inputs = root / "01_原始" / "dos"
        values = dict(recipe["preview_parameters"], **fixed["compile_source_parameters"], workdir=str(inputs))
        option = fixed["method_option"]
        assert {"ENCUT", "IVDW"} <= set(option["xml_checked"])
        assert "ICHARG" not in option["incar_overrides"]
        values["incar_overrides"].update(option["incar_overrides"])
        build = dict(server="vasp", tool=recipe["preview_tool"], arguments=values)
        preview = call(build)
        assert preview["status"] == "preview", preview.get("blockers")
        assert "TITEL" not in json.dumps(preview)
        assert not inputs.exists()
        reasons = {
            "NSW": "固定已核对的静态结构。",
            "ENCUT": "保持静态母任务的 450 eV 截断能。",
            "IVDW": "保留母计算所用的色散设置 11。",
            "EDIFF": "与母计算 1E-5 eV 电子收敛阈值一致。",
            "ISMEAR": "沿用母任务的高斯展宽设置。",
            "SIGMA": "沿用母计算的 0.05 eV 展宽。",
            "LCHARG": "不覆盖确认过的母密度。",
            "LORBIT": "使用与母任务一致的逐位点投影。",
            "NEDOS": "试用 2001 个点检查谱线。尚需验证峰宽。",
            "ICHARG": "固定同一静态任务的密度以计算更细网格上的 DOS。",
        }
        values.update(write=True, parameter_reasons={
            key: reasons[key] for key in preview["missing_incar_parameter_reasons"]
        })
        built = call(build)
        assert built["status"] == "compiled", built.get("blockers")
        from chem_compute_vasp.calculation_analysis import incar_values

        active = incar_values((inputs / "INCAR").read_text())
        assert active["ICHARG"] == "11" and float(active["ENCUT"]) == 450 and int(active["IVDW"]) == 11
        assert list(Kpoints.from_file(inputs / "KPOINTS").kpts[0]) == values["kpoints"]
        assert not (inputs / "CHGCAR").exists()
        child = root / "03_计算" / "fixed_dos_01"
        params = dict(fixed["project_prepare"], project_root=str(root), task_id="fixed_dos",
                      workdir=str(child), source_directory=str(inputs))
        task = call_mcp_tool(server, "chem_compute_project_prepare", params, next(ids))
        assert task["status"] == "planned", task.get("blockers")
        assert not child.exists()
        charge = static / "CHGCAR"
        original = charge.read_bytes()
        charge.write_bytes(original + b"\n")
        stale = call_mcp_tool(server, "chem_compute_project_prepare", params, next(ids))
        assert "vasp_parent_artifact_hash_mismatch:CHGCAR" in stale["blockers"]
        charge.write_bytes(original.replace(b"0 0 4", b"0 0 5"))
        conflict = audit(static, "static")
        assert conflict["charge_geometry"]["reason"] == "fixed_density_cell_mismatch"
        assert not {"fixed_density_dos_after_review", "charge_candidate"} & conflict.keys()
        charge.write_bytes(original)
        params["execute"] = True
        prepared = call_mcp_tool(server, "chem_compute_project_prepare", params, next(ids))
        assert prepared["status"] == "prepared", prepared.get("blockers")
        assert (child / "CHGCAR").read_bytes() == charge.read_bytes() == original
        assert (child / "POSCAR").read_bytes() == selected
        assert prepared["input_identity"]["CHGCAR"]["sha256"] == result["charge_candidate"]["source_sha256"]


def test_inventory_references_are_not_run_associations(tmp_path, monkeypatch):
    from _mcp_test_helpers import import_vasp_server

    inventory = load_mcp_module("servers.vasp_compute_audit")._electronic_handoff
    parent = _relaxation(tmp_path)
    (parent / "INCAR").write_text("NSW=0\nICHARG=2\nLCHARG=.FALSE.\n")
    (parent / "CHGCAR").write_text("left from an older calculation")
    (parent / "DOSCAR").write_text("one revision")
    (parent / "EIGENVAL").hardlink_to(parent / "DOSCAR")
    potential = parent / "POTCAR"
    potential.rename(parent / "original")
    potential.symlink_to(parent / "original")
    vasp = import_vasp_server()
    audit = vasp.vasp_task_readiness_audit(
        dict(workdir=str(parent), task_family="static", stage="postprocess")
    )
    handoff = audit["electronic_handoff"]
    assert not handoff["same_run_verified"]
    assert (
        not {"native_pair_arguments_after_review", "charge_candidate", "potcar_candidate"}
        & handoff.keys()
    )

    def unexpected(*args, **kwargs):
        raise AssertionError("a previously inventoried file was rehashed")

    monkeypatch.setattr(hashlib, "file_digest", unexpected)
    assert inventory(audit) == handoff
    assert inventory(dict(audit, stage="preflight")) is None
    (parent / ".chem_remote_snapshot_manifest.json").write_text("{}")
    assert inventory(audit) is None


def test_velocity_cleanup_does_not_claim_verbatim_parent(tmp_path):
    from _mcp_test_helpers import import_vasp_server

    vasp = import_vasp_server()
    root = tmp_path / "project"
    parent = _relaxation(root)
    final = parent / "CONTCAR"
    geometry = final.read_bytes()
    final.write_bytes(geometry + b"\n0 0 0\n0 0 0\n")
    plan = vasp.vasp_recommend_task_settings(
        dict(
            workdir=str(parent),
            task_family="static",
            structure_path="CONTCAR",
            periodic_boundary_flags=[False, True, True],
        )
    )
    handoff = vasp.vasp_task_readiness_audit(
        dict(
            workdir=str(parent),
            task_family="relax",
            stage="postprocess",
        )
    )["electronic_handoff"]
    intent = dict(
        plan["application_plan"]["electronic_next"],
        directory="03_计算/static",
        potcar=handoff["potcar_candidate"],
    )
    sample = dict(handoff["xml_sample"], next=intent)
    call = load_mcp_module("servers.electronic_post").electronic_prepare_followup
    result = call(dict(workdir=str(root), analysis_batch=dict(samples=[sample]), execute=True))
    assert result["ready_inputs"] == 1
    prepared = result["records"][0]["preparation"]
    assert (root / intent["directory"] / "POSCAR").read_bytes() == geometry
    assert prepared["structure_identity"]["source_sha256"] != prepared["input_sha256"]["POSCAR"]
    assert "vasp_parent_geometry" not in prepared["project_prepare"].get("scientific_spec", {})


def test_static_charge_candidate_uses_explicit_execution_not_assumed_icharg(tmp_path):
    from _mcp_test_helpers import import_vasp_server

    vasp = import_vasp_server()
    parent = _relaxation(tmp_path)
    structure = (parent / "CONTCAR").read_text()
    (parent / "POSCAR").write_text(structure)
    (parent / "CHGCAR").write_text(structure + "\n1 1 2\n16 16\n")
    incar = parent / "INCAR"
    log = parent / "vasprun.xml"
    run = xml(["Fe", "O"], -3, 1)
    # The built-in static profile requests NSW=0, LCHARG=T and no ICHARG.
    incar.write_text("ENCUT=450\nNSW=0\nLCHARG=.TRUE.\n")
    args = dict(workdir=str(parent), task_family="static", stage="postprocess")

    def review(text):
        log.write_text(text)
        return vasp.vasp_task_readiness_audit(args)["electronic_handoff"]

    assert "fixed_density_dos_after_review" in review(run)
    for text in (
        run.replace('name="ICHARG"', 'name="OTHER"'),
        run.replace('name="ICHARG">2', 'name="ICHARG">11'),
        run.replace('name="NSW">0', 'name="NSW">2'),
        run.replace("</parameters>", '<i name="ICHARG">11</i></parameters>'),
        run.replace("</parameters>", '<i name="LCHARG">F</i></parameters>'),
        run[:run.index("</parameters>")],
    ):
        assert "fixed_density_dos_after_review" not in review(text)
    incar.write_text("ENCUT=450\nNSW=0\nLCHARG=.TRUE.\nICHARG=2\n")
    assert "fixed_density_dos_after_review" not in review(run.replace('name="ICHARG">2', 'name="ICHARG">11'))


def test_dos_option_distinguishes_xml_echo_effective_values_and_conflicts(tmp_path):
    from _mcp_test_helpers import import_vasp_server

    vasp = import_vasp_server()
    parent = _relaxation(tmp_path)
    structure = (parent / "CONTCAR").read_text()
    (parent / "POSCAR").write_text(structure)
    (parent / "CHGCAR").write_text(structure + "\n1 1 2\n16 16\n")
    incar = parent / "INCAR"
    incar.write_text("ENCUT=450;IVDW=11;LDAU=T;LDAUL=2 -1;LDAUU=3 0;LDAUJ=0 0;NSW=0;LCHARG=T\n")
    run = xml(["Fe", "O"], -3, 1).replace('name="LDAU">F', 'name="LDAU">T').replace(
        "<incar/>", '<incar><v name="LDAUU">3.0 0.0</v></incar>'
    )

    def review(text):
        (parent / "vasprun.xml").write_text(text)
        return vasp.vasp_task_readiness_audit(
            dict(workdir=str(parent), task_family="static", stage="postprocess")
        )["electronic_handoff"]

    option = review(run)["fixed_density_dos_after_review"]["method_option"]
    assert option["echo_only"] == ["LDAUU"] and option["input_only"] == ["LDAUJ", "LDAUL"]
    assert option["xml_checked"] == ["ENCUT", "IVDW", "LDAU"]
    assert option["incar_overrides"]["LDAUU"] == "3 0"
    for text, key in (
        (run.replace('name="ENMAX">450', 'name="ENMAX">540'), "ENCUT"),
        (run.replace("</parameters>", '<v name="LDAUU">0 3</v></parameters>'), "LDAUU"),
    ):
        handoff = review(text)
        assert handoff["charge_execution"]["method_check"]["conflicts"] == [key]
        assert "method_option" not in handoff["fixed_density_dos_after_review"]
    incar.write_text("ISPIN=2; " + incar.read_text())
    spin_conflict = review(run)
    assert spin_conflict["charge_execution"]["method_check"]["conflicts"] == ["ISPIN"]
    assert "method_option" not in spin_conflict["fixed_density_dos_after_review"]
    incar.write_text("ENCUT=540; " + incar.read_text().replace("ISPIN=2; ", ""))
    assert "method_option" not in review(run)["fixed_density_dos_after_review"]


def test_review_collected_band_path_without_retyping_native_rows(tmp_path, monkeypatch):
    import math

    import pytest
    from _mcp_router_helpers import load_chem_mcp_server

    root = tmp_path / "project"
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(root))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    scf, band = root / "scf", root / "band"
    for folder, icharg in ((scf, 2), (band, 11)):
        folder.mkdir(parents=True)
        (folder / "INCAR").write_text(f"NSW=0\nICHARG={icharg}\n")
        (folder / "POSCAR").write_text("H\n1\n4 0 0\n0 4 0\n0 0 4\nH\n2\nDirect\n0 0 0\n.5 .5 .5\n")
    base = xml(["H", "H"], -2, 1)
    (scf / "vasprun.xml").write_text(base.replace('name="efermi">0', 'name="efermi">2'))
    # Disconnected G-Y and Z-M segments, 2 endpoints each. Do not add the
    # jump Y-Z to the arc length, or use the line calculation's 7 eV zero.
    kpoints = band / "KPOINTS"
    native = "line\n2\nLine-mode\nReciprocal\n0 0 0 ! G\n0 .5 0 ! Y\n\n0 0 .5 ! Z\n0 .5 .5 ! M\n"
    kpoints.write_text(native)
    eig = "".join(f'<set comment="kpoint {i}"><r>1 1</r><r>3 0</r></set>' for i in range(1, 5))
    (band / "vasprun.xml").write_text(
        base.replace('name="efermi">0', 'name="efermi">7')
        .replace('name="ICHARG">2', 'name="ICHARG">11')
        .replace("</parameters>", '<i type="int" name="NBANDS">2</i></parameters>')
        .replace('name="kpointlist"><v>0 0 0</v>',
                 'name="kpointlist"><v>0 0 0</v><v>0 .5 0</v><v>0 0 .5</v><v>0 .5 .5</v>')
        .replace('name="weights"><v>1</v>', 'name="weights">' + "<v>.25</v>" * 4)
        .replace("</calculation>", '<eigenvalues><array><set><set comment="spin 1">' + eig
                 + "</set></set></array></eigenvalues></calculation>")
    )
    server = load_chem_mcp_server()

    def audit(folder, flags):
        response = server.chem_compute_call_tool({
            "server": "vasp", "tool": "vasp_task_readiness_audit", "execution_mode": "assist",
            "arguments": dict(workdir=str(folder), stage="postprocess", periodic_boundary_flags=flags,
                              task_family="band" if folder == band else "static"),
        })
        assert response["call_status"] == "ok", response.get("error")
        return response["result"]

    flags = [False, True, True]
    report = audit(band, flags)
    handoff = report["electronic_handoff"]
    candidate = handoff["kpath_candidate"]
    assert candidate["source_sha256"] == hashlib.sha256(kpoints.read_bytes()).hexdigest()
    assert candidate["periodic_boundary_flags"] == flags
    assert not candidate["path_verified"] and "kpath" not in handoff["xml_sample"]
    scf_sample = audit(scf, flags)["electronic_handoff"]["xml_sample"]
    row = dict(handoff["xml_sample"], kpath=candidate["kpath"], scf=scf_sample)
    different = root / "other-cell.xml"
    different.write_text(base.replace("<v>4 0 0</v>", "<v>5 0 0</v>"))
    other = dict(id="other", path=different.name, source_sha256=hashlib.sha256(different.read_bytes()).hexdigest())
    samples = [
        dict(row, id="other-cell", scf=other),
        row, dict(row, id="wrong-points", kpath=native.replace("\n2\n", "\n3\n")),
        dict(row, id="wrong-axis", kpath=native.replace("0 .5 0 ! Y", ".5 0 0 ! X")),
        dict(handoff["xml_sample"], id="no-parent", kpath=candidate["kpath"]),
    ]
    request = handoff["xml_readback"]
    request["arguments"].update(workdir=str(root), analysis_batch=dict(detail=True, samples=samples))
    result = server.chem_compute_call_tool(request)["result"]
    checked, unbound = result["records"]
    assert checked["path_verified"] and checked["segment_starts_1based"] == [1, 3]
    assert checked["path_distance_inverse_angstrom"] == pytest.approx([0, math.pi/4, math.pi/4, math.pi/2])
    assert checked["fermi_ev"] == 2 and checked["edges"]["gap_ev"] == 2
    assert unbound["edges"]["type"] == "unknown"
    assert {r["id"]: r["reason"] for r in result["errors"]} == {
        "wrong-points": "path_length_mismatch", "wrong-axis": "path_coordinates_mismatch",
        "other-cell": "scf_geometry_mismatch",
    }
    check = load_mcp_module("servers.vasp_compute_audit")._electronic_handoff
    report["artifact_inventory"]["KPOINTS"]["sha256"] = "0" * 64
    assert check(report)["kpath_issues"] == ["kpoints_source_unverified"]
    wrong = audit(band, [True, False, True])["electronic_handoff"]
    assert "kpath_candidate" not in wrong
    assert wrong["kpath_issues"] == ["low_dimensional_line_path_requires_periodic_axis_review"]
    kpoints.write_text(native.replace("Reciprocal", "Cartesian"))
    assert audit(band, flags)["electronic_handoff"]["kpath_issues"] == ["reciprocal_line_mode_required"]
