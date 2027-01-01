import hashlib
from pathlib import Path

import pytest

POSCAR = "H\n1\n4 0 0\n0 4 0\n0 0 4\nH\n1\nDirect\n0 0 0\n"
POTCAR = "TITEL = PAW_PBE H\nVRHFIN =H:\nEnd of Dataset\n"
KPOINTS = "Gamma\n0\nGamma\n1 1 1\n0 0 0\n"
BAND_KPOINTS = "Path\n8\nLine-mode\nReciprocal\n0 0 0 ! G\n0.5 0 0 ! X\n"


@pytest.mark.parametrize("exclusive", [None, False, True])
def test_native_slurm_matches_explicit_resources(exclusive):
    from chem_compute_vasp.project_engine import VaspProjectEngine

    resources = {"partition": "short", "nodes": 1, "ntasks": 4, "walltime": "1-02:03:04", "mem": "4GB"}
    if exclusive is not None:
        resources["exclusive"] = exclusive
    script = VaspProjectEngine(None).script({
        "resources": resources, "task_id": "md", "remote_workdir": "/scratch/md",
        "launcher": "mpirun", "executable": "vasp_std",
    })
    assert script.count("#SBATCH --exclusive\n") == int(bool(exclusive))
    assert "#SBATCH --time=1-02:03:04\n" in script
    assert "#SBATCH --mem=4G\n" in script
    assert "'mpirun' '-np' '4' 'vasp_std'" in script


def test_infer_native_optimization_only_for_clear_ionic_inputs(tmp_path):
    from chem_compute_vasp.project_engine import VaspProjectEngine, _project_family

    engine = VaspProjectEngine(None)
    contents = {"POSCAR": POSCAR.encode(), "KPOINTS": KPOINTS.encode(), "POTCAR": POTCAR.encode(),
                "INCAR": b"NSW=60\nIBRION=2\nISIF=2\nENCUT=400\nEDIFFG=-0.05\n"}
    args = dict(task_id="test", workdir=str(tmp_path), remote_workdir="/scratch/test",
                resources=dict(nodes=1, ntasks=2, mem="2G", partition="cpu", walltime="00:05:00"))
    check = engine.check(contents, args)
    assert check["prepared_task_family"] == "relax"
    assert check["task_family_source"] == "INCAR"
    assert check["can_submit"]
    prepared = {**args, "_project_preparation_plan": {"check": check}}
    assert _project_family(prepared) == "relax"
    with pytest.raises(ValueError, match="vasp_task_family_changed_check_stale"):
        _project_family({"_project_preparation_plan": {"check": {**check, "prepared_task_family": 2}}})
    assert _project_family({**prepared, "task_family": "static"}) == "static"
    assert "static_requires_nsw_zero" in engine.check(contents, dict(args, task_family="static"))["blockers"]
    assert engine.check(contents, dict(args, task_family="surface_adsorption"))["prepared_task_family"] == "adsorption"
    for text in (b"NSW=10", b"NSW=5\nIBRION=5", b"NSW=10\nIBRION=0", b"NSW=10\nIBRION=44"):
        assert "explicit_task_family_required" in engine.check({**contents, "INCAR": text}, args)["blockers"]


def test_native_static_artifacts_feed_band_preparation(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "packages" / "chem_compute_core" / "tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    project_root = tmp_path / "project"
    source = project_root / "01_原始"
    source.mkdir(parents=True)
    for name, content in {"POSCAR": POSCAR, "KPOINTS": KPOINTS, "POTCAR": POTCAR,
                          "INCAR": "NSW=0\nENCUT=400\nLCHARG=.TRUE.\n"}.items():
        (source / name).write_text(content)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    project = {"project_root": str(project_root), "engine": "vasp", "backend": "local"}
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(project_root),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
        "CHEM_COMPUTE_AUTHORITY_DB": str(evidence / "authority.sqlite3"),
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
    })
    try:
        initialize_mcp(process)
        discovery = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "chem-compute", "tools": [
                "chem_compute_project_prepare", "chem_compute_project_collect",
            ], "detail": "full",
        })
        assert discovery["status"] == "ok"
        assert all(tool["inputSchema"]["properties"] for tool in discovery["tools"])

        def prepare(task, folder, **kwargs):
            return call_mcp_tool(process, "chem_compute_project_prepare", {
                **project, "task_id": task, "source_directory": str(folder),
                "workdir": str(project_root / "03_计算" / (task + "_01")), "execute": True, **kwargs,
            })

        parent = prepare("parent", source, task_family="static")
        assert parent["status"] == "prepared", parent.get("blockers")
        parent_dir = project_root / "03_计算" / "parent_01"
        parent_density = parent_dir / "CHGCAR"
        parent_density.write_text(POSCAR + "\n1 1 1\n1.0\n")
        collected = call_mcp_tool(process, "chem_compute_project_collect", {
            **project, "task_id": "parent", "artifact_names": ["CHGCAR"], "execute": True,
        })
        assert collected["status"] == "collected", collected
        digest = collected["output_identity"]["CHGCAR"]["sha256"]
        assert digest == hashlib.sha256(parent_density.read_bytes()).hexdigest()

        band = source / "band"
        band.mkdir()
        for name in ("POSCAR", "POTCAR"):
            (band / name).write_bytes((source / name).read_bytes())
        (band / "KPOINTS").write_text(BAND_KPOINTS)
        (band / "INCAR").write_text("NSW=0\nICHARG=11\nLCHARG=.FALSE.\nENCUT=400\n")
        options = {"task_family": "band", "input_paths": [str(parent_density)],
                   "scientific_spec": {"vasp_parent_artifacts": {"CHGCAR": digest}}}
        child = prepare("bands", band, **options)
        assert child["status"] == "prepared", child
        check = child["preparation_plan"]["check"]
        assert check["parent_artifact_inputs"]["CHGCAR"]["sha256"] == digest
        assert child["input_identity"]["CHGCAR"] == collected["output_identity"]["CHGCAR"]

        recycled = call_mcp_tool(process, "chem_compute_project_collect", {
            **project, "task_id": "bands", "artifact_names": ["CHGCAR"], "execute": True,
        })
        assert recycled["status"] == "blocked", recycled
        parent_density.write_text(POSCAR.replace("0 0 0", "0.1 0 0") + "\n1 1 1\n1.0\n")
        changed = prepare("changed", band, **options)
        assert changed["status"] == "blocked" and "vasp_parent_artifact_hash_mismatch:CHGCAR" in changed["blockers"]
        options["scientific_spec"]["vasp_parent_artifacts"]["CHGCAR"] = hashlib.sha256(
            parent_density.read_bytes()
        ).hexdigest()
        wrong_geometry = prepare("wrong-geometry", band, **options)
        assert "vasp_chgcar_geometry_mismatch" in wrong_geometry["blockers"]

        methods = {
            "cell_relax": "NSW=5\nIBRION=2\nISIF=3\nEDIFFG=-0.03",
            "dimer": "NSW=5\nIBRION=44\nISIF=2\nEDIFFG=-0.03",
            "dfpt": "NSW=1\nIBRION=8\n",
            "aimd": "NSW=5\nIBRION=0\nISIF=2\nMDALGO=2\nTEBEG=300\nTEEND=300\nPOTIM=1",
            "defect": "NSW=0\nIBRION=-1\n",
            "hse": "NSW=0\nLHFCALC=.TRUE.\nHFSCREEN=0.2",
            "dft_u": "NSW=0\nLDAU=.TRUE.\nLDAUTYPE=2\nLDAUL=0\nLDAUU=2\nLDAUJ=0",
            "soc": "NSW=0\nLSORBIT=.TRUE.\nMAGMOM=0 0 1\nSAXIS=0 0 1",
            "elastic": "NSW=0\nISIF=2\n",
            "constant_potential": "NSW=0\nLSOL=.TRUE.\nEFERMI_REF=-4.44\n",
        }
        for family, incar in methods.items():
            folder = source / family
            folder.mkdir()
            structure = POSCAR + "\n1 0 0\n" if family == "dimer" else POSCAR
            for name, content in {"POSCAR": structure, "KPOINTS": KPOINTS, "POTCAR": POTCAR,
                                  "INCAR": "ENCUT=400\n" + incar}.items():
                (folder / name).write_text(content)
            method = prepare(family, folder, task_family=family,
                             **({"executable": "vasp_ncl"} if family == "soc" else {}))
            assert method["status"] == "prepared", (family, method.get("blockers"))
            assert not method["scientific_qualification_passed"]
        (source / "dfpt" / "INCAR").write_text("ENCUT=400\nNSW=0\nIBRION=8\n")
        invalid = prepare("dfpt-invalid", source / "dfpt", task_family="dfpt")
        assert "frequency_requires_ionic_step_and_selected_vibrational_method" in invalid["blockers"]

        defect = source / "defect"
        (defect / "POTCAR").write_text(POTCAR.replace("End of Dataset", "ZVAL = 1.0;\nEnd of Dataset"))
        (defect / "INCAR").write_text("ENCUT=400\nNSW=0\nIBRION=-1\nNELECT=2\n")
        negative = {"scientific_spec": {"defect_charge_state": -1}}
        charged = prepare("defect-negative", defect, task_family="defect", **negative)
        assert charged["status"] == "prepared", charged.get("blockers")
        assert charged["defect_charge_evidence"]["expected_nelect"] == 2
        (defect / "INCAR").write_text("ENCUT=400\nNSW=0\nIBRION=-1\nNELECT=1\n")
        mismatch = prepare("defect-charge-mismatch", defect, task_family="defect", **negative)
        assert "defect_nelect_does_not_match_neutral_valence_minus_charge" in mismatch["blockers"]

        def collect_and_analyze(task, artifact_names, result_key="specialized_observation"):
            collected = call_mcp_tool(process, "chem_compute_project_collect", {
                **project, "task_id": task, "artifact_names": artifact_names, "execute": True,
            })
            assert collected["status"] == "collected", collected.get("blockers")
            analysis = call_mcp_tool(process, "chem_compute_project_analyze", {
                **project, "task_id": task, "execute": True, "receipt_detail": "full",
            })
            return analysis["analysis_result"][result_key]

        dfpt = project_root / "03_计算" / "dfpt_01"
        def analyze_dfpt():
            return collect_and_analyze("dfpt", ["OUTCAR", "OSZICAR"])

        text = ("vasp.6.4.0\nIteration 1( 1)\naborting loop because EDIFF is reached\n"
                "free energy TOTEN = -1.0 eV\n"
                " 1 f = 1.0 THz 6.28 2PiTHz 33.35 cm-1 4.14 meV\n")
        (dfpt / "OSZICAR").write_text(" 1 F= -1.0 E0= -1.0 d E = 0.0\n")
        (dfpt / "OUTCAR").write_text(text)
        assert "specialized_output_incomplete" in analyze_dfpt()["blockers"]
        footer = "General timing and accounting informations\n"
        (dfpt / "OUTCAR").write_text(text + footer)
        assert "frequency_mode_count_unverified" in analyze_dfpt()["blockers"]
        (dfpt / "OUTCAR").write_text(text + "".join(
            f" {i} f = 1.0 THz 6.28 2PiTHz 33.35 cm-1 4.14 meV\n" for i in (2, 3)
        ) + footer)
        observation = analyze_dfpt()
        assert observation["mode_count"] == 3 and observation["status"] == "observed"
        assert observation["qualification_ceiling"] == "not_qualified"
        good_output = (dfpt / "OUTCAR").read_text()
        (dfpt / "OUTCAR").write_text(good_output.replace("Iteration 1", "IBRION = 5\nIteration 1"))
        wrong_method = analyze_dfpt()
        assert "effective_setting_mismatch:IBRION" in wrong_method["blockers"]

        cell_relax = project_root / "03_计算" / "cell_relax_01"
        final_geometry = POSCAR.replace("4 0 0", "4.1 0 0").replace("Direct\n0 0 0", "Direct\n0.1 0 0")
        outcar_relax = (
            "vasp.6.4\nENCUT = 400\nIBRION = 2\nISIF = 3\n"
            "Iteration 1( 1)\naborting loop because EDIFF is reached\n"
            "direct lattice vectors     reciprocal lattice vectors\n4.1 0 0\n0 4 0\n0 0 4\n"
            "POSITION TOTAL-FORCE (eV/Angst)\n--------\n0.41 0 0 0.01 0 0\n--------\n"
            "FREE ENERGIE OF THE ION-ELECTRON SYSTEM\nfree energy TOTEN = -1.0 eV\n"
            "reached required accuracy\n" + footer
        )
        (cell_relax / "OUTCAR").write_text(outcar_relax)
        (cell_relax / "OSZICAR").write_text(" 1 F= -1.0 E0= -1.0 d E = 0.0\n")
        contcar = cell_relax / "CONTCAR"
        contcar.write_text(final_geometry.replace("4.1 0 0", "4.2 0 0"))
        artifacts = ["OUTCAR", "CONTCAR", "OSZICAR"]
        wrong_cell = collect_and_analyze("cell_relax", artifacts)
        assert "relaxation_final_force_cell_mismatch" in wrong_cell["blockers"]
        assert "frequency_child_source" not in wrong_cell
        contcar.write_text(final_geometry)
        optimized = collect_and_analyze("cell_relax", artifacts)
        assert optimized["status"] == "observed", optimized["blockers"]
        child_options = {"task_family": "frequency", "input_path": str(contcar),
                         "scientific_spec": optimized["frequency_child_source"]}
        (source / "dfpt" / "INCAR").write_text("ENCUT=400\nNSW=1\nIBRION=5\nNFREE=2\nPOTIM=0.01\n")
        child = prepare("frequency-child", source / "dfpt", **child_options)
        assert child["status"] == "prepared", child.get("blockers")
        assert child["parent_geometry"]["sha256"] == optimized["frequency_child_source"]["vasp_parent_geometry"]["sha256"]
        child_dir = project_root / "03_计算" / "frequency-child_01"
        child_outcar = child_dir / "OUTCAR"
        modes = good_output[good_output.index("Iteration 1"):]
        lattice = "direct lattice vectors     reciprocal lattice vectors\n4.1 0 0\n0 4 0\n0 0 4\n"
        positions = "position of ions in fractional coordinates (direct lattice)\n0.1 0 0\n\n"
        child_outcar.write_text("vasp.6.4\n" + modes)
        child_result = collect_and_analyze("frequency-child", ["OUTCAR"])
        assert "frequency_parent_executed_geometry_unavailable" in child_result["blockers"]
        child_outcar.write_text("vasp.6.4\n" + lattice + positions + modes)
        child_result = collect_and_analyze("frequency-child", ["OUTCAR"])
        assert child_result["status"] == "observed", child_result["blockers"]
        assert child_result["parent_geometry_matches_output"] is True
        child_outcar.write_text("vasp.6.4\n" + lattice + positions.replace("0.1 0 0", "0.2 0 0") + modes)
        assert "frequency_parent_executed_positions_mismatch" in collect_and_analyze(
            "frequency-child", ["OUTCAR"]
        )["blockers"]
        child_outcar.write_text("vasp.6.4\n" + lattice.replace("4.1 0 0", "4.2 0 0") + positions + modes)
        assert "frequency_parent_executed_lattice_mismatch" in collect_and_analyze(
            "frequency-child", ["OUTCAR"]
        )["blockers"]
        static = prepare("static-child", source, task_family="static", input_path=str(contcar),
                         scientific_spec=child_options["scientific_spec"])
        assert static["status"] == "prepared", static.get("blockers")
        static_dir = project_root / "03_计算" / "static-child_01"
        outcar_static = outcar_relax.replace("IBRION = 2\nISIF = 3", "IBRION = -1\nISIF = 2\nNSW = 0")
        (static_dir / "OUTCAR").write_text(outcar_static)
        (static_dir / "CONTCAR").write_text(final_geometry)
        static_result = collect_and_analyze("static-child", ["OUTCAR", "CONTCAR"], "parent_geometry_observation")
        assert static_result["status"] == "observed"
        (static_dir / "CONTCAR").write_text(
            final_geometry.replace("Direct\n0.1 0 0", "Selective Dynamics\nDirect\n0.1 0 0 F T T"))
        static_result = collect_and_analyze("static-child", ["OUTCAR", "CONTCAR"], "parent_geometry_observation")
        assert "selective_dynamics_mask_changed" in static_result["blockers"]
        (static_dir / "OUTCAR").write_text(outcar_static.replace("NSW = 0", "NSW = 4"))
        static_result = collect_and_analyze("static-child", ["OUTCAR", "CONTCAR"], "parent_geometry_observation")
        assert "static_parent_executed_with_ionic_steps" in static_result["blockers"]
        contcar.write_text(final_geometry.replace("0.1 0 0", "0.2 0 0"))
        rejected = prepare("frequency-stale-parent", source / "dfpt", **child_options)
        assert "vasp_parent_geometry_poscar_bytes_mismatch" in rejected["blockers"]

        aimd = project_root / "03_计算" / "aimd_01"
        xdat = POSCAR.removesuffix("Direct\n0 0 0\n") + "".join(
            f"Direct configuration= {i}\n0 0 0\n" for i in range(1, 6))
        (aimd / "OSZICAR").write_text("".join(
            f"{i} T= {300+i} E= {-3+.001*i} F= -3.1 mag= 1\n" for i in range(1, 6)))
        md_out = "".join(
            f"Iteration {i}( 1)\naborting loop because EDIFF is reached\n"
            f"temperature T= {300+i} K\nfree energy TOTEN = -3.1 eV\n" for i in range(1, 6))
        (aimd / "OUTCAR").write_text(md_out + footer)
        artifacts = ["OUTCAR", "OSZICAR", "XDATCAR"]
        (aimd / "XDATCAR").write_text(xdat.replace("configuration= 4", "configuration= 3"))
        damaged = collect_and_analyze("aimd", artifacts)
        assert "incomplete_trajectory" in damaged["trajectory"]["blockers"]
        assert "trajectory_handoff" not in damaged
        (aimd / "XDATCAR").write_text(xdat)
        sampled = collect_and_analyze("aimd", artifacts)
        trajectory = sampled["trajectory"]
        assert trajectory["status"] == "ok"
        assert trajectory["segments"][0]["energy_slope_ev_ps"] == pytest.approx(1)
        assert trajectory["temperature_crosscheck"]["status"] == "consistent"
        assert not trajectory["ensemble_equilibration_verified"]
        handoff = sampled["trajectory_handoff"]
        assert handoff["source_sha256"] == {
            name: hashlib.sha256((aimd / name).read_bytes()).hexdigest() for name in artifacts
        }
        # Test-only integration with the independent trajectory consumer.
        from chem_compute_md.aimd_trajectory import get_aimd_frame, ingest_aimd_trajectory

        store = evidence / "aimd.sqlite"
        source_segment = {**handoff["segment"], "source_kind": "synthetic"}
        imported = ingest_aimd_trajectory(store, [source_segment])
        assert imported["frame_count"] == 5, imported
        frame = get_aimd_frame(store, 5)
        assert frame["thermo"]["temperature_k"] == 305
        assert frame["time_fs"] == 5
    finally:
        process.kill()
        process.wait()


def test_project_fixed_density_dos_requires_all_spin_grids_even_with_matching_digest(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "packages" / "chem_compute_core" / "tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    project = tmp_path / "project"
    static = project / "03_计算" / "scf"
    static.mkdir(parents=True)
    source = project / "01_原始" / "dos"
    source.mkdir(parents=True)
    for name, content in {"POSCAR": POSCAR, "KPOINTS": KPOINTS, "POTCAR": POTCAR}.items():
        (source / name).write_text(content)
    (source / "INCAR").write_text("ENCUT=400\nNSW=0\nICHARG=11\nISPIN=2\nLCHARG=.FALSE.\nNEDOS=101\n")
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    density = static / "CHGCAR"
    total = POSCAR + "\n1 1 2\n1.0 1.0\n"
    spin = "1 1 2\n0.2 -0.2\n"
    with start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(project),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
        "CHEM_COMPUTE_AUTHORITY_DB": str(evidence / "authority.sqlite3"),
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
    }) as server:
        initialize_mcp(server)

        def plan(name, text):
            density.write_text(text)
            digest = hashlib.sha256(density.read_bytes()).hexdigest()
            return call_mcp_tool(server, "chem_compute_project_prepare", {
                "task_id": name, "task_family": "dos", "engine": "vasp", "backend": "local",
                "project_root": str(project), "source_directory": str(source),
                "workdir": str(project / "03_计算" / (name + "_01")), "execute": False,
                "input_paths": [str(density)], "scientific_spec": {"vasp_parent_artifacts": {"CHGCAR": digest}},
            })

        cases = {
            "ok": total + spin,
            "truncated": total + "1 1 2\n0.2\n",
            "nonfinite": total + "1 1 2\n0.2 nan\n",
            "scalar": total,
            "metadata": total + "-0.00300\n" + spin,
        }
        reports = {name: plan(name, text) for name, text in cases.items()}
        assert reports["ok"]["status"] == "planned", reports["ok"].get("blockers")
        assert {name: r["status"] for name, r in reports.items()} == {
            "ok": "planned", "truncated": "blocked", "nonfinite": "blocked",
            "scalar": "blocked", "metadata": "planned",
        }
        for name, reason in {
            "truncated": "vasp_chgcar_grid_or_augmentation_truncated",
            "nonfinite": "vasp_chgcar_density_nonfinite",
            "scalar": "vasp_chgcar_spin_grid_count_mismatch",
        }.items():
            assert reason in reports[name]["blockers"]

        (source / "INCAR").write_text("ENCUT=400\nNSW=0\nICHARG=11\nLNONCOLLINEAR=T\nLCHARG=.FALSE.\nNEDOS=101\n")
        paw = "augmentation occupancies 1 2\n0.1 0.2\naugmentation occupancies (imaginary part) 1 2\n0.1 -0.1\n"
        part = "0.0E+00 0.0E+00 2.0E+00 0.0E+00\n" + spin + paw
        assert plan("spinor", total + paw + part * 3)["status"] == "planned"
        assert plan("spinor-missing", total + paw + part * 2)["status"] == "blocked"


def test_native_spacing_script_uses_checked_input_mode(tmp_path):
    import subprocess

    from chem_compute_vasp.project_engine import VaspProjectEngine

    engine = VaspProjectEngine(None)
    contents = {"POSCAR": POSCAR.encode(), "POTCAR": POTCAR.encode(),
                "INCAR": b"NSW=0\nENCUT=400\nKSPACING=0.3\nKGAMMA=F\n"}
    args = dict(task_id="sample", task_family="static", workdir=str(tmp_path), remote_workdir=str(tmp_path),
                resources=dict(nodes=1, ntasks=2, mem="2G", partition="test", walltime="00:05:00"))
    assert engine.check(dict(contents, INCAR=b"NSW=0\n"), args)["blockers"] == ["vasp_native_input_missing:KPOINTS"]
    with pytest.raises(ValueError, match="incar_kspacing_ambiguous"):
        engine.check(dict(contents, INCAR=contents["INCAR"] + b"kspacing=.1\n"), args)
    with pytest.raises(ValueError, match="vasp_band_requires"):
        engine.check(contents, dict(args, task_family="band"))
    wrong_axis = engine.check(contents, dict(args, scientific_spec={"periodic_boundary_flags": [True, False, True]}))
    assert "vacuum_axis_b_requires_one_point_zero_shift" in wrong_axis["blockers"]
    check = engine.check(contents, args)
    assert check["require_kspacing"]
    assert check["task_family_check"]["details"]["sampling_review"]["mesh"] == [6, 6, 6]
    rendered = engine.script(dict(args, _project_preparation_plan={"check": check}))
    assert hashlib.sha256(rendered.encode()).hexdigest() == check["slurm_script_sha256"]
    assert "test -s KPOINTS" not in rendered and "test -s KPOINTS" in engine.script(args)
    # Exercise just the input guards: no scheduler, module, launcher or engine invocation.
    fragment = rendered[rendered.index("test -s INCAR"):rendered.index("test -s POTCAR") + len("test -s POTCAR")]
    for name, data in contents.items():
        (tmp_path / name).write_bytes(data)
    restored = dict(args, project_root=str(tmp_path.parent), source_directory=tmp_path.name,
                    input_file="POSCAR", _project_preparation_plan={"check": check})
    assert engine.sources(restored) == {name: tmp_path / name for name in contents}
    for stale in (False, True):
        if stale:
            (tmp_path / "KPOINTS").write_text(KPOINTS)
        result = subprocess.run(["bash", "-ec", fragment], cwd=tmp_path, capture_output=True, check=False)
        assert result.returncode == (96 if stale else 0)
    with pytest.raises(ValueError, match="incar_kspacing_requires_absent_kpoints"):
        engine.check(contents, restored)
    assert (tmp_path / "KPOINTS").read_text() == KPOINTS
