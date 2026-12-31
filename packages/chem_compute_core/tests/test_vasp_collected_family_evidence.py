"""Read-only VASP family tools through the public compute MCP router."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from _mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    skill_example,
    start_mcp_server,
    write_minimal_vasp_input_set,
)
from jsonschema import validate


@pytest.fixture(scope="module")
def route(tmp_path_factory):
    root = tmp_path_factory.mktemp("vasp-readback")
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(root),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(root),
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
        "CHEM_COMPUTE_AUTHORITY_DB": str(root / "authority.sqlite3"),
    })
    try:
        initialize_mcp(process)
        assert "vasp" in call_mcp_tool(process, "chem_compute_list_servers", {"compact": True})["servers"]
        schemas = {}

        def run(name, directory, *, case=None, **options):
            if name not in schemas:
                catalog = call_mcp_tool(process, "chem_compute_list_tools", {
                    "server": "vasp", "tools": [name], "detail": "full",
                })
                schemas[name] = catalog["tools"][0]["inputSchema"]
            request = (skill_example("chem-vasp-real-compute-runbook", name, case=case)
                       if case else {"server": "vasp", "tool": name, "arguments": {}})
            assert (request["server"], request["tool"]) == ("vasp", name)
            args = request["arguments"]
            if directory is not None:
                args["workdir"] = str(directory)
            args.update(options)
            validate(args, schemas[name])
            reply = call_mcp_tool(process, "chem_compute_call_tool", request)
            assert reply["handler_executed"] and not reply["can_promote_to_success"]
            return reply["result"]

        yield run
    finally:
        process.stdin.close()
        process.wait(timeout=15)


def test_restart_needs_intact_matching_geometry(route, tmp_path):
    write_minimal_vasp_input_set(tmp_path)
    poscar = (tmp_path / "POSCAR").read_text()
    final = tmp_path / "CONTCAR"
    for content, blocker in [
        ("partial", "contcar_structure_incomplete"),
        (poscar.replace("\nH\n", "\nO\n"), "poscar_contcar_species_mismatch"),
    ]:
        final.write_text(content)
        assert blocker in route("vasp_restart_check", tmp_path)["blockers"]
    final.write_text(poscar)
    result = route("vasp_restart_check", tmp_path, case="restart_geometry")
    assert result["status"] == "ok" and "restart_wave_or_charge_artifacts_not_seen" in result["warnings"]
    assert result["scientific_qualification_status"] == "not_evaluated"


def test_native_spectral_completion_and_recovery(route, tmp_path):
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text("ENCUT=400\nEDIFF=1E-5\nNSW=0\nICHARG=11\nLORBIT=11\nNEDOS=2\n")
    dos = tmp_path / "DOSCAR"
    dos.write_text("header\n" * 5 + "5 -5 2 0.2 1\n0 1 2\n")
    assert "doscar_total_table_incomplete" in route("vasp_dos_band_check", tmp_path)["blockers"]
    dos.write_text(dos.read_text() + "1 2 3\n")
    bands = tmp_path / "EIGENVAL"
    bands.write_text("header\n" * 5 + "2 1 2\n0 0 0 1\n1 -1 2\n")
    assert "eigenval_band_table_incomplete" in route("vasp_dos_band_check", tmp_path)["blockers"]
    bands.write_text(bands.read_text() + "2 0.5 0\n")
    verified = route("vasp_dos_band_check", tmp_path, case="collected_dos")
    assert verified["status"] == "ok"
    assert verified["details"]["declared_dos_point_count"] == 2
    incar = tmp_path / "INCAR"
    incar.write_text(incar.read_text().replace("NEDOS=2", "NEDOS=3"))
    assert "doscar_nedos_mismatch" in route("vasp_dos_band_check", tmp_path)["blockers"]
    assert route("vasp_parse_dos_band", tmp_path)["band_gap"] == pytest.approx(1.5)
    dos.unlink()
    bands.unlink()
    (tmp_path / "vasprun.xml").write_text("<modeling><calculation>")
    assert "vasprun_xml_incomplete_or_changed" in route("vasp_dos_band_check", tmp_path)["blockers"]
    xml = tmp_path / "vasprun.xml"
    table = "<eigenvalues><array><set><r>-1.5 2</r></set></array></eigenvalues>"
    xml.write_text(f"<modeling><calculation>{table}</calculation><calculation/></modeling>")
    assert "vasprun_xml_spectral_rows_missing" in route("vasp_dos_band_check", tmp_path)["blockers"]
    xml.write_text(f"<modeling><calculation>{table}</calculation></modeling>")
    observed = route("vasp_dos_band_check", tmp_path)
    assert observed["details"]["xml_spectral_rows"] == {"eigenvalues": 1, "dos": 0}
    assert "xml_spectrum_not_verified" in observed["warnings"]
    xml.write_text(xml.read_text().replace("-1.5 2", "-1.5 ****"))
    assert "vasprun_xml_spectral_row_invalid" in route("vasp_dos_band_check", tmp_path)["blockers"]


def test_projected_spin_channels_and_partial_exports(route, tmp_path):
    up = tmp_path / "UP.dat"
    down = tmp_path / "DN.dat"
    up.write_text("# Energy s p\n-1 1 2\n0 2 2\n1 1 1\n")
    down.write_text("# Energy s p\n-1 -1 -2\n0 -2 -2\n1 -1 -1\n")
    (tmp_path / "alias.dat").hardlink_to(up)
    spec = skill_example("chem-vasp-real-compute-runbook", "vasp_parse_dos_band",
                         case="signed_pdos")["arguments"]["projected_dos"]

    def read(**other):
        return route("vasp_parse_dos_band", tmp_path, case="signed_pdos", projected_dos={**spec, **other})

    assert read(spin_down_file="alias.dat")["status"] == "partial"
    assert not (tmp_path / "summed.dat").exists()
    valid = read()
    assert valid["status"] == "ok"
    expected = "# Energy(eV) up down\n-1 3 -3\n0 4 -4\n1 2 -2\n"
    assert (tmp_path / "summed.dat").read_text() == expected
    incomplete = read(output_png="wrong-extension.dat")
    assert incomplete["status"] == "partial"
    assert incomplete["projected_dos"]["plot_artifact"]["status"] == "unavailable"
    assert incomplete["projected_dos"]["artifact"]["publication"]["reused_files"] == ["summed.dat"]
    down.write_text(down.read_text().replace("-1 -1", "-2 -1"))
    shifted = read()
    assert shifted["status"] == "partial"
    assert shifted["projected_dos"]["reason"] == "vaspkit_pdos_spin_grid_mismatch"
    assert (tmp_path / "summed.dat").read_text() == expected


def test_neb_collection_preserves_declared_endpoint_and_rejects_duplicate_tags(route, tmp_path):
    import chem_compute_vasp

    source = Path(chem_compute_vasp.__file__).parent / "reference_fixtures/neb_project_qualification"
    root = shutil.copytree(source, tmp_path / "neb")
    (root / "INCAR").write_text("ENCUT=400; IMAGES=2 ! IMAGES=1\n")
    report = route("vasp_neb_check", root)
    assert report["status"] == "partial" and "missing_neb_image:03" in report["parser_blockers"]
    assert report["images"][-1]["role"] == "internal"
    (root / "INCAR").write_text("IMAGES=2; images=1\n")
    ambiguous = route("vasp_neb_check", root)
    assert "neb_images_invalid" in ambiguous["parser_blockers"]
    assert all(i["role"] != "final" for i in ambiguous["images"])


def test_neb_missing_interior_and_interrupted_cycle(route, tmp_path):
    import chem_compute_vasp

    source = Path(chem_compute_vasp.__file__).parent / "reference_fixtures/neb_project_qualification"
    root = shutil.copytree(source, tmp_path / "neb", ignore=shutil.ignore_patterns("01", "INCAR"))
    missing = route("vasp_neb_check", root)
    assert missing["status"] == "partial" and "missing_neb_image:01" in missing["parser_blockers"]
    shutil.copytree(source / "01", root / "01")
    shutil.copyfile(source / "INCAR", root / "INCAR")
    log = root / "01/OSZICAR"
    complete = log.read_text()
    for suffix, reason in [
        ("DAV: 1 -3 0.1 0.01\n", "oszicar_newer_electronic_cycle_pending"),
        (" 2 F= **** E0= 1\n", "oszicar_last_ionic_step_invalid"),
        (" 2 F= -2.1 E0= -2.5E+", "oszicar_last_ionic_step_invalid"),
    ]:
        log.write_text(complete + suffix)
        observed = route("vasp_parse_neb", root)
        assert observed["status"] == "partial"
        assert reason in observed["images"][1]["parser_blockers"]
    log.write_text(complete)
    valid = route("vasp_neb_check", root, case="collected_images")
    assert valid["status"] == "completed" and not valid["scientific_qualification_performed"]
    assert valid["images"][1]["energy_sigma0_ev"] == pytest.approx(-255.65472488)
    assert valid["images"][1]["final_energy_ev"] == pytest.approx(-255.97297811)
    unbound = route("vasp_neb_qualify_project", None, case="bound_neb",
                    project_root=str(tmp_path), task_ref={"ref_type": "model", "ref_id": "mlip"})
    assert unbound["status"] == "blocked"
    assert not unbound["scientific_success"] and not unbound["full_artifact_readback_verified"]


def test_preflight_and_neb_endpoint_mismatch_are_separate_from_acceptance(route, tmp_path):
    root = tmp_path / "relax"
    write_minimal_vasp_input_set(root)
    (root / "INCAR").write_text(
        "ENCUT = 400\nEDIFF = 1E-5\nIBRION = 2\nNSW = 60\nISIF = 2\n"
        "EDIFFG = -.02\nISMEAR = 0\nSIGMA = 0.05\n"
    )
    (root / "slurm.sh").write_text(
        "#!/bin/sh\n#SBATCH -N 1\n#SBATCH -n 1\n#SBATCH -t 00:05:00\nmodule load vasp\nvasp_std\n"
    )
    readiness = route("vasp_task_readiness_audit", root, case="local_preflight")
    assert readiness["status"] == "REVIEW"
    assert not any(item["risk"] in {"BLOCK", "FAIL"} for item in readiness["findings"])
    batch = route("vasp_compute_task_audit", tmp_path, stage="preflight", task_family="relax", backend="local",
                  task_directories=[root.name, "missing"])
    assert batch["status"] == "observed"
    assert [row["status"] for row in batch["tasks"]] == ["REVIEW", "unavailable"]
    initial = root / "POSCAR"
    final = tmp_path / "end"
    final.write_text(initial.read_text().rstrip().removesuffix("0 0 0") + "0 0 1\n")
    settings = dict(initial_poscar=str(initial), final_poscar=str(final), neb_images=1, incar={"IMAGES": 1})
    gate = route("vasp_neb_input_consistency_gate", None, **settings)
    assert gate["gate_status"] == "PASS" and not gate["can_promote_to_success"]
    final.write_text(final.read_text().replace("\n1\nCartesian", "\n2\nCartesian") + "0 0 0\n")
    blocked = route("vasp_neb_input_consistency_gate", None, **settings)
    assert "neb_endpoint_atom_count_mismatch" in blocked["blockers"]


def test_terminal_scheduler_evidence_overrides_stale_running_stage(route, tmp_path):
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text("ENCUT=400\nEDIFF=1E-5\nNSW=60\nIBRION=2\n")
    (tmp_path / "OUTCAR").write_text("vasp.6.2.1\nIteration 1( 1)\n")
    (tmp_path / "OSZICAR").write_text("DAV: 1 -3 0.1 0.01\n")
    (tmp_path / "CONTCAR").touch()
    task = dict(task_family="relax", backend="local")
    running = route("vasp_compute_task_audit", tmp_path, stage="relax", scheduler_state="RUNNING", **task)
    assert running["vasp"]["status"] == "running"
    (tmp_path / "OUTCAR.tail").write_text("General timing and accounting informations for this job\n")
    (tmp_path / "OUTCAR").write_text(
        "General timing and accounting informations for this job\nIteration 2( 1)\n"
    )
    restarted = route("vasp_compute_task_audit", tmp_path, stage="relax", **task)
    assert restarted["vasp"]["status"] == "running"
    for state, stage in [("FAILED", "relax"), ("TIMEOUT", "running"), ("COMPLETED", "relax")]:
        result = route("vasp_compute_task_audit", tmp_path, case="terminal_relax",
                       stage=stage, scheduler_state=state)
        assert result["vasp"]["status"] not in {"running", "accepted"}
        assert "monitor" not in result["recommended_actions"]
        assert result["sections"]["vasp"]["status"] in {"FAIL", "BLOCK"}
        if state != "COMPLETED":
            assert result["sections"]["scheduler"]["status"] == "FAIL"


def test_requested_elf_and_mode_readbacks_do_not_succeed_on_missing_files(route, tmp_path):
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "CHGCAR").touch()
    charge = route("vasp_charge_post_check", tmp_path, case="collected_elf")
    assert charge["status"] == "needs_attention" and charge["elf"]["status"] == "unavailable"
    assert "charge_artifact_unusable:CHGCAR" in charge["blockers"]
    empty = route("vasp_parse_phonon", tmp_path, case="neb_native_modes")
    assert empty["status"] == "partial"
    assert empty["harmonic_thermochemistry"]["reason"] == "frequency_outcar_missing"


def test_charge_elf_and_fragment_readback_with_distinct_files(route, tmp_path):
    write_minimal_vasp_input_set(tmp_path)
    poscar = (tmp_path / "POSCAR").read_text().rstrip()

    def charge(**options):
        return route("vasp_charge_post_check", tmp_path, **options)

    settings = dict(structure="POSCAR", output_directory="elf")
    stage = charge(prepare_elf=settings)
    assert stage["status"] == "inputs_prepared" and not stage["submission_performed"]
    assert "LELF" in (tmp_path / "elf/INCAR").read_text()
    assert charge(prepare_elf=settings)["status"] == "BLOCK"
    (tmp_path / "lobsterin").write_text("basisSet pbeVaspFit2015\nbasisfunctions H 1s\n")
    lobster = charge(prepare_lobster_reference=dict(
        structure="POSCAR", output_directory="lobster", nbands=3, lobsterin="lobsterin",
    ))
    assert lobster["status"] == "inputs_prepared" and not lobster["submission_performed"]
    grid = "\n\n2 1 1\n"
    elf = tmp_path / "ELFCAR"
    elf.write_text(poscar + grid + "0.25\n")
    assert "elf_grid_unavailable" in charge(inspect_elf=True)["blockers"]
    elf.write_text(poscar + grid + "0.25 0.75\n")
    result = charge(case="collected_elf")
    assert result["status"] == "ok" and result["elf"]["grid_shape"] == [2, 1, 1]
    assert result["elf"]["channels"]["total"] == {"minimum": .25, "maximum": .75}

    pair = poscar.replace("\n1\nCartesian", "\n2\nCartesian") + "\n0 0 1"
    (tmp_path / "AB").write_text(pair + "\n")
    plan = dict(system_structure="AB", adsorbate_indices=[1], fft_grid=[2, 1, 1])
    assert charge(prepare_fragments=plan)["status"] == "planned"
    prepare = dict(plan, output_directory="fragments")
    assert charge(prepare_fragments=prepare)["status"] == "prepared"
    assert charge(prepare_fragments=prepare)["status"] == "BLOCK"
    (tmp_path / "system").write_text(pair + grid + "1.4 1.6\n")
    (tmp_path / "slab").write_text(poscar + grid + "0.5 0.5\n")
    (tmp_path / "alias").hardlink_to(tmp_path / "slab")
    (tmp_path / "adsorbate").write_text(poscar.removesuffix("0 0 0") + "0 0 1" + grid + "1 1\n")
    sources = dict(system="system", slab="slab", adsorbate="adsorbate")
    failed = charge(charge_difference=dict(sources, adsorbate="alias"))
    assert "distinct_charge_grid_files_required" in failed["blockers"]
    restored = charge(charge_difference=sources)
    assert restored["integrated_delta_charge_e"] == pytest.approx(0)


def test_distinct_outcar_names_cannot_reuse_same_charge_point(route, tmp_path):
    for i in range(3):
        (tmp_path / f"output{i}").write_text(
            "Iteration 1( 1)\naborting loop because EDIFF is reached\nE-fermi : 0.0\n"
            f"vacuum level on the upper side and lower side of the slab : {4.5 + i} 4.5\n"
            "General timing and accounting informations\n"
        )
    (tmp_path / "duplicate").hardlink_to(tmp_path / "output0")
    series = dict(vacuum_side="upper", reference_energy_ev=4.5,
                  points=[dict(outcar=f"output{i}", charge_e=i) for i in range(3)])
    assert route("vasp_charge_post_check", tmp_path, fixed_charge_series=series)["status"] == "review"
    series["points"][1]["outcar"] = "duplicate"
    failed = route("vasp_charge_post_check", tmp_path, fixed_charge_series=series)
    assert failed["reason"] == "distinct_charge_series_outcars_required_under_workdir"


@pytest.mark.parametrize("damage", ["append", "bad_mode", "prefix"])
def test_thermal_readback_requires_intact_final_cycle_and_mode_columns(route, tmp_path, damage):
    path = tmp_path / "OUTCAR"
    cycle = "Iteration 1( 1)\naborting loop because EDIFF is reached\n"
    mode = "1 f = 3 THz 100 cm-1 12.4 meV\n"
    end = "General timing and accounting informations\n"
    if damage == "bad_mode":
        mode += "2 f/i = 1 THz 33 cm-1 **** meV\n"
    if damage == "prefix":
        mode = mode.replace("12.4", "3e+12.4")
    path.write_text(cycle + mode + end + (cycle.replace("1(", "2(") if damage == "append" else ""))
    parsed = route("vasp_parse_phonon", tmp_path, temperature_k=300., expected_mode_count=1)
    assert parsed["status"] == "partial"
    assert parsed["harmonic_thermochemistry"]["status"] == "unavailable"
    assert parsed["outcar_frequency_summary"]["observed_mode_count"] >= 1


def test_perturbed_elastic_response_is_not_static_eos_data(route, tmp_path):
    # Reduced VASP finite difference sequence, distinct from the equilibrium structure.
    first = (
        "IBRION = 6  ionic relax\nISIF = 3\nIteration 1( 1)\naborting loop because EDIFF is reached\n"
        "in kB 21.90875 21.90875 21.90875 0 0 0\nexternal pressure = 21.91 kB\n"
        "volume of cell : 40.03\nfree energy TOTEN = -10.77996857 eV\n"
    )
    last = (
        "Iteration 2( 1)\naborting loop because EDIFF is reached\n"
        "in kB 21.89221 22.03793 22.03793 0 -5.83408 0\nexternal pressure = 21.99 kB\n"
        "volume of cell : 40.03\nfree energy TOTEN = -10.77841684 eV\n"
        "TOTAL ELASTIC MODULI (kBar)\n Direction XX YY ZZ XY YZ ZX\n -------\n"
        "XX 1600 640 640 0 0 0\nYY 640 1600 640 0 0 0\nZZ 640 640 1600 0 0 0\n"
        "XY 0 0 0 730 0 0\nYZ 0 0 0 0 760 0\nZX 0 0 0 0 0 740\n"
        "General timing and accounting informations\n"
    )
    output = tmp_path / "OUTCAR"
    output.write_text(first + " 0.0 0.0 0.0\n" * 160_000 + last)
    result = route("vasp_parse_elastic_eos", tmp_path, case="elastic_response")
    row = result["rows"][0]
    assert not result["fit_input"] and result["tensor_review_labels"] == [tmp_path.name]
    assert row["energy"] is row["stress_kb"] is row["volume"] is None
    assert "stress_tensor_gpa_tension_positive" not in row
    reference = row["reference_state"]
    assert reference["energy_ev"] == pytest.approx(-10.77996857)
    assert reference["stress_kb"][3:] == [0, 0, 0]
    assert reference["external_pressure_kb"] == pytest.approx(21.91)
    tensor = row["elastic_tensor"]
    assert tensor["stiffness_gpa"][3][3] == pytest.approx(76)
    assert "nonzero_reference_stress" in tensor["blockers"]
    assert tensor["scope"] != "zero_external_stress_linear_elasticity"
    blocked = route("vasp_parse_elastic_eos", tmp_path, fit="p3")
    assert blocked["retry_labels"] == [tmp_path.name]
    assert blocked["rows"][0]["blocker"] == "independent_static_volume_point_required"
    output.write_text(last)
    missing = route("vasp_parse_elastic_eos", tmp_path)["rows"][0]
    assert not missing["reference_state"]
    assert "reference_stress_unknown" in missing["elastic_tensor"]["blockers"]
    output.write_text(first + last.split("TOTAL ELASTIC")[0])
    interrupted = route("vasp_parse_elastic_eos", tmp_path)
    assert interrupted["fit_input"] == [] and interrupted["rows"][0]["stress_kb"] is None


def test_eos_does_not_fit_with_a_previous_cycles_energy(route, tmp_path):
    for volume in range(8, 13):
        directory = tmp_path / f"vol-{volume}"
        write_minimal_vasp_input_set(directory)
        body = (
            "vasp.6.2.1\nIteration 1( 1)\naborting loop because EDIFF is reached\n"
            f"volume of cell : {volume}\nfree energy TOTEN = {-5 + .05 * (volume - 10)**2} eV\n"
            "in kB 1 2 3 4 5 6\nGeneral timing and accounting informations\n"
        )
        output = directory / "OUTCAR"
        output.write_text(body)
    for header in ("vasp.6.2.1\nIteration 1( 1)", "Iteration 2( 1)"):
        output.write_text(body + header + "\naborting loop because EDIFF is reached\n"
                          "in kB 1 2 3 4 5 6\nGeneral timing and accounting informations\n")
        partial = route("vasp_parse_elastic_eos", tmp_path, case="volume_series")
        assert partial["retry_labels"] == ["vol-12"] and "fit" not in partial
        affected = next(row for row in partial["rows"] if row["label"] == "vol-12")
        assert affected["energy"] is None
        if header.startswith("vasp"):
            assert affected["volume"] is None and affected["stress_review"] == "unavailable"
    output.write_text(body)
    valid = route("vasp_parse_elastic_eos", tmp_path, case="volume_series")
    assert valid["fit"]["volume_angstrom3"] == pytest.approx(10)
    assert valid["fit"]["bulk_modulus_gpa"] == pytest.approx(160.21766)


@pytest.mark.parametrize(("family", "tags"), [
    ("aimd", "TEBEG=300\nNSW=2\nIBRION=0\nPOTIM=1\nSMASS=-3\n"),
    ("hybrid", "NSW=0\nLHFCALC=T\nHFSCREEN=0.2\n"),
    ("defect", "NSW=0\nNELECT=1\n"),
    ("phonon", "IBRION=5\nNSW=1\nNFREE=2\n"),
    ("elastic_eos", "ISIF=2\nNSW=0\n"),
])
def test_specialized_readbacks_require_completed_execution(route, tmp_path, family, tags):
    write_minimal_vasp_input_set(tmp_path)
    tags = "ENCUT=400\nEDIFF=1E-5\n" + tags
    (tmp_path / "INCAR").write_text(tags)
    outcar = tmp_path / "OUTCAR"
    cycles = 2 if family == "aimd" else 1
    text = "vasp.6.2.1\n" + tags + "".join(
        f"Iteration {i}( 1)\naborting loop because EDIFF is reached\nfree energy TOTEN = -5 eV\n"
        for i in range(1, cycles + 1)
    )
    if family == "defect":
        (tmp_path / "defect.json").write_text("{}")
    if family == "elastic_eos":
        text += "in kB 1 2 3 4 5 6\n"
    if family == "phonon":
        text += "".join(f"{i} f = 3 THz 100 cm-1 12.4 meV\n" for i in (1, 2, 3))
    if family == "aimd":
        (tmp_path / "OSZICAR").write_text("1 T= 300. E= -5.0 F= -5\n2 T= 301. E= -5.1 F= -5\n")
        (tmp_path / "XDATCAR").write_text(
            (tmp_path / "POSCAR").read_text().split("Cartesian")[0]
            + "Direct configuration= 1\n0 0 0\nDirect configuration= 2\n.01 0 0\n"
        )
    tool = f"vasp_{family}_check"
    text += "General timing and accounting informations for this job:\n"
    outcar.write_text(text + "vasp.6.2.1\n")
    assert "execution_evidence_incomplete" in route(tool, tmp_path)["blockers"]
    outcar.write_text(text.replace("TOTEN = -5", "TOTEN = ***"))
    assert "final_cycle_toten_invalid_or_missing" in route(tool, tmp_path)["blockers"]
    outcar.write_text(text)
    result = route(tool, tmp_path)
    assert result["status"] == "ok" and result["scientific_qualification_status"] == "not_evaluated"
    assert result["details"]["electronic_cycles"]["cycles"] == cycles
    if family == "phonon":
        assert result["details"]["energy_ev"] is None
        assert result["details"]["diagnostic_last_cycle_toten_ev"] == pytest.approx(-5)
    else:
        assert result["details"]["energy_ev"] == pytest.approx(-5)
    if family == "aimd":
        assert result["details"]["trajectory"]["oszicar_steps"] == 2
    if family == "defect":
        assert not result["details"]["correction_verified"]
    if family == "phonon":
        assert result["details"]["mode_count"] == 3
        modes = route("vasp_parse_phonon", tmp_path, case="neb_native_modes", transition_state=False)
        assert modes["harmonic_thermochemistry"]["zero_point_energy_ev"] == pytest.approx(.0186)


def test_preflight_distinguishes_band_and_scf_dos(route, tmp_path):
    from pymatgen.io.vasp.inputs import Incar

    write_minimal_vasp_input_set(tmp_path)
    plan = route("vasp_recommend_task_settings", tmp_path, task_family="band")
    assert plan["method_profile"] == "band"
    assert "NEDOS" not in plan["recommendation"]["incar"]
    args = dict(task_family="band", line_path=["G 0 0 0", "X 0.5 0 0"], write=False)
    compiled = route("vasp_input_bundle_compile", tmp_path, **args)
    assert compiled["profile"] == "band", compiled
    assert compiled["method_defaults"] == "vasp.fixed_density_line.v1"
    assert plan["recommendation"]["incar"]["ICHARG"]["source"] == compiled["method_defaults"]
    for name in ("INCAR", "KPOINTS", "runbook.md"):
        (tmp_path / name).write_text(compiled["files"][name]["content"])
    incar = Incar.from_file(tmp_path / "INCAR")
    assert "NEDOS" not in incar and incar["ICHARG"] == 11 and not incar["LCHARG"]
    bad = route("vasp_input_bundle_compile", tmp_path, **args, incar_overrides={"ICHARG": 2})
    assert "line_mode_requires_fixed_density" in bad["blockers"]

    def check(**options):
        return route("vasp_task_family_check", tmp_path, case="band_preflight", **options)

    charge = tmp_path / "CHGCAR"
    assert "nonempty_chgcar_required_for_icharg" in check()["blockers"]
    charge.write_bytes(b"")
    assert "nonempty_chgcar_required_for_icharg" in check()["blockers"]
    charge.write_text((tmp_path / "POSCAR").read_text() + "\n1 1 2\n1 1\n")
    valid = check()
    assert valid["status"] == valid["profile_summary"]["status"] == "ok", valid
    assert valid["profile"] == "band"
    assert "vasp_dos_requires_brillouin_zone_sampling" in check(task_family="dos")["blockers"]
    (tmp_path / "KPOINTS").write_text("Gamma\n0\nGamma\n4 4 1\n0 0 0\n")
    assert "band_path_requires_line_mode_or_reviewed_points" in check()["blockers"]
    charge.unlink()
    (tmp_path / "runbook.md").write_text("method_profile: dos\n")
    incar.update(ICHARG=2, NEDOS=101)
    incar.write_file(tmp_path / "INCAR")
    scf = check(task_family="dos")
    assert scf["status"] == scf["profile_summary"]["status"] == "ok", scf
    assert "static_chgcar_prerequisite_not_seen" not in scf["warnings"]
    audit = route("vasp_task_readiness_audit", tmp_path, task_family="dos", stage="preflight")
    assert not any(row["check_id"] == "dos_band.chgcar_missing" for row in audit["findings"])


def test_fixed_density_preflight_uses_the_ordered_chgcar_header_not_file_size(route, tmp_path):
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "KPOINTS").write_text("Gamma\n0\nGamma\n4 4 1\n0 0 0\n")
    incar = tmp_path / "INCAR"
    incar.write_text("ENCUT=400\nEDIFF=1E-5\nNSW=0\nICHARG=11\nLCHARG=.FALSE.\nLORBIT=11\nNEDOS=2001\n")
    (tmp_path / "runbook.md").write_text("method_profile: dos\n")
    cell = "slab\n1\n4 0 0\n2 4 0\n0 0 15\nH\n2\n"
    (tmp_path / "POSCAR").write_text(cell + "Selective dynamics\nDirect\n0 0 0 F F F\n.25 .5 .2 T T T\n")
    charge = tmp_path / "CHGCAR"
    header = cell + "Cartesian\n0 0 0\n4 6 3\n"  # second site + one b

    def check(text):
        charge.write_text(text + "\n1 1 2\n1.0 1.0\n")
        return route("vasp_task_family_check", tmp_path, case="band_preflight", task_family="dos")

    matched = check(header)
    assert matched["status"] == "ok"
    geometry = matched["details"]["fixed_density_geometry"]
    assert geometry["status"] == "matched" and geometry["scope"] == "geometry_header_only"
    for other, reason in (
        (header.replace("0 0 15", "0 0 25"), "fixed_density_cell_mismatch"),
        (header.replace("\nH\n", "\nFe\n"), "fixed_density_species_or_order_mismatch"),
        (header.replace("0 0 0\n4 6 3", "4 6 3\n0 0 0"), "fixed_density_position_mismatch"),
        (header.replace("4 6 3", "4 6 4"), "fixed_density_position_mismatch"),
    ):
        assert reason in check(other)["blockers"]
        audit = route("vasp_task_readiness_audit", tmp_path, task_family="dos", stage="preflight")
        assert any(row["check_id"] == "dos_band." + reason and row["risk"] == "BLOCK"
                   for row in audit["findings"])
    assert "fixed_density_geometry_unavailable" in check("not a POSCAR header\n")["warnings"]
    # ICHARG=1 may extrapolate to a new geometry. Do not treat it as fixed density.
    incar.write_text(incar.read_text().replace("ICHARG=11", "ICHARG=1"))
    assert "fixed_density_geometry" not in check(header.replace("4 6 3", "4 6 4"))["details"]


def test_band_checkpoint_snapshot_uses_metadata_without_fetching_charge(tmp_path):
    from _mcp_router_helpers import load_mcp_module

    family = load_mcp_module("servers.vasp_family_checks").vasp_family_result
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "KPOINTS").write_text("path\n20\nLine-mode\nReciprocal\n0 0 0 ! G\n0.5 0 0 ! X\n")
    (tmp_path / "INCAR").write_text("ENCUT=400\nEDIFF=1E-5\nNSW=0\nICHARG=11\nLCHARG=.FALSE.\n")
    for size in (None, 0, 4096):
        snapshot = {"CHGCAR": {"size": size, "exists": True, "fetched": False}}
        result = family(tmp_path, "band", "preflight", remote_file_metadata=snapshot)
        assert result["details"]["nonempty_chgcar_seen"] == bool(size)
        if size:
            assert result["details"]["fixed_density_geometry"]["status"] == "unverified"
            assert "fixed_density_remote_metadata_only" in result["warnings"]
        assert ("nonempty_chgcar_required_for_icharg" in result["blockers"]) == (not size)


def test_review_explicit_and_optional_band_routes_without_imposing_line_template(route, tmp_path):
    write_minimal_vasp_input_set(tmp_path)
    line = "Band\n20\nLine-mode\nReciprocal\n0 0 0 ! G\n0.5 0 0 ! X\n"
    mesh = "Mesh\n0\nGamma\n2 2 1\n0 0 0\n"
    weighted = (
        "IBZ + path\n4\nReciprocal\n0 0 0 0.5\n0.5 0.5 0 0.5\n"
        "0 0 0 0 ! G\n0.5 0 0 0 ! X\n"
    )
    common = "ENCUT=400\nEDIFF=1E-5\nNSW=0\n"
    hybrid = common + "ICHARG=2\nLHFCALC=.TRUE.\nHFSCREEN=0.2\n"
    incar = tmp_path / "INCAR"
    primary = tmp_path / "KPOINTS"
    opt = tmp_path / "KPOINTS_OPT"

    def check(family="band"):
        return route("vasp_task_family_check", tmp_path, case="band_preflight", task_family=family)

    def audit():
        result = route("vasp_task_readiness_audit", tmp_path, task_family="band", stage="preflight")
        return {row["check_id"]: row["risk"] for row in result["findings"]}

    incar.write_text(hybrid)
    primary.write_text(weighted)
    for source, family in (("mixed_weight_path", "hybrid"), ("optional_line_path", "hse")):
        report = check()
        assert not report["blockers"] and not check(family)["blockers"]
        assert report["details"]["band_path_candidate"] == source
        assert "advanced_band_path_requires_review" in report["warnings"]
        assert audit()["kpoints.advanced_band_path"] == "REVIEW"
        primary.write_text(mesh)
        opt.write_text(line)
    incar.write_text(hybrid + "LKPOINTS_OPT=.FALSE.\n")
    assert "band_path_requires_line_mode_or_reviewed_points" in check()["blockers"]
    incar.write_text(hybrid)
    opt.write_text("Band\n20\nLine-mode\nReciprocal\n")
    assert "kpoints.band_not_line_mode" in audit()
    opt.unlink()
    primary.write_text(weighted.replace("0.5 0 0 0 ! X", "0.5 0 0 NaN ! X"))
    assert "band_path_requires_line_mode_or_reviewed_points" in check()["blockers"]

    primary.write_text(line)
    incar.write_text(common + "ICHARG=12\n")
    atomic = check()
    assert not atomic["blockers"] and atomic["profile_summary"]["status"] == "ok"
    assert "fixed_density_not_from_scf_chgcar" in atomic["warnings"]
    assert "dos_band.chgcar_missing" not in audit()
    incar.write_text(common + "ICHARG=10\nISTART=1\n")
    assert "nonempty_wavecar_required_for_icharg" in check()["blockers"]
    (tmp_path / "WAVECAR").write_bytes(b"synthetic presence check only")
    assert not check()["blockers"]
    assert "dos_band.chgcar_missing" not in audit()
