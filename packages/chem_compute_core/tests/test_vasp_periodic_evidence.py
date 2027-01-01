import pytest
from _mcp_test_helpers import import_vasp_server, write_minimal_vasp_input_set


def check(root, family, **options):
    return import_vasp_server().vasp_task_family_check(
        {"workdir": str(root), "task_family": family, **options}
    )


def test_equation_of_state_and_charged_defect_stdio(tmp_path):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    for v in range(8, 13):
        d = tmp_path / f"vol-{v}"
        write_minimal_vasp_input_set(d)
        (d / "OUTCAR").write_text(
            "Iteration 1( 1)\naborting loop because EDIFF is reached\n"
            f"volume of cell : {v}\nfree energy TOTEN = {-5 + .05 * (v - 10)**2} eV\n"
            "General timing and accounting informations\n"
        )
    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        def fit():
            return call_mcp_tool(process, "vasp_parse_elastic_eos", {"workdir": str(tmp_path), "fit": "p3"})
        result = fit()
        assert result["fit"]["volume_angstrom3"] == pytest.approx(10)
        assert result["fit"]["energy_rmse_ev"] < 1e-9
        assert result["fit"]["bulk_modulus_gpa"] == pytest.approx(160.21766)
        (tmp_path / "vol-9" / "OUTCAR").write_text("incomplete")
        assert fit()["retry_labels"] == ["vol-9"]
        defect = call_mcp_tool(process, "vasp_modeling_defect_formation_energy", dict(
            request_id="test", defect_candidate_ref="vacancy", defect_total_energy_ev=-7,
            pristine_total_energy_ev=-10, atom_count_deltas={"Cu": -1},
            chemical_potentials_ev={"Cu": -2}, chemical_potential_set_ref="bulk",
            reference_state_refs=["Cu"], charge_state=1, fermi_level_ev=.5,
            valence_band_max_ev=.1, correction_terms_ev=[.2], correction_evidence_refs=["fnv:1"],
        ))
        assert defect["formation_energy_ev"] == pytest.approx(1.8)
        assert defect["components_ev"]["charge"] == pytest.approx(.6)
    finally:
        process.kill()
        process.wait()


@pytest.mark.parametrize(("family", "tags"), [
    ("cell_relax", "ISIF=3; IBRION=2; NSW=50"),
    ("dimer", "IBRION=44; NSW=40"),
    ("dft_u", "LDAU=T; LDAUL=2; LDAUU=4; LDAUJ=0"),
    ("hse", "LHFCALC=T; HFSCREEN=0.2"),
    ("implicit_solvent", "LSOL=T"),
    ("constant_potential", "LSOL=T; EFERMI_REF=-4.6"),
    ("electric_field", "IDIPOL=3; EFIELD=-0.1"),
    ("optics", "LOPTICS=T"),
    ("wannier90", "LWANNIER90=T"),
    ("gw", "ALGO=GW0"),
    ("bse", "ALGO=BSE"),
])
def test_method_requires_inputs_and_outputs(tmp_path, family, tags):
    write_minimal_vasp_input_set(tmp_path)
    assert check(tmp_path, family, mode="preflight")["blockers"]
    (tmp_path / "INCAR").write_text("ENCUT=400\nEDIFF=1E-5\n" + tags + "\n")
    assert not check(tmp_path, family, mode="preflight")["blockers"]
    assert "method_outcar_missing" in check(tmp_path, family)["blockers"]


def test_ts_handoff(tmp_path):
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text("ENCUT=400\nEDIFF=1E-5\nIBRION=5\nNSW=1\n")
    (tmp_path / "OUTCAR").write_text(
        "Iteration 1( 1)\naborting loop because EDIFF is reached\n"
        "1 f/i= 2 THz 66.7 cm-1 8.3 meV\n2 f = 3 THz 100 cm-1 12.4 meV\n"
        "General timing and accounting informations for this job:\n"
    )
    options = dict(expected_frequency_modes=2, temperature_k=300)
    result = check(tmp_path, "ts_frequency", **options)
    assert not result["blockers"]
    assert result["details"]["thermochemistry"]["excluded_imaginary_mode_indices"] == [1]
    assert "unexpected_imaginary_mode_count" in check(tmp_path, "frequency", **options)["blockers"]
    assert check(tmp_path, "ts_frequency", expected_frequency_modes=1)["blockers"]
    out = tmp_path / "OUTCAR"
    out.write_text(out.read_text().replace("EDIFF is reached", "unknown reason"))
    assert "electronic_cycles_unverified" in check(tmp_path, "ts_frequency", **options)["blockers"]


@pytest.mark.parametrize("family", ["soc_magnetism", "phonon", "hybrid", "defect", "elastic_eos", "aimd"])
def test_empty_artifacts_do_not_prove_execution(tmp_path, family):
    write_minimal_vasp_input_set(tmp_path)
    for name in ("OUTCAR", "vasprun.xml", "OSZICAR"):
        (tmp_path / name).touch()
    assert "execution_evidence_incomplete" in check(tmp_path, family)["blockers"]


def test_surface_phase_che_stdio(public_vasp_route):
    from _mcp_test_helpers import skill_example

    example = skill_example("chem-vasp-real-compute-runbook", "vasp_task_family_check", case="surface_phase_che")
    spec = example["arguments"]["surface_phase_diagram"]
    clean = spec["phases"][0]
    protonated = dict(clean, id="protonated", source_ref="reviewed:gibbs-H", protons_consumed=1)
    high = dict(protonated, id="higher", source_ref="reviewed:gibbs-high", reference_surface_free_energy_ev=1)
    spec["phases"] += [protonated, high]
    spec["conditions"] += [{"potential_v": 0, "ph": 7}, {"potential_v": -2, "ph": 7}]
    result = public_vasp_route(example)
    assert result["status"] == "review", result
    assert [row.get("lowest_phase_ids") for row in result["conditions"]] == [
        ["reduced"], ["clean", "protonated"], ["clean", "reduced", "protonated"], None,
    ]
    edges = {tuple(row["phases"]): row["endpoints"] for row in result["boundaries"]}
    assert len(edges) == 3
    for endpoints in edges.values():
        assert any(point["potential_v"] == pytest.approx(0) and point["ph"] == pytest.approx(7) for point in endpoints)
    assert sorted(point["ph"] for point in edges["clean", "reduced"]) == pytest.approx([7, 14])
    assert sorted(point["potential_v"] for point in edges["clean", "protonated"]) == pytest.approx([0, 1])
    nernst = 8.617333262145e-5 * 300 * 2.302585092994046
    assert min(point["potential_v"] for point in edges["reduced", "protonated"]) == pytest.approx(-7 * nernst)
    spec["potential_scale"] = "RHE"
    spec["conditions"] = [{"potential_v": 7 * nernst, "ph": 7}]
    assert public_vasp_route(example)["conditions"][0]["lowest_phase_ids"] == ["clean", "reduced", "protonated"]
    protonated["solvent_ref"] = "implicit-water"
    assert public_vasp_route(example)["blockers"] == ["surface_phase_incompatible_reference:protonated"]
    protonated["solvent_ref"] = clean["solvent_ref"]
    protonated["temperature_k"] = 310
    assert public_vasp_route(example)["blockers"] == ["surface_phase_incompatible_reference:protonated"]
    protonated["temperature_k"] = 300
    assert public_vasp_route(example)["status"] == "review"


def test_rhe_paired_proton_electron_surface_phase_and_closed_bounds(public_vasp_route):
    from _mcp_test_helpers import skill_example

    example = skill_example("chem-vasp-real-compute-runbook", "vasp_task_family_check", case="surface_phase_che")
    spec = example["arguments"]["surface_phase_diagram"]
    spec["baseline"]["potential_scale"] = spec["potential_scale"] = "RHE"
    spec["phases"][1]["protons_consumed"] = 1
    spec["tie_tolerance_ev_per_angstrom2"] = 0
    spec["potential_bounds_v"] = [-1, .2]
    spec["conditions"] = [{"potential_v": .2, "ph": 7}, {"potential_v": .20001, "ph": 7}]
    spec["conditions"].extend({"potential_v": 0, "ph": ph} for ph in [0, 7, 14])
    result = public_vasp_route(example)
    assert result["conditions"][0]["lowest_phase_ids"] == ["clean"]
    assert result["conditions"][1]["status"] == "outside_review_bounds"
    for row in result["conditions"][2:]:
        assert row["lowest_phase_ids"] == ["clean", "reduced"]
    spec["baseline"]["potential_scale"] = "SHE"
    spec["phases"][1].update(protons_consumed=-1, electrons_consumed=-1)
    shift = public_vasp_route(example)["conditions"][2]["surface_free_energies_ev_per_angstrom2"]["reduced"]
    assert shift == pytest.approx(8.617333262145e-5 * 300 * 2.302585092994046 * 7 / 10)


def test_explicit_water_candidate(tmp_path):
    write_minimal_vasp_input_set(tmp_path)
    assert "no_water_geometry_candidates" in check(tmp_path, "explicit_water", mode="preflight")["blockers"]
    poscar = tmp_path / "POSCAR"
    poscar.write_text(poscar.read_text().replace("H\n1\n", "O H\n1 2\n") + "\n0.96 0 0\n0 0.96 0\n")
    water = check(tmp_path, "explicit_water", mode="preflight")
    assert water["details"]["water_candidate_oxygen_indices_1based"] == [1]


def test_ci_neb_and_aimd(tmp_path):
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text("IMAGES=2\nIBRION=3\nPOTIM=-1\nNSW=-5\n")
    for name in ("00", "01", "02"):
        write_minimal_vasp_input_set(tmp_path / name)
    blockers = check(tmp_path, "ci_neb")["blockers"]
    assert {"ci_neb_requires_lclimb", "neb_image_count_or_sequence_mismatch",
            "neb_image_incomplete_or_unconverged:01"}.issubset(blockers)
    assert {"aimd_requires_ibrion_zero", "aimd_requires_positive_potim",
            "aimd_requires_positive_nsw"}.issubset(check(tmp_path, "aimd")["blockers"])


def test_barrier_requires_three_complete_frequency_runs(tmp_path):
    from chem_compute_vasp.modeling.electrochemistry import ElectrochemicalCorrection

    server = import_vasp_server()
    settings = {"temperature_k": 300, "expected_mode_count": 2}
    result = {"forward_barrier_ev": 0.7, "reverse_barrier_ev": 0.3,
              "qualification_ceiling": "internal_review_candidate"}
    for state in ("initial", "transition", "final"):
        path = tmp_path / state
        settings[state + "_outcar"] = str(path)
        mode = "f/i" if state == "transition" else "f"
        path.write_text(
            "Iteration 1( 1)\naborting loop because EDIFF is reached\n"
            f"1 {mode} = 2 THz 66.7 cm-1 8.3 meV\n2 f = 3 THz 100 cm-1 12.4 meV\n"
            "General timing and accounting informations\n"
        )
    barriers = server._neb_harmonic_barriers(result, settings)
    assert barriers["forward"]["zero_point_corrected_barrier_ev"] == pytest.approx(0.7 - 0.0083 / 2)
    (tmp_path / "final").write_text(path.read_text().split("General timing")[0])
    blocked = server._neb_harmonic_barriers(result, settings)
    assert blocked["status"] == "unavailable"
    assert blocked["ready_frequency_states"] == ["initial", "transition"]
    assert blocked["retry_frequency_states"]["final"]["reason"] == "frequency_outcar_incomplete_changed_or_unconverged"
    state = barriers["states"]["initial"]
    term = ElectrochemicalCorrection.model_validate(state["correction_term"])
    assert term.energy_ev == state["frequency_correction_ev"]
    assert state["outcar_sha256"] in term.evidence_ref


@pytest.fixture
def route(tmp_path):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    evidence = tmp_path / "mcp-evidence"
    evidence.mkdir()
    process = start_mcp_server("vasp", env_overrides={"CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence)})
    try:
        initialize_mcp(process)
        yield lambda name, root, **kw: call_mcp_tool(process, name, {"workdir": str(root), **kw})
    finally:
        process.kill()
        process.wait()


@pytest.fixture
def public_vasp_route(tmp_path):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    evidence = tmp_path / "public-mcp-evidence"
    evidence.mkdir()
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
        "CHEM_COMPUTE_AUTHORITY_DB": str(evidence / "authority.sqlite3"),
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
    })
    try:
        initialize_mcp(process)
        assert "vasp" in call_mcp_tool(process, "chem_compute_list_servers", {})["servers"]
        schema = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "vasp",
            "tools": ["vasp_task_family_check", "vasp_soc_magnetism_check", "vasp_parse_phonon"],
            "detail": "full",
        })
        assert "saddle_review" in schema["tools"][0]["inputSchema"]["properties"]
        assert "anisotropy_directories" in schema["tools"][1]["inputSchema"]["properties"]
        assert "phono3py" in schema["tools"][2]["inputSchema"]["properties"]

        def call(example, **arguments):
            call = call_mcp_tool(process, "chem_compute_call_tool", {
                **example, "arguments": {**example["arguments"], "workdir": str(tmp_path), **arguments},
            })
            assert call["call_status"] == "ok" and not call["can_promote_to_success"], call
            return call["result"]

        yield call
    finally:
        process.kill()
        process.wait()


def test_frequency_temperature_grid_and_active_subspace(tmp_path, public_vasp_route):
    from _mcp_test_helpers import skill_example
    from scipy.constants import electron_volt

    example = skill_example("chem-vasp-real-compute-runbook", "vasp_task_family_check", case="harmonic_grid")
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text("ENCUT=400\nEDIFF=1E-5\nIBRION=5\nNSW=1\nNFREE=2\nPOTIM=0.01\n")
    poscar = tmp_path / "POSCAR"
    initial = poscar.read_text().replace("Cartesian\n0 0 0", "Selective dynamics\nCartesian\n0 0 0 T F F")
    poscar.write_text(initial)
    outcar = tmp_path / "OUTCAR"
    body = ("Iteration 1( 1)\naborting loop because EDIFF is reached\n"
            "1 f = 3 THz 100 cm-1 12.4 meV\nGeneral timing and accounting informations\n")
    outcar.write_text(body)
    result = public_vasp_route(example)
    assert result["status"] == "ok", result["blockers"]
    terms = result["details"]["thermochemistry"]
    assert terms["pressure_volume_ev"] == pytest.approx(1500e-21 / electron_volt)
    assert [row["temperature_k"] for row in terms["temperature_rows"]] == [200, 300, 400]
    for row in terms["temperature_rows"]:
        t = row["temperature_k"]
        u, s = row["vibrational_internal_energy_ev"], row["vibrational_entropy_ev_per_k"]
        assert row["frequency_correction_ev"] == pytest.approx(u - t*s)
        assert row["vibrational_internal_energy_plus_pv_ev"] == pytest.approx(u + terms["pressure_volume_ev"])
    poscar.write_text(initial.replace("T F F", "T T F"))
    assert "frequency_expected_modes_do_not_match_active_dof" in public_vasp_route(example)["blockers"]
    poscar.write_text(initial)
    outcar.write_text(body.replace("100 cm-1 12.4 meV", "20 cm-1 2.5 meV"))
    assert "soft_frequency_modes_require_review" in public_vasp_route(example)["blockers"]


def test_neb_restart_and_stress_stdio(tmp_path, route):
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text("IMAGES=1\nIBRION=3\n")
    for label in ("00", "01", "02"):
        write_minimal_vasp_input_set(tmp_path / label)
    image = tmp_path / "01" / "OUTCAR"
    (image.parent / "CONTCAR").write_bytes((image.parent / "POSCAR").read_bytes())
    complete = ("Iteration 1( 1)\naborting loop because EDIFF is reached\n"
                "POSITION TOTAL-FORCE (eV/Angst)\n--------\n0 0 0 0 0 0\n--------\n"
                "free energy TOTEN = -5 eV\nreached required accuracy\n"
                "General timing and accounting informations\n")
    image.write_text(complete + "vasp.6.4\nIteration 1( 1)\n")
    def inspect():
        return route("vasp_task_family_check", tmp_path, task_family="neb")
    assert "neb_image_incomplete_or_unconverged:01" in inspect()["blockers"]
    image.write_text(complete)
    assert inspect()["details"]["converged_internal_images"] == ["01"]
    image.write_text(complete.replace("reached required accuracy", "in kB 10 20 30 40 50 60"))
    stress = route("vasp_parse_elastic_eos", tmp_path)["rows"][0]
    assert stress["stress_tensor_gpa_tension_positive"] == [[-1,-4,-6],[-4,-2,-5],[-6,-5,-3]]
    assert stress["stress_review"] == "review"


def test_mesh_thermal_stdio(tmp_path, route):
    path = tmp_path / "mesh.yaml"
    sample = ("mesh: [3,1,1]\nnqpoint: 2\nnatom: 1\nphonon:\n"
              "- q-position: [0,0,0]\n  weight: 1\n  band: [{frequency: 0}, {frequency: 0}, {frequency: 0}]\n"
              "- q-position: [0.33333333,0,0]\n  weight: 2\n  band: [{frequency: 3}, {frequency: 3}, {frequency: 3}]\n")
    def run():
        return route("vasp_parse_phonon", tmp_path, mesh_temperatures_k=[0, 300])["mesh_review"]
    path.write_text(sample)
    data = run()
    zero, hot = data["thermal_rows"]
    assert zero["helmholtz_ev"] == pytest.approx(3 * 0.0041356677, rel=1e-5)
    assert hot["helmholtz_ev"] < zero["helmholtz_ev"]
    assert hot["internal_energy_ev"] == pytest.approx(hot["helmholtz_ev"] + 300 * hot["entropy_ev_k"])
    def pressured():
        return route("vasp_parse_phonon", tmp_path, mesh_temperatures_k=[0, 300],
                     pressure_gpa=2)["mesh_review"]
    assert pressured()["blockers"] == ["pressure_term_requires_mesh_primitive_lattice"]
    path.write_text("lattice: [[4,0,0],[0,4,0],[0,0,4]]\n" + sample)
    pressure = pressured()
    assert pressure["primitive_volume_angstrom3"] == pytest.approx(64)
    assert pressure["pv_ev"] == pytest.approx(128 / 160.2176634)
    assert pressure["thermal_rows"][1]["helmholtz_plus_pv_ev"] == pytest.approx(
        hot["helmholtz_ev"] + pressure["pv_ev"])
    assert pressure["thermal_rows"][1]["vibrational_internal_energy_plus_pv_ev"] == pytest.approx(
        hot["internal_energy_ev"] + pressure["pv_ev"])
    assert pressure["pressure_scope"] == "fixed_volume_no_volume_minimization"
    path.write_text(sample)
    thermal = route("vasp_parse_phonon", tmp_path, mesh_temperatures_k=[0,300],
                    interpolate_k=[150,400])["mesh_review"]
    mid, outside = thermal["interpolation"]
    assert mid["helmholtz_ev"] == pytest.approx((zero["helmholtz_ev"]+hot["helmholtz_ev"])/2)
    assert outside["status"] == "outside_range"
    limited = route("vasp_parse_phonon", tmp_path, mesh_temperatures_k=[0,300,600],
                    interpolate_k=[150,450], phase_boundaries_k=[200], max_interpolation_error_ev=1e-10)
    trapped, inaccurate = limited["mesh_review"]["interpolation"]
    assert trapped["status"] == "crosses_phase_boundary"
    assert "helmholtz_ev" not in trapped
    assert inaccurate["status"] == "interpolation_error_exceeded"
    assert limited["status"] == "partial"
    path.write_text("frequency_unit: meV\n"+sample)
    assert run()["blockers"] == ["mesh_requires_thz"]
    path.write_text(sample.replace("frequency: 3", "frequency: 0.01"))
    soft = route("vasp_parse_phonon", tmp_path, mesh_temperatures_k=[300], soft_mode_threshold_thz=.02)
    assert soft["mesh_review"]["blockers"] == ["soft_modes_require_anharmonic_review"]
    path.write_text(sample.replace("frequency: 3", "frequency: -3"))
    assert run()["blockers"] == ["imaginary_modes_on_mesh"]
    path.write_text(path.read_text().replace("frequency: -3", "frequency: -3, eigenvector: [[[0,1],[0,0],[0,0]]]"))
    assert run()["imaginary_projections"][0]["atom_weights"] == [1.0]
    path.write_text(sample.replace("weight: 2", "weight: 1"))
    assert "thermal_rows" not in run()


def test_configurational_free_energy_stdio(tmp_path):
    import math

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from scipy.constants import Boltzmann, electron_volt

    example = skill_example("chem-vasp-real-compute-runbook", "vasp_parse_phonon", case="configuration_statistics")
    arguments = example["arguments"]
    arguments["workdir"] = str(tmp_path)
    (tmp_path / "mesh.yaml").write_text(
        "mesh: [1,1,1]\nnqpoint: 1\nnatom: 1\nphonon:\n"
        "- q-position: [0,0,0]\n  weight: 1\n  band: [{frequency: 1}, {frequency: 2}, {frequency: 3}]\n"
    )
    process = start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence")})
    try:
        initialize_mcp(process)
        assert "vasp" in call_mcp_tool(process, "chem_compute_list_servers", {})["servers"]
        schema = call_mcp_tool(process, "chem_compute_list_tools", {"server": "vasp", "tool": example["tool"],
                                                                   "detail": "full"})
        assert "configuration_statistics" in schema["tools"][0]["inputSchema"]["properties"]

        def run():
            reply = call_mcp_tool(process, "chem_compute_call_tool", example)
            assert reply["call_status"] == "ok", reply
            return reply["result"]

        first = run()
        assert first["mesh_review"]["status"] == "review"
        statistics = first["configuration_statistics"]
        assert [row["population"] for row in statistics["populations"]] == pytest.approx([.25, .75])
        assert statistics["free_energy_ev_per_cell"] == pytest.approx(-300 * Boltzmann / electron_volt * math.log(4))
        assert statistics["configurational_entropy_ev_per_cell_k"] == pytest.approx(Boltzmann / electron_volt * math.log(4))
        rows = arguments["configuration_statistics"]["states"]
        rows[1]["id"] = rows[0]["id"]
        assert run()["configuration_statistics"]["reason"] == "invalid_configurational_state_or_reference"
        rows[1]["id"] = "b"
        assert run()["configuration_statistics"] == statistics
    finally:
        process.kill()
        process.wait()


def test_phono3py_transport_hdf5_stdio(tmp_path):
    import h5py
    import numpy as np
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    example = skill_example("chem-vasp-real-compute-runbook", "vasp_parse_phonon", case="phono3py_transport")
    path = tmp_path / "kappa-m111.hdf5"
    with h5py.File(path, "w") as handle:
        handle["temperature"] = [300.0, 600.0]
        handle["mesh"] = [11, 11, 11]
        handle["kappa"] = np.asarray([[10, 11, 12, 1, 2, 3], [5, 6, 7, .5, 1, 1.5]])
        handle["gamma"] = np.asarray([.1, .2])
    arguments = {**example["arguments"], "workdir": str(tmp_path)}
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        assert "vasp" in call_mcp_tool(process, "chem_compute_list_servers", {})["servers"]
        schema = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "vasp", "tool": example["tool"], "detail": "full",
        })
        assert "phono3py" in schema["tools"][0]["inputSchema"]["properties"]
        response = call_mcp_tool(process, "chem_compute_call_tool", {
            **example, "arguments": {
                **arguments,
                "phono3py": {
                    "kappa_file": path.name, "thermal_conductivity_unit": "W/m/K",
                    "expected_mesh": [11, 11, 11], "expected_temperature_k": [300, 600],
                },
            },
        })
        assert response["call_status"] == "ok", response
        report = response["result"]["phono3py"]
        assert report["status"] == "review"
        assert report["kappa_tensors_w_m_k"][0] == [[10, 3, 2], [3, 11, 1], [2, 1, 12]]
        assert report["scattering_rate_dataset_present"]
        broken = call_mcp_tool(process, "chem_compute_call_tool", {
            **example, "arguments": {
                **arguments,
                "phono3py": {"kappa_file": path.name, "thermal_conductivity_unit": "eV"},
            },
        })
        assert broken["call_status"] == "error"
        path.write_bytes(path.read_bytes()[:-8])
        corrupted = call_mcp_tool(process, "chem_compute_call_tool", {
            **example, "arguments": {
                **arguments,
                "phono3py": {"kappa_file": path.name, "thermal_conductivity_unit": "W/m/K"},
            },
        })
        assert corrupted["result"]["phono3py"]["status"] == "unavailable"
    finally:
        process.kill()
        process.wait()


def test_phono3py_transport_selection_stdio(tmp_path, monkeypatch, public_vasp_route):
    import hashlib

    import h5py
    import numpy as np
    from _mcp_test_helpers import skill_example

    writer = pytest.importorskip("phono3py.file_IO")
    monkeypatch.chdir(tmp_path)
    writer.write_kappa_to_hdf5(
        [300.0, 600.0], [11, 11, 11], sigma=0.1, sigma_cutoff=3,
        kappa=np.array([[10, 11, 12, 1, 2, 3], [12, 13, 14, 2, 3, 4]]),
        kappa_RTA=np.array([[8, 9, 10, 1, 2, 3], [9, 10, 11, 2, 3, 4]]), verbose=False,
    )
    kappa, = tmp_path.glob("kappa*.hdf5")
    metadata = tmp_path / "phono3py.yaml"
    metadata.write_text("physical_unit: {length: angstrom}\nprimitive_cell:\n  lattice: [[2, 0, 0], [1, 3, 0], [0, 0, 4]]\n")
    example = skill_example("chem-vasp-real-compute-runbook", "vasp_parse_phonon", case="phono3py_selected")
    spec = example["arguments"]["phono3py"]
    spec["kappa_file"] = kappa.name
    spec["primitive_cell"].update(
        kappa_sha256=hashlib.sha256(kappa.read_bytes()).hexdigest(),
        yaml_sha256=hashlib.sha256(metadata.read_bytes()).hexdigest(),
    )
    mesh = tmp_path / "mesh.yaml"
    stable = (
        "lattice: [[2,0,0],[1,3,0],[0,0,4]]\nmesh: [1,1,1]\nnqpoint: 1\nnatom: 2\nphonon:\n"
        "- q-position: [0,0,0]\n  weight: 1\n  band: ["
        "{frequency: 0}, {frequency: 0}, {frequency: 0}, "
        "{frequency: 5}, {frequency: 6}, {frequency: 7}]\n"
    )

    def write_mesh(content):
        mesh.write_text(content)
        spec["harmonic_mesh"]["source_sha256"] = hashlib.sha256(mesh.read_bytes()).hexdigest()

    write_mesh(stable)

    def run():
        return public_vasp_route(example)["phono3py"]

    selected = run()
    assert selected["solver_evidence"] == "lbte_with_rta_companion"
    assert selected["temperature_k"] == [600]
    assert selected["directional_kappa_w_m_k"] == pytest.approx([16.5])
    assert selected["primitive_cell"]["primitive_volume_angstrom3"] == pytest.approx(24)
    assert selected["scientific_qualification_status"] == "not_evaluated"
    assert selected["harmonic_mesh"]["maximum_thz"] == 7
    write_mesh(stable.replace("frequency: 5", "frequency: 0.05"))
    assert run()["harmonic_mesh"]["blockers"] == ["soft_modes_require_anharmonic_review"]
    write_mesh(stable.replace("frequency: 7", "frequency: 21"))
    assert run()["harmonic_mesh"]["blockers"] == ["phonopy_mesh_maximum_frequency_exceeded"]
    write_mesh(stable.replace("[0,0,4]", "[0,0,5]"))
    assert run()["reason"] == "phono3py_harmonic_primitive_lattice_mismatch"
    write_mesh(stable)
    spec["solver"] = "rta"
    assert run()["directional_kappa_w_m_k"] == pytest.approx([13.5])
    spec["select_temperature_k"] = [450]
    assert run()["reason"] == "phono3py_requested_temperature_missing"
    spec["select_temperature_k"] = [600]
    spec["expected_sigma_thz"] = 0.2
    assert run()["reason"] == "phono3py_sigma_mismatch"
    spec["expected_sigma_thz"] = 0.1
    spec["primitive_cell"]["volume_angstrom3"] = 25
    assert run()["reason"] == "phono3py_primitive_volume_mismatch"
    spec["primitive_cell"]["volume_angstrom3"] = 24
    assert run()["solver_evidence"] == "lbte_rta_companion"
    with h5py.File(kappa, "r+") as handle:
        del handle["kappa_RTA"]
    spec["solver"] = "lbte"
    assert run()["reason"] == "phono3py_lbte_companion_dataset_missing"


def test_phono3py_chunk_damage_and_recovery_stdio(tmp_path, public_vasp_route):
    import hashlib

    import h5py
    from _mcp_test_helpers import skill_example

    example = skill_example("chem-vasp-real-compute-runbook", "vasp_parse_phonon", case="phono3py_partial")
    spec = example["arguments"]["phono3py"]
    path = tmp_path / spec["kappa_file"]
    with h5py.File(path, "w") as handle:
        handle["temperature"] = [300, 400, 600]
        conductivity = handle.create_dataset(
            "kappa", data=[[2, 3, 4, 0, 0, 0], [3, 4, 5, 0, 0, 0], [4, 5, 6, 0, 0, 0]],
            chunks=(1, 6), fletcher32=True,
        )
        handle.flush()
        offset = conductivity.id.get_chunk_info_by_coord((1, 0)).byte_offset
    intact = path.read_bytes()
    with path.open("r+b") as stream:
        stream.seek(offset)
        first = stream.read(1)
        stream.seek(offset)
        stream.write(bytes([first[0] ^ 1]))
    partial = public_vasp_route(example)["phono3py"]
    assert partial["status"] == "partial"
    assert partial["temperature_k"] == [600, 300]
    assert partial["retry_temperatures"] == [{
        "temperature_k": 400, "dataset_row": 1, "reason": "phono3py_conductivity_row_unreadable",
    }]
    assert partial["source_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    spec["allow_partial_temperatures"] = False
    assert public_vasp_route(example)["phono3py"]["status"] == "unavailable"
    spec["select_temperature_k"] = [600, 300]
    assert public_vasp_route(example)["phono3py"]["kappa_tensors_w_m_k"] == partial["kappa_tensors_w_m_k"]
    path.write_bytes(intact)
    spec["select_temperature_k"] = [600, 400, 300]
    recovered = public_vasp_route(example)["phono3py"]
    assert recovered["status"] == "review"
    assert recovered["temperature_k"] == spec["select_temperature_k"]
    assert recovered["kappa_tensors_w_m_k"][1][0][0] == 3


def test_phono3py_partial_rejects_malformed_chunked_tensor(tmp_path, public_vasp_route):
    import h5py
    from _mcp_test_helpers import skill_example

    example = skill_example("chem-vasp-real-compute-runbook", "vasp_parse_phonon", case="phono3py_partial")
    spec = example["arguments"]["phono3py"]
    path = tmp_path / spec["kappa_file"]
    with h5py.File(path, "w") as handle:
        handle["temperature"] = [300, 400]
        handle.create_dataset(
            "kappa", data=[[2, 3, 4, 0, 0, 0], [float("nan"), 4, 5, 0, 0, 0]],
            chunks=(1, 6), fletcher32=True,
        )
    spec["select_temperature_k"] = [300, 400]
    result = public_vasp_route(example)["phono3py"]
    assert result["status"] == "partial"
    assert result["temperature_k"] == [300]
    assert result["retry_temperatures"][0]["reason"] == "phono3py_kappa_tensor_invalid"


def test_elastic_tensor_stdio(tmp_path, route):
    out = tmp_path / "OUTCAR"
    axes = ["XX", "YY", "ZZ", "XY", "YZ", "ZX"]
    header = ("Iteration 1( 1)\naborting loop because EDIFF is reached\n"
              " TOTAL ELASTIC MODULI (kBar)\n Direction XX YY ZZ XY YZ ZX\n -------\n")
    rows = "".join(axis + " " + " ".join(str(v if i == j else 0) for j in range(6)) + "\n"
                   for i, (axis, v) in enumerate(zip(axes, [1500,1500,1500,400,500,600], strict=True)))
    end = "General timing and accounting informations\n"
    def run():
        return route("vasp_parse_elastic_eos", tmp_path)["rows"][0]["elastic_tensor"]
    out.write_text(header + rows + end)
    assert run()["stiffness_gpa"][3][3] == 50
    assert run()["bulk_voigt_gpa"] == pytest.approx(50)
    out.write_text(header + rows.replace(" 400", " -400") + end)
    assert run()["blockers"] == ["non_positive_stiffness"]
    out.write_text(header + rows + header + rows[:30] + end)
    assert "stiffness_gpa" not in run()


def test_formation_pair_stdio(tmp_path, route):
    for path, n, energy in [(tmp_path, 2, -7), (tmp_path / "bulk", 3, -10)]:
        write_minimal_vasp_input_set(path)
        (path / "POSCAR").write_text("H\n1\n5 0 0\n0 5 0\n0 0 5\nH\n" + str(n)
                                   + "\nDirect\n" + "".join(f"{i / n} 0 0\n" for i in range(n)))
        (path / "POTCAR").write_text("TITEL = PAW_PBE H 01Jan2000\nVRHFIN =H: s1\nZVAL = 1.0\nEnd of Dataset\n")
        (path / "OUTCAR").write_text(
            f"NELECT = {1 if n == 2 else 3}\nIteration 1( 1)\naborting loop because EDIFF is reached\n"
            f"free energy TOTEN = {energy} eV\nGeneral timing and accounting informations\n")
    (tmp_path / "INCAR").write_text("ENCUT=400;EDIFF=1E-5;NELECT=1")
    (tmp_path / "defect.json").write_text("{}")
    refs = dict(pristine_directory="bulk", chemical_potentials_ev={"H": -2},
                chemical_potential_set_ref="gas", reference_state_refs=["H2"], charge_state=1,
                fermi_level_ev=.5, valence_band_max_ev=.1, correction_terms_ev=[.2],
                correction_evidence_refs=["fnv:1"])
    def run():
        return route("vasp_task_family_check", tmp_path, task_family="defect", formation=refs)
    report = run()
    assert not report["blockers"]
    assert report["details"]["formation"]["formation_energy_ev"] == pytest.approx(1.8)
    evidence = refs.pop("correction_evidence_refs")
    missing_correction = run()
    assert missing_correction["status"] == "needs_attention"
    assert "formation" not in missing_correction["details"]
    assert any("correction evidence" in blocker for blocker in missing_correction["blockers"])
    refs["correction_evidence_refs"] = evidence
    pristine_outcar = path / "OUTCAR"
    original_pristine = pristine_outcar.read_text()
    pristine_outcar.write_text("EFERMI_REF = -4.5\n" + original_pristine)
    assert "defect_formation_requires_fixed_charge_energy" in run()["blockers"]
    (tmp_path / "OUTCAR").write_text("ISPIN = 2\n" + (tmp_path / "OUTCAR").read_text())
    pristine_outcar.write_text("ISPIN = 1\n" + original_pristine)
    assert "defect_reference_executed_settings_mismatch:ISPIN" in run()["blockers"]
    (tmp_path / "OUTCAR").write_text((tmp_path / "OUTCAR").read_text().removeprefix("ISPIN = 2\n"))
    defect_outcar = tmp_path / "OUTCAR"
    original_defect = defect_outcar.read_text()
    defect_outcar.write_text("LDAUU = 4.0000\n" + original_defect)
    pristine_outcar.write_text("LDAUU = 5.0000\n" + original_pristine)
    assert "defect_reference_executed_settings_mismatch:LDAUU" in run()["blockers"]
    defect_outcar.write_text(original_defect)
    pristine_outcar.write_text(original_pristine)
    for state in (tmp_path,path):
        vib = state / "vib"
        vib.mkdir()
        for name in ("POSCAR","POTCAR","KPOINTS"):
            (vib / name).write_bytes((state / name).read_bytes())
        (vib / "INCAR").write_text((state / "INCAR").read_text()+"\nIBRION=5\n")
        (vib / "OUTCAR").write_text("Iteration 1( 1)\naborting loop because EDIFF is reached\n"
            "1 f = 3 THz 100 cm-1 12.4 meV\nGeneral timing and accounting informations\n")
    refs["thermal"] = dict(temperature_k=300, defect_modes=1, pristine_modes=1,
                           reservoir_adjustments_ev={"H": .03}, reference_ref="gas:300")
    assert run()["details"]["formation"]["free_energy_ev"] == pytest.approx(1.83)
    vib_output = path / "vib/OUTCAR"
    complete_vibration = vib_output.read_text()
    vib_output.write_text("vasp.6.4\n" + complete_vibration.replace("1 f = 3 THz 100 cm-1 12.4 meV\n", "")
                          + "vasp.6.4\n" + complete_vibration)
    assert "frequency_outcar_incomplete_changed_or_unconverged" in run()["blockers"]
    vib_output.write_text(complete_vibration)
    refs["thermal"].update(pressure_gpa=2, reservoir_reference_pressure_gpa=1)
    assert "defect_reservoir_reference_pressure_mismatch" in run()["blockers"]
    refs["thermal"]["reservoir_reference_pressure_gpa"] = 2
    assert run()["details"]["formation"]["pressure_terms"]["delta_pv_ev"] == 0
    refs["thermal"]["pristine_modes"] = 2
    assert "frequency_mode_count_mismatch" in run()["blockers"]
    del refs["thermal"]
    refs["charge_state"] = 0
    assert "charge_state_nelect_mismatch" in run()["blockers"]
    refs["charge_state"] = 1
    (path / "KPOINTS").write_text("Gamma\n0\nGamma\n2 2 2\n0 0 0\n")
    assert "defect_reference_settings_mismatch" in run()["blockers"]


def test_defect_substitution_uses_shared_dataset_identity_and_new_species_reference(tmp_path, route):
    bulk = tmp_path / "bulk"
    h = "TITEL = PAW_PBE H\nVRHFIN =H: s1\nZVAL = 1.0\nEnd of Dataset\n"
    he = "TITEL = PAW_PBE He\nVRHFIN =He: s2\nZVAL = 2.0\nEnd of Dataset\n"
    for path, elements, numbers, energy, electrons, potential in (
        (tmp_path, "H He", "1 1", -7, 3, h + he),
        (bulk, "H", "2", -10, 2, h),
    ):
        write_minimal_vasp_input_set(path)
        (path / "POSCAR").write_text(
            f"Cell\n1\n5 0 0\n0 5 0\n0 0 5\n{elements}\n{numbers}\nDirect\n0 0 0\n0.5 0 0\n")
        (path / "POTCAR").write_text(potential)
        (path / "INCAR").write_text("ENCUT=400;EDIFF=1E-5\n")
        (path / "OUTCAR").write_text(
            f"NELECT = {electrons}\nIteration 1( 1)\naborting loop because EDIFF is reached\n"
            f"free energy TOTEN = {energy} eV\nGeneral timing and accounting informations\n")
    (tmp_path / "defect.json").write_text("{}")
    refs = dict(pristine_directory="bulk", chemical_potentials_ev={"H": -2, "He": -0.5},
                chemical_potential_set_ref="gases", reference_state_refs=["H2", "He"], charge_state=0)

    def run():
        return route("vasp_task_family_check", tmp_path, task_family="defect", formation=refs)

    report = run()
    assert not report["blockers"]
    formation = report["details"]["formation"]
    assert formation["formation_energy_ev"] == pytest.approx(1.5)
    assert formation["atom_count_deltas"] == {"H": -1, "He": 1}
    (bulk / "POTCAR").write_text(h.replace("PAW_PBE H", "PAW_PBE H_new"))
    assert "defect_reference_potential_dataset_mismatch" in run()["blockers"]


def test_sampled_aimd_native_temperature_and_handoff(tmp_path, public_vasp_route):
    from _mcp_test_helpers import skill_example

    example = skill_example("chem-vasp-real-compute-runbook", "vasp_parse_aimd", case="sampled_nve")
    write_minimal_vasp_input_set(tmp_path)
    incar = tmp_path / "INCAR"
    incar.write_text("IBRION=0;POTIM=0.25;NSW=6;NBLOCK=2;SMASS=-3")
    header = (tmp_path / "POSCAR").read_text().split("Cartesian")[0]
    frames = [f"Direct configuration= {i}\n0 0 0\n" for i in (2, 4, 6)]
    path = tmp_path / "XDATCAR"
    path.write_text(header + "".join(frames))
    oszicar = tmp_path / "OSZICAR"
    log = "".join(f"{i} T= {t}. E= -6.7\n" for i, t in enumerate([200, 198, 192, 183, 171, 161], 1))
    oszicar.write_text(log)
    (tmp_path / "OUTCAR").write_text("".join(
        f"  kin. lattice  EKIN_LAT=         0.000000  (temperature  {t:.2f} K)\n"
        for t in [200.28, 198.43, 192.12, 182.50, 171.34, 160.70]))
    result = public_vasp_route(example)
    assert result["temperature_crosscheck"]["status"] == "consistent"
    assert result["temperature_crosscheck"]["max_difference_k"] == 0.5
    assert result["trajectory_segment_parameters"] == dict(
        format="vasp_xdatcar", first_native_step=2, expected_last_step=6,
        step_interval=2, xdatcar_step_scale=1, timestep_fs=0.25,
    )
    for invalid in ["200.0", "201."]:
        oszicar.write_text(log.replace("200.", invalid))
        rejected = public_vasp_route(example)
        assert "temperature_source_conflict" in rejected["blockers"]
        assert "trajectory_segment_parameters" not in rejected
    oszicar.write_text(log)
    path.write_text("".join(header + frame for frame in frames))
    assert public_vasp_route(example)["status"] == "ok"
    for bad in ["0.1 0.2 0.3\n", "Direct config", header, header.replace("H\n", "N\n") + frames[1]]:
        path.write_text(header + "".join(frames) + bad)
        assert "incomplete_trajectory" in public_vasp_route(example)["blockers"]
    path.write_text(header + "".join(frames))
    incar.write_text(incar.read_text().replace("IBRION=0", "IBRION=2"))
    bare = {**example, "arguments": {}}
    assert "trajectory_segment_parameters" not in public_vasp_route(bare)


def test_md_segments_stdio(tmp_path, route):
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text("IBRION=0;POTIM=2;NSW=6;TEBEG=300;SMASS=-3")
    header = (tmp_path / "POSCAR").read_text().split("Cartesian")[0]
    (tmp_path / "XDATCAR").write_text(header + "".join(
        f"Direct configuration= {i}\n0 0 0\n" for i in range(1, 7)))
    log = tmp_path / "OSZICAR"
    def trajectory(offset):
        return "".join(f"{i} T= {300+i} E= {offset+.002*i} F= -7 mag= {i}\n" for i in range(1, 4))
    log.write_text(trajectory(0) + trajectory(10))
    def run():
        return route("vasp_parse_aimd", tmp_path, drift_window_steps=3)
    report = run()
    assert report["energy_drift"] is None
    outcar = tmp_path / "OUTCAR"
    outcar.write_text("".join(f"temperature T= {300+i} K\n" for i in [1,2,3,1,2,3]))
    assert run()["temperature_crosscheck"]["max_difference_k"] == 0
    outcar.write_text(outcar.read_text().replace("301","305"))
    assert "temperature_source_conflict" in run()["blockers"]
    for segment in report["segments"]:
        assert segment["sample_span_ps"] == pytest.approx(.004)
        assert segment["magnetization_mean_mu_b"] == pytest.approx(2)
        assert segment["temperature_sample_sd_k"] == pytest.approx(1)
        assert segment["energy_slope_ev_ps"] == pytest.approx(1)
        assert segment["temperature_slope_k_ps"] == pytest.approx(500)
    log.write_text(trajectory(0).replace("E= 0.004", "E= ***"))
    assert all("energy_slope_ev_ps" not in s for s in run()["segments"])


def test_neb_indexed_recovery_and_cache_stdio(tmp_path, route):
    import os

    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text("IMAGES=2\nIBRION=3\nLCLIMB=T\n")
    for label in ("00", "01", "02", "03"):
        directory = tmp_path / label
        write_minimal_vasp_input_set(directory)
        (directory / "CONTCAR").write_bytes((directory / "POSCAR").read_bytes())
        (directory / "OUTCAR").write_text(
            "vasp.6.4\nIteration 1( 1)\naborting loop because EDIFF is reached\n"
            "POSITION TOTAL-FORCE (eV/Angst)\n--------\n0 0 0 0.01 0 0\n--------\n"
            f"free energy TOTEN = {-5 + int(label) * .1} eV\n"
            "reached required accuracy\nGeneral timing and accounting informations\n"
        )

    def details(**options):
        return route("vasp_task_family_check", tmp_path, task_family="ci_neb",
                     reuse_observations=True, workers=2, **options)["details"]

    labels = ("00", "01", "02", "03")
    for label in labels:
        (tmp_path / label).rename(tmp_path / f"{label}-offline")
    missing = details()
    assert missing["missing_image_dirs"] == list(labels)
    assert missing["retry_internal_images"] == ["01", "02"]
    assert sorted(missing["review_artifacts_by_image"]) == ["01", "02"]
    for label in labels:
        (tmp_path / f"{label}-offline").rename(tmp_path / label)

    cold = details()
    assert cold["converged_internal_images"] == ["01", "02"]
    assert not any(row["reused"] for row in cold["image_observations"].values())
    assert all(row["outcar_bytes_read"] > 0 for row in cold["image_observations"].values())
    assert all(row["reused"] and row["outcar_bytes_read"] == 0
               for row in details()["image_observations"].values())
    outcar = tmp_path / "01/OUTCAR"
    good = outcar.read_text()
    before = outcar.stat()
    outcar.write_text(good.replace("TOTEN = -4.9", "TOTEN = -4.7"))
    os.utime(outcar, ns=(before.st_atime_ns, before.st_mtime_ns))
    changed = details()["image_observations"]
    assert changed["01"]["final_toten_ev"] == pytest.approx(-4.7)
    assert changed["01"]["outcar_bytes_read"] == before.st_size
    assert changed["02"]["outcar_bytes_read"] == 0
    caches = sorted((tmp_path / "mcp-evidence" / "vasp-neb-image-observations").glob("*.json"))
    for entry in caches:
        entry.write_text("{")
    assert not any(row["reused"] for row in details()["image_observations"].values())
    outcar.write_text(good + "Iteration 2( 1)\n")
    damaged = details()
    assert damaged["retry_internal_images"] == ["01"]
    assert damaged["image_observations"]["02"]["reused"]
    assert damaged["image_observations"]["01"]["verified_contcar_sha256"] is None
    outcar.write_text(good)
    assert details()["converged_internal_images"] == ["01", "02"]
    outcar.write_text(good.replace("Iteration 1", "LCLIMB = F\nIteration 1"))
    wrong_method = details()
    assert "executed_setting_mismatch:LCLIMB" in wrong_method["image_observations"]["01"]["blockers"]
    assert wrong_method["image_observations"]["02"]["reused"]
    outcar.write_text(good)
    (tmp_path / "02").rename(tmp_path / "02-offline")
    gap = details()
    assert gap["missing_image_dirs"] == ["02"] and gap["retry_internal_images"] == ["02"]
    assert gap["review_artifacts_by_image"]["02"] == ["02/POSCAR", "02/OUTCAR", "02/CONTCAR"]
    assert gap["converged_internal_images"] == ["01"]
    observation = route("vasp_neb_check", tmp_path)
    assert "missing_neb_image:02" in observation["parser_blockers"]
    assert {image["image_id"]: image["role"] for image in observation["images"]} == {
        "00": "initial", "01": "internal", "03": "final",
    }


def test_saddle_path_rejects_same_species_permutation(tmp_path, route):
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text("IMAGES=1\nIBRION=3\nLCLIMB=T\n")
    for name, coords in (("00", [0, 4]), ("01", [0.1, 4.1]), ("02", [0.2, 4.2])):
        image = tmp_path / name
        image.mkdir()
        (image / "POSCAR").write_text(
            "H2\n1\n10 0 0\n0 10 0\n0 0 10\nH\n2\nCartesian\n"
            + "".join(f"{x} 0 0\n" for x in coords)
        )

    def review():
        return route("vasp_task_family_check", tmp_path, task_family="ci_neb", mode="preflight",
                     saddle_review={"min_overlap": .9, "force_limit_ev_ang": .03})["details"]["saddle"]

    assert review()["status"] == "geometry_review"
    middle = tmp_path / "01/POSCAR"
    middle.write_text(middle.read_text().replace("0.1 0 0\n4.1 0 0", "4.1 0 0\n0.1 0 0"))
    assert review()["blockers"] == ["ambiguous_atom_mapping"]


def test_neb_large_path_recovers_only_changed_image(tmp_path, public_vasp_route, record_property):
    from time import perf_counter

    from _mcp_test_helpers import skill_example

    example = skill_example("chem-vasp-real-compute-runbook", "vasp_task_family_check", case="neb_saddle")
    write_minimal_vasp_input_set(tmp_path)
    internal = 30
    (tmp_path / "INCAR").write_text(f"IMAGES={internal}\nIBRION=3\nLCLIMB=T\n")
    for index in range(internal + 2):
        directory = tmp_path / f"{index:02d}"
        write_minimal_vasp_input_set(directory)
        (directory / "CONTCAR").write_bytes((directory / "POSCAR").read_bytes())
        (directory / "OUTCAR").write_text(
            "vasp.6.4\nIteration 1( 1)\nEDIFF is reached\n"
            + (" padding\n" * 300_000 if index in {16, 20} else "")
            + "POSITION TOTAL-FORCE\n-----\n0 0 0 0.01 0 0\n-----\n"
            + f"free energy TOTEN = {-5 + index * .01} eV\n"
            + "reached required accuracy\nGeneral timing and accounting informations\n"
        )

    example["arguments"].pop("saddle_review")

    def run(phase, *, workers=2, reuse=True):
        start = perf_counter()
        details = public_vasp_route(example, workers=workers, reuse_observations=reuse)["details"]
        record_property(phase + "_seconds", perf_counter() - start)
        rows = details["image_observations"]
        record_property(phase + "_outcar_bytes", sum(row.get("outcar_bytes_read", 0) for row in rows.values()))
        return details

    cold = run("neb_cold")
    assert len(cold["converged_internal_images"]) == internal, cold["image_observations"].get("01")
    warm = run("neb_warm")
    assert all(row["outcar_bytes_read"] == 0 for row in warm["image_observations"].values())
    path = tmp_path / "16/OUTCAR"
    source = path.read_text()
    path.write_text(source + "Iteration 2( 1)\n")
    truncated = run("neb_truncated")
    assert truncated["retry_internal_images"] == ["16"]
    assert truncated["image_observations"]["20"]["reused"]
    path.write_text(source)
    restored = run("neb_restored")
    full = run("neb_serial_full", workers=1, reuse=False)
    assert restored["converged_internal_images"] == full["converged_internal_images"]
    assert restored["image_observations"]["20"]["outcar_bytes_read"] == 0
    fields = ("final_toten_ev", "active_max_force_ev_per_ang", "outcar_sha256", "blockers")
    assert [{k: row[k] for k in fields} for row in restored["image_observations"].values()] == [
        {k: row[k] for k in fields} for row in full["image_observations"].values()
    ]


def test_saddle_path_stdio(tmp_path, public_vasp_route):
    from _mcp_test_helpers import skill_example

    example = skill_example("chem-vasp-real-compute-runbook", "vasp_task_family_check", case="neb_saddle")
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text("IMAGES=1\nIBRION=3\nLCLIMB=T\n")
    start = "Iteration 1( 1)\naborting loop because EDIFF is reached\n"
    end = "General timing and accounting informations\n"
    for name, x, e in [("00", 9.8, -5), ("01", 0, -4), ("02", .2, -4.8)]:
        d = tmp_path / name
        write_minimal_vasp_input_set(d)
        pos = (d / "POSCAR").read_text().replace("Cartesian\n0 0 0", f"Cartesian\n{x} 0 0")
        for file in ("POSCAR", "CONTCAR"):
            (d / file).write_text(pos)
        (d / "OUTCAR").write_text(start + "POSITION TOTAL-FORCE (eV/Angst)\n----------\n"
            + f"{x} 0 0 0.01 0 0\n----------\ntotal drift: 0 0 0\nfree energy TOTEN = {e} eV\n"
            + "reached required accuracy\n" + end)
    vib = tmp_path / "01/vib"
    write_minimal_vasp_input_set(vib)
    (vib / "INCAR").write_text("IBRION=5\n")
    mode = start + "1 f/i= 2 THz 66.7 cm-1 8.3 meV\n X Y Z dx dy dz\n0 0 0 -1 0 0\n" + end
    (vib / "OUTCAR").write_text(mode)
    def run():
        details = public_vasp_route(example)["details"]
        return {**details["saddle"], "image_observations": details["image_observations"]}
    result = run()
    assert result["status"] == "review", result["image_observations"]["01"]
    assert result["absolute_overlap"] == pytest.approx(1)
    assert result["reverse_ev"] == pytest.approx(.8)
    final = tmp_path / "02/POSCAR"
    final_output = tmp_path / "02/OUTCAR"
    correct_final = final.read_text()
    correct_final_output = final_output.read_text()
    final.write_text(correct_final.replace("0.2 0 0", "9.9 0 0"))
    final_output.write_text(correct_final_output.replace("0.2 0 0", "9.9 0 0"))
    assert "mode_does_not_connect_neighbors" in run()["blockers"]
    final.write_text(correct_final)
    assert "endpoint_ionic_geometry_mismatch:02" in run()["blockers"]
    final_output.write_text(correct_final_output)
    final.write_text(correct_final.replace("0.2 0 0", "0.2 0.08 0"))
    final_output.write_text(correct_final_output.replace("0.2 0 0", "0.2 0.08 0"))
    curved = run()
    assert curved["status"] == "review"
    assert curved["signed_neighbor_projections"] == pytest.approx([-1, -1 / (1 + .4**2)**.5])
    final.write_text(correct_final)
    final_output.write_text(correct_final_output)
    (vib / "OUTCAR").write_text(mode.replace(end, mode[len(start):-len(end)] + end))
    assert "multiple_imaginary_mode_vectors" in run()["blockers"]
    (vib / "OUTCAR").write_text(mode.replace(end, "2 f/i= 2 THz 66.7 cm-1 8.3 meV\n" + end))
    assert "single_imaginary_and_complete_modes_required" in run()["blockers"]
    (vib / "OUTCAR").write_text(mode)
    final.write_text(correct_final.replace("Cartesian\n0.2 0 0", "Selective dynamics\nCartesian\n0.2 0 0 T F T"))
    assert "path_fixed_dof_mismatch:02" in run()["blockers"]
    final.write_text(correct_final)
    (vib / "POSCAR").write_text((vib / "POSCAR").read_text().replace(
        "Cartesian\n0 0 0", "Selective dynamics\nCartesian\n0 0 0 T F T"))
    assert "saddle_frequency_reference_mismatch" in run()["blockers"]
    (vib / "POSCAR").write_text((tmp_path / "01/CONTCAR").read_text())
    terminal = tmp_path / "01/CONTCAR"
    correct_geometry = terminal.read_text()
    terminal.write_text(correct_geometry.replace("Cartesian\n0 0 0", "Cartesian\n0.01 0 0"))
    assert "relaxation_final_force_geometry_mismatch" in run()["image_observations"]["01"]["blockers"]
    terminal.write_text(correct_geometry)
    (vib / "INCAR").write_text("IBRION=5\nLSOL=T\n")
    assert "saddle_frequency_method_mismatch" in run()["blockers"]
    (vib / "INCAR").write_text("IBRION=5\n")
    (tmp_path / "00").rename(tmp_path / "initial")
    (tmp_path / "02").rename(tmp_path / "final")
    for name in ("CONTCAR", "OUTCAR", "vib"):
        (tmp_path / "01" / name).rename(tmp_path / name)
    (tmp_path / "INCAR").write_text("IBRION=44\nNSW=20\n")
    dimer = public_vasp_route(example, task_family="dimer")
    assert dimer["details"]["saddle"]["absolute_overlap"] == pytest.approx(1)
    for name in ("CONTCAR", "OUTCAR", "vib"):
        (tmp_path / name).rename(tmp_path / "01" / name)
    (tmp_path / "initial").rename(tmp_path / "00")
    (tmp_path / "final").rename(tmp_path / "02")
    (tmp_path / "INCAR").write_text("IMAGES=1\nIBRION=3\nLCLIMB=T\n")
    (vib / "OUTCAR").write_text(mode.replace("-1 0 0", "0 1 0"))
    assert "mode_not_aligned" in run()["blockers"]
    (vib / "OUTCAR").write_text(mode.split(" X Y")[0])
    assert "frequency_output_incomplete" in run()["blockers"]
    (tmp_path / "02/OUTCAR").unlink()
    assert "missing_outcar:02" in run()["blockers"]


def test_saddle_uses_lattice_direction_for_skew_cell(tmp_path, public_vasp_route):
    from _mcp_test_helpers import skill_example

    example = skill_example("chem-vasp-real-compute-runbook", "vasp_task_family_check", case="neb_saddle")
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text("IMAGES=1\nIBRION=3\nLCLIMB=T\n")
    start = "Iteration 1( 1)\naborting loop because EDIFF is reached\n"
    end = "General timing and accounting informations\n"
    title = "H\n1\n10 10 0\n0 10 0\n2 1 10\nH\n1\nSelective dynamics\nDirect\n"
    for name, coordinate, energy in (("00", -.02, -5), ("01", 0, -4), ("02", .02, -4.8)):
        directory = tmp_path / name
        write_minimal_vasp_input_set(directory)
        for file in ("POSCAR", "CONTCAR"):
            (directory / file).write_text(title + f"{coordinate} 0 0 T F F\n")
        position = 10 * coordinate
        (directory / "OUTCAR").write_text(
            start + f"POSITION TOTAL-FORCE (eV/Angst)\n----\n{position} {position} 0 .04 -.02 0\n----\n"
            + f"free energy TOTEN = {energy} eV\nreached required accuracy\n" + end)
    vibration = tmp_path / "01/vib"
    write_minimal_vasp_input_set(vibration)
    (vibration / "POSCAR").write_text(title + "0 0 0 T F F\n")
    (vibration / "INCAR").write_text("IBRION=5\n")
    mode = start + "1 f/i= 2 THz 66.7 cm-1 8.3 meV\n X Y Z dx dy dz\n0 0 0 1 1 0\n" + end
    (vibration / "OUTCAR").write_text(mode)
    details = public_vasp_route(example)["details"]
    # T F F moves along a=(10,10,0) in the path, but along Cartesian x for IBRION=5.
    assert details["saddle"]["blockers"] == ["cartesian_hessian_differs_from_relaxation_subspace"]
    observed = details["image_observations"]["01"]
    assert observed["active_max_force_ev_per_ang"] == pytest.approx(.02 / 2**.5)
    assert observed["max_force_ev_per_ang"] > .03
    endpoint = tmp_path / "02"
    alias = tmp_path / "endpoint-original"
    endpoint.rename(alias)
    endpoint.symlink_to(alias, target_is_directory=True)
    assert public_vasp_route(example)["details"]["saddle"]["blockers"] == ["missing_or_duplicate_image"]
    endpoint.unlink()
    alias.rename(endpoint)
    endpoint_outcar = endpoint / "OUTCAR"
    original = endpoint_outcar.read_text()
    endpoint_outcar.write_text(original.replace(
        "POSITION TOTAL-FORCE",
        "direct lattice vectors     reciprocal lattice vectors\n10 11 0\n0 10 0\n0 0 10\nPOSITION TOTAL-FORCE",
    ))
    assert public_vasp_route(example)["details"]["saddle"]["blockers"] == ["endpoint_ionic_geometry_mismatch:02"]
    endpoint_outcar.write_text(original)
    (vibration / "OUTCAR").write_text(mode.replace("0 0 0 1 1 0", "0 0 0 1 0 0"))
    assert "imaginary_mode_moves_fixed_dof" in public_vasp_route(example)["details"]["saddle"]["blockers"]


def test_charge_envelope_stdio(tmp_path, route, public_vasp_route):
    import hashlib
    import shutil

    from _mcp_test_helpers import skill_example

    seed = tmp_path / "plus"
    test_formation_pair_stdio(seed, route)
    (seed / "bulk/KPOINTS").write_bytes((seed / "KPOINTS").read_bytes())
    zero = tmp_path / "neutral"
    shutil.copytree(seed, zero)
    (zero / "INCAR").write_text("EDIFF=1E-5;ENCUT=400")
    path = zero / "OUTCAR"
    path.write_text(path.read_text().replace("NELECT = 1", "NELECT = 2").replace("-7 eV", "-6 eV"))
    refs = dict(pristine_directory="bulk", chemical_potentials_ev={"H": -2},
                chemical_potential_set_ref="gas", reference_state_refs=["H2"], charge_state=0,
                fermi_level_ev=.5, valence_band_max_ev=.1)
    scan = dict(band_gap_ev=2, band_edge_ref="bulk:vbm", chemical_bounds_ev={"H": [-3,-1]},
                states=dict(plus=dict(charge_state=1, correction_terms_ev=[.2], correction_evidence_refs=["fnv:1"]),
                            neutral=dict(charge_state=0)))
    def run():
        return route("vasp_task_family_check", tmp_path, task_family="defect", formation=refs,
                     charge_scan=scan, series_directories=["plus","neutral"])
    result = run()
    assert result["charge_envelope"]["transitions"][0]["above_vbm_ev"] == pytest.approx(.7)
    assert result["charge_envelope"]["lines"][0]["chemical_range_at_vbm_ev"] == pytest.approx([.3, 2.3])
    parent = zero / "bulk/POSCAR"
    original = parent.read_text()
    parent.write_text(original.replace("0.0 0 0", "0.1 0 0"))
    conflict = run()
    assert conflict["blockers"] == ["different_defect_reference_or_composition"]
    assert "charge_envelope" not in conflict and len(conflict["rows"]) == 2
    parent.write_text(original)
    scan["phase_constraints"] = [dict(coefficients={"H": 2}, upper_ev=-4, reference="H2")]
    bound = run()["charge_envelope"]
    assert bound["lines"][0]["chemical_range_at_vbm_ev"] == pytest.approx([.3,1.3])
    assert bound["stable_intervals"][0]["above_vbm_ev"] == pytest.approx([0,.7])
    example = skill_example("chem-vasp-real-compute-runbook", "vasp_task_family_check", case="defect_band_edges")
    eigenval = "header\n" * 5 + "3 1 2\n\n0 0 0 1\n1 0.1 2\n2 2.1 0\n"
    for directory in (seed, zero):
        (directory / "bulk/EIGENVAL").write_text(eigenval)
    evidence = {
        **example["arguments"]["charge_scan"]["band_edge_evidence"],
        "eigenval_sha256": hashlib.sha256(eigenval.encode()).hexdigest(),
        "pristine_outcar_sha256": hashlib.sha256((seed / "bulk/OUTCAR").read_bytes()).hexdigest(),
    }
    scan["band_edge_evidence"] = evidence

    def verified():
        return public_vasp_route(example, formation=refs, charge_scan=scan, series_directories=["plus", "neutral"])

    checked = verified()
    assert "charge_envelope" in checked, checked
    review = checked["charge_envelope"]
    assert review["band_edge_evidence_status"] == "matched_pristine_eigenval"
    assert not review["correction_verified"]
    (zero / "bulk/EIGENVAL").write_text(eigenval.replace("2.1", "1.9"))
    assert verified()["blockers"] == ["defect_pristine_eigenval_mismatch:neutral"]
    (zero / "bulk/EIGENVAL").write_text(eigenval)
    scan["band_gap_ev"] = 2.1
    assert verified()["blockers"] == ["defect_pristine_band_edges_mismatch:plus"]
    scan["band_gap_ev"] = 2
    assert verified()["charge_envelope"] == review
    xml = ("<modeling><parameters><i name='LEPSILON'>T</i></parameters><calculation>"
           "<varray name='epsilon'><v>4 0 0</v><v>0 5 0</v><v>0 0 6</v></varray>"
           "<varray name='epsilon_ion'><v>1 0 0</v><v>0 2 0</v><v>0 0 3</v></varray>"
           "</calculation></modeling>")
    (tmp_path / "vasprun.xml").write_text(xml)
    dielectric = {
        **example["arguments"]["charge_scan"]["dielectric_reference"],
        "source_sha256": hashlib.sha256(xml.encode()).hexdigest(),
    }
    scan["dielectric_reference"] = dielectric
    response = verified()["charge_envelope"]["dielectric_reference"]
    assert response["status"] == "matches_declared_tensor"
    assert response["tensor"] == [[5, 0, 0], [0, 7, 0], [0, 0, 9]]
    dielectric["response"] = "ion_clamped"
    assert verified()["blockers"] == ["defect_dielectric_tensor_mismatch"]
    dielectric["response"] = "electronic_plus_ionic"
    assert verified()["charge_envelope"]["dielectric_reference"] == response
    finite_size = example["arguments"]["charge_scan"]["finite_size_evidence"]
    scan["finite_size_evidence"] = finite_size
    scan["states"]["neutral"].update(correction_terms_ev=[0], correction_evidence_refs=["fnv:1"])
    scan["states"]["plus"].update(correction_terms_ev=[.1, .1], correction_evidence_refs=["fnv:1", "far-field:plus"])
    checked = verified()
    assert "charge_envelope" in checked, checked
    assert checked["charge_envelope"]["finite_size_evidence"]["status"] == "declared_and_bound"
    aligned = checked["charge_envelope"]["finite_size_evidence"]["potential_alignment"]
    assert aligned["states"]["plus"]["alignment_term_ev"] == pytest.approx(.1)
    assert checked["charge_envelope"]["transitions"][0]["above_vbm_ev"] == pytest.approx(.7)
    alignment = finite_size["potential_alignment"]["states"]["plus"]
    alignment["delta_v_ev"] = -.1
    assert verified()["blockers"] == ["potential_alignment_term_mismatch:plus"]
    alignment["delta_v_ev"] = .1
    finite_size["cell_lengths_angstrom"] = [5, 5, 10]
    assert verified()["blockers"] == ["finite_size_correction_supercell_lengths_mismatch"]
    finite_size["cell_lengths_angstrom"] = [5, 5, 5]
    finite_size["dielectric_tensor"][2][2] = 8
    assert verified()["blockers"] == ["finite_size_correction_dielectric_reference_mismatch"]
    finite_size["dielectric_tensor"][2][2] = 9
    scan["finite_size_evidence"]["source_ref"] = "missing:correction"
    assert verified()["blockers"] == ["finite_size_correction_reference_missing:plus"]
    scan["finite_size_evidence"]["source_ref"] = "fnv:1"
    scan["phase_constraints"][0]["relation"] = "equal"
    assert verified()["charge_envelope"]["lines"][0]["chemical_range_at_vbm_ev"] == pytest.approx([1.3, 1.3])
    for path in (zero / "POSCAR", zero / "bulk/POSCAR"):
        path.write_text(path.read_text().replace("0 0 5", "1 0 5", 1))
    assert verified()["blockers"] == ["charge_state_supercell_mismatch:neutral"]
    for path in (zero / "POSCAR", zero / "bulk/POSCAR"):
        path.write_text(path.read_text().replace("1 0 5", "0 0 5", 1))
    assert "charge_envelope" in verified()
    del scan["dielectric_reference"]
    del scan["band_edge_evidence"]
    del scan["phase_constraints"]
    scan["chemical_bounds_ev"]["H"] = [-1,0]
    assert "chemical_potential_outside_bounds" in run()["blockers"]
    scan["chemical_bounds_ev"]["H"] = [-3,-1]
    shutil.copyfile(seed / "OUTCAR", zero / "OUTCAR")
    scan["states"]["neutral"] = scan["states"]["plus"]
    assert "duplicate_charge_state" in run()["blockers"]


@pytest.mark.parametrize(("family", "tags"), [
    ("dft_u", "LDAU=T\nLDAUL=2\nLDAUU=4\nLDAUJ=0"),
    ("hse", "LHFCALC=T\nHFSCREEN=.2\nAEXX=.25"),
    ("implicit_solvent", "LSOL=T\nEB_K=78.4\nLDIPOL=T\nIDIPOL=3"),
    ("electric_field", "EFIELD=.1\nLDIPOL=T\nIDIPOL=3"),
])
def test_method_compare_stdio(tmp_path, route, family, tags):
    tags = "ENCUT=400\nEDIFF=1E-5\n" + tags
    for i in range(2):
        path = tmp_path / str(i)
        write_minimal_vasp_input_set(path)
        (path / "INCAR").write_text(tags + f"\nISPIN=2\nMAGMOM={1-i*2}\n")
        (path / "OUTCAR").write_text(tags + "\nISPIN=2\nNELECT=1\nIteration 1( 1)\n"
            f"aborting loop because EDIFF is reached\nfree energy TOTEN = {-5 + i*.01} eV\n"
            "General timing and accounting informations\n")
    def run():
        return route("vasp_task_family_check", tmp_path, task_family=family,
                     series_directories=["0","1"], compare_static=True)
    result = run()
    assert "comparison" in result, [r["blockers"] for r in result["rows"]]
    assert result["comparison"]["relative_mev_per_cell"]["1"] == pytest.approx(10)
    out = path / "OUTCAR"
    out.write_text(out.read_text().replace(tags.splitlines()[-1], tags.splitlines()[-1].split("=")[0]+"=9"))
    assert run()["retry"] == ["1"]


def test_planned_method_stdio(tmp_path, public_vasp_route):
    from _mcp_test_helpers import skill_example

    example = skill_example("chem-vasp-real-compute-runbook", "vasp_task_family_check", case="planned_method")
    write_minimal_vasp_input_set(tmp_path)
    incar = tmp_path / "INCAR"
    out = tmp_path / "OUTCAR"
    method = "LHFCALC=T\nHFSCREEN=0.2\nAEXX=0.25\n"
    incar.write_text("ENCUT=400\nEDIFF=1E-5\n" + method)
    assert public_vasp_route(example, mode="preflight")["details"]["method_readback"]["status"] == "planned"
    completion = "Iteration 1( 1)\nEDIFF is reached\nfree energy TOTEN = -1 eV\nGeneral timing and accounting informations\n"
    out.write_text("vasp.6.4\n" + method + completion)
    assert public_vasp_route(example)["details"]["method_readback"]["status"] == "matched"
    out.write_text("vasp.6.4\n" + method.replace("HFSCREEN=0.2\n", "") + completion)
    assert "planned_executed_setting_missing:HFSCREEN" in public_vasp_route(example)["blockers"]
    out.write_text("vasp.6.4\n" + method + completion + "vasp.6.4\n" + method + completion)
    assert "planned_method_output_unbound_or_restarted" in public_vasp_route(example)["blockers"]
    out.write_text("vasp.6.4\n" + method + completion)
    incar.write_text(incar.read_text().replace("0.25", "0.30"))
    assert "planned_incar_setting_mismatch:AEXX" in public_vasp_route(example, mode="preflight")["blockers"]

    incar.write_text("ENCUT=400\nEDIFF=1E-5\nLDAU=T\nLDAUTYPE=2\nLDAUL=2\nLDAUU=1*4\nLDAUJ=0\n")
    echo = "vasp.6.4\nLDAU=.TRUE.\nLDAUTYPE=2\nLDAUL=2\nLDAUU=4.0000\nLDAUJ=0.0\n"
    out.write_text(echo + completion)
    plan = {"LDAU": ".TRUE.", "LDAUTYPE": "2", "LDAUU": "4.0"}
    accepted = public_vasp_route(example, task_family="dft_u", method_readback=plan)
    assert accepted["details"]["method_readback"]["status"] == "matched"
    out.write_text(echo.replace("LDAUU=4.0000", "LDAUU=3.0000") + completion)
    rejected = public_vasp_route(example, task_family="dft_u", method_readback=plan)
    assert "planned_executed_setting_mismatch:LDAUU" in rejected["blockers"]


def test_soc_axis_comparison_requires_final_moment_orientation(tmp_path, public_vasp_route):
    from _mcp_test_helpers import skill_example

    example = skill_example("chem-vasp-real-compute-runbook", "vasp_soc_magnetism_check", case="verified_axes")
    def tables(moments):
        return "\n".join(
            f"magnetization ({axis})\n# of ion s p d tot\n1 0 0 {moment} {moment}\n"
            f"tot 0 0 {moment} {moment}\n"
            for axis, moment in zip("xyz", moments, strict=True)
        )

    def write_axis(path, axis, energy, moments):
        tags = f"ENCUT=400\nEDIFF=1E-5\nLSORBIT=T\nSAXIS={axis}\nMAGMOM=0 0 1\n"
        (path / "INCAR").write_text(tags)
        (path / "OUTCAR").write_text(
            tags + "NIONS = 1\nNELECT = 1\nIteration 1( 1)\naborting loop because EDIFF is reached\n"
            + f"free energy TOTEN = {energy} eV\n" + tables(moments)
            + "General timing and accounting informations\n")

    for label, axis, energy in (("x", "1 0 0", -5), ("z", "0 0 1", -5.01)):
        path = tmp_path / label
        write_minimal_vasp_input_set(path)
        write_axis(path, axis, energy, (0.02, 0.00, 1.0))

    def run():
        return public_vasp_route(example)

    result = run()
    assert result["status"] == "ok", result
    comparison = result["comparison"]
    assert comparison["relative_mev_per_cell"] == pytest.approx({"x": 10, "z": 0})
    assert comparison["magnetic_axis_review"]["x"]["requested_axis_cartesian"] == [1, 0, 0]
    assert comparison["magnetic_axis_review"]["x"]["axis_deviation_deg"] == pytest.approx(1.1457628)
    assert comparison["magnetic_axis_review"]["x"]["cartesian_moment_mu_b"] == pytest.approx([1, 0, -.02])
    family_example = {"server": "vasp", "tool": "vasp_task_family_check", "arguments": {
        "task_family": "soc_magnetism", "series_directories": ["x", "z"],
        "compare_magnetic_axes": example["arguments"]["compare_magnetic_axes"],
    }}
    assert public_vasp_route(family_example)["comparison"] == comparison
    write_axis(path, "0 0 1", -5, (0, 0, -1))
    degenerate = run()["comparison"]
    assert degenerate["magnetic_axis_review"]["z"]["moment_reversed"]
    assert not degenerate["relative_resolution"]["z"]["resolved_above_lowest_printed"]
    write_axis(path, "0 0 1", -5.01, (0.3, 0.00, 1.0))
    assert run()["blockers"] == ["mae_final_moment_off_requested_axis:z"]
    write_axis(path, "0 0 1", -5.01, (0, 0, 1))
    out = path / "OUTCAR"
    original = out.read_text()
    out.write_text("LNONCOLLINEAR = F\n" + original)
    assert run()["blockers"] == ["mae_executed_static_spinor_required:z"]
    out.write_text(original.replace("General timing", "Iteration 1( 2)\nEDIFF is reached\nGeneral timing"))
    assert "complete_final_magnetization_tables_required" in run()["rows"][1]["blockers"]
    out.write_text(original)
    out.write_text(out.read_text().replace("tot 0 0 1 1", "tot 0 0 0 0"))
    result = run()
    assert result["retry"] == ["z"]
    assert "complete_final_magnetization_tables_required" in result["rows"][1]["blockers"]


@pytest.mark.parametrize("family, settings, echoes", [
    ("implicit_solvent", "LSOL=T\nEB_K=78.4\n", "LSOL = T\nEB_K = 78.4\n"),
    ("electric_field", "EFIELD=.1\nLDIPOL=T\nIDIPOL=3\n",
     "EFIELD = .1\nLDIPOL = T\nIDIPOL = 3\n"),
    ("constant_potential", "LSOL=T\nEFERMI_REF=-4.6\n",
     "LSOL = T\nEFERMI_REF = -4.6\nVASPsol++\n"),
])
def test_interface_readback_requires_same_runtime_settings(tmp_path, route, family, settings, echoes):
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text("ENCUT=400\nEDIFF=1E-5\n" + settings)
    prefix = "vasp.6.4\nENCUT=400\n" + echoes
    cycle = "Iteration 1( 1)\naborting loop because EDIFF is reached\n"
    fermi = "E-fermi : -4.59\n"
    end = "free energy TOTEN = -5 eV\nGeneral timing and accounting informations\n"
    out = tmp_path / "OUTCAR"
    out.write_text(prefix + cycle + fermi + end)

    def run():
        return route("vasp_task_family_check", tmp_path, task_family=family,
                     interface_readback={"potential_tolerance_ev": 0.02})

    result = run()
    assert not result["blockers"], result["blockers"]
    evidence = result["details"]["interface_readback"]
    assert evidence["status"] == "observed"
    assert evidence["final_reported_fermi_ev"] == pytest.approx(-4.59)
    assert not evidence["constant_potential_verified"]
    if family == "constant_potential":
        assert evidence["raw_fermi_residual_ev"] == pytest.approx(.01)
        out.write_text(prefix + cycle + fermi.replace("-4.59", "-4.3") + end)
        assert "reported_fermi_outside_reference_tolerance" in run()["blockers"]
        out.write_text(prefix + cycle + end)
        assert "final_cycle_fermi_missing" in run()["blockers"]
    out.write_text("vasp.6.4\n" + cycle + fermi + end)
    assert any(reason.startswith("interface_setting_not_echoed:") for reason in run()["blockers"])
    out.write_text(prefix + cycle + fermi + end + "vasp.6.4\n")
    assert "method_outcar_incomplete_or_failed" in run()["blockers"]


def test_water_final_stdio(tmp_path, route):
    write_minimal_vasp_input_set(tmp_path)
    pot = tmp_path / "POTCAR"
    pot.write_text(pot.read_text().replace(" H ", " O ").replace("=H:", "=O:") + pot.read_text())
    pos = tmp_path / "POSCAR"
    pos.write_text(pos.read_text().replace("H\n1\n", "O H\n1 2\n") + "\n0.96 0 0\n0 0.96 0\n")
    (tmp_path / "INCAR").write_text("IBRION=2\nNSW=10\n")
    (tmp_path / "OUTCAR").write_text("Iteration 1( 1)\naborting loop because EDIFF is reached\n"
        "free energy TOTEN = -5 eV\nreached required accuracy\nGeneral timing and accounting informations\n")
    def run():
        return route("vasp_task_family_check", tmp_path, task_family="explicit_water")
    assert "water_final_geometry_missing" in run()["blockers"]
    (tmp_path / "CONTCAR").write_text(pos.read_text().replace("0.96", "3.0"))
    assert "water_connectivity_changed" in run()["blockers"]
    (tmp_path / "CONTCAR").write_text(pos.read_text())
    result = run()
    assert not result["blockers"]
    assert result["details"]["final_water_oxygen_indices_1based"] == [1]


def test_family_replay(tmp_path):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    test_batch_method_readback_isolates_mismatch(tmp_path)
    def run(**extra):
        p = start_mcp_server("vasp", env_overrides={"CHEM_COMPUTE_EVIDENCE_ROOT":str(tmp_path/"cache")})
        try:
            initialize_mcp(p)
            return call_mcp_tool(p,"vasp_task_family_check", dict(
                workdir=str(tmp_path), task_family="hse", series_directories=["2","1","3"], **extra))
        finally:
            p.kill()
            p.wait()
    baseline = run()
    for hits in ([],["1"]):
        data = run(workers=2, reuse_observations=True)
        assert data.pop("reused_labels") == hits
        assert data == baseline
    path = tmp_path / "1/OUTCAR"
    path.write_text(path.read_text().replace("HFSCREEN = 0.2","HFSCREEN = 0.4"))
    result = run(reuse_observations=True)
    assert not result["reused_labels"]
    assert result["retry"] == ["2","1","3"]


def test_vibration_unit_consistency_stdio(tmp_path, route):
    path = tmp_path / "OUTCAR"
    def check_mode(mev):
        path.write_text("Iteration 1( 1)\naborting loop because EDIFF is reached\n"
                        f"1 f = 3 THz 100 cm-1 {mev} meV\nGeneral timing and accounting informations\n")
        return route("vasp_parse_phonon", tmp_path, temperature_k=300, expected_mode_count=1)["harmonic_thermochemistry"]
    result = check_mode(12.4)
    assert result["zero_point_energy_ev"] == pytest.approx(.0062)
    assert check_mode(.0124)["status"] == "unavailable"
    assert check_mode("1E-12")["status"] == "unavailable"


def test_native_outcar_frequency_summary_stdio(tmp_path, route):
    (tmp_path / "OUTCAR").write_text(
        "Iteration 1( 1)\naborting loop because EDIFF is reached\n"
        "1 f = 3 THz 100 cm-1 12.4 meV\n2 f/i = 1.5 THz 50 cm-1 6.2 meV\n"
        "General timing and accounting informations\n"
    )
    for settings in ({}, {"temperature_k": 298.15, "expected_mode_count": 2}):
        report = route("vasp_parse_phonon", tmp_path, **settings)
        assert report["frequency_count"] == 2
        assert report["frequency_source"] == "OUTCAR"
        assert report["frequency_unit"] == "THz"
        assert report["imaginary_mode_count"] == 1
        assert report["imaginary_modes"] == pytest.approx([-1.49896229])
        assert report["min_frequency"] == pytest.approx(-1.49896229)
        assert report["outcar_frequency_summary"]["imaginary_modes_cm1"] == [-50]
        if settings:
            assert report["harmonic_thermochemistry"]["reason"] == "unexpected_imaginary_mode_count"
    (tmp_path / "band.yaml").write_text("frequency: 5\n")
    report = route("vasp_parse_phonon", tmp_path)
    assert report["frequency_count"] == 1
    assert report["imaginary_mode_count"] == 0
    assert report["frequency_source"] == "band.yaml"
    assert report["outcar_frequency_summary"]["observed_mode_count"] == 2


def test_phonon_displacement_profile_stdio(tmp_path, route):
    def check(tags):
        (tmp_path / "INCAR").write_text(f"ENCUT=450\nEDIFF=1e-8\n{tags}\n")
        return route("vasp_validate_incar_profile", tmp_path, profile="phonon", require_runbook_profile=False)

    assert check("IBRION=8")["status"] == "ok"
    assert check("IBRION=7\nNFREE=0")["status"] == "ok"
    assert check("IBRION=6")["status"] == "ok"
    assert check("IBRION=5\nNFREE=3")["status"] == "invalid"
    assert check("IBRION=5\nNFREE=4")["status"] == "ok"


def test_output_recovery_stdio(tmp_path, route):
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text("NSW=2\nIBRION=0\nPOTIM=1\nTEBEG=300\n")
    header = (tmp_path / "POSCAR").read_text().split("Cartesian")[0]
    frames = header + "Direct configuration= 1\n0 0 0\nDirect configuration= 2\n"
    (tmp_path / "XDATCAR").write_text(frames)
    log = tmp_path / "OSZICAR"
    log.write_text("1 T= 300 E= -5\n1 T= 305 E= -4.9\n")
    result = route("vasp_parse_aimd", tmp_path)
    assert {"md_step_discontinuity", "incomplete_trajectory"} <= set(result["blockers"])
    log.write_text("1 T= 300 E= -5\n2 T= 305 E= -4.9\n")
    (tmp_path / "XDATCAR").write_text(frames + "0 0 0.1\n")
    assert route("vasp_parse_aimd", tmp_path)["blockers"] == []
    (tmp_path / "phonopy.yaml").write_text("natom: 1\n")
    (tmp_path / "band.yaml").write_text("frequency: -0.5\nfrequency: 1\nfrequency: 2\n")
    assert route("vasp_parse_phonon", tmp_path)["imaginary_mode_count"] == 1
    (tmp_path / "OUTCAR").write_text("in kB 10 20 30 40 50 60\nin kB ***\n")
    assert route("vasp_parse_elastic_eos", tmp_path)["rows"][0]["stress_kb"] is None


def test_defect_readback_stdio(tmp_path, route):
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text("NELECT=4\n")
    (tmp_path / "LOCPOT").write_text("alignment")
    path = tmp_path / "OUTCAR"
    data = ("Iteration 1( 1)\naborting loop because EDIFF is reached\n"
            "free energy TOTEN = -5 eV\nGeneral timing and accounting informations\n")
    path.write_text(data)
    def run():
        return route("vasp_task_family_check", tmp_path, task_family="defect")
    assert "defect_nelect_unverified" in run()["blockers"]
    path.write_text("NELECT = 4.0\n" + data)
    assert run()["details"]["defect_total_energy_ev"] == -5


def test_soc_axis_comparison_stdio(tmp_path, public_vasp_route):
    from _mcp_test_helpers import skill_example

    example = skill_example("chem-vasp-real-compute-runbook", "vasp_soc_magnetism_check", case="static_axes")
    for label, axis, energy in (("z", "0 0 1", -10), ("x", "1 0 0", -9.998)):
        path = tmp_path / label
        write_minimal_vasp_input_set(path)
        (path / "INCAR").write_text(f"LSORBIT=T\nSAXIS={axis}\nNSW=0\nMAGMOM=0 0 1\n")
        (path / "OUTCAR").write_text(
            f"LSORBIT = T\nSAXIS = {axis}\nIteration 1( 1)\naborting loop because EDIFF is reached\n"
            f"free energy TOTEN = {energy} eV\nGeneral timing and accounting informations\n"
        )

    def compare():
        return public_vasp_route(example)

    assert compare()["rows"][1]["relative_mev_per_cell"] == pytest.approx(2)
    original = (path / "OUTCAR").read_text()
    (path / "OUTCAR").write_text("NELECT = 2\n" + original)
    assert compare()["retry_labels"] == ["x"]
    (path / "OUTCAR").write_text(original)
    (path / "OUTCAR").write_text((path / "OUTCAR").read_text().replace("1 0 0", "0 0 1"))
    assert compare()["retry_labels"] == ["x"]
    (path / "OUTCAR").write_text("vasp.6.4\n" + original + "vasp.6.4\n" + original)
    assert compare()["rows"][1]["blocker"] == "soc_output_changed_or_restarted"
    (path / "OUTCAR").write_text(original)
    recovered = compare()
    assert recovered["axis_spread_mev_per_cell"] == pytest.approx(2)
    assert recovered["final_moment_direction_verified"] is False


def test_charge_interpolation_requires_completed_bracketing_runs(tmp_path, route):
    def vasp_charge_post_check(args):
        return route("vasp_charge_post_check", tmp_path, fixed_charge_series=args["fixed_charge_series"])

    series = {"vacuum_side": "upper", "reference_energy_ev": 4.5, "target_potential_v": 0.25,
              "points": [{"outcar": str(i), "charge_e": i} for i in (-1, 0, 1)]}
    args = {"workdir": str(tmp_path), "fixed_charge_series": series}
    for i in (-1, 0, 1):
        (tmp_path / str(i)).write_text(
            "Iteration 1( 1)\naborting loop because EDIFF is reached\nE-fermi : 0.0\n"
            f"vacuum level on the upper side and lower side of the slab : {4.5 + i} 4.5\n"
            "General timing and accounting informations\n"
        )
    report = vasp_charge_post_check(args)
    assert report["target"]["estimated_charge_e"] == pytest.approx(0.25)
    assert report["target"]["constant_potential_verified"] is False
    final_point = tmp_path / "1"
    complete_point = final_point.read_text()
    before_footer, footer = complete_point.split("General timing")
    final_point.write_text(before_footer + "Iteration 2( 1)\naborting loop because EDIFF is reached\n"
                           + "General timing" + footer)
    assert vasp_charge_post_check(args)["status"] == "BLOCK"
    final_point.write_text(complete_point.replace("E-fermi : 0.0", "E-fermi : 0.0unknown"))
    assert vasp_charge_post_check(args)["status"] == "BLOCK"
    final_point.write_text(complete_point)
    batch = dict(series, target_potentials_v=[-.25, .5, 1.2, .98, .04, .08], electrode="SHE",
                 reference_ref="test:absolute-SHE", reference_uncertainty_v=.05,
                 energy_convention="vacuum_minus_fermi", target_tolerance_v=.1)
    del batch["target_potential_v"]
    curve = vasp_charge_post_check(dict(args, fixed_charge_series=batch))
    assert curve["targets"][0]["estimated_charge_e"] == pytest.approx(-.25)
    assert curve["targets"][1]["charge_interval_e"] == pytest.approx([.45, .55])
    assert curve["targets"][2]["status"] == "outside_range"
    assert curve["observed_potential_range_v"] == [-1, 1]
    assert curve["targets"][3]["status"] == "uncertainty_outside_range"
    assert curve["targets"][3]["nominal_within_tolerance"]
    assert not curve["targets"][3]["within_tolerance"]
    assert curve["targets"][4]["within_tolerance"]
    assert not curve["targets"][5]["within_tolerance"] and curve["targets"][5]["nominal_within_tolerance"]
    for i in (-1, 0, 1):
        p = tmp_path / str(i)
        p.write_text(f"NELECT = {10-i}\nLDIPOL = T\nIDIPOL = 3\n" + p.read_text())
    assert vasp_charge_post_check(args)["neutral_electron_count"] == 10
    p.write_text(p.read_text().replace("NELECT = 9", "NELECT = 10"))
    assert vasp_charge_post_check(args)["status"] == "BLOCK"
    p.write_text(p.read_text().replace("NELECT = 10", "NELECT = 9"))
    assert curve["constant_potential_verified"] is False
    batch["energy_convention"] = "grand_potential"
    assert vasp_charge_post_check(dict(args, fixed_charge_series=batch))["status"] == "error"
    with (tmp_path / "1").open("a") as handle:
        handle.write(" LSOL = T\n EFIELD = 0.1\n")
    assert vasp_charge_post_check(args)["status"] == "BLOCK"
    path = tmp_path / "1"
    path.write_text(path.read_text().split(" LSOL")[0])
    series["target_potential_v"] = 2
    assert vasp_charge_post_check(args)["status"] == "BLOCK"
    series["target_potential_v"] = 0
    path = tmp_path / "1"
    path.write_text(path.read_text().split("General timing")[0])
    assert vasp_charge_post_check(args)["status"] == "BLOCK"


def test_batch_method_readback_isolates_mismatch(tmp_path):
    for index in (1, 2):
        root = tmp_path / str(index)
        write_minimal_vasp_input_set(root)
        (root / "INCAR").write_text("ENCUT=400\nEDIFF=1E-5\nLHFCALC=T\nHFSCREEN=0.2\n")
        (root / "OUTCAR").write_text(
            f"LHFCALC = T\nHFSCREEN = {index * .2}\nIteration 1( 1)\naborting loop because EDIFF is reached\n"
            "free energy TOTEN = -1 eV\nGeneral timing and accounting informations\n"
        )
    data = check(tmp_path, "hse", series_directories=["1", "2", "3"])
    assert data["ready"] == ["1"]
    assert data["retry"] == ["2", "3"]
    assert "effective_setting_mismatch:HFSCREEN" in data["rows"][1]["blockers"]


def test_dimer_followup_binds_geometry_and_modes(tmp_path, public_vasp_route):
    from _mcp_test_helpers import skill_example

    example = skill_example("chem-vasp-real-compute-runbook", "vasp_task_family_check", case="dimer_frequency")

    def review():
        return public_vasp_route(example)

    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text("ENCUT=400\nEDIFF=1E-5\nIBRION=44\nNSW=20\n")
    pos = (tmp_path / "POSCAR").read_text()
    (tmp_path / "CONTCAR").write_text(pos)
    scf = "Iteration 1( 1)\naborting loop because EDIFF is reached\n"
    end = "General timing and accounting informations\n"
    (tmp_path / "OUTCAR").write_text(scf + "reached required accuracy\n" + end)
    assert "dimer_ts_frequency_missing" in review()["blockers"]
    vib = tmp_path / "vib"
    write_minimal_vasp_input_set(vib)
    (vib / "INCAR").write_text("ENCUT=400\nEDIFF=1E-5\nIBRION=5\nNSW=1\n")
    (vib / "OUTCAR").write_text(scf + "1 f/i= 2 THz 66.7 cm-1 8.3 meV\n2 f = 3 THz 100 cm-1 12.4 meV\n" + end)
    assert review()["status"] == "ok"
    vib_output = (vib / "OUTCAR").read_text()
    (vib / "OUTCAR").write_text(vib_output.replace("2 f =", "2 f/i="))
    assert "unexpected_imaginary_mode_count" in review()["blockers"]
    (vib / "OUTCAR").write_text(vib_output)
    (tmp_path / "INCAR").write_text("ENCUT=400\nEDIFF=1E-5\nIBRION=44\nNSW=20\nLDAU=T\nLDAUL=2\n")
    rejected = review()
    assert "dimer_ts_method_reference_mismatch" in rejected["blockers"]
    assert rejected["details"]["dimer_ts_method_mismatch"] == ["LDAU", "LDAUL"]
    (vib / "INCAR").write_text((vib / "INCAR").read_text() + "LDAU=.TRUE.\nLDAUL=2\n")
    assert review()["status"] == "ok"
    (vib / "POSCAR").write_text(pos.replace("0 0 0", "1 0 0"))
    assert "dimer_ts_geometry_mismatch" in review()["blockers"]


def test_surface_phase_selected_ph_reopens_with_same_scale_basis_and_signed_counts(tmp_path, monkeypatch):
    import csv
    import hashlib
    import io

    from _mcp_router_helpers import load_chem_mcp_server
    from _mcp_test_helpers import skill_example
    from jsonschema import validate

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(project))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    server = load_chem_mcp_server()
    request = skill_example("chem-vasp-real-compute-runbook", "vasp_task_family_check", case="surface_phase_che")
    args = request["arguments"]
    args["workdir"] = str(project)
    spec = args["surface_phase_diagram"]
    spec["baseline"]["potential_v"] = .05
    spec.update(potential_scale="RHE", potential_series_ph=7)
    phase = spec["phases"][1]
    phase.update(reference_surface_free_energy_ev=-.2, electrons_consumed=2, protons_consumed=2,
                 exposed_area_angstrom2=20, source_ref="trial,2H")
    crossing = .05 + .1 + 7 * 8.617333262145e-5 * 300 * 2.302585092994046
    spec["conditions"] = [dict(potential_v=u, ph=ph) for u, ph in (
        (.9, 7), (0, 3), (-.1, 7), (crossing, 7), (.9, 7), (2, 7)
    )]

    def call(tool, **arguments):
        req = dict(tool=tool, server=tool.split("_")[0])
        [schema] = server.chem_compute_list_tools({**req, "detail": "input"})["tools"]
        validate(arguments, schema["inputSchema"])
        reply = server.chem_compute_call_tool({**req, "arguments": arguments, "execution_mode": "assist"})
        assert reply["call_status"] == "ok", reply.get("error")
        return reply["result"]

    report = call(request["tool"], **args)
    assert report["phases"] == spec["phases"] and report["can_promote_to_success"] is False
    assert report["conditions"][-1]["status"] == "outside_review_bounds"
    export = report["potential_series"]
    assert hashlib.sha256(export["csv"].encode()).hexdigest() == export["csv_sha256"]
    table = list(csv.DictReader(io.StringIO(export["csv"])))
    assert len(table) == 6
    assert [row["among_lowest"] for row in table] == ["False", "True", "True", "True", "True", "False"]
    assert [row["condition_1based"] for row in table[3:]] == ["3", "4", "1"]
    for row in table[3:]:
        assert row["source_ref"] == "trial,2H"
        assert row["baseline_potential_scale"] == "SHE" and row["potential_scale"] == "RHE"
        assert row["electrons_consumed"] == "2" and row["exposed_area_angstrom2"] == "20"
        assert float(row["surface_free_energy_ev_per_angstrom2"]) == pytest.approx(
            (float(row["potential_v"]) - crossing) / 10
        )
    dest = dict(project_root=str(project), path="phase.plot.json")
    saved = call("visualization_scientific_plot", operation="save", document=export["document"], **dest)
    assert saved["status"] == "saved", saved
    assert saved["figure_identity"] == export["figure_identity"]
    doc = call("visualization_scientific_plot", operation="load", **dest)["document"]
    assert doc["x_axis"]["unit"] == "V vs RHE"
    assert doc["datasets"][1]["source"]["analysis_input_identity"]["phase"] == phase
    assert [p["y"] for p in doc["datasets"][1]["points"]] == [
        float(row["surface_free_energy_ev_per_angstrom2"]) for row in table[3:]
    ]
    spec["potential_series_ph"] = 3
    missing = call(request["tool"], **args)
    assert missing["conditions"] == report["conditions"]
    assert missing["potential_series"]["status"] == "unavailable"
    spec["phases"][1]["reference_ref"] = "other-standard-state"
    rejected = call(request["tool"], **args)
    assert rejected["status"] == "needs_attention" and "potential_series" not in rejected


def test_neutral_vacancy_site_comparison(tmp_path):
    import json

    from _mcp_test_helpers import skill_example
    from test_modeling_offline_handoffs import _router

    example = skill_example("chem-vasp-real-compute-runbook", "vasp_task_family_check", case="vacancy_sites")
    args = dict(example["arguments"], workdir=str(tmp_path))
    parent = "synthetic\n1\n6 0 0\n0 6 0\n0 0 6\nMg O\n2 2\nCartesian\n0 0 0\n3 3 3\n2 0 0\n3 5 3\n"
    with _router(tmp_path) as run:
        for label, site, energy in (("A", 2, -14.3), ("B", 3, -14.55)):
            root = tmp_path / label
            bulk = root / "bulk"
            for folder, electrons, e in ((root, 10, energy), (bulk, 16, -21)):
                write_minimal_vasp_input_set(folder)
                (folder / "POTCAR").write_text("".join(
                    f"TITEL = PAW_PBE {symbol} 01Jan2000\nVRHFIN ={symbol}: s1\nZVAL = {z}.0\nEnd of Dataset\n"
                    for symbol, z in [("Mg", 2), ("O", 6)]
                ))
                (folder / "OUTCAR").write_text(
                    f"ENCUT = 400\nEDIFF = 1E-5\nNELECT = {electrons}\nIteration 1( 1)\n"
                    f"aborting loop because EDIFF is reached\nfree energy TOTEN = {e} eV\n"
                    "General timing and accounting informations\n"
                )
            (bulk / "POSCAR").write_text(parent)
            built = run("structure_build_defect", dict(
                structure_path=str(bulk / "POSCAR"), output_path=str(root / "vac.vasp"),
                defect_type="vacancy", site_index=site,
            ))
            (root / "POSCAR").write_bytes((root / "vac.vasp").read_bytes())
            (root / "defect.json").write_text(json.dumps(built))
        result = run(example["tool"], args)
        comparison = result["comparison"]
        assert comparison["site_indices_zero_based"] == {"A": 2, "B": 3}
        assert comparison["relative_mev_per_cell"] == {"A": 250, "B": 0}
        assert not comparison["source_run_verified"]
        report = result["rows"][0]["details"]["formation"]
        assert report["formation_energy_ev"] == pytest.approx(1.7)
        assert report["atom_count_deltas"] == {"O": -1}
        assert report["sources"]["defect"]["composition"] == {"Mg": 2, "O": 1}
        args["formation"].update(chemical_potentials_ev={"O": -4}, chemical_potential_set_ref="other",
                                 reference_state_refs=["synthetic:other"])
        changed = run(example["tool"], args)
        assert changed["comparison"] == comparison
        assert changed["rows"][0]["details"]["formation"]["formation_energy_ev"] == pytest.approx(2.7)
        (bulk / "POSCAR").write_text(parent.replace("3 5 3", "4 4 3"))
        mismatch = run(example["tool"], args)
        assert mismatch["blockers"] == ["different_defect_reference_or_composition"]
        assert "comparison" not in mismatch and len(mismatch["rows"]) == 2
        (bulk / "POSCAR").write_text(parent)
        (root / "defect.json").write_bytes((tmp_path / "A/defect.json").read_bytes())
        assert run(example["tool"], args)["blockers"] == ["defect_builder_receipt_mismatch"]
