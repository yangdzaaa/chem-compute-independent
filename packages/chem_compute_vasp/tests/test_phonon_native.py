"""Run native finite-displacement solvers and artifact readback over source MCP."""

import hashlib
import json
import shutil
import subprocess
from io import StringIO
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest
from ase.io.vasp import read_vasp


def test_qha_collects_native_volume_series(tmp_path, monkeypatch, record_property):
    repo = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(repo / "packages/chem_compute_core/tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    evidence = tmp_path / "evidence"
    evidence.mkdir()
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence), "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "", "CHEM_COMPUTE_AUTHORITY_DB": str(evidence / "authority.sqlite3"),
        "OMP_NUM_THREADS": "1",
    })
    try:
        initialize_mcp(process)
        assert "vasp" in call_mcp_tool(process, "chem_compute_list_servers", {})["servers"]
        discovery = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "vasp", "tool": "vasp_parse_phonon", "detail": "full",
        })
        assert "force_series" in discovery["tools"][0]["inputSchema"]["properties"]["qha"]["properties"]
        example = skill_example("chem-vasp-real-compute-runbook", "vasp_parse_phonon", case="phonon_qha_collect")
        example["arguments"]["workdir"] = str(tmp_path)
        spec = example["arguments"]["qha"]
        all_points = []
        for point in spec["volume_points"]:
            directory = tmp_path / point["force_directory"]
            directory.mkdir()
            volume = point["volume_angstrom3"]
            lattice = volume ** (1 / 3)
            poscar = f"QHA fixture\n1\n{lattice} 0 0\n0 {lattice} 0\n0 0 {lattice}\nNa Cl\n1 1\nDirect\n0 0 0\n.5 .5 .5\n"
            (directory / "POSCAR").write_text(poscar)
            envelope = {"server": "vasp", "tool": "vasp_parse_phonon", "arguments": {
                "workdir": str(directory), "native_force_series": {
                    **spec["force_series"], "operation": "plan", "dos_sigma_thz": .2,
                    "temperatures_k": spec["temperatures_k"],
                },
            }}
            plan = call_mcp_tool(process, "chem_compute_call_tool", envelope)["result"]
            assert plan["status"] == "planned", plan
            point["force_plan_sha256"] = plan["plan_sha256"]
            _write_point(directory, {"id": "static", "poscar": poscar})
            xml = directory / "static" / "vasprun.xml"
            energy = -10 + .0005 * (volume - 64) ** 2
            xml.write_text(xml.read_text().replace(">-10<", f">{energy}<"))
            for image in plan["points"]:
                _write_point(directory, image, forces_sign=(64 / volume) ** 2)
            all_points.append((directory, plan["points"]))

        def run():
            response = call_mcp_tool(process, "chem_compute_call_tool", example)
            assert response["call_status"] == "ok", response
            return response["result"]

        start = perf_counter()
        first = run()
        record_property("qha_cold_seconds", perf_counter() - start)
        record_property("qha_cold_reply_bytes", len(json.dumps(first, separators=(",", ":")).encode()))
        assert first["status"] == "review", first
        assert len(first["volume_observations"]) == 6
        assert len(first["eos_sensitivity"]) == 8
        assert all(row["status"] == "review" for row in first["phonon_mesh_comparison"]["rows"])
        scan = first["equilibrium_conditions"]
        assert [row["status"] for row in scan] == [
            "exact_temperature", "interpolated_temperature", "outside_temperature_grid",
        ]
        rows = first["temperature_k"]
        first_interior = rows.index(200)
        volumes = first["equilibrium_volume_angstrom3"]
        alpha = (volumes[first_interior + 1] - volumes[first_interior - 1]) / 400 / volumes[first_interior]
        assert first["thermal_expansion_per_k"][first_interior] == pytest.approx(alpha)
        pressure = first["eos_sensitivity"][1]["rows"]
        assert pressure[1]["equilibrium_volume_angstrom3"] < volumes[1]
        start = perf_counter()
        warm = run()
        record_property("qha_warm_seconds", perf_counter() - start)
        cold_bytes = sum(row["reviewed_artifact_size_bytes"] for row in first["volume_observations"])
        record_property("qha_cold_source_size_bytes", cold_bytes)
        assert cold_bytes > 0
        assert not any(row["reviewed_artifact_size_bytes"] for row in warm["volume_observations"])
        assert warm["source_sha256"] == first["source_sha256"]
        directory, points = all_points[0]
        missing = directory / points[0]["id"] / "vasprun.xml"
        raw = missing.read_bytes()
        missing.unlink()
        incomplete = run()
        assert incomplete["status"] == "incomplete"
        retry, = incomplete["retry_points"]
        assert list(retry["retry_points"]) == [points[0]["id"]]
        missing.write_bytes(raw)
        recovered = run()
        assert recovered["source_sha256"] == first["source_sha256"]
        assert recovered["equilibrium_conditions"] == first["equilibrium_conditions"]
        assert recovered["volume_observations"][0]["reviewed_artifact_size_bytes"] < cold_bytes
        record_property("qha_single_changed_source_size_bytes",
                        recovered["volume_observations"][0]["reviewed_artifact_size_bytes"])
        point = spec["volume_points"][0]
        point["structure_sha256"] = "0" * 64
        assert run()["retry_points"] == [{
            "source_ref": point["source_ref"], "reason": "phonon_qha_unitcell_poscar_digest_mismatch",
        }]
        point.pop("structure_sha256")
        for image in points:
            _write_point(directory, image, forces_sign=-1)
        unstable = run()
        assert unstable["status"] == "blocked"
        assert unstable["retry_points"][0]["reason"] == "blocked_by_imaginary_modes"
        assert unstable["volume_observations"][1]["harmonic"]["thermal_status"] == "review"
    finally:
        process.kill()
        process.wait()


def test_qha_volume_temperature_stdio(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(repo / "packages/chem_compute_core/tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from chem_compute_vasp.modeling.specialized import fit_static_eos

    temperatures = [0, 100, 200, 300, 400, 500, 600]
    volumes = [95, 100, 105, 110, 115]
    points = [
        {
            "source_ref": f"fixture:volume:{volume}",
            "structure_sha256": hashlib.sha256(f"NaCl-{volume}".encode()).hexdigest(),
            "volume_angstrom3": volume,
            "static_energy_ev": -10 + 0.0005 * (volume - 105) ** 2,
            "unit_cell_atoms": 2,
            "free_energy_kj_mol": [-0.001 * value for value in temperatures],
            "entropy_j_mol_k": [0 if value == 0 else 0.01 * value for value in temperatures],
            "heat_capacity_j_mol_k": [0 if value == 0 else 20 for value in temperatures],
        }
        for volume in volumes
    ]
    example = skill_example("chem-vasp-real-compute-runbook", "vasp_parse_phonon", case="phonon_qha")
    example["arguments"]["workdir"] = str(tmp_path)
    example["arguments"]["qha"].update(
        volume_points=points, temperatures_k=temperatures, pressure_gpa=0,
        reference_ref="fixture:NaCl:static-phonon", energy_reference="same_unit_cell_total",
        transport_handoff={
            "volume_source_ref": "fixture:volume:105",
            "volume_angstrom3": 105,
            "temperature_k": [300, 600],
            "comparison_tolerance_w_m_k": 0.1,
            "mesh_results": [
                {
                    "source_ref": "fixture:kappa:222",
                    "mesh": [2, 2, 2],
                    "kappa_tensors_w_m_k": [
                        [[10, 0, 0], [0, 11, 0], [0, 0, 12]],
                        [[8, 0, 0], [0, 9, 0], [0, 0, 10]],
                    ],
                },
                {
                    "source_ref": "fixture:kappa:444",
                    "mesh": [4, 4, 4],
                    "kappa_tensors_w_m_k": [
                        [[10.01, 0, 0], [0, 11.01, 0], [0, 0, 12.01]],
                        [[8.01, 0, 0], [0, 9.01, 0], [0, 0, 10.01]],
                    ],
                },
            ],
        },
    )
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
        "CHEM_COMPUTE_AUTHORITY_DB": str(evidence / "authority.sqlite3"),
    })
    try:
        initialize_mcp(process)
        definition = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "vasp", "tool": "vasp_parse_phonon", "detail": "full",
        })
        assert "qha" in definition["tools"][0]["inputSchema"]["properties"]
        response = call_mcp_tool(process, "chem_compute_call_tool", example)
        result = response["result"]
        assert response["call_status"] == "ok"
        assert result["status"] == "review"
        assert result["temperature_k"] == [float(value) for value in temperatures[:-1]]
        assert result["unit_cell_atoms"] == 2
        assert result["pressure_gpa"] == 0
        assert result["pressure_volume_ev_per_cell"] == pytest.approx([0] * len(volumes))
        assert result["reference_ref"] == "fixture:NaCl:static-phonon"
        assert result["energy_reference"] == "same_unit_cell_total"
        assert result["transport_handoff"]["status"] == "review"
        assert result["transport_handoff"]["reference_mesh"] == [4, 4, 4]
        assert result["equilibrium_volume_angstrom3"][0] == pytest.approx(105, abs=1e-3)
        static = fit_static_eos(volumes, [point["static_energy_ev"] for point in points], "vinet")
        assert static["volume_angstrom3"] == pytest.approx(105, abs=1e-3)
        assert result["equilibrium_volume_angstrom3"][0] == pytest.approx(
            static["volume_angstrom3"], abs=1e-3
        )
        second_difference = (
            points[1]["static_energy_ev"] - 2 * points[2]["static_energy_ev"] + points[3]["static_energy_ev"]
        ) / 25
        finite_difference_bulk_gpa = 105 * second_difference * 160.21766208
        assert result["bulk_modulus_gpa"][0] == pytest.approx(finite_difference_bulk_gpa, rel=2e-3)
        points[-1]["reference_ref"] = "fixture:other-reference"
        reference_mismatch = call_mcp_tool(process, "chem_compute_call_tool", example)["result"]
        assert reference_mismatch["reason"] == "phonon_qha_reference_state_mismatch"
        points[-1].pop("reference_ref")
        example["arguments"]["qha"]["transport_handoff"]["volume_angstrom3"] = 100
        mismatch = call_mcp_tool(process, "chem_compute_call_tool", example)["result"]
        assert mismatch["reason"] == "phonon_qha_transport_volume_source_mismatch"
        example["arguments"]["qha"]["transport_handoff"]["volume_angstrom3"] = 105
        points[-1].pop("entropy_j_mol_k")
        incomplete = call_mcp_tool(process, "chem_compute_call_tool", example)["result"]
        assert incomplete["status"] == "incomplete"
        assert incomplete["retry_points"][0]["source_ref"] == "fixture:volume:115"
        points[-1]["entropy_j_mol_k"] = [0 if value == 0 else 0.01 * value for value in temperatures]
        points[-1]["imaginary_mode_count"] = 1
        blocked = call_mcp_tool(process, "chem_compute_call_tool", example)["result"]
        assert blocked["status"] == "blocked"
        assert blocked["blockers"] == ["imaginary_modes_require_anharmonic_review"]
        assert blocked["retry_points"][0]["recovery"].startswith("recollect_force_set")
    finally:
        process.kill()
        process.wait()


def _xml(atoms, forces):
    def vectors(name, rows):
        return f'<varray name="{name}">' + "".join(
            "<v>" + " ".join(map(str, row)) + "</v>" for row in rows
        ) + "</varray>"

    def structure(name):
        return (f'<structure name="{name}"><crystal>' + vectors("basis", atoms.cell)
                + "</crystal>" + vectors("positions", atoms.get_scaled_positions()) + "</structure>")

    species = atoms.get_chemical_symbols()
    species_types = list(dict.fromkeys(species))
    types = "".join(f"<rc><c>{species.count(s)}</c><c>{s}</c><c>1</c><c>1</c><c>PAW_PBE {s}</c></rc>"
                    for s in species_types)
    symbols = "".join(f"<rc><c>{s}</c><c>{species_types.index(s) + 1}</c></rc>" for s in species)
    energy = "<energy>" + "".join(
        f'<i name="{name}">-10</i>' for name in ("e_0_energy", "e_fr_energy", "e_wo_entrp")
    ) + "</energy>"
    return (
        '<modeling><generator><i name="version" type="string">6.test</i></generator><incar/>'
        '<kpoints><generation param="Gamma"><v name="divisions" type="int">1 1 1</v>'
        '<v name="usershift">0 0 0</v></generation><varray name="kpointlist"><v>0 0 0</v></varray>'
        '<varray name="weights"><v>1</v></varray></kpoints>'
        '<parameters><i name="NSW" type="int">0</i><i name="IBRION" type="int">-1</i>'
        '<i name="ENCUT">400</i><i name="NELM" type="int">60</i></parameters>'
        f'<atominfo><array name="atoms"><set>{symbols}</set></array>'
        f'<array name="atomtypes"><set>{types}</set></array></atominfo>'
        + structure("initialpos") + "<calculation><scstep>" + energy + "</scstep>" + energy
        + structure("") + vectors("forces", forces) + vectors("stress", np.zeros((3, 3)))
        + "</calculation>" + structure("finalpos") + "</modeling>"
    )


def _write_point(root, point, forces_sign=1, *, reference=None):
    directory = root / point["id"]
    directory.mkdir(exist_ok=True)
    for name in ("POSCAR", "CONTCAR"):
        (directory / name).write_text(point["poscar"])
    atoms = read_vasp(StringIO(point["poscar"]))
    coordinates = atoms.get_scaled_positions()
    equilibrium = [[0, 0, 0], [.5, .5, .5]] if reference is None else reference
    delta = coordinates - equilibrium
    displacement = (delta - np.rint(delta)) @ atoms.cell
    na = np.flatnonzero(atoms.numbers == 11)
    cl = np.flatnonzero(atoms.numbers == 17)
    difference = displacement[na] - displacement[cl]
    forces = np.zeros_like(displacement)
    forces[na], forces[cl] = -forces_sign * difference, forces_sign * difference
    if len(atoms) == 4:
        # Spring copies in adjacent cells to give FC2 a dispersive branch.
        for indices in (na, cl):
            first, second = indices
            spring = 0.3 * (displacement[first] - displacement[second])
            forces[first] -= spring
            forces[second] += spring
    if reference is not None:
        forces += [0.001, -0.002, 0.002]
    (directory / "INCAR").write_text("NSW=0;IBRION=-1;ENCUT=400\n")
    (directory / "KPOINTS").write_text("Gamma\n0\nGamma\n1 1 1\n")
    (directory / "POTCAR").write_text("fixture potentials\n")
    (directory / "OUTCAR").write_text("vasp.6.test\nGeneral timing and accounting informations\n")
    (directory / "vasprun.xml").write_text(_xml(atoms, forces))
    return forces


def _direct_lbte(root, spec, harmonic_forces, transport_forces):
    from phono3py import Phono3py
    from phonopy import Phonopy
    from phonopy.interface.vasp import read_vasp as phonopy_read_vasp

    cell = phonopy_read_vasp(root / "POSCAR")
    cell.masses = spec["masses_amu"]
    harmonic = Phonopy(cell, spec["harmonic_supercell_matrix"], primitive_matrix=np.eye(3), calculator="vasp")
    harmonic.generate_displacements(distance=spec["displacement_angstrom"], is_plusminus="auto")
    harmonic.produce_force_constants(harmonic_forces, show_drift=False)
    harmonic.symmetrize_force_constants(show_drift=False)
    engine = Phono3py(cell, spec["supercell_matrix"], primitive_matrix=np.eye(3), calculator="vasp",
                      phonon_supercell_matrix=spec["harmonic_supercell_matrix"],
                      cutoff_frequency=spec["rta"]["cutoff_frequency_thz"])
    engine.generate_displacements(distance=spec["displacement_angstrom"], is_plusminus=True)
    engine.forces = transport_forces
    engine.produce_fc3(symmetrize_fc3r=True)
    engine.fc2 = harmonic.force_constants
    engine.mesh_numbers = spec["mesh"]
    engine.sigmas = [spec["rta"]["sigma_thz"]]
    engine.init_phph_interaction()
    engine.run_thermal_conductivity(is_LBTE=True, temperatures=spec["rta"]["temperatures_k"],
                                    boundary_mfp=spec["rta"]["boundary_mfp_micrometre"])
    return engine.thermal_conductivity.kappa[0]


def _electronic_lattice_projection(process, evidence, lattice_reference, primitive, tensor, skill_example, call_mcp_tool):
    from test_electronic_boltztrap2 import _write_result

    route = call_mcp_tool(process, "chem_compute_list_tools", {
        "server": "electronic-post", "tool": "sumo_band_dos_render", "detail": "full",
    })
    assert route["tool_count"] == 1
    args = skill_example("chem-vasp-real-compute-runbook", "sumo_band_dos_render", case="boltzwann_tables")
    args["workdir"] = str(evidence)
    sample = args["analysis_batch"]["samples"][0]

    def bind(reference, content):
        raw = content.encode()
        (evidence / reference["path"]).write_bytes(raw)
        reference["source_sha256"] = hashlib.sha256(raw).hexdigest()

    bind(sample, """| Relaxation Time (fs) : 10 |
  k-grid used for band interpolation in BoltzWann: 20x30x40
| Minimum Value of Chemical Potential (eV) : 1 |
| Maximum Value of Chemical Potential (eV) : 1 |
| Step size for Chemical Potential (eV) : .2 |
| Minimum Value of Temperature (K) : 300 |
| Maximum Value of Temperature (K) : 300 |
| Step size for Temperature (K) : 50 |
Number of electrons per state: 2
Transport properties calculated.
""")
    for table, columns, values in (
        ("conductivity", "ElCond_xx ElCond_xy ElCond_yy ElCond_xz ElCond_yz ElCond_zz", "2 0 3 0 0 4"),
        ("seebeck", "Seebeck_xx Seebeck_xy Seebeck_xz Seebeck_yx Seebeck_yy Seebeck_yz Seebeck_zx Seebeck_zy Seebeck_zz",
         ".001 0 0 0 .001 0 0 0 .001"),
        ("heat_current_coefficient", "Kappa_xx Kappa_xy Kappa_yy Kappa_xz Kappa_yz Kappa_zz", ".5 0 .6 0 0 .7"),
    ):
        bind(sample["transport_tables"][table], f"# Mu(eV) Temp(K) {columns}\n1 300 {values}\n")
    rotation = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    direction = np.array([2, -1, 1])
    sample["transport_analysis"] = {
        "direction": direction.tolist(),
        "lattice_phono3py": {
            **lattice_reference, "material_id": "model-NaCl",
            "electronic_source_sha256": sample["source_sha256"],
            "phonon_to_electronic_rotation": rotation.tolist(),
        },
    }
    result = call_mcp_tool(process, "chem_compute_call_tool", {
        "server": "electronic-post", "tool": "sumo_band_dos_render", "arguments": args,
    })["result"]
    assert result["status"] == "ok", result
    page = result["records"][0]["transport_analysis"]
    row, = page["rows"]
    expected = direction @ rotation @ tensor @ rotation.T @ direction / (direction @ direction)
    assert row["lattice_thermal_conductivity_w_m_k"] == pytest.approx(expected)
    assert row["total_zt"] is not None
    # Match two electronic readbacks to the same phono3py tensor.
    boltztrap = _write_result(evidence / "model.btj") | {"kind": "boltztrap2", "relaxation_time_fs": 10}
    analysis = boltztrap["transport_analysis"] = {
        "direction": direction.tolist(),
        "lattice_phono3py": {
            **sample["transport_analysis"]["lattice_phono3py"],
            "electronic_source_sha256": boltztrap["source_sha256"], "primitive_cell": primitive,
        },
    }
    args["analysis_batch"]["samples"] = [sample, boltztrap]

    def run():
        return call_mcp_tool(process, "chem_compute_call_tool", {
            "server": "electronic-post", "tool": "sumo_band_dos_render", "arguments": args,
        })["result"]

    comparison = run()
    assert comparison["status"] == "ok", comparison
    wannier, boltztrap_result = comparison["records"]
    assert wannier == result["records"][0]
    page = boltztrap_result["transport_analysis"]
    assert page["lattice_source_evidence"]["volume_pairing"]["source"] == "electronic_output"
    assert page["rows"][0]["lattice_thermal_conductivity_w_m_k"] == pytest.approx(expected)
    assert page["rows"][0]["total_zt"] == pytest.approx(
        300 * 1e-6 * (4 * 2 + 3 + 4) / (6 * expected + 4 * .5 + .6 + .7),
    )
    analysis["lattice_phono3py"].update(electronic_volume_angstrom3=63)
    mismatched = run()
    assert mismatched["status"] == "partial"
    assert mismatched["records"][0] == wannier
    incompatible = mismatched["records"][1]
    assert incompatible["issues"]["lattice_phono3py"] == "lattice_pair_electronic_source_volume_mismatch"
    assert incompatible["transport_analysis"]["rows"][0]["total_zt"] is None
    assert incompatible["transport_analysis"]["rows"][0]["open_circuit_kappa_w_m_k"] is not None


@pytest.mark.parametrize("method", ["harmonic", "rta", "lbte"])
def test_native_force_series_stdio(tmp_path, monkeypatch, method, record_property):
    transport = method != "harmonic"
    if transport:
        pytest.importorskip("phono3py")
    repo = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(repo / "packages/chem_compute_core/tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    case = "phonon_native_separate_cells" if method == "lbte" else "phonon_native_force_series"
    example = skill_example("chem-vasp-real-compute-runbook", "vasp_parse_phonon", case=case)
    example["arguments"]["workdir"] = str(tmp_path)
    spec = example["arguments"]["native_force_series"]
    if not transport:
        spec.pop("rta")
    if method == "lbte":
        spec["mesh"] = [3, 3, 3]
        spec["rta"].update(boundary_mfp_micrometre=.01, comparison_meshes=[[4, 4, 4]])
    spec["masses_amu"] = [20, 40]
    (tmp_path / "POSCAR").write_text("CsCl geometry\n1\n4 0 0\n0 4 0\n0 0 4\nNa Cl\n1 1\nDirect\n0 0 0\n.5 .5 .5\n")
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence), "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "", "CHEM_COMPUTE_AUTHORITY_DB": str(evidence / "authority.sqlite3"),
        "OMP_NUM_THREADS": "1",
    })
    try:
        initialize_mcp(process)
        assert "vasp" in call_mcp_tool(process, "chem_compute_list_servers", {})["servers"]
        definition = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "vasp", "tool": "vasp_parse_phonon", "detail": "full",
        })
        assert "rta" in definition["tools"][0]["inputSchema"]["properties"]["native_force_series"]["properties"]

        def run(arguments=example["arguments"]):
            response = call_mcp_tool(process, "chem_compute_call_tool", {**example, "arguments": arguments})
            assert response["call_status"] == "ok", response
            return response["result"]

        plan = run()
        assert plan["status"] == "planned", plan
        spec.update(operation="solve", plan_sha256=plan["plan_sha256"])
        spec["reuse_observations"] = True
        if method == "lbte":
            def write_series(points):
                ref = read_vasp(StringIO(points[-1]["poscar"])).get_scaled_positions()
                forces = np.array([_write_point(tmp_path, point, reference=ref) for point in points])
                return forces[:-1] - forces[-1]

            harmonic_forces = write_series(plan["harmonic_points"])
            partial = run()
            assert partial["status"] == "incomplete", partial
            assert partial["harmonic"]["thermal_status"] == "review"
            missing = partial["retry_points"][plan["points"][0]["id"]]["input_bundle_arguments"]
            assert missing["poscar_content"] == plan["points"][0]["poscar"]
            assert missing["incar_overrides"] == {"NSW": 0, "IBRION": -1}
            transport_forces = write_series(plan["points"])
            solved = run()
            assert solved["status"] == "review", (solved.get("reason"), solved.get("transport_reason"),
                                                    solved.get("transport_mesh_comparison"))
            assert solved["harmonic_residual_forces"]["max_atom_force_ev_per_angstrom"] == pytest.approx(.003)
            assert solved["residual_forces"]["max_atom_force_ev_per_angstrom"] == pytest.approx(.003)
            assert solved["harmonic_force_replay"]["reviewed_artifact_size_bytes"] == 0
            assert solved["force_replay"]["reviewed_artifact_size_bytes"] > 0
            spacings = solved["electronic_mesh_spacing_inv_angstrom_by_series"]
            assert spacings["fc2"] != spacings["fc3"]
            assert spacings["fc3"] == pytest.approx([np.pi / 2] * 3)
            record_property("lbte_cold_source_size_bytes", solved["force_replay"]["reviewed_artifact_size_bytes"])
            assert solved["harmonic"]["fc2_shape"] == [4, 4, 3, 3]
            assert solved["fc3_shape"] == [2, 2, 2, 3, 3, 3]
            path, = solved["harmonic"]["dispersion"]["segments"]
            assert path["distance_inv_angstrom"] == pytest.approx([0, np.pi/8, np.pi/4])
            assert path["qpoints_reduced"] == [[0, 0, 0], [.25, 0, 0], [.5, 0, 0]]
            lbte = solved["lbte"]
            assert lbte["temperature_k"] == [300, 600]
            comparison = solved["transport_mesh_comparison"]["rows"][0]
            assert solved["transport_mesh_comparison"]["mesh_convergence_status"] == (
                "review" if solved["transport_mesh_comparison"]["all_pairs_within_tolerance"] else "not_converged"
            )
            assert np.isfinite(comparison["max_tensor_spectral_difference_w_m_k"])
            assert comparison["within_tolerance"] == (
                comparison["max_tensor_spectral_difference_w_m_k"] <= spec["rta"]["comparison_tolerance_w_m_k"]
            )
            assert lbte["primitive_cell"]["primitive_volume_angstrom3"] == pytest.approx(64)
            readback = {"workdir": str(evidence), "phono3py": {
                **lbte["readback_arguments"], "select_temperature_k": [600], "cartesian_direction": [0, 0, 1],
            }}
            selected = run(readback)["phono3py"]
            assert selected["temperature_k"] == [600]
            assert selected["primitive_cell"] == lbte["primitive_cell"]
            assert selected["directional_kappa_w_m_k"] == pytest.approx([lbte["kappa_tensors_w_m_k"][1][2][2]])
            readback["phono3py"]["solver"] = "rta"
            assert run(readback)["phono3py"]["kappa_dataset"] == "kappa_RTA"
            readback["phono3py"]["primitive_cell"] = {
                **readback["phono3py"]["primitive_cell"], "volume_angstrom3": 63,
            }
            assert run(readback)["phono3py"]["reason"] == "phono3py_primitive_volume_mismatch"
            binding = readback["phono3py"]["primitive_cell"]
            substitute = (evidence / binding["phono3py_yaml"]).read_bytes().replace(b'"mass": 20.0', b'"mass": 25.0')
            (evidence / "substitute.yaml").write_bytes(substitute)
            binding.update(phono3py_yaml="substitute.yaml", yaml_sha256=hashlib.sha256(substitute).hexdigest(),
                           volume_angstrom3=64)
            assert run(readback)["phono3py"]["reason"] == "phono3py_native_primitive_binding_mismatch"
            tensors = np.asarray(lbte["kappa_tensors_w_m_k"])
            assert np.linalg.norm(tensors) > .01
            direct = _direct_lbte(tmp_path, spec, harmonic_forces, transport_forces)
            voigt = tensors[:, [0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]
            np.testing.assert_allclose(voigt, direct, rtol=1e-8, atol=1e-9)
            qha = skill_example("chem-vasp-real-compute-runbook", "vasp_parse_phonon",
                                case="phonon_qha_equilibrium_transport")["arguments"]
            qha["workdir"] = str(evidence)
            join = qha["qha"]["equilibrium_transport"]
            for condition in join["sources"]:
                condition["phono3py"] = {
                    key: lbte["readback_arguments"][key]
                    for key in ("kappa_file", "thermal_conductivity_unit", "solver", "primitive_cell")
                }
                condition["fixed_volume_angstrom3"] = condition["phono3py"]["primitive_cell"]["volume_angstrom3"]
                condition["fixed_volume_phono3py"] = dict(condition["phono3py"])
            joined = run(qha)
            assert joined["status"] == "review", joined
            paired = joined["equilibrium_transport"]
            assert [row["transport"]["tensor_w_m_k"] for row in paired] == tensors.tolist()
            assert paired[0]["transport"]["fixed_volume_comparison"]["spectral_difference_w_m_k"] == pytest.approx(0)
            lattice = paired[0]["transport"]["lattice_phono3py"]
            assert lattice == lbte["lattice_phono3py"]
            source = join["sources"][0]
            source["fixed_volume_angstrom3"] = 1
            mismatch = run(qha)
            assert mismatch["status"] == "partial"
            preserved = mismatch["equilibrium_transport"][0]["transport"]
            assert preserved["lattice_phono3py"] == lattice
            assert preserved["fixed_volume_comparison"]["reason"] == "transport_fixed_volume_mismatch"
            del source["fixed_volume_angstrom3"]
            source["fixed_volume_phono3py"]["solver"] = "rta"
            changed = run(qha)["equilibrium_transport"][0]["transport"]
            assert changed["fixed_volume_comparison"]["reason"] == "transport_fixed_solver_mismatch"
            source["fixed_volume_phono3py"]["solver"] = "lbte"
            _electronic_lattice_projection(
                process, evidence, lattice, lbte["readback_arguments"]["primitive_cell"], tensors[0],
                skill_example, call_mcp_tool,
            )
            join["sources"][1]["temperature_k"] = 450
            partial_join = run(qha)
            assert partial_join["status"] == "partial"
            assert partial_join["equilibrium_transport"][0] == paired[0]
            assert partial_join["equilibrium_transport"][1]["transport"]["reason"] == "phono3py_requested_temperature_missing"
            join["volume_tolerance_angstrom3"] = 0
            assert run(qha)["equilibrium_transport"][0]["transport"]["reason"] == "transport_equilibrium_volume_mismatch"
            unit = np.asarray([1, 1, 0]) / np.sqrt(2)
            assert lbte["directional_kappa_w_m_k"] == pytest.approx(unit @ tensors @ unit)
            other = run({"workdir": str(evidence), "phono3py": comparison["readback_arguments"]})["phono3py"]
            # The per-temperature matrix 2-norm equals its largest singular value.
            difference = np.asarray(other["kappa_tensors_w_m_k"]) - tensors
            expected = max(np.linalg.norm(matrix, ord=2) for matrix in difference)
            assert comparison["max_tensor_spectral_difference_w_m_k"] == pytest.approx(expected)
            repeat = run()
            assert repeat["force_replay"]["reviewed_artifact_size_bytes"] == 0
            assert repeat["lbte"]["source_sha256"] == lbte["source_sha256"]
            spec["rta"]["comparison_meshes"] = [[3, 2, 2]]
            failed_comparison = run()
            assert failed_comparison["status"] == "partial"
            assert "Grid symmetry is broken" in failed_comparison["transport_mesh_comparison"]["rows"][0]["reason"]
            assert failed_comparison["lbte"]["source_sha256"] == lbte["source_sha256"]
            assert failed_comparison["harmonic"] == solved["harmonic"]
            changed_dir = tmp_path / plan["points"][-1]["id"]
            incar, xml = changed_dir / "INCAR", changed_dir / "vasprun.xml"
            original_incar, original_xml = incar.read_text(), xml.read_text()
            incar.write_text(original_incar.replace("ENCUT=400", "ENCUT=500"))
            xml.write_text(original_xml.replace('name="ENCUT">400', 'name="ENCUT">500'))
            mismatched = run()
            assert mismatched["status"] == "blocked"
            assert mismatched["reason"] == "phonon_displacement_effective_method_mismatch"
            assert mismatched["harmonic"] == solved["harmonic"]
            assert mismatched["force_replay"]["reused_points"] == [point["id"] for point in plan["points"][:-1]]
            incar.write_text(original_incar)
            xml.write_text(original_xml)
            spec["rta"]["comparison_meshes"] = [[4, 4, 4]]
            recovered = run()
            assert recovered["lbte"]["source_sha256"] == lbte["source_sha256"]
            assert recovered["force_replay"]["reviewed_artifact_size_bytes"] < solved["force_replay"]["reviewed_artifact_size_bytes"]
            return
        for point in plan["points"]:
            _write_point(tmp_path, point)
        last = tmp_path / plan["points"][-1]["id"] / "vasprun.xml"
        raw_last = last.read_bytes()
        last.unlink()
        assert list(run()["retry_points"]) == [last.parent.name]
        first = tmp_path / plan["points"][0]["id"] / "vasprun.xml"
        original_first = first.read_bytes()
        last.write_bytes(original_first)
        assert run()["retry_points"][last.parent.name]["reason"] == "specialized_output_prescribed_geometry_mismatch"
        last.write_bytes(raw_last)
        solved = run()
        assert solved["status"] == "review", solved
        repeated = run()
        assert repeated["force_replay"]["cache_enabled"]
        assert repeated["force_replay"]["reused_points"] == [point["id"] for point in plan["points"]]
        process.kill()
        process.wait()
        process = start_mcp_server("compute", env_overrides={
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence), "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
            "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "", "CHEM_COMPUTE_AUTHORITY_DB": str(evidence / "authority.sqlite3"),
            "OMP_NUM_THREADS": "1",
        })
        initialize_mcp(process)
        restarted = run()
        assert restarted["force_replay"]["reused_points"] == [point["id"] for point in plan["points"]]
        harmonic = solved["harmonic"]
        assert harmonic["gamma_three_lowest_abs_thz"] == pytest.approx([0, 0, 0], abs=1e-6)
        assert harmonic["fc2_max_acoustic_sum_residual_ev_per_angstrom2"] < 1e-10
        optical = 15.633302 * np.sqrt(1 / 20 + 1 / 40)
        assert harmonic["frequencies_thz"][0][-3:] == pytest.approx([optical] * 3, rel=1e-5)
        dos = harmonic["dos"]
        assert np.trapezoid(dos["states_per_thz_per_primitive_cell"], dos["frequency_thz"]) == pytest.approx(6)
        assert harmonic["heat_capacity_j_mol_k"][0] == 0
        assert harmonic["heat_capacity_j_mol_k"][1] > 0
        if not transport:
            cli = tmp_path / "cli"
            cli.mkdir()
            shutil.copy(tmp_path / "POSCAR", cli / "POSCAR")
            subprocess.run(
                ["/Users/yangz/Python/environments/main-py312/bin/phonopy", "-d",
                 "--dim", "1", "1", "1", "--amplitude", "0.01"],
                cwd=cli, check=True, capture_output=True, text=True,
            )
            cli_poscars = sorted(cli.glob("POSCAR-*"))
            # The CLI confirms the same symmetry-reduced displacement geometry.
            assert cli_poscars
            import yaml

            cli_receipt = yaml.safe_load((cli / "phonopy_disp.yaml").read_text())
            assert cli_receipt["supercell_matrix"] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
            assert cli_receipt["phonopy"]["configuration"]["displacement_distance"] == "0.01"
            assert solved["harmonic"]["fc2_shape"] == [2, 2, 3, 3]
        if transport:
            rta = solved["rta"]
            assert solved["fc3_shape"] == [2, 2, 2, 3, 3, 3]
            assert rta["native_solver"] == "phono3py_rta"
            assert rta["temperature_k"] == [300, 600]
            readback = run({"workdir": str(evidence), "phono3py": rta["readback_arguments"]})["phono3py"]
            assert readback["directional_kappa_w_m_k"] == rta["directional_kappa_w_m_k"]
            assert run()["rta"]["source_sha256"] == rta["source_sha256"]
        born = tmp_path / "BORN"
        born.write_text("default\n2 0 0 0 2 0 0 0 2\n1 0 0 0 1 0 0 0 1\n-1 0 0 0 -1 0 0 0 -1\n")
        spec["born_file"] = "BORN"
        assert run()["reason"] == "phonon_born_requires_file_and_digest"
        spec["born_sha256"] = "0" * 64
        assert run()["reason"] == "phonon_born_source_digest_mismatch"
        spec["born_sha256"] = hashlib.sha256(born.read_bytes()).hexdigest()
        if not transport:
            spec["q_path"] = [{"start": [0, 0, 0], "end": end, "points": 3}
                              for end in ([.5, 0, 0], [0, .5, 0])]
            nac = run()
            assert nac["nac"]["status"] == "applied"
            x, y = nac["harmonic"]["dispersion"]["segments"]
            from phonopy.physical_units import get_calculator_physical_units

            factor = get_calculator_physical_units("vasp").nac_factor
            lo = optical * np.sqrt(1 + 4 * np.pi * factor / (2 * 64))
            assert x["frequencies_thz"][0][-3:] == pytest.approx([optical, optical, lo], rel=1e-5)
            assert y["frequencies_thz"][0] == pytest.approx(x["frequencies_thz"][0], abs=1e-7)
            born.write_text("default\n")
            spec["born_sha256"] = hashlib.sha256(born.read_bytes()).hexdigest()
            assert run()["reason"] == "phonon_born_file_invalid"
            spec.pop("born_file")
            spec.pop("born_sha256")
            for point in plan["points"]:
                _write_point(tmp_path, point, forces_sign=-1)
            unstable = run()
            assert unstable["status"] == "blocked"
            assert unstable["harmonic"]["imaginary_sampled_modes"] > 0
            assert "heat_capacity_j_mol_k" not in unstable["harmonic"]
    finally:
        process.kill()
        process.wait()
