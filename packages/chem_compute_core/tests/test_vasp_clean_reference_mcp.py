"""Run clean-reference closure checks through the worktree's stdio server."""

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
from chem_compute_vasp.modeling import LocalStructureSnapshot


def snapshot(species, positions, fixed=(), length=5):
    return LocalStructureSnapshot.from_payload(
        structure_id="test", species=species, fractional_coordinates=positions,
        lattice_angstrom=[[length, 0, 0], [1, 4, 0], [0, 0, 15]], constraints=fixed,
    ).model_dump(mode="json")


def write_point(directory, point, energy, encut=None):
    from pymatgen.io.vasp.inputs import Poscar

    directory.mkdir()
    encut = encut or point["value"]
    poscar = point["input_bundle_arguments"]["poscar_content"]
    structure = Poscar.from_str(poscar).structure
    for filename in ("POSCAR", "CONTCAR"):
        (directory / filename).write_text(poscar)
    (directory / "INCAR").write_text(f"ENCUT={encut}\nNSW=0\nIBRION=-1\n")
    (directory / "KPOINTS").write_text("Gamma\n0\nGamma\n1 1 1\n0 0 0\n")
    (directory / "OUTCAR").write_text("vasp.6.test\nGeneral timing and accounting informations\n")
    atoms = "".join(f"<rc><c>{s}</c><c>1</c></rc>" for s in structure.species)
    def vectors(array):
        return "".join("<v>" + " ".join(map(str, row)) + "</v>" for row in array)
    geom = (f'<crystal><varray name="basis">{vectors(structure.lattice.matrix)}</varray></crystal>'
            f'<varray name="positions">{vectors(structure.frac_coords)}</varray></structure>')
    energies = "<energy>" + "".join(f'<i name="{k}">{energy}</i>' for k in
                                    ("e_0_energy", "e_fr_energy", "e_wo_entrp")) + "</energy>"
    (directory / "vasprun.xml").write_text(
        '<modeling><generator><i name="version" type="string">6.test</i></generator>'
        '<incar/><kpoints><generation param="Gamma"><v name="divisions" type="int">1 1 1</v>'
        '<v name="usershift">0 0 0</v></generation><varray name="kpointlist"><v>0 0 0</v></varray>'
        '<varray name="weights"><v>1</v></varray></kpoints>'
        '<parameters><i name="NSW" type="int">0</i><i name="IBRION" type="int">-1</i>'
        f'<i name="NELM" type="int">60</i><i name="ENCUT">{encut}</i></parameters>'
        f'<atominfo><array name="atoms"><set>{atoms}</set></array></atominfo>'
        f'<structure name="initialpos">{geom}<calculation><scstep>{energies}</scstep>{energies}'
        f'<structure>{geom}<varray name="forces">' + "<v>0 0 0</v>" * len(structure)
        + '</varray><varray name="stress">' + "<v>0 0 0</v>" * 3
        + f'</varray></calculation><structure name="finalpos">{geom}</modeling>'
    )


def test_excess_surface(tmp_path):
    source = snapshot(["Cu","O","O"], [[0,0,0],[.5,.5,.1],[.25,.25,.2]])
    bulk = snapshot(["Cu","O"], [[0,0,0],[.5,.5,.1]])
    params = dict(policy="static-specialized-series.v1", reference_kpoints=[1,1,1],
                  reference_structure=bulk, observable="surface_energy",
                  surface_faces="asymmetric_average", tolerance_ev_per_angstrom2=.001,
                  reservoirs=dict(anchor="Cu", reference_ref="O2", chemical_potentials_ev={"O":-2},
                                  bounds_ev={"O":[-3,-1]}, in_plane_matrix=[[1,0],[0,1]]))
    args = dict(workdir=str(tmp_path), task_family="convergence", analysis_parameters=params,
                modeling_request=dict(axis="encut", values=[400,500,600], source_structure=source))
    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        def call(mode):
            return call_mcp_tool(process, "vasp_task_family_check", dict(args, mode=mode))
        plan = call("preflight")
        assert plan["status"] == "ok", plan
        for point in plan["points"]:
            write_point(tmp_path / point["key"], point, -7 if point["role"] == "scan" else -6)
        row = call("acceptance")["details"]["components"][0]
        assert row["frozen_value"] == pytest.approx(.025)
        assert row["reservoir_range"] == pytest.approx([0,.05])
        params["reservoirs"]["in_plane_matrix"][0][0] = 2
        assert "surface_reference_strain_mismatch" in call("preflight")["blockers"]
    finally:
        process.kill()
        process.wait()


def test_cached_replay(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    cache = tmp_path / "evidence"
    cache.mkdir()
    args = dict(workdir=str(tmp_path), task_family="convergence",
                analysis_parameters=dict(policy="static-specialized-series.v1", tolerance_ev_per_atom=.1),
                modeling_request=dict(axis="encut", values=[400,500,600],
                                      source_structure=snapshot(["Cu"], [[0,0,0]])))
    def once(**options):
        process = start_mcp_server("vasp", env_overrides={"CHEM_COMPUTE_EVIDENCE_ROOT":str(cache)})
        try:
            initialize_mcp(process)
            return call_mcp_tool(process, "vasp_task_family_check", dict(args, **options))
        finally:
            process.kill()
            process.wait()
    for point in once(mode="preflight")["points"]:
        write_point(tmp_path / point["key"], point, -1)
    baseline = once()
    assert baseline["status"] == "ok"
    for hits in (0,3):
        result = once(reuse_observations=True, workers=2)
        assert result.pop("replay")["hits"] == hits
        assert result == baseline
    next(cache.rglob("*.json")).write_text("broken")
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(once, reuse_observations=True, workers=2) for _ in range(2)]
        for future in futures:
            result = future.result()
            assert result.pop("replay")["hits"] in {2, 3}
            assert result == baseline
    next((cache / "vasp-convergence-v1").glob("*.json")).unlink()
    recovered = once(reuse_observations=True, workers=2)
    assert recovered.pop("replay")["hits"] == 2
    assert recovered == baseline
    assert once(reuse_observations=True)["replay"]["hits"] == 3
    args["analysis_parameters"]["tolerance_ev_per_atom"] = .01
    tightened = once(reuse_observations=True)
    assert tightened["replay"]["hits"] == 3
    assert tightened["details"]["tolerance_ev_per_atom"] == .01
    args["analysis_parameters"]["tolerance_ev_per_atom"] = .1
    path = tmp_path / "point-001/vasprun.xml"
    path.write_text(path.read_text().replace("-1.0", "-2.0") + "\n")
    assert once(reuse_observations=True)["replay"]["hits"] == 2
    path.unlink()
    failed = once(reuse_observations=True)
    assert failed["status"] == "needs_attention"
    assert failed["replay"]["hits"] == 2


@pytest.mark.parametrize("count", [0, 1, 2])
def test_clean_reference_closure(tmp_path, count):
    base = [[0, 0, 0], [.5, .5, .2]]
    source = snapshot(["Cu", "Cu"] + ["H"] * count, base + [[.1, .1, .3], [.4, .4, -.1]][:count], [[0]])
    relaxed = snapshot(["Cu", "Cu"], [[.5, .5, .19], base[0]], [[1]])
    clean = dict(structure=relaxed, indices_in_clean_order_1based=[2, 1], relaxation_ref="fixture:clean")
    params = dict(policy="static-specialized-series.v1", reference_kpoints=[1, 1, 1],
                  relaxed_clean_references=[clean] * 3, clean_reference="relaxed",
                  relaxed_force_threshold_ev_per_ang=0.03,
                  reference_structure=snapshot(["H" if count else "Cu"], [[0, 0, 0]]))
    if count:
        params.update(observable="adsorption_energy", tolerance_ev_per_adsorbate=.01,
                      adsorbate_indices_1based=list(range(3, 3 + count)), adsorbed_faces=count)
    else:
        params.update(observable="surface_energy", surface_faces="asymmetric_average",
                      tolerance_ev_per_angstrom2=.001)
    args = dict(workdir=str(tmp_path), task_family="convergence", analysis_parameters=params,
                modeling_request=dict(axis="encut", values=[400, 500, 600], source_structure=source))
    process = start_mcp_server("vasp", env_overrides={"CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "cache")})
    try:
        initialize_mcp(process)
        def call(mode):
            return call_mcp_tool(process, "vasp_task_family_check", dict(args, mode=mode))
        plan = call("preflight")
        assert plan["status"] == "ok", plan
        for point in plan["points"]:
            energy = {"scan": -10 - 4 * count, "clean": -10, "relaxed_clean": -10.4,
                      "reference": -3 if count else -6}[point["role"]]
            write_point(tmp_path / point["key"], point, energy)
        report = call("acceptance")
        assert report["status"] == "ok", report
        row = report["details"]["components"][0]
        assert row["deformation_ev"] == pytest.approx(.4)
        assert row["relaxed_value"] == pytest.approx(-1 + .4 / count if count else .04)
        assert row["frozen_value"] == pytest.approx(-1 if count else .05)
        if count:
            assert row["adsorbates_per_angstrom2"] == pytest.approx(.05)
            energy = row["adsorption_energy"]
            assert energy["clean_reference"] == "relaxed"
            assert energy["ev_per_cell"] == pytest.approx(-count + .4)
            assert energy["ev_per_adsorbed_angstrom2"] == pytest.approx((-count + .4) / (20 * count))
        else:
            assert report["details"]["selected_key"] == "point-000-relaxed"
        del params["clean_reference"]
        assert call("acceptance")["details"]["observable_values"] == pytest.approx([row["frozen_value"]] * 3)
        params["clean_reference"] = "relaxed"
        if count == 0:
            args["free_energy"] = dict(temperature_k=300, reference_ref="fixture:bulk",
                                       reference_adjustment_ev_per_bulk_cell=.01, states={})
        else:
            args["free_energy"] = dict(
                temperature_k=300, reference_ref="fixture:standard", reference_adjustment_ev_per_molecule=0.0,
                che=dict(potential_v=.4, potential_reference_v=.1, ph=7, ph_reference=0,
                         electrons_consumed=1, protons_consumed=1,
                         convention=dict(potential_scale="RHE", potential_reference_scale="RHE")),
                states={},
            )
        for point in plan["points"]:
            if point["value"] != 400:
                continue
            path = tmp_path / point["key"] / "vib"
            path.mkdir()
            (path / "POSCAR").write_bytes((path.parent / "POSCAR").read_bytes())
            (path / "OUTCAR").write_text(
                "Iteration 1( 1)\naborting loop because EDIFF is reached\n"
                "1 f = 3 THz 100 cm-1 12.4 meV\nGeneral timing and accounting informations\n"
            )
            args["free_energy"]["states"][point["role"]] = dict(
                structure_sha256=point["structure_sha256"], expected_mode_count=1
            )
        corrected = call("acceptance")
        assert corrected["status"] == "ok", corrected
        if count == 1:
            _check_selected_thermal_source(tmp_path, args, call)
        thermal = corrected["free_energy"]
        assert thermal["clean_reference"] == "relaxed"
        reference = next(point for point in plan["points"] if point["value"] == 400 and point["role"] == "reference")
        vib_poscar = tmp_path / reference["key"] / "vib" / "POSCAR"
        original_geometry = vib_poscar.read_text()
        # A structurally altered cell invalidates the binding even if the caller hash is unchanged.
        lines = original_geometry.splitlines()
        lines[1] = "2.0"
        vib_poscar.write_text("\n".join(lines) + "\n")
        conflict = call("acceptance")
        assert "free_energy:frequency_geometry_conflict:reference" in conflict["blockers"]
        assert conflict["frequency_review_point"]["key"] == reference["key"]
        vib_poscar.write_text(original_geometry)
        f = thermal["states"]["reference"]["frequency_correction_ev"]
        if count:
            assert thermal["reaction_per_cell"]["electrons_consumed"] == count
            assert thermal["reaction_per_cell"]["reservoir_shift_ev"] == pytest.approx(.3 * count)
            assert thermal["reaction_per_cell"]["delta_g_ev"] == pytest.approx(
                thermal["path_endpoint"]["adsorption_free_energy_ev_per_cell"])
            assert thermal["relaxed_ev_per_molecule"] == pytest.approx(-1 + .4 / count - f + .3)
            assert thermal["deformation_free_energy_ev"] == pytest.approx(.4)
            assert thermal["closure_error_ev"] == pytest.approx(0)
            solution = dict(activity=.1, reference_activity=1, temperature_k=300, reference_ref="fixture:standard")
            args["free_energy"]["solution"] = solution
            shifted = call("acceptance")["free_energy"]
            assert shifted["selected_ev_per_molecule"] - thermal["selected_ev_per_molecule"] == pytest.approx(.05952643, abs=1e-6)
            solution["temperature_k"] = 310
            wrong_reference = call("acceptance")
            assert "free_energy" not in wrong_reference and "frequency_review_point" not in wrong_reference
            del args["free_energy"]["solution"]
            args["free_energy"]["states"]["reference"]["structure_sha256"] = "0" * 64
            failed = call("acceptance")
            assert failed["status"] == "needs_attention"
            assert "free_energy" not in failed
        else:
            assert thermal["selected_ev_per_angstrom2"] == pytest.approx(.04 - (f + .02) / 40)
            assert thermal["face_resolution"] == "mean_only"
            assert thermal["phase_fields"] == {
                "temperature_k": 300, "exposed_area_angstrom2": 40,
                "reference_surface_free_energy_ev": pytest.approx(1.6 - f - .02),
            }
            params["clean_reference"] = "frozen"
            frozen = call("acceptance")["free_energy"]
            params["clean_reference"] = "relaxed"
            assert frozen["clean_reference"] == "frozen"
            common = dict(method_ref="fixture:method", surface_ref="fixture:Cu-both-faces",
                          solvent_ref="vacuum", reference_ref=thermal["reference_ref"])
            phases = [
                dict(**common, **item["phase_fields"], id=item["clean_reference"],
                     source_ref="fixture:" + item["clean_reference"], energy_model="fixed_charge_che",
                     electrons_consumed=0, protons_consumed=0)
                for item in (frozen, thermal)
            ]
            review = call_mcp_tool(process, "vasp_task_family_check", dict(
                workdir=str(tmp_path), task_family="slab", surface_phase_diagram=dict(
                    baseline=dict(**common, temperature_k=300, potential_scale="SHE", potential_v=0, ph=7),
                    phases=phases, conditions=[dict(potential_v=0, ph=7)], potential_scale="SHE",
                    potential_bounds_v=[-1, 1], ph_bounds=[0, 14], tie_tolerance_ev_per_angstrom2=1e-9,
                ),
            ))
            [point] = review["conditions"]
            energies = point["surface_free_energies_ev_per_angstrom2"]
            assert energies["relaxed"] == thermal["selected_ev_per_angstrom2"]
            assert energies["frozen"] - energies["relaxed"] == pytest.approx(.4 / 40)
        del args["free_energy"]
        args["axis_checks"] = {"vacuum": {"values": [12, 15, 18], "tolerance": .0001}}
        missing = call("acceptance")
        assert missing["status"] == "needs_attention"
        assert missing["details"]["status"] == "plateau"
        assert "vacuum" in missing["missing_steps"]
        if count == 0:
            refs = params.pop("relaxed_clean_references")
            threshold = params.pop("relaxed_force_threshold_ev_per_ang")
            params.pop("clean_reference")
            (tmp_path / "vacuum").mkdir()
            for pt in call("preflight")["axis_checks"]["vacuum"]["points"]:
                write_point(tmp_path / "vacuum" / pt["key"], pt,
                            (-10 + .01 * (pt["value"] == 12)) if pt["role"] == "scan" else -6, 400)
            assert call("acceptance")["missing_steps"] == ["vacuum"]
            args["axis_checks"]["vacuum"]["tolerance"] = .0003
            assert call("acceptance")["missing_steps"] == []
            params.update(clean_reference="relaxed", relaxed_clean_references=refs,
                          relaxed_force_threshold_ev_per_ang=threshold)
        del args["axis_checks"]
        clean["indices_in_clean_order_1based"] = [1, 1]
        assert call("preflight")["status"] == "needs_attention"
        clean["indices_in_clean_order_1based"] = [2, 1]
        clean["structure"] = snapshot(["Cu", "Cu"], [[.5, .5, .19], base[0]], [[1]], length=6)
        assert call("preflight")["status"] == "needs_attention"
        clean["structure"] = snapshot(["Cu", "Cu"], [[.5, .5, .19], base[0]])
        assert "clean_constraint_mismatch" in call("preflight")["blockers"]
        clean["structure"] = snapshot(["Cu", "Cu"], [[.5, .5, .19], [.1, 0, 0]], [[1]])
        assert "clean_fixed_atom_moved" in call("preflight")["blockers"]
        clean["structure"] = relaxed
        xml = tmp_path / "point-000-relaxed" / "vasprun.xml"
        original = xml.read_text()
        xml.write_text(original.replace('<varray name="forces"><v>0 0 0</v><v>0 0 0</v>',
                                        '<varray name="forces"><v>0 0 0</v><v>0 0 0.04</v>'))
        assert "point-000-relaxed:relaxed_clean_residual_force_too_large" in call("acceptance")["blockers"]
        xml.write_text(original.replace("</parameters>", '<i name="ISPIN" type="int">2</i></parameters>'))
        assert "incomparable_settings" in call("acceptance")["blockers"]
    finally:
        process.kill()
        process.wait()


def _check_selected_thermal_source(root, args, call):
    # Cu1 fixed; Cu2 and H mobile. The other roles have their own reviewed counts.
    vib = root / "point-000/vib"
    log = vib / "OUTCAR"
    old = log.read_text()
    args["reuse_observations"] = True
    for header, reason in (
        ("IBRION = 6 ionic relax", "selective_displacements_require_ibrion5:scan"),
        ("IBRION = 5 ionic relax", "frequency_expected_modes_do_not_match_active_dof:scan"),
        ("NIONS = 6", "frequency_executed_atom_count_mismatch:scan"),
    ):
        log.write_text(header + "\n" + old)
        failed = call("acceptance")
        assert "free_energy" not in failed
        assert "free_energy:" + reason in failed["blockers"]

    binding = args["free_energy"]["states"]["scan"]
    binding["expected_mode_count"] = 6
    modes = "".join(f"{i} f = {3*i} THz {100*i} cm-1 {12.398*i} meV\n" for i in range(1, 7))
    valid = ("IBRION = 5 ionic relax\nNIONS = 3\n"
             " VRHFIN = Cu: 3d\n VRHFIN = H: 1s\n ions per type = 2 1\n"
             "position of ions in fractional coordinates (direct lattice)\n0 0 0\n.5 .5 .2\n.1 .1 .3\n\n"
             + old.split("1 f =")[0] + modes + "General timing and accounting informations\n")
    log.write_text(valid)
    good = call("acceptance")
    assert good["status"] == "ok", good["blockers"]
    assert "frequency_review_point" not in good
    scan = good["free_energy"]["states"]["scan"]
    assert scan["executed_ibrion"] == 5 and scan["executed_nions"] == 3
    assert scan["parent_point"]["key"] == "point-000"
    assert scan["parent_point"]["structure_sha256"] == binding["structure_sha256"]
    assert scan["active_dof"] == 6 and scan["includes_zero_point_energy"]
    binding["expected_mode_count"] = "active_dof"
    automatic = call("acceptance")["free_energy"]
    assert automatic["frequency_replay"]["scan"]["reused"]
    assert automatic["states"]["scan"]["expected_mode_count"] == 6
    assert automatic["states"]["scan"]["mode_count_source"] == "active_dof"
    assert automatic["states"]["reference"]["mode_count_source"] == "declared"
    assert automatic["selected_ev_per_molecule"] == good["free_energy"]["selected_ev_per_molecule"]
    (vib / "INCAR").write_text("IBRION=6\n")
    assert "free_energy:frequency_executed_ibrion_mismatch:scan" in call("acceptance")["blockers"]
    (vib / "INCAR").unlink()
    log.write_text(valid.replace("0 0 0\n.5 .5 .2", ".5 .5 .2\n0 0 0"))
    assert "free_energy:frequency_parent_executed_positions_mismatch" in call("acceptance")["blockers"]
    log.write_text(valid.replace("H: 1s", "He: 1s"))
    wrong_species = call("acceptance")
    assert "free_energy:frequency_parent_executed_species_mismatch" in wrong_species["blockers"]
    assert wrong_species["frequency_review_point"]["role"] == "scan"
    assert wrong_species["frequency_review_point"]["frequency_directory"] == "point-000/vib"
    log.write_text(old)
    assert "free_energy:frequency_active_dof_requires_executed_finite_differences:scan" in call("acceptance")["blockers"]
    binding["expected_mode_count"] = 1
    del args["reuse_observations"]


def test_supercell_repeat_is_not_dilution(tmp_path):
    from test_modeling_offline_handoffs import _router

    # One CO on Cu2 or Cu4; repeat the whole covered cell along a, at fixed coverage.
    with _router(tmp_path) as call:
        for width in (1, 2):
            root = tmp_path / str(width)
            root.mkdir()
            cu = [[(i+x)/width, y, .4] for i in range(width) for x, y in ((0, .25), (.5, .75))]
            source = snapshot(["Cu"] * len(cu) + ["C", "O"], [*cu, [0, .25, .52], [0, .25, .6]],
                              length=5 * width)
            params = dict(policy="static-specialized-series.v1", reference_kpoints=[1, 1, 1],
                          observable="adsorption_energy", tolerance_ev_per_adsorbate=.01,
                          reference_structure=snapshot(["C", "O"], [[.3, .3, .3], [.3, .3, .38]], length=12),
                          adsorbate_indices_1based=[len(cu)+1, len(cu)+2])
            args = dict(workdir=str(root), task_family="convergence", analysis_parameters=params,
                        modeling_request=dict(axis="supercell", values=[[n, 1, 1] for n in (1, 2, 3)],
                                              source_structure=source))
            tool = "vasp_task_family_check"
            plan = call(tool, dict(args, mode="preflight"))
            assert plan["status"] == "ok", plan
            for point in plan["points"]:
                n = point["value"][0]
                energy = {"scan": (-10*width-7)*n, "clean": -10*width*n, "reference": -6}[point["role"]]
                write_point(root / point["key"], point, energy, encut=450)
            result = call(tool, args)["details"]
            assert "fixed_coverage" in result["coverage_scope"]
            for n, component in enumerate(result["components"], 1):
                assert component["molecules_per_cell"] == n
                assert component["area_angstrom2"] == pytest.approx(20*width*n)
                energy = component["adsorption_energy"]
                assert energy["ev_per_cell"] == pytest.approx(-n)
                assert energy["ev_per_molecule"] == pytest.approx(-1)
                assert energy["ev_per_projected_angstrom2"] == pytest.approx(-.05/width)
                assert energy["ev_per_adsorbed_angstrom2"] is None
            (root / "point-001-clean/vasprun.xml").unlink()
            incomplete = call(tool, args)
            assert "point-001-clean" in incomplete["retry_points"]
            assert "components" not in incomplete.get("details", {})


def test_coverage_indices_cannot_turn_increment_into_bare_slab_average(tmp_path):
    from test_modeling_offline_handoffs import _cu_surface, _router

    with _router(tmp_path) as call:
        candidates = call("vasp_modeling_adsorbate_candidates", dict(
            request_id="CO", slab=_cu_surface(call)["structure"], site_kinds=["ontop"],
            adsorbate=snapshot(["C", "O"], [[.3, .3, .3], [.3, .3, .376]], length=12),
            symm_reduce=0, orientation_anchor_index=0, distance_angstrom=1.8,
            surface_supercell=[2, 2, 1], coverage_fractions=[.25, .5],
            max_configurations=2, retain_equivalent_seeds=True,
        ))["candidates"]
        low, high = (c["structure"] for c in candidates)

        def adsorbates(s):
            return [i for i, atom in enumerate(s["atom_identity"], 1) if atom["role"] == "adsorbate"]

        def plan(source, indices):
            return call("vasp_task_family_check", dict(
                workdir=str(tmp_path), task_family="convergence", mode="preflight",
                modeling_request=dict(axis="encut", values=[400, 450, 500], source_structure=source),
                analysis_parameters=dict(
                    policy="static-specialized-series.v1", observable="adsorption_energy",
                    reference_structure=snapshot(["C", "O"], [[.3, .3, .3], [.3, .3, .376]], length=12),
                    reference_kpoints=[1, 1, 1], adsorbate_indices_1based=indices,
                    tolerance_ev_per_adsorbate=.01, adsorbed_faces=1,
                ),
            ))

        first = plan(low, adsorbates(low))
        second = plan(high, adsorbates(high))
        assert first["status"] == second["status"] == "ok"
        assert first["points"][1]["role"] == second["points"][1]["role"] == "clean"
        assert first["points"][1]["structure_sha256"] == second["points"][1]["structure_sha256"]
        subset = plan(high, adsorbates(low))
        assert "adsorbate_selection_leaves_covered_reference" in str(subset["blockers"])
        mixed = plan(high, [1, *adsorbates(high)])
        assert "adsorbate_selection_includes_declared_substrate" in mixed["blockers"]
