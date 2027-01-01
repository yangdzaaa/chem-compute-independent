"""Physical model axes survive recommendation, input rendering and file inspection."""

import hashlib
import math
import runpy
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest
from _mcp_test_helpers import (
    call_mcp_tool,
    import_vasp_server,
    initialize_mcp,
    skill_example,
    start_mcp_server,
)
from ase import Atoms
from ase.io import write
from scipy.spatial.transform import Rotation


def model(work, axes, dimensions, *, vacancy=False, shear=True, direct=True):
    lengths = [3.2, 3.4, 4.0][:dimensions] + [20.0] * (3 - dimensions)
    lattice = np.diag(lengths)
    if shear:
        lattice[1, 0] = 1.4
        lattice[2, :2] = (2.5, -1)
    rotation = Rotation.from_rotvec([0.71, 1.07, -0.85]).as_matrix()
    scaled = np.array([[.1, 0, .95], [.6, 0, .05], [.1, .5, .95], [.6, .5, .05]])
    atoms = Atoms(
        "Fe2O2", cell=lattice[list(axes)] @ rotation, scaled_positions=scaled[:, axes],
        pbc=[i < dimensions for i in axes],
    )
    if vacancy:
        del atoms[-1]
    write(work / "POSCAR", atoms, format="vasp", direct=direct)
    return atoms


@pytest.mark.parametrize("axes", list(permutations(range(3))))
@pytest.mark.parametrize("dim,vacancy", [(0, False), (1, False), (2, False), (3, False), (3, True)])
def test_rotated_mesh_is_lattice_indexed_and_reciprocal(tmp_path, axes, dim, vacancy):
    vasp = import_vasp_server()
    atoms = model(tmp_path, axes, dim, vacancy=vacancy, direct=axes[0] == 0)
    flags = atoms.pbc.tolist()
    advice = vasp.vasp_recommend_task_settings({
        "workdir": str(tmp_path), "task_family": "slab" if dim == 2 else "relax",
        "periodic_boundary_flags": flags, "maximum_reciprocal_spacing_inv_angstrom": .32,
    })
    assert advice["status"] == "REVIEW"
    rec = advice["recommendation"]
    grid = rec["kpoints"]
    lengths = math.tau * atoms.cell.reciprocal().lengths()
    expected = [math.ceil(lengths[i] / .32) if flag else 1 for i, flag in enumerate(flags)]
    assert grid["mesh"] == expected
    assert grid["strategy"] == ["gamma-only", "wire-1d", "slab-2d", "gamma"][dim]
    assert grid["provisional"] is False
    assert all(x is None or x <= .32 for x in grid["periodic_spacing_inv_angstrom"])
    assert vasp.vasp_kpoints_plan(grid["plan_arguments"])["mesh"] == expected
    inspected = vasp.vasp_validate_input_set({
        "workdir": str(tmp_path), "periodic_boundary_flags": flags,
    })["structure"]
    assert inspected["vacuum_thickness"] == (pytest.approx(18) if dim == 2 else None)
    assert inspected["boundary"]["vacuum_gap_angstrom_by_axis"] == pytest.approx(
        [None if active else advice["structure_summary"]["boundary"]["largest_gap_angstrom"][i]
         for i, active in enumerate(flags)]
    )
    assert "LDIPOL" not in rec["incar"] and "IDIPOL" not in rec["incar"]
    selective = rec["selective_dynamics"]
    if dim == 2:
        assert advice["structure_summary"]["vacuum_thickness"] == pytest.approx(18)
        assert set(selective["fixed_atom_indices"]) == {1, 3}
        assert set(selective["mobile_atom_indices"]) == {2, 4}
        assert "tilted_vacuum_vector_requires_dipole_review" in advice["warnings"]
    else:
        assert not selective["fixed_atom_indices"]
    if dim == 1:
        axis = flags.index(True)
        assert [m[axis] for m in grid["convergence_meshes"]] == [
            expected[axis] + n for n in (0, 2, 4)
        ]
        assert all(m[i] == 1 for m in grid["convergence_meshes"] for i in range(3) if i != axis)


def test_boundary_unconfirmed_does_not_create_compile_policy(tmp_path):
    vasp = import_vasp_server()
    model(tmp_path, (0, 1, 2), 1, shear=False)
    args = {"workdir": str(tmp_path), "task_family": "adsorption"}
    result = vasp.vasp_recommend_task_settings(args)
    geo = result["structure_summary"]["boundary"]
    assert geo["periodic_boundary_flags"] is None and geo["source"] == "unknown"
    assert result["application_plan"]["preview_parameters"] is None
    assert result["recommendation"]["kpoints"]["provisional"]
    assert result["recommendation"]["selective_dynamics"]["fixed_atom_indices"] == []
    # An open 3D cell may also have large gaps. Respect an explicit periodic model.
    opts = dict(args, task_family="relax", periodic_boundary_flags=[True] * 3)
    bulk = vasp.vasp_recommend_task_settings(opts)
    assert bulk["recommendation"]["kpoints"]["mesh"] == [2, 2, 2]
    assert "declared_periodicity_differs_from_gap_hint_check_vacuum_and_model" in bulk["warnings"]


def test_single_layer_and_existing_mixed_constraints(tmp_path):
    vasp = import_vasp_server()
    args = {"workdir": str(tmp_path), "task_family": "slab", "periodic_boundary_flags": [False, True, True]}
    src = tmp_path / "POSCAR"
    text = "sheet\n1\n20 0 0\n0 3 0\n0 0 3\nC\n2\n"
    src.write_text(text + "Direct\n.2 0 0\n.2 .5 .5\n")
    result = vasp.vasp_recommend_task_settings(args)
    assert result["recommendation"]["incar"]["IDIPOL"]["recommended"] == "1"
    assert not result["recommendation"]["selective_dynamics"]["fixed_atom_indices"]
    assert "selective_dynamics_policy" not in result["application_plan"]["preview_parameters"]
    src.write_text(text + "Selective dynamics\nDirect\n.2 0 0 F T F\n.2 .5 .5 F F F\n")
    result = vasp.vasp_recommend_task_settings(args)
    constraints = result["recommendation"]["selective_dynamics"]
    assert constraints["strategy"] == "preserve_existing"
    assert constraints["partial_atom_indices"] == [1]
    assert constraints["fixed_atom_indices"] == [2]
    assert constraints["selective_flags_preview"] == {"1": "F T F", "2": "F F F"}
    assert "selective_dynamics_policy" not in result["application_plan"]["preview_parameters"]


def test_anisotropic_spacing_and_vacuum_conflict(tmp_path):
    vasp = import_vasp_server()
    atoms = model(tmp_path, (2, 0, 1), 2)
    opts = {
        "workdir": str(tmp_path), "task_family": "slab", "periodic_boundary_flags": atoms.pbc.tolist(),
        "maximum_reciprocal_spacing_inv_angstrom": [None, .32, .20],
    }
    rec = vasp.vasp_recommend_task_settings(opts)
    assert rec["recommendation"]["kpoints"]["mesh"] == [1, 7, 10]
    opts["maximum_reciprocal_spacing_inv_angstrom"] = [.2, .32, .20]
    conflict = vasp.vasp_recommend_task_settings(opts)
    assert conflict["status"] == "BLOCK"
    assert conflict["blockers"] == ["vacuum_axis_spacing_limit_must_be_null"]
    assert conflict["application_plan"]["preview_parameters"] is None
    (tmp_path / "INCAR").write_text("LDIPOL=.TRUE.\nIDIPOL=3\n")
    check = vasp.vasp_validate_input_set({
        "workdir": str(tmp_path), "periodic_boundary_flags": atoms.pbc.tolist(),
    })
    assert "tilted_vacuum_vector_requires_dipole_review" in check["warnings"]
    assert "idipol_differs_from_declared_slab_normal" in check["warnings"]


def test_ambiguous_gap_disables_automatic_layer_and_dipole_selection(tmp_path):
    vasp = import_vasp_server()
    (tmp_path / "POSCAR").write_text("Si\n1\n4 0 0\n0 4 0\n0 0 20\nSi\n2\nDirect\n0 0 .25\n0 0 .75\n")
    result = vasp.vasp_recommend_task_settings({
        "task_family": "slab", "workdir": str(tmp_path), "periodic_boundary_flags": [True, True, False],
    })
    assert "ambiguous_periodic_gap_review_layer_origin" in result["warnings"]
    assert not result["recommendation"]["selective_dynamics"]["fixed_atom_indices"]
    assert "LDIPOL" not in result["recommendation"]["incar"]
    assert "selective_dynamics_policy" not in result["application_plan"]["preview_parameters"]


def test_adsorbate_identity_survives_layer_policy_conversion(tmp_path):
    vasp = import_vasp_server()
    (tmp_path / "POSCAR").write_text(
        "support\n1\n4 0 0\n0 4 0\n0 0 20\nSi H\n2 1\nDirect\n0 0 .94\n0 0 .04\n0 0 .12\n"
    )
    controls = {"task_family": "adsorption", "workdir": str(tmp_path),
                "periodic_boundary_flags": [True, True, False]}
    unassigned = vasp.vasp_recommend_task_settings(controls)
    assert "selective_dynamics_policy" not in unassigned["application_plan"]["preview_parameters"]
    assigned = vasp.vasp_recommend_task_settings(dict(controls, adsorbate_indices=[3]))
    params = assigned["application_plan"]["preview_parameters"]
    groups = params["selective_dynamics_policy"]["groups"]
    assert [(g["role"], g["constraint"], g["indices"]) for g in groups] == [
        ("support", "fixed", [0]), ("support", "mobile", [1]), ("adsorbate", "mobile", [2]),
    ]
    preview = vasp.vasp_input_bundle_compile(dict(params, workdir=str(tmp_path)))
    assert preview["selective_dynamics_policy"]["adsorbate_atom_count"] == 1
    assert preview["selective_dynamics_policy"]["adsorbate_fixed_atom_count"] == 0


def test_wire_mesh_series_preserves_boundary_and_rechecks_executed_shift(tmp_path):
    from chem_compute_vasp.modeling.adapters import snapshot_from_ase
    from chem_compute_vasp.modeling.specialized import (
        build_specialized_series,
        inspect_convergence,
        read_specialized_observation,
    )

    helpers = runpy.run_path(str(
        Path(__file__).parents[3] / "packages/chem_compute_campaign/tests/test_specialized_vasp_workflow.py"
    ))
    atoms = model(tmp_path, (1, 0, 2), 1)
    source = snapshot_from_ase(atoms, structure_id="chain")
    meshes = [[1, n, 1] for n in (3, 5, 7)]
    request = {"axis": "kpoints", "values": meshes, "source_structure": source.model_dump(mode="json")}
    policy = {"policy": "static-specialized-series.v1", "tolerance_ev_per_atom": .001,
              "maximum_reciprocal_spacing_inv_angstrom": [None, .8, None]}
    prepared = inspect_convergence(tmp_path, request, policy, True)
    assert prepared["status"] == "ok" and not prepared["can_promote_to_success"]
    for point, mesh in zip(prepared["points"], meshes, strict=True):
        bundle = point["input_bundle_arguments"]
        assert bundle["periodic_boundary_flags"] == [False, True, False]
        assert point["structure_sha256"] == source.content_sha256
        assert bundle["kpoints"] == mesh
    with pytest.raises(ValueError, match="vacuum_axis_a"):
        build_specialized_series("convergence", dict(request, values=[*meshes[:2], [3, 7, 1]]), policy)
    with pytest.raises(ValueError, match="vacuum_axis_spacing_limit"):
        build_specialized_series("convergence", request, dict(
            policy, maximum_reciprocal_spacing_inv_angstrom=[.8, .8, None],
        ))
    entry = build_specialized_series("convergence", request, policy)[0]
    work = tmp_path / "point-000"
    helpers["write_outputs"](work, entry)
    xml = helpers["xml_for"](entry).replace('type="int">1 1 1</v>', 'type="int">1 3 1</v>')
    (work / "INCAR").write_text("NSW = 0\nIBRION = -1\n")
    (work / "KPOINTS").write_text("Wire\n0\nGamma\n1 3 1\n0 0 0\n")
    (work / "vasprun.xml").write_text(xml)
    observed = read_specialized_observation(str(work), entry)
    assert observed["executed_scan_settings"]["mesh"] == meshes[0]
    assert observed["reciprocal_mesh_spacing_inv_angstrom"][1] == pytest.approx(
        math.tau * atoms.cell.reciprocal().lengths()[1] / 3
    )
    # Both files agree with one another but sample the vacuum away from Gamma.
    (work / "KPOINTS").write_text("Wire\n0\nGamma\n1 3 1\n0.5 0 0\n")
    (work / "vasprun.xml").write_text(xml.replace('name="usershift">0 0 0', 'name="usershift">0.5 0 0'))
    with pytest.raises(ValueError, match="vacuum_axis_a"):
        read_specialized_observation(str(work), entry)


def test_static_grid_replays_effective_precision_and_keeps_spin_controls_separate(tmp_path):
    from chem_compute_vasp.modeling.adapters import snapshot_from_ase
    from chem_compute_vasp.modeling.specialized import build_specialized_series, inspect_convergence

    helpers = runpy.run_path(str(
        Path(__file__).parents[3] / "packages/chem_compute_campaign/tests/test_specialized_vasp_workflow.py"
    ))
    source = snapshot_from_ase(model(tmp_path, (0, 2, 1), 1), structure_id="tilted")
    request = dict(axis="kpoints", values=[[n, 1, 1] for n in (2, 4, 6)],
                   source_structure=source.model_dump(mode="json"))
    policy = dict(policy="static-specialized-series.v1", tolerance_ev_per_atom=.002)

    def point(entry, *, prec="Accura", moments="2 -2 0 0", electron_count=36, incar=None):
        work = tmp_path / entry["key"]
        helpers["write_outputs"](work, entry)
        count = entry["metadata"]["value"][0]
        xml = helpers["xml_for"](entry).replace('type="int">1 1 1</v>', f'type="int">{count} 1 1</v>')
        xml = xml.replace("</parameters>", (
            f'<i type="string" name="PREC">{prec}</i><i type="int" name="ISPIN">2</i>'
            f'<i name="NELECT">{electron_count}</i><v name="MAGMOM">{moments}</v></parameters>'
        ))
        (work / "vasprun.xml").write_text(xml)
        (work / "INCAR").write_text(
            f"NSW=0\nIBRION=-1\nPREC=Accurate\nISPIN=2\nMAGMOM={incar or moments}\n"
        )
        (work / "KPOINTS").write_text(f"Series\n0\nGamma\n{count} 1 1\n0 0 0\n")

    series = build_specialized_series("convergence", request, policy)
    for entry in series:
        point(entry)

    def check():
        return inspect_convergence(tmp_path, request, policy, False)

    assert check()["details"]["status"] == "plateau"
    for bad in ("Normal", "Accur", "Accura-extra"):
        point(series[1], prec=bad)
        assert check()["blockers"] == ["point-001:convergence_collected_incar_mismatch:PREC"]
    point(series[1], moments="2 2 0 0", incar="2 -2 0 0")
    assert check()["blockers"] == ["point-001:convergence_collected_incar_mismatch:MAGMOM"]
    for change, key in [({"moments": "2 2 0 0"}, "MAGMOM"), ({"electron_count": 35}, "NELECT")]:
        point(series[1], **change)
        report = check()["details"]
        assert report["status"] == "incomparable_settings" and report["recommended_value"] is None
        assert report["differing_settings"] == [key]
    point(series[1], prec="Accurate")
    assert check()["details"]["status"] == "plateau"


def test_static_grid_requires_vector_agreement_across_the_entire_suffix_when_requested(tmp_path):
    from chem_compute_vasp.modeling.adapters import snapshot_from_ase
    from chem_compute_vasp.modeling.specialized import build_specialized_series, convergence_report

    source = snapshot_from_ase(model(tmp_path, (2, 0, 1), 1), structure_id="filament")
    meshes = [[1, k, 1] for k in (2, 4, 6, 8)]
    request = dict(axis="kpoints", values=meshes, source_structure=source.model_dump(mode="json"))
    base = dict(policy="static-specialized-series.v1", tolerance_ev_per_atom=.002)
    cfg = dict(base, force_tolerance_ev_per_ang=.05, max_additional_values=1)
    series = build_specialized_series("convergence", request, cfg)
    for value in (0, -1, True, None, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="positive_force_tolerance"):
            build_specialized_series("convergence", request, dict(cfg, force_tolerance_ev_per_ang=value))
    with pytest.raises(ValueError, match="fixed_geometry"):
        build_specialized_series("convergence", dict(request, axis="vacuum", values=[8, 12, 16]), cfg)
    rows = [
        dict(key=e["key"], metadata=e["metadata"], energy_ev=-9., force_unit="eV/angstrom",
             forces=[[0., 0., 0.], [f, 0., 0.], [0., .3, 0.], [0., 0., 0.]])
        for e, f in zip(series, [-.04, 0., .04, 0.], strict=True)
    ]
    # All adjacent changes pass, the first and third vectors differ by .08.
    assert convergence_report(rows, base, series)["recommended_value"] == meshes[0]
    report = convergence_report(rows, cfg, series)
    assert report["recommended_value"] == meshes[1]
    assert report["selected_key"] == "point-001"
    assert report["remaining_max_force_difference_ev_per_ang"] == pytest.approx([.08, .04, .04, 0])
    assert report["refinement"]["stable_suffix_points"] == 3
    rows[-1]["forces"][1] = [-.04, 0., 0.]
    report = convergence_report(rows, cfg, series)
    assert report["status"] == "extend_series" and report["recommended_value"] is None
    assert report["refinement"]["minimum_additional_values"] == 2
    assert not report["refinement"]["fits_budget"]
    for invalid in ({"force_unit": "eV/bohr"}, {"forces": [[0, 0, 0]]}):
        with pytest.raises(ValueError, match="force"):
            convergence_report([*rows[:-1], dict(rows[-1], **invalid)], cfg, series)


def test_wire_preflight_refuses_shift_or_density_in_vacuum(tmp_path):
    vasp = import_vasp_server()
    flags = [False, False, True]
    plan = {"strategy": "wire-1d", "mesh": [1, 1, 5]}
    assert vasp.vasp_kpoints_plan(plan)["status"] == "invalid"
    assert vasp.vasp_kpoints_plan(dict(plan, strategy="gamma"))["status"] == "ok"
    plan["periodic_boundary_flags"] = flags
    for change in ({"shift": [.5, 0, 0]}, {"mesh": [1, 2, 3]}, {"strategy": "slab-2d"}):
        assert vasp.vasp_kpoints_plan(plan | change)["content"] is None
    common = {"workdir": str(tmp_path), "periodic_boundary_flags": flags}
    invalid = vasp.vasp_input_bundle_compile(dict(
        common, task_family="adsorption", kpoints=[3, 3, 1], defer_potcar=True,
    ))
    assert invalid["status"] == "BLOCK" and not invalid["files_written"]
    src = tmp_path / "KPOINTS"
    src.write_text("Gamma\n0\nGamma\n1 2 3\n0.5 0 0\n")
    failed = vasp.vasp_validate_input_set(common)
    assert "vacuum_axis_a_requires_one_point_zero_shift" in failed["problems"]
    assert "vacuum_axis_b_requires_one_point_zero_shift" in failed["problems"]
    src.write_text("Band\n20\nLine-mode\nReciprocal\n")
    assert "periodic_boundary_requires_verifiable_mesh" in vasp.vasp_validate_input_set(common)["problems"]


def test_band_path_is_never_silently_replaced_by_slab_dos_mesh(tmp_path):
    vasp = import_vasp_server()
    model(tmp_path, (2, 0, 1), 2)
    args = {"workdir": str(tmp_path), "periodic_boundary_flags": [False, True, True]}
    bands = vasp.vasp_recommend_task_settings(dict(args, task_family="band"))
    assert bands["recommendation"]["kpoints"]["strategy"] == "line"
    assert bands["recommendation"]["kpoints"]["mesh"] is None
    assert bands["application_plan"]["preview_parameters"] is None
    path = ["G 0 0 0", "Y 0 .5 0"]
    unconfirmed = vasp.vasp_recommend_task_settings(dict(
        workdir=str(tmp_path), task_family="band", line_path=path,
    ))
    assert "confirm_periodic_boundary_flags_for_band_preview" in unconfirmed["warnings"]
    assert unconfirmed["application_plan"]["preview_parameters"] is None
    for options in (dict(task_family="band", points_per_segment=12), dict(task_family="dos", line_path=path)):
        invalid = vasp.vasp_recommend_task_settings(args | options)
        assert "line_sampling_requires_band_task_and_explicit_path" in invalid["blockers"]
        assert "electronic_next" not in invalid["application_plan"]
    dos = vasp.vasp_recommend_task_settings(dict(args, task_family="dos"))
    plan = dos["recommendation"]["kpoints"]["plan_arguments"]
    assert plan["strategy"] == "slab-2d" and plan["mesh"] == [1, 6, 6]
    preview = vasp.vasp_input_bundle_compile(dict(
        args, task_family="dos", defer_potcar=True, write=False,
    ))
    assert preview["kpoints_plan"]["mesh"] == [1, 6, 6]
    assert "Gamma" in preview["files"]["KPOINTS"]["content"]
    bulk = vasp.vasp_input_bundle_compile(dict(
        args, task_family="dos", periodic_boundary_flags=[True] * 3, defer_potcar=True, write=False,
    ))
    assert bulk["kpoints_plan"]["mesh"] == [6, 6, 6]


def test_bound_spin_group_preview_and_conflicts(tmp_path):
    vasp = import_vasp_server()
    atoms = model(tmp_path, (2, 0, 1), 2)
    groups = [{"symbol": "Fe", "indices": [j], "moment_mu_b": 4} for j in (0, 1)]
    args = {
        "workdir": str(tmp_path), "task_family": "slab",
        "periodic_boundary_flags": atoms.pbc.tolist(),
        "magnetic_order": {"mode": "site_groups", "site_groups": groups},
    }
    result = vasp.vasp_recommend_task_settings(args)
    parallel, reversed_group = result["recommendation"]["magnetic_order"]["candidates"]
    assert parallel["moments_mu_b"] == [4, 4, 0, 0]
    assert reversed_group["moments_mu_b"] == [4, -4, 0, 0]
    params = result["application_plan"]["preview_parameters"]
    params["expected_collinear_moments_mu_b"] = reversed_group["moments_mu_b"]
    params["incar_overrides"].update(reversed_group["incar_overrides"])
    params["workdir"] = str(tmp_path)
    preview = vasp.vasp_input_bundle_compile(params)
    assert preview["status"] == "preview" and preview["submit_handoff"] is None
    assert "MAGMOM = 4 -4 0 0" in preview["files"]["INCAR"]["content"]
    assert preview["kpoints_plan"]["verification"]["status"] == "ok"
    mismatch = vasp.vasp_input_bundle_compile(dict(
        params, incar_overrides=parallel["incar_overrides"], write=True,
        workdir=str(tmp_path / "reject"), poscar_path=str(tmp_path / "POSCAR"),
        selective_dynamics_policy=None,
    ))
    assert mismatch["blockers"] == ["magmom_mismatch_at_zero_based_site:1"]
    assert not (tmp_path / "reject" / "INCAR").exists()
    assert params["selective_dynamics_policy"]["groups"][0]["indices"] == [0, 2]
    assert params["expected_structure_sha256"] == hashlib.sha256((tmp_path / "POSCAR").read_bytes()).hexdigest()
    soc = vasp.vasp_recommend_task_settings(dict(args, task_family="soc"))
    order = soc["recommendation"]["magnetic_order"]
    assert order["status"] == "collinear_candidate_only"
    assert all("incar_overrides" not in item for item in order["candidates"])
    for invalid in ({"indices": [0]}, {"indices": [2]}, {"indices": [4]}, {"moment_mu_b": math.inf}):
        args["magnetic_order"]["site_groups"] = [groups[0], groups[1] | invalid]
        magnetic = vasp.vasp_recommend_task_settings(args)["recommendation"]["magnetic_order"]
        assert magnetic["status"] == "unavailable" and "candidates" not in magnetic
    model(tmp_path, (2, 0, 1), 2, vacancy=True)
    assert "structure_identity_changed" in vasp.vasp_input_bundle_compile(params)["blockers"]


@pytest.mark.parametrize(("tags", "issue"), [
    ("ISPIN=2; MAGMOM=4 -4 2*0", None),
    ("ISPIN=2; MAGMOM=4D0 -4 0 0", None),
    ("ISPIN=2; MAGMOM=2*4 2*0", "magmom_mismatch_at_zero_based_site:1"),
    ("ISPIN=2; MAGMOM=999999999*0", "magmom_count_mismatch"),
    ("ISPIN=2", "expected_magmom_missing"),
    ("ISPIN=1; MAGMOM=4 -4 2*0", "expected_collinear_ispin2"),
    ("ISPIN=2; MAGMOM=12*0; LSORBIT=.TRUE.", "expected_collinear_ispin2"),
])
def test_collinear_readback_checks_each_selected_site(tmp_path, tags, issue):
    vasp = import_vasp_server()
    model(tmp_path, (0, 1, 2), 2)
    (tmp_path / "INCAR").write_text(tags + "\n")
    result = vasp.vasp_validate_input_set({
        "workdir": str(tmp_path), "expected_collinear_moments_mu_b": [4, -4, 0, 0],
    })
    assert result["input_settings"]["collinear_seed_matches"] == (issue is None)
    if issue:
        assert issue in result["problems"]


def test_physical_model_skill_examples_over_stdio(tmp_path):
    from chem_compute_vasp.modeling.adapters import snapshot_from_ase

    atoms = model(tmp_path, (1, 2, 0), 1)
    skill = "chem-vasp-real-compute-runbook"
    name = "vasp_recommend_task_settings"
    with start_mcp_server("vasp") as process:
        initialize_mcp(process)
        args = skill_example(skill, name, case="wire_c")["arguments"]
        rec = call_mcp_tool(process, name, dict(args, workdir=str(tmp_path)), 4)
        plan = rec["recommendation"]["kpoints"]["plan_arguments"]
        actual = call_mcp_tool(process, "vasp_kpoints_plan", plan, 5)
        assert actual["status"] == "ok" and actual["mesh"][:2] == [1, 1]
        check = skill_example(skill, "vasp_task_family_check", case="fixed_force_series")["arguments"]
        check["modeling_request"].update(
            source_structure=snapshot_from_ase(atoms, structure_id="axis").model_dump(mode="json"),
            values=rec["recommendation"]["kpoints"]["convergence_meshes"],
        )
        ready = call_mcp_tool(process, "vasp_task_family_check", dict(check, workdir=str(tmp_path)), 7)
        assert ready["status"] == "ok"
        assert [p["input_bundle_arguments"]["kpoints"] for p in ready["points"]] == check["modeling_request"]["values"]
        model(tmp_path, (2, 0, 1), 2)
        args = skill_example(skill, name, case="oxide_sites")["arguments"]
        rec = call_mcp_tool(process, name, dict(args, workdir=str(tmp_path)), 6)
        assert rec["recommendation"]["magnetic_order"]["candidates"][1]["moments_mu_b"] == [4, -4, 0, 0]


def test_remote_preview_binds_bytes_without_reusing_snapshot_path(tmp_path, monkeypatch):
    vasp = import_vasp_server()
    from servers import vasp_campaign_paths

    model(tmp_path, (1, 2, 0), 1)
    selected = tmp_path / "other.vasp"
    (tmp_path / "POSCAR").rename(selected)

    def snapshot(**kw):
        assert kw["structure_name"] == selected.name
        return {"status": "ok", "local_workdir": str(tmp_path)}

    monkeypatch.setattr(vasp_campaign_paths, "snapshot_remote_single_vasp_workdir", snapshot)
    result = vasp.vasp_recommend_task_settings({
        "workdir": "/scratch/input", "target": "test-cluster", "backend": "remote",
        "task_family": "relax", "periodic_boundary_flags": [False, False, True],
        "structure_path": selected.name,
    })
    plan = result["application_plan"]["preview_parameters"]
    assert result["structure_path"] == "/scratch/input/other.vasp"
    assert plan["expected_structure_sha256"] == hashlib.sha256(selected.read_bytes()).hexdigest()
    assert "poscar_path" not in plan and "workdir" not in plan and plan["write"] is False


def test_general_recommendation_preserves_axis_order_and_spacing(tmp_path):
    model(tmp_path, (1, 2, 0), 1)
    tool = "chem_compute_recommend_engine_settings"
    req = skill_example("chem-vasp-real-compute-runbook", tool, case="wire_c")
    req["workdir"] = str(tmp_path)
    args = {k: v for k, v in req.items() if k != "engine"}
    with start_mcp_server("compute") as process:
        initialize_mcp(process)
        direct = call_mcp_tool(process, "chem_compute_call_tool", {
            "server": "vasp", "tool": "vasp_recommend_task_settings", "arguments": args,
        }, 7)["result"]
        routed = call_mcp_tool(process, tool, req, 8)
        assert routed["recommendation_result"]["recommendation"] == direct["recommendation"]
        for result in (direct, routed["recommendation_result"]):
            plan = result["application_plan"]["preview_parameters"]
            assert plan["poscar_path"] == str(tmp_path / "POSCAR")
            assert plan["expected_structure_sha256"] == result["structure_sha256"]
        mesh = direct["recommendation"]["kpoints"]["mesh"]
        assert mesh[:2] == [1, 1] and mesh[2] > 1


def test_preflight_to_compiler_preserves_explicit_physical_checks(tmp_path):
    from _mcp_router_helpers import load_mcp_module

    read = load_mcp_module("mcp_vasp_input_intent")._read_preparation_intent
    options = {"kpoints_strategy": "wire-1d", "kpoints": [1, 1, 11],
               "shift": [0, 0, .5], "periodic_boundary_flags": [False, False, True],
               "expected_collinear_moments_mu_b": [4, -4, 0, 0]}
    workdir = tmp_path / "03_计算" / "wire_01"
    workdir.mkdir(parents=True)
    intent, error = read(
        {"preflight_arguments": options}, project_root=tmp_path, workdir=workdir, backend="local",
    )
    assert error is None
    assert intent.input_bundle_arguments == options
    domain = {"periodic_boundary_flags": [True, True, False]}
    check, error = read({"preflight_arguments": domain}, project_root=tmp_path,
                        workdir=workdir, backend="local")
    assert error is None and check.input_bundle_arguments == {}
    conflicting, error = read(
        {"input_bundle_arguments": options, "preflight_arguments": domain},
        project_root=tmp_path, workdir=workdir, backend="local",
    )
    assert conflicting is None and error[0]["blockers"] == ["vasp_compiler_preflight_conflict"]
    assert error[0]["conflicting_field"] == "periodic_boundary_flags"


def test_explicit_receipt_binds_physical_boundary_without_changing_3d_bytes():
    from chem_compute_vasp import (
        restore_explicit_vasp_input_bundle,
        vasp_explicit_input_receipt_sha256,
    )

    fixture = runpy.run_path(str(
        Path(__file__).parents[3] / "packages/chem_compute_vasp/tests/test_explicit_input_rendering.py"
    ))
    payload = fixture["explicit_payload"]()
    bulk = fixture["render"](payload)
    payload["canonical_structure"]["periodic_boundary_flags"] = [True, True, False]
    slab = fixture["render"](payload)
    assert slab.rendered_files == bulk.rendered_files
    digest = vasp_explicit_input_receipt_sha256(slab)
    assert digest != vasp_explicit_input_receipt_sha256(bulk)
    saved = slab.model_dump(mode="json")
    assert restore_explicit_vasp_input_bundle(saved, expected_sha256=digest) == slab
    saved["request"]["canonical_structure"]["periodic_boundary_flags"][2] = True
    with pytest.raises(ValueError):
        restore_explicit_vasp_input_bundle(saved, expected_sha256=digest)
    for flags in (None, [True, True, "false"], [True, False, False], [False] * 3):
        payload["canonical_structure"]["periodic_boundary_flags"] = flags
        with pytest.raises(ValueError, match=r"periodic|vacuum_axis"):
            fixture["render"](payload)
    payload["kpoints"]["mesh"] = [1, 1, 1]
    assert fixture["render"](payload).request.canonical_structure.periodic_boundary_flags == (False,) * 3
    payload["kpoints"]["shift"] = [0, .5, 0]
    with pytest.raises(ValueError, match="vacuum_axis_b"):
        fixture["render"](payload)


@pytest.mark.parametrize(("height", "bottom"), [(20, 1), (-20, 2)])
def test_legacy_cartesian_normal_unwraps_layers_and_keeps_explicit_flags(tmp_path, height, bottom):
    vasp = import_vasp_server()
    source = tmp_path / "POSCAR"
    args = {"workdir": str(tmp_path), "task_family": "adsorption", "surface_axis": "x"}
    header = f"support\n1\n{height} 1 0\n0 3 0\n0 0 3\nSi H\n2 1\n"
    source.write_text(header + "Direct\n.95 0 0\n.05 .5 .5\n.15 .5 .5\n")
    unknown = vasp.vasp_recommend_task_settings(args)
    assert "identify_support_before_fixing_adsorption_layers" in unknown["warnings"]
    assert unknown["recommendation"]["selective_dynamics"]["fixed_atom_indices"] == []
    args["adsorbate_indices"] = [3]
    result = vasp.vasp_recommend_task_settings(args)
    assert result["recommendation"]["selective_dynamics"]["fixed_atom_indices"] == [bottom]
    assert result["application_plan"]["preview_parameters"] is None

    source.write_text(header + "Selective dynamics\nDirect\n.95 0 0 F F F\n.95 .5 .5 F F F\n.05 .5 .5 T T T\n")
    explicit = vasp.vasp_recommend_task_settings(args)["recommendation"]["selective_dynamics"]
    assert explicit["strategy"] == "preserve_existing"
    assert explicit["fixed_atom_indices"] == [1, 2] and explicit["mobile_atom_indices"] == [3]
