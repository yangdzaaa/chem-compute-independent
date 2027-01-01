import json

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms, FixCartesian
from ase.geometry import find_mic
from chem_compute_ml.adsorption import describe, force_metrics, trajectory, unwrap


def sample():
    atoms = Atoms(
        "Cu2NO",
        positions=[[0, 0, 0], [4.8, 0, 0], [0, 0, 2], [4.8, 0, 2]],
        cell=[[6, 0, 0], [2, 6, 0], [0, 0, 12]],
        pbc=True,
    )
    atoms.set_constraint([FixAtoms([0]), FixCartesian(1, mask=(True, False, False))])
    return atoms


policy = {
    "adsorbate_indices": [2, 3],
    "layers": [[0, 1]],
    "ranges": {"Cu-N": [0.8, 1.1], "Cu-O": [0.8, 1.1], "N-O": [0.7, 1.2]},
    "required_contacts": [[2, 0], [3, 1]],
    "axis": [2, 3],
}


def test_multidentate_periodic_contacts():
    a = sample()
    ref = describe(a, policy)
    assert ref["denticity"] == 2
    assert ref["image_min_A"] == pytest.approx(4.8)
    assert ref["tilt_deg"] == pytest.approx(90)
    a.positions[3] += a.cell[1]
    assert describe(a, policy)["contacts"] == ref["contacts"]
    a.positions[3, 2] += 2
    assert describe(a, policy)["lost_contacts"] == [[3, 1]]


def test_fragment_images_honor_nonperiodic_surface_axis():
    atoms = sample()
    atoms.set_cell([6, 3, 12])
    atoms.pbc = [True, False, False]
    atoms.positions[2], atoms.positions[3] = [1, 0.1, 2], [1, 2.9, 2]
    result = describe(atoms, dict(policy, fragments=[[2], [3]]))
    assert result["image_min_A"] == pytest.approx(6)
    assert result["fragment_clearance"]["between_min_A"] == pytest.approx(2.8)
    atoms.pbc = False
    result = describe(atoms, dict(policy, fragments=[[2], [3]]))
    assert result["fragment_clearance"]["self_image_A"] == [None, None]
    assert result["image_min_A"] is None


@pytest.mark.parametrize(
    "forces", [[[0, 0, 1], [0, 0, -1]], [[1, 0, 0], [-1, 0, 0]], [[0, 0, 0], [0, 0, 0]]]
)
def test_periodic_rigid_decomposition(forces):
    a = sample()
    f = np.array([[1, 1, 1], [1, 1, 1], *forces], float)
    m = force_metrics(a, policy, f)
    assert m["active"]["forces"][:2] == [[0, 0, 0], [0, 1, 1]]
    raw = m["raw"]
    assert raw["torque_eV"][1] == pytest.approx(-1.2 * forces[0][2])
    assert raw["residual_force"] < 1e-12 and raw["residual_torque"] < 1e-12
    assert raw["reconstruction_max"] < 1e-12
    assert raw["internal_max"] == pytest.approx(abs(forces[0][0]))
    json.dumps(m, allow_nan=False)


def test_translation_and_single():
    a = sample()
    for ids in [[2], [2, 3]]:
        m = force_metrics(a, {"adsorbate_indices": ids}, a.get_masses()[:, None] * np.ones((4, 3)))
        assert m["raw"]["internal_max"] < 1e-12


def test_partial_direct_projection_keeps_periodic_pure_couple():
    from ase.constraints import FixScaled

    atoms = sample()
    atoms.set_constraint(FixScaled(2, mask=[True, False, True]))
    assert type(describe(atoms, policy)["free_dof"]) is int
    atoms.positions[3] += atoms.cell[1]
    forces = np.array([[0, 0, 0], [0, 0, 0], [0, 3, 0], [0, -3, 0]], float)
    report = force_metrics(atoms, policy, forces)
    allowed = np.asarray(atoms.cell[1])
    projected = allowed * (forces[2] @ allowed / (allowed @ allowed))
    assert report["active"]["forces"][2] == pytest.approx(projected)
    assert report["raw"]["net"] == [0, 0, 0]
    assert report["raw"]["torque_eV"][2] == pytest.approx(3.6)
    assert report["active"]["reconstruction_max"] < 1e-12


def test_identity():
    a = sample()
    b = a.copy()
    b.positions[3, 2] += 2
    result = trajectory(a, b, policy, [])
    assert "dissociation" in result["events"][-1]["changes"]
    assert not result["retain_original_label"]


def test_scan_curvature_contact_and_budget():
    from chem_compute_ml.adsorption_scan import evaluate_scan, scan_positions

    a = sample()
    scan = {"offsets_A": [-0.1, 0, 0.1], "budget": 4}
    rows = []
    for pos, z in zip(scan_positions(a, policy, scan), scan["offsets_A"], strict=True):
        b = a.copy()
        b.positions[:] = pos
        rows.append(
            {
                "energy_ev": 2 * z * z,
                "force_metrics": {
                    "raw": {"normal": -4 * z, "parallel": [0] * 3, "torque_eV": [0] * 3}
                },
                "adsorption": describe(b, policy),
            }
        )
    result = evaluate_scan(rows, scan)
    assert result["local_minima"][0]["curvature_eV_A2"] == pytest.approx(4)
    assert result["local_minima"][0]["candidate_for_review"]
    assert result["local_minima"][0]["well_depth_eV"] is None
    assert result["repulsive_side_onset_offsets_A"] is None
    rows[1].update(scan_constraint_compatible=False, scan_fixed_fractional_shift=0.01, candidate_id="frozen")
    conflict = evaluate_scan(rows, scan)
    assert conflict["points"][1]["constraint_compatible"] is False
    assert not conflict["local_minima"][0]["candidate_for_review"]
    assert "frozen" in conflict["retain_alternatives"]
    rows[1]["scan_constraint_compatible"] = True
    rows[1]["force_metrics"]["raw"]["parallel"] = [1, 0, 0]
    review = evaluate_scan(rows, {**scan, "repulsion_eV_A": 0.2, "lateral_limit_eV_A": 0.5})
    assert review["repulsive_side_onset_offsets_A"] == pytest.approx([-0.05])
    assert not review["local_minima"][0]["candidate_for_review"]
    rows[1]["force_metrics"]["raw"]["parallel"] = [0] * 3
    assert len(result["suggested_refinement_offsets_A"]) == 1
    assert max(abs(p["force_plus_gradient_eV_A"]) for p in result["points"]) < 1e-8
    rows[1]["adsorption"]["contacts"] = []
    assert not evaluate_scan(rows, scan)["local_minima"][0]["candidate_for_review"]
    rows[0]["energy_ev"] = -1
    assert evaluate_scan(rows, scan)["minima_count"] == 0
    for row in rows:
        row["energy_ev"] = 0
        row["force_metrics"]["raw"]["normal"] = 0
    assert evaluate_scan(rows, scan)["minima_count"] == 0


def test_height_zero_plateau_separates_interval_from_boundary_minimum():
    from chem_compute_ml.adsorption_scan import evaluate_scan

    metric = describe(sample(), policy)
    rows = [
        dict(candidate_id=str(i), energy_ev=energy, adsorption=metric,
             force_metrics=dict(raw=dict(normal=force, parallel=[0, 0, 0], torque_eV=[0, 0, 0])))
        for i, (energy, force) in enumerate(zip([1, 0, 0, 1, -1], [2, 0, 0, -2, 0], strict=True))
    ]
    reviewed = evaluate_scan(rows, dict(offsets_A=[-2, -1, 0, 1, 2], budget=5))
    assert reviewed["zero_crossing_brackets_A"] == [[-1, 0]]
    assert reviewed["zero_crossings_A"] == []
    assert reviewed["boundary_candidate_ids"] == ["4"]
    assert "4" in reviewed["retain_alternatives"]


def test_tilted_scan_keeps_disjoint_minima_and_unknown_plateau():
    from chem_compute_ml.adsorption_scan import evaluate_scan, scan_positions

    a = sample()
    a.rotate(27, "y", rotate_cell=True)
    angle = np.deg2rad(27)
    normal = np.array([np.sin(angle), 0.0, np.cos(angle)])
    tangent = np.array([np.cos(angle), 0.0, -np.sin(angle)])
    local = dict(policy, normal=normal.tolist())
    heights = [-2, -1, 0, 1, 2]
    scan = dict(
        offsets_A=heights, budget=7, derivative_tolerance_eV_A=0.01,
        plateau=dict(points=2, spread_eV=0.01, max_force_eV_A=0.05),
        perturbations=[dict(z_A=0, angle_deg=5), dict(z_A=0, lateral_A=(0.03 * tangent).tolist())],
    )
    positions = scan_positions(a, local, scan)
    ids = local["adsorbate_indices"]
    assert np.asarray(positions[0])[ids] - np.asarray(positions[2])[ids] == pytest.approx(
        np.broadcast_to(-2 * normal, (len(ids), 3))
    )
    rows = []
    for index, height in enumerate([*heights, 0, 0]):
        geometry = describe(a, local)
        if index == 4:
            geometry["incomplete"] = ["contacts"]
        elif index == 5:
            geometry["incomplete"] = ["bonds"]
        elif index == 6:
            geometry.update(bonds=[], denticity=1, incomplete=[])
        rows.append(dict(
            candidate_id=str(index), energy_ev=(height**2 - 1) ** 2, adsorption=geometry,
            force_metrics=dict(normal=normal.tolist(),
                               raw=dict(normal=-4 * height * (height**2 - 1),
                                        parallel=[0.0] * 3, torque_eV=[0.0] * 3)),
        ))
    result = evaluate_scan(rows, scan)
    assert result["minimum_status"] == "multiple"
    assert {"1", "3"} <= set(result["retain_alternatives"])
    assert result["plateau"]["status"] == "unknown"
    assert result["route_counts"] == {"height": 5, "orientation": 1, "lateral": 1, "coupled": 0}
    assert result["height_interval_work_residual_eV"] == pytest.approx([3, 1, -1, -3])
    orientation, lateral = result["perturbations"]
    assert orientation["connectivity_changed"] is None and orientation["retain_for_review"]
    assert orientation["identity"]["bonds_changed"] is None
    assert lateral["identity"] == dict(
        anchor_denticity=2, candidate_denticity=1, bonds_changed=True,
        contacts_changed=False, evidence_complete=False,
    )
    assert lateral["retain_for_review"]


def test_coupled_pose_preserves_internal_geometry_and_uses_tilt_torque():
    from chem_compute_ml.adsorption_scan import evaluate_scan, scan_positions

    atoms = sample()
    scan = dict(
        offsets_A=[-0.1, 0, 0.1], budget=4,
        perturbations=[dict(z_A=0, rotation_vector_deg=[0, 30, 0], lateral_A=[0.03, 0, 0])],
    )
    positions = scan_positions(atoms, policy, scan)
    original, tilted = np.asarray(positions[1]), np.asarray(positions[3])
    assert tilted[:2] == pytest.approx(original[:2])
    assert find_mic(tilted[3] - tilted[2], atoms.cell, atoms.pbc)[1] == pytest.approx(
        find_mic(original[3] - original[2], atoms.cell, atoms.pbc)[1]
    )
    assert abs(tilted[3, 2] - tilted[2, 2]) == pytest.approx(0.6)
    rows = [
        dict(candidate_id=str(i), energy_ev=0.0, adsorption=describe(atoms, policy),
             force_metrics=dict(normal=[0, 0, 1], raw=dict(
                 normal=0, parallel=[2, 0, 0], torque_eV=[0, 3, 17],
             )))
        for i in range(4)
    ]
    point = evaluate_scan(rows, scan)["perturbations"][0]
    assert point["route"] == "coupled"
    assert point["delta_plus_trapezoid_work_eV"] == pytest.approx(0.06 + np.pi / 2)
    scan["perturbations"][0]["angle_deg"] = 10
    with pytest.raises(ValueError, match="invalid_scan_coordinate_or_unit"):
        scan_positions(atoms, policy, scan)


def test_scan_plateau_and_alternatives():
    from chem_compute_ml.adsorption_scan import evaluate_scan

    scan = dict(
        offsets_A=[-1, 0, 1, 2, 3],
        budget=6,
        plateau=dict(points=2, spread_eV=0.01, max_force_eV_A=0.05),
        perturbations=[dict(z_A=0, angle_deg=20)],
    )
    rows = []
    for i, (energy, normal) in enumerate([(1, 2), (0, 0), (1, -2), (2, 0), (2, 0), (-0.1, 0)]):
        g = describe(sample(), policy)
        if i in (3, 4):
            g.update(contacts=[], coordination=0)
        rows.append(
            dict(
                candidate_id=str(i),
                energy_ev=energy,
                adsorption=g,
                force_metrics=dict(raw=dict(normal=normal, parallel=[0] * 3, torque_eV=[0] * 3)),
            )
        )
    result = evaluate_scan(rows, scan)
    assert result["plateau"]["status"] == "supported"
    assert result["local_minima"][0]["well_depth_eV"] == 2
    assert result["retain_alternatives"] == ["5"]
    # The N-O fragment spans a boundary: the repeat length is 6 Å, but
    # the nearest self image is only 4.8 Å away. A flat tail still exists.
    crowded = evaluate_scan(rows, dict(scan, min_lateral_image_distance=5))
    assert crowded["plateau"]["status"] == "supported"
    assert not crowded["plateau"]["well_depth_qualified"]
    assert crowded["points"][1]["image_min_A"] == pytest.approx(4.8)
    assert crowded["points"][1]["force_plus_gradient_eV_A"] == 0
    assert crowded["local_minima"][0]["lateral_image_check"] == "below_limit"
    assert not crowded["local_minima"][0]["candidate_for_review"]
    assert crowded["local_minima"][0]["well_depth_eV"] is None
    assert set(crowded["retain_alternatives"]) == set("012345")
    assert crowded["perturbations"][0]["lateral_image_check"] == "below_limit"
    isolated = evaluate_scan(rows, dict(scan, min_lateral_image_distance=4.8))
    assert isolated["local_minima"][0]["well_depth_eV"] == 2
    for r in rows:
        r["force_metrics"]["normal"] = [0, 0, 1]
        r["force_metrics"]["raw"]["torque_eV"] = [0, 0, 0.1 / np.deg2rad(20)]
    alternative = evaluate_scan(rows, scan)["perturbations"][0]
    assert alternative["delta_plus_trapezoid_work_eV"] == pytest.approx(0)
    assert alternative["connectivity_changed"] is False
    rows[4]["force_metrics"]["raw"]["parallel"] = [1, 0, 0]
    assert evaluate_scan(rows, scan)["local_minima"][0]["well_depth_eV"] is None
    assert evaluate_scan(rows[:3], scan)["status"] == "incomplete_window"


def test_model_disagreement():
    from chem_compute_ml.mlip_comparison import mlip_compare_model_agreement

    rows = [
        dict(
            comparison_group="Cu",
            model=m,
            candidate_id=str(i),
            height_A=h,
            status="ok",
            geometry_sha256="same",
            constraints_sha256="same",
            energy_ev=i * h,
            forces_ev_per_angstrom=[[0, 0, 0], [0, h, 0]],
            site="top" if m != "C" else "far",
        )
        for m, h in zip("ABC", [2.35, 2.42, 3.65], strict=True)
        for i in range(2)
    ]
    result = mlip_compare_model_agreement({"result_rows": rows, "height_tolerance_A": 0.2})
    d = result["physical_agreement"][0]
    assert d["advice"] == "retain_alternatives_for_dft"
    assert d["height_span_A"] == pytest.approx(1.3)
    assert d["direction"][0]["excluded"] == 1
    split = [dict(r, geometry_sha256=r["model"] * 64) for r in rows if r["candidate_id"] == "1"]
    near = [dict(r, height_A=2.36, site="top") for r in rows if r["candidate_id"] == "0"]
    single = mlip_compare_model_agreement(dict(result_rows=split, height_tolerance_A=.2))
    assert single["status"] == "partial" and not single["comparisons"]
    diagnosis = single["physical_agreement"][0]
    assert [r["height_A"] for r in diagnosis["review_branches"]] == [2.35, 2.42, 3.65]
    assert "direction" not in diagnosis
    report = mlip_compare_model_agreement(dict(result_rows=near + split, height_tolerance_A=.2, top_k=1))
    group = report["comparisons"][0]
    assert group["consensus_top_k_candidate_ids_including_boundary_ties"] == ["0"]
    assert group["dft_review"]["candidate_ids"] == ["0", "1"]
    assert group["dft_review"]["additional_disputed_ids"] == ["1"]
    rows[0]["geometry_sha256"] = "different"
    assert (
        "direction"
        not in mlip_compare_model_agreement({"result_rows": rows})["physical_agreement"][0]
    )


def test_single_frame_model_comparison_keeps_opposing_net_normal():
    from chem_compute_ml.mlip_comparison import mlip_compare_model_agreement

    rows = [
        dict(
            comparison_group="Cu",
            model=m,
            candidate_id="one",
            status="ok",
            geometry_sha256="same",
            constraints_sha256="same",
            energy_ev=0,
            forces_ev_per_angstrom=[[0, 0, 1], [0, 0, z]],
            adsorption={"normal": [0, 0, 1], "policy": {"adsorbate_indices": [0, 1]}},
        )
        for m, z in [("A", -0.5), ("B", -1.5), ("C", -1.000001)]
    ]
    result = mlip_compare_model_agreement({"result_rows": rows, "force_floor_eV_A": 1e-5})
    assert result["status"] == "partial" and not result["comparisons"]
    d = result["physical_agreement"][0]
    assert d["direction"][0]["mean_cosine"] == 1
    assert d["net_normal_eV_A"] == pytest.approx([0.5, -0.5, -1e-6])
    assert d["agreement"]["net_normal_sign"] is False and d["net_normal_excluded"] == 1
    assert d["advice"] == "retain_alternatives_for_dft"
    rows[0]["adsorption"]["normal"] = [0, 0, -1]
    assert (
        "net_normal_eV_A"
        not in mlip_compare_model_agreement({"result_rows": rows})["physical_agreement"][0]
    )


def test_rigid_moments_against_direct_sum():
    atoms = sample()
    forces = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 2.0], [-1.0, 0.0, -2.0]])
    metrics = force_metrics(atoms, policy, forces)["raw"]
    assert metrics["torque_eV"] == pytest.approx([0, -2.4, 0])
    assert np.array(metrics["rotation"]) + np.array(metrics["translation"]) + np.array(
        metrics["internal"]
    ) == pytest.approx(forces[2:])


def test_scan_uses_one_force_energy_convention_and_retains_tied_grid_points():
    from chem_compute_ml.adsorption_scan import evaluate_scan

    geometry = describe(sample(), policy)
    rows = [
        dict(
            candidate_id=str(i), energy_ev=total, free_energy_ev=z**2, adsorption=geometry,
            force_metrics={"raw": {"normal": -2*z, "parallel": [0, 0, 0], "torque_eV": [0, 0, 0]}},
        )
        for i, (z, total) in enumerate(zip([-1, 0, 1], [1.003, 0, 0.002], strict=True))
    ]
    scan = dict(offsets_A=[-1, 0, 1], budget=3, minimum_tie_tolerance_eV=0.003)
    reviewed = evaluate_scan(rows, scan)
    assert reviewed["derivative_energy_basis"] == "calculator_free_energy"
    assert reviewed["height_interval_work_residual_eV"] == pytest.approx([0, 0])
    assert reviewed["grid_minimum_candidates"] == ["1", "2"]
    assert {"1", "2"} <= set(reviewed["retain_alternatives"])
    del rows[-1]["free_energy_ev"]
    fallback = evaluate_scan(rows, scan)
    assert fallback["derivative_energy_basis"] == "reported_energy"
    assert fallback["height_interval_work_residual_eV"] != pytest.approx([0, 0])


@pytest.mark.parametrize(
    "origin, edge",
    [
        (0.0, 0.005),
        (-1.0, -0.995),
        (-10.0, -9.995),
        (-100.0, -99.995),
        (-1e9, -999999999.995),
        (-1.199, -1.194),
        (-0.205, -0.200),
        (-1.205, -1.200),
        (-0.205, -0.205 + 0.005),
    ],
)
def test_scan_tie_cutoff_includes_only_grid_points_through_shifted_limit(origin, edge):
    from chem_compute_ml.adsorption_scan import evaluate_scan

    geometry = describe(sample(), policy)
    scan = dict(offsets_A=[-0.5, 0, 0.5, 1], budget=4, minimum_tie_tolerance_eV=0.005)
    energies = [edge, origin, origin + 0.018, origin + 0.063]
    rows = [
        dict(
            candidate_id=name, energy_ev=energy, adsorption=geometry,
            force_metrics={"raw": {"normal": -z, "parallel": [0, 0, 0], "torque_eV": [0, 0, 0]}},
        )
        for name, energy, z in zip("ABCD", energies, scan["offsets_A"], strict=True)
    ]
    report = evaluate_scan(rows, scan)
    assert report["grid_minimum_candidates"] == ["A", "B"]
    assert report["retain_alternatives"] == ["A", "B"]
    assert [point["energy_eV"] for point in report["points"]] == energies
    assert report["boundary_candidate_ids"] == []
    assert [item["index"] for item in report["local_minima"]] == [1]
    assert report["local_minima"][0]["well_depth_eV"] is None

    rows[0]["energy_ev"] = np.nextafter(max(edge, origin + 0.005), np.inf)
    assert evaluate_scan(rows, scan)["grid_minimum_candidates"] == ["B"]
    scan["minimum_tie_tolerance_eV"] = 0
    rows[0]["energy_ev"] = np.nextafter(origin, np.inf)
    assert evaluate_scan(rows, scan)["grid_minimum_candidates"] == ["B"]
    rows[0]["energy_ev"] = origin
    exact = evaluate_scan(rows, scan)
    assert exact["grid_minimum_candidates"] == ["A", "B"]
    assert exact["boundary_candidate_ids"] == ["A"]
    assert exact["local_minima"] == []


def test_scan_curvature_uses_force_consistent_energy_basis():
    from chem_compute_ml.adsorption_scan import evaluate_scan

    geometry = describe(sample(), policy)
    rows = [
        dict(
            candidate_id=str(i),
            energy_ev=2 + z**2,
            free_energy_ev=4 * z**2,
            adsorption=geometry,
            force_metrics={
                "raw": {"normal": -8 * z, "parallel": [0, 0, 0], "torque_eV": [0, 0, 0]}
            },
        )
        for i, z in enumerate((-1, 0, 1))
    ]
    result = evaluate_scan(rows, {"offsets_A": [-1, 0, 1], "budget": 3})
    assert result["derivative_energy_basis"] == "calculator_free_energy"
    assert result["local_minima"][0]["curvature_eV_A2"] == pytest.approx(8)
    assert result["height_interval_work_residual_eV"] == pytest.approx([0, 0])


def test_zero_offset_preserves_ordered_periodic_images():
    from chem_compute_ml.adsorption_scan import scan_positions

    atoms = sample()
    negative, original, positive = np.asarray(scan_positions(
        atoms, policy, {"offsets_A": [-0.1, 0, 0.1], "budget": 3},
    ))
    np.testing.assert_array_equal(original, atoms.positions)
    for frame, dz in ((negative, -0.1), (positive, 0.1)):
        assert frame[:2] == pytest.approx(original[:2])
        assert frame[2:] - original[2:] == pytest.approx(np.array([[0, 0, dz], [0, 0, dz]]))


def test_coadsorbate_plateau_rejects_opposing_fragment_forces():
    from chem_compute_ml.adsorption_scan import evaluate_scan

    atoms = sample()
    rules = dict(policy, fragments=[[2], [3]], required_contacts=[])
    bound = describe(atoms, rules)
    detached = atoms.copy()
    detached.positions[2:, 2] += 4
    far = describe(detached, rules)
    forces = [[0, 0, 0], [0, 0, 0], [0, 0, 1], [0, 0, -1]]
    metrics = force_metrics(detached, rules, forces)
    assert metrics["raw"]["net"] == [0, 0, 0]
    assert [frag["raw"]["normal"] for frag in metrics["fragments"]] == [1, -1]
    assert [frag["raw"]["torque_eV"] for frag in metrics["fragments"]] == [[0, 0, 0]] * 2
    rows = [
        dict(candidate_id=str(i), energy_ev=energy, adsorption=geometry, force_metrics=metrics)
        for i, (energy, geometry) in enumerate(zip([0, -1, 0, 0], [bound, bound, far, far], strict=True))
    ]
    scan = dict(offsets_A=[-1, 0, 1, 2], budget=4,
                plateau=dict(points=2, spread_eV=0.01, max_force_eV_A=0.1))
    report = evaluate_scan(rows, scan)
    assert report["plateau"]["checks"]["weak_net_force"]
    assert not report["plateau"]["checks"]["weak_fragment_forces"]
    assert report["plateau"]["status"] == "unsupported"


def test_joint_coadsorbate_retains_conflicting_fragments_under_net_cancellation():
    from chem_compute_ml.mlip_comparison import joint_score_agreement

    atoms = sample()
    rules = dict(policy, fragments=[[2], [3]])
    models = []
    for model, sign in (("plus", 1), ("minus", -1)):
        forces = [[0, 0, 0], [0, 0, 0], [0, 0, sign], [0, 0, -sign]]
        record = dict(candidate_id="pair", geometry_sha256="geometry", constraints_sha256="constraints",
                      energy_ev=0, adsorption=describe(atoms, rules), forces_ev_per_angstrom=forces,
                      force_metrics=force_metrics(atoms, rules, forces))
        models.append(dict(status="ok", input_sha256="fixture", weight_ref=model, records=[record]))
    result = joint_score_agreement(models, dict(dry_run=False, force_floor_eV_A=0.1))
    panel, = result["physical_agreement"]
    assert panel["agreement"]["net_normal_sign"] is None
    assert panel["fragment_force_comparison"] == "compared"
    assert all(f["active"]["opposite_normal_signs"] for f in panel["rigid_fragments"])
    assert result["opposite_normal_ids"] == ["pair"]
    models[1]["records"][0]["force_metrics"].pop("fragments")
    (drift,) = joint_score_agreement(models, dict(dry_run=False))["physical_agreement"]
    assert drift["fragment_force_comparison"] == "fragment_partition_mismatch"
    assert drift["advice"] == "retain_alternatives_for_dft"


def test_incompatible_material(monkeypatch):
    from chem_compute_ml import local_catalog

    monkeypatch.setattr(
        local_catalog,
        "read_catalog",
        lambda: {
            "models": {
                "w": {
                    "variant": "generic",
                    "model_id": "chgnet",
                    "metadata": {"implemented_species": [1]},
                }
            }
        },
    )
    with pytest.raises(ValueError, match="elements_not_supported"):
        local_catalog.select_local_model({"weight_ref": "w"}, symbols=["Pd"], pbc=[True] * 3)
    with pytest.raises(ValueError, match="charge_spin"):
        local_catalog.select_local_model(
            {"weight_ref": "w", "multiplicity": 3}, symbols=["H"], pbc=[True] * 3
        )


def test_reconstruction_and_drift():
    a = sample()
    b = a.copy()
    b.positions[:] += np.array([1.0, 0.0, 0.0])
    p = {**policy, "ranges": {**policy["ranges"], "Cu-Cu": [0.4, 0.55]}}
    assert not trajectory(a, b, p, [])["events"]
    b.positions[1, 1] += 2
    assert "possible_reconstruction" in trajectory(a, b, p, [])["events"][0]["changes"]


def test_contact_evidence_and_changed_lattice_are_separate_from_bonds():
    atoms = sample()
    bond_only = dict(policy, ranges={"N-O": [0.7, 1.2]}, required_contacts=[])
    observation = trajectory(atoms, atoms, bond_only, [])
    assert observation["retain_original_label"] and observation["endpoint_graph_matches_initial"]
    assert observation["endpoint_contact_state"] == "unknown"
    assert observation["contact_history_complete"] is False
    changed = atoms.copy()
    changed.pbc[1] = False
    with pytest.raises(ValueError, match="periodicity"):
        trajectory(atoms, changed, policy, [])
    changed = atoms.copy()
    changed.cell[0, 0] += 0.00001
    with pytest.raises(ValueError, match="cell"):
        trajectory(atoms, changed, policy, [])


def test_periodic_symmetry_does_not_merge_changed_endpoint():
    from chem_compute_ml.adsorption import equivalence

    a = sample()
    b = a.copy()
    b.positions[-1] += a.cell[0]
    c = a.copy()
    c.positions[-1, 2] += 1
    report = equivalence([a, b, c], {**policy, "symprec_A": 1e-4})
    assert report["groups"] == [[0, 1], [2]]


def test_hydroxylamine_and_proton_transfer():
    a = Atoms(
        "CuNOHHH",
        positions=[[0, 0, 0], [0, 0, 2], [1.4, 0, 2], [-0.8, 0, 2], [0, -1, 2], [1.4, 1, 2]],
        cell=[10, 10, 12],
        pbc=True,
    )
    p = {
        "adsorbate_indices": [1, 2, 3, 4, 5],
        "ranges": {"N-O": [0.7, 1.25], "H-N": [0.7, 1.2], "H-O": [0.7, 1.2], "H-H": [0.7, 1.25]},
    }
    b = a.copy()
    b.positions[[2, 5], 0] += 1.5
    health = trajectory(a, b, p, [])
    assert health["identity"] == "changed"
    assert health["events"][0]["broken"] == [[1, 2]]
    rejoined = trajectory(a, a, p, [{"positions": b.positions}])
    assert [step["changes"] for step in rejoined["events"]] == [["dissociation"], ["recombination"]]
    assert rejoined["endpoint_graph_matches_initial"]
    assert not rejoined["retain_original_label"]
    b.positions[4] = [2.9, -1, 2]
    assert "possible_proton_transfer" in trajectory(a, b, p, [])["events"][0]["changes"]


def test_mapped_multicontact_review():
    from chem_compute_ml.adsorption import compare_reference

    a = sample()
    b = a.copy()
    b.positions[3, 2] += 2
    request = {"target_indices": [1, 0, 2, 3]}
    p = {k: v for k, v in policy.items() if k != "required_contacts"}
    result = compare_reference(a[[1, 0, 2, 3]], b, p, request)
    assert result["final"]["lost_contacts"] == [[3, 1]]
    assert compare_reference(a[:2], b, p, {"clean_slab": True, "target_indices": [0, 1]})[
        "substrate_rmsd_A"
    ] == pytest.approx(0)
    with pytest.raises(ValueError, match="elements_mismatch"):
        compare_reference(a, b, p, {"target_indices": [0, 1, 3, 2]})


def test_adaptive_scan_only_visits_unscored_interior_midpoints():
    from chem_compute_ml.local_worker import _candidates

    payload = {
        "adaptive_scan": {"offsets_A": [-1.0, 0.0, 1.0], "budget": 6},
        "candidates": [{"positions": [[0, 0, z]]} for z in [-1.0, 0.0, 1.0]],
    }
    rows = []
    for c in _candidates(payload, rows):
        z = c["positions"][0][-1]
        rows.append({"energy_ev": (z - 0.22) ** 2})
    assert len(rows) == 6
    assert len(set(payload["sampled_offsets"].values())) == 6
    assert min(r["energy_ev"] for r in rows) < 0.01


def test_adaptive_flat_minimum_retains_interval_and_refines_both_shoulders():
    from chem_compute_ml.adsorption_scan import evaluate_scan
    from chem_compute_ml.local_worker import _candidates

    scan = dict(offsets_A=[-2, -1, 0, 1, 2], budget=7, adaptive=True)
    payload = dict(adaptive_scan=scan, candidates=[
        {"positions": [[0, 0, z]]} for z in scan["offsets_A"]
    ])
    geometry = describe(sample(), policy)
    rows = []
    for i, candidate in enumerate(_candidates(payload, rows)):
        z = candidate["positions"][0][-1]
        shoulder = max(abs(z) - 1, 0)
        rows.append(dict(candidate_id=str(i), energy_ev=shoulder**2, adsorption=geometry,
                         force_metrics=dict(raw=dict(normal=-2*np.sign(z)*shoulder,
                                                     parallel=[0, 0, 0], torque_eV=[0, 0, 0]))))
    offsets = payload["sampled_offsets"]
    ordered = sorted(offsets, key=offsets.get)
    assert [offsets[i] for i in ordered] == [-2, -1.5, -1, 0, 1, 1.5, 2]
    report = evaluate_scan([rows[i] for i in ordered], dict(scan, offsets_A=sorted(offsets.values())))
    assert report["local_minima"] == []
    assert report["flat_minimum_intervals"] == [
        dict(offset_interval_A=[-1, 1], candidate_ids=["1", "2", "3"], energy_eV=0)
    ]
    assert report["retain_alternatives"] == ["1", "2", "3"]


def test_surface_refinement_preserves_rigid_geometry():
    from chem_compute_ml.adsorption_scan import scan_positions
    from chem_compute_ml.local_worker import _candidates

    a = sample()
    scan = dict(
        offsets_A=[-1, 0, 1],
        adaptive=True,
        budget=8,
        surface_steps=3,
        perturbations=[dict(z_A=0, angle_deg=90), dict(z_A=0, lateral_A=[1, 0, 0])],
    )
    payload = dict(
        adaptive_scan=scan,
        rigid=dict(indices=[2, 3], normal=[0, 0, 1], masses=a.get_masses()[2:].tolist(),
                   image_shifts=(a.positions[2:] - unwrap(a, [2, 3])).tolist()),
        candidates=[dict(positions=x) for x in scan_positions(a, policy, scan)],
    )
    rows = []
    for c in _candidates(payload, rows):
        x = np.array(c["positions"])
        assert find_mic(x[2] - x[3], a.cell, a.pbc)[1] == pytest.approx(1.2)
        if len(rows) == 5:
            expected = scan_positions(a, policy, dict(
                offsets_A=[-1, 0, 1], budget=4,
                perturbations=[dict(z_A=0, angle_deg=45)],
            ))[-1]
            assert x == pytest.approx(np.asarray(expected))
        rows.append(dict(energy_ev=float(x[2, 0])))
    assert len(rows) == 8
    assert payload["refined"][0]["angle_deg"] == 45
    assert payload["refined"][1]["lateral_A"] == [0.5, 0, 0]
    with pytest.raises(ValueError, match="surface"):
        scan_positions(a, policy, dict(scan, surface_steps=4))


def test_fragment_clearance_and_fit_split():
    from chem_compute_ml.adsorption import fit_recheck

    a = sample()
    p = {**policy, "fragments": [[2], [3]], "symprec_A": 1e-6}
    result = describe(a, p)
    assert result["coverage_per_A2"] == pytest.approx(2 / 36)
    assert result["fragment_clearance"]["between_min_A"] == pytest.approx(1.2)
    assert result["image_min_A"] == pytest.approx(6)
    x = a.positions[2:]
    candidates = [
        {
            "candidate_id": str(i),
            "rigid_A": x + i * a.cell[0],
            "fitted_A": x + i * np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.1]]),
        }
        for i in range(2)
    ]
    split = fit_recheck(a, p, candidates)
    assert split["retain_split_groups"] == [["0", "1"]]
    assert split["post_fit_duplicates"] == 0


def test_coadsorption_expansion_checks_coverage_and_budget():
    from chem_compute_ml.adsorption_packing import search_cell

    slab = Atoms("Cu2", positions=[[0, 0, 0], [1, 0, 0]], cell=[2, 4, 10], pbc=True)
    fragments = [Atoms("OH", positions=[[0, 0, 0], [0, 0, 1]])] * 2
    policy = {
        "site_depth_A": 0.1,
        "budget": 12,
        "seed": 343,
        "axes": [[0, 1], [0, 1]],
        "heights_A": [2, 2],
        "tilt_deg": 0,
        "minimum_A": {"fragment": 0.8, "image": 2.1, "surface": 1.9, "vacuum": 3},
    }
    primary, none = search_cell(slab, fragments, policy)
    assert primary["failure_counts"]["image"] == 12 and none is None
    assert primary["sample_budget_exhausted"] and not primary["accepted"]
    expanded, fit = search_cell(slab.repeat((2, 1, 1)), fragments, policy)
    assert expanded["accepted"] and len(fit) == 8
    assert expanded["coverage_per_A2"] == primary["coverage_per_A2"] / 2
    assert expanded["best"]["image"] == pytest.approx(4)
