import pytest
from chem_compute_vasp.text_output import stream_outcar_summary


def frame(step, force, converged=True):
    result = "because EDIFF is reached" if converged else "EDIFF was not reached (unconverged)"
    return f"""Iteration {step}( 1)
 free energy TOTEN = -1.2 eV
 Iteration {step}( 2)
 free energy TOTEN = -1.5 eV
 aborting loop {result}
 POSITION    TOTAL-FORCE
 ----
 0 0 0 9 0 0
 0 0 1 0 0 {force}
 ----
 free energy TOTEN = -1.5 eV
 LOOP+: cpu time 1.0: real time 2.0
"""


def test_scf_and_force_trends_stop_at_missing_step(tmp_path):
    path = tmp_path / "OUTCAR"
    path.write_text("NELM = 2\n" + frame(1, .4, False) + frame(3, .2, False) + frame(4, .1))
    segment = stream_outcar_summary(path, health_options={})["trajectory_health"]["segments"][-1]
    assert segment["frames"][1].get("energy_change_ev") is None
    assert segment["frames"][1]["repeated_geometry"] is False
    assert segment["frames"][2]["energy_change_ev"] == 0
    scf = segment["scf_history"]
    assert scf["longest_failed_streak"] == 1 and scf["trailing_failed_streak"] == 0
    assert scf["latest_status"] == "recovered"
    assert scf["windows"]["5"]["observed"] == 2
    assert scf["windows"]["5"]["converged_fraction"] == .5


def test_periodic_bond_excursions_recovery_and_spin_are_observations(tmp_path):
    path = tmp_path / "OUTCAR"
    def step(i, z, moment):
        return frame(i, .5, i != 2).replace("0 0 1 0 0", f"0 0 {z} 0 0").replace(
            " POSITION", f" magnetization (x)\n 1 0.0\n 2 {moment}\n POSITION"
        )
    path.write_text("direct lattice vectors reciprocal lattice vectors\n5 0 0\n0 5 0\n0 0 5\n"
                    + step(1, 4, .5) + step(2, 2, -.5) + step(3, .9, -.4) + step(5, 2, .3))
    rules = [{"i_1based": 1, "j_1based": 2, "min_ang": .8, "max_ang": 1.2}]
    options = {"bonds": rules, "adsorbate_indices_1based": [2]}
    segment = stream_outcar_summary(path, health_options=options)["trajectory_health"]["segments"][0]
    bond = segment["bond_history"][0]
    assert segment["frames"][0]["bond_distances_ang"] == pytest.approx([1.])
    assert bond["outside_frames"] == 2 and bond["first_outside_iteration"] == 2
    assert bond["returns_inside"] == 1 and bond["last_outside"] is True
    assert segment["sign_changes_with_scf_failure"] == segment["projected_x_sign_change_frames"] == 1
    assert segment["frames"][-1]["max_displacement_ang"] is None
    path.write_text(step(1, 4, .5))
    segment = stream_outcar_summary(path, health_options=options)["trajectory_health"]["segments"][0]
    assert segment["bond_history"][0]["last_outside"] is None
    for invalid in ({"i_1based": True}, {"min_ang": 4}, {"j_1based": 3}):
        with pytest.raises(ValueError):
            stream_outcar_summary(path, health_options={"bonds": [{**rules[0], **invalid}]})


def test_electronic_and_ionic_evidence_are_bound_to_complete_frames(tmp_path):
    (tmp_path / "POSCAR").write_text(
        "CuH\n1\n5 0 0\n0 5 0\n0 0 5\nCu H\n1 1\nSelective dynamics\nDirect\n0 0 0 F F F\n0 0 .2 T T T\n"
    )
    path = tmp_path / "OUTCAR"
    path.write_text(
        "NELM = 2\nEDIFFG = -0.03\n"
        + "".join(frame(i, 0.024844, i > 3) for i in range(1, 6))
        + "Iteration 6( 1)\nTOTAL-FORCE\n---\n0 0 0 1 2 3\n"
    )
    h = stream_outcar_summary(
        path, 128, health_options={"adsorbate_indices_1based": [2], "surface_normal": [0, 0, 2]}
    )["trajectory_health"]
    assert h["complete_steps"] == 5
    assert not h["latest_frame_confirmed"]
    segment = h["segments"][0]
    assert segment["nonconverged_fraction"] == 0.6
    assert segment["nelm_contact_fraction"] == 1
    assert segment["total_scf_iterations"] == 10
    assert segment["frames"][-1]["scf_converged"]
    assert segment["frames"][0]["adsorbate_normal_force_ev_per_ang"] == pytest.approx(0.024844)
    assert segment["frames"][0]["fixed_raw_max_ev_per_ang"] == 9
    assert segment["frames"][-1]["active_max_force_ev_per_ang"] == pytest.approx(0.024844)
    assert segment["first_windows"]["10"] is None


@pytest.mark.parametrize("converged,element", [(True, "Cu"), (False, "Cu"), (True, "Ag")])
def test_force_reference_never_substitutes_a_later_step(tmp_path, converged, element):
    (tmp_path / "POSCAR").write_text(
        "CuH\n1\n5 0 0\n0 5 0\n0 0 5\nCu H\n1 1\nSelective dynamics\nDirect\n0 0 0 F F F\n0 0 .2 T T T\n"
    )
    path = tmp_path / "OUTCAR"
    path.write_text(
        f"VRHFIN ={element}: d\n VRHFIN =H: s\n ions per type = 1 1\n"
        "direct lattice vectors     reciprocal lattice vectors\n"
        "5 0 0 .2 0 0\n0 5 0 0 .2 0\n0 0 5 0 0 .2\n"
        + frame(1, -1.25, converged)
        + frame(2, 0.02).replace("0 0 1 0 0", "0 0 1.25 0 0")
    )
    assert "first_force_reference" not in stream_outcar_summary(path, health_options={})["trajectory_health"]
    h = stream_outcar_summary(path, 128, health_options={"include_force_reference": True})["trajectory_health"]
    ref = h["first_force_reference"]
    if not converged or element != "Cu":
        assert h["last_converged_geometry"] is None
        assert ref is None
        return
    assert ref["geometry"]["positions_angstrom"][1][2] == 1
    assert h["last_converged_geometry"]["step"] == 2
    assert h["last_converged_geometry"]["positions_ang"][1][2] == 1.25
    assert ref["geometry"]["species"] == ["Cu", "H"]
    assert ref["force_basis"] == "raw"
    assert ref["forces_ev_per_angstrom"][1][2] == -1.25
    assert ref["forces_ev_per_angstrom"][0][0] == 9
    assert not any(ref["active_mask"][0])


def test_health_groups_share_projected_force_and_preserve_lattice_gaps(tmp_path):
    from chem_compute_vasp.diagnostic_trends import summarize_output_trends

    (tmp_path / "POSCAR").write_text(
        "CuH\n1\n5 0 5\n0 5 0\n0 0 5\nCu H\n1 1\nSelective dynamics\nDirect\n0 0 0 F F F\n0 0 .2 T F F\n"
    )
    path = tmp_path / "OUTCAR"
    options = {"adsorbate_indices_1based": [2]}
    first = frame(1, 0.04)
    path.write_text(first)
    result = stream_outcar_summary(path, 128, health_options=options)
    row = result["trajectory_health"]["segments"][0]["frames"][0]
    assert row["adsorbate_active_max_ev_per_ang"] == pytest.approx(0.04 / 2**0.5)
    assert row["adsorbate_active_max_ev_per_ang"] == row["active_max_force_ev_per_ang"]
    path.write_text(first + "direct lattice vectors reciprocal lattice vectors\n1 0 0\n" + frame(2, 0.01))
    result = stream_outcar_summary(path, 128, health_options=options)
    assert result["active_max_force_ev_per_ang"] is None
    assert result["trajectory_health"]["segments"][0]["frames"][1]["adsorbate_active_max_ev_per_ang"] is None
    assert summarize_output_trends(result, {})["force_trend"] is None


@pytest.mark.parametrize("cell,z,matched", [(5, 1.2, True), (5, 0.3, False), (6, 0.2, False)])
def test_first_force_reference_requires_original_geometry_even_for_same_species(
    tmp_path, cell, z, matched
):
    (tmp_path / "POSCAR").write_text(
        f"CuH\n1\n{cell} 0 0\n0 5 0\n0 0 5\nCu H\n1 1\n"
        f"Selective dynamics\nDirect\n0 0 0 F F F\n0 0 {z} T T T\n"
    )
    path = tmp_path / "OUTCAR"
    path.write_text(
        "VRHFIN =Cu: d\n VRHFIN =H: s\n ions per type = 1 1\n"
        "direct lattice vectors     reciprocal lattice vectors\n"
        "5 0 0 .2 0 0\n0 5 0 0 .2 0\n0 0 5 0 0 .2\n"
        + frame(1, -1.25)
    )
    h = stream_outcar_summary(path, health_options={"include_force_reference": True})["trajectory_health"]
    assert h["complete_steps"] == 1
    assert (h["first_force_reference"] is not None) == matched


def test_restarts_and_oscillation(tmp_path):
    path = tmp_path / "OUTCAR"
    path.write_text(
        "".join(frame(i, 10 + i % 2) for i in range(1, 16)) + "IBRION = 1\n" + frame(1, 1)
    )
    segments = stream_outcar_summary(path, 128, health_options={})["trajectory_health"]["segments"]
    assert len(segments) == 2
    assert segments[0]["turning_fraction"] == 1
    assert segments[1]["turning_fraction"] is None
    assert segments[1]["first_windows"]["5"] is None


@pytest.mark.parametrize("boundary", ["", "POTIM = 0.25\n", "vasp.6.4.1\n", "skip"])
def test_recent_oscillation_uses_the_same_parameter_segment_as_monitor(tmp_path, boundary):
    from chem_compute_vasp.diagnostic_trends import summarize_output_trends

    path = tmp_path / "OUTCAR"
    values = (0.6, 0.4, 0.3, 0.2, 0.3, 0.2, 0.3)
    text = "POTIM = 0.5\n" + "".join(
        (boundary if i == 5 and boundary != "skip" else "")
        + frame(i + int(i >= 5 and boundary == "skip"), v).replace("0 0 0 9", "0 0 0 0")
        for i, v in enumerate(values, 1)
    )
    path.write_text(text)
    for options in ({}, None):
        metrics = stream_outcar_summary(path, 128, health_options=options)
        trend = summarize_output_trends(metrics, None)["force_trend"]
        assert trend["window_steps"] == (3 if boundary else 7)
        assert trend["alternating_last_five"] is (None if boundary else True)
        if options is not None:
            segment = metrics["trajectory_health"]["segments"][-1]
            assert (segment["review"] == "check_scf_optimizer_geometry_and_spin") == (not boundary)
            if boundary:
                assert segment["first_windows"]["5"] is None


def test_grid_and_shift_observed_in_outcar(tmp_path):
    path = tmp_path / "OUTCAR"
    path.write_text(
        "generate k-points for: 3 3 1\n k-points in reciprocal lattice and weights:\n 0.33333333 0 0 1\n\n"
    )
    for mesh, shift, status in (
        ("3 3 1", "0 0 0", "consistent"),
        ("3 3 1", "0.5 0 0", "mismatch"),
        ("1 1 1", "0 0 0", "mismatch"),
    ):
        (tmp_path / "KPOINTS").write_text(f"mesh\n0\nGamma\n{mesh}\n{shift}\n")
        result = stream_outcar_summary(path, health_options={})["trajectory_health"]
        assert result["kpoints"]["status"] == status


def test_fixed_geometry_spin_seeds_and_mixed_control(tmp_path):
    from chem_compute_vasp.magnetic_seeds import compare_spin_seeds, element_table_magmom

    assert len(element_table_magmom(["Cr"], [64])["moments_mu_b"]) == 64
    dirs = [tmp_path / "a", tmp_path / "b"]
    for i, d in enumerate(dirs):
        d.mkdir()
        (d / "INCAR").write_text(f"ISPIN = 2\nNSW = 0\nMAGMOM = {i} -1\n")
        (d / "KPOINTS").write_text("mesh\n0\nGamma\n1 1 1\n0 0 0\n")
        (d / "POTCAR").write_text("synthetic")
        (d / "POSCAR").write_text(
            "Ni H\n1\n5 0 0\n0 5 0\n0 0 5\nNi H\n1 1\nCartesian\n0 0 0\n0 0 1\n"
        )
        (d / "OUTCAR").write_text(
            "Iteration 1( 1)\nnumber of electron 2 magnetization 0.0\n"
            "aborting loop because EDIFF is reached\nmagnetization (x)\n1 0.5\n2 -0.5\n---\n"
            "TOTAL-FORCE\n---\n0 0 0 0 0 0\n0 0 1 0 0 0\n---\n"
            f"energy(sigma->0) = {-2 + i * 0.001}\nGeneral timing and accounting informations\n"
        )
    result = compare_spin_seeds(dirs, [2], 0.002)
    assert result["status"] == "compared", result
    assert result["runs"][0]["cell_moment_mu_b"] == 0
    assert result["runs"][0]["fragment_moment_mu_b"] == -0.5
    assert result["runs"][1]["near_degenerate"]
    (dirs[1] / "INCAR").write_text("ISPIN=2\nMAGMOM=1 -1\nALGO=Normal\n")
    assert compare_spin_seeds(dirs, [2], 0.002)["status"] == "not_evaluated"
    for i, directory in enumerate(dirs):
        (directory / "POTCAR").unlink()
        (directory / "INCAR").write_text(f"ISPIN=2\nNSW=0\nMAGMOM={i} -1\nNCORE={8 + 5 * i}\n")
        path = directory / "OUTCAR"
        path.write_text(f"running {64 + 40 * i} mpi-ranks\n" + path.read_text())
    mixed = compare_spin_seeds(dirs, [2], 0.002)
    assert mixed["differences_in_run_order"] == {
        "INCAR.NCORE": [8, 13],
        "execution.mpi_ranks": [64, 104],
    }
    assert mixed["runs"][0]["unavailable_inputs"] == ["POTCAR"]
    assert mixed["runs"][1]["delta_energy_ev"] is None


def test_truncated_table_also_consumes_its_electronic_iteration(tmp_path):
    path = tmp_path / "OUTCAR"
    partial = frame(1, .3).partition(" 0 0 1 0 0")[0]
    orphan = " POSITION" + frame(2, .01).partition(" POSITION")[2]
    path.write_text("NIONS = 2\n" + partial + orphan)
    summary = stream_outcar_summary(path, 128, capture_relaxation_step=True, health_options={})
    final = summary["final_ionic_step"]
    assert final["force_table_complete"] and not final["force_table_is_final"]
    assert final["ionic_iteration"] is None and not final["cell_from_force_iteration"]
    health = summary["trajectory_health"]
    assert health["complete_steps"] == 1 and health["endpoint_scf_converged"] is None
    assert health["segments"][0]["frames"][0]["scf_energy_range_ev"] is None

    path.write_text(path.read_text() + frame(3, .02))
    health = stream_outcar_summary(path, 128, health_options={})["trajectory_health"]
    assert health["complete_steps"] == 2 and health["endpoint_scf_converged"] is True
    assert health["last_scf_converged_iteration"] == 3


def test_total_cell_spin_is_not_the_local_x_projection(tmp_path):
    path = tmp_path / "OUTCAR"
    path.write_text("LSORBIT = T\n" + "".join(
        frame(i, .04).replace(
            " POSITION",
            f" number of electron 28 magnetization {spin}\n magnetization (x)\n 1 0\n 2 -0.2\n POSITION",
        )
        for i, spin in enumerate(("0 3 -4", "0 3", "1 0 *****"), 1)
    ))
    options = {"adsorbate_indices_1based": [2]}
    rows = stream_outcar_summary(path, 128, health_options=options)["trajectory_health"]["segments"][0]["frames"]
    assert [row["cell_magnetization_mu_b"] for row in rows] == [5.0, None, None]
    assert all(row["adsorbate_projected_x_mu_b"] == -.2 for row in rows)


def test_substrate_translation_and_residual_restart_at_optimizer_cell_and_step_boundary(tmp_path):
    cell = "direct lattice vectors reciprocal lattice vectors\n5 0 0\n0 5 0\n0 0 5\n"
    (tmp_path / "POSCAR").write_text(
        "Cu2H\n1\n5 0 0\n0 5 0\n0 0 5\nCu H\n2 1\nSelective dynamics\nCartesian\n"
        "0 0 0 F F F\n4.9 2 0 T T T\n0 0 1 T T T\n"
    )

    def step(n, x, z):
        return frame(n, .04).replace("0 0 1 0 0", f"{x} 2 0 0 0 .1\n 0 0 {z} 0 0")

    path = tmp_path / "OUTCAR"
    path.write_text(
        "IBRION = 2\n" + cell + step(1, 4.9, 1) + step(2, .1, 1.1) + step(3, .3, 1.2)
        + "IBRION = 1\n" + step(4, .5, 1.3) + step(5, .7, 1.4)
        + step(7, .9, 1.5) + cell.replace("5 0 0", "6 0 0") + step(8, 1, 1.6)
    )
    options = {"adsorbate_indices_1based": [3], "surface_normal": [0, 0, 2]}
    a, b = stream_outcar_summary(path, 128, health_options=options)["trajectory_health"]["segments"]
    last = a["frames"][-1]
    assert last["fixed_raw_max_ev_per_ang"] == 9
    assert last["substrate_active_max_ev_per_ang"] == .1
    data = last["substrate_motion"]
    assert data["from_step"] == 1 and data["fixed_max_displacement_ang"] == 0
    assert data["translation_ang"] == pytest.approx([.2, 0, 0])
    assert data["residual_max_ang"] == pytest.approx(.2)
    assert data["adsorbate_relative_translation_ang"] == pytest.approx([-.2, 0, .2])
    assert data["adsorbate_relative_normal_ang"] == pytest.approx(.2)
    assert b["frames"][1]["substrate_motion"]["from_step"] == 4
    assert all("substrate_motion" not in b["frames"][i] for i in (0, 2, 3))


def test_nearest_other_is_geometry_not_a_bond_or_scf_filter(tmp_path):
    path = tmp_path / "OUTCAR"
    cell = "direct lattice vectors reciprocal lattice vectors\n6 0 0\n0 6 0\n0 0 18\n"

    def step(i, x, z):
        return frame(i, .1 * i, i != 4).replace("0 0 1 0 0", f"2 0 0 0 0 0\n {x} 0 {z} 0 0")

    path.write_text(cell + step(1, 6, 1) + step(2, 1, 1) + step(3, 2, 1)
                    + step(4, 2, 6) + step(5, 0, 1) + step(6, 0, 1).split("POSITION")[0] + "POSITION TOTAL-FORCE\n")
    health = stream_outcar_summary(path, health_options={"adsorbate_indices_1based": [3]})["trajectory_health"]
    assert not health["latest_frame_confirmed"]
    rows = health["segments"][0]["frames"]
    nearest = [row["adsorbate_nearest_other"] for row in rows]
    assert [item["distance_ang"] for item in nearest] == pytest.approx([1, 2**.5, 1, 6, 1])
    assert [[p["other_1based"] for p in item["pairs"]] for item in nearest] == [[1], [1, 2], [2], [2], [1]]
    assert nearest[1]["pair_count"] == 2
    assert rows[3]["scf_converged"] is False
    assert nearest[3]["pairs"][0]["adsorbate_raw_force_ev_per_ang"] == pytest.approx([0, 0, .4])
    assert rows[4]["scf_converged"] is True
