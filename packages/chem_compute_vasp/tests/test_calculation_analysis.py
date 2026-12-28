from pathlib import Path

import pytest
from chem_compute_vasp.calculation_analysis import (
    assess_directory,
    compare_geometry_text,
    free_energy_components,
    render_incar_stage,
)
from chem_compute_vasp.model_identity import bind_model_identity, normalize_model_identity_spec


def structure(h=1.0, support=0.0):
    return (
        "OH\n1\n10 0 0\n0 10 0\n0 0 10\nO H\n1 1\nSelective dynamics\nCartesian\n"
        f"{support} 0 0 F F F\n{h} 0 0 T T T\n"
    )


@pytest.mark.parametrize(("group", "key", "bad"), [
    ("bonds", "i_1based", True), ("bonds", "j_1based", 2.5), ("bonds", "max_ang", "inf"),
    ("bonds", "min_ang", -1), ("hydrogen_owners", "max_ang", "NaN"),
    ("hydrogen_owners", "owner_1based", True),
])
def test_geometry_checks_do_not_coerce_invalid_bounds_or_atom_identity(group, key, bad):
    profile = spec()
    profile[group][0][key] = bad
    with pytest.raises(ValueError, match=r"(atom_index|owner_index|distance_range)_invalid"):
        compare_geometry_text(structure(), structure(), profile)


def spec():
    return {
        "method_profile": "test-local",
        "method_version": "1",
        "force_threshold_ev_per_ang": 0.05,
        "bonds": [{"i_1based": 1, "j_1based": 2, "min_ang": 0.8, "max_ang": 1.2}],
        "hydrogen_owners": [{"h_1based": 2, "owner_1based": 1, "max_ang": 1.2}],
        "small_imaginary_policy": "reject",
        "small_imaginary_threshold_cm1": 20,
        "temperature_k": 298.15,
    }


def test_declared_surface_identity_tracks_model_profile_and_prepared_inputs():
    declaration = {
        "adsorbate_name": "4-methylpyridine",
        "coverage_monolayers": 0.3,
        "slab_layers": 6,
        "fixed_bottom_layers": 4,
        "lattice_angstrom": [[10, 0, 0], [0, 10, 0], [0, 0, 24]],
        "vacuum_angstrom": 15,
    }
    declared_spec = {**spec(), "model_identity": declaration}
    inputs = {name: {"sha256": digit * 64} for name, digit in zip(
        ("POSCAR", "INCAR", "KPOINTS", "POTCAR"), "abcd", strict=True
    )}
    original = bind_model_identity(declared_spec, inputs)
    assert original["input_sha256"] == {name: entry["sha256"] for name, entry in inputs.items()}
    assert original["fixed_bottom_layers"] == 4
    assert bind_model_identity(declared_spec, dict(reversed(list(inputs.items())))) == original
    assert bind_model_identity(spec(), {}) is None

    different_kpoints = {**inputs, "KPOINTS": {"sha256": "e" * 64}}
    assert bind_model_identity(declared_spec, different_kpoints)["model_sha256"] != original["model_sha256"]
    assert bind_model_identity({**declared_spec, "method_version": "2"}, inputs)["model_sha256"] != original["model_sha256"]
    with pytest.raises(ValueError, match="vasp_model_identity_input_hashes_missing"):
        bind_model_identity(declared_spec, {"POSCAR": inputs["POSCAR"]})
    with pytest.raises(ValueError, match="vasp_model_identity_declaration_invalid"):
        normalize_model_identity_spec({**declared_spec, "model_identity": {**declaration, "fixed_bottom_layers": 7}})


def outcar(*, cycles=1, imaginary=False, unconverged=False):
    lines = []
    for index in range(cycles):
        lines += [f"Iteration {index + 1}( 1)"]
        if not unconverged:
            lines += ["aborting loop because EDIFF is reached"]
    lines += [
        "TOTAL-FORCE (eV/Angst)",
        "---",
        "0 0 0 .8 0 0",
        "1 0 0 .04 0 0",
        "",
        "FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)",
        "free energy TOTEN = -11.0 eV",
        "energy(sigma->0) = -10.5",
        "reached required accuracy",
    ]
    if cycles > 1:
        for index in range(1, 4):
            label = "f/i" if imaginary and index == 1 else "f"
            lines += [f"{index} {label} = 1 THz 6 2PiTHz 10 cm-1 1.24 meV"]
    return "\n".join([*lines, "General timing and accounting informations", ""])


def directory(tmp_path, **kwargs):
    for name in ("POSCAR", "CONTCAR"):
        (tmp_path / name).write_text(structure())
    (tmp_path / "INCAR").write_text("IBRION = 5\nNFREE = 2\n")
    (tmp_path / "OUTCAR").write_text(outcar(**kwargs))
    return tmp_path


def test_endpoint_alignment_uses_only_mapped_stable_slab(tmp_path):
    from chem_compute_vasp.calculation_analysis import align_endpoint

    # Two Cu atoms straddle the minimum-image branch cut at half the a vector.
    header = "slab\n1\n10 0 0\n3 9 0\n0 0 20\nCu O\n2 1\nCartesian\n"
    final = header + "0 0 0\n3 0 0\n0 0 2\n"
    candidate = header + "8.001 0 0\n4.999 0 0\n-4.5 0 2.25\n"
    config = {
        "candidate_poscar": candidate,
        "candidate_indices_in_dft_order_1based": [2, 1, 3],
        "stable_substrate_1based": [1, 2],
        "adsorbate_indices_1based": [3],
        "surface_normal": [0, 0, 1],
        "max_stable_residual_ang": 0.002,
    }
    result = align_endpoint(final, {"endpoint_alignment": config})
    assert result["lateral_displacement_ang"] == pytest.approx(0.5)
    assert result["height_error_ang"] == pytest.approx(0.25)
    assert result["rmsd_ang"]["adsorbate"] == pytest.approx((0.5**2 + 0.25**2) ** 0.5)
    config["max_stable_residual_ang"] = 0.0001
    assert align_endpoint(final, {"endpoint_alignment": config})["status"] == "not_evaluated"
    config["stable_substrate_1based"] = [1, 3]
    with pytest.raises(ValueError, match="endpoint_alignment"):
        align_endpoint(final, {"endpoint_alignment": config})

    config.update(
        candidate_poscar=structure(h=1.4),
        stable_substrate_1based=[1],
        adsorbate_indices_1based=[2],
        candidate_indices_in_dft_order_1based=[1, 2],
    )
    assessed = assess_directory(directory(tmp_path), {**spec(), "endpoint_alignment": config})
    alignment = assessed["endpoint_alignment"]
    assert alignment["bonds"][0]["error_ang"] == pytest.approx(0.4)
    assert alignment["bonds"][0]["candidate_in_range"] is False
    assert alignment["dft_gate_passed"] is True
    assert alignment["dissociation_agreement"] == "not_evaluated"


def test_active_force_and_chemical_identity_are_independent(tmp_path):
    root = directory(tmp_path)
    result = assess_directory(root, spec())
    assert result["status"] == "accepted", result
    assert result["summary"]["max_force_ev_per_ang"] == 0.8
    assert result["summary"]["active_max_force_ev_per_ang"] == 0.04
    (root / "CONTCAR").write_text(structure(h=2.2))
    assert "chemical_bond_changed:1:2" in assess_directory(root, spec())["blockers"]


def test_tilted_constraint_is_preserved_and_projected_in_assessment(tmp_path):
    root = directory(tmp_path)
    tilted = structure().replace("10 0 0\n0 10 0", "6 6 0\n-6 6 0").replace("T T T", "T F F")
    for name in ("POSCAR", "CONTCAR"):
        (root / name).write_text(tilted)
    (root / "OUTCAR").write_text(outcar().replace(".04 0 0", ".1 -.05 0"))
    result = assess_directory(root, spec())
    assert result["status"] == "accepted", result
    assert result["summary"]["active_max_force_ev_per_ang"] == pytest.approx(0.05 / 2**0.5)
    broken = tilted.replace("1.0 0 0 T F F", "1.0 0 0 T T T")
    assert "selective_dynamics_mask_changed" in compare_geometry_text(tilted, broken, {})["blockers"]


def test_relaxation_blocks_force_table_for_different_geometry(tmp_path):
    root = directory(tmp_path)
    log = root / "OUTCAR"
    log.write_text(log.read_text().replace("0 0 0 .8 0 0", "3 0 0 .8 0 0"))

    result = assess_directory(root, spec())

    assert result["status"] == "blocked", result
    assert "relaxation_final_force_geometry_mismatch" in result["blockers"]
    step = result["summary"]["final_ionic_step"]
    assert step["max_position_delta_atom_1based"] == 1
    assert step["max_position_delta_ang"] == pytest.approx(3)


def test_relaxation_reports_empty_contcar_after_failed_startup(tmp_path):
    root = directory(tmp_path)
    (root / "CONTCAR").write_text("")

    with pytest.raises(ValueError, match="scientific_output_empty:CONTCAR"):
        assess_directory(root, spec())


@pytest.mark.parametrize(
    ("mutation", "blocker"),
    [
        ("swap_positions", "relaxation_final_force_geometry_mismatch"),
        ("truncated_table", "relaxation_final_ionic_step_incomplete"),
        ("new_electronic_cycle", "final_electronic_cycle_not_converged"),
        ("new_cycle_with_old_forces", "relaxation_final_ionic_step_incomplete"),
        ("missing_ionic_energy", "relaxation_final_ionic_energy_unverified"),
        ("foreign_outcar_energy", "relaxation_final_outcar_energy_mismatch"),
    ],
)
def test_relaxation_checks_the_last_ionic_step(tmp_path, mutation, blocker):
    root = directory(tmp_path)
    log = root / "OUTCAR"
    original = log.read_text()
    if mutation == "swap_positions":
        modified = original.replace("0 0 0 .8 0 0\n1 0 0 .04 0 0", "1 0 0 .8 0 0\n0 0 0 .04 0 0")
    elif mutation == "truncated_table":
        modified = original + "Iteration 2( 1)\nTOTAL-FORCE\n---\n0 0 0 .01 0 0\n"
    elif mutation == "new_electronic_cycle":
        modified = original.replace(
            "TOTAL-FORCE", "Iteration 2( 1)\nNELM reached\nTOTAL-FORCE"
        )
    elif mutation == "new_cycle_with_old_forces":
        modified = original + "Iteration 2( 1)\nEDIFF is reached\nreached required accuracy\n"
    elif mutation == "missing_ionic_energy":
        modified = original.replace("FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)\n", "")
    else:
        modified = original + "free energy TOTEN = -99.0 eV\n"
    log.write_text(modified)

    assert blocker in assess_directory(root, spec())["blockers"]


def test_relaxation_accepts_periodic_geometry_and_declared_bond_breaking(tmp_path):
    root = directory(tmp_path)
    (root / "CONTCAR").write_text(structure(h=2.2))
    log = root / "OUTCAR"
    log.write_text(log.read_text().replace("1 0 0 .04", "12.200001 0 0 .04"))

    result = assess_directory(root, {**spec(), "bonds": [], "hydrogen_owners": []})
    assert result["status"] == "accepted", result
    assert result["summary"]["final_ionic_step"]["max_position_delta_ang"] < 2e-5
    assert "chemical_bond_changed:1:2" in assess_directory(root, spec())["blockers"]


@pytest.mark.parametrize(
    ("force_cell_x", "blocker"),
    [(11, None), (10, "relaxation_final_force_cell_mismatch")],
)
def test_relaxation_variable_triclinic_cell_matches_periodic_force_positions(
    tmp_path, force_cell_x, blocker
):
    root = directory(tmp_path)
    (root / "INCAR").write_text("ISIF = 3\nIBRION = 2\n")
    initial = structure().replace("0 10 0\n", "2 10 0\n")
    (root / "POSCAR").write_text(initial)
    (root / "CONTCAR").write_text(initial.replace("10 0 0\n", "11 0 0\n", 1))
    log = root / "OUTCAR"
    lattice = "direct lattice vectors                 reciprocal lattice vectors\n"
    log.write_text(
        lattice + "10 0 0\n2 10 0\n0 0 10\n"
        + log.read_text().replace("TOTAL-FORCE", lattice + f"{force_cell_x} 0 0\n2 10 0\n0 0 10\nTOTAL-FORCE")
        .replace("1 0 0 .04", "3 10 0 .04")
    )

    result = assess_directory(root, spec())
    assert result["blockers"] == ([] if blocker is None else [blocker])


def test_relaxation_blocks_motion_of_a_fixed_atom_in_matching_outputs(tmp_path):
    root = directory(tmp_path)
    (root / "CONTCAR").write_text(structure(support=0.1))
    log = root / "OUTCAR"
    log.write_text(log.read_text().replace("0 0 0 .8", "0.1 0 0 .8"))

    assert assess_directory(root, spec())["blockers"] == ["frozen_parent_coordinates_changed"]


def test_relaxation_rejects_outcar_with_different_initial_geometry(tmp_path):
    root = directory(tmp_path)
    log = root / "OUTCAR"
    log.write_text(
        "position of ions in fractional coordinates (direct lattice)\n"
        "0 0 0\n0.4 0 0\n\n" + log.read_text()
    )

    result = assess_directory(root, spec())
    assert result["blockers"] == ["relaxation_outcar_input_geometry_mismatch"]
    assert result["summary"]["final_ionic_step"]["input_geometry_matches"] is False


def test_relaxation_xml_integrity_is_independent_of_outcar_convergence(tmp_path):
    root = directory(tmp_path)
    profile = {**spec(), "require_vasprun_xml": True}
    assert assess_directory(root, profile)["blockers"] == ["vasprun_xml_required"]

    xml = root / "vasprun.xml"
    calculation = '<calculation><energy><i name="e_fr_energy">-11.0</i></energy></calculation>'
    xml.write_text(f"<modeling>{calculation}</modeling>", encoding="utf-8")
    qualified = assess_directory(root, profile)
    assert qualified["status"] == "accepted"
    assert qualified["vasprun_xml"]["status"] == "complete"

    xml.write_text(f"<modeling>{calculation.replace('-11.0', '-21.0')}</modeling>", encoding="utf-8")
    assert assess_directory(root, profile)["blockers"] == ["relaxation_final_vasprun_energy_mismatch"]

    xml.write_text(f"<modeling>{calculation * 2}</modeling>", encoding="utf-8")
    assert assess_directory(root, profile)["blockers"] == ["relaxation_vasprun_ionic_step_mismatch"]

    xml.write_text("<modeling><calculation/>", encoding="utf-8")
    blocked = assess_directory(root, profile)
    assert blocked["blockers"] == ["vasprun_xml_incomplete_or_changed"]


def test_derive_force_threshold_only_from_finite_negative_ediffg(tmp_path):
    root = directory(tmp_path)
    request = spec()
    del request["force_threshold_ev_per_ang"]
    for value in ("", "EDIFFG=0", "EDIFFG=0.05", "EDIFFG=-Inf", "EDIFFG=oops"):
        (root / "INCAR").write_text("IBRION=2\n" + value)
        with pytest.raises(ValueError, match="force_threshold"):
            assess_directory(root, request)
    (root / "INCAR").write_text("IBRION=2\nEDIFFG=-5E-2\n")
    row = assess_directory(root, request)
    assert row["status"] == "accepted", row["blockers"]
    assert row["force_threshold_ev_per_ang"] == 0.05
    assert row["force_threshold_source"] == "INCAR.EDIFFG"
    assert row["method_profile_source"] == "caller_declared"
    assert row["original_species_status"] == "declared_checks_passed"
    assert row["retain_original_label"] is True
    assert assess_directory(root, {**request, "force_threshold_ev_per_ang": 0.02})["status"] == "blocked"
    for key in ("method_profile", "method_version"):
        with pytest.raises(ValueError, match="explicit_method"):
            assess_directory(root, {**request, key: "  "})
    out = root / "OUTCAR"
    out.write_text(" EDIFFG = -0.02 stopping-criterion for IOM\n" + out.read_text())
    assert "relaxation_ediffg_mismatch" in assess_directory(root, request)["blockers"]
    (root / "INCAR").write_text("IBRION=2\n")
    result = assess_directory(root, request)
    assert result["force_threshold_source"] == "OUTCAR.EDIFFG"
    assert result["force_threshold_ev_per_ang"] == 0.02
    assert "active_force_not_converged" in result["blockers"]


@pytest.mark.parametrize("xml", ["<modeling><calculation>", "<modeling><calculation/></modeling>"])
def test_optional_xml_and_declared_identity_are_independent(tmp_path, xml):
    root = directory(tmp_path)
    (root / "vasprun.xml").write_text(xml)
    result = assess_directory(root, spec())
    assert result["result_readable"] and result["warnings"]
    assert result["status"] == "accepted"
    assert assess_directory(root, {**spec(), "require_vasprun_xml": True})["status"] == "blocked"
    (root / "CONTCAR").write_text(structure(h=2.2))
    log = root / "OUTCAR"
    log.write_text(log.read_text().replace("1 0 0 .04", "2.2 0 0 .04"))
    changed = assess_directory(root, spec())
    assert changed["result_readable"] and changed["status"] == "blocked"
    assert changed["original_species_status"] == "changed"
    assert changed["retain_original_label"] is False
    unchecked = assess_directory(root, {**spec(), "bonds": [], "hydrogen_owners": []})
    assert unchecked["status"] == "accepted"
    assert unchecked["original_species_status"] == "not_evaluated"
    assert unchecked["retain_original_label"] is None


def test_frequency_requires_compatible_active_subspace(tmp_path):
    root = directory(tmp_path, cycles=7)
    tilted = structure().replace("10 0 0\n0 10 0", "6 6 0\n-6 6 0").replace("T T T", "T F F")
    (root / "POSCAR").write_text(tilted)
    log = root / "OUTCAR"
    log.write_text("\n".join(line for line in log.read_text().splitlines() if not line.startswith(("2 f ", "3 f "))))
    row = assess_directory(root, spec(), stage="frequency")
    assert "frequency_mode_count_mismatch" not in row["blockers"]
    assert "cartesian_hessian_differs_from_relaxation_subspace" in row["blockers"]
    assert row["thermochemistry"] is None


def test_frozen_parent_motion_is_rejected():
    assert (
        "frozen_parent_coordinates_changed"
        in compare_geometry_text(structure(), structure(support=0.01), spec())["blockers"]
    )


def test_distinct_mother_structure_checks_explicit_atom_mapping(tmp_path):
    mother = tmp_path / "mother.vasp"
    mother.write_text("O\n1\n10 0 0\n0 10 0\n0 0 10\nO\n1\nCartesian\n0 0 0\n")
    profile = {
        **spec(),
        "frozen_parent_path": str(mother),
        "frozen_parent_map": [{"parent_1based": 1, "current_1based": 1}],
    }
    assert not compare_geometry_text(structure(), structure(), profile)["blockers"]
    assert (
        "frozen_mother_coordinate_changed:1"
        in compare_geometry_text(structure(), structure(support=0.01), profile)["blockers"]
    )


def test_changed_hydrogen_owner_is_rejected():
    first = (
        structure()
        .replace("O H\n1 1", "O H\n2 1")
        .replace("1.0 0 0 T T T", "2 0 0 F F F\n1.2 0 0 T T T")
    )
    rules = {"hydrogen_owners": [{"h_1based": 3, "owner_1based": 1, "max_ang": 1.3}]}
    result = compare_geometry_text(first, first, rules)
    assert "hydrogen_owner_changed:3" in result["blockers"]
    owner, = result["hydrogen_assignments"]
    assert owner["owner_1based"] == 2 and owner["distance_ang"] == pytest.approx(0.8)
    assert owner["expected_owner_1based"] == 1 and owner["expected_distance_ang"] == pytest.approx(1.2)


@pytest.mark.parametrize("field", ["cell_tolerance_ang", "frozen_tolerance_ang"])
@pytest.mark.parametrize("invalid", [True, "nan", "inf", -0.1])
def test_geometry_tolerances_cannot_disable_checks(field, invalid):
    with pytest.raises(ValueError, match=field):
        compare_geometry_text(structure(), structure(support=0.05), {field: invalid})


@pytest.mark.parametrize("invalid", [True, 1.1, "1.1"])
def test_parent_mapping_never_truncates_atom_indices(invalid):
    with pytest.raises(ValueError, match="frozen_parent_atom_mapping_invalid"):
        compare_geometry_text(structure(), structure(), {
            "frozen_parent_text": structure(),
            "frozen_parent_map": [{"parent_1based": invalid, "current_1based": 1}],
        })


def test_parent_reference_cannot_replace_actual_constraints(tmp_path):
    root = directory(tmp_path)
    other = structure().replace("F F F", "T T T")
    (root / "CONTCAR").write_text(other)
    result = assess_directory(root, {**spec(), "parent_path": str(root / "CONTCAR")})
    assert "selective_dynamics_mask_changed" in result["blockers"]


@pytest.mark.parametrize("stage", ["static", "frequency"])
def test_unreadable_optional_xml_does_not_replace_independent_outcar_check(tmp_path, stage):
    root = directory(tmp_path, cycles=7 if stage == "frequency" else 1)
    (root / "vasprun.xml").write_text("<modeling><calculation/>")
    result = assess_directory(root, spec(), stage=stage)
    assert result["status"] == "accepted"
    assert "optional_vasprun_xml_incomplete" in result["warnings"]
    assert result["vasprun_xml"]["status"] == "invalid"
    mandatory = assess_directory(root, {**spec(), "require_vasprun_xml": True}, stage=stage)
    assert "vasprun_xml_incomplete_or_changed" in mandatory["blockers"]


@pytest.mark.parametrize(("change", "blocker"), [
    ("geometry", "frequency_parent_executed_positions_mismatch"),
    ("mode", "frequency_outcar_setting_mismatch:IBRION"),
    ("cutoff", "frequency_outcar_setting_mismatch:ENCUT"),
    ("step", "frequency_outcar_setting_mismatch:POTIM"),
    ("periodic", None),
])
def test_frequency_checks_undisplaced_reference_and_effective_settings(tmp_path, change, blocker):
    root = directory(tmp_path, cycles=7)
    (root / "INCAR").write_text("IBRION=5; NFREE=2; POTIM=0.015; ENCUT=400\n")
    header = (
        " IBRION = 5 ionic relax\n ENCUT = 400.0 eV\n POTIM = 0.015 time-step for ionic-motion\n"
        " direct lattice vectors                 reciprocal lattice vectors\n"
        "10 0 0\n0 10 0\n0 0 10\nposition of ions in fractional coordinates (direct lattice)\n"
        "0 0 0\n1.1 0 0\n\n"
    )
    before, after = {"geometry": ("1.1", "0.4"), "mode": ("= 5", "= 2"),
                     "cutoff": ("400.0", "300.0"), "step": ("0.015", "0.025"),
                     "periodic": ("1.1", "1.1")}[change]
    log = root / "OUTCAR"
    log.write_text(header.replace(before, after) + log.read_text().replace("1 0 0 .04", "1.015 0 0 .04"))
    result = assess_directory(root, spec(), stage="frequency")
    if blocker:
        assert blocker in result["blockers"]
        assert result["thermochemistry"] is None
    else:
        assert result["status"] == "accepted", result["blockers"]
        assert result["geometry"]["frequency_reference_verified"] is True
        assert result["thermochemistry"] is not None


def test_final_electronic_failure_blocks_even_with_ionic_marker(tmp_path):
    assert (
        "final_electronic_cycle_not_converged"
        in assess_directory(directory(tmp_path, unconverged=True), spec())["blockers"]
    )


@pytest.mark.parametrize("bad", ["0", "-2", "2.5", "inf", "3"])
def test_frequency_invalid_displacement_count_cannot_bypass_cycle_check(tmp_path, bad):
    root = directory(tmp_path, cycles=2)
    (root / "INCAR").write_text(f"IBRION=5; NFREE={bad}")
    result = assess_directory(root, spec(), stage="frequency")
    assert "frequency_invalid_nfree" in result["blockers"]
    assert result["thermochemistry"] is None


@pytest.mark.parametrize("bad", ["0.1", "-0.9", "inf", "NaN", "1 extra", "1.00000000000000001"])
def test_stage_step_count_is_an_exact_integer(tmp_path, bad):
    from chem_compute_vasp.input_validation import check_relax, check_static, int_or_none

    assert int_or_none(bad) is None
    assert int_or_none("1.0") == 1
    assert int_or_none("2E1") == 20
    assert "static_requires_nsw_zero" in check_static(tmp_path, {"NSW": bad}, {}, {}, "preflight")["blockers"]
    assert "relax_requires_ionic_steps" in check_relax(tmp_path, {"NSW": bad}, {}, {}, "preflight")["blockers"]


def test_local_frequency_requires_all_cycles_and_explicit_imaginary_policy(tmp_path):
    root = directory(tmp_path, cycles=7, imaginary=True)
    assert (
        "imaginary_mode_rejected" in assess_directory(root, spec(), stage="frequency")["blockers"]
    )
    profile = {**spec(), "small_imaginary_policy": "absolute_below_threshold"}
    result = assess_directory(root, profile, stage="frequency")
    assert result["status"] == "accepted", result
    assert result["thermochemistry"]["imaginary_corrections"][0]["cm1"] == 10
    assert result["thermochemistry"]["frequency_correction_ev"] < 0
    profile["small_imaginary_threshold_cm1"] = 5
    assert (
        "imaginary_mode_rejected" in assess_directory(root, profile, stage="frequency")["blockers"]
    )
    (root / "OUTCAR").write_text(outcar(cycles=3))
    assert (
        "frequency_displacement_cycles_incomplete"
        in assess_directory(root, spec(), stage="frequency")["blockers"]
    )


def test_free_energy_is_three_signed_ev_components():
    state = {
        "state_id": "s1",
        "unit": "eV",
        "method_profile": "method-v1",
        "temperature_k": 298.15,
        "delta_static_ev": 0.5,
        "delta_frequency_ev": -0.1,
        "delta_reference_ev": 0.2,
        "evidence": ["static:sha256", "freq:sha256"],
    }
    result = free_energy_components(
        [state], {"s1": {"H2": -0.5}}, method_profile="method-v1", temperature_k=298.15
    )
    assert result["rows"][0]["delta_g_ev"] == pytest.approx(0.6)
    with pytest.raises(ValueError, match="unit_mismatch"):
        free_energy_components(
            [{**state, "unit": "Hartree"}],
            {"s1": {"H2": -0.5}},
            method_profile="method-v1",
            temperature_k=298.15,
        )


@pytest.mark.parametrize("change", [
    {"delta_frequency_ev": True}, {"delta_reference_ev": None}, {"delta_static_ev": "0.5 Ha"},
    {"evidence": [" "]}, {"delta_reference_ev": 1e308, "delta_static_ev": 1e308},
    {"reference_stoichiometry": {"H2": 0.5}},
])
def test_free_energy_rejects_malformed_components_and_reference_drift(change):
    state = dict(state_id="s", unit="eV", method_profile="m", temperature_k=300,
                 delta_static_ev=0.5, delta_frequency_ev=-0.1, delta_reference_ev=0.2,
                 evidence=["static", "frequency"])
    with pytest.raises(ValueError, match="free_energy"):
        free_energy_components([state | change], {"s": {"H2": -0.5}}, method_profile="m", temperature_k=300)


def test_stage_overrides_remove_semicolon_and_comment_duplicates():
    text = render_incar_stage(
        "NSW = 800; IBRION = 2 # original\nNSW = 5\n", {"NSW": 0, "IBRION": -1}
    )
    assert text.count("NSW =") == 1
    assert "IBRION = -1" in text


def test_scientific_checks_require_versioned_profile(tmp_path: Path):
    with pytest.raises(ValueError, match="method_profile"):
        assess_directory(directory(tmp_path), {})


def test_packaged_si_profile_checks_actual_input_and_requires_xml(tmp_path):
    root = directory(tmp_path)
    method = {"method_profile": "method.vasp.si-static-validation", "method_version": "1"}
    incar = root / "INCAR"
    incar.write_text("ENCUT = 350.0\nIBRION = -1\nNSW = 0\n")
    poscar = root / "POSCAR"
    poscar.write_text(structure().replace("O H\n1 1", "Si\n2"))
    missing = assess_directory(root, method, stage="static")
    assert missing["blockers"] == ["vasprun_xml_required"]
    (root / "vasprun.xml").write_text("<modeling><calculation/></modeling>")
    applied = assess_directory(root, method, stage="static")
    assert applied["status"] == "accepted"
    assert len(applied["applied_method"]["sha256"]) == 64

    poscar.write_text(structure())
    incar.write_text(incar.read_text().replace("350.0", "300"))
    changed = assess_directory(root, method, stage="static")
    assert changed["blockers"] == [
        "scientific_method_incar_mismatch:ENCUT", "scientific_method_species_mismatch",
    ]


@pytest.mark.parametrize("stage", ["static", "frequency"])
@pytest.mark.parametrize(
    "token",
    [
        "",
        " ",
        "-10.5 trailing",
        "-10.5e",
        "-10.5E+",
        "-",
        ".",
        "NaN",
        "-Inf",
        "1e309",
        "-10.5 eV",
        "-10.5 3",
    ],
)
def test_final_invalid_sigma_energy_blocks_science_without_old_value_or_toten(
    tmp_path, stage, token
):
    root = directory(tmp_path, cycles=7 if stage == "frequency" else 1)
    text = (
        (root / "OUTCAR")
        .read_text()
        .replace(
            "energy(sigma->0) = -10.5",
            "free energy TOTEN = -444 eV\n"
            "energy(sigma->0) = -12.0\n"
            f"energy without entropy = -11.0 energy(sigma->0) = {token}",
        )
    )
    (root / "OUTCAR").write_text(text)
    result = assess_directory(root, spec(), stage=stage)
    assert result["status"] == "blocked", result
    assert "final_static_energy_missing_or_nonfinite" in result["blockers"]
    assert result["electronic"]["energy_sigma0_ev"] is None
    assert result["summary"]["total_energy_ev"] == -444
    assert result["thermochemistry"] is None


@pytest.mark.parametrize("stage", ["static", "frequency"])
@pytest.mark.parametrize(
    "token,expected",
    [
        ("-10.5", -10.5),
        ("+.25e-1", 0.025),
        ("-1.25E+02", -125.0),
        ("0.", 0.0),
        ("-.5", -0.5),
        ("+0", 0.0),
    ],
)
@pytest.mark.parametrize("prefix", ["", "energy without entropy = -11.0 "])
def test_complete_finite_final_sigma_energy_reaches_actual_science(
    tmp_path, stage, token, expected, prefix
):
    root = directory(tmp_path, cycles=7 if stage == "frequency" else 1)
    text = (
        (root / "OUTCAR")
        .read_text()
        .replace("energy(sigma->0) = -10.5", f"{prefix}energy(sigma->0) = {token}   ")
    )
    (root / "OUTCAR").write_text(text)
    result = assess_directory(root, spec(), stage=stage)
    assert result["status"] == "accepted", result
    assert result["electronic"]["energy_sigma0_ev"] == expected
    if stage == "frequency":
        assert result["thermochemistry"] is not None


@pytest.mark.parametrize("stage", ["relax", "static", "frequency"])
def test_science_reads_original_inputs_separately_from_collected_outputs(tmp_path, stage):
    root = directory(tmp_path, cycles=7 if stage == "frequency" else 1)
    inputs = tmp_path / "original-inputs"
    inputs.mkdir()
    for name in ("POSCAR", "INCAR"):
        (root / name).rename(inputs / name)
    if stage != "relax":
        # Static/frequency geometry is the actual input, regardless of a stale
        # relaxation geometry left beside the output log.
        (root / "CONTCAR").write_text(structure(h=8, support=2))
    result = assess_directory(root, spec(), stage=stage, input_directory=inputs)
    assert result["status"] == "accepted", result
    assert result["summary"]["active_max_force_ev_per_ang"] == 0.04
    assert result["input_sha256"][str(inputs / "INCAR")]
    assert result["input_sha256"][str(inputs / "POSCAR")]
    assert str(root / "POSCAR") not in result["input_sha256"]
    if stage == "frequency":
        assert result["thermochemistry"] is not None
