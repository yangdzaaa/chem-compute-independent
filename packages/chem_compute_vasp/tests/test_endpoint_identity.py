"""Endpoint changes must not qualify the energy of the intended intermediate."""
import hashlib

import pytest
from chem_compute_vasp.calculation_analysis import (
    assess_directory,
    compare_geometry_text,
    free_energy_components,
)
from chem_compute_vasp.endpoint_identity import classify_endpoint
from chem_compute_vasp.project_engine import VaspProjectEngine


def _rows(x=0, z=2, hydrogen=None):
    return [(0, 0, 0), (4, 0, 0), (x, 0, z), hydrogen or (x, 0, z + 1)]


def _poscar(rows):
    header = "Cu OH\n1\n10 0 0\n1 10 0\n0 0 18\nCu O H\n2 1 1\nSelective dynamics\nCartesian\n"
    return header + "".join(
        " ".join(map(str, row)) + (" F F F" if n < 2 else " T T T") + "\n" for n, row in enumerate(rows)
    )


def _profile():
    return {
        "method_profile": "controlled-OH", "method_version": "1", "force_threshold_ev_per_ang": 0.05,
        "bonds": [{"i_1based": 3, "j_1based": 4, "min_ang": 0.8, "max_ang": 1.2}],
        "hydrogen_owners": [{"h_1based": 4, "owner_1based": 3, "max_ang": 1.2}],
        "adsorbate_indices_1based": [3, 4], "surface_contact": {"max_distance_angstrom": 2.3},
    }


def _prepare(root, rows, *, force=.04, converged=True):
    (root / "POSCAR").write_text(_poscar(_rows()))
    (root / "CONTCAR").write_text(_poscar(rows))
    (root / "INCAR").write_text("IBRION=2\nNSW=9\nEDIFFG=-0.05\n")
    lines = ["Iteration 1( 1)", "aborting loop because EDIFF is reached" if converged else "NELM reached",
             "TOTAL-FORCE (eV/Angst)", "---"]
    for n, row in enumerate(rows):
        lines.append(" ".join(map(str, row)) + f" {0.8 if n < 2 else force} 0 0")
    lines.extend(["", "FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)", "free energy TOTEN = -11.0 eV",
                  "energy(sigma->0) = -10.5", "reached required accuracy", "General timing and accounting informations"])
    (root / "OUTCAR").write_text("\n".join(lines) + "\n")


@pytest.mark.parametrize(("final", "classification"), [
    (_rows(), "intact"),
    (_rows(x=10), "intact"),
    (_rows(x=4), "coordination_migration"),
    (_rows(z=7), "desorbed"),
    (_rows(hydrogen=(4, 0, 1)), "hydrogen_transfer"),
    (_rows(hydrogen=(0, 0, 6)), "dissociation"),
])
def test_converged_endpoint_is_reusable_but_energy_label_depends_on_identity(tmp_path, final, classification):
    _prepare(tmp_path, final)
    result = assess_directory(tmp_path, _profile())
    assert result["result_readable"] and result["electronic"]["energy_sigma0_ev"] == -10.5
    assert result["numerical_convergence"] == {"electronic": True, "ionic": True}
    assert result["endpoint_identity"]["classification"] == classification
    assert result["endpoint_structure"]["sha256"] == hashlib.sha256((tmp_path / "CONTCAR").read_bytes()).hexdigest()
    assert result["endpoint_structure"]["reusable_as_new_structure"]
    assert not result["project_original_species_metric_eligible"]
    assert not result["complete_free_energy_available"]
    accepted = classification == "intact"
    assert result["original_species_metric_eligible"] is accepted
    assert result["original_species_energy_ev"] == (-10.5 if accepted else None)
    assert result["retain_original_label"] is accepted
    assert result["status"] == ("accepted" if accepted else "blocked")
    frame = result["summary"]["trajectory_health"]["segments"][0]["frames"][0]
    assert (frame["max_force_ev_per_ang"], frame["active_max_force_ev_per_ang"]) == (0.8, 0.04)
    assert frame["active_max_force_atom_1based"] == 3
    if classification == "hydrogen_transfer":
        assert "dissociation" not in result["endpoint_identity"]["changes"]
        assert "possible_proton_transfer" in result["endpoint_identity"]["events"]
        assignment, = result["geometry"]["hydrogen_assignments"]
        assert (assignment["initial_owner_1based"], assignment["owner_1based"]) == (3, 2)
        assert result["geometry"]["bonds"][0]["state"] == "broken"


def test_ring_opening_does_not_create_an_extra_fragment():
    header = "C3\n1\n12 0 0\n0 12 0\n0 0 12\nC\n3\nCartesian\n0 0 0\n1.4 0 0\n"
    initial, final = header + "0.7 1.21 0\n", header + "2.8 0 0\n"
    rules = {"bonds": [{"i_1based": i, "j_1based": j, "min_ang": 1.2, "max_ang": 1.6}
                       for i, j in ((1, 2), (2, 3), (3, 1))]}
    comparison = compare_geometry_text(initial, final, rules)
    endpoint = classify_endpoint(comparison, rules)
    assert endpoint["changes"] == ["connectivity_change"]
    assert endpoint["retain_original_label"] is False
    closure = classify_endpoint(compare_geometry_text(final, initial, rules), rules)
    assert closure["changes"] == ["bond_formed"]


def test_surface_ignores_image_across_vacuum():
    before = _poscar(_rows())
    after = _poscar(_rows(z=16))
    result = compare_geometry_text(before, after, _profile())
    assert result["surface_contact"]["final_pairs_1based"] == []
    assert result["surface_contact"]["state"] == "desorbed"


def test_batched_owners_keep_row_identity_across_periodic_shifts_and_chunks():
    # Sixty-four independent OH fragments cross the bounded MIC batch size.
    n = 64
    header = f"OH\n1\n32 0 0\n1 32 0\n0 0 18\nO H\n{n} {n}\nCartesian\n"
    oxygen = "".join(f"{4*(i%8)} {4*(i//8)} 2\n" for i in range(n))
    h = "".join(f"{4*(i%8)} {4*(i//8)} 3\n" for i in range(n))
    image = "".join(f"{4*(i%8)+1} {4*(i//8)+32} 3.01\n" for i in range(n))
    rules = {"hydrogen_owners": [{"h_1based": n+i, "owner_1based": i, "max_ang": 1.2}
                                 for i in range(n, 0, -1)]}
    data = compare_geometry_text(header + oxygen + h, header + oxygen + image, rules)
    assert not data["blockers"]
    rows = data["hydrogen_assignments"]
    assert [r["owner_1based"] for r in rows] == list(range(n, 0, -1))
    assert [r["distance_ang"] for r in rows] == pytest.approx([1.01] * n)
    assert [r["initial_expected_distance_ang"] for r in rows] == pytest.approx([1] * n)


@pytest.mark.parametrize(("force", "scf", "missing"), [(.2, True, "ionic"), (.04, False, "electronic")])
def test_identity_does_not_imply_convergence(tmp_path, force, scf, missing):
    _prepare(tmp_path, _rows(), force=force, converged=scf)
    result = assess_directory(tmp_path, _profile())
    assert result["endpoint_identity"]["classification"] == "intact"
    assert not result["numerical_convergence"][missing]
    assert result["result_readable"] and not result["original_species_metric_eligible"]
    assert result["original_species_energy_ev"] is None


@pytest.mark.parametrize("start_z", [2, 6])
def test_full_relaxation_keeps_contact_loss_even_after_restart(tmp_path, start_z):
    _prepare(tmp_path, _rows(z=7))
    parent = tmp_path / "parent.vasp"
    parent.write_text(_poscar(_rows()))
    (tmp_path / "POSCAR").write_text(_poscar(_rows(z=start_z)))
    result = assess_directory(tmp_path, dict(_profile(), parent_path=str(parent)))
    identity = result["endpoint_identity"]
    assert identity["classification"] == "desorbed"
    assert identity["reference_sha256"] == hashlib.sha256(parent.read_bytes()).hexdigest()
    assert result["numerical_convergence"] == {"electronic": True, "ionic": True}
    assert result["endpoint_structure"]["reusable_as_new_structure"]
    assert not result["original_species_metric_eligible"]
    if start_z == 6:
        assert result["geometry"]["surface_contact"]["state"] == "reference_unbound"
        assert identity["comparison_reference"] == "parent_path"
        assert "surface_contact_reference_unbound" in result["blockers"]
        assert assess_directory(tmp_path, _profile())["endpoint_identity"]["classification"] == "not_evaluated"
        parent.write_text(_poscar(_rows(z=6)))
        unknown = assess_directory(tmp_path, dict(_profile(), parent_path=str(parent)))
        assert unknown["endpoint_identity"]["classification"] == "not_evaluated"


def test_different_reference_does_not_hide_migration_or_frame_mismatch(tmp_path):
    _prepare(tmp_path, _rows(4))
    other = tmp_path / "different"
    other.write_text(_poscar(_rows(4)))
    result = assess_directory(tmp_path, dict(_profile(), parent_path=str(other)))
    assert result["endpoint_identity"]["classification"] == "coordination_migration"
    assert result["geometry"]["additional_reference"]["surface_contact"]["state"] == "retained"
    (tmp_path / "POSCAR").write_text(_poscar(_rows(4)))
    other.write_text(_poscar(_rows()))
    earlier = assess_directory(tmp_path, dict(_profile(), parent_path=str(other)))
    assert earlier["endpoint_identity"]["classification"] == "coordination_migration"
    assert earlier["endpoint_identity"]["comparison_reference"] == "parent_path"
    assert not earlier["original_species_metric_eligible"]
    (tmp_path / "POSCAR").write_text(_poscar(_rows()))
    (tmp_path / "CONTCAR").write_text(_poscar(_rows()))
    stale = assess_directory(tmp_path, _profile())
    assert "relaxation_final_force_geometry_mismatch" in stale["blockers"]
    assert not stale["endpoint_structure"]["reusable_as_new_structure"]
    assert not stale["original_species_metric_eligible"]


@pytest.mark.parametrize("fragment", ["\n0.01 0.02 0.03\n", "\n0.01 0.02\n"])
def test_truncated_velocities_cannot_promote_endpoint_but_keep_energy(tmp_path, fragment):
    _prepare(tmp_path, _rows())
    geometry = tmp_path / "CONTCAR"
    geometry.write_text(_poscar(_rows()) + fragment)
    result = assess_directory(tmp_path, _profile())
    assert result["status"] == "blocked" and result["result_readable"]
    assert "endpoint_structure_unreadable" in result["blockers"]
    assert result["original_species_status"] == "not_evaluated"
    assert not result["endpoint_structure"]["reusable_as_new_structure"]
    assert result["original_species_energy_ev"] is None
    geometry.write_text(_poscar(_rows()) + "\n" + "0.01 0.02 0.03\n" * 4)
    assert assess_directory(tmp_path, _profile())["original_species_metric_eligible"]


def test_contact_sets_not_nearest_order_control_site_label(tmp_path):
    spec = _profile()
    spec["surface_contact"]["max_distance_angstrom"] = 3
    geometry = compare_geometry_text(_poscar(_rows(1.9)), _poscar(_rows(2.1)), spec)
    assert geometry["surface_contact"]["state"] == "retained"
    assert geometry["surface_contact"]["final_pairs_1based"] == [[3, 1], [3, 2]]
    _prepare(tmp_path, _rows(4))
    spec = _profile()
    spec["surface_contact"]["equivalent_sites_1based"] = [[1, 2]]
    same = assess_directory(tmp_path, spec)
    assert same["geometry"]["surface_contact"]["state"] == "declared_equivalent"
    assert same["original_species_metric_eligible"]
    spec["surface_contact"]["max_distance_angstrom"] = 3
    bridge_to_top = compare_geometry_text(_poscar(_rows(2)), _poscar(_rows(4)), spec)
    assert bridge_to_top["surface_contact"]["state"] == "coordination_migration"


@pytest.mark.parametrize("group", [[[1, 3]], [[1, 1]], [[True, 2]], [[1, 2], [2, 1]], [[1, 7]]])
def test_site_equivalence_requires_distinct_substrate_sites(group):
    spec = _profile()
    spec["surface_contact"]["equivalent_sites_1based"] = group
    with pytest.raises(ValueError, match="endpoint_"):
        compare_geometry_text(_poscar(_rows()), _poscar(_rows()), spec)


@pytest.mark.parametrize("field", ["adsorbate_indices_1based", "surface_contact", "internal"])
def test_missing_mapping_or_incomplete_identity_does_not_qualify(tmp_path, field):
    _prepare(tmp_path, _rows())
    profile = _profile()
    if field == "internal":
        profile.update(bonds=[], hydrogen_owners=[])
    else:
        profile.pop(field)
    result = assess_directory(tmp_path, profile)
    assert result["result_readable"] and result["original_species_status"] == "not_evaluated"
    assert result["endpoint_identity"]["evidence_gaps"]
    assert not result["original_species_metric_eligible"]


def test_declared_adsorbed_species_cannot_be_confirmed_by_internal_bonds_alone(tmp_path):
    _prepare(tmp_path, _rows(z=6))
    spec = _profile()
    spec.pop("adsorbate_indices_1based")
    spec.pop("surface_contact")
    spec["model_identity"] = {
        "adsorbate_name": "OH", "coverage_monolayers": 0.5, "slab_layers": 1, "fixed_bottom_layers": 1,
        "lattice_angstrom": [[10, 0, 0], [1, 10, 0], [0, 0, 18]], "vacuum_angstrom": 11,
    }
    result = assess_directory(tmp_path, spec)
    assert not result["original_species_metric_eligible"]
    assert result["retain_original_label"] is None
    assert "surface_contact_not_declared" in result["endpoint_identity"]["evidence_gaps"]


@pytest.mark.parametrize("owner", [1, 2])
def test_tied_hydrogen_does_not_depend_on_atom_order(owner):
    header = "OHO\n1\n10 0 0\n0 10 0\n0 0 10\nO H\n2 1\nCartesian\n0 0 0\n2 0 0\n"
    initial = header + ("0.9" if owner == 1 else "1.1") + " 0 0\n"
    spec = {"hydrogen_owners": [{"h_1based": 3, "owner_1based": owner, "max_ang": 1.2}]}
    result = compare_geometry_text(initial, header + "1 0 0\n", spec)
    assert result["blockers"] == ["hydrogen_owner_ambiguous:3"]
    assert result["hydrogen_assignments"][0]["owner_1based"] is None
    assert result["hydrogen_assignments"][0]["state"] == "ambiguous"


def test_parent_mapping_must_not_consume_an_atom_twice():
    poscar = _poscar(_rows())
    rule = {"parent_1based": 1, "current_1based": 1}
    with pytest.raises(ValueError, match="mapping_invalid"):
        compare_geometry_text(poscar, poscar, {"frozen_parent_text": poscar, "frozen_parent_map": [rule, rule]})


@pytest.mark.parametrize("field", ["bonds", "hydrogen_owners"])
def test_malformed_checks_never_skip_declared_evidence(field):
    poscar = _poscar(_rows())
    with pytest.raises(ValueError, match="endpoint_checks_must_be_lists"):
        compare_geometry_text(poscar, poscar, {field: {}})
    with pytest.raises(ValueError, match="duplicate_hydrogen_owner_rule"):
        compare_geometry_text(poscar, poscar, {"hydrogen_owners": _profile()["hydrogen_owners"] * 2})


def test_unmapped_or_missing_endpoint_does_not_erase_an_independent_outcar(tmp_path):
    _prepare(tmp_path, _rows())
    profile = dict(_profile(), frozen_parent_path=str(tmp_path / "POSCAR"))
    unmapped = assess_directory(tmp_path, profile)
    assert unmapped["result_readable"]
    assert unmapped["retain_original_label"] is None
    assert "frozen_parent_mapping_missing" in unmapped["endpoint_identity"]["evidence_gaps"]
    assert not unmapped["original_species_metric_eligible"]
    profile["frozen_parent_map"] = [{"parent_1based": 1, "current_1based": 1}]
    (tmp_path / "CONTCAR").unlink()
    missing = assess_directory(tmp_path, profile)
    assert "scientific_output_missing:CONTCAR" in missing["blockers"]
    assert missing["result_readable"] and missing["electronic"]["energy_sigma0_ev"] == -10.5
    assert not missing["endpoint_structure"]["reusable_as_new_structure"]
    assert missing["endpoint_structure"]["sha256"] is None
    assert missing["original_species_energy_ev"] is None
    (tmp_path / "CONTCAR").write_text(_poscar(_rows()))
    assert assess_directory(tmp_path, profile)["original_species_metric_eligible"]


def test_static_and_frequency_require_parent_bytes_and_executed_frame(tmp_path):
    _prepare(tmp_path, _rows())
    raw = (tmp_path / "POSCAR").read_bytes()
    parent = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    spec = dict(_profile(), vasp_parent_geometry=parent, small_imaginary_policy="reject",
                small_imaginary_threshold_cm1=20, temperature_k=298)
    (tmp_path / "INCAR").write_text("IBRION=-1\nNSW=0\n")
    log = tmp_path / "OUTCAR"
    output = log.read_text()
    log.write_text(" IBRION = -1\n NSW = 0\n" + output)
    assert "static_parent_geometry_unverified" in assess_directory(tmp_path, spec, stage="static")["blockers"]
    log.write_text(" IBRION = -1 ionic relax\n NSW = 0 number of steps for IOM\n" + output)
    static = assess_directory(tmp_path, spec, stage="static")
    assert static["endpoint_structure"]["parent_geometry_verified"], static["blockers"]
    assert static["status"] == "accepted"
    assert not static["original_species_metric_eligible"]
    assert "surface_site_reference_missing" in static["warnings"]
    original = tmp_path / "before_relaxation"
    original.write_bytes(raw)
    spec["parent_path"] = str(original)
    assert assess_directory(tmp_path, spec, stage="static")["original_species_metric_eligible"]
    original.write_text(_poscar(_rows(4)))
    migrated = assess_directory(tmp_path, spec, stage="static")
    assert migrated["endpoint_identity"]["classification"] == "coordination_migration"
    assert not migrated["original_species_metric_eligible"]
    original.write_bytes(raw)
    (tmp_path / "POSCAR").write_bytes(raw + b"\n")
    stale = assess_directory(tmp_path, spec, stage="static")
    assert "vasp_parent_geometry_poscar_bytes_mismatch" in stale["blockers"]
    assert stale["result_readable"] and not stale["original_species_metric_eligible"]
    (tmp_path / "POSCAR").write_bytes(raw)
    (tmp_path / "INCAR").write_text("IBRION=5\nNFREE=2\n")
    cycles = "".join(f"Iteration {n}( 1)\naborting loop because EDIFF is reached\n" for n in range(1, 13))
    modes = "".join(f"{n} f = 1 THz 6 2PiTHz 10 cm-1 1.24 meV\n" for n in range(1, 7))
    displaced = cycles + output.replace("Iteration 1(", "Iteration 13(").replace("0 0 3 0.04", "0 0 3.01 0.04") + modes
    log.write_text(displaced)
    unknown = assess_directory(tmp_path, spec, stage="frequency")
    assert "frequency_parent_geometry_unverified" in unknown["blockers"]
    assert unknown["thermochemistry"] is None
    header = (" direct lattice vectors                 reciprocal lattice vectors\n10 0 0\n1 10 0\n0 0 18\n"
              "position of ions in fractional coordinates (direct lattice)\n0 0 0\n0.4 0 0\n0 0 0.11111111\n"
              "0 0 0.16666667\n\n")
    log.write_text(header + displaced)
    thermal = assess_directory(tmp_path, spec, stage="frequency")
    assert thermal["status"] == "accepted", thermal["blockers"]
    assert thermal["endpoint_structure"]["parent_geometry_verified"]
    assert thermal["thermochemistry"]["expected_modes"] == 6
    assert thermal["original_species_energy_ev"] is None
    assert not thermal["complete_free_energy_available"]


def test_project_parse_uses_captured_endpoint_without_substituting_stale_disk(tmp_path):
    _prepare(tmp_path, _rows(z=6))
    snapshot = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    (tmp_path / "CONTCAR").write_text(_poscar(_rows()))
    args = {"task_id": "controlled", "task_family": "relax", "scientific_spec": _profile(),
            "_analysis_bytes": snapshot,
            "_project_preparation_plan": {"check": {"incar_tags": {"IBRION": 2, "EDIFFG": -.05}}}}
    engine = VaspProjectEngine(None)
    parsed = engine.parse(tmp_path, args)
    assert parsed["visualization_structures"][0]["data"] == _poscar(_rows(z=6))
    analysis = parsed["analysis_result"]
    assert analysis["endpoint_identity"]["classification"] == "desorbed"
    assert "surface_contact_desorbed" in analysis["scientific_warnings"]
    assert "frequency_child_source" not in analysis["specialized_observation"]
    assert analysis["original_species_metric_eligible"] is False
    del snapshot["CONTCAR"]
    missing = engine.parse(tmp_path, args)
    assert not missing["visualization_structures"]
    assert "collected_final_geometry_unavailable" in missing["analysis_result"]["specialized_observation"]["blockers"]


def test_missing_method_echo_cannot_turn_a_frequency_displacement_into_an_endpoint(tmp_path):
    _prepare(tmp_path, _rows())
    args = {"task_id": "controlled", "task_family": "frequency",
            "_analysis_bytes": {p.name: p.read_bytes() for p in tmp_path.iterdir()},
            "_project_preparation_plan": {"check": {"incar_tags": {"IBRION": 5, "NSW": 1}}}}
    analysis = VaspProjectEngine(None).parse(tmp_path, args)["analysis_result"]
    assert analysis["energy_ev"] is None and analysis["max_force_ev_per_ang"] is None
    assert analysis["scalar_scope"] == "finite_difference_series"
    assert "vasp_finite_difference_no_endpoint" in analysis["scientific_warnings"]


def test_displacement_output_under_relaxation_label_is_not_an_energy_source(tmp_path):
    _prepare(tmp_path, _rows())
    output = tmp_path / "OUTCAR"
    output.write_text(" IBRION = 5 ionic relax\n NSW = 9 number of steps for IOM\n" + output.read_text())
    assessment = assess_directory(tmp_path, _profile())
    assert assessment["result_readable"]
    assert not assessment["original_species_metric_eligible"]
    assert not assessment["endpoint_structure"]["reusable_as_new_structure"]
    assert "relaxation_outcar_setting_mismatch:IBRION" in assessment["blockers"]


def test_declared_endpoint_evidence_cannot_be_lost_in_component_sum(tmp_path):
    _prepare(tmp_path, _rows())
    accepted = assess_directory(tmp_path, _profile())
    state = dict(state_id="OH", unit="eV", method_profile="test", temperature_k=300,
                 delta_static_ev=0.5, delta_frequency_ev=-0.1, delta_reference_ev=0.2,
                 evidence=["controlled"], endpoint_identity=accepted["endpoint_identity"],
                 original_species_metric_eligible=True)

    def compute(row):
        return free_energy_components([row], {"OH": {"H2": -0.5}}, method_profile="test", temperature_k=300)

    assert compute(state)["rows"][0]["delta_g_ev"] == pytest.approx(.6)
    complete = dict(state, stage="relax", endpoint_structure=accepted["endpoint_structure"],
                    numerical_convergence=accepted["numerical_convergence"])
    assert compute(complete)["rows"][0]["delta_g_ev"] == pytest.approx(.6)
    with pytest.raises(ValueError, match="ineligible"):
        compute(dict(complete, numerical_convergence={"electronic": True, "ionic": False}))
    with pytest.raises(ValueError, match="endpoint_structure_mismatch"):
        compute(dict(complete, endpoint_structure=dict(complete["endpoint_structure"], sha256="f" * 64)))
    for key in ("original_species_metric_eligible", "project_original_species_metric_eligible", "retain_original_label"):
        with pytest.raises(ValueError, match="ineligible"):
            compute(dict(state, **{key: False}))
    with pytest.raises(ValueError, match="numeric_components_required"):
        compute(dict(state, delta_frequency_ev=None))
    _prepare(tmp_path, _rows(z=6))
    changed = assess_directory(tmp_path, _profile())
    with pytest.raises(ValueError, match="target_species_changed"):
        compute(dict(state, endpoint_identity=changed["endpoint_identity"]))


@pytest.mark.parametrize(("initial", "final", "contact"), [
    ((-.65, .65), (9.35, .65), "retained"),  # one O wraps at the boundary
    ((-.65, .65), (1.95, 3.25), "declared_equivalent"),
    ((-.65, .65), (10.65, 1.95), "coordination_migration"),
    ((.65, 1.95), (9.35, .65), "coordination_migration"),
])
def test_equivalent_cu_sites_require_one_mapping_for_both_oxygen_anchors(tmp_path, initial, final, contact):
    def rows(x):
        return [(0, 0, 0), (2.6, 0, 0), (x[0], 0, 1.94), (x[1], 0, 1.94)]

    _prepare(tmp_path, rows(final))
    for name, coords in (("POSCAR", initial), ("CONTCAR", final)):
        text = _poscar(rows(coords)).replace("Cu OH", "Cu O2").replace("Cu O H\n2 1 1", "Cu O\n2 2")
        (tmp_path / name).write_text(text)
    spec = dict(_profile(), method_profile="controlled-O2", periodic_boundary_flags=[True, True, False],
                hydrogen_owners=[], bonds=[dict(i_1based=3, j_1based=4, min_ang=1.1, max_ang=1.5)])
    spec["surface_contact"]["equivalent_sites_1based"] = [[1, 2]]
    result = assess_directory(tmp_path, spec)
    assert result["geometry"]["surface_contact"]["state"] == contact
    assert result["geometry"]["bonds"][0]["state"] == "retained"
    assert result["endpoint_structure"]["reusable_as_new_structure"]
    assert result["electronic"]["energy_sigma0_ev"] == -10.5
    eligible = contact != "coordination_migration"
    assert result["original_species_energy_ev"] == (-10.5 if eligible else None)
    assert result["retain_original_label"] is eligible
