"""Bind the actual axis, atom order and method of a periodic child calculation."""

import hashlib

import pytest
from _mcp_test_helpers import import_vasp_server
from chem_compute_vasp.calculation_analysis import incar_values

SKEW = """Pair
1
0 2 2
2 0 2
2 2 0
Fe
2
Selective dynamics
Direct
0 0 0 F F F
0.25 0.25 0.25 T F F
"""
AXIAL = SKEW.replace("0 2 2\n2 0 2\n2 2 0", "3 0 0\n1 3 0\n1 0 3")
TAIL = "\n0.0 0.0 0.0\n0.0 0.0 0.0\n"
CONFLICT = "cartesian_hessian_differs_from_relaxation_subspace"


@pytest.mark.parametrize(("structure", "issue"), [
    (AXIAL, None), (SKEW, CONFLICT),
    (SKEW.replace("T F F", "T T T"), None),
    (AXIAL.replace("T F F", "F F F"), "no_active_displacements"),
])
def test_selective_thermal_child_uses_reviewed_axes(tmp_path, structure, issue):
    vasp = import_vasp_server()
    src = tmp_path / "CONTCAR"
    src.write_text(structure + TAIL)
    report = vasp.vasp_recommend_task_settings({
        "workdir": str(tmp_path), "structure_path": src.name, "task_family": "phonon",
        "periodic_boundary_flags": [True] * 3,
    })
    settings = report["recommendation"]["incar"]
    assert settings["IBRION"]["recommended"] == "5"
    assert settings["NFREE"]["recommended"] == "2" and "EDIFFG" not in settings
    plan = report["application_plan"]["preview_parameters"]
    if issue:
        assert issue in report["warnings"] and plan is None
        plan = {"task_family": "phonon", "defer_potcar": True}
    compiled = vasp.vasp_input_bundle_compile(dict(
        plan, workdir=str(tmp_path / "child"), poscar_path=str(src), write=False,
    ))
    assert compiled["status"] == "preview"
    actual = incar_values(compiled["files"]["INCAR"]["content"])
    assert all(actual[k] == settings[k]["recommended"] for k in ("IBRION", "NSW", "POTIM", "NFREE"))
    assert compiled["displacement_review"]["blockers"] == ([issue] if issue else [])
    identity = compiled["structure_identity"]
    assert identity["source_sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
    assert identity["planned_sha256"] == hashlib.sha256(structure.encode()).hexdigest()
    if not issue:
        src.write_text(structure.replace("0.25", "0.26") + TAIL)
        changed = vasp.vasp_input_bundle_compile(dict(
            plan, workdir=str(tmp_path / "child"), poscar_path=str(src), write=True,
        ))
        assert "structure_identity_changed" in changed["blockers"]
        assert not (tmp_path / "child").exists()


def test_explicit_dfpt_does_not_inherit_finite_difference_controls(tmp_path):
    report = import_vasp_server().vasp_input_bundle_compile({
        "task_family": "phonon", "poscar_content": SKEW.replace("T F F", "T T T"),
        "workdir": str(tmp_path), "incar_overrides": {"IBRION": 8, "EDIFF": "1E-8", "ENCUT": 500},
        "defer_potcar": True, "write": False,
    })
    actual = incar_values(report["files"]["INCAR"]["content"])
    assert actual["IBRION"] == "8" and "NFREE" not in actual and "POTIM" not in actual


def test_dos_without_axis_metadata_does_not_become_a_line_path(tmp_path):
    vasp = import_vasp_server()
    args = {"workdir": str(tmp_path), "poscar_content": SKEW, "defer_potcar": True, "write": False}
    dos = vasp.vasp_input_bundle_compile(dict(args, task_family="dos"))
    assert dos["kpoints_plan"]["mesh"] == [6, 6, 6]
    assert dos["kpoints_plan"]["strategy"] == "gamma"
    band = vasp.vasp_input_bundle_compile(dict(args, task_family="band"))
    assert band["kpoints_plan"]["mode"] == "Line-mode"


def _bulk(tmp_path, final):
    (tmp_path / "POSCAR").write_text(SKEW)
    (tmp_path / "CONTCAR").write_text(final)
    (tmp_path / "INCAR").write_text("ISPIN=2\nMAGMOM=2 -2\n")
    (tmp_path / "OUTCAR").write_text(
        "vasp.6.2\n ISPIN = 2\n number of ions NIONS = 2\n Iteration 1( 1)\n"
        "aborting loop because EDIFF is reached\n"
        " POSITION                                       TOTAL-FORCE (eV/Angst)\n"
        " ----------------------------------------------------------\n"
        "0 0 0 0 0 0\n1 1 1 0 0 0\n ----------------------------------------------------------\n"
        " magnetization (x)\n # of ion      s      p      d      tot\n -----\n"
        " 1 0 0 2 2\n 2 0 0 -2 -2\n -----\n tot 0 0 0 0\n"
        " Voluntary context switches: 1\n"
    )


@pytest.mark.parametrize("final", [
    SKEW.replace("0.25 0.25 0.25", "0.24 0.25 0.25"),
    SKEW.replace("0 0 0 F F F\n0.25 0.25 0.25 T F F", "0.25 0.25 0.25 F F F\n0 0 0 T F F"),
    SKEW.replace("Fe", "Co"),
])
def test_site_seeds_refuse_same_size_unrelated_endpoint(tmp_path, final):
    _bulk(tmp_path, final)
    vasp = import_vasp_server()
    for order in (dict(mode="inherit_bulk", bulk_site_map=[0, 1]), dict(mode="distance_afm", anchors={"Fe": 0})):
        report = vasp.vasp_recommend_task_settings({
            "workdir": str(tmp_path), "task_family": "static",
            "magnetic_order": dict(order, bulk_workdir=str(tmp_path)),
        })
        magnetic = report["recommendation"]["magnetic_order"]
        assert magnetic["status"] == "unavailable"
        assert "magnetic_source" in magnetic["reason"]
    observed = vasp.vasp_soc_magnetism_check({"workdir": str(tmp_path), "include_site_moments": True})
    assert observed["site_magnetization"]["status"] == "unavailable"


def test_site_seeds_keep_periodic_image_and_endpoint_identity(tmp_path):
    _bulk(tmp_path, SKEW.replace("0.25 0.25 0.25", "1.25 0.25 0.25"))
    result = import_vasp_server().vasp_recommend_task_settings({
        "workdir": str(tmp_path), "task_family": "static",
        "magnetic_order": dict(mode="inherit_bulk", bulk_site_map=[1, 0], bulk_workdir=str(tmp_path)),
    })["recommendation"]["magnetic_order"]
    assert result["candidates"][0]["moments_mu_b"] == [-2.4, 2.4]
    assert result["source_structure_sha256"] == hashlib.sha256((tmp_path / "CONTCAR").read_bytes()).hexdigest()
    assert result["geometry_check"] == "matched"


@pytest.mark.parametrize(("structure", "ibrion", "issue"), [
    (SKEW, 5, CONFLICT), (AXIAL, 5, None), (AXIAL, 6, "selective_displacements_require_ibrion5"),
])
def test_one_mode_is_not_evidence_of_the_correct_degree_of_freedom(tmp_path, structure, ibrion, issue):
    (tmp_path / "POSCAR").write_text(structure)
    (tmp_path / "INCAR").write_text(f"IBRION={ibrion}\nNSW=1\nPOTIM=.015\nNFREE=2\n")
    (tmp_path / "OUTCAR").write_text(
        f" IBRION = {ibrion}\nIteration 1( 1)\naborting loop because EDIFF is reached\n"
        "1 f = 3 THz 100 cm-1 12.4 meV\nGeneral timing and accounting informations\n"
    )
    vasp = import_vasp_server()
    args = {"workdir": str(tmp_path)}
    parsed = vasp.vasp_parse_phonon(dict(args, temperature_k=298.15, expected_mode_count=1))
    assert parsed["frequency_count"] == 1
    report = vasp.vasp_acceptance_check(dict(
        args, task_type="frequency", expected_frequency_modes=1, allowed_imaginary_mode_count=0,
    ))["frequency_review"]
    assert report["mode_count_complete"] is True
    family = vasp.vasp_task_family_check(dict(
        args, task_family="frequency", mode="acceptance", expected_frequency_modes=1, temperature_k=298.15,
    ))
    if issue:
        assert issue in family["blockers"] and "thermochemistry" not in family["details"]
        assert issue in report["blockers"]
        assert parsed["outcar_frequency_summary"]["execution_verified"]
        assert parsed["harmonic_thermochemistry"]["reason"] == issue
    else:
        assert report["status"] == "pass"
        assert family["details"]["thermochemistry"]["zero_point_energy_ev"] == pytest.approx(0.0062)
        assert parsed["harmonic_thermochemistry"]["zero_point_energy_ev"] == pytest.approx(0.0062)


def test_site_readback_uses_published_poscar_not_source_with_velocities(tmp_path):
    vasp = import_vasp_server()
    _bulk(tmp_path, SKEW + TAIL)
    args = dict(workdir=str(tmp_path), expected_collinear_moments_mu_b=[2, -2],
                expected_poscar_sha256=hashlib.sha256(SKEW.encode()).hexdigest())
    check = vasp.vasp_validate_input_set(args)
    assert check["input_settings"]["poscar_matches"] is True
    assert check["input_settings"]["collinear_seed_matches"] is True
    (tmp_path / "POSCAR").write_text(SKEW.replace("T F F", "F T F"))
    mismatch = vasp.vasp_validate_input_set(args)
    assert "poscar_hash_mismatch" in mismatch["problems"]
    assert mismatch["input_settings"]["poscar_matches"] is False
    assert mismatch["input_settings"]["collinear_seed_matches"] is None


@pytest.mark.parametrize("field", ["structure", "outcar"])
def test_bulk_map_rejects_replaced_evidence_even_when_geometry_agrees(tmp_path, field):
    _bulk(tmp_path, SKEW)
    vasp = import_vasp_server()
    order = dict(mode="inherit_bulk", bulk_workdir=str(tmp_path), bulk_site_map=[0, 1])
    for name, source in [("structure", "CONTCAR"), ("outcar", "OUTCAR")]:
        order[f"expected_source_{name}_sha256"] = hashlib.sha256((tmp_path / source).read_bytes()).hexdigest()
    args = dict(workdir=str(tmp_path), task_family="static", periodic_boundary_flags=[True] * 3, magnetic_order=order)
    assert vasp.vasp_recommend_task_settings(args)["recommendation"]["magnetic_order"]["status"] == "candidate"
    path = tmp_path / ("CONTCAR" if field == "structure" else "OUTCAR")
    path.write_bytes(path.read_bytes() + b"\n")
    result = vasp.vasp_recommend_task_settings(args)
    assert result["recommendation"]["magnetic_order"] == {
        "status": "unavailable", "reason": f"magnetic_source_{field}_changed",
    }
    assert result["application_plan"]["preview_parameters"] is None


@pytest.mark.parametrize("family", ["static", "dos", "phonon", "aimd", "restart"])
def test_inline_and_file_endpoints_preserve_the_same_source_and_velocity_policy(tmp_path, family):
    src = tmp_path / "CONTCAR"
    src.write_text(SKEW + TAIL)
    args = dict(workdir=str(tmp_path / "target"), task_family=family, defer_potcar=True, write=False,
                expected_structure_sha256=hashlib.sha256(src.read_bytes()).hexdigest())
    vasp = import_vasp_server()
    file = vasp.vasp_input_bundle_compile(dict(args, poscar_path=str(src)))
    inline = vasp.vasp_input_bundle_compile(dict(args, poscar_content=src.read_text()))
    assert inline["structure_identity"] == file["structure_identity"]
    expected = src.read_bytes() if family in {"aimd", "restart"} else SKEW.encode()
    assert inline["structure_identity"]["planned_sha256"] == hashlib.sha256(expected).hexdigest()
    assert not (tmp_path / "target").exists()


def test_expected_count_alone_cannot_override_an_explicit_frozen_direction(tmp_path):
    (tmp_path / "POSCAR").write_text(AXIAL.replace("T F F", "T T F"))
    (tmp_path / "INCAR").write_text("IBRION=5\nNSW=1\n")
    (tmp_path / "OUTCAR").write_text(
        "IBRION = 5 ionic relax\nIteration 1( 1)\naborting loop because EDIFF is reached\n"
        "1 f = 3 THz 100 cm-1 12.4 meV\nGeneral timing and accounting informations\n"
    )
    parsed = import_vasp_server().vasp_parse_phonon({
        "workdir": str(tmp_path), "expected_mode_count": 1, "temperature_k": 298.15,
    })
    assert parsed["frequency_count"] == 1
    assert parsed["harmonic_thermochemistry"]["reason"] == "frequency_expected_modes_do_not_match_active_dof"


def test_nonfinite_lattice_cannot_establish_hessian_compatibility():
    from chem_compute_vasp.force_metrics import displacement_review

    report = displacement_review(AXIAL.replace("3 0 0", "nan 0 0"), "5")
    assert "displacement_mask_unavailable" in report["blockers"]


@pytest.mark.parametrize(("symbol", "count", "valid"), [
    ("Fe", "2", True), ("Co", "2", False), ("Fe", "3", False),
])
def test_moments_bind_the_last_run_species_even_if_both_structures_were_swapped(tmp_path, symbol, count, valid):
    _bulk(tmp_path, SKEW)
    out = tmp_path / "OUTCAR"
    log = out.read_text()
    old = log.replace("ISPIN", "VRHFIN =Al: s2p1\n ions per type = 2\n ISPIN")
    new = log.replace("ISPIN", f"VRHFIN ={symbol}: s2d6\n ions per type = {count}\n ISPIN")
    out.write_text(old + new)
    record = import_vasp_server().vasp_soc_magnetism_check({
        "workdir": str(tmp_path), "include_site_moments": True,
    })["site_magnetization"]
    if valid:
        assert record["species_check"] == "matched"
    else:
        assert record["status"] == "unavailable" and "magnetic_source_species" in record["reason"]


def test_truncated_endpoint_does_not_supply_a_magnetic_seed(tmp_path):
    _bulk(tmp_path, "broken\n")
    report = import_vasp_server().vasp_recommend_task_settings({
        "workdir": str(tmp_path), "task_family": "static",
        "magnetic_order": dict(mode="inherit_bulk", bulk_site_map=[0, 1], bulk_workdir=str(tmp_path)),
    })
    assert report["recommendation"]["magnetic_order"]["status"] == "unavailable"


@pytest.mark.parametrize("stage", ["static", "frequency"])
def test_child_binds_reviewed_source_and_published_bytes_with_velocity_removal(tmp_path, stage):
    from chem_compute_vasp.calculation_analysis import assess_directory

    parent = tmp_path / "CONTCAR"
    parent.write_text(AXIAL + TAIL)
    target = tmp_path / "POSCAR"
    target.write_text(AXIAL)
    settings = "IBRION=-1\nNSW=0\n" if stage == "static" else "IBRION=5\nNFREE=2\nNSW=1\n"
    (tmp_path / "INCAR").write_text(settings)
    head = (
        "direct lattice vectors     reciprocal lattice vectors\n3 0 0\n1 3 0\n1 0 3\n"
        "position of ions in fractional coordinates (direct lattice)\n0 0 0\n.25 .25 .25\n\n"
    )
    rows = "".join(f"Iteration {k+1}( 1)\naborting loop because EDIFF is reached\n"
                   for k in range(1 if stage == "static" else 3))
    (tmp_path / "OUTCAR").write_text(
        head + rows + "TOTAL-FORCE (eV/Angst)\n---\n0 0 0 0 0 0\n1.25 .75 .75 0 0 0\n\n"
        "FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)\nfree energy TOTEN = -10 eV\n"
        "energy(sigma->0) = -10\n" + ("1 f = 3 THz 100 cm-1 12.4 meV\n" if stage == "frequency" else "")
        + "General timing and accounting informations\n"
    )
    identity = {"source_sha256": hashlib.sha256(parent.read_bytes()).hexdigest(),
                "planned_sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
    spec = {"method_profile": "pair", "method_version": "1", "parent_path": str(parent),
            "parent_structure_identity": identity, "small_imaginary_policy": "reject",
            "small_imaginary_threshold_cm1": 0, "temperature_k": 298.15}

    def check(**options):
        return assess_directory(tmp_path, spec | options, stage=stage)

    matched = check()
    assert matched["status"] == "accepted", matched["blockers"]
    assert matched["endpoint_structure"]["parent_geometry_verified"]
    parent.write_text(AXIAL + TAIL + "\n")
    stale = check()
    assert "parent_source_sha256_mismatch" in stale["blockers"]
    assert stale["result_readable"] and not stale["endpoint_structure"]["parent_geometry_verified"]
    parent.write_text(AXIAL.replace("0.25 0.25", "0.24 0.25") + TAIL)
    updated = dict(identity, source_sha256=hashlib.sha256(parent.read_bytes()).hexdigest())
    moved = check(parent_structure_identity=updated)
    assert "parent_input_geometry_mismatch" in moved["blockers"]
    assert not moved["endpoint_structure"]["parent_geometry_verified"]
    assert moved["thermochemistry"] is None
    parent.write_text(AXIAL + TAIL)
    target.write_text(AXIAL + "\n")
    assert "child_poscar_sha256_mismatch" in check()["blockers"]
    assert "parent_structure_identity_invalid" in check(parent_structure_identity={})["blockers"]
    assert "parent_structure_source_required" in check(parent_path=str(target))["blockers"]
