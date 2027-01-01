"""VASP input echoes, executed parameters and final-state eligibility."""

import pytest
from chem_compute_vasp.calculation_analysis import assess_directory

from .test_calculation_analysis import directory, spec


def sample(root, stage="relax", *, tags="", header="", xml="", echo=""):
    directory(root, cycles=7 if stage == "frequency" else 1)
    mode = {"relax": "IBRION=2; NSW=8", "static": "IBRION=-1; NSW=0", "frequency": "IBRION=5; NSW=1"}[stage]
    (root / "INCAR").write_text(mode + "\n" + tags)
    log = root / "OUTCAR"
    log.write_text(" vasp.6.2.1\n" + echo + header + "\n" + log.read_text())
    if xml:
        (root / "vasprun.xml").write_text("<modeling>" + xml + "<calculation/></modeling>")
    return assess_directory(root, spec(), stage=stage)


@pytest.mark.parametrize("stage", ["relax", "static", "frequency"])
@pytest.mark.parametrize(("tag", "request_value", "actual"), [
    ("ENCUT", "750", "360.0 eV"),
    ("EDIFF", "1E-10", "0.1E-08"),
    ("ISPIN", "1", "2"),
    ("ISMEAR", "-5", "0"),
    ("SIGMA", "0.05", "0.20"),
    ("ISIF", "2", "3"),
    ("LSORBIT", ".TRUE.", "F"),
    ("LNONCOLLINEAR", "False", "T"),
    ("MAGMOM", "1 -1", "-1 1"),
])
def test_declared_settings_must_match_execution(tmp_path, stage, tag, request_value, actual):
    r = sample(tmp_path, stage, tags=f"{tag}={request_value}", header=f" {tag} = {actual}")
    name = "relaxation" if stage == "relax" else stage
    assert f"{name}_outcar_setting_mismatch:{tag}" in r["blockers"]
    assert r["result_readable"] and r["numerical_convergence"]["electronic"]
    assert r["status"] == "blocked" and not r["original_species_metric_eligible"]
    assert r["original_species_energy_ev"] is None


@pytest.mark.parametrize("stage", ["relax", "static", "frequency"])
@pytest.mark.parametrize(("key", "actual"), [("ENMAX", "390"), ("ISPIN", "1"), ("MAGMOM", "1 1")])
def test_xml_parameters_cannot_disagree_with_matching_outcar(tmp_path, stage, key, actual):
    kind = "v" if key == "MAGMOM" else "i"
    r = sample(tmp_path, stage, tags="ENCUT=360; ISPIN=2; MAGMOM=1 -1", header="ENCUT = 360.0 eV",
               xml=f'<parameters><separator><{kind} name="{key}">{actual}</{kind}></separator></parameters>')
    tag = "ENCUT" if key == "ENMAX" else key
    name = "relaxation" if stage == "relax" else stage
    assert f"{name}_vasprun_setting_mismatch:{tag}" in r["blockers"]


def test_semantically_equivalent_settings_and_unseen_evidence(tmp_path):
    r = sample(tmp_path, tags="ENCUT=3.6D2; LNONCOLLINEAR=.FALSE.; MAGMOM=2*0.30; PREC=Accurate; ISPIN=2",
               header="ENCUT = 360.0 eV\nLNONCOLLINEAR = F\nPREC = accura normal or accurate\nMAGMOM = 0.3 3d-1")
    assert r["status"] == "accepted", r["blockers"]
    assert "ISPIN" in r["method_check"]["unverified"]
    assert "ENCUT" in r["method_check"]["checked"]
    assert r["method_check"]["status"] == "partial"


def test_echo_and_execution_are_independent(tmp_path):
    r = sample(tmp_path, tags="ISPIN=2; ENCUT=360", echo=" INCAR:\n ISPIN=1\n ENCUT=360\n\n",
               header=" ISPIN = 2\n ENCUT = 360.0 eV")
    assert "relaxation_outcar_setting_mismatch:ISPIN" in r["blockers"]
    assert r["method_check"]["conflicts"][0]["source"] == "outcar.incar"


def test_method_observer_does_not_borrow_fields_across_runs(tmp_path):
    r = sample(tmp_path, tags="ENCUT=750", header="ENCUT=360\nvasp.6.2.1\nISPIN=1")
    assert "outcar_multiple_run_headers" in r["blockers"]
    assert "ENCUT" in r["method_check"]["unverified"]
    assert not r["method_check"]["conflicts"]


def test_frequency_internal_nsw_requires_same_run_echo(tmp_path):
    header = " IBRION=5 ionic relax\n NSW = 7 number of steps for IOM\n"
    for echo in (" INCAR:\n NSW = 1\n\n", ""):
        r = sample(tmp_path, "frequency", echo=echo, header=header)
        if echo:
            assert r["status"] == "accepted"
            assert r["method_check"]["finite_difference_steps"] == {"requested_nsw": 1, "internal_nsw": 7}
        else:
            assert "frequency_outcar_setting_mismatch:NSW" in r["blockers"]


@pytest.mark.parametrize(("changed", "value"), [("MAGMOM", [-1, 1, 0, 0]), ("SIGMA", 0.2), ("ISMEAR", -5)])
def test_method_drift_prevents_child_release_from_captured_run(tmp_path, changed, value):
    from chem_compute_vasp.project_engine import VaspProjectEngine

    from .test_endpoint_identity import _prepare, _profile, _rows

    _prepare(tmp_path, _rows())
    header = b" INCAR:\n MAGMOM=1 -1 2*0\n\n ISMEAR = 0; SIGMA=0.05\n"
    snapshot = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    snapshot["OUTCAR"] = header + snapshot["OUTCAR"]
    (tmp_path / "OUTCAR").write_bytes(snapshot["OUTCAR"])
    tags = {"IBRION": 2, "EDIFFG": -0.05, "MAGMOM": [1, -1, 0, 0], "ISMEAR": 0, "SIGMA": .05}

    def parsed(tags):
        args = {"task_id": "source", "task_family": "relax", "scientific_spec": _profile(),
                "_analysis_bytes": snapshot, "_project_preparation_plan": {"check": {"incar_tags": tags}}}
        return VaspProjectEngine(None).parse(tmp_path, args)["analysis_result"]

    assert "frequency_child_source" in parsed(tags)["specialized_observation"]
    changed_run = parsed({**tags, changed: value})
    observed = changed_run["specialized_observation"]
    assert "frequency_child_source" not in observed
    assert "effective_setting_mismatch:" + changed in observed["blockers"]
    assert changed_run["method_check"]["status"] == "mismatch"
    assert changed_run["energy_ev"] == -11.0
    assert changed_run["qualification_ceiling"] == "not_qualified"


def test_rounded_output_needs_independent_precise_evidence(tmp_path):
    r = sample(tmp_path, tags="EDIFF=1.5E-6; ENCUT=360.03", header="EDIFF=0.2E-05\nENCUT=360.0 eV")
    assert r["status"] == "accepted"
    assert {"EDIFF", "ENCUT"} <= set(r["method_check"]["unverified"])
    assert r["method_check"]["precision_limited"] == ["EDIFF", "ENCUT"]
    r = sample(tmp_path, tags="EDIFF=1.5E-6", header="EDIFF=0.2E-05",
               xml='<parameters><i name="EDIFF">0.00000160</i></parameters>')
    assert "relaxation_vasprun_setting_mismatch:EDIFF" in r["blockers"]


def test_output_only_contradiction_and_damaged_optional_xml(tmp_path):
    xml = '<parameters><i name="ISPIN">1</i><i name="ENMAX">500</i></parameters>'
    r = sample(tmp_path, header="ISPIN=2\nENCUT=360.0 eV", xml=xml)
    assert {"relaxation_vasprun_setting_mismatch:ISPIN",
            "relaxation_vasprun_setting_mismatch:ENCUT"} <= set(r["blockers"])
    (tmp_path / "vasprun.xml").write_text("<modeling>" + xml)
    recovered = assess_directory(tmp_path, spec())
    assert recovered["status"] == "accepted"
    assert "optional_vasprun_xml_incomplete" in recovered["warnings"]
    assert not recovered["method_check"]["conflicts"]


def test_relaxation_rejects_a_frequency_xml_without_ionic_outcar_echo(tmp_path):
    sample(tmp_path, xml='<parameters><i name="IBRION">5</i></parameters>')
    (tmp_path / "INCAR").write_text("NSW=8\n")
    r = assess_directory(tmp_path, spec())
    assert "relaxation_vasprun_setting_mismatch:IBRION" in r["blockers"]
    assert not r["endpoint_structure"]["reusable_as_new_structure"]


def test_noncollinear_repetition_preserves_component_order(tmp_path):
    settings = "LNONCOLLINEAR=T; MAGMOM=2*0 1 2*0 -1; SAXIS=0 0 1"
    header = "LNONCOLLINEAR=.TRUE.\n MAGMOM=0 0 1 0 0 -1\n SAXIS=0 0 1"
    assert sample(tmp_path, tags=settings, header=header)["status"] == "accepted"
    altered = sample(tmp_path, tags=settings, header=header.replace("0 0 -1", "-1 0 0"))
    assert "relaxation_outcar_setting_mismatch:MAGMOM" in altered["blockers"]


def test_d_exponent_force_threshold_without_echo(tmp_path):
    r = sample(tmp_path, tags="EDIFFG=-5.0d-2")
    assert r["status"] == "accepted"
    assert r["numerical_convergence"]["ionic"]


def test_ambiguous_duplicate_incar_is_not_a_last_value_win(tmp_path):
    r = sample(tmp_path, tags="ENCUT=750; ENCUT=360", header="ENCUT=360")
    assert "conflicting_incar_setting:ENCUT" in r["blockers"]
    assert sample(tmp_path, tags="ENCUT=360.0; ENCUT=3.60E2", header="ENCUT=360")["status"] == "accepted"


def test_finite_difference_program_and_echo_in_contiguous_log(tmp_path):
    r = sample(tmp_path, "frequency", echo=" INCAR:\n IBRION = 5\n NSW = 1\n",
               header=" NSW = 7 number of steps for IOM\n IBRION = 5 ionic relax")
    assert r["status"] == "accepted"
    assert r["method_check"]["finite_difference_steps"]["internal_nsw"] == 7


def test_inconsistent_frequency_grid_does_not_supply_thermochemistry(tmp_path):
    (tmp_path / "KPOINTS").write_text("fixed\n0\nGamma\n2 2 2\n0 0 0\n")
    r = sample(tmp_path, "frequency", header=" generate k-points for: 3 3 3")
    assert "outcar_kpoints_mismatch" in r["blockers"]
    assert r["thermochemistry"] is None


@pytest.mark.parametrize("source", ["outcar", "vasprun"])
def test_repeated_parameters_cannot_erase_contradictions(tmp_path, source):
    for cutoff in (360, 750):
        settings = f" ENCUT=360 eV\n ENCUT={cutoff} eV\n ENCUT=360.0 eV"
        xml = f'<parameters><i name="ENMAX">360</i><i name="ENMAX">{cutoff}</i></parameters>'
        r = sample(tmp_path, tags="ENCUT=360", header=settings if source == "outcar" else "",
                   xml=xml if source == "vasprun" else "")
        if cutoff == 360:
            assert r["status"] == "accepted"
        else:
            assert f"relaxation_{source}_setting_mismatch:ENCUT" in r["blockers"]


def test_oversized_optional_vector_does_not_erase_energy(tmp_path):
    xml = '<parameters><v name="MAGMOM">' + "0 " * 70000 + '</v></parameters>'
    r = sample(tmp_path, tags="MAGMOM=2*0", xml=xml)
    assert r["result_readable"] and r["electronic"]["energy_sigma0_ev"] == -10.5
    assert "MAGMOM" in r["method_check"]["unverified"]


def test_last_run_only_across_chunks_and_internal_step_echo():
    from chem_compute_vasp.calculation_analysis import check_executed_method
    from chem_compute_vasp.execution_settings import OutcarSettings

    log = OutcarSettings()
    log.consume(" vasp.6.2.1\n INCAR:\n  ENCUT=700\n\n ENCUT=750.0 eV\n")
    log.consume(" vasp.6.2.1\n INCAR:\n")
    log.consume(" encut=360\n\n ENMAX=245.2; ENMIN=80.0\n")
    r = check_executed_method({"ENCUT": "360"}, log, {})
    assert r["echo_only"] == ["ENCUT"] and r["status"] == "partial"
    log.consume(" ENCUT = 360.0 eV\n")
    assert check_executed_method({"ENCUT": "360"}, log, {})["status"] == "matched"


def test_project_release_checks_only_the_collected_xml(tmp_path):
    from chem_compute_vasp.project_engine import VaspProjectEngine

    from .test_endpoint_identity import _prepare, _profile, _rows

    _prepare(tmp_path, _rows())
    xml = tmp_path / "vasprun.xml"
    xml.write_text('<modeling><parameters><i name="ENMAX">360</i></parameters><calculation/></modeling>')
    snapshot = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    tags = {"IBRION": 2, "EDIFFG": -0.05, "ENCUT": 360}
    args = {"task_id": "source", "task_family": "relax", "scientific_spec": _profile(),
            "_analysis_bytes": snapshot, "_project_preparation_plan": {"check": {"incar_tags": tags}}}

    def check():
        return VaspProjectEngine(None).parse(tmp_path, args)["analysis_result"]["specialized_observation"]

    original = snapshot["vasprun.xml"]
    snapshot["vasprun.xml"] = original.replace(b"360", b"750")
    assert "frequency_child_source" not in check()
    assert "effective_setting_mismatch:ENCUT" in check()["blockers"]
    xml.write_bytes(snapshot["vasprun.xml"])
    snapshot["vasprun.xml"] = original
    assert "frequency_child_source" in check()
    del snapshot["vasprun.xml"]
    assert "effective_setting_mismatch:ENCUT" not in check()["blockers"]


def test_rounding_must_not_relax_the_actual_force_threshold(tmp_path):
    sample(tmp_path, tags="EDIFFG=-0.046", header=" EDIFFG = -.5E-01 stopping-criterion for IOM")
    log = tmp_path / "OUTCAR"
    log.write_text(log.read_text().replace("1 0 0 .04", "1 0 0 .048"))
    criteria = spec()
    del criteria["force_threshold_ev_per_ang"]
    row = assess_directory(tmp_path, criteria)
    assert "active_force_not_converged" in row["blockers"]
    assert row["force_threshold_ev_per_ang"] == .046
    assert row["force_threshold_source"] == "INCAR.EDIFFG"
    assert row["method_check"]["precision_limited"] == ["EDIFFG"]


def test_metagga_display_field_is_not_an_alias_or_an_execution_confirmation(tmp_path):
    # atomate2 6277a57, Si_mp_meta_gga_relax/{r2scan_relax,r2scan_final_static}, VASP 6.3.2.
    echo = " INCAR:\n   METAGGA = R2scan\n\n"
    field = " METAGGA = R2SCA    LMAXTAU =  6    LMIXTAU =  T"
    result = sample(tmp_path, "static", tags="METAGGA=R2SCAN", echo=echo, header=field)
    check = result["method_check"]
    assert check["status"] == "partial" and not check["conflicts"]
    assert check["abbreviated_fields"] == [{
        "tag": "METAGGA", "source": "outcar.parameters", "observed": "R2SCA", "outcar_incar_echo": "R2scan",
    }]
    assert "METAGGA" not in check["checked"]
    assert all("METAGGA" in check[key] for key in ("precision_limited", "echo_only", "unverified"))
    xml = '<parameters><i name="METAGGA">R2SCAN</i></parameters>'
    precise = sample(tmp_path, "static", tags="METAGGA=R2SCAN", echo=echo, header=field, xml=xml)
    assert "METAGGA" in precise["method_check"]["checked"]
    for echoed, printed, companion in (
        (echo, field, xml.replace("R2SCAN", "R2SCANL")),
        (echo, field, xml.replace("R2SCAN", "R2SCA")),
        (echo.replace("R2scan", "R2SCANL"), field, ""),
        (echo, field.replace("R2SCA", "R2SCANL"), ""),
        (echo, field.replace("R2SCA", "RSCAN"), ""),
        (echo, " METAGGA = R2SCA", ""),
        (echo, " METAGGA = SCAN\n" + field, ""),
        (echo, " vasp.6.3.2\n" + field, ""),
    ):
        bad = sample(tmp_path, "static", tags="METAGGA=R2SCAN", echo=echoed, header=printed, xml=companion)
        assert "METAGGA" in {issue["tag"] for issue in bad["method_check"]["conflicts"]}
        assert "METAGGA" not in bad["method_check"]["checked"]
