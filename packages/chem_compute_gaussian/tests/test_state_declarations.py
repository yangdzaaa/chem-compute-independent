"""Electronic-state declarations must survive rendering, reading and inheritance intact."""

from pathlib import Path

import pytest
from chem_compute_gaussian.checkpoint_binding import check_continuation, inspect_binding
from chem_compute_gaussian.input_validation import _input_checks
from chem_compute_gaussian.log_metadata import parse_log_metadata
from packages.chem_compute_gaussian.tests.test_checkpoint_state_binding import files, pins
from packages.chem_compute_gaussian.tests.test_state_comparison import hydrogen, orca, setup

from chem_compute_gaussian import toolkit

H2 = dict(route="# RHF/STO-3G SP", coordinates="H 0 0 0\nH 0 0 0.74", charge=0, multiplicity=1)


@pytest.mark.parametrize("value", [False, True, 1.9, -0.4, " ", None, "+1.0", "0_1", "1\n2", -(10**19)])
@pytest.mark.parametrize("key", ["charge", "multiplicity", "electron_count"])
def test_invalid_state_is_not_a_default_or_truncated(tmp_path, key, value):
    args = {**H2, "electron_count": 2, key: value}
    result = toolkit.audit_charge_multiplicity(args)
    assert result["status"] == "BLOCK" and "invalid_" + key in result["blockers"]
    output = tmp_path / "h2.gjf"
    with pytest.raises(ValueError):
        toolkit.write_gaussian_input("sp", dict(args, output_path=output))
    assert not output.exists()


def test_missing_zero_and_signed_text_are_distinct():
    assert toolkit.audit_charge_multiplicity({})["status"] == "BLOCK"
    zero = toolkit.audit_charge_multiplicity(dict(charge=1, multiplicity=1, electron_count=0))
    assert zero["status"] == "PASS" and zero["electron_count"] == 0
    ion = dict(H2, charge=" +1 ", multiplicity="2", electron_count="1", route="# UHF/STO-3G SP")
    assert "\n1 2\n" in toolkit.render_gaussian_input("sp", ion).text
    assert toolkit.audit_charge_multiplicity(ion)["status"] == "PASS"
    with pytest.raises(ValueError):
        toolkit.render_gaussian_input("sp", dict(ion, spin_multiplicity=1))
    with pytest.raises(ValueError):
        toolkit.render_gaussian_input("sp", dict(ion, electron_count=2))
    assert "\n0 1\n" in toolkit.render_gaussian_input("sp", {"coordinates": H2["coordinates"]}).text


@pytest.mark.parametrize("key, value", [("charge", False), ("multiplicity", True)])
def test_checkpoint_boolean_never_matches_integer(tmp_path, key, value):
    paths = files(tmp_path)
    pin = pins(paths)
    info, _ = inspect_binding(*paths, segment_index=0, expected=pin)
    assert info["verified"]
    route = "# UHF/STO-3G Freq Geom=AllCheck Guess=Read"
    check_continuation(info, "job.chk", route, {})
    with pytest.raises(ValueError, match="continuation_state_mismatch"):
        check_continuation(info, "job.chk", route, {key: value})
    bad, _ = inspect_binding(*paths, segment_index=0, expected={**pin, key: value})
    assert not bad["verified"] and "checkpoint_expected_state_mismatch" in bad["blockers"]


def test_project_and_link1_reject_unrepresentable_states():
    step = "%nprocshared=1\n%mem=1024MB\n# HF/STO-3G SP\n\n0 1\n\n0 1\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n\n"
    for state in ("-9999999999999999998 1", "0 1.4", "0 0", "0 " + "9" * 5000):
        bad = step.replace("\n0 1\nH", "\n" + state + "\nH")
        assert _input_checks(bad, {"ntasks": 1, "mem": "1024MB"})[1]
        result = toolkit.audit_input_text({"text": step + "--Link1--\n" + bad}, kind="link1")
        assert result["status"] == "BLOCK" and not result["link1_steps"][0]["blockers"]


@pytest.mark.parametrize("reader, marker, bad", [
    (hydrogen, "Multiplicity = 1", "Multiplicity = 1.4"),
    (hydrogen, "Multiplicity = 1", "Multiplicity = 1\nCharge = 0 Multiplicity = ***"),
    (hydrogen, "1 alpha electrons", "1.4 alpha electrons 1 beta electrons\n1 alpha electrons"),
    (orca, "Multiplicity Mult .... 1", "Multiplicity Mult .... 1\nMultiplicity Mult .... 1.4"),
    (orca, "Total Charge Charge .... 0", "Total Charge Charge .... NaN\nTotal Charge Charge .... 0"),
    (orca, "Number of Electrons NEL .... 2", "Number of Electrons NEL .... 2\nNumber of Electrons NEL .... 2.5"),
])
def test_bad_printed_evidence_does_not_qualify_a_pair(tmp_path, monkeypatch, reader, marker, bad):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools/mcp"))
    from servers.gaussian_state_tools import compare_states

    args = setup(tmp_path, reader)
    assert compare_states(args)["comparable_pairs"] == 1
    path = tmp_path / "state0.log"
    original = path.read_text()
    path.write_text(original.replace(marker, bad))
    result = compare_states(args)
    assert result["comparable_pairs"] == 0
    assert result["candidates"][1]["status"] == "verified"
    if reader is hydrogen and "Multiplicity" in marker:
        assert parse_log_metadata(path.read_text())["multiplicity"] is None
    path.write_text(original)
    assert compare_states(args)["comparable_pairs"] == 1


def test_gate_keeps_energy_but_rejects_corrupted_state_in_current_segment():
    gate = toolkit.gate_gaussian_result
    broken = hydrogen().replace("Multiplicity = 1", "Multiplicity = 1.5")
    result = gate("single_point", {"log_text": broken})
    assert result["parsed"]["last_scf_energy_hartree"] == -1.1
    assert "gaussian_printed_state_invalid_or_mixed" in result["blockers"]
    assert gate("single_point", {"log_text": broken + "--Link1--\n" + hydrogen()})["status"] == "PASS"


@pytest.mark.parametrize("part,key,value", [
    (None, "charge", False),
    (None, "multiplicity", 1),
    ("family_evidence", "multiplicity", 3.01),
    ("family_evidence", "multiplicity", " "),
    ("spin_diagnostics", "s2_before", True),
    ("spin_diagnostics", "s2_after", "***"),
    pytest.param("spin_diagnostics", "s2_after", 10**500, id="spin_overflow"),
])
def test_open_shell_gate_rechecks_nested_state_and_spin(part, key, value):
    parsed = toolkit.parse_gaussian_text(hydrogen(3))
    args = {"parsed": parsed, "spin_tolerance": 1}
    assert toolkit.gate_gaussian_result("open_shell", args)["status"] == "PASS"
    (parsed[part] if part else parsed)[key] = value
    assert toolkit.gate_gaussian_result("open_shell", args)["status"] == "BLOCK"


def test_family_gate_and_state_reader_agree_on_g16_multipole_output():
    from chem_compute_gaussian.family_evidence import FamilyEvidenceScanner

    first = " Charge =  0 Multiplicity = 2\n Charge=             -0.0000 electrons\n"
    assert parse_log_metadata(first)["multiplicity"] == 2
    for ending in ("2.9", "***", "1"):
        scanner = FamilyEvidenceScanner()
        scanner.consume(first + " Charge =  0 Multi")
        scanner.consume(f"plicity = {ending}\n" + first)
        assert scanner.result()["multiplicity"] is None


def test_preview_rejects_boolean_before_model_coercion():
    from chem_compute_gaussian.input_preview import GaussianGjfRenderingRequest
    from packages.chem_compute_gaussian.tests.test_input_renderer import _request

    payload = _request().model_dump(mode="python")
    for change in (dict(charge=False), dict(multiplicity=True), dict(charge="1.0")):
        with pytest.raises(ValueError):
            GaussianGjfRenderingRequest.model_validate({**payload, **change})
    valid = GaussianGjfRenderingRequest.model_validate(dict(payload, charge="+1", multiplicity="2"))
    assert (valid.charge, valid.multiplicity) == (1, 2)


def test_nested_molecule_and_updated_models_cannot_bypass_preview_validation():
    from packages.chem_compute_gaussian.tests.test_domain_chain_preview import (
        _canonical_molecule,
        _molecule_preview,
        _route_preview,
    )
    from packages.chem_compute_gaussian.tests.test_input_renderer import _request

    from chem_compute_gaussian import (
        GaussianMoleculePreviewRequest,
        build_gaussian_input_preview,
        render_gaussian_gjf_preview,
    )

    with pytest.raises(ValueError, match="invalid_multiplicity"):
        render_gaussian_gjf_preview(_request().model_copy(update={"multiplicity": True}))
    with pytest.raises(ValueError, match="invalid_charge"):
        build_gaussian_input_preview(_molecule_preview().model_copy(update={"charge": False}))
    route = _route_preview()
    request = dict(request_id="preview", route_preview=route, modeling_decision_ref="model",
                   research_decision_package_ref=route.research_decision_package_ref,
                   parameter_decision_set_refs=["fixed"])
    molecule = _canonical_molecule().model_dump()
    assert GaussianMoleculePreviewRequest(**request, canonical_molecule=molecule).canonical_molecule.charge == 0
    for changes in (dict(charge=False), dict(spin_multiplicity=True), dict(multiplicity=3)):
        with pytest.raises(ValueError):
            GaussianMoleculePreviewRequest(**request, canonical_molecule={**molecule, **changes})


@pytest.mark.parametrize("field", ["charge", "multiplicity"])
def test_nested_project_state_fails_before_geometry_or_staging(monkeypatch, field):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools/mcp"))
    from project_gaussian import prepare_molecular_input

    state = {"charge": 0, "multiplicity": 1, field: 10**19}
    request = dict(input_bundle_arguments={"smiles": "O"}, scientific_spec=state, execute=False)
    blocked, details = prepare_molecular_input(request, lambda *_: pytest.fail("unexpected execution"))
    assert blocked["blockers"] == ["invalid_" + field] and not blocked["can_submit"]
    assert "geometry_check" not in details


def test_recovery_checks_both_optimization_and_internal_frequency_state(tmp_path):
    from chem_compute_gaussian.project_engine import GaussianProjectEngine

    source = (Path(__file__).resolve().parents[2]
              / "chem_compute_core/tests/fixtures/reference_state_calibration/h2_thermo_41472.log")
    inputs = {"h2.gjf": b"#p HF/STO-3G Opt Freq\n\nH2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n"}
    recover = GaussianProjectEngine(None).final_geometry_inputs
    args = {"input_file": "h2.gjf"}
    assert b"0 1" in recover(inputs, source, args)["h2.gjf"]
    output = tmp_path / "different-parent.log"
    for replacement in ("Multiplicity = 3", "Multiplicity = 1.2", "Multiplicity = ***"):
        output.write_text(source.read_text().replace("Multiplicity = 1", replacement, 1))
        with pytest.raises(ValueError):
            recover(inputs, output, args)


def test_typed_candidate_failure_is_local(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools/mcp"))
    from servers.gaussian_state_tools import compare_states

    args = setup(tmp_path, hydrogen)
    args["candidates"].extend([
        {"id": "bool", "charge": False, "multiplicity": True},
        {"id": "fraction", "charge": "0.01", "multiplicity": "1"},
        {"id": "huge", "charge": -(10**19), "multiplicity": 1},
    ])
    result = compare_states(args)
    assert result["comparable_pairs"] == 1
    assert all(c["status"] == "incompatible" for c in result["candidates"][2:])
    for field in ("spin_tolerance", "max_rmsd_angstrom", "local_spin_threshold"):
        for value in (True, 10**500):
            failure = compare_states({**args, field: value})
            assert failure["status"] == "BLOCK" and failure["blockers"] == ["invalid_state_tolerance"]


def test_malformed_raw_input_never_writes_a_file(tmp_path):
    raw = "# UHF/STO-3G SP\n\n0 1\n\n0 1.4\nH 0 0 0\nH 0 0 0.74\n\n"
    path = tmp_path / "wrong.gjf"
    result = toolkit.write_gaussian_input("input", {"raw_text": raw, "output_path": path})
    assert result["status"] == "BLOCK" and not path.exists()


@pytest.mark.parametrize("label, extra, issue", [
    ("0 2", {}, "charge_multiplicity_electron_parity_mismatch"),
    ("0 1", {"multiplicity": 2}, "gaussian_raw_state_mismatch"),
    ("0 1", {"charge": 1}, "gaussian_raw_state_mismatch"),
    ("0 1", {"electron_count": 0}, "gaussian_electron_count_mismatch"),
    ("1 2", {"charge": "+1", "multiplicity": "2"}, None),
])
def test_raw_hydrogen_input_and_requested_state_must_agree(tmp_path, label, extra, issue):
    raw = f"# UHF/STO-3G SP\n\n0 1\n\n{label}\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n\n"
    path = tmp_path / "raw.gjf"
    result = toolkit.write_gaussian_input("input", {"raw_text": raw, "output_path": path, **extra})
    if issue:
        assert issue in result["blockers"] and not path.exists()
    else:
        assert result["status"] == "ok" and path.read_text() == raw


def test_explicit_plain_cartesian_electron_count_but_no_guess_for_custom_labels():
    with pytest.raises(ValueError, match="parity_mismatch"):
        toolkit.render_gaussian_input("sp", dict(H2, multiplicity=2))
    with pytest.raises(ValueError, match="electron_count_mismatch"):
        toolkit.render_gaussian_input("sp", dict(H2, electron_count=4))
    for q in (-1, 1):
        text = toolkit.render_gaussian_input("sp", dict(H2, route="# UHF/STO-3G SP", charge=q, multiplicity=2))
        assert f"\n{q} 2\n" in text.text
    custom = dict(H2, route="# UHF/GenECP", coordinates="M1 0.0 0.0 0.0", multiplicity=2)
    assert "\n0 2\n" in toolkit.render_gaussian_input("input", custom).text


def test_explicit_scf_recovery_never_silently_changes_parent_state(tmp_path):
    path = tmp_path / "retry.gjf"
    args = dict(H2, output_path=path)
    for state in ("0 Multiplicity = 3", "0 Multiplicity = 1.9", "-1 Multiplicity = 2"):
        log = f"Charge = {state}\nConvergence failure -- run terminated."
        result = toolkit.render_recovery_input(dict(args, log_text=log))
        assert result["status"] == "BLOCK" and not path.exists()
    log = "Charge = 0 Multiplicity = 1\nConvergence failure -- run terminated."
    assert toolkit.render_recovery_input(dict(args, log_text=log))["status"] == "ok"


def test_cached_segment_zero_never_matches_false(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools/mcp"))
    from servers.gaussian_state_tools import compare_states

    args = setup(tmp_path, hydrogen)
    first = args["candidates"][0]
    first["source"]["segment_index"] = 0
    invalid = dict(first, id="invalid", source=dict(first["source"], segment_index=False))
    args["candidates"].append(invalid)
    result = compare_states(args)
    assert result["candidates"][2]["status"] != "verified"
    assert result["comparable_pairs"] == 1


@pytest.mark.parametrize("state,valid", [("1 2", True), ("0 1", True), ("1 1", False), ("0 2", False)])
def test_link1_check_inherits_nuclei_but_can_change_charge(tmp_path, state, valid):
    header = "%chk=h2.chk\n%mem=512MB\n%nprocshared=1\n# HF/STO-3G "
    parent = header + "Opt\n\nH2\n\n0 1\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74"
    chain = [parent, header + "Freq Geom=AllCheck", header + f"SP Geom=Check\n\nIon\n\n{state}"]
    output = tmp_path / "h2.gjf"
    written = toolkit.write_gaussian_input("link1", dict(output_path=output, sections=chain))
    assert output.exists() is valid
    text = "\n\n--Link1--\n".join(chain) + "\n\n"
    checked, issues, _ = _input_checks(text, {"ntasks": 1, "mem": "512MB"}, allow_checkpoint_input=True)
    assert bool(issues) != valid
    if not valid:
        reason = "charge_multiplicity_electron_parity_mismatch"
        assert reason in written["blockers"] and reason in checked["link1_steps"][2]["blockers"]
        assert not any(step["blockers"] for step in checked["link1_steps"][:2])
