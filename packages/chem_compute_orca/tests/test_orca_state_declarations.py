import pytest
from chem_compute_orca.inputs import audit_input, conformer_input

SAMPLE = "! UHF STO-3G SP\n%maxcore 512\n* xyz 0 1\nH 0 0 0\nH 0 0 0.74\n*\n"


@pytest.mark.parametrize("state", ["0 1.5", "0 0", "False True", "-9999999999999999998 1", "0 " + "9" * 5000],
                         ids=["fraction", "zero", "bool", "large", "overflow"])
def test_malformed_xyz_cannot_hide_beside_valid_geometry(state):
    assert not audit_input(SAMPLE)["blockers"]
    assert audit_input(SAMPLE + f"* xyz {state}\n*\n")["blockers"]
    assert audit_input(SAMPLE.replace("0 1\n", state + "\n"))["blockers"]


def test_conformer_input_preserves_signed_ion_and_rejects_state_conflict():
    settings = dict(keywords="UHF STO-3G SP", maxcore_mb=512, nprocs=1)
    candidate = dict(candidate_id="a", coordinates="H 0 0 0\nH 0 0 0.74", charge="+1", multiplicity="2")
    assert audit_input(conformer_input(candidate, settings))["charge"] == 1
    with pytest.raises(ValueError):
        conformer_input(dict(candidate, spin_multiplicity=3), settings)


@pytest.mark.parametrize("label,bad", [
    ("charge", "0.00000000000000000001E-999"),
    ("charge", "-9007199254740993"),
    ("multiplicity", "1.0000000000000000001"),
    ("multiplicity", "0.9999999999999999999"),
])
def test_hess_does_not_round_fractional_state_to_integer(label, bad):
    from chem_compute_orca.hess_reader import parse_hess
    from packages.chem_compute_orca.tests.test_hess_reader import hess

    valid = hess() + "\n$charge\n-1.000000D+00\n$multiplicity\n1.0\n"
    data = parse_hess(valid)
    assert data["charge"] == -1 and data["mult"] == 1
    with pytest.raises(ValueError, match="hess_invalid"):
        parse_hess(hess() + f"\n${label}\n{bad}\n")


@pytest.mark.parametrize("field,value", [
    ("charge", False), ("multiplicity", True), ("multiplicity", 1.5),
    ("spin_multiplicity", 3), ("spin_multiplicity", True),
])
def test_orca_stored_state_cannot_alias_integer_labels(tmp_path, field, value):
    from chem_compute_orca.results import assess_output, parse_output

    path = tmp_path / "h2.out"
    path.write_text("FINAL SINGLE POINT ENERGY -1.1\n****ORCA TERMINATED NORMALLY****\n")
    data = parse_output(path, use_cclib=False)
    request = {"charge": 0, "multiplicity": 1}
    assert assess_output(data, request)["status"] == "pass"
    broken = {**request, field: value}
    assert assess_output(data, broken)["status"] == "blocked"
    data["printed_state"] = broken
    assert assess_output(data, request)["status"] == "blocked"


def test_recovery_cannot_use_last_cclib_state_over_mixed_printed_states(tmp_path):
    from chem_compute_orca.results import input_binding, parse_output

    path = tmp_path / "h2.out"
    path.write_text("Total Charge Charge .... 0\nMultiplicity Mult .... 3\nMultiplicity Mult .... 1\n"
                    "FINAL SINGLE POINT ENERGY -1.1\nORCA TERMINATED NORMALLY\n")
    parsed = parse_output(path, use_cclib=False)
    assert parsed["last_scf_energy_hartree"] == -1.1
    xyz = [[0, 0, 0], [0, 0, 0.74]]
    parsed["cclib"] = dict(status="ok", data=dict(atomnos=[1, 1], atomcoords=[xyz], charge=0, mult=1),
                           metadata=dict(keywords=["HF"]))
    result = input_binding(parsed, dict(charge=0, multiplicity=1, keywords="HF"),
                           dict(symbols=["H", "H"], positions=xyz))
    assert result["status"] == "blocked"
