from __future__ import annotations

import pytest
from chem_compute_orca.hess_reader import parse_hess


def hess():
    rows = ["$atoms", "1", "H 1.008 1 2 3", "$vibrational_frequencies", "3", "0 0", "1 1000", "2 2000",
        "$normal_modes", "3 3", "0 1 2", "0 1 0 0", "1 0 1 0", "2 0 0 1",
        "$ir_spectrum", "3", "0 0 0 0 0 0", "1000 123 42 0 0 0", "2000 456 0 0 0 0", "$end"]
    return "\n".join(rows)


def test_hess_preserves_cartesian_modes_and_distinguishes_km_mol_from_t_squared():
    parsed = parse_hess(hess())
    assert parsed["vibdisps"][1] == [[0, 1, 0]]
    assert parsed["vibirs"] == [0, 42, 0]
    assert parsed["normal_termination"] is None
    assert parsed["atomcoords"][0][0][0] == pytest.approx(.52917721056)
    with pytest.raises(ValueError, match="truncated"):
        parse_hess(hess().replace("2 0 0 1", ""))
    with pytest.raises(ValueError, match="pairing"):
        parse_hess(hess().replace("1000 123 42", "1100 123 42"))


def test_hess_does_not_return_negative_ir_or_discard_state():
    with pytest.raises(ValueError, match="intensity"):
        parse_hess(hess().replace("1000 123 42", "1000 123 -42"))
    parsed = parse_hess("$charge\n0\n$multiplicity\n2\n" + hess())
    assert (parsed["charge"], parsed["mult"]) == (0, 2)
    assert isinstance(parsed["charge"], int)


def test_hess_preserves_fortran_exponents_and_refuses_partial_rows():
    text = hess().replace("1.008", "1.008d+0").replace("1000", "1D3")
    assert parse_hess(text)["vibirs"] == [0, 42, 0]
    for broken in (
        hess().replace("1.008 1 2 3", "1.008 1 2"),
        hess().replace("1000 123", "nan 123"),
        hess().replace("1000 123 42 0 0 0", "1000 123 42 0"),
        hess().replace("1 1000", "1"),
        "$act_energy\nnan\n" + hess(),
    ):
        with pytest.raises(ValueError):
            parse_hess(broken)


def test_analytical_hess_zero_placeholders_do_not_override_printed_output():
    parsed = parse_hess("$actual_temperature\n0.000000\n$act_energy\n0.000000\n" + hess())
    assert "temperature" not in parsed and "electronic_energy_hartree" not in parsed
    assert parsed["unverified_hess_scalars"] == {"$actual_temperature": 0, "$act_energy": 0}
