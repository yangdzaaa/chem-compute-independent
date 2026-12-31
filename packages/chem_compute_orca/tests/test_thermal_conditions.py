"""The ORCA water output prints temperature in the heading and in a field."""

import pytest
from chem_compute_orca.scientific_reader import read_scientific

WATER = """! HF STO-3G Freq
FINAL SINGLE POINT ENERGY    -74.9659012
THERMOCHEMISTRY AT 298.15K
Temperature ... 298.15 K
Pressure ... 1.00 atm
Total Enthalpy ... -74.93774765 Eh
Point Group: C2v, Symmetry Number: 2
Total enthalpy ... -74.93774765 Eh
Final Gibbs free energy ... -74.95926288 Eh
G-E(el) ... 0.00663832 Eh 4.17 kcal/mol
****ORCA TERMINATED NORMALLY****
"""


def evidence(text):
    raw = text.encode()
    options = dict(summary_level="FINAL", summary_evidence=True)
    direct = read_scientific("water.out", raw, **options)
    stream = read_scientific("water.out", b"", review_blocks=raw.splitlines(keepends=True), **options)
    assert direct["energy_hartree"] == stream["energy_hartree"] == -74.9659012
    assert direct["evidence"]["thermochemistry"] == stream["evidence"]["thermochemistry"]
    return direct["evidence"]["thermochemistry"]


def test_printed_water_symmetry_and_rounded_header():
    row = evidence(WATER.replace("298.15K", "298 K"))
    assert row["status"] == "available"
    assert row["rotational_symmetry_number"] == 2
    assert row["thermal_correction_gibbs_hartree"] == pytest.approx(0.00663832)
    assert evidence(WATER.replace("298.15K", "2.9815D+02K")) == row


@pytest.mark.parametrize(("old", "new"), [
    ("1.00 atm", "0.00 atm"),
    ("298.15 K", "-298.15 K"),
    ("298.15K", "318.15K"),
    ("298.15K", "NaNK"),
    ("298.15K", "Inf K"),
    ("298.15K", "*****K"),
    ("298.15K", "1D999K"),
    ("298.15K", "298.15 C"),
    ("298.15 K", "298.15 K\nTemperature ... 298.15 K"),
    ("1.00 atm", "1.00 bar"),
    ("Total enthalpy ... -74.93774765 Eh", "Total enthalpy ... -74.00000000 Eh"),
    ("298.15K", "298.15K\nTHERMOCHEMISTRY AT 298.15K"),
    ("0.00663832 Eh", "0.00663832 eV"),
])
def test_malformed_thermal_condition_does_not_qualify(old, new):
    assert evidence(WATER.replace(old, new))["status"] == "unavailable"


@pytest.mark.parametrize("electronic", ["-73.9659012 Eh", "***** Eh", "-74.9659012 eV"])
def test_thermal_reference_must_match_the_printed_final_energy(electronic):
    result = evidence(WATER.replace("Pressure", f"Electronic energy ... {electronic}\nPressure"))
    assert result["status"] != "available"
    assert result["reason"] in {"orca_thermal_electronic_reference_mismatch", "orca_invalid_thermal_record"}


def test_inconsistent_printed_gibbs_correction_is_not_qualified():
    assert evidence(WATER.replace("Pressure", "Electronic energy ... -74.965901 Eh\nPressure"))["status"] == "available"
    result = evidence(WATER.replace("0.00663832", "0.05663832"))
    assert result["status"] == "partial"
    assert result["reason"] == "printed_gibbs_correction_mismatch"
    assert result["sum_electronic_thermal_gibbs_hartree"] == -74.95926288


def test_multiple_temperatures_are_discoverable_not_a_single_accepted_value():
    head, rest = WATER.split("THERMOCHEMISTRY AT")
    table, end = rest.split("****ORCA TERMINATED")
    second = table.replace("298.15", "350.00")
    raw = (head + "VIBRATIONAL FREQUENCIES\nNORMAL MODES\nTHERMOCHEMISTRY AT" + table
           + "THERMOCHEMISTRY AT" + second + "****ORCA TERMINATED" + end)
    values = evidence(raw)
    assert values["status"] == "unavailable"
    assert values["printed_temperatures_k"] == [298.15, 350.0]
    assert "sum_electronic_thermal_gibbs_hartree" not in values
    assert "printed_temperatures_k" not in evidence(raw.replace("350.00", "298.15"))
    assert "printed_temperatures_k" not in evidence(raw.replace(
        "THERMOCHEMISTRY AT 350", "VIBRATIONAL FREQUENCIES\nTHERMOCHEMISTRY AT 350",
    ))
