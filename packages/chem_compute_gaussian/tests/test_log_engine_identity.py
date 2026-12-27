"""Use explicit engine markers, never the file suffix, as exclusion evidence."""

import pytest
from chem_compute_gaussian.scientific_reader import read_scientific
from chem_compute_gaussian.toolkit import gate_gaussian_result, parse_gaussian_file

WATER = b"""#p HF/STO-3G Freq
 SCF Done:  E(RHF) =  -74.9659011747 A.U. after 1 cycles
 Temperature 298.150 Kelvin. Pressure 1.000 Atm.
 Sum of electronic and thermal Enthalpies= -74.937747
 Sum of electronic and thermal Free Energies= -74.959907
 Normal termination of Gaussian 16
"""
FOREIGN = b"FINAL SINGLE POINT ENERGY   -74.965901192193\n****ORCA TERMINATED NORMALLY****\n"


@pytest.mark.parametrize("raw", [FOREIGN, WATER + FOREIGN, FOREIGN + WATER])
def test_wrong_engine_import_and_review_are_rejected(raw):
    for options in ({}, {"spectral": True}, {"summary_level": "SCF"},
                    {"summary_level": "SCF", "review_blocks": raw.splitlines(keepends=True)}):
        with pytest.raises(ValueError, match="gaussian_log_contains_orca_output"):
            read_scientific("water.log", raw, **options)


def test_file_gate_cannot_accept_cross_engine_energy(tmp_path):
    path = tmp_path / "water.log"
    path.write_bytes(WATER + FOREIGN)
    result = parse_gaussian_file({"path": str(path)})
    assert result["status"] == "BLOCK" and "cclib" not in result["parsed"]
    gate = gate_gaussian_result("sp", {"parsed": result["parsed"]})
    assert "gaussian_log_contains_orca_output" in gate["blockers"]


def test_summary_preserves_printed_thermal_totals_separate_from_vibrations():
    raw = b"# comparison with ORCA TERMINATED NORMALLY\n" + WATER
    for blocks in (None, raw.splitlines(keepends=True)):
        row = read_scientific("water.log", raw, summary_level="SCF", summary_evidence=True, review_blocks=blocks)
        assert row["energy_hartree"] == -74.9659011747 and row["imaginary_count"] is None
        thermal = row["evidence"]["thermochemistry"]
        assert thermal["sum_electronic_thermal_gibbs_hartree"] == -74.959907
        assert thermal["qualification_blockers"] == ["vibrations_unavailable"]


@pytest.mark.parametrize("header", [
    b"Temperature 77.000 Celsius. Pressure 0.00 bar.",
    b"Temperature 400.0 Kelvin.",
    b"Temperature **** Kelvin. Pressure 1.00 Atm.",
    b"Pressure 0.0 Atm.",
])
def test_broken_later_thermal_header_cannot_reuse_old_gibbs(header):
    raw = WATER.replace(b" Normal termination", b" " + header + b"\n Normal termination")
    for blocks in (None, raw.splitlines(keepends=True)):
        row = read_scientific("water.log", raw, summary_level="SCF", summary_evidence=True, review_blocks=blocks)
        assert row["energy_hartree"] == -74.9659011747
        assert row["evidence"]["thermochemistry"]["reason"] == "gaussian_invalid_thermal_record"
        assert "sum_electronic_thermal_gibbs_hartree" not in row["evidence"]["thermochemistry"]
    with pytest.raises(ValueError, match="ambiguous_restart_after_termination"):
        read_scientific("water.log", WATER + header + b"\n", summary_level="SCF")


def test_composite_temperature_assignment_is_not_a_new_thermal_table():
    raw = WATER.replace(b" Normal termination", b" Temperature= 298.15 Pressure= 1.0\n Normal termination")
    row = read_scientific("water.log", raw, summary_level="SCF", summary_evidence=True)
    assert row["evidence"]["thermochemistry"]["sum_electronic_thermal_gibbs_hartree"] == -74.959907
