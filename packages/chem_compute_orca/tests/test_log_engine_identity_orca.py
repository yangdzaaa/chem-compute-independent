"""Explicit Gaussian results must not be imported as an ORCA document."""

import pytest
from chem_compute_orca.results import assess_output, parse_output
from chem_compute_orca.scientific_reader import read_scientific
from packages.chem_compute_orca.tests.test_thermal_conditions import WATER

FOREIGN = b" SCF Done: E(RHF) = -74.96 A.U. after 1 cycles\n Normal termination of Gaussian 16\n"


@pytest.mark.parametrize("raw", [FOREIGN, WATER.encode() + FOREIGN, FOREIGN + WATER.encode()])
def test_wrong_engine_import_and_review_are_rejected(raw):
    for options in ({}, {"spectral": True}, {"summary_level": "FINAL"},
                    {"summary_level": "FINAL", "review_blocks": raw.splitlines(keepends=True)}):
        with pytest.raises(ValueError, match="orca_log_contains_gaussian_output"):
            read_scientific("water.out", raw, **options)


def test_failure_record_is_reviewable_without_foreign_arrays(tmp_path):
    path = tmp_path / "water.out"
    path.write_bytes(WATER.encode() + FOREIGN)
    result = parse_output(path)
    assert result["cclib"]["status"] == "unavailable"
    assert "orca_log_contains_gaussian_output" in assess_output(result, {})["blockers"]


def test_summary_separates_printed_free_energy_from_frequency_evidence():
    raw = b"# Normal termination of Gaussian 16 for comparison\n" + WATER.encode()
    for blocks in (None, raw.splitlines(keepends=True)):
        row = read_scientific("water.out", raw, summary_level="FINAL", summary_evidence=True, review_blocks=blocks)
        assert row["energy_hartree"] == -74.9659012 and row["imaginary_count"] is None
        thermal = row["evidence"]["thermochemistry"]
        assert thermal["sum_electronic_thermal_gibbs_hartree"] == -74.95926288
        assert thermal["qualification_blockers"] == ["vibrations_unavailable"]
