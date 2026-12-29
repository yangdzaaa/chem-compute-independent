"""Do not silently combine printed thermal totals from different references."""

from pathlib import Path

import pytest
from chem_compute_gaussian.scientific_reader import read_scientific
from chem_compute_gaussian.toolkit import gate_gaussian_result, parse_gaussian_text

LOG = (Path(__file__).parent / "fixtures" / "gaussian_opt_freq_thermo_realistic.txt").read_text()
LOG = LOG.replace("Zero-point correction", "Temperature 298.15 Kelvin. Pressure 1.0 Atm.\n Zero-point correction")


def thermal(text):
    raw = text.encode()
    options = dict(summary_level="SCF", summary_evidence=True)
    full = read_scientific("water.log", raw, **options)
    stream = read_scientific("water.log", b"", review_blocks=raw.splitlines(keepends=True), **options)
    assert stream["energy_hartree"] == full["energy_hartree"] == -76.4
    assert stream["evidence"]["thermochemistry"] == full["evidence"]["thermochemistry"]
    return full["evidence"]["thermochemistry"]


@pytest.mark.parametrize(("old", "new"), [
    ("0.003456", "0.053456"), ("-76.374489", "-76.380000"),
])
def test_thermal_totals_must_match_an_observed_energy(old, new):
    text = LOG.replace(old, new)
    info = thermal(text)
    assert info["status"] == "partial"
    assert info["reason"] == "gaussian_thermal_electronic_reference_mismatch"
    assert info["sum_electronic_thermal_gibbs_hartree"] == -76.396544
    assert info["reason"] in gate_gaussian_result("thermochemistry", {"parsed": parse_gaussian_text(text)})["blockers"]


def test_two_totals_require_the_same_electronic_reference():
    assert thermal(LOG.replace("0.003456", "0.003455"))["status"] == "available"
    mp2 = LOG.replace("Optimization completed.", "EUMP2 = -76.500000D+00\n Optimization completed.")
    mp2 = mp2.replace("-76.396544", "-76.496544")
    assert thermal(mp2)["status"] == "partial"
    assert thermal(mp2.replace("-76.374489", "-76.474489"))["status"] == "available"
