"""Malformed scan observations never increment accepted endpoint counts."""

import pytest
from chem_compute_orca.log_progress import advance
from chem_compute_orca.results import assess_output, parse_output


def point(index, coordinate):
    return (f"*** RELAXED SURFACE SCAN STEP {index} ***\n"
            f"* Bond ( 0, 1) : {coordinate} *\n"
            "FINAL SINGLE POINT ENERGY -1.1\nTHE OPTIMIZATION HAS CONVERGED\n")


@pytest.mark.parametrize(("index", "coordinate"), [
    ("2.5", "0.74"), ("2", "*****"), ("2", "1D+900"), ("2", "1D-900"), ("2", "-1.20"),
    ("2", "0.74 *\n* Bond ( 0, 1) : 1.2"), ("2", "0.74 *\n* Angle ( 1, 1, 3) : 160"),
])
def test_bad_scan_field_preserves_confirmed_prefix(tmp_path, index, coordinate):
    path = tmp_path / "scan.out"
    end = "****ORCA TERMINATED NORMALLY****\n"
    for bad in (True, False):
        step = point(index, coordinate) if bad else point("2", "0.74")
        text = point("1", "0.6") + step + end
        path.write_text(text)
        parsed = parse_output(path, use_cclib=False)
        assert parsed["last_scf_energy_hartree"] == -1.1
        assessment = assess_output(parsed, dict(scan_requested=True, scan_point_count=2))
        assert ("orca_scan_point_convergence_unverified" in assessment["blockers"]) == bad
        state = {}
        for line in text.splitlines(keepends=True):
            state = advance(state, line.encode())
        progress = state["progress"]
        assert progress["scan_energy_count"] == (1 if bad else 2)
        assert progress["last_confirmed_scan_point"]["point"] == (1 if bad else 2)
